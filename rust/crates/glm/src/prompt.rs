//! Prompt chunks: matmuls on the M5 tensor units at the row kernels'
//! arithmetic (core/affine_mm.zig), the rest on the row kernels.
//!
//! Port of `zig/src/families/glm/prompt.zig` (506 lines). The chunk buffers
//! live in their own `Chunk` struct so `chunk_bytes` can count them on a
//! dry arena without loading the prefill kernels (upstream passes an
//! undefined `Prompt` through the same `buffers` path); the launch paths
//! take the `Prompt` (its kernels and matmul pipelines) plus the `Chunk`.

use std::ops::{Deref, DerefMut};

use tensorfold_core::hc;
use tensorfold_core::{affine_mm, moe_route};
use tensorfold_metal::Encoder;

use crate::config::Config;
use crate::ep::Ep;
use crate::forward::{self, bind, on, shape, size, Ctx, Rows};
use crate::kernels::{Kernels, ROUTE_SHAPE};
use crate::state::{Arena, Scratch};
use crate::weights::{Kda, Mla, Moe, Q4, Ref};

/// Chunk heights a load picks from (the tallest whose buffers fit this
/// Mac's limit); expert parallel keeps one exchange's.
///
/// Upstream: prompt.zig:20  heights.
pub const HEIGHTS: [u32; 5] = [16384, 8192, 6144, 4096, 2048];
pub const MAX_ROWS: u32 = HEIGHTS[0];
/// Sparse rows whose block scores one selection pass holds.
const SELECT_ROWS: usize = 256;

/// The prefill kernels the chunks launch (upstream's `pk.Kernels`).
pub type Prefill = tensorfold_nemotron::prefill_kernels::Kernels;

/// The chunk's buffers beyond the decode scratch's (whose stream fields
/// `streams` points at prompt-sized ones).
///
/// Upstream: prompt.zig:26  Prompt's fields; the port's `Prompt` derefs to
/// this so every upstream field name keeps working.
#[derive(Clone)]
pub struct Chunk<'a> {
    /// the decode scratch with x, h, normed, branch, post, comb, inv,
    /// mixes, raw, hidden resized
    pub streams: Scratch<'a>,
    pub proj: Ref<'a>,
    pub y: Ref<'a>,
    /// by rows: fp32 [rows * topk, hidden], the down partials by (row,
    /// slot); one Mac: the planes `buffers` lists
    pub yf: Ref<'a>,
    pub xp: Ref<'a>,
    pub qr: Ref<'a>,
    pub qp: Ref<'a>,
    pub ql: Ref<'a>,
    pub att: Ref<'a>,
    pub vals: Ref<'a>,
    pub iw: Ref<'a>,
    pub indices: Ref<'a>,
    pub sscore: Ref<'a>,
    pub logits_r: Ref<'a>,
    pub pick: Ref<'a>,
    pub wts: Ref<'a>,
    pub counts: Ref<'a>,
    pub starts: Ref<'a>,
    pub offsets: Ref<'a>,
    pub order: Ref<'a>,
    pub sorted: Ref<'a>,
    pub act: Ref<'a>,
    pub yp: Ref<'a>,
    /// fp32 [rows, hidden]: TP2's partial of a row-split projection
    pub part: Ref<'a>,
    pub sgu: Ref<'a>,
    pub sact: Ref<'a>,
    pub ys: Ref<'a>,
    pub gu: Ref<'a>,
    pub actd: Ref<'a>,
    pub m_emb: Ref<'a>,
    pub m_eh: Ref<'a>,
    pub m_x: Ref<'a>,
    pub m_xn: Ref<'a>,
    pub m_out: Ref<'a>,
    /// fp32 group sums of a matmul's rows (affine_mm's bias operand)
    pub sums: Ref<'a>,
    /// the sparse MLA attention on the tensor units (GLM_SPARSE_NAX=0:
    /// the row kernel)
    pub sparse_nax: bool,
    /// a chunk's rows at most (the buffers' height)
    pub rows: u32,
    /// the rows a KDA block's planes hold (half a chunk)
    pub kda_rows: u32,
}

/// Upstream: prompt.zig:26  Prompt — the prefill kernels, the engine's
/// matmul pipelines, and the chunk's buffers.
pub struct Prompt<'a> {
    pub k: Prefill,
    /// the engine's: core/affine_mm.zig's pipelines among them
    pub mm: &'a Kernels,
    fields: Chunk<'a>,
}

impl<'a> Deref for Prompt<'a> {
    type Target = Chunk<'a>;

    fn deref(&self) -> &Chunk<'a> {
        &self.fields
    }
}

impl<'a> DerefMut for Prompt<'a> {
    fn deref_mut(&mut self) -> &mut Chunk<'a> {
        &mut self.fields
    }
}

impl Prompt<'_> {
    /// The pieces the launch paths read.
    fn parts(&self) -> (&Chunk<'_>, &Prefill, &Kernels) {
        (&self.fields, &self.k, self.mm)
    }
}

/// Upstream: prompt.zig:74  init.
pub fn init<'a>(
    device: &tensorfold_metal::Device,
    arena: &'a Arena<'_>,
    c: &Config,
    decode: &Scratch<'a>,
    engine_kernels: &'a Kernels,
    cap: u32,
    rows: u32,
) -> Result<Prompt<'a>, &'static str> {
    Ok(Prompt {
        k: tensorfold_nemotron::prefill_kernels::load(device)?,
        mm: engine_kernels,
        fields: buffers(arena, c, decode, cap, rows),
    })
}

/// The prompt's sparse MLA on the tensor units (GLM_SPARSE_NAX=0: the row
/// kernel, its output beside its queries).
///
/// Upstream: prompt.zig:84  sparseNax.
fn sparse_nax() -> bool {
    match std::env::var_os("GLM_SPARSE_NAX") {
        Some(v) => v.as_encoded_bytes().first() != Some(&b'0'),
        None => true,
    }
}

/// The bytes `init` takes from the arena for `rows`-row chunks.
///
/// Upstream: prompt.zig:89  chunkBytes — the dry arena's count.
pub fn chunk_bytes<'a>(gpu: &tensorfold_metal::Gpu, c: &Config, decode: &Scratch<'a>, cap: u32, rows: u32) -> usize {
    let dry = Arena::dry(gpu);
    let _fields = buffers(&dry, c, decode, cap, rows);
    dry.bytes()
}

/// Upstream: prompt.zig:96  buffers — the chunk's buffer map (three regions
/// shared by layer, yf's planes, the MTP head's rows in the streams).
fn buffers<'a>(
    arena: &'a Arena<'_>,
    c: &Config,
    decode: &Scratch<'a>,
    cap: u32,
    rows: u32,
) -> Chunk<'a> {
    let r = rows as usize;
    let d = c.hidden as usize;
    let n = r * c.topk as usize;
    let blocks = n.div_ceil(256);
    let up = |v: usize| v.next_multiple_of(256);
    let mut out = Chunk {
        streams: *decode,
        proj: arena.buffer(0),
        y: arena.buffer(0),
        yf: arena.buffer(0),
        xp: arena.buffer(0),
        qr: arena.buffer(0),
        qp: arena.buffer(0),
        ql: arena.buffer(0),
        att: arena.buffer(0),
        vals: arena.buffer(0),
        iw: arena.buffer(0),
        indices: arena.buffer(0),
        sscore: arena.buffer(0),
        logits_r: arena.buffer(0),
        pick: arena.buffer(0),
        wts: arena.buffer(0),
        counts: arena.buffer(0),
        starts: arena.buffer(0),
        offsets: arena.buffer(0),
        order: arena.buffer(0),
        sorted: arena.buffer(0),
        act: arena.buffer(0),
        yp: arena.buffer(0),
        part: arena.buffer(0),
        sgu: arena.buffer(0),
        sact: arena.buffer(0),
        ys: arena.buffer(0),
        gu: arena.buffer(0),
        actd: arena.buffer(0),
        m_emb: arena.buffer(0),
        m_eh: arena.buffer(0),
        m_x: arena.buffer(0),
        m_xn: arena.buffer(0),
        m_out: arena.buffer(0),
        sums: arena.buffer(0),
        sparse_nax: sparse_nax(),
        rows,
        kda_rows: (rows / 2).max(1),
    };
    let big = |bytes: usize| arena.buffer(bytes);
    let xs = big(r * 4 * d * 2); // one buffer: the expands write the streams over themselves (core/hc.zig)
    out.streams.x = [xs, xs];
    out.streams.normed = big(r * d * 2);
    out.streams.branch = big(r * d * 2);
    out.streams.post = big(r * 4 * 4);
    out.streams.comb = big(r * 16 * 4);
    out.streams.inv = big(r * 4);
    out.streams.mixes = big(r * hc::part_bytes(hc::Shape { width: c.hidden, sinkhorn: 0, eps_e9: 0 }));
    out.sscore = big(SELECT_ROWS * (cap as usize / c.kpool as usize + 1) * 4);
    out.pick = big(n * 4);
    out.wts = big(n * 4);
    out.counts = big(blocks * c.experts as usize * 4);
    out.starts = big(blocks * c.experts as usize * 4);
    out.offsets = big((c.experts as usize + 1) * 4);
    out.order = big(n * 4);
    out.sorted = big(n * 4);
    out.sums = big((r * 16384).max(n * d) / 64 * 4); // the widest dense K (MLA's out-projection), or a gather's
    // the rest share three regions by layer; proj: KDA's projection, MLA's queries and key lists then values, the experts' planes, the dense gate and up
    let pitch = up(c.kda_proj() as usize); // the matmul's padded pitch
    let qp = up(r * c.qr_proj() as usize * 2);
    let act = up(n * c.moe_inter as usize * 2);
    let ys = up(r * d * 2);
    out.proj = big(
        (r * pitch * 2)
            .max(qp + r * c.key_width() as usize * 4)
            .max((act + ys + r * c.experts as usize * 4).max(r * 2 * c.dense_inter as usize * 2)),
    );
    out.qp = out.proj;
    out.indices = out.proj.at(qp);
    out.vals = out.proj; // written once the attention has read the queries and key lists
    out.sgu = out.proj; // done before the routed experts write their activations (one Mac) or after their down (by rows)
    out.sact = out.proj.at(up(r * 2 * c.moe_inter as usize * 2));
    out.act = out.proj;
    out.ys = out.proj.at(act);
    out.logits_r = out.ys.at(ys);
    out.gu = out.proj;
    // y: KDA's output; MLA's input projection, normed queries and index weights
    let xp = up(r * c.x_proj() as usize) * 2;
    let qr = up(r * c.q_lora as usize * 2);
    out.y = big((r * c.kda_width() as usize * 2).max(xp + qr + r * c.i_heads as usize * 2));
    out.xp = out.y;
    out.qr = out.y.at(xp);
    out.iw = out.y.at(xp + qr);
    // yf: embeddings, KDA planes, MLA latent queries and attention, expert outputs, dense activations, the final rows (read before the MTP head writes here)
    let plane = out.kda_rows as usize * c.kda_width() as usize * 2;
    let lat = r * c.mla_heads as usize * c.kv_lora as usize * 2;
    let part = up(r * c.dense_inter as usize * 2);
    let row = up(r * d * 2);
    let one = (7 * plane + out.kda_rows as usize * c.kda_heads as usize * 4)
        .max(if out.sparse_nax { lat } else { 2 * lat })
        .max((n * d * 2).max(part + r * d * 4).max(4 * row));
    out.yf = big(if c.by_rows() { one.max(n * d * 4) } else { one });
    out.streams.h = out.yf;
    out.streams.raw = out.yf; // the final mean, long after the embedding rows were read
    out.streams.hidden = out.yf.at(row);
    out.ql = out.yf;
    out.att = if out.sparse_nax { out.yf } else { out.yf.at(lat) }; // the tensor-unit kernel reads a row's queries before it writes over them
    out.yp = out.yf;
    out.actd = out.yf;
    out.part = out.yf.at(part);
    out.m_eh = out.yf.at(2 * row);
    out.m_emb = xs; // the MTP head's rows in the streams (the backbone is done)
    out.m_x = xs.at(row);
    out.m_xn = xs.at(2 * row);
    out.m_out = xs.at(3 * row);
    out
}

/// The int32 parameter array the NAX and sort kernels read (16 entries,
/// zero-padded).
///
/// Upstream: prompt.zig:177  params.
fn params(e: &Encoder, index: usize, values: &[i64]) {
    let mut v = [0i32; 16];
    for (x, slot) in values.iter().zip(v.iter_mut()) {
        *slot = *x as i32;
    }
    e.set_value(&v, index);
}

/// MLX's threadgroup for a grid of threads: the group, but no larger than
/// the grid.
///
/// Upstream: prompt.zig:184  run.
fn run(e: &Encoder, grid: [usize; 3], group: [usize; 3]) {
    e.dispatch(
        size(grid[0], grid[1], grid[2]),
        (
            group[0].min(grid[0]) as u64,
            group[1].min(grid[1]) as u64,
            group[2].min(grid[2]) as u64,
        ),
    );
}

/// The affine matmul's operand record from the weights' `Q4` (the same
/// five fields, the core module's own name).
fn quant(q: Q4<'_>) -> affine_mm::Quant<'_> {
    affine_mm::Quant { w: q.w, s: q.s, b: q.b, n: q.n, k: q.k }
}

/// y [M, N] = x [M, K] W^T for a 4-bit matrix (64x64 tiles; N rounded up to
/// the weights' padded rows, y's row pitch).
///
/// Upstream: prompt.zig:189  qmm.
fn qmm(p: &Chunk<'_>, mm: &Kernels, e: &Encoder, x: Ref<'_>, q: Q4<'_>, y: Ref<'_>, m: u32) {
    affine_mm::row_sums(e, &mm.mm_bf16, 64, x, p.sums, m, q.k);
    affine_mm::dense(e, &mm.mm_bf16, x, p.sums, quant(q), y, m);
}

/// `qmm` over x's rows `ld` elements apart (a slice of a wider row).
///
/// Upstream: prompt.zig:195  qmmAt.
#[allow(clippy::too_many_arguments)]
fn qmm_at(p: &Chunk<'_>, mm: &Kernels, e: &Encoder, x: Ref<'_>, ld: u32, q: Q4<'_>, y: Ref<'_>, m: u32) {
    affine_mm::row_sums_at(e, &mm.mm_bf16, 64, x, p.sums, m, q.k, ld);
    affine_mm::dense_batch(
        e,
        &mm.mm_bf16,
        x,
        p.sums,
        quant(q),
        y,
        m,
        1,
        affine_mm::Strides {
            x_row: ld as i32,
            y_row: q.n.next_multiple_of(64) as i32,
            ..Default::default()
        },
    );
}

/// `qmm` with fp32 out (TP2: one Mac's partial of a row-split projection).
///
/// Upstream: prompt.zig:201  qmmF32.
fn qmm_f32(p: &Chunk<'_>, mm: &Kernels, e: &Encoder, x: Ref<'_>, q: Q4<'_>, y: Ref<'_>, m: u32) {
    affine_mm::row_sums(e, &mm.mm_bf16, 64, x, p.sums, m, q.k);
    affine_mm::dense(e, &mm.mm_f32, x, p.sums, quant(q), y, m);
}

/// The routed experts' gate, up and SwiGLU on the M rows of `x_in` its
/// pairs read (in expert order) into `act` ([n, gate.n]).
///
/// Upstream: prompt.zig:207  gateUp.
#[allow(clippy::too_many_arguments)]
fn gate_up(p: &Chunk<'_>, mm: &Kernels, x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, m: u32, n: u32) {
    affine_mm::row_sums(e, &mm.mm_bf16, 64, x_in, p.sums, m, w.gate.k);
    affine_mm::gather_glu(e, &mm.mm_bf16, x_in, p.sums, quant(w.gate), quant(w.up), p.offsets, p.order, p.act, n, x.c.experts, x.c.topk, x.c.swiglu_limit);
    affine_mm::row_sums(e, &mm.mm_bf16, 64, p.act, p.sums, n, w.down.k);
}

/// Upstream: prompt.zig:213  swiglu.
fn swiglu(x: &Ctx<'_>, e: &Encoder, gu: Ref<'_>, act: Ref<'_>, rows: u32, width: u32) {
    e.set_pipeline(&x.k.swiglu);
    bind(e, 0, &[gu, act]);
    let args = Rows {
        rows: rows as i32,
        width: width as i32,
        x_stride: (2 * width) as i32,
        y_stride: width as i32,
        eps: x.c.swiglu_limit,
    };
    e.set_value(&args, 2);
    e.dispatch((width as u64, rows as u64, 1), (256, 1, 1));
}

/// Upstream: prompt.zig:220  add — defined there and uncalled too (the
/// engine layers may call it; the port keeps the twin).
#[allow(dead_code)]
fn add(x: &Ctx<'_>, e: &Encoder, a: Ref<'_>, b: Ref<'_>, out: Ref<'_>, n: u32) {
    e.set_pipeline(&x.k.add);
    bind(e, 0, &[a, b, out]);
    e.set_value(&n, 3);
    e.dispatch((n as u64, 1, 1), (256, 1, 1));
}

/// The shared expert on M rows into `ys`.
///
/// Upstream: prompt.zig:228  shared.
fn shared(p: &Chunk<'_>, mm: &Kernels, x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, m: u32) {
    qmm(p, mm, e, x_in, w.sh_gate_up, p.sgu, m);
    swiglu(x, e, p.sgu, p.sact, m, x.c.moe_inter);
    qmm(p, mm, e, p.sact, w.sh_down, p.ys, m);
}

/// The MoE block on M rows: shared expert, route, experts gathered by
/// expert; by rows, this Mac's halves summed in slot order and swapped.
///
/// Upstream: prompt.zig:235  moe.
#[allow(clippy::too_many_arguments)]
fn moe(p: &Chunk<'_>, pk: &Prefill, mm: &Kernels, x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, m: u32, ep: Option<&dyn Ep>) {
    let c = x.c;
    let k = x.k;
    let d = c.hidden as u64;
    let experts = c.experts;
    let n = m * c.topk;
    let out = p.streams.branch;
    let s = x.skip; // classes a profile leaves out
    use forward::Class;
    if let Some(t) = ep {
        if s & Class::EXCHANGE == 0 {
            t.begin();
        }
    } else if s & Class::SHARED == 0 {
        shared(p, mm, x, e, w, x_in, m);
    }
    if s & Class::ROUTE == 0 {
        route(p, pk, x, e, w, x_in, m);
    }
    if let Some(t) = ep {
        if s & Class::ROUTED == 0 {
            // down's fp32 partials put back in (row, slot) order for the decode's combine
            gate_up(p, mm, x, e, w, x_in, m, n);
            affine_mm::gather_to(e, &mm.mm_f32, p.act, p.sums, quant(w.down), p.offsets, p.yf, Some(p.order), n, experts);
        }
        if s & Class::EXCHANGE == 0 {
            t.send_rows(e, p.yf, p.wts, m);
        }
        if s & Class::SHARED == 0 {
            shared(p, mm, x, e, w, x_in, m);
        }
        if s & Class::COMBINE == 0 {
            t.receive_rows(e, p.ys, out, m);
        }
        return;
    }
    if s & Class::ROUTED == 0 {
        // down's rows put back in (row, slot) order for the combine
        gate_up(p, mm, x, e, w, x_in, m, n);
        affine_mm::gather_to(e, &mm.mm_bf16, p.act, p.sums, quant(w.down), p.offsets, p.yp, Some(p.order), n, experts);
    }
    if s & Class::COMBINE != 0 {
        return;
    }
    e.set_pipeline(&k.moe_combine);
    bind(e, 0, &[p.ys, p.yp, p.wts]);
    shape(e, 3, &[m, c.topk]);
    bind(e, 4, &[out]);
    e.dispatch((m as u64 * d, 1, 1), (256, 1, 1));
}

/// The route on M rows: the decode's router and top-k, pairs sorted by
/// expert (`order`: each sorted pair's index).
///
/// Upstream: prompt.zig:271  route.
fn route(p: &Chunk<'_>, pk: &Prefill, x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, m: u32) {
    let c = x.c;
    let k = x.k;
    let experts = c.experts;
    let n = m * c.topk;
    moe_route::logits(e, &k.route_logits, ROUTE_SHAPE, x_in, w.router, p.logits_r, m); // the decode's bits, any rows
    e.set_pipeline(&k.route_rows);
    bind(e, 0, &[p.logits_r, w.bias]);
    e.set_value(&c.routed_scale, 2);
    bind(e, 3, &[p.pick, p.wts]);
    e.set_value(&m, 5);
    e.dispatch((32 * m as u64, 1, 1), (256, 1, 1));
    let blocks = (n as usize).div_ceil(256);
    e.set_pipeline(pk.get("custom_kernel_tf_sort_count_uint32_t_int32_t_int32_t"));
    bind(e, 0, &[p.pick]);
    params(e, 1, &[n as i64, experts as i64]);
    bind(e, 2, &[p.counts]);
    run(e, [blocks * 256, 1, 1], [256, 1, 1]);
    e.set_pipeline(pk.get("custom_kernel_tf_sort_starts_int32_t_int32_t_int32_t_int32_t"));
    bind(e, 0, &[p.counts]);
    params(e, 1, &[n as i64, experts as i64]);
    bind(e, 2, &[p.starts, p.offsets]);
    run(e, [experts as usize, 1, 1], [experts as usize, 1, 1]);
    e.set_pipeline(pk.get("custom_kernel_tf_sort_place_uint32_t_int32_t_int32_t_uint32_t_uint32_t"));
    bind(e, 0, &[p.pick, p.starts]);
    params(e, 2, &[n as i64, experts as i64]);
    bind(e, 3, &[p.order, p.sorted]);
    run(e, [blocks * 256, 1, 1], [256, 1, 1]);
}

/// KDA layer `ki` over a chunk (glm_kda_prompt.metal) by blocks of
/// `kda_rows`: f_b and g_b on the tensor units, prep, the recurrence (from
/// the second block on, the state carried in place), the norm.
///
/// Upstream: prompt.zig:302  kdaChunk.
#[allow(clippy::too_many_arguments)]
fn kda_chunk(p: &Chunk<'_>, mm: &Kernels, x: &Ctx<'_>, e: &Encoder, ki: usize, w: &Kda<'_>, m: u32) {
    let c = x.c;
    let k = x.k;
    let l = &x.s.kda[ki];
    let cur = l.cur as usize;
    let h = c.kda_heads as u64;
    let width = c.kda_width();
    let tp = c.tp > 1; // TP2: this Mac's heads
    let pitch: u32 = c.kda_proj().next_multiple_of(64);
    let fa = 3 * width; // the projection row: q, k, v, then f_a, g_a and beta
    let mut r0: u32 = 0;
    while r0 < m {
        let rows = p.kda_rows.min(m - r0);
        let plane = rows as usize * width as usize * 2; // [rows, heads * dim] bf16
        let q = p.yf;
        let kk = q.at(plane);
        let v = kk.at(plane);
        let sy = v.at(plane);
        let g = sy.at(plane); // fp32
        let gate = g.at(2 * plane);
        let beta = gate.at(plane);
        if on(x, "kda_pre") {
            let at = r0 as usize * pitch as usize * 2; // the block's projection rows
            qmm_at(p, mm, e, p.proj.at(at + fa as usize * 2), pitch, w.f_b, sy, rows); // f_b's rows into sy's plane, read before the scan writes it
            qmm_at(p, mm, e, p.proj.at(at + (fa + c.kda_dim) as usize * 2), pitch, w.g_b, gate, rows);
            e.set_pipeline(if tp { &k.kda_prep_tp } else { &k.kda_prep });
            bind(e, 0, &[p.proj]);
            shape(e, 1, &[m, pitch, r0]);
            bind(e, 2, &[l.cs[cur], w.conv_w, sy, w.a, w.dt_bias]);
            e.set_value(&c.lower_bound, 7);
            bind(e, 8, &[q, kk, v, g, beta]);
            e.dispatch_groups((rows as u64, h / 4, 1), (128, 1, 1));
        }
        if on(x, "kda_scan") {
            e.set_pipeline(if tp { &k.kda_scan_tp } else { &k.kda_scan });
            bind(
                e,
                0,
                &[
                    q,
                    kk,
                    v,
                    g,
                    beta,
                    l.st[if r0 == 0 { cur } else { 1 - cur }],
                    l.st[1 - cur],
                    sy,
                ],
            );
            let rows_i = rows as i32;
            e.set_value(&rows_i, 8);
            e.dispatch_groups((c.kda_dim as u64 / 64, h, 1), (512, 1, 1));
        }
        if on(x, "kda_post") {
            e.set_pipeline(if tp { &k.kda_post_tp } else { &k.kda_post });
            bind(e, 0, &[sy, gate, w.o_norm]);
            e.set_value(&c.eps, 3);
            bind(e, 4, &[p.y.at(r0 as usize * width as usize * 2), p.proj]);
            shape(e, 6, &[m, pitch]); // every block writes the next chunk's conv window, the same rows
            bind(e, 7, &[l.cs[cur], l.cs[1 - cur]]);
            e.dispatch_groups((rows as u64, h, 1), (32, 1, 1));
        }
        r0 += p.kda_rows;
    }
}

/// Every row's 64 heads' latent outputs to values on the tensor units:
/// each head's value half of kv_b, one dense product of a batch.
///
/// Upstream: prompt.zig:353  unabsorb.
fn unabsorb(p: &Chunk<'_>, mm: &Kernels, x: &Ctx<'_>, e: &Encoder, w: &Mla<'_>, m: u32) {
    let c = x.c;
    let h = c.mla_heads;
    let rank = c.kv_lora;
    let per = c.nope + c.v_dim; // kv_b's rows a head: its key half, then its value half
    let mut q = w.kv_b;
    q.w = q.w.at(c.nope as usize * rank as usize / 2);
    q.s = q.s.at(c.nope as usize * (rank as usize / 64) * 2);
    q.b = q.b.at(c.nope as usize * (rank as usize / 64) * 2);
    q.n = c.v_dim;
    affine_mm::row_sums(e, &mm.mm_bf16, 64, p.att, p.sums, m * h, rank);
    affine_mm::dense_batch(
        e,
        &mm.mm_bf16,
        p.att,
        p.sums,
        quant(q),
        p.vals,
        m,
        h,
        affine_mm::Strides {
            x_row: (h * rank) as i32,
            y_row: (h * c.v_dim) as i32,
            sums_row: h as i32,
            x_batch: rank as i32,
            y_batch: c.v_dim as i32,
            sums_batch: 1,
            w_batch: per as i32,
            ..Default::default()
        },
    );
}

/// `n` rows' key lists from their index scores over every pooled block
/// they read (positions p0..), the scores on the tensor units.
///
/// Upstream: prompt.zig:368  selectKeys.
#[allow(clippy::too_many_arguments)]
fn select_keys(p: &Chunk<'_>, x: &Ctx<'_>, e: &Encoder, mi: usize, iq: Ref<'_>, iw: Ref<'_>, indices: Ref<'_>, n: u32, p0: u32) {
    let c = x.c;
    let s_stride = x.s.cap / c.kpool + 1;
    let most = (p0 + n) / c.kpool; // the last row's blocks
    e.set_pipeline(&x.k.index_scores_nax);
    bind(e, 0, &[iq, iw, x.s.mla[mi].pool, p.sscore]);
    let dims = [p0, c.qr_proj(), c.i_heads, s_stride, n];
    e.set_value(&dims, 4);
    e.dispatch_groups(
        ((most as u64).div_ceil(64), (n as u64).div_ceil(64), 1),
        (128, 1, 1),
    );
    e.set_pipeline(&x.k.index_select);
    bind(e, 0, &[p.sscore, indices]);
    let dims = [p0, c.i_topk / c.kpool, c.key_width(), s_stride, c.key_width()];
    e.set_value(&dims, 2);
    e.dispatch_groups((n as u64, 1, 1), (1024, 1, 1));
}

/// MLA layer `mi` on M rows at pos..: tensor-unit projections, the decode
/// cache writes, each row's key list in the sparse kernel.
///
/// Upstream: prompt.zig:383  mla.
#[allow(clippy::too_many_arguments)]
fn mla(p: &Chunk<'_>, mm: &Kernels, x: &Ctx<'_>, e: &Encoder, mi: usize, w: &Mla<'_>, x_in: Ref<'_>, m: u32, pos: u32) {
    let c = x.c;
    let xp: u32 = c.x_proj().next_multiple_of(64);
    let width = c.key_width();
    if on(x, "mla_proj") {
        qmm(p, mm, e, x_in, w.x_proj, p.xp, m);
        forward::rms(x, e, p.xp, w.q_norm, p.qr, m, c.q_lora, xp, c.q_lora, c.eps);
        qmm(p, mm, e, p.qr, w.qr_proj, p.qp, m);
    }
    if on(x, "mla_cache") {
        forward::mla_cache(x, e, mi, w, x_in, p.xp, xp, p.iw, m, pos);
    }
    if on(x, "mla_absorb") {
        e.set_pipeline(if c.tp > 1 { &x.k.absorb_nax_tp } else { &x.k.absorb_nax }); // the row kernel's qvm, weights in three bf16 parts
        bind(e, 0, &[w.kv_b.w, w.kv_b.s, w.kv_b.b, p.qp, p.ql]);
        let dims = [m as i32, c.qr_proj() as i32];
        e.set_value(&dims, 5);
        e.dispatch_groups(
            (c.kv_lora as u64 / 64, (m as u64).div_ceil(64), c.mla_heads as u64),
            (128, 1, 1),
        );
    }
    let mut dense: u32 = 0;
    while dense < m && pos + dense < c.i_topk {
        dense += 1;
    }
    if on(x, "mla_select") {
        if dense > 0 {
            e.set_pipeline(&x.k.dense_indices);
            bind(e, 0, &[p.indices]);
            let dims = [width, pos, dense, 0];
            e.set_value(&dims, 1);
            e.dispatch((width as u64, dense as u64, 1), (256, 1, 1));
        }
        let mut r0 = dense;
        while r0 < m {
            let sb = (SELECT_ROWS as u32).min(m - r0);
            select_keys(
                p,
                x,
                e,
                mi,
                p.qp.at((r0 as usize * c.qr_proj() as usize + (c.mla_heads * c.nope) as usize) * 2),
                p.iw.at(r0 as usize * c.i_heads as usize * 2),
                p.indices.at(r0 as usize * width as usize * 4),
                sb,
                pos + r0,
            );
            r0 += SELECT_ROWS as u32;
        }
    }
    if on(x, "mla_attn") {
        if p.sparse_nax {
            e.set_pipeline(if c.tp > 1 { &x.k.sparse_nax_tp } else { &x.k.sparse_nax });
            bind(e, 0, &[p.ql, x.s.mla[mi].keys, p.indices]);
            let scale = 1.0f32 / 16.0;
            e.set_value(&scale, 3);
            let dims = [width as i32, (pos + m) as i32, 0, 0];
            e.set_value(&dims, 4);
            bind(e, 5, &[p.att]);
            e.dispatch_groups((c.mla_heads as u64 / 16, m as u64, 1), (128, 1, 1));
        } else {
            forward::attend_indexed(x, e, mi, p.ql, p.indices, p.att, m, pos + m);
        }
    }
    if on(x, "mla_unabs") {
        unabsorb(p, mm, x, e, w, m);
    }
    if !on(x, "mla_out") {
        return;
    }
    if c.tp == 1 {
        return qmm(p, mm, e, p.vals, w.o_proj, p.streams.branch, m);
    }
    qmm_f32(p, mm, e, p.vals, w.o_proj, p.part, m); // TP2: this Mac's heads' partial, summed with the peer's
    x.ep.unwrap().reduce(e, p.part, p.streams.branch, m);
}

/// The backbone over a chunk (tokens in `ids`) at positions pos..:
/// final-normed rows into `streams.hidden`.
///
/// Upstream: prompt.zig:432  backbone.
pub fn backbone(pr: &Prompt<'_>, x: &mut Ctx<'_>, e: &Encoder, ids: Ref<'_>, m: u32, pos: u32) {
    let (p, pk, mm) = pr.parts();
    let c = x.c;
    let ss = &p.streams;
    assert!(std::ptr::eq(x.sc, ss) && m <= p.rows);
    let s = x.skip; // classes a profile leaves out
    use forward::Class;
    if s & Class::ENDS == 0 {
        forward::embed(x, e, ids, m);
    }
    let plane = m as usize * c.hidden as usize * 2; // a trace's capture points: the decode backbone's
    forward::snap(x, e, ss.h, plane);
    let mut pending = false;
    let mut ki: usize = 0;
    let mut mi: usize = 0;
    for li in 0..c.run as usize {
        let l = &x.w.layers[li];
        let hcs = l.hc.expect("a backbone layer has its hyper-connections");
        if s & Class::HC == 0 {
            forward::boundary(x, e, m, pending, Some(hcs[0]), Some(l.in_norm));
        }
        forward::snap(x, e, ss.normed, plane);
        match &l.attn {
            crate::weights::Attn::Kda(a) => {
                if s & Class::KDA == 0 {
                    if on(x, "kda_in") {
                        qmm(p, mm, e, ss.normed, a.in_proj, p.proj, m);
                    }
                    kda_chunk(p, mm, x, e, ki, a, m);
                    if c.tp > 1 {
                        // TP2: this Mac's heads' out-projection partial, summed with the peer's
                        qmm_f32(p, mm, e, p.y, a.o_proj, p.part, m);
                        x.ep.unwrap().reduce(e, p.part, ss.branch, m);
                    } else if on(x, "kda_out") {
                        qmm(p, mm, e, p.y, a.o_proj, ss.branch, m);
                    }
                }
                ki += 1;
            }
            crate::weights::Attn::Mla(a) => {
                if s & Class::MLA == 0 {
                    mla(p, mm, x, e, mi, a, ss.normed, m, pos);
                }
                mi += 1;
            }
        }
        forward::snap(x, e, ss.branch, plane);
        if s & Class::HC == 0 {
            forward::boundary(x, e, m, true, Some(hcs[1]), Some(l.post_norm));
        }
        forward::snap(x, e, ss.normed, plane);
        match &l.mlp {
            crate::weights::Mlp::Dense(d) => {
                if s & Class::DENSE == 0 {
                    qmm(p, mm, e, ss.normed, d.gate_up, p.gu, m);
                    swiglu(x, e, p.gu, p.actd, m, c.dense_inter);
                    if c.tp > 1 {
                        // TP2: this Mac's half, summed with the peer's
                        qmm_f32(p, mm, e, p.actd, d.down, p.part, m);
                        x.ep.unwrap().reduce(e, p.part, ss.branch, m);
                    } else {
                        qmm(p, mm, e, p.actd, d.down, ss.branch, m);
                    }
                }
            }
            crate::weights::Mlp::Moe(w) => {
                let ep = if c.by_rows() { x.ep } else { None };
                moe(p, pk, mm, x, e, w, ss.normed, m, ep);
            }
        }
        forward::snap(x, e, ss.branch, plane);
        pending = true;
    }
    if s & Class::HC == 0 {
        forward::boundary(x, e, m, true, None, None);
    }
    if s & Class::ENDS != 0 {
        return;
    }
    e.set_pipeline(&x.k.stream_mean);
    bind(e, 0, &[ss.x[x.xi as usize], ss.raw]);
    let dims = [c.hidden, m];
    e.set_value(&dims, 2);
    e.dispatch((c.hidden as u64, m as u64, 1), (256, 1, 1));
    forward::rms(x, e, ss.raw, x.w.norm, ss.hidden, m, c.hidden, c.hidden, c.hidden, c.eps);
    forward::snap(x, e, ss.hidden, plane);
}

/// The MTP head over M prompt rows (`h`, next tokens) at head positions
/// pos..: their cache entries only (no one reads the block's output).
///
/// Upstream: prompt.zig:494  mtp.
pub fn mtp(pr: &Prompt<'_>, x: &Ctx<'_>, e: &Encoder, h: Ref<'_>, next: Ref<'_>, m: u32, pos: u32) {
    let (p, _pk, mm) = pr.parts();
    let c = x.c;
    let d = c.hidden;
    let l = &x.w.layers[c.layers as usize];
    let mtp = x.w.mtp.expect("the head's weights");
    forward::embed_rows(x, e, next, p.m_emb, m);
    forward::rms(x, e, p.m_emb, mtp.enorm, p.m_eh, m, d, d, 2 * d, c.eps);
    forward::rms(x, e, h, mtp.hnorm, p.m_eh.at(d as usize * 2), m, d, d, 2 * d, c.eps);
    qmm(p, mm, e, p.m_eh, mtp.eh_proj, p.m_x, m);
    forward::rms(x, e, p.m_x, l.in_norm, p.m_xn, m, d, d, d, c.eps);
    let w = match &l.attn {
        crate::weights::Attn::Mla(w) => w,
        crate::weights::Attn::Kda(_) => unreachable!("the MTP layer's attention is MLA"),
    };
    qmm(p, mm, e, p.m_xn, w.x_proj, p.xp, m);
    forward::mla_cache(
        x,
        e,
        c.count_kind(crate::config::Kind::Mla) as usize,
        w,
        p.m_xn,
        p.xp,
        c.x_proj().next_multiple_of(64),
        p.iw,
        m,
        pos,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own gate: the heights pin, and the counting path counts
    /// the same bytes on the dry arena (the live `init` takes).
    #[test]
    fn the_heights_and_the_chunk_bytes_pin() {
        assert_eq!(16384, HEIGHTS[0]);
        assert_eq!(2048, HEIGHTS[4]);
        assert_eq!(MAX_ROWS, HEIGHTS[0]);
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let c = Config::default();
        let cap = 4096u32;
        let arena = Arena::new(&gpu);
        let (_decode_state, decode) = crate::state::init(&arena, &c, cap);
        let bytes = chunk_bytes(&gpu, &c, &decode, cap, 2048);
        assert!(bytes > 0);
        // and the live init takes exactly those bytes
        let k = crate::kernels::load(gpu.device()).unwrap();
        let before = arena.bytes();
        let pr = init(gpu.device(), &arena, &c, &decode, &k, cap, 2048).unwrap();
        drop(pr);
        assert_eq!(bytes, arena.bytes() - before);
    }

    /// The port's own live gate: a chunk through the prompt backbone — the
    /// tensor-unit matmuls, the sorted route, the KDA block passes, the MLA
    /// NAX absorb and sparse attention, and the MTP head's cache writes —
    /// over the real kernels and the synthetic zero checkpoint.
    #[test]
    fn a_chunk_runs_through_the_prompt_backbone() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut c = Config::default();
        crate::config::subset(&mut c, 2).unwrap();
        let dir = std::env::temp_dir().join(format!("glm-prompt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::test_checkpoint::write_checkpoint(&dir, &crate::test_checkpoint::tensors_for(&c, None, None));
        tensorfold_core::paced_read::set_wait_limit_ms(0);

        let store = crate::weights::WeightsStore::new(&gpu);
        let w = crate::weights::load(&store, dir.to_str().unwrap(), &c, 4, false).unwrap();
        let k = crate::kernels::load(gpu.device()).unwrap();
        let arena = Arena::new(&gpu);
        let cap = 4096u32;
        let (s, _decode) = crate::state::init(&arena, &c, cap);
        let rows = 64u32;
        let pr = init(gpu.device(), &arena, &c, &_decode, &k, cap, rows).unwrap();

        let pass = gpu.compute_pass();
        let enc = pass.encoder();
        {
            let mut x = Ctx::new(&k, &c, &w, &s, &pr.streams);
            let ids = pr.streams.ids;
            backbone(&pr, &mut x, &enc, ids, rows, 0);
            let hidden = pr.streams.hidden;
            let next = pr.streams.next;
            mtp(&pr, &x, &enc, hidden, next, rows, 0);
        }
        pass.submit().unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }
}
