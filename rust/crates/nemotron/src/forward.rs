//! One Nemotron-H forward over streams' row segments, encoded as
//! FusedDecode's kernels with their geometry.
//!
//! Port of `zig/src/families/nemotron/forward.zig` (360 lines), beside
//! the two files it only compiles with — `layers.zig` (482) and
//! `tree.zig` (189): the three pass `Forward` through each other, one
//! tranche (T145; the kimik3 T128+129 multi-file precedent). macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_core::row_projection;
use tensorfold_lanes::{gpu_full, Sampling};
use tensorfold_metal::Buffer;

use crate::config::Config;
use crate::kernels::Kernels;
use crate::layers::{self, RoundArgs};
use crate::state::{Cache, Pool, Scratch, MAX_ROWS};
use crate::tree;
use crate::weights::{CkTensor, Layer, Linear, Weights};

/// The command encoder and the profiler, re-exported as upstream's
/// forward module does (upstream forward.zig:16-17).
pub use crate::encoder::{Enc, Profiler};

/// K slices for an (n, k) weight: fixed by the shape, never by the row
/// count (upstream forward.zig:329 splitK — the port defines it beside
/// the scratch's part_cols, which shares the arithmetic).
pub use crate::state::split_k;

/// A plain slice's bytes (the core's `by_u32` form, generic).
pub(crate) fn bytes_of<T>(slice: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    }
}

/// Which rows the head runs on: none, each segment's last (prompt
/// chunks), or all (windows, decode steps) (upstream forward.zig:20).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    None,
    Last,
    All,
}

/// A keyed sampled draw: row r at `position + r` with the stream's
/// settings (upstream forward.zig:23).
#[derive(Clone, Copy, Debug)]
pub struct Sampled {
    pub sampling: Sampling,
    pub position: u64,
}

/// How a row is drawn: argmax (ties to the lowest id), or the keyed GPU
/// sampler (upstream forward.zig:26).
#[derive(Clone, Copy, Debug)]
pub enum Draw {
    Greedy,
    Sampled(Sampled),
}

/// Where a segment's Mamba state goes: after all its rows (prompts,
/// steps), its replayed rows (windows), or each row (upstream
/// forward.zig:29).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Full,
    Lag,
    All,
}

/// One stream's rows in a forward: its cache (its replayed rows run
/// first), the state slot it stores (-1: none), its draw (upstream
/// forward.zig:32 Seg).
#[derive(Clone)]
pub struct Seg<'a> {
    pub rows: usize,
    pub cache: &'a Cache,
    pub store: Store,
    pub slot: i32,
    pub slots: &'a [i32],
    /// a tree's rows: each row's parent row (-1: after the replayed rows)
    pub parents: Option<&'a [i32]>,
    pub draw: Draw,
    /// its kv write and attention dims written on the GPU (a GPU-side
    /// round)
    pub gpu: Option<layers::GpuArgs>,
    /// its rows a tree whose tables and dims the GPU writes (a GPU-side
    /// round)
    pub gpu_tree: Option<tree::GpuTree>,
}

/// The kernels' 8-i32 padding form of a dims row (upstream forward.zig:44
/// ints8 — the tables pad to 8 elements).
pub fn ints8(values: &[i32]) -> [i32; 8] {
    let mut out = [0i32; 8];
    let n = values.len();
    assert!(n <= 8, "ints8 pads to 8, got {n}");
    out[..n].copy_from_slice(values);
    out
}

/// One Nemotron-H forward (upstream forward.zig:50).
pub struct Forward<'a> {
    pub c: Config,
    pub k: &'a Kernels,
    pub w: &'a Weights,
    /// The pass's scratch — upstream `s: *st.Scratch` (forward.zig:54).
    /// The port keeps the pointer: the pass writes the scratch mid-walk
    /// (the tree tables' host writes, tree.rs's tables) while reading it
    /// everywhere else through `scratch()`.
    pub s: *mut Scratch,
    pub pool: &'a Pool,
    /// routed experts' (rows, simdgroups) variant: 0 generated, i:
    /// kernels.geometries[i - 1] (upstream forward.zig:56)
    pub geometry: usize,
    /// routed experts' member rows a pass (2 or 4: the shared-unpack
    /// kernels; 0: one at a time) (upstream forward.zig:57)
    pub members: usize,
    /// a GPU-side round's Mamba tables and routed rows, written on the
    /// GPU (one segment) (upstream forward.zig:58)
    pub round: Option<RoundArgs>,
}

impl<'a> Forward<'a> {
    /// The pass's defaults: no expert geometry, no member rows, no
    /// GPU-side round (upstream's struct-literal defaults).
    pub fn new(
        c: Config,
        k: &'a Kernels,
        w: &'a Weights,
        s: &mut Scratch,
        pool: &'a Pool,
    ) -> Forward<'a> {
        Forward {
            c,
            k,
            w,
            s,
            pool,
            geometry: 0,
            members: 0,
            round: None,
        }
    }

    /// The pass's scratch, read (the two writes cite their sites: tree.rs
    /// tables and the MoE probe's counter).
    pub(crate) fn scratch(&self) -> &Scratch {
        unsafe { &*self.s }
    }

    /// The rows padded to 16 (upstream forward.zig:60 mp).
    pub fn mp(rows: usize) -> usize {
        16 * rows.div_ceil(16)
    }

    /// The coop kernels' two dims: the rows, then their pad (upstream
    /// forward.zig:64 mdims).
    pub fn mdims(rows: usize) -> [i32; 8] {
        ints8(&[rows as i32, Self::mp(rows) as i32])
    }

    /// lane_qmm's coop kernel for this projection shape and row count
    /// (key: in, out, down, qkv, head, eh, draft) (upstream
    /// forward.zig:69 coop).
    #[allow(clippy::too_many_arguments)]
    pub fn coop(
        &self,
        e: &mut Enc,
        key: &str,
        lin: &Linear,
        x: &Buffer,
        x_off: usize,
        xs: &Buffer,
        y: &Buffer,
        rows: usize,
    ) {
        if self.row_call(e, lin, x, x_off, y, 0, rows, false) {
            return;
        }
        let m = Self::mp(rows);
        let block = if m <= 32 { m } else { 32 };
        let tmr = block / 16;
        let edge = u8::from(m % block != 0);
        let sk = split_k(lin.n, lin.k);
        // the partials fit this scratch's rows (a prompt chunk of up to
        // 128 rows takes the one-pass kernel)
        if splits(key) && sk > 1 && split_on() && m <= Self::mp(self.scratch().rows) {
            return self.coop_split(e, key, lin, x, x_off, xs, y, rows, sk);
        }
        let name = format!("coop_{key}_{tmr}_{edge}");
        e.pipe(self.k.get(&name));
        e.buf(x, x_off, 0);
        e.buf(xs, 0, 1);
        e.buf(&lin.w, 0, 2);
        e.buf(&lin.sbt, 0, 3);
        e.bytes(&Self::mdims(rows), 4);
        e.buf(y, 0, 5);
        e.run(
            [lin.n / 64 * 64 * sk, m.div_ceil(block), 1],
            [64 * sk, 1, 1],
        );
    }

    /// The core's row kernels on a chip without tensor units (the
    /// projection in its row layout); false on the tensor path (upstream
    /// forward.zig:92 rowCall).
    #[allow(clippy::too_many_arguments)]
    pub fn row_call(
        &self,
        e: &mut Enc,
        lin: &Linear,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        rows: usize,
        relu2: bool,
    ) -> bool {
        let Some(w) = &lin.rows else { return false };
        let Some(p) = &self.k.rows else { return false };
        let c = row_projection::call(p, w, rows, relu2).expect("the row projection's shape");
        e.pipe(&c.pipeline);
        e.buf(x, x_off, 0);
        e.buf(&w.w, w.w_off, 1);
        e.buf(&w.scales, w.s_off, 2);
        e.buf(&w.biases, w.b_off, 3);
        e.bytes(&c.dims, 4);
        e.buf(y, y_off, 5);
        e.run([c.groups * c.threads, 1, 1], [c.threads, 1, 1]);
        true
    }

    /// The same coop math with each K slice its own threadgroup (more
    /// threadgroups than cores), summed in slice order (upstream
    /// forward.zig:108 coopSplit).
    #[allow(clippy::too_many_arguments)]
    fn coop_split(
        &self,
        e: &mut Enc,
        key: &str,
        lin: &Linear,
        x: &Buffer,
        x_off: usize,
        xs: &Buffer,
        y: &Buffer,
        rows: usize,
        sk: usize,
    ) {
        self.coop_parts(e, key, lin, x, x_off, xs, rows, sk);
        e.pipe(self.k.get("tf_coop_combine"));
        e.buf(&self.scratch().part, 0, 0);
        e.bytes(
            &ints8(&[lin.n as i32, rows as i32, Self::mp(rows) as i32, sk as i32]),
            1,
        );
        e.buf(y, 0, 2);
        e.run([lin.n, rows, 1], [lin.n.min(256), 1, 1]);
    }

    /// coopSplit's partials alone (scratch.part [sk, MP, N]), for a
    /// kernel that sums them itself (upstream forward.zig:118 coopParts).
    #[allow(clippy::too_many_arguments)]
    pub fn coop_parts(
        &self,
        e: &mut Enc,
        key: &str,
        lin: &Linear,
        x: &Buffer,
        x_off: usize,
        xs: &Buffer,
        rows: usize,
        sk: usize,
    ) {
        let m = Self::mp(rows);
        let block = if m <= 32 { m } else { 32 };
        let tmr = block / 16;
        let edge = u8::from(m % block != 0);
        let name = format!("coop_{key}_{tmr}_{edge}_sk");
        e.pipe(self.k.get(&name));
        e.buf(x, x_off, 0);
        e.buf(xs, 0, 1);
        e.buf(&lin.w, 0, 2);
        e.buf(&lin.sbt, 0, 3);
        e.bytes(&Self::mdims(rows), 4);
        e.buf(&self.scratch().part, 0, 5);
        e.run(
            [lin.n / 64 * 64, m.div_ceil(block), sk],
            [64, 1, 1],
        );
    }

    /// Whether coop() splits this projection's K slices at `rows` rows
    /// (and how many) (upstream forward.zig:135 splitsAt).
    #[allow(clippy::too_many_arguments)]
    pub fn splits_at(&self, key: &str, lin: &Linear, rows: usize) -> usize {
        let sk = split_k(lin.n, lin.k);
        if splits(key) && sk > 1 && split_on() && Self::mp(rows) <= Self::mp(self.scratch().rows) {
            return sk;
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn xsum(
        &self,
        e: &mut Enc,
        key: &str,
        k: usize,
        x: &Buffer,
        x_off: usize,
        xs: &Buffer,
        rows: usize,
    ) {        e.pipe(self.k.get(key));
        e.buf(x, x_off, 0);
        e.bytes(&Self::mdims(rows), 1);
        e.buf(xs, 0, 2);
        e.run([k / 64, Self::mp(rows), 1], [(k / 64).min(256), 1, 1]);
    }

    /// Embedding to the final norm over the segments' rows (ids in
    /// segment order), into scratch.x and scratch.xs (upstream
    /// forward.zig:149 body).
    #[allow(clippy::too_many_arguments)]
    pub fn body(&self, e: &mut Enc, segs: &[Seg], ids: &Buffer, ids_off: usize) {
        let c = &self.c;
        let s = self.scratch();
        let d = c.hidden;
        let mut rows = 0usize;
        for g in segs {
            rows += g.rows;
        }
        assert!(rows >= 1 && rows <= s.rows, "a forward's rows {rows}");
        self.embed(e, rows, ids, ids_off, &s.h);
        self.rms(e, rows, &s.h, 0, d, &self.w.norms[0], &s.x, 0, d);
        self.xsum(e, "xsum_2688", d, &s.x, 0, &s.xs, rows);
        let t = layers::Tables::of(segs);
        let mut deepest = 0usize;
        for g in segs {
            if let Some(pp) = g.parents {
                assert!(segs.len() == 1, "a tree's rows take the forward alone");
                // the pass's host-side tables write, through the pass's
                // scratch pointer (tree.rs tables)
                deepest = unsafe { tree::tables(self.s, pp) };
            }
        }
        let (mut mamba, mut attention) = (0usize, 0usize);
        for i in 0..c.layers {
            let next = if i + 1 < c.layers {
                &self.w.norms[i + 1]
            } else {
                &self.w.norm_f
            };
            match &self.w.layers[i] {
                Layer::Mamba(m) => {
                    layers::mamba(self, e, m, mamba, &t, rows);
                    self.norm(e, &s.delta, next, rows, c.eps);
                    mamba += 1;
                }
                Layer::Moe(m) => layers::moe(self, e, m, next, rows, c.eps),
                Layer::Attention(a) => {
                    let kvs: Vec<layers::Kvs> = segs
                        .iter()
                        .map(|g| layers::Kvs {
                            kv: g.cache.kv[attention].clone(),
                            len: g.cache.len,
                            rows: g.rows,
                            tree: g.parents.is_some() || g.gpu_tree.is_some(),
                            deepest,
                            write: None,
                            tables: 0,
                            gpu: g.gpu.clone(),
                            gpu_tree: g.gpu_tree.clone(),
                            layer: attention,
                        })
                        .collect();
                    layers::attention(self, e, a, &kvs, rows);
                    self.norm(e, &s.delta, next, rows, c.eps);
                    attention += 1;
                }
            }
        }
    }

    /// The head and draws over each segment's last row (`.last`) or all
    /// rows, tokens consecutive from `out_off` (upstream forward.zig:188
    /// draw).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, e: &mut Enc, segs: &[Seg], head: Head, out: &Buffer, out_off: usize) {
        let s = self.scratch();
        let d = self.c.hidden;
        let (mut at, mut put) = (0usize, out_off);
        for g in segs {
            match head {
                Head::None => {}
                Head::Last => {
                    let off = (at + g.rows - 1) * d * 2;
                    self.xsum(e, "xsum_2688", d, &s.x, off, &s.hx, 1);
                    self.coop(e, "head", &self.w.head, &s.x, off, &s.hx, &s.logits, 1);
                    self.pick(e, 1, self.c.vocab, None, g.draw, out, put);
                    put += 4;
                }
                Head::All => {}
            }
            at += g.rows;
        }
        if head != Head::All {
            return;
        }
        self.coop(e, "head", &self.w.head, &s.x, 0, &s.xs, &s.logits, at);
        let mut at = 0usize;
        for g in segs {
            self.pick_at(e, g.rows, self.c.vocab, at, None, g.draw, out, put);
            put += 4 * g.rows;
            at += g.rows;
        }
    }

    /// Each row of scratch.logits drawn: argmax, or the keyed sampler at
    /// the row's position (ids through `map`) (upstream forward.zig:218
    /// pick).
    #[allow(clippy::too_many_arguments)]
    pub fn pick(
        &self,
        e: &mut Enc,
        rows: usize,
        vocab: usize,
        map: Option<&Buffer>,
        how: Draw,
        out: &Buffer,
        out_off: usize,
    ) {
        self.pick_at(e, rows, vocab, 0, map, how, out, out_off);
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_at(
        &self,        e: &mut Enc,
        rows: usize,
        vocab: usize,
        row0: usize,
        map: Option<&Buffer>,
        how: Draw,
        out: &Buffer,
        out_off: usize,
    ) {
        let logits_off = row0 * vocab * 2;
        match how {
            Draw::Greedy => {
                e.pipe(self.k.get("tf_argmax_bf16"));
                e.buf(&self.scratch().logits, logits_off, 0);
                e.buf(out, out_off, 1);
                e.bytes(&(vocab as u32), 2);
                e.buf(map.unwrap_or(out), 0, 3);
                e.bytes(&u32::from(map.is_some()), 4);
                e.run([1024 * rows, 1, 1], [1024, 1, 1]);
            }
            Draw::Sampled(d) => self.sample(e, rows, vocab, logits_off, map, d, out, out_off),
        }
    }

    /// tf_gpu_sample over `rows` rows (tf_sample_full past its 1,024
    /// candidates): a 1024-thread threadgroup a row (upstream
    /// forward.zig:239 sample).
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        e: &mut Enc,
        rows: usize,
        vocab: usize,
        logits_off: usize,
        map: Option<&Buffer>,
        d: Sampled,
        out: &Buffer,
        out_off: usize,
    ) {
        let mut seeds = [0u32; 2 * MAX_ROWS];
        let mut positions = [0u32; MAX_ROWS];
        let mut cfgs = [0f32; 4 * MAX_ROWS];
        let mut caps = [0u32; MAX_ROWS];
        let t = d.sampling;
        for r in 0..rows {
            seeds[2 * r] = t.seed as u32;
            seeds[2 * r + 1] = (t.seed >> 32) as u32;
            positions[r] = (d.position + r as u64) as u32;
            cfgs[4 * r] = (1.0 / t.temperature.max(1e-6)) as f32;
            cfgs[4 * r + 1] = t.top_p as f32;
            cfgs[4 * r + 2] = 20.0;
            cfgs[4 * r + 3] = t.min_log() as f32;
            caps[r] = t.top_k;
        }
        let n = rows.max(8);
        let whole = gpu_full::full_vocabulary(t);
        if whole {
            e.pipe(self.k.get(if map.is_some() {
                "tf_sample_full_ids"
            } else {
                "tf_sample_full"
            }));
        } else {
            e.pipe(self.k.get(if map.is_some() { "sample_ids" } else { "sample" }));
        }
        e.buf(&self.scratch().logits, logits_off, 0);
        e.e.set_bytes(1, bytes_of(&seeds[..2 * n]));
        e.e.set_bytes(2, bytes_of(&positions[..n]));
        e.e.set_bytes(3, bytes_of(&cfgs[..4 * n]));
        e.e.set_bytes(4, bytes_of(&caps[..n]));
        if whole {
            e.buf(out, out_off, 5);
            e.buf(map.unwrap_or(out), 0, 6);
            e.bytes(&(vocab as u32), 7);
        } else if let Some(m) = map {
            e.buf(m, 0, 5);
            e.buf(out, out_off, 6);
        } else {
            e.buf(out, out_off, 5);
        }
        e.run([1024 * rows, 1, 1], [1024, 1, 1]);
    }

    /// The embedding rows of the token ids at `ids` + `ids_off` into
    /// `out` [rows, D] (upstream forward.zig:277 embed).
    #[allow(clippy::too_many_arguments)]
    pub fn embed(&self, e: &mut Enc, rows: usize, ids: &Buffer, ids_off: usize, out: &Buffer) {
        let d = self.c.hidden;
        e.pipe(self.k.get("tf_embed_q4"));
        e.buf(ids, ids_off, 0);
        e.buf(&self.w.embed[0].buffer, self.w.embed[0].offset, 1);
        e.buf(&self.w.embed[1].buffer, self.w.embed[1].offset, 2);
        e.buf(&self.w.embed[2].buffer, self.w.embed[2].offset, 3);
        e.buf(out, 0, 4);
        e.bytes(&(d as u32), 5);
        e.run([d / 2, rows, 1], [256, 1, 1]);
    }

    /// MLX's RMS norm of `rows` rows of D (`stride` and `out_stride`
    /// elements apart) with weight `w` (upstream forward.zig:290 rms).
    #[allow(clippy::too_many_arguments)]
    pub fn rms(
        &self,
        e: &mut Enc,
        rows: usize,
        x: &Buffer,
        x_off: usize,
        stride: usize,
        w: &CkTensor,
        out: &Buffer,
        out_off: usize,
        out_stride: usize,
    ) {
        let d = self.c.hidden;
        let threads = (d / 4).div_ceil(32) * 32;
        e.pipe(self.k.get("tf_rms_mlx"));
        e.buf(x, x_off, 0);
        e.buf(&w.buffer, w.offset, 1);
        e.buf(out, out_off, 2);
        e.bytes(&self.c.eps, 3);
        e.bytes(&(d as u32), 4);
        e.bytes(&1u32, 5);
        e.bytes(&[stride as u32, out_stride as u32], 6);
        e.run([threads * rows, 1, 1], [threads, 1, 1]);
    }

    /// Residual add of `delta` into h, the next input norm (`next`), and
    /// its 64-group sums into xs (upstream forward.zig:305 norm).
    pub fn norm(&self, e: &mut Enc, delta: &Buffer, next: &CkTensor, rows: usize, eps: f32) {
        let s = self.scratch();
        e.pipe(self.k.get("add_norm_xs"));
        e.buf(&s.h, 0, 0);
        e.buf(delta, 0, 1);
        e.buf(&next.buffer, next.offset, 2);
        e.bytes(&eps, 3);
        e.bytes(&Self::mdims(rows), 4);
        e.buf(&s.h, 0, 5);
        e.buf(&s.x, 0, 6);
        e.buf(&s.xs, 0, 7);
        e.run([896 * Self::mp(rows), 1, 1], [896, 1, 1]);
    }

    /// u32 rows of `src` from `src_off` into `dst` at `dst_off` (window
    /// ids into a shared round's ids) (upstream forward.zig:320 copyIds).
    pub fn copy_ids(
        &self,
        e: &mut Enc,
        src: &Buffer,
        src_off: usize,
        dst: &Buffer,
        dst_off: usize,
        n: usize,
    ) {
        e.pipe(self.k.get("tf_copy_u32"));
        e.buf(src, src_off, 0);
        e.buf(dst, dst_off, 1);
        e.run([n, 1, 1], [64, 1, 1]);
    }
}

/// Projections whose 64-column tiles are too few to fill the GPU, so
/// forward.coop splits their K slices (upstream forward.zig:346 splits).
fn splits(key: &str) -> bool {
    matches!(key, "in" | "out" | "eh")
}

/// TF_COOP_SPLIT=0 keeps one threadgroup a column tile, as the Python
/// engine dispatches (upstream forward.zig:351-360 split_mode/splitOn).
fn split_on() -> bool {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0 unread, 1 on, 2 off
    use std::sync::atomic::Ordering;
    match MODE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = !matches!(std::env::var("TF_COOP_SPLIT"), Ok(v) if v.starts_with('0'));
            MODE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Upstream: forward.zig:336-343 — split_k matches the Python shapes.
#[test]
fn split_k_matches_the_python_shapes() {
    assert_eq!(4, split_k(10304, 2688));
    assert_eq!(8, split_k(2688, 4096));
    assert_eq!(4, split_k(2688, 3712));
    assert_eq!(4, split_k(4608, 2688));
    assert_eq!(1, split_k(131072, 2688));
    assert_eq!(4, split_k(3712, 2688));
}

/// The pass's every kernel key resolves — the coop projections' variants
/// per key (one-pass, then the split forms only for the narrow in/out/eh
/// projections), every group-norm size, the routed experts' geometries
/// and member forms, the attention partials by tile, and the literals.
///
/// Upstream resolves these at compile time (kernels.zig's index
/// @compileError); the port's live gate: a full load, then each key.
#[test]
fn the_pass_s_every_kernel_key_resolves() {
    let Some(gpu) = tensorfold_metal::Gpu::open() else {
        eprintln!("no gpu; the kernel-key test skips");
        return;
    };
    let k = crate::kernels::load(gpu.device()).expect("the kernels load");
    let mut keys: Vec<String> = Vec::new();
    // the pass's literals across forward, layers and tree
    for key in [
        "tf_coop_combine",
        "xsum_2688",
        "xsum_4096",
        "tf_argmax_bf16",
        "tf_embed_q4",
        "tf_rms_mlx",
        "add_norm_xs",
        "tf_copy_u32",
        "tf_tree_conv",
        "tf_tree_scan",
        "router",
        "route",
        "route_group",
        "add_norm_moe_xs",
        "expert_up",
        "expert_down",
        "up_relu2_1_0",
        "up_relu2_2_0",
        "up_relu2_2_1",
        "tf_residual",
        "tf_train_lora_in",
        "tf_train_gate",
        "tf_train_lora_out",
        "tf_attn_q",
        "tf_attn_out",
        "attn_merge",
        "tf_kv_write",
        "tf_tree_tail",
        "tf_tree_merge",
        "tf_kv_compact",
        "tf_gather_rows",
        "tf_sample_full",
        "tf_sample_full_ids",
        "sample",
        "sample_ids",
    ] {
        keys.push(key.into());
    }
    // coop(): every projection key's one-pass variants; coop_split() only
    // reaches the split variants of the narrow projections (splits())
    for key in ["in", "out", "down", "qkv", "head", "eh", "draft"] {
        for (tmr, edge) in [(1, 0), (2, 0), (2, 1)] {
            keys.push(format!("coop_{key}_{tmr}_{edge}"));
        }
    }
    for key in ["in", "out", "eh"] {
        for (tmr, edge) in [(1, 0), (2, 0), (2, 1)] {
            keys.push(format!("coop_{key}_{tmr}_{edge}_sk"));
        }
    }
    for n in [16, 32, 48, 64, 80, 96, 112, 128] {
        keys.push(format!("group_norm_xs_{n}"));
    }
    for g in crate::kernels::GEOMETRIES {
        keys.push(format!("tf_xup_{}_{}", g[0], g[1]));
        keys.push(format!("tf_xdown_{}_{}", g[0], g[1]));
    }
    for name in [
        "tf_xup_w3",
        "tf_xdown_w3",
        "tf_xup_rows2",
        "tf_xdown_rows2",
        "tf_xup_rows4",
        "tf_xdown_rows4",
    ] {
        keys.push(name.into());
    }
    for tiles in 1..=16 {
        keys.push(format!("attn_partial_{tiles}"));
    }
    for key in &keys {
        k.get(key);
    }
}
