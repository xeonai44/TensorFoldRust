//! A window of 1-16 consecutive rows through GLM-5.3-Flash on one serial
//! encoder, each op in the Python family's decode arithmetic.
//!
//! Port of `zig/src/families/glm/forward.zig` (508 lines). The context is
//! `Clone` where upstream copies it (`withState`); the state's mutations
//! (positions, the KDA slot flips) are `&mut State` methods called between
//! encodes, where upstream mutates through `*State`.

use tensorfold_core::hc as hc_core;
use tensorfold_core::moe_route;
use tensorfold_metal::{Encoder, Pipeline};

use crate::config::{self, Config, Kind};

/// One stream's rows in a shared window: its caches, its first row, its
/// rows and the position of the first.
///
/// Upstream: forward.zig:36  Seg.
#[derive(Clone, Copy)]
pub struct Seg<'a> {
    pub s: &'a State<'a>,
    pub row0: u32,
    pub rows: u32,
    pub pos: u32,
}
use crate::ep::Ep;
use crate::kernels::{Kernels, HC_SHAPE, IGATE_SHAPE};
use crate::state::{Scratch, State};
use crate::weights::{Mla as WMla, Q4, Ref, Weights, Hc as WHc};

/// The MoE block (`moe.rs`, upstream `moe.zig`'s `moe` re-exported here).
pub use crate::moe::moe;

/// Upstream: forward.zig:16  Ctx.
#[derive(Clone)]
pub struct Ctx<'a> {
    pub k: &'a Kernels,
    pub c: &'a Config,
    pub w: &'a Weights<'a>,
    pub s: &'a State<'a>,
    pub sc: &'a Scratch<'a>,
    /// which stream buffer holds the streams now (upstream's `u1`)
    pub xi: u8,
    /// a capture: each sublayer's input and output appended here
    /// (glm_ref.py's order)
    pub dump: Option<Ref<'a>>,
    pub dump_at: usize,
    /// a one-row trace: each capture point appends only this row
    pub dump_row: Option<u32>,
    /// expert parallel: this Mac computes its routed experts' picks and
    /// swaps them with the peer's
    pub ep: Option<&'a dyn Ep>,
    /// a profile's knock-outs: launch classes left out (Class bits)
    pub skip: u32,
    /// a profile's knock-outs by launch (Part bits)
    pub pskip: u32,
    /// the core route (two launches); false: the Python family's cast,
    /// router and top-k
    pub fused_route: bool,
    /// the MTP head's tokens: the vocabulary's first this many
    pub draft_vocab: u32,
    /// the MTP head's logits row in m_logits (a rank log keeps each
    /// depth's in its own row)
    pub m_row: u32,
    /// a shared window's streams in row order (empty: every row is `s`'s)
    pub segs: &'a [Seg<'a>],
}

impl<'a> Ctx<'a> {
    pub fn new(
        k: &'a Kernels,
        c: &'a Config,
        w: &'a Weights<'a>,
        s: &'a State<'a>,
        sc: &'a Scratch<'a>,
    ) -> Ctx<'a> {
        Ctx {
            k,
            c,
            w,
            s,
            sc,
            xi: 0,
            dump: None,
            dump_at: 0,
            dump_row: None,
            ep: None,
            skip: 0,
            pskip: 0,
            fused_route: true,
            draft_vocab: 154880,
            m_row: 0,
            segs: &[],
        }
    }

    /// The context reading segment `g`'s caches.
    ///
    /// Upstream: forward.zig:46  withState.
    fn with_state(&self, g: Seg<'a>) -> Ctx<'a> {
        let mut y = self.clone();
        y.s = g.s;
        y.segs = &[];
        y
    }
}

/// The window's streams: the context's segments, or every row as `s`'s
/// from `pos`.
///
/// Upstream: forward.zig:39  segments — the caller's one-slot out lives
/// through the loop.
fn segments<'a>(
    x: &Ctx<'a>,
    rows: u32,
    pos: u32,
    one: &'a mut Option<Seg<'a>>,
) -> &'a [Seg<'a>] {
    if !x.segs.is_empty() {
        return x.segs;
    }
    *one = Some(Seg { s: x.s, row0: 0, rows, pos });
    one.as_slice()
}

/// Single launches (or tight groups) for a profile that times each alone.
///
/// Upstream: forward.zig:54  Part — the comptime `bit` becomes the port's
/// table lookup (a missing part is a porting bug; the pure test checks
/// every name resolves).
pub struct Part;

impl Part {
    pub const NAMES: [&'static str; 29] = [
        "hc_expand",
        "hc_mix",
        "kda_in",
        "kda_step",
        "kda_out",
        "mla_proj",
        "mla_cache",
        "mla_absorb",
        "mla_select",
        "mla_attn",
        "mla_unabs",
        "mla_out",
        "r_cast",
        "r_router",
        "r_topk",
        "x_locpost",
        "x_pack",
        "x_unpack",
        "e_gateup",
        "e_down",
        "s_gateup",
        "s_down",
        "combine",
        "dense",
        "head_qmv",
        "head_argmax",
        "kda_pre",
        "kda_scan",
        "kda_post",
    ];

    /// Upstream: forward.zig:56  `bit(name)`.
    pub fn bit(name: &str) -> u32 {
        for (i, n) in Self::NAMES.iter().enumerate() {
            if *n == name {
                return 1u32 << i;
            }
        }
        panic!("no part {name}")
    }
}

/// Upstream: forward.zig:62  `on`.
pub fn on(x: &Ctx<'_>, part: &str) -> bool {
    x.pskip & Part::bit(part) == 0
}

/// Launch classes for a profile's knock-outs.
///
/// Upstream: forward.zig:67  Class.
pub struct Class;

impl Class {
    pub const HC: u32 = 1 << 0;
    pub const KDA: u32 = 1 << 1;
    pub const MLA: u32 = 1 << 2;
    pub const DENSE: u32 = 1 << 3;
    pub const ROUTE: u32 = 1 << 4;
    pub const ROUTED: u32 = 1 << 5;
    pub const SHARED: u32 = 1 << 6;
    pub const EXCHANGE: u32 = 1 << 7;
    pub const COMBINE: u32 = 1 << 8;
    pub const HEAD: u32 = 1 << 9;
    pub const MTP: u32 = 1 << 10;
    /// embedding, final mean and norm
    pub const ENDS: u32 = 1 << 11;
    pub const NAMES: [&'static str; 12] = [
        "hc", "kda", "mla", "dense", "route", "routed", "shared", "exchange", "combine",
        "head", "mtp", "ends",
    ];
}

/// Append `bytes` of `src` to the capture (a u32 copy).
///
/// Upstream: forward.zig:84  snap.
pub fn snap(x: &mut Ctx<'_>, e: &Encoder, src: Ref<'_>, plane: usize) {
    let Some(d) = x.dump else {
        return;
    };
    let row_bytes = x.c.hidden as usize * 2; // every capture point is a [rows, hidden] bf16 plane
    let from = match x.dump_row {
        Some(r) => src.at(r as usize * row_bytes),
        None => src,
    };
    let bytes = if x.dump_row.is_some() { row_bytes } else { plane };
    let n: u32 = (bytes / 4) as u32;
    e.set_pipeline(&x.k.copy_u32);
    bind(e, 0, &[from, d.at(x.dump_at)]);
    e.set_value(&n, 2);
    e.dispatch((n as u64, 1, 1), (256, 1, 1));
    x.dump_at += bytes;
}

/// Upstream: forward.zig:97  Rows.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rows {
    pub rows: i32,
    pub width: i32,
    pub x_stride: i32,
    pub y_stride: i32,
    pub eps: f32,
}

/// Upstream: forward.zig:98  ScoreArgs.
#[repr(C)]
#[derive(Clone, Copy)]
struct ScoreArgs {
    p0: u32,
    q_stride: u32,
    w_stride: u32,
    s_stride: u32,
    rows: u32,
}

/// Upstream: forward.zig:99  SelectArgs.
#[repr(C)]
#[derive(Clone, Copy)]
struct SelectArgs {
    p0: u32,
    top: u32,
    width: u32,
    s_stride: u32,
    i_stride: u32,
}

/// Upstream: forward.zig:101  bind.
pub fn bind(e: &Encoder, first: usize, refs: &[Ref<'_>]) {
    for (i, r) in refs.iter().enumerate() {
        e.set_buffer(r.buf, r.off, first + i);
    }
}

/// Upstream: forward.zig:105  shape — the dims as i32s inline.
pub fn shape(e: &Encoder, index: usize, dims: &[u32]) {
    let v: Vec<i32> = dims.iter().map(|&d| d as i32).collect();
    // SAFETY: the dims' own bytes, sent inline.
    let bytes = unsafe {
        std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4)
    };
    e.set_bytes(index, bytes);
}

/// Upstream: forward.zig:111  size.
pub fn size(w: usize, h: usize, d: usize) -> (u64, u64, u64) {
    (w as u64, h as u64, d as u64)
}

/// x [rows, K] through a 4-bit matrix: qmv_rows, MLX's one-row qmv_fast
/// sums for every row.
///
/// Upstream: forward.zig:116  qmv.
pub fn qmv(_x: &Ctx<'_>, e: &Encoder, pipe: &Pipeline, in_: Ref<'_>, q: Q4<'_>, out: Ref<'_>, rows: u32) {
    e.set_pipeline(pipe);
    bind(e, 0, &[in_, q.w, q.s, q.b, out]);
    e.dispatch(
        (32 * rows as u64, q.n as u64 / 4, 1),
        (32 * rows as u64, 1, 1),
    );
}

/// MLX's RMSNorm on rows of `width` (its threadgroup: 4 values a thread,
/// whole simdgroups).
///
/// Upstream: forward.zig:124  rms.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn rms(
    x: &Ctx<'_>,
    e: &Encoder,
    in_: Ref<'_>,
    w: Ref<'_>,
    out: Ref<'_>,
    rows: u32,
    width: u32,
    x_stride: u32,
    y_stride: u32,
    eps: f32,
) {
    e.set_pipeline(&x.k.rms);
    bind(e, 0, &[in_, w, out]);
    let args = Rows {
        rows: rows as i32,
        width: width as i32,
        x_stride: x_stride as i32,
        y_stride: y_stride as i32,
        eps,
    };
    e.set_value(&args, 3);
    e.dispatch_groups(
        (rows as u64, 1, 1),
        ((width.div_ceil(4) + 31).div_ceil(32) as u64 * 32, 1, 1),
    );
}

/// Upstream: forward.zig:131  scale.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn scale(
    x: &Ctx<'_>,
    e: &Encoder,
    in_: Ref<'_>,
    out: Ref<'_>,
    rows: u32,
    width: u32,
    x_stride: u32,
    y_stride: u32,
    factor: f32,
) {
    e.set_pipeline(&x.k.scale);
    bind(e, 0, &[in_, out]);
    let args = Rows {
        rows: rows as i32,
        width: width as i32,
        x_stride: x_stride as i32,
        y_stride: y_stride as i32,
        eps: factor,
    };
    e.set_value(&args, 2);
    e.dispatch(
        (width as u64, rows as u64, 1),
        (width.min(256) as u64, 1, 1),
    );
}

/// The window's tokens (`ids`, u32) as embedding rows in all four streams.
///
/// Upstream: forward.zig:139  embed.
pub fn embed(x: &mut Ctx<'_>, e: &Encoder, ids: Ref<'_>, rows: u32) {
    let sc = x.sc;
    let d = x.c.hidden;
    embed_rows(x, e, ids, sc.h, rows);
    e.set_pipeline(&x.k.streams);
    bind(e, 0, &[sc.h, sc.x[0]]);
    let dims = [d, rows];
    e.set_value(&dims, 2);
    e.dispatch((d as u64, rows as u64, 1), (256, 1, 1));
    x.xi = 0;
}

/// Upstream: forward.zig:150  embedRows.
pub fn embed_rows(x: &Ctx<'_>, e: &Encoder, ids: Ref<'_>, out: Ref<'_>, rows: u32) {
    let q = x.w.embed;
    e.set_pipeline(&x.k.embed);
    bind(e, 0, &[ids, q.w, q.s, q.b]);
    shape(e, 4, &[x.c.hidden]);
    bind(e, 5, &[out]);
    e.dispatch((x.c.hidden as u64 / 2, rows as u64, 1), (256, 1, 1));
}

/// A block boundary: the pending branch into the streams, then (with `hc`)
/// the next block's mix, split and norm (core/hc.zig).
///
/// Upstream: forward.zig:160  boundary.
pub fn boundary(x: &mut Ctx<'_>, e: &Encoder, rows: u32, pending: bool, hc: Option<WHc<'_>>, norm: Option<Ref<'_>>) {
    let sc = x.sc;
    let k = x.k;
    let Some(h) = hc else {
        // the last boundary: the pending branch written into the streams alone
        if pending && on(x, "hc_expand") && hc_core::in_place(sc.x[0], sc.x[1]) {
            hc_core::expand_in_place(e, &k.hc_core, HC_SHAPE, rows, sc.x[0], sc.branch, sc.post, sc.comb);
        } else if pending && on(x, "hc_expand") {
            e.set_pipeline(&k.hc_expand_10);
            bind(e, 0, &[sc.x[x.xi as usize], sc.branch, sc.post, sc.comb]);
            e.set_value(&x.c.eps, 4);
            bind(e, 5, &[sc.x[(1 - x.xi) as usize], sc.inv, sc.z]);
            e.dispatch((1024 * rows as u64, 1, 1), (1024, 1, 1));
        }
        if pending {
            x.xi = 1 - x.xi;
        }
        return;
    };
    if on(x, "hc_mix") {
        let b = hc_core::Boundary {
            x_old: sc.x[x.xi as usize],
            branch: sc.branch,
            post: sc.post,
            comb: sc.comb,
            fn_packed: h.fnp,
            x_new: sc.x[(1 - x.xi) as usize],
            part: sc.mixes,
            scale: h.scale,
            base: h.base,
            norm: norm.unwrap(),
            normed: sc.normed,
        };
        hc_core::boundary(e, &k.hc_core, HC_SHAPE, pending, rows, x.c.eps, &b);
    }
    if pending {
        x.xi = 1 - x.xi;
    }
}

/// KDA layer `ki` on `normed`: the stacked projection (kept for a replay),
/// each stream's fused step, the out-projection.
///
/// Upstream: forward.zig:181  kda.
fn kda(x: &Ctx<'_>, e: &Encoder, ki: usize, w: &crate::weights::Kda<'_>, rows: u32) {
    let sc = x.sc;
    let tp = x.c.tp > 1; // TP2: this Mac's heads, their out-projection partial summed with the peer's
    let proj = x.s.kda[ki].proj; // every stream's state shares it: the window's rows
    if on(x, "kda_in") {
        qmv(
            x,
            e,
            if tp { &x.k.qmv_kda_in_tp } else { &x.k.qmv_kda_in },
            sc.normed,
            w.in_proj,
            proj,
            rows,
        );
    }
    if on(x, "kda_step") {
        let mut one: Option<Seg<'_>> = None;
        for g in segments(x, rows, 0, &mut one) {
            assert!(
                std::ptr::eq(g.s.kda[ki].proj.buf, proj.buf) && g.s.kda[ki].proj.off == proj.off
            );
            let y = x.with_state(*g);
            kda_step(
                &y,
                e,
                ki,
                w,
                proj.at(g.row0 as usize * x.c.kda_proj() as usize * 2),
                g.rows,
                sc.y.at(g.row0 as usize * x.c.kda_width() as usize * 2),
            );
        }
    }
    if !on(x, "kda_out") {
        return;
    }
    if !tp {
        return qmv(x, e, &x.k.qmv_kda_out, sc.y, w.o_proj, sc.branch, rows);
    }
    qmv(x, e, &x.k.qmvp_kda_out, sc.y, w.o_proj, sc.yp, rows);
    x.ep.unwrap().reduce(e, sc.yp, sc.branch, rows);
}

/// The fused KDA step over `rows` of stacked projections `proj`: state and
/// conv window from slot cur to the other.
///
/// Upstream: forward.zig:201  kdaStep.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn kda_step(x: &Ctx<'_>, e: &Encoder, ki: usize, w: &crate::weights::Kda<'_>, proj: Ref<'_>, rows: u32, y: Ref<'_>) {
    let c = x.c;
    let l = &x.s.kda[ki];
    let cur = l.cur as usize;
    e.set_pipeline(if c.tp > 1 { &x.k.kda_rows_tp } else { &x.k.kda_rows });
    bind(e, 0, &[proj]);
    shape(e, 1, &[rows, c.kda_proj()]);
    bind(
        e,
        2,
        &[
            l.cs[cur],
            w.conv_w,
            w.f_b.w,
            w.f_b.s,
            w.f_b.b,
            w.g_b.w,
            w.g_b.s,
            w.g_b.b,
            w.a,
            w.dt_bias,
            l.st[cur],
            w.o_norm,
        ],
    );
    e.set_value(&c.lower_bound, 14);
    e.set_value(&c.eps, 15);
    bind(e, 16, &[y, l.st[1 - cur], l.cs[1 - cur]]);
    e.dispatch(
        (32, 32, c.kda_heads as u64),
        (32, 32, 1),
    );
}

/// MLA layer `mi` (its index among MLA caches) for rows at positions pos..
/// on `x_in`, into `branch`.
///
/// Upstream: forward.zig:216  mla.
pub fn mla(x: &mut Ctx<'_>, e: &Encoder, mi: usize, w: &WMla<'_>, x_in: Ref<'_>, rows: u32, pos: u32) {
    mla_keys(x, e, mi, w, x_in, rows, pos);
    mla_attend(x, e, mi, w, rows, pos);
}

/// The rows' x_proj into `xp` and each segment's key, indexer and pool
/// writes into its cache (and `iw`).
///
/// Upstream: forward.zig:222  mlaKeys.
pub fn mla_keys(x: &Ctx<'_>, e: &Encoder, mi: usize, w: &WMla<'_>, x_in: Ref<'_>, rows: u32, pos: u32) {
    let c = x.c;
    let sc = x.sc;
    let mut one: Option<Seg<'_>> = None;
    if on(x, "mla_proj") {
        qmv(x, e, &x.k.qmv_x, x_in, w.x_proj, sc.xp, rows);
    }
    if on(x, "mla_cache") {
        for g in segments(x, rows, pos, &mut one) {
            let y = x.with_state(*g);
            mla_cache(
                &y,
                e,
                mi,
                w,
                x_in.at(g.row0 as usize * c.hidden as usize * 2),
                sc.xp.at(g.row0 as usize * c.x_proj() as usize * 2),
                c.x_proj(),
                sc.iw.at(g.row0 as usize * c.i_heads as usize * 2),
                g.rows,
                g.pos,
            );
        }
    }
}

/// The rows' queries (from `xp`), their attention over each segment's
/// cache as written, unabsorb and o_proj into `branch`.
///
/// Upstream: forward.zig:234  mlaAttend.
pub fn mla_attend(x: &Ctx<'_>, e: &Encoder, mi: usize, w: &WMla<'_>, rows: u32, pos: u32) {
    let c = x.c;
    let k = x.k;
    let sc = x.sc;
    let mut one: Option<Seg<'_>> = None;
    if on(x, "mla_proj") {
        rms(x, e, sc.xp, w.q_norm, sc.qr, rows, c.q_lora, c.x_proj(), c.q_lora, c.eps);
        qmv(
            x,
            e,
            if c.tp > 1 { &k.qmv_qr_tp } else { &k.qmv_qr },
            sc.qr,
            w.qr_proj,
            sc.qp,
            rows,
        );
    }
    if on(x, "mla_absorb") {
        absorb(x, e, w, sc.qp, sc.ql, rows);
    }
    for g in segments(x, rows, pos, &mut one) {
        attend(&x.with_state(*g), e, mi, *g);
    }
    if on(x, "mla_unabs") {
        unabsorb(x, e, w, sc.att, sc.vals, rows);
    }
    if !on(x, "mla_out") {
        return;
    }
    if c.tp == 1 {
        return qmv(x, e, &k.qmv_mla_out, sc.vals, w.o_proj, sc.branch, rows);
    }
    qmv(x, e, &k.qmvp_mla_out, sc.vals, w.o_proj, sc.yp, rows); // TP2: this Mac's heads' partial, summed with the peer's
    x.ep.unwrap().reduce(e, sc.yp, sc.branch, rows);
}

/// Rows' indexer weights from their x_proj outputs (a row `xp_stride`
/// apart), into `iw`.
///
/// Upstream: forward.zig:253  indexWeights.
pub fn index_weights(x: &Ctx<'_>, e: &Encoder, xp: Ref<'_>, xp_stride: u32, iw: Ref<'_>, rows: u32) {
    let c = x.c;
    scale(
        x,
        e,
        xp.at((c.q_lora + c.kv_lora + c.i_dim) as usize * 2),
        iw,
        rows,
        c.i_heads,
        xp_stride,
        c.i_heads,
        1.0 / 64.0,
    );
}

/// One stream's rows over its own cache: rows whose keys all fit
/// index_topk attend every key (MLX's unfused attention).
///
/// Upstream: forward.zig:259  attend.
fn attend(x: &Ctx<'_>, e: &Encoder, mi: usize, g: Seg<'_>) {
    let c = x.c;
    let sc = x.sc;
    let h = c.mla_heads as usize;
    let rank = c.kv_lora as usize;
    let lat = h * rank * 2; // a row's latent queries
    let mut dense: u32 = 0;
    while dense < g.rows && g.pos + dense < c.i_topk {
        dense += 1;
    }
    if on(x, "mla_absorb") && dense > 0 {
        scale(
            x,
            e,
            sc.ql.at(g.row0 as usize * lat),
            sc.qls.at(g.row0 as usize * lat),
            dense * c.mla_heads,
            c.kv_lora,
            c.kv_lora,
            c.kv_lora,
            1.0 / 16.0,
        );
    }
    if !on(x, "mla_attn") {
        return;
    }
    let plane = h * c.i_topk as usize * 2;
    for ri in 0..dense as usize {
        let r = g.row0 as usize + ri;
        attend_dense(
            x,
            e,
            x.s.mla[mi].keys,
            sc.qls.at(r * lat),
            sc.scores.at(r * plane),
            sc.probs.at(r * plane),
            sc.att.at(r * lat),
            g.pos + ri as u32 + 1,
        );
    }
    if dense < g.rows {
        attend_sparse(x, e, mi, g, dense);
    }
}

/// Rows' latent keys, indexer keys and gates into MLA cache `mi` at pos..,
/// their indexer weights into `iw`, the blocks they complete.
///
/// Upstream: forward.zig:278  mlaCache.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn mla_cache(x: &Ctx<'_>, e: &Encoder, mi: usize, w: &WMla<'_>, x_in: Ref<'_>, xp: Ref<'_>, xp_stride: u32, iw: Ref<'_>, rows: u32, pos: u32) {
    let c = x.c;
    let k = x.k;
    let cc = &x.s.mla[mi];
    let rank = c.kv_lora as usize;
    rms(
        x,
        e,
        xp.at(c.q_lora as usize * 2),
        w.kv_norm,
        cc.keys.at(pos as usize * rank * 2),
        rows,
        c.kv_lora,
        xp_stride,
        c.kv_lora,
        c.eps,
    );
    e.set_pipeline(&k.layer_norm);
    bind(
        e,
        0,
        &[
            xp.at((c.q_lora + c.kv_lora) as usize * 2),
            w.k_norm_w,
            w.k_norm_b,
            cc.ik.at(pos as usize * c.i_dim as usize * 2),
        ],
    );
    let args = Rows {
        rows: rows as i32,
        width: c.i_dim as i32,
        x_stride: xp_stride as i32,
        y_stride: c.i_dim as i32,
        eps: 1e-6,
    };
    e.set_value(&args, 4);
    e.dispatch_groups((rows as u64, 1, 1), (32, 1, 1));
    moe_route::logits(
        e,
        &k.igate_logits,
        IGATE_SHAPE,
        x_in,
        w.igate,
        cc.ig.at(pos as usize * c.i_dim as usize * 2),
        rows,
    ); // MLX's gemv_t sums, more threadgroups
    index_weights(x, e, xp, xp_stride, iw, rows);
    let first = pos / c.kpool;
    let last = (pos + rows) / c.kpool;
    if last > first {
        e.set_pipeline(&k.pool);
        bind(e, 0, &[cc.ik, cc.ig, w.ape, cc.pool]);
        let dims = [first, last - first];
        e.set_value(&dims, 4);
        e.dispatch(
            (c.i_dim as u64, (last - first) as u64, 1),
            (c.i_dim as u64, 1, 1),
        );
    }
}

/// Every row's 64 heads of q_nope (in `qp`, a row qrProj apart) into the
/// latent: MLX's qvm on kv_b's key half.
///
/// Upstream: forward.zig:301  absorb.
pub fn absorb(x: &Ctx<'_>, e: &Encoder, w: &WMla<'_>, qp: Ref<'_>, ql: Ref<'_>, rows: u32) {
    let c = x.c;
    e.set_pipeline(&x.k.absorb);
    bind(e, 0, &[w.kv_b.w, w.kv_b.s, w.kv_b.b, qp, ql]);
    e.set_value(&c.qr_proj(), 5);
    e.set_value(&c.mla_heads, 6);
    e.dispatch_groups(
        (1, c.kv_lora as u64 / 64, rows as u64 * c.mla_heads as u64),
        (64, 1, 1),
    );
}

/// Every row's 64 heads' latent outputs to values [rows, heads * v]:
/// MLX's batched qmv_fast on kv_b's value half.
///
/// Upstream: forward.zig:311  unabsorb.
pub fn unabsorb(x: &Ctx<'_>, e: &Encoder, w: &WMla<'_>, att: Ref<'_>, vals: Ref<'_>, rows: u32) {
    let c = x.c;
    e.set_pipeline(&x.k.unabsorb);
    bind(e, 0, &[w.kv_b.w, w.kv_b.s, w.kv_b.b, att, vals]);
    e.set_value(&c.mla_heads, 5);
    e.dispatch_groups(
        (1, c.v_dim as u64 / 4, rows as u64 * c.mla_heads as u64),
        (32, 1, 1),
    );
}

/// One row's 64 heads over keys [0, n) as one 64-row matrix against the
/// latent keys: scores, a precise softmax, values.
///
/// Upstream: forward.zig:320  attendDense.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn attend_dense(x: &Ctx<'_>, e: &Encoder, keys: Ref<'_>, q: Ref<'_>, scores: Ref<'_>, probs: Ref<'_>, out: Ref<'_>, n: u32) {
    let k = x.k;
    let h = x.c.mla_heads as u64;
    e.set_pipeline(&k.latent_scores);
    bind(e, 0, &[q, keys, scores]);
    let dims = [n as i32, (n < 256) as i32]; // fewer than 256 keys: the 512 dims in two halves
    e.set_value(&dims, 3);
    e.dispatch_groups(((n as u64).div_ceil(32), 1, 1), (2 * h, 1, 1)); // a simdgroup each 16 heads
    e.set_pipeline(&k.softmax);
    bind(e, 0, &[scores]);
    shape(e, 1, &[n]);
    bind(e, 2, &[probs]);
    e.dispatch_groups(
        (h, 1, 1),
        ((n.div_ceil(4) + 31).div_ceil(32) as u64 * 32, 1, 1),
    );
    e.set_pipeline(&k.latent_values);
    bind(e, 0, &[probs, keys, out]);
    let tail = [n as i32, if n > 1024 { 1024 } else { 0 }]; // past 1,024 keys: the first 1,024 apart
    e.set_value(&tail, 3);
    e.dispatch_groups((x.c.kv_lora as u64 / 32, 1, 1), (2 * h, 1, 1));
}

/// A stream's rows [first, rows) past index_topk keys: fp32 block scores,
/// the best blocks in block order plus the tail, the sparse kernel.
///
/// Upstream: forward.zig:339  attendSparse.
fn attend_sparse(x: &Ctx<'_>, e: &Encoder, mi: usize, g: Seg<'_>, first: u32) {
    let c = x.c;
    let sc = x.sc;
    let n = g.rows - first;
    let r = g.row0 as usize + first as usize; // the first sparse row's place in the window
    select_keys(
        x,
        e,
        mi,
        sc.qp.at((r * c.qr_proj() as usize + (c.mla_heads * c.nope) as usize) * 2),
        c.qr_proj(),
        sc.iw.at(r * c.i_heads as usize * 2),
        sc.sscore,
        sc.indices,
        n,
        g.pos + first,
    );
    let ql = sc.ql.at(r * c.mla_heads as usize * c.kv_lora as usize * 2);
    let att = sc.att.at(r * c.mla_heads as usize * c.kv_lora as usize * 2);
    if c.tp > 1 {
        return attend_indexed(x, e, mi, ql, sc.indices, att, n, g.pos + g.rows);
    }
    attend_blocks(x, e, mi, ql, sc.indices, att, n, g.pos + g.rows);
}

/// `n` rows' 64 heads over their listed keys on the tensor units: each
/// block of attn_span entries its own softmax, then the blocks in order.
///
/// Upstream: forward.zig:352  attendBlocks.
#[allow(clippy::too_many_arguments)] // upstream's shape
fn attend_blocks(x: &Ctx<'_>, e: &Encoder, mi: usize, ql: Ref<'_>, indices: Ref<'_>, out: Ref<'_>, n: u32, key_length: u32) {
    let c = x.c;
    let k = x.k;
    let blocks = c.attn_blocks() as usize;
    let vals = n as usize * blocks * c.mla_heads as usize * c.kv_lora as usize * 4;
    let marks = n as usize * blocks * c.mla_heads as usize * 4;
    let part = x.sc.apart;
    e.set_pipeline(&k.sparse_split);
    bind(e, 0, &[ql, x.s.mla[mi].keys, indices]);
    let scale = 1.0f32 / 16.0;
    e.set_value(&scale, 3);
    let dims = [
        c.key_width() as i32,
        key_length as i32,
        config::ATTN_SPAN as i32,
        0,
    ];
    e.set_value(&dims, 4);
    bind(e, 5, &[part, part.at(vals), part.at(vals + marks)]);
    e.dispatch_groups(
        (c.mla_heads as u64 / 16, blocks as u64, n as u64),
        (128, 1, 1),
    );
    e.set_pipeline(&k.sparse_combine);
    bind(e, 0, &[part, part.at(vals), part.at(vals + marks)]);
    let b = blocks as i32;
    e.set_value(&b, 3);
    bind(e, 4, &[out]);
    e.dispatch_groups((c.mla_heads as u64, n as u64, 1), (128, 1, 1));
}

/// Key lists for `n` rows at positions p0.. past index_topk keys (indexer
/// queries `iq` a row `q_stride` apart).
///
/// Upstream: forward.zig:373  selectKeys.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn select_keys(x: &Ctx<'_>, e: &Encoder, mi: usize, iq: Ref<'_>, q_stride: u32, iw: Ref<'_>, scores: Ref<'_>, indices: Ref<'_>, n: u32, p0: u32) {
    let c = x.c;
    let k = x.k;
    let s_stride = x.s.cap / c.kpool + 1;
    let most = (p0 + n) / c.kpool; // the last row's blocks
    e.set_pipeline(&k.index_decode); // a row's heads as the tensor op's rows (glm_index_nax.metal)
    bind(e, 0, &[iq, iw, x.s.mla[mi].pool, scores]);
    let args = ScoreArgs { p0, q_stride, w_stride: c.i_heads, s_stride, rows: n };
    e.set_value(&args, 4);
    e.dispatch_groups(((most as u64).div_ceil(128), n as u64, 1), (128, 1, 1));
    e.set_pipeline(&k.index_select);
    bind(e, 0, &[scores, indices]);
    let args = SelectArgs {
        p0,
        top: c.i_topk / c.kpool,
        width: c.key_width(),
        s_stride,
        i_stride: c.key_width(),
    };
    e.set_value(&args, 2);
    e.dispatch_groups((n as u64, 1, 1), (1024, 1, 1));
}

/// The sparse kernel for `n` rows' 64 heads over their listed keys
/// (`key_length` keys written so far).
///
/// Upstream: forward.zig:389  attendIndexed.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn attend_indexed(x: &Ctx<'_>, e: &Encoder, mi: usize, ql: Ref<'_>, indices: Ref<'_>, out: Ref<'_>, n: u32, key_length: u32) {
    let c = x.c;
    e.set_pipeline(if c.tp > 1 { &x.k.sparse_attention_tp } else { &x.k.sparse_attention });
    bind(e, 0, &[ql, x.s.mla[mi].keys, indices]);
    let scale = 1.0f32 / 16.0;
    e.set_value(&scale, 3);
    let kl = key_length as i32;
    e.set_value(&kl, 4);
    bind(e, 5, &[out]);
    e.dispatch(
        (1024, n as u64 * c.mla_heads as u64, 1),
        (1024, 1, 1),
    );
}

/// Upstream: forward.zig:399  denseMlp.
fn dense_mlp(x: &Ctx<'_>, e: &Encoder, w: &crate::weights::Dense<'_>, x_in: Ref<'_>, rows: u32) {
    if !on(x, "dense") {
        return;
    }
    let c = x.c;
    let sc = x.sc;
    qmv(
        x,
        e,
        if c.tp > 1 { &x.k.qmv_dense_gu_tp } else { &x.k.qmv_dense_gu },
        x_in,
        w.gate_up,
        sc.gu,
        rows,
    );
    e.set_pipeline(&x.k.swiglu);
    bind(e, 0, &[sc.gu, sc.actd]);
    let args = Rows {
        rows: rows as i32,
        width: c.dense_inter as i32,
        x_stride: (2 * c.dense_inter) as i32,
        y_stride: c.dense_inter as i32,
        eps: c.swiglu_limit,
    };
    e.set_value(&args, 2);
    e.dispatch(
        (c.dense_inter as u64, rows as u64, 1),
        (256, 1, 1),
    );
    if c.tp == 1 {
        return qmv(x, e, &x.k.qmv_dense_down, sc.actd, w.down, sc.branch, rows);
    }
    qmv(x, e, &x.k.qmvp_dense_down, sc.actd, w.down, sc.yp, rows); // TP2: this Mac's half, summed with the peer's
    x.ep.unwrap().reduce(e, sc.yp, sc.branch, rows);
}

/// The backbone over the window (its tokens in `ids`) at positions pos..:
/// final-normed rows into `hidden`.
///
/// Upstream: forward.zig:414  backbone.
pub fn backbone(x: &mut Ctx<'_>, e: &Encoder, ids: Ref<'_>, rows: u32, pos: u32) {
    let c = x.c;
    let sc = x.sc;
    let k = x.skip;
    if k & Class::ENDS == 0 {
        embed(x, e, ids, rows);
    }
    let plane = rows as usize * c.hidden as usize * 2;
    snap(x, e, sc.h, plane);
    let mut pending = false;
    let mut ki: usize = 0;
    let mut mi: usize = 0;
    for li in 0..c.run as usize {
        let l = &x.w.layers[li];
        let Some(hcs) = l.hc else {
            unreachable!("a backbone layer has its hyper-connections");
        };
        if k & Class::HC == 0 {
            boundary(x, e, rows, pending, Some(hcs[0]), Some(l.in_norm));
        }
        snap(x, e, sc.normed, plane);
        match &l.attn {
            crate::weights::Attn::Kda(a) => {
                if k & Class::KDA == 0 {
                    kda(x, e, ki, a, rows);
                }
                ki += 1;
            }
            crate::weights::Attn::Mla(a) => {
                if k & Class::MLA == 0 {
                    mla(x, e, mi, a, sc.normed, rows, pos);
                }
                mi += 1;
            }
        }
        snap(x, e, sc.branch, plane);
        if k & Class::HC == 0 {
            boundary(x, e, rows, true, Some(hcs[1]), Some(l.post_norm));
        }
        snap(x, e, sc.normed, plane);
        match &l.mlp {
            crate::weights::Mlp::Dense(d) => {
                if k & Class::DENSE == 0 {
                    dense_mlp(x, e, d, sc.normed, rows);
                }
            }
            crate::weights::Mlp::Moe(m) => {
                moe(x, e, m, sc.normed, rows);
            }
        }
        snap(x, e, sc.branch, plane);
        pending = true;
    }
    if k & Class::HC == 0 {
        boundary(x, e, rows, true, None, None);
    }
    if k & Class::ENDS == 0 {
        e.set_pipeline(&x.k.stream_mean);
        bind(e, 0, &[sc.x[x.xi as usize], sc.raw]);
        let dims = [c.hidden, rows];
        e.set_value(&dims, 2);
        e.dispatch((c.hidden as u64, rows as u64, 1), (256, 1, 1));
        rms(
            x,
            e,
            sc.raw,
            x.w.norm,
            sc.hidden,
            rows,
            c.hidden,
            c.hidden,
            c.hidden,
            c.eps,
        );
    }
    snap(x, e, sc.hidden, plane);
}

/// LM head logits and argmax for `rows` rows of `in` into `logits` and
/// `picks` (u32).
///
/// Upstream: forward.zig:461  head.
pub fn head(x: &Ctx<'_>, e: &Encoder, in_: Ref<'_>, logits: Ref<'_>, picks: Ref<'_>, rows: u32) {
    head_over(x, e, in_, logits, picks, rows, x.c.vocab);
}

/// `head` over the vocabulary's first `vocab` tokens (the MTP head's draft
/// vocabulary: the most frequent BPE merges).
///
/// Upstream: forward.zig:466  headOver.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn head_over(x: &Ctx<'_>, e: &Encoder, in_: Ref<'_>, logits: Ref<'_>, picks: Ref<'_>, rows: u32, vocab: u32) {
    if x.skip & Class::HEAD != 0 {
        return;
    }
    let part = x.c.vocab_part(); // TP2: this Mac's half, its picks merged with the peer's
    let n: u32 = if vocab > part[0] { vocab.min(part[1]) - part[0] } else { 0 };
    if n > 0 {
        let mut q = x.w.head;
        q.n = n;
        qmv(
            x,
            e,
            if x.c.tp > 1 { &x.k.qmv_head_tp } else { &x.k.qmv_head },
            in_,
            q,
            logits,
            rows,
        );
        e.set_pipeline(&x.k.argmax);
        bind(e, 0, &[logits, picks]);
        e.set_value(&n, 2);
        e.dispatch_groups((rows as u64, 1, 1), (1024, 1, 1));
    }
    if x.c.tp > 1 {
        x.ep.unwrap().argmax(e, logits, picks, n, part[0], rows);
    }
}

/// A judged window's first `keep` of `rows` in every KDA layer (replayed
/// from the round's entry state when some were rejected).
///
/// Upstream: forward.zig:483  keepKda — the flips and replays happen
/// between encodes, so the port takes the state mutably.
pub fn keep_kda(x: &Ctx<'_>, e: &Encoder, rows: u32, keep: u32) {
    keep_kda_at(x, e, 0, rows, keep);
}

/// keepKda for the stream of `x.s` whose rows began at row `row0` of the
/// shared window.
///
/// Upstream: forward.zig:488  keepKdaAt.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn keep_kda_at(x: &Ctx<'_>, e: &Encoder, row0: u32, rows: u32, keep: u32) {
    if keep >= rows {
        return;
    }
    let mut ki: usize = 0;
    for li in 0..x.c.run as usize {
        let a = match &x.w.layers[li].attn {
            crate::weights::Attn::Kda(a) => a,
            crate::weights::Attn::Mla(_) => continue,
        };
        kda_step(
            x,
            e,
            ki,
            a,
            x.s.kda[ki].proj.at(row0 as usize * x.c.kda_proj() as usize * 2),
            keep,
            x.sc.y,
        );
        ki += 1;
    }
}

/// Flip every KDA layer's current slot (after keepKda's work is encoded).
///
/// Upstream: forward.zig:502  flipKda — the port's `&mut State`, called
/// between encodes exactly where upstream calls it through the context.
pub fn flip_kda(c: &Config, s: &mut State<'_>) {
    for slot in s.kda.iter_mut().take(c.count_kind(Kind::Kda) as usize) {
        slot.cur = 1 - slot.cur;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::subset;
    use crate::state::{self, Arena};
    use crate::test_checkpoint::{tensors_for, write_checkpoint};
    use crate::weights;

    /// The port's own live gate: a real (non-dry) load of the synthetic
    /// sparse checkpoint — zero weights, but the whole copy and transform
    /// path — then a window through the backbone, the LM head, a later
    /// window (the sparse attention path), and the MTP head's own round
    /// (its layer's MoE whole), all encoded over the real pipelines and
    /// submitted. A bind or dispatch the Metal rejects fails here.
    #[test]
    fn a_window_runs_through_the_backbone_the_head_and_the_mtp_round() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut c = crate::config::Config::default();
        subset(&mut c, 2).unwrap();
        let dir = std::env::temp_dir().join(format!("glm-forward-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_checkpoint(&dir, &tensors_for(&c, None, None));
        // the paced floor (8 GB) exceeds this dev Mac's free pages always;
        // the encode path is under test, not the reclaim pacing
        tensorfold_core::paced_read::set_wait_limit_ms(0);

        let store = weights::WeightsStore::new(&gpu);
        let w = weights::load(&store, dir.to_str().unwrap(), &c, 4, false).unwrap();
        let k = crate::kernels::load(gpu.device()).unwrap();
        let arena = Arena::new(&gpu);
        let cap = 4096u32;
        let (s, sc) = state::init(&arena, &c, cap);

        let mut s = s;
        {
            let mut x = Ctx::new(&k, &c, &w, &s, &sc);
            let pass = gpu.compute_pass();
            let enc = pass.encoder();
            backbone(&mut x, &enc, sc.ids, 2, 0);
            head(&x, &enc, sc.hidden, sc.logits, sc.picks, 2);
            // a later window: the rows past index_topk take the sparse path
            backbone(&mut x, &enc, sc.ids, 2, 4090);
            // the MTP head's round over its own cache: absorb, the layer's
            // MoE (whole, no exchange), and a draft over the head vocabulary
            x.m_row = 0;
            crate::mtp::run(&mut x, &enc, sc.hidden, sc.next, 2, 2, Some(sc.m_picks));
            pass.submit().unwrap();
            // four flips a backbone (each layer's post-boundary, then the
            // final one), the second window's embed resets the streams,
            // and the MTP round flips none: back at the first buffer
            assert_eq!(0, x.xi);
        }
        // and the flips between encodes, exactly where upstream calls them
        flip_kda(&c, &mut s);
        std::fs::remove_dir_all(&dir).ok();
    }
}
