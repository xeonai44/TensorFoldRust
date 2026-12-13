//! ERNIE 5.5's HCA compressor (vLLM's DeepseekCompressor at ratio 128): a
//! block's softmax pool, RMSNorm and RoPE.
//!
//! Port of `zig/src/families/ernie5_5/hca.zig` (186 lines).

use crate::key::Sum;

/// The HCA head (nope + rope), the tokens a compressed row pools, and the rope
/// dims GPT-J's pairs turn.
pub const HEAD_DIM: usize = 512;
pub const RATIO: usize = 128;
pub const NOPE: usize = 448;
pub const ROPE: usize = 64;

/// A compress call's shape: rows compressed rows; token rows (kv then score,
/// fp32) `ts` apart, [`RATIO`] of them a row; outputs `os` apart.
///
/// Upstream: `hca.zig:10  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub ts: usize,
    pub os: usize,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            rows: 0,
            ts: 2 * HEAD_DIM,
            os: HEAD_DIM,
        }
    }
}

/// The HCA shape's refusal (upstream's `error.HcaShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcaShape;

impl std::fmt::Display for HcaShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HcaShape")
    }
}

impl std::error::Error for HcaShape {}

/// Rows that fit the grid, token rows at least kv and score wide, even strides
/// and outputs, in i64.
///
/// Upstream: `hca.zig:15  pub fn check`.
///
/// # Errors
/// [`HcaShape`] outside those bounds.
pub fn check(sh: Shape) -> Result<(), HcaShape> {
    if sh.ts < 2 * HEAD_DIM || sh.os < HEAD_DIM || sh.ts % 2 != 0 || sh.os % 2 != 0 {
        return Err(HcaShape);
    }
    if sh.rows > i32::MAX as usize / RATIO {
        return Err(HcaShape);
    }
    // the kernel's furthest offsets, (128 rows - 1) ts + 1023 and
    // (rows - 1) os + 511 floats, in its i64
    let most = i64::MAX as u64;
    let rows = sh.rows.max(1) as u64;
    if sh.ts as u64 > (most - 2 * HEAD_DIM as u64) / (rows * RATIO as u64)
        || sh.os as u64 > (most - HEAD_DIM as u64) / rows
    {
        return Err(HcaShape);
    }
    Ok(())
}

/// Pair l's angle as the kernel and vLLM's cos_sin_cache form it: the f32
/// product of freq`[l]` and the f32 position.
///
/// Upstream: `hca.zig:27  pub fn angle`.
pub fn angle(freq: f32, pos: i64) -> f64 {
    f64::from(freq * pos as f32)
}

/// One compressed row from its tokens' kv, score `[ratio][head_dim]` and ape:
/// the pools, the RMSNorm times w, turned.
///
/// Upstream: `hca.zig:31  pub fn compress`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn compress(
    kv: &[f64],
    score: &[f64],
    ape: &[f32],
    w: &[f64; HEAD_DIM],
    freq: &[f32; ROPE / 2],
    pos: i64,
    eps: f32,
    sum: &impl Sum,
    t: &mut [f64; 2 * RATIO],
    out: &mut [f64; HEAD_DIM],
) {
    for (c, o) in out.iter_mut().enumerate() {
        *o = pool(kv, score, ape, c, sum, t);
    }
    let mut sq = [0f64; HEAD_DIM];
    for (q, &v) in sq.iter_mut().zip(out.iter()) {
        *q = v * v;
    }
    let r = 1.0 / (sum.of(&sq) / HEAD_DIM as f64 + f64::from(eps)).sqrt();
    for (o, &g) in out.iter_mut().zip(w.iter()) {
        *o = *o * r * g;
    }
    turn(out, freq, pos);
}

/// Channel c's pool: `sum_i kv_i e^(s_i - M) / sum_i e^(s_i - M)`,
/// `s_i = score_i + ape_i`, M their max.
///
/// Upstream: `hca.zig:42  pub fn pool`.
pub fn pool(
    kv: &[f64],
    score: &[f64],
    ape: &[f32],
    c: usize,
    sum: &impl Sum,
    t: &mut [f64; 2 * RATIO],
) -> f64 {
    let mut top = f64::NEG_INFINITY;
    for i in 0..RATIO {
        top = top.max(score[i * HEAD_DIM + c] + f64::from(ape[i * HEAD_DIM + c]));
    }
    let (e, p) = t.split_at_mut(RATIO);
    for i in 0..RATIO {
        let s = score[i * HEAD_DIM + c] + f64::from(ape[i * HEAD_DIM + c]);
        e[i] = (s - top).exp();
        p[i] = kv[i * HEAD_DIM + c] * e[i];
    }
    sum.of(p) / sum.of(e)
}

/// GPT-J's pairs `(nope + 2l, nope + 2l + 1)` turned by `angle(freq[l], pos)`.
///
/// Upstream: `hca.zig:55  pub fn turn`.
pub fn turn(out: &mut [f64; HEAD_DIM], freq: &[f32; ROPE / 2], pos: i64) {
    for (l, &f) in freq.iter().enumerate() {
        let a = angle(f, pos);
        let (c, s) = (a.cos(), a.sin());
        let x0 = out[NOPE + 2 * l];
        let x1 = out[NOPE + 2 * l + 1];
        out[NOPE + 2 * l] = x0 * c - x1 * s;
        out[NOPE + 2 * l + 1] = x0 * s + x1 * c;
    }
}

/// The attention output's inverse rope (vLLM's): GPT-J's pairs turned back,
/// the nope dims kept.
///
/// Upstream: `hca.zig:69  pub fn turnBack`.
pub fn turn_back(out: &mut [f64; HEAD_DIM], freq: &[f32; ROPE / 2], pos: i64) {
    for (l, &f) in freq.iter().enumerate() {
        let a = angle(f, pos);
        let (c, s) = (a.cos(), a.sin());
        let x0 = out[NOPE + 2 * l];
        let x1 = out[NOPE + 2 * l + 1];
        out[NOPE + 2 * l] = x0 * c + x1 * s;
        out[NOPE + 2 * l + 1] = x1 * c - x0 * s;
    }
}

/// Rows of the inverse rope: rows that fit the grid (the offsets then stay in
/// i64).
///
/// Upstream: `hca.zig:82  pub fn invCheck`.
///
/// # Errors
/// [`HcaShape`] past the i32 grid.
pub fn inv_check(rows: usize) -> Result<(), HcaShape> {
    if rows > i32::MAX as usize {
        return Err(HcaShape);
    }
    Ok(())
}

/// A rank's part of the inverse rope: [`inv_check`]'s rows, of 1 to 64 heads
/// each.
///
/// Upstream: `hca.zig:87  pub fn invHeadsCheck`.
///
/// # Errors
/// [`HcaShape`] for no heads or more than [`VHA_HEADS`], or the rows'.
pub fn inv_heads_check(rows: usize, n: usize) -> Result<(), HcaShape> {
    if n == 0 || n > VHA_HEADS {
        return Err(HcaShape);
    }
    inv_check(rows)
}

/// The output gate's n values, 8 a thread in 256-thread blocks: a multiple of
/// 8 whose grid fits i32.
///
/// Upstream: `hca.zig:96  pub fn gateCheck`.
///
/// # Errors
/// [`HcaShape`] for a width off the 8-grid or a grid past i32.
pub fn gate_check(n: usize) -> Result<(), HcaShape> {
    if n % 8 != 0 || n / 8 > i32::MAX as usize * 256 {
        return Err(HcaShape);
    }
    Ok(())
}

/// The attention's window: a query at position p sees tokens
/// `max(0, p - 127) .. p`, its own included.
pub const WINDOW: u64 = 128;

/// The first token of p's window.
///
/// Upstream: `hca.zig:101  pub fn windowStart`.
pub fn window_start(p: u64) -> u64 {
    p - p.min(WINDOW - 1)
}

/// The compressed rows p sees: every block whose last token, `128 j + 127`, is
/// at most p.
///
/// Upstream: `hca.zig:106  pub fn compressedRows`.
pub fn compressed_rows(p: u64) -> u64 {
    p / RATIO as u64 + u64::from(p % RATIO as u64 == RATIO as u64 - 1)
}

/// The keys p attends: its window's rows, then its compressed rows.
///
/// Upstream: `hca.zig:111  pub fn keys`.
pub fn keys(p: u64) -> u64 {
    p - window_start(p) + 1 + compressed_rows(p)
}

/// Keys a chunk of the attention's tiles.
pub const CHUNK: usize = 512;

/// A chunked attention's shape: rows query rows of `heads` heads, a row's keys
/// listed `w` wide, `nch` chunks of them.
///
/// Upstream: `hca.zig:115  pub const Attn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attn {
    pub rows: usize,
    pub heads: usize,
    pub w: usize,
    pub nch: usize,
}

/// Grids that fit, chunks that cover a list's width, and the lists' and
/// partials' offsets in the kernels' i64.
///
/// Upstream: `hca.zig:118  pub fn attnCheck`.
///
/// # Errors
/// [`HcaShape`] outside those bounds.
pub fn attn_check(sh: Attn) -> Result<(), HcaShape> {
    if sh.heads == 0 || sh.w == 0 || sh.nch == 0 || sh.nch > 65535 || sh.heads > 65535 {
        return Err(HcaShape);
    }
    if sh.nch < sh.w.div_ceil(CHUNK) || sh.rows > i32::MAX as usize {
        return Err(HcaShape);
    }
    let most = i64::MAX as u64;
    let per = sh.heads as u64 * sh.nch as u64 * HEAD_DIM as u64;
    if sh.rows as u64 > most / sh.w as u64 || sh.rows as u64 > most / per {
        return Err(HcaShape);
    }
    Ok(())
}

/// One head: `e^(s_j - M) k_j` summed over `e^(sink - M) + e^(s_j - M)` summed,
/// `s_j = scale <q, k_j>`, M their max.
///
/// Upstream: `hca.zig:124  pub fn attend`.
pub fn attend(
    q: &[f64; HEAD_DIM],
    kv: &[f64],
    sink: f64,
    scale: f64,
    sum: &impl Sum,
    t: &mut [f64],
    out: &mut [f64; HEAD_DIM],
) {
    let n = kv.len() / HEAD_DIM;
    // t: the scores [n], the sink's then the keys' weights [1 + n], then one
    // sum's terms [max(n, 512)]
    let (s, rest) = t.split_at_mut(n);
    let (e, x) = rest.split_at_mut(n + 1);
    for (j, v) in s.iter_mut().enumerate() {
        for ((y, &a), &b) in x[..HEAD_DIM]
            .iter_mut()
            .zip(q.iter())
            .zip(kv[j * HEAD_DIM..][..HEAD_DIM].iter())
        {
            *y = a * b;
        }
        *v = scale * sum.of(&x[..HEAD_DIM]);
    }
    let mut top = sink;
    for &v in s.iter() {
        top = top.max(v);
    }
    e[0] = (sink - top).exp();
    for (w, &v) in e[1..].iter_mut().zip(s.iter()) {
        *w = (v - top).exp();
    }
    let den = sum.of(e);
    for (d, o) in out.iter_mut().enumerate() {
        for (j, y) in x[..n].iter_mut().enumerate() {
            *y = e[1 + j] * kv[j * HEAD_DIM + d];
        }
        *o = sum.of(&x[..n]) / den;
    }
}

/// VHA's heads and rank (vLLM's VHAPostMix, VHA_RANK): U and V are bf16
/// `[heads][rank]`.
pub const VHA_HEADS: usize = 64;
pub const VHA_RANK: usize = 16;

/// One dim of a token's heads, vLLM's TP form: `o + V (U^T o)`, each
/// `z_r = sum_h U_hr o_h` first, then `o_h` added last.
///
/// Upstream: `hca.zig:145  pub fn vha`.
pub fn vha(
    o: &[f64; VHA_HEADS],
    u: &[f64],
    v: &[f64],
    sum: &impl Sum,
    t: &mut [f64; VHA_HEADS],
    out: &mut [f64; VHA_HEADS],
) {
    let mut z = [0f64; VHA_RANK];
    for (r, zr) in z.iter_mut().enumerate() {
        for i in 0..VHA_HEADS {
            t[i] = u[i * VHA_RANK + r] * o[i];
        }
        *zr = sum.of(&t[..VHA_HEADS]);
    }
    for (i, y) in out.iter_mut().enumerate() {
        for (r, x) in t[..VHA_RANK].iter_mut().enumerate() {
            *x = v[i * VHA_RANK + r] * z[r];
        }
        t[VHA_RANK] = o[i];
        *y = sum.of(&t[..VHA_RANK + 1]);
    }
}

/// rows tokens of d dims: a width in (0, 2^31) and a grid of 256-thread blocks
/// that fits, which keeps offsets in i64.
///
/// Upstream: `hca.zig:162  pub fn vhaCheck`.
///
/// # Errors
/// [`HcaShape`] outside those bounds.
pub fn vha_check(rows: usize, d: usize) -> Result<(), HcaShape> {
    if d == 0 || d > i32::MAX as usize {
        return Err(HcaShape);
    }
    let cols = (rows as u64).checked_mul(d as u64).ok_or(HcaShape)?;
    if cols > i32::MAX as u64 * 256 {
        return Err(HcaShape);
    }
    Ok(())
}

/// A rank's part of VHA: [`vha_check`]'s rows and width, over 1 to 64 of the
/// heads.
///
/// Upstream: `hca.zig:168  pub fn vhaPartCheck`.
///
/// # Errors
/// [`HcaShape`] for no heads or more than [`VHA_HEADS`], or the shape's.
pub fn vha_part_check(rows: usize, d: usize, n: usize) -> Result<(), HcaShape> {
    if n == 0 || n > VHA_HEADS {
        return Err(HcaShape);
    }
    vha_check(rows, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::Exact;

    /// Upstream has no walk for this file; this one pins the shape checks, the
    /// window math, the pool/compress row, attention and VHA on analytic
    /// inputs, and the rope's round trip.
    #[test]
    fn the_hca_steps_are_analytic() {
        assert_eq!(angle(1.0, 3), 3.0);
        assert_eq!(window_start(0), 0);
        assert_eq!(window_start(127), 0);
        assert_eq!(window_start(128), 1);
        assert_eq!(window_start(1000), 873);
        assert_eq!(compressed_rows(0), 0);
        assert_eq!(compressed_rows(127), 1);
        assert_eq!(compressed_rows(128), 1);
        assert_eq!(compressed_rows(255), 2);
        assert_eq!(keys(0), 1);
        assert_eq!(keys(127), 129);
        assert_eq!(keys(128), 129);

        check(Shape::default()).expect("the default shape");
        assert!(
            check(Shape {
                ts: 2 * HEAD_DIM - 1,
                ..Shape::default()
            })
            .is_err()
        );
        assert!(
            check(Shape {
                ts: 2 * HEAD_DIM + 1,
                ..Shape::default()
            })
            .is_err()
        );
        assert!(
            check(Shape {
                rows: i32::MAX as usize / RATIO + 1,
                ..Shape::default()
            })
            .is_err()
        );
        attn_check(Attn {
            rows: 1,
            heads: 1,
            w: CHUNK,
            nch: 1,
        })
        .expect("a chunk");
        assert!(
            attn_check(Attn {
                rows: 1,
                heads: 1,
                w: CHUNK + 1,
                nch: 1
            })
            .is_err()
        );
        assert!(
            attn_check(Attn {
                rows: 1,
                heads: 0,
                w: 1,
                nch: 1
            })
            .is_err()
        );
        inv_check(1).expect("one row");
        assert!(inv_check(i32::MAX as usize + 1).is_err());
        inv_heads_check(1, 64).expect("64 heads");
        assert!(inv_heads_check(1, 65).is_err());
        gate_check(8).expect("one thread");
        assert!(gate_check(9).is_err());
        vha_check(1, 1).expect("one dim");
        assert!(vha_check(1, 0).is_err());
        vha_part_check(1, 1, 64).expect("64 heads");
        assert!(vha_part_check(1, 1, 0).is_err());

        let freq = [0.0f32; ROPE / 2];
        let mut out = [0f64; HEAD_DIM];
        for (i, v) in out.iter_mut().enumerate() {
            *v = i as f64;
        }
        let before = out;
        turn(&mut out, &freq, 9);
        assert_eq!(out, before, "a zero frequency turns nothing");
        turn_back(&mut out, &freq, 9);
        assert_eq!(out, before);
        // a nonzero frequency: turn then turn back is the identity
        let mut freq = [0.0f32; ROPE / 2];
        freq[0] = 0.3;
        turn(&mut out, &freq, 5);
        assert_ne!(out, before);
        turn_back(&mut out, &freq, 5);
        for (a, b) in out.iter().zip(before.iter()) {
            // the turn's rounding over values up to 511 is a few ulps
            assert!((a - b).abs() < 1e-12);
        }

        // the pool of flat inputs is the mean: all ones over the ratio
        let kv = [1.0f64; RATIO * HEAD_DIM];
        let score = [0.0f64; RATIO * HEAD_DIM];
        let ape = [0.0f32; RATIO * HEAD_DIM];
        let mut t = [0f64; 2 * RATIO];
        assert_eq!(pool(&kv, &score, &ape, 0, &Exact, &mut t), 1.0);
        let w = [1.0f64; HEAD_DIM];
        let mut out = [0f64; HEAD_DIM];
        compress(
            &kv, &score, &ape, &w, &freq, 0, 0.0, &Exact, &mut t, &mut out,
        );
        let r = 1.0 / (1.0f64).sqrt();
        let mut want = [r; HEAD_DIM];
        turn(&mut want, &freq, 0);
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-15);
        }

        // attention over two flat keys with a zero query
        let q = [0.0f64; HEAD_DIM];
        let kv = [1.0f64; 2 * HEAD_DIM];
        let mut t = vec![0f64; 2 + 3 + HEAD_DIM.max(512)];
        let mut out = [0f64; HEAD_DIM];
        attend(&q, &kv, 0.0, 1.0, &Exact, &mut t, &mut out);
        for v in out {
            assert!((v - 2.0 / 3.0).abs() < 1e-15);
        }

        // VHA with zero U and V is the identity
        let o = [0.5f64; VHA_HEADS];
        let u = [0.0f64; VHA_HEADS * VHA_RANK];
        let v = [0.0f64; VHA_HEADS * VHA_RANK];
        let mut t = [0f64; VHA_HEADS];
        let mut out = [0f64; VHA_HEADS];
        vha(&o, &u, &v, &Exact, &mut t, &mut out);
        assert_eq!(out, o);
    }
}
