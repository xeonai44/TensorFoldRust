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

    /// Port-added: pins the shape checks, the window math, the pool/compress
    /// row, attention and VHA on analytic inputs, and the rope's round trip.
    /// (Upstream's `hca_test.zig` walks are outside this five-file tranche.)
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

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng {
            Rng(seed | 1)
        }
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn float(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn hca_freq() -> [f32; ROPE / 2] {
        let mut freq = [0f32; ROPE / 2];
        for (l, f) in freq.iter_mut().enumerate() {
            *f = 160000f64.powf(-((2 * l) as f64) / ROPE as f64) as f32;
        }
        freq
    }

    fn vendor_pool(kv: &[f64], s: &[f64], c: usize) -> f64 {
        let mut m = [f64::NEG_INFINITY; 8];
        let mut sw = [0f64; 8];
        let mut pw = [0f64; 8];
        for w in 0..8 {
            for i in 0..16 {
                m[w] = m[w].max(s[(16 * w + i) * HEAD_DIM + c]);
            }
            for i in 0..16 {
                let k = (16 * w + i) * HEAD_DIM + c;
                let e = ((s[k] - m[w]) * std::f64::consts::LOG2_E).exp2();
                sw[w] += e;
                pw[w] += kv[k] * e;
            }
        }
        let mut top = m[0];
        for &v in &m[1..] {
            top = top.max(v);
        }
        let mut ss = 0.0;
        let mut ps = 0.0;
        for w in 0..8 {
            let sc = ((m[w] - top) * std::f64::consts::LOG2_E).exp2();
            ss += sw[w] * sc;
            ps += pw[w] * sc;
        }
        ps / ss
    }

    /// Mirrors `hca_test.zig:34  test "a compressed row is vLLM's: the two-stage pool, RMSNorm 1 / sqrt(mean + eps), GPT-J's pairs at the block's start"`.
    #[test]
    fn a_compressed_row_is_vllms_the_two_stage_pool_rmsnorm_and_gptj_pairs_at_the_blocks_start() {
        let mut rng = Rng::new(0x686361);
        let n = RATIO * HEAD_DIM;
        let mut kv = vec![0f64; n];
        let mut score = vec![0f64; n];
        let mut ape = vec![0f32; n];
        let mut s = vec![0f64; n];
        for i in 0..n {
            kv[i] = rng.float() * 4.0 - 2.0;
            score[i] = rng.float() * 16.0 - 8.0;
            ape[i] = (rng.float() * 2.0 - 1.0) as f32;
            s[i] = score[i] + f64::from(ape[i]);
        }
        let mut w = [0f64; HEAD_DIM];
        for g in &mut w {
            *g = 0.5 + rng.float();
        }
        let mut freq = [0f32; ROPE / 2];
        for (l, f) in freq.iter_mut().enumerate() {
            *f = 160000f64.powf(-((2 * l) as f64) / ROPE as f64) as f32;
        }
        let boundary: i64 = 128 * 4321 + 127;
        let cpos = boundary / RATIO as i64 * RATIO as i64;
        let mut t = [0f64; 2 * RATIO];
        let mut got = [0f64; HEAD_DIM];
        compress(&kv, &score, &ape, &w, &freq, cpos, 1e-6, &Exact, &mut t, &mut got);
        let mut want = [0f64; HEAD_DIM];
        let mut ss = 0.0;
        for (c, o) in want.iter_mut().enumerate() {
            *o = vendor_pool(&kv, &s, c);
            ss += *o * *o;
        }
        let rr = 1.0 / (ss / HEAD_DIM as f64 + 1e-6).sqrt();
        for (o, g) in want.iter_mut().zip(w.iter()) {
            *o = *o * rr * g;
        }
        let unturned = want;
        for l in 0..ROPE / 2 {
            let ang = angle(freq[l], cpos);
            let x0 = want[NOPE + 2 * l];
            let x1 = want[NOPE + 2 * l + 1];
            want[NOPE + 2 * l] = x0 * ang.cos() - x1 * ang.sin();
            want[NOPE + 2 * l + 1] = x0 * ang.sin() + x1 * ang.cos();
        }
        for (g, v) in got.iter().zip(want.iter()) {
            assert!((v - g).abs() <= 1e-11 * (1.0 + v.abs()), "{v} vs {g}");
        }
        for (g, v) in got[..NOPE].iter().zip(unturned[..NOPE].iter()) {
            assert!((v - g).abs() <= 1e-11 * (1.0 + v.abs()));
        }
        let mut moved = 0f64;
        for (g, v) in got[NOPE..].iter().zip(unturned[NOPE..].iter()) {
            moved = moved.max((g - v).abs());
        }
        assert!(moved > 1e-3);
    }

    /// Mirrors `hca_test.zig:87  test "the pool weighs kv by the softmax of score + ape over the tokens, for each channel alone"`.
    #[test]
    fn the_pool_weighs_kv_by_the_softmax_of_score_plus_ape_over_the_tokens_for_each_channel_alone() {
        let n = RATIO * HEAD_DIM;
        let mut kv = vec![0f64; n];
        let score = vec![0f64; n];
        let mut ape = vec![0f32; n];
        for (k, x) in kv.iter_mut().enumerate() {
            *x = (k / HEAD_DIM) as f64;
        }
        let mut t = [0f64; 2 * RATIO];
        assert!((63.5 - pool(&kv, &score, &ape, 3, &Exact, &mut t)).abs() <= 1e-12);
        ape[9 * HEAD_DIM + 5] = 60.0;
        assert!((9.0 - pool(&kv, &score, &ape, 5, &Exact, &mut t)).abs() <= 1e-12);
        assert!((63.5 - pool(&kv, &score, &ape, 4, &Exact, &mut t)).abs() <= 1e-12);
    }

    /// Mirrors `hca_test.zig:108  test "check refuses narrow or odd rows and more rows than the grid"`.
    #[test]
    fn check_refuses_narrow_or_odd_rows_and_more_rows_than_the_grid() {
        check(Shape {
            rows: 1,
            ..Shape::default()
        })
        .unwrap();
        check(Shape {
            rows: 64,
            ts: 2 * HEAD_DIM + 2,
            os: HEAD_DIM + 2,
        })
        .unwrap();
        assert!(check(Shape {
            rows: 1,
            ts: 2 * HEAD_DIM - 2,
            ..Shape::default()
        })
        .is_err());
        assert!(check(Shape {
            rows: 1,
            ts: 2 * HEAD_DIM + 1,
            ..Shape::default()
        })
        .is_err());
        assert!(check(Shape {
            rows: 1,
            os: HEAD_DIM - 2,
            ..Shape::default()
        })
        .is_err());
        assert!(check(Shape {
            rows: i32::MAX as usize / RATIO + 1,
            ..Shape::default()
        })
        .is_err());
    }

    fn vendor_attend(q: &[f64; HEAD_DIM], kv: &[f64], sink: f64, scale: f64, out: &mut [f64; HEAD_DIM]) {
        let n = kv.len() / HEAD_DIM;
        let mut buf = [0f64; 600];
        let full = &mut buf[..n + 1];
        for (j, v) in full[..n].iter_mut().enumerate() {
            let mut dot = 0f64;
            for d in 0..HEAD_DIM {
                dot += q[d] * kv[j * HEAD_DIM + d];
            }
            *v = dot * scale;
        }
        full[n] = sink;
        let mut top = f64::NEG_INFINITY;
        for &v in full.iter() {
            top = top.max(v);
        }
        let mut z = 0f64;
        for v in full.iter_mut() {
            *v = (*v - top).exp();
            z += *v;
        }
        for v in full.iter_mut() {
            *v /= z;
        }
        out.fill(0.0);
        for (j, pv) in full[..n].iter().enumerate() {
            for (d, o) in out.iter_mut().enumerate() {
                *o += pv * kv[j * HEAD_DIM + d];
            }
        }
    }

    /// Mirrors `hca_test.zig:142  test "a query's keys are vLLM's: the window max(p - 127, 0) .. p, then (p + 1) // 128 compressed rows"`.
    #[test]
    fn a_querys_keys_are_vllms_the_window_then_compressed_rows() {
        let cases: [[u64; 4]; 8] = [
            [0, 0, 0, 1],
            [126, 0, 0, 127],
            [127, 0, 1, 129],
            [128, 1, 1, 129],
            [255, 128, 2, 130],
            [128 * 5 + 127, 128 * 5, 6, 134],
            [49279, 49152, 385, 513],
            [(1 << 20) - 1, (1 << 20) - 128, 8192, 8320],
        ];
        for x in cases {
            assert_eq!(x[1], window_start(x[0]));
            assert_eq!(x[2], compressed_rows(x[0]));
            assert_eq!(x[3], keys(x[0]));
        }
    }

    /// Mirrors `hca_test.zig:151  test "compressedRows and keys hold at the end of u64, where p + 1 would wrap"`.
    #[test]
    fn compressed_rows_and_keys_hold_at_the_end_of_u64_where_p_plus_one_would_wrap() {
        let end = u64::MAX;
        assert_eq!(1u64 << 57, compressed_rows(end));
        assert_eq!((1u64 << 57) - 1, compressed_rows(end - 1));
        assert_eq!(end - 127, window_start(end));
        assert_eq!(128 + (1u64 << 57), keys(end));
        assert_eq!(128 + (1u64 << 57) - 1, keys(end - 1));
    }

    /// Mirrors `hca_test.zig:160  test "a head is vLLM's softmax over its scores and its sink, the sink a zero-value key not scaled by 512^-0.5"`.
    #[test]
    fn a_head_is_vllms_softmax_over_its_scores_and_its_sink() {
        let mut rng = Rng::new(0x6174_7464);
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        for n in [1usize, 3, 130] {
            let mut kv = vec![0f64; n * HEAD_DIM];
            for (i, x) in kv.iter_mut().enumerate() {
                *x = rng.float() * 2.0 - 1.0 + if (i / HEAD_DIM) % 3 == 1 { 2.0 } else { 0.0 };
            }
            let mut q = [0f64; HEAD_DIM];
            for x in &mut q {
                *x = rng.float() * 2.0 - 1.0;
            }
            let mut t = vec![0f64; 2 * n + 1 + n.max(HEAD_DIM)];
            for sink in [f64::NEG_INFINITY, -3.0, 0.7, 6.0] {
                let mut got = [0f64; HEAD_DIM];
                let mut want = [0f64; HEAD_DIM];
                attend(&q, &kv, sink, scale, &Exact, &mut t, &mut got);
                vendor_attend(&q, &kv, sink, scale, &mut want);
                for (g, v) in got.iter().zip(want.iter()) {
                    assert!((v - g).abs() <= 1e-12 * (1.0 + v.abs()), "{v} vs {g}");
                }
            }
        }
    }

    /// Mirrors `hca_test.zig:183  test "the sink only adds to the denominator: one key at score 0 and sink 2 gives the key times 1 / (1 + e^2)"`.
    #[test]
    fn the_sink_only_adds_to_the_denominator() {
        let q = [0f64; HEAD_DIM];
        let mut kv = vec![0f64; HEAD_DIM];
        for (d, x) in kv.iter_mut().enumerate() {
            *x = d as f64;
        }
        let mut t = [0f64; 2 + 1 + HEAD_DIM];
        let mut got = [0f64; HEAD_DIM];
        attend(&q, &kv, 2.0, 0.5, &Exact, &mut t, &mut got);
        for (g, k) in got.iter().zip(kv.iter()) {
            assert!((k / (1.0 + 2f64.exp()) - g).abs() <= 1e-12 * (1.0 + k), "{k} vs {g}");
        }
        attend(&q, &kv, f64::NEG_INFINITY, 0.5, &Exact, &mut t, &mut got);
        for (g, k) in got.iter().zip(kv.iter()) {
            assert_eq!(k, g);
        }
    }

    /// Mirrors `hca_test.zig:197  test "attnCheck refuses no heads, keys or chunks, chunks short of the lists' width, and grids or partials too large"`.
    #[test]
    fn attn_check_refuses_no_heads_keys_or_chunks_and_grids_or_partials_too_large() {
        assert!(attn_check(Attn { rows: 2, heads: 64, w: 8320, nch: 17 }).is_ok());
        assert!(attn_check(Attn { rows: 0, heads: 32, w: 1, nch: 1 }).is_ok());
        assert!(attn_check(Attn { rows: 1, heads: 65535, w: 1, nch: 1 }).is_ok());
        assert!(attn_check(Attn { rows: 1, heads: 65536, w: 1, nch: 1 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 0, w: 1, nch: 1 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 64, w: 0, nch: 1 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 64, w: 1, nch: 0 }).is_err());
        assert!(attn_check(Attn { rows: 2, heads: 64, w: 8320, nch: 16 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 64, w: 1, nch: 65536 }).is_err());
        assert!(attn_check(Attn { rows: i32::MAX as usize + 1, heads: 1, w: 1, nch: 1 }).is_err());
        assert!(attn_check(Attn { rows: i32::MAX as usize, heads: 65535, w: 1, nch: 65535 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 1, w: usize::MAX, nch: 1 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 1, w: usize::MAX, nch: 65535 }).is_err());
    }

    /// Mirrors `hca_test.zig:215  test "attnCheck counts the widest list's chunks without overflowing"`.
    #[test]
    fn attn_check_counts_the_widest_lists_chunks_without_overflowing() {
        assert!(attn_check(Attn { rows: 1, heads: 64, w: 65535 * CHUNK, nch: 65535 }).is_ok());
        assert!(attn_check(Attn { rows: 1, heads: 64, w: 65535 * CHUNK + 1, nch: 65535 }).is_err());
        assert!(attn_check(Attn { rows: 1, heads: 64, w: usize::MAX, nch: 65535 }).is_err());
    }

    /// Mirrors `hca_test.zig:221  test "check refuses strides past i64, and ts or os whose furthest offset at these rows would pass it"`.
    #[test]
    fn check_refuses_strides_past_i64_and_furthest_offsets() {
        let most = i64::MAX as usize;
        assert!(check(Shape { rows: 1, ts: most + 1, ..Shape::default() }).is_err());
        assert!(check(Shape { rows: 1, os: most + 1, ..Shape::default() }).is_err());
        assert!(check(Shape { rows: 0, ts: most + 1, os: most + 1 }).is_err());
        let ts = (most - 2 * HEAD_DIM) / RATIO / 2 * 2;
        let os = (most - HEAD_DIM) / 2 * 2;
        assert!(check(Shape { rows: 1, ts, os }).is_ok());
        assert!(check(Shape { rows: 1, ts: ts + 2, os }).is_err());
        assert!(check(Shape { rows: 1, ts, os: os + 2 }).is_err());
        assert!(check(Shape { rows: 2, ts, os }).is_err());
        assert!(check(Shape { rows: 2, ts: Shape::default().ts, os }).is_err());
    }

    fn vendor_vha(o: &[f64; VHA_HEADS], u: &[f64], v: &[f64], out: &mut [f64; VHA_HEADS]) {
        let mut z = [0f64; VHA_RANK];
        for (r, zr) in z.iter_mut().enumerate() {
            for i in 0..VHA_HEADS {
                *zr += u[i * VHA_RANK + r] * o[i];
            }
        }
        for (i, y) in out.iter_mut().enumerate() {
            let mut s = 0f64;
            for (r, b) in z.iter().enumerate() {
                s += v[i * VHA_RANK + r] * b;
            }
            *y = s + o[i];
        }
    }

    fn random_vha(seed: u64, o: &mut [f64; VHA_HEADS], u: &mut [f64], v: &mut [f64]) {
        let mut rng = Rng::new(seed);
        for x in o {
            *x = rng.float() * 2.0 - 1.0;
        }
        for x in u {
            *x = (rng.float() * 2.0 - 1.0) * 0.25;
        }
        for x in v {
            *x = (rng.float() * 2.0 - 1.0) * 0.25;
        }
    }

    /// Mirrors `hca_test.zig:257  test "VHA is vLLM's TP form: o + V (U^T o) over the 64 heads at rank 16, each dim alone"`.
    #[test]
    fn vha_is_vllms_tp_form_over_the_64_heads_at_rank_16() {
        let mut o = [0f64; VHA_HEADS];
        let mut u = [0f64; VHA_HEADS * VHA_RANK];
        let mut v = [0f64; VHA_HEADS * VHA_RANK];
        let mut t = [0f64; VHA_HEADS];
        let mut got = [0f64; VHA_HEADS];
        let mut want = [0f64; VHA_HEADS];
        for seed in 0..8 {
            random_vha(seed, &mut o, &mut u, &mut v);
            vha(&o, &u, &v, &Exact, &mut t, &mut got);
            vendor_vha(&o, &u, &v, &mut want);
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((w - g).abs() <= 1e-12, "{w} vs {g}");
            }
        }
    }

    /// Mirrors `hca_test.zig:272  test "VHA is the fold m = I + V U^T applied to o, in exact arithmetic (the fold vLLM forms in bf16 at TP 1)"`.
    #[test]
    fn vha_is_the_fold_m_i_plus_v_ut_applied_to_o() {
        let mut o = [0f64; VHA_HEADS];
        let mut u = [0f64; VHA_HEADS * VHA_RANK];
        let mut v = [0f64; VHA_HEADS * VHA_RANK];
        let mut t = [0f64; VHA_HEADS];
        let mut got = [0f64; VHA_HEADS];
        random_vha(11, &mut o, &mut u, &mut v);
        vha(&o, &u, &v, &Exact, &mut t, &mut got);
        for (i, g) in got.iter().enumerate() {
            let mut s = 0f64;
            for (k, a) in o.iter().enumerate() {
                let mut m = if i == k { 1.0 } else { 0.0 };
                for r in 0..VHA_RANK {
                    m += v[i * VHA_RANK + r] * u[k * VHA_RANK + r];
                }
                s += m * a;
            }
            assert!((s - g).abs() <= 1e-12, "{s} vs {g}");
        }
    }

    /// Mirrors `hca_test.zig:291  test "VHA leaves o when U or V is zero, and one rank's U e_3 and V e_9 add head 3 to head 9"`.
    #[test]
    fn vha_leaves_o_when_u_or_v_is_zero_and_one_rank_adds_head_3_to_head_9() {
        let mut o = [0f64; VHA_HEADS];
        let mut u = [0f64; VHA_HEADS * VHA_RANK];
        let mut v = [0f64; VHA_HEADS * VHA_RANK];
        let mut t = [0f64; VHA_HEADS];
        let mut got = [0f64; VHA_HEADS];
        random_vha(5, &mut o, &mut u, &mut v);
        u.fill(0.0);
        vha(&o, &u, &v, &Exact, &mut t, &mut got);
        assert_eq!(got, o);
        random_vha(5, &mut o, &mut u, &mut v);
        v.fill(0.0);
        vha(&o, &u, &v, &Exact, &mut t, &mut got);
        assert_eq!(got, o);
        u.fill(0.0);
        u[3 * VHA_RANK + 7] = 1.0;
        v[9 * VHA_RANK + 7] = 1.0;
        vha(&o, &u, &v, &Exact, &mut t, &mut got);
        for (i, g) in got.iter().enumerate() {
            let want = if i == 9 { o[i] + o[3] } else { o[i] };
            assert_eq!(want, *g);
        }
    }

    /// Mirrors `hca_test.zig:312  test "vhaCheck refuses a width of 0 or past i32, columns past the grid of 256-thread blocks, and rows x d overflowing"`.
    #[test]
    fn vha_check_refuses_bad_width_and_overflowing_rows() {
        assert!(vha_check(0, 512).is_ok());
        assert!(vha_check(4, 256).is_ok());
        assert!(vha_check(65536, 512).is_ok());
        assert!(vha_check(4, 0).is_err());
        assert!(vha_check(0, i32::MAX as usize + 1).is_err());
        assert!(vha_check(i32::MAX as usize / 2, 512).is_ok());
        assert!(vha_check(i32::MAX as usize / 2 + 1, 512).is_err());
        assert!(vha_check(usize::MAX, 2).is_err());
    }

    /// Mirrors `hca_test.zig:325  test "vhaPartCheck takes 1 to 64 heads at vhaCheck's shapes, and refuses no heads, 65, and vhaCheck's refusals"`.
    #[test]
    fn vha_part_check_takes_1_to_64_heads_and_refuses_outside() {
        assert!(vha_part_check(4, 512, 1).is_ok());
        assert!(vha_part_check(4, 256, 32).is_ok());
        assert!(vha_part_check(65536, 512, 64).is_ok());
        assert!(vha_part_check(4, 512, 0).is_err());
        assert!(vha_part_check(4, 512, 65).is_err());
        assert!(vha_part_check(4, 0, 32).is_err());
        assert!(vha_part_check(i32::MAX as usize / 2 + 1, 512, 32).is_err());
    }

    /// Mirrors `hca_test.zig:342  test "the inverse rope is vLLM's: x_e cos + x_o sin, x_o cos - x_e sin on dims 448..511, the nope dims kept"`.
    #[test]
    fn the_inverse_rope_is_vllms_on_dims_448_to_511_and_keeps_nope() {
        let freq = hca_freq();
        let mut rng = Rng::new(0x0069_6e76);
        for p in [0i64, 127, 4000, 199_999, (1 << 20) - 1] {
            let mut x = [0f64; HEAD_DIM];
            for v in &mut x {
                *v = rng.float() * 2.0 - 1.0;
            }
            let mut got = x;
            turn_back(&mut got, &freq, p);
            assert_eq!(x[..NOPE], got[..NOPE]);
            for l in 0..ROPE / 2 {
                let ang = angle(freq[l], p);
                let e = x[NOPE + 2 * l];
                let o = x[NOPE + 2 * l + 1];
                assert_eq!(e * ang.cos() + o * ang.sin(), got[NOPE + 2 * l]);
                assert_eq!(o * ang.cos() - e * ang.sin(), got[NOPE + 2 * l + 1]);
            }
        }
    }

    /// Mirrors `hca_test.zig:362  test "the inverse rope undoes the rope at the same position, and is the identity at position 0"`.
    #[test]
    fn the_inverse_rope_undoes_the_rope_and_is_identity_at_position_0() {
        let freq = hca_freq();
        let mut rng = Rng::new(0x6261_636b);
        for p in [0i64, 126, 128 * 4321, (1 << 20) - 1] {
            let mut x = [0f64; HEAD_DIM];
            for v in &mut x {
                *v = rng.float() * 2.0 - 1.0;
            }
            let mut y = x;
            turn(&mut y, &freq, p);
            turn_back(&mut y, &freq, p);
            for (g, v) in y.iter().zip(x.iter()) {
                assert!((v - g).abs() <= 1e-12, "{v} vs {g}");
            }
            let mut z = x;
            turn_back(&mut z, &freq, p);
            let mut moved = 0f64;
            for (g, v) in z[NOPE..].iter().zip(x[NOPE..].iter()) {
                moved = moved.max((g - v).abs());
            }
            if p == 0 {
                assert_eq!(0, moved as i64);
            } else {
                assert!(moved > 1e-3);
            }
        }
    }

    /// Mirrors `hca_test.zig:381  test "invCheck refuses more rows than the grid's i32"`.
    #[test]
    fn inv_check_refuses_more_rows_than_the_grids_i32() {
        assert!(inv_check(0).is_ok());
        assert!(inv_check(i32::MAX as usize).is_ok());
        assert!(inv_check(i32::MAX as usize + 1).is_err());
    }

    /// Mirrors `hca_test.zig:387  test "invHeadsCheck takes 1 to 64 heads at invCheck's rows, and refuses no heads, 65, and invCheck's refusal"`.
    #[test]
    fn inv_heads_check_takes_1_to_64_heads_and_refuses_outside() {
        assert!(inv_heads_check(4, 1).is_ok());
        assert!(inv_heads_check(i32::MAX as usize, 64).is_ok());
        assert!(inv_heads_check(4, 0).is_err());
        assert!(inv_heads_check(4, 65).is_err());
        assert!(inv_heads_check(i32::MAX as usize + 1, 32).is_err());
    }

    /// Mirrors `hca_test.zig:396  test "gateCheck refuses a count off a multiple of 8 and more 8-value threads than the grid's i32 of 256-thread blocks"`.
    #[test]
    fn gate_check_refuses_off_grid_counts_and_overflowing_threads() {
        assert!(gate_check(0).is_ok());
        assert!(gate_check(8192).is_ok());
        assert!(gate_check(8188).is_err());
        let most = i32::MAX as usize * 256 * 8;
        assert!(gate_check(most).is_ok());
        assert!(gate_check(most + 8).is_err());
    }
}
