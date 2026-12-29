//! ERNIE 5.5's mHC (vLLM-ERNIE's mhc_pre, mix RMS `1 / (sqrt(mean) + eps)`;
//! vLLM's mhc_post and hc_head).
//!
//! Port of `zig/src/families/ernie5_5/mhc.zig` (177 lines).

use crate::key::Sum;

/// hc_mult streams of the hidden size, the (2 + streams) streams mixes, and a
/// row's 4 streams side by side.
pub const STREAMS: usize = 4;
pub const WIDTH: usize = 4096;
pub const MIXES: usize = (2 + STREAMS) * STREAMS;
pub const WIDE: usize = STREAMS * WIDTH;

/// rms_norm_eps (the mix RMS and the norm), hc_eps (pre's floor and
/// Sinkhorn's) and hc_sinkhorn_iters.
///
/// Upstream: `mhc.zig:8  pub const Params`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub norm_eps: f32,
    pub iters: u32,
}

/// A row's shape: `rows` rows of 4 streams `xs` apart, outputs `os` apart.
///
/// Upstream: `mhc.zig:11  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub xs: usize,
    pub os: usize,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            rows: 0,
            xs: WIDE,
            os: WIDTH,
        }
    }
}

/// The mHC shape's refusal (upstream's `error.MhcShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MhcShape;

impl std::fmt::Display for MhcShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MhcShape")
    }
}

impl std::error::Error for MhcShape {}

/// A stride whose furthest offset, `(rows - 1) stride + span - 1`, fits the
/// kernels' i64.
fn reach(rows: usize, stride: usize, span: usize) -> bool {
    let room = (i64::MAX as i128 - (span as i128 - 1)) / rows.saturating_sub(1).max(1) as i128;
    stride as i128 <= room
}

/// Rows that fit the grid, rows at least as wide as a row and 8-element
/// aligned, at least one Sinkhorn round.
///
/// Upstream: `mhc.zig:18  pub fn check`.
///
/// # Errors
/// [`MhcShape`] outside those bounds.
pub fn check(sh: Shape, p: Params) -> Result<(), MhcShape> {
    if sh.xs < WIDE || sh.os < WIDTH || sh.xs % 8 != 0 || sh.os % 8 != 0 {
        return Err(MhcShape);
    }
    if !reach(sh.rows, sh.xs, WIDE) || !reach(sh.rows, sh.os, WIDTH) {
        return Err(MhcShape);
    }
    if sh.rows > i32::MAX as usize || p.iters == 0 || p.iters > i32::MAX as u32 {
        return Err(MhcShape);
    }
    Ok(())
}

/// A row's outputs: post, comb, and the normed collapse before its bf16
/// rounding.
///
/// Upstream: `mhc.zig:34  pub const Row`.
#[derive(Clone)]
pub struct Row {
    pub post: [f64; STREAMS],
    pub comb: [f64; STREAMS * STREAMS],
    pub out: [f64; WIDTH],
}

impl Default for Row {
    fn default() -> Self {
        Row {
            post: [0.0; STREAMS],
            comb: [0.0; STREAMS * STREAMS],
            out: [0.0; WIDTH],
        }
    }
}

impl std::fmt::Debug for Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Row {{ post: {:?}, comb: {:?}, out: {:?}.. }}",
            self.post,
            self.comb,
            &self.out[..4]
        )
    }
}

/// The logistic function.
pub fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// ERNIE's mix RMS of the squares' sum over a row's 4 streams.
pub fn mix_rms(ss: f64, eps: f64) -> f64 {
    1.0 / ((ss / WIDE as f64).sqrt() + eps)
}

/// The 24 mixes of row x (4 streams of bf16 values) with fn `[24]``[wide]`, times
/// mixRms; t: scratch, sums by `sum.of`.
///
/// Upstream: `mhc.zig:52  pub fn mixRow`.
pub fn mix_row(
    x: &[f64; WIDE],
    fnw: &[f32],
    p: Params,
    sum: &impl Sum,
    t: &mut [f64; WIDE],
    m: &mut [f64; MIXES],
) {
    for (o, &v) in t.iter_mut().zip(x.iter()) {
        *o = v * v;
    }
    let r = mix_rms(sum.of(&t[..]), f64::from(p.rms_eps));
    for (i, o) in m.iter_mut().enumerate() {
        for ((q, &v), &f) in t.iter_mut().zip(x.iter()).zip(&fnw[i * WIDE..][..WIDE]) {
            *q = v * f64::from(f);
        }
        *o = sum.of(&t[..]) * r;
    }
}

/// A row: post `2 sigmoid(m s1 + b)`, comb the Sinkhorn of the rows' softmax,
/// out the collapse's RMSNorm times w (unrounded).
///
/// Upstream: `mhc.zig:68  pub fn pre`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn pre(
    x: &[f64; WIDE],
    fnw: &[f32],
    scale: &[f32; 3],
    base: &[f32; MIXES],
    w: &[f64; WIDTH],
    p: Params,
    sum: &impl Sum,
    t: &mut [f64; WIDE],
    r: &mut Row,
) {
    let mut m = [0f64; MIXES];
    mix_row(x, fnw, p, sum, t, &mut m);
    finish(&m, x, scale, base, w, p, sum, t, r);
}

/// The broadcast's rows: e rows `es` apart, 4 streams `rs` apart out, outputs
/// `os` apart.
///
/// Upstream: `mhc.zig:79  pub const BcastShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BcastShape {
    pub rows: usize,
    pub es: usize,
    pub rs: usize,
    pub os: usize,
}

impl Default for BcastShape {
    fn default() -> Self {
        BcastShape {
            rows: 0,
            es: WIDTH,
            rs: WIDE,
            os: WIDTH,
        }
    }
}

/// The broadcast shape's check.
///
/// Upstream: `mhc.zig:82  pub fn checkBcast`.
///
/// # Errors
/// [`MhcShape`] outside the bounds.
pub fn check_bcast(sh: BcastShape, p: Params) -> Result<(), MhcShape> {
    if sh.es < WIDTH
        || sh.rs < WIDE
        || sh.os < WIDTH
        || sh.es % 8 != 0
        || sh.rs % 8 != 0
        || sh.os % 8 != 0
    {
        return Err(MhcShape);
    }
    if !reach(sh.rows, sh.es, WIDTH)
        || !reach(sh.rows, sh.rs, WIDE)
        || !reach(sh.rows, sh.os, WIDTH)
    {
        return Err(MhcShape);
    }
    if sh.rows > i32::MAX as usize || p.iters == 0 || p.iters > i32::MAX as u32 {
        return Err(MhcShape);
    }
    Ok(())
}

/// The first layer's pre (vLLM-ERNIE's broadcast): pre of e's 4 copies x,
/// mixes with fnb `[24]``[width]` and e's own RMS.
///
/// Upstream: `mhc.zig:89  pub fn preBroadcast`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn pre_broadcast(
    e: &[f64; WIDTH],
    fnb: &[f32],
    scale: &[f32; 3],
    base: &[f32; MIXES],
    w: &[f64; WIDTH],
    p: Params,
    sum: &impl Sum,
    x: &mut [f64; WIDE],
    t: &mut [f64; WIDE],
    r: &mut Row,
) {
    for s in 0..STREAMS {
        x[s * WIDTH..][..WIDTH].copy_from_slice(e);
    }
    let q = &mut t[..WIDTH];
    for (o, &v) in q.iter_mut().zip(e.iter()) {
        *o = v * v;
    }
    let rr = 1.0 / ((sum.of(q) / WIDTH as f64).sqrt() + f64::from(p.rms_eps));
    let mut m = [0f64; MIXES];
    for (i, o) in m.iter_mut().enumerate() {
        for ((a, &v), &f) in q.iter_mut().zip(e.iter()).zip(&fnb[i * WIDTH..][..WIDTH]) {
            *a = v * f64::from(f);
        }
        *o = sum.of(q) * rr;
    }
    finish(&m, x, scale, base, w, p, sum, t, r);
}

/// pre's outputs from its 24 mixes and the row's 4 streams x.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
fn finish(
    m: &[f64; MIXES],
    x: &[f64; WIDE],
    scale: &[f32; 3],
    base: &[f32; MIXES],
    w: &[f64; WIDTH],
    p: Params,
    sum: &impl Sum,
    t: &mut [f64; WIDE],
    r: &mut Row,
) {
    let mut pw = [0f64; STREAMS];
    for k in 0..STREAMS {
        pw[k] = sigmoid(m[k] * f64::from(scale[0]) + f64::from(base[k])) + f64::from(p.hc_eps);
        r.post[k] =
            2.0 * sigmoid(m[STREAMS + k] * f64::from(scale[1]) + f64::from(base[STREAMS + k]));
    }
    let mut comb = [0f64; STREAMS * STREAMS];
    {
        let mut mm = [0f64; STREAMS * STREAMS];
        mm.copy_from_slice(&m[2 * STREAMS..][..STREAMS * STREAMS]);
        sinkhorn(
            &mm,
            scale[2],
            &base[2 * STREAMS..][..STREAMS * STREAMS]
                .try_into()
                .expect("16"),
            p,
            &mut comb,
        );
    }
    r.comb = comb;
    let (c, rest) = t.split_at_mut(WIDTH);
    for (h, o) in c.iter_mut().enumerate() {
        let mut terms = [0f64; STREAMS];
        for ((q, ps), s) in terms.iter_mut().zip(pw).zip(0..STREAMS) {
            *q = ps * x[s * WIDTH + h];
        }
        *o = sum.of(&terms);
    }
    let sq = &mut rest[..WIDTH];
    for (q, &v) in sq.iter_mut().zip(c.iter()) {
        *q = v * v;
    }
    let rn = 1.0 / (sum.of(sq) / WIDTH as f64 + f64::from(p.norm_eps)).sqrt();
    for ((o, &v), &g) in r.out.iter_mut().zip(c.iter()).zip(w.iter()) {
        *o = v * rn * g;
    }
}

/// Which way a Sinkhorn normalization sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    Row,
    Col,
}

/// comb from its 16 mixes: each row's softmax plus eps, its columns'
/// normalization, then iters - 1 rows' and columns'.
///
/// Upstream: `mhc.zig:101  pub fn sinkhorn`.
pub fn sinkhorn(
    m: &[f64; STREAMS * STREAMS],
    s2: f32,
    base: &[f32; STREAMS * STREAMS],
    p: Params,
    cm: &mut [f64; STREAMS * STREAMS],
) {
    for i in 0..STREAMS {
        let mut cl = [0f64; STREAMS];
        let mut top = f64::NEG_INFINITY;
        for (j, v) in cl.iter_mut().enumerate() {
            *v = m[STREAMS * i + j] * f64::from(s2) + f64::from(base[STREAMS * i + j]);
            top = top.max(*v);
        }
        let mut e = [0f64; STREAMS];
        for (o, &v) in e.iter_mut().zip(cl.iter()) {
            *o = (v - top).exp();
        }
        let tot = (e[0] + e[2]) + (e[1] + e[3]);
        for (j, &v) in e.iter().enumerate() {
            cm[STREAMS * i + j] = v / tot + f64::from(p.hc_eps);
        }
    }
    normalize(cm, f64::from(p.hc_eps), By::Col);
    for _ in 1..p.iters {
        normalize(cm, f64::from(p.hc_eps), By::Row);
        normalize(cm, f64::from(p.hc_eps), By::Col);
    }
}

fn normalize(cm: &mut [f64; STREAMS * STREAMS], eps: f64, by: By) {
    let mut tot = [0f64; STREAMS];
    for (i, &v) in cm.iter().enumerate() {
        tot[if by == By::Row {
            i / STREAMS
        } else {
            i % STREAMS
        }] += v;
    }
    for (i, v) in cm.iter_mut().enumerate() {
        *v /= tot[if by == By::Row {
            i / STREAMS
        } else {
            i % STREAMS
        }] + eps;
    }
}

/// The post side's rows: x rows xs apart, 4 streams rs apart in and os apart
/// out (out apart from res).
///
/// Upstream: `mhc.zig:121  pub const PostShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostShape {
    pub rows: usize,
    pub xs: usize,
    pub rs: usize,
    pub os: usize,
}

impl Default for PostShape {
    fn default() -> Self {
        PostShape {
            rows: 0,
            xs: WIDTH,
            rs: WIDE,
            os: WIDE,
        }
    }
}

/// The post shape's check.
///
/// Upstream: `mhc.zig:124  pub fn checkPost`.
///
/// # Errors
/// [`MhcShape`] outside the bounds.
pub fn check_post(sh: PostShape) -> Result<(), MhcShape> {
    if sh.xs < WIDTH
        || sh.rs < WIDE
        || sh.os < WIDE
        || sh.xs % 8 != 0
        || sh.rs % 8 != 0
        || sh.os % 8 != 0
    {
        return Err(MhcShape);
    }
    if !reach(sh.rows, sh.xs, WIDTH) || !reach(sh.rows, sh.rs, WIDE) || !reach(sh.rows, sh.os, WIDE)
    {
        return Err(MhcShape);
    }
    if sh.rows > i32::MAX as usize {
        return Err(MhcShape);
    }
    Ok(())
}

/// vLLM's mhc_post: `stream o = post[o] x + sum_i comb[i][o] res[i]`
/// (unrounded), its 5 terms summed by `sum.of`.
///
/// Upstream: `mhc.zig:131  pub fn post`.
pub fn post(
    x: &[f64; WIDTH],
    res: &[f64; WIDE],
    pw: &[f32; STREAMS],
    comb: &[f32; STREAMS * STREAMS],
    sum: &impl Sum,
    out: &mut [f64; WIDE],
) {
    for o in 0..STREAMS {
        for h in 0..WIDTH {
            let mut t = [0f64; STREAMS + 1];
            t[0] = f64::from(pw[o]) * x[h];
            for i in 0..STREAMS {
                t[i + 1] = f64::from(comb[i * STREAMS + o]) * res[i * WIDTH + h];
            }
            out[o * WIDTH + h] = sum.of(&t);
        }
    }
}

/// hc_head's rows: 4 streams xs apart in, one row os apart out.
///
/// Upstream: `mhc.zig:144  pub const HeadShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShape {
    pub rows: usize,
    pub xs: usize,
    pub os: usize,
}

impl Default for HeadShape {
    fn default() -> Self {
        HeadShape {
            rows: 0,
            xs: WIDE,
            os: WIDTH,
        }
    }
}

/// The head shape's check.
///
/// Upstream: `mhc.zig:147  pub fn checkHead`.
///
/// # Errors
/// [`MhcShape`] outside the bounds.
pub fn check_head(sh: HeadShape) -> Result<(), MhcShape> {
    if sh.xs < WIDE
        || sh.os < WIDTH
        || sh.xs % 8 != 0
        || sh.os % 8 != 0
        || sh.rows > i32::MAX as usize
    {
        return Err(MhcShape);
    }
    if !reach(sh.rows, sh.xs, WIDE) || !reach(sh.rows, sh.os, WIDTH) {
        return Err(MhcShape);
    }
    Ok(())
}

/// vLLM's hc_head: `pre = sigmoid(m r scale + base) + hc_eps`,
/// `r = 1 / sqrt(mean + eps)`, `out = sum_s pre_s x_s`.
///
/// Upstream: `mhc.zig:155  pub fn head`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn head(
    x: &[f64; WIDE],
    fnw: &[f32],
    scale: f32,
    base: &[f32; STREAMS],
    rms_eps: f32,
    hc_eps: f32,
    sum: &impl Sum,
    t: &mut [f64; WIDE],
    out: &mut [f64; WIDTH],
) {
    for (o, &v) in t.iter_mut().zip(x.iter()) {
        *o = v * v;
    }
    let r = 1.0 / (sum.of(&t[..]) / WIDE as f64 + f64::from(rms_eps)).sqrt();
    let mut pw = [0f64; STREAMS];
    for (i, o) in pw.iter_mut().enumerate() {
        for ((q, &v), &f) in t.iter_mut().zip(x.iter()).zip(&fnw[i * WIDE..][..WIDE]) {
            *q = v * f64::from(f);
        }
        *o =
            sigmoid(sum.of(&t[..]) * r * f64::from(scale) + f64::from(base[i])) + f64::from(hc_eps);
    }
    for (h, o) in out.iter_mut().enumerate() {
        let mut terms = [0f64; STREAMS];
        // stream s is at s * WIDTH + h
        for (s, q) in terms.iter_mut().enumerate() {
            *q = pw[s] * x[s * WIDTH + h];
        }
        *o = sum.of(&terms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::Exact;
    use tensorfold_core::contract::zig_random::Random;

    fn params() -> Params {
        Params {
            rms_eps: 0.0,
            hc_eps: 0.0,
            norm_eps: 0.0,
            iters: 1,
        }
    }

    /// Upstream `mhc_test.zig:5 p`.
    fn upstream_params() -> Params {
        Params {
            rms_eps: 1e-6,
            hc_eps: 1e-6,
            norm_eps: 1e-6,
            iters: 20,
        }
    }

    /// vLLM's `mhc_pre_torch`: `mixes = x fn^T / (sqrt(mean x^2) + eps)`,
    /// pre, post, comb (softmax, then dim -2, dim -1 in turn).
    ///
    /// Upstream: `mhc_test.zig:8  fn vendor`.
    ///
    /// Adaptation: Zig's `Random.float(f32)` draws f32 directly; the core
    /// restatement exposes `float() -> f64` and `intRangeAtMost(i32)` as
    /// `float()` / `int_range_i32`, so f32 draws are cast. Every walk compares
    /// the port with its own vendor over the same buffers, so the assertions
    /// are independent of the stream's exact values.
    #[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
    #[allow(clippy::needless_range_loop)] // mirrors upstream's 4x4 loops
    fn vendor(
        x: &[f64; WIDE],
        fnw: &[f32],
        scale: [f32; 3],
        base: &[f32; MIXES],
        w: &[f64; WIDTH],
        p: Params,
        out: &mut Row,
    ) {
        let mut ss = 0.0f64;
        for &v in x.iter() {
            ss += v * v;
        }
        let mut m = [0.0f64; MIXES];
        for (i, o) in m.iter_mut().enumerate() {
            for (&v, &f) in x.iter().zip(fnw[i * WIDE..][..WIDE].iter()) {
                *o += v * f64::from(f);
            }
            *o /= (ss / WIDE as f64).sqrt() + f64::from(p.rms_eps);
        }
        let mut pw = [0.0f64; STREAMS];
        for k in 0..STREAMS {
            pw[k] = 1.0 / (1.0 + (-(m[k] * f64::from(scale[0]) + f64::from(base[k]))).exp())
                + f64::from(p.hc_eps);
            out.post[k] = 1.0
                / (1.0
                    + (-(m[STREAMS + k] * f64::from(scale[1]) + f64::from(base[STREAMS + k])))
                        .exp())
                * 2.0;
        }
        let mut c = [[0.0f64; STREAMS]; STREAMS];
        for i in 0..STREAMS {
            let mut tot = 0.0f64;
            for j in 0..STREAMS {
                let idx = 2 * STREAMS + STREAMS * i + j;
                c[i][j] = (m[idx] * f64::from(scale[2]) + f64::from(base[idx])).exp();
                tot += c[i][j];
            }
            for j in 0..STREAMS {
                c[i][j] = c[i][j] / tot + f64::from(p.hc_eps);
            }
        }
        for it in 0..p.iters {
            if it > 0 {
                for i in 0..STREAMS {
                    let tot = c[i][0] + c[i][1] + c[i][2] + c[i][3];
                    for j in 0..STREAMS {
                        c[i][j] /= tot + f64::from(p.hc_eps);
                    }
                }
            }
            for j in 0..STREAMS {
                let tot = c[0][j] + c[1][j] + c[2][j] + c[3][j];
                for i in 0..STREAMS {
                    c[i][j] /= tot + f64::from(p.hc_eps);
                }
            }
        }
        for i in 0..STREAMS {
            for j in 0..STREAMS {
                out.comb[STREAMS * i + j] = c[i][j];
            }
        }
        let mut li = [0.0f64; WIDTH];
        let mut s2 = 0.0f64;
        for (d, o) in li.iter_mut().enumerate() {
            for s in 0..STREAMS {
                *o += pw[s] * x[s * WIDTH + d];
            }
            s2 += *o * *o;
        }
        for ((o, &v), &g) in out.out.iter_mut().zip(li.iter()).zip(w.iter()) {
            *o = v / (s2 / WIDTH as f64 + f64::from(p.norm_eps)).sqrt() * g;
        }
    }

    /// Upstream: `mhc_test.zig:52  test "a row is vLLM's mhc_pre with ERNIE's
    /// mix RMS and the norm, at a typical scale and at a tiny one"`.
    #[test]
    fn a_row_is_vllms_mhc_pre_with_ernies_mix_rms_and_the_norm_at_typical_and_tiny_scale() {
        let mut prng = Random::new(0x6d6863);
        let mut fnw = vec![0f32; MIXES * WIDE];
        for f in fnw.iter_mut() {
            *f = ((prng.float() * 2.0 - 1.0) * 0.02) as f32;
        }
        let scale = [0.7f32, 1.3, 2.1];
        let mut base = [0f32; MIXES];
        for b in base.iter_mut() {
            *b = (prng.float() * 2.0 - 1.0) as f32;
        }
        let mut x = [0f64; WIDE];
        let mut t = [0f64; WIDE];
        let mut w = [0f64; WIDTH];
        for g in w.iter_mut() {
            *g = prng.float() * 2.0;
        }
        let p = upstream_params();
        // a row near unit RMS, then one of values below 1e-6: there the mix
        // RMS's eps outweighs sqrt(mean)
        for mag in [1.0f64, 1e-6] {
            for v in x.iter_mut() {
                *v = (prng.float() * 2.0 - 1.0) * mag;
            }
            let mut got = Row::default();
            let mut want = Row::default();
            pre(&x, &fnw, &scale, &base, &w, p, &Exact, &mut t, &mut got);
            vendor(&x, &fnw, scale, &base, &w, p, &mut want);
            for (&g, &v) in got.post.iter().zip(want.post.iter()) {
                assert!((v - g).abs() <= 1e-12, "post got {g} want {v}");
            }
            for (&g, &v) in got.comb.iter().zip(want.comb.iter()) {
                assert!((v - g).abs() <= 1e-12, "comb got {g} want {v}");
            }
            for (&g, &v) in got.out.iter().zip(want.out.iter()) {
                assert!(
                    (v - g).abs() <= 1e-10 * (1.0 + v.abs()),
                    "out got {g} want {v}"
                );
            }
            let mut cols = [0.0f64; STREAMS];
            for (i, &v) in got.comb.iter().enumerate() {
                cols[i % STREAMS] += v;
            }
            for v in cols {
                assert!((v - 1.0).abs() <= 1e-5, "column sum {v}");
            }
        }
    }

    /// Upstream: `mhc_test.zig:84  test "the mix RMS is 1 / (sqrt(mean) + eps),
    /// not the plain 1 / sqrt(mean + eps)"`.
    #[test]
    fn the_mix_rms_is_one_over_sqrt_mean_plus_eps_not_the_plain_one() {
        assert_eq!(1.0 / (4.0f64.sqrt() + 0.5), mix_rms(4.0 * WIDE as f64, 0.5));
        assert!(mix_rms(1e-12 * WIDE as f64, 1e-6) > 100.0 / (1e-12 + 1e-6f64).sqrt());
    }

    /// Upstream: `mhc_test.zig:89  test "check refuses narrow or unaligned
    /// rows, more rows than the grid and no Sinkhorn round"`.
    #[test]
    fn check_refuses_narrow_or_unaligned_rows_more_rows_than_the_grid_and_no_sinkhorn_round() {
        let p = upstream_params();
        check(
            Shape {
                rows: 1,
                ..Shape::default()
            },
            p,
        )
        .expect("one row");
        check(
            Shape {
                rows: 64,
                xs: WIDE + 8,
                os: WIDTH + 8,
            },
            p,
        )
        .expect("padded strides");
        let row1 = Shape {
            rows: 1,
            ..Shape::default()
        };
        assert_eq!(
            check(
                Shape {
                    xs: WIDE - 8,
                    ..row1
                },
                p
            ),
            Err(MhcShape)
        );
        assert_eq!(
            check(
                Shape {
                    os: WIDTH + 4,
                    ..row1
                },
                p
            ),
            Err(MhcShape)
        );
        assert_eq!(
            check(
                Shape {
                    rows: i32::MAX as usize + 1,
                    ..Shape::default()
                },
                p
            ),
            Err(MhcShape)
        );
        let none = Params { iters: 0, ..p };
        assert_eq!(check(row1, none), Err(MhcShape));
    }

    /// Upstream: `mhc_test.zig:100  test "the broadcast is pre of e's 4 copies,
    /// as vLLM-ERNIE's test holds it, with fnb fn's 4 column blocks summed"`.
    #[test]
    fn the_broadcast_is_pre_of_es_four_copies_with_fnb_fns_four_column_blocks_summed() {
        let mut prng = Random::new(0x62636173);
        let mut fnw = vec![0f32; MIXES * WIDE];
        // multiples of 2^-12, e's of 2^-8 (or 2^-30): products, sums and fnb
        // exact, so both orders agree bit for bit
        for f in fnw.iter_mut() {
            *f = prng.int_range_i32(-40, 40) as f32 / 4096.0;
        }
        let mut fnb = vec![0f32; MIXES * WIDTH];
        for m in 0..MIXES {
            for d in 0..WIDTH {
                let mut s = 0f32;
                for k in 0..STREAMS {
                    s += fnw[m * WIDE + k * WIDTH + d];
                }
                fnb[m * WIDTH + d] = s;
            }
        }
        let scale = [0.7f32, 1.3, 2.1];
        let mut base = [0f32; MIXES];
        for b in base.iter_mut() {
            *b = (prng.float() * 2.0 - 1.0) as f32;
        }
        let mut w = [0f64; WIDTH];
        for g in w.iter_mut() {
            *g = prng.float() * 2.0;
        }
        let p = upstream_params();
        let mut x = [0f64; WIDE];
        let mut x4 = [0f64; WIDE];
        let mut t = [0f64; WIDE];
        let mut e = [0f64; WIDTH];
        for unit in [1.0 / 256.0, 1.0 / 1_073_741_824.0] {
            for v in e.iter_mut() {
                *v = f64::from(prng.int_range_i32(-512, 512)) * unit;
            }
            let mut got = Row::default();
            let mut want = Row::default();
            pre_broadcast(
                &e, &fnb, &scale, &base, &w, p, &Exact, &mut x4, &mut t, &mut got,
            );
            for s in 0..STREAMS {
                x[s * WIDTH..][..WIDTH].copy_from_slice(&e);
            }
            assert_eq!(x, x4);
            pre(&x, &fnw, &scale, &base, &w, p, &Exact, &mut t, &mut want);
            assert_eq!(want.post, got.post);
            assert_eq!(want.comb, got.comb);
            assert_eq!(want.out, got.out);
        }
    }

    /// Upstream: `mhc_test.zig:141  test "checkBcast refuses narrow or unaligned
    /// rows, more rows than the grid and no Sinkhorn round"`.
    #[test]
    fn check_bcast_refuses_narrow_or_unaligned_rows_more_rows_than_the_grid_and_no_sinkhorn_round()
    {
        let p = upstream_params();
        check_bcast(
            BcastShape {
                rows: 1,
                ..BcastShape::default()
            },
            p,
        )
        .expect("one row");
        check_bcast(
            BcastShape {
                rows: 8,
                es: WIDTH + 8,
                rs: WIDE + 8,
                os: WIDTH + 8,
            },
            p,
        )
        .expect("padded strides");
        let row1 = BcastShape {
            rows: 1,
            ..BcastShape::default()
        };
        assert_eq!(
            check_bcast(
                BcastShape {
                    es: WIDTH - 8,
                    ..row1
                },
                p
            ),
            Err(MhcShape)
        );
        assert_eq!(
            check_bcast(BcastShape { rs: WIDTH, ..row1 }, p),
            Err(MhcShape)
        );
        assert_eq!(
            check_bcast(
                BcastShape {
                    os: WIDTH + 4,
                    ..row1
                },
                p
            ),
            Err(MhcShape)
        );
        assert_eq!(
            check_bcast(
                BcastShape {
                    rows: i32::MAX as usize + 1,
                    ..BcastShape::default()
                },
                p
            ),
            Err(MhcShape)
        );
        let none = Params { iters: 0, ..p };
        assert_eq!(check_bcast(row1, none), Err(MhcShape));
    }

    /// Upstream: `mhc_test.zig:153  test "post is vLLM's mhc_post_torch:
    /// einsum(comb, res) over the input streams, plus post times x"`.
    #[test]
    fn post_is_vllms_mhc_post_torch_einsum_comb_res_over_the_input_streams_plus_post_times_x() {
        let mut prng = Random::new(0x706f7374);
        let mut x = [0f64; WIDTH];
        let mut res = [0f64; WIDE];
        for v in x.iter_mut() {
            *v = prng.float() * 4.0 - 2.0;
        }
        for v in res.iter_mut() {
            *v = prng.float() * 4.0 - 2.0;
        }
        let mut pw = [0f32; STREAMS];
        let mut comb = [0f32; STREAMS * STREAMS];
        for v in pw.iter_mut() {
            *v = (prng.float() * 2.0) as f32;
        }
        for v in comb.iter_mut() {
            *v = prng.float() as f32;
        }
        let mut got = [0f64; WIDE];
        post(&x, &res, &pw, &comb, &Exact, &mut got);
        for j in 0..STREAMS {
            for d in 0..WIDTH {
                let mut want = f64::from(pw[j]) * x[d];
                for i in 0..STREAMS {
                    want += f64::from(comb[4 * i + j]) * res[i * WIDTH + d];
                }
                assert!(
                    (want - got[j * WIDTH + d]).abs() <= 1e-12,
                    "got {} want {want}",
                    got[j * WIDTH + d]
                );
            }
        }
    }

    /// Upstream: `mhc_test.zig:173  test "checkPost refuses narrow or unaligned
    /// rows and more rows than the grid"`.
    #[test]
    fn check_post_refuses_narrow_or_unaligned_rows_and_more_rows_than_the_grid() {
        check_post(PostShape {
            rows: 1,
            ..PostShape::default()
        })
        .expect("one row");
        check_post(PostShape {
            rows: 8,
            xs: WIDTH + 8,
            rs: WIDE + 8,
            os: WIDE,
        })
        .expect("padded strides");
        let row1 = PostShape {
            rows: 1,
            ..PostShape::default()
        };
        assert_eq!(
            check_post(PostShape {
                xs: WIDTH - 8,
                ..row1
            }),
            Err(MhcShape)
        );
        assert_eq!(
            check_post(PostShape {
                rs: WIDE + 4,
                ..row1
            }),
            Err(MhcShape)
        );
        assert_eq!(check_post(PostShape { os: WIDTH, ..row1 }), Err(MhcShape));
        assert_eq!(
            check_post(PostShape {
                rows: i32::MAX as usize + 1,
                ..PostShape::default()
            }),
            Err(MhcShape)
        );
    }

    /// Upstream: `mhc_test.zig:182  test "head is vLLM's hc_head_fuse: the plain
    /// RMS, sigmoid of the scaled mixes plus base and hc_eps, the collapse"`.
    #[test]
    fn head_is_vllms_hc_head_fuse_the_plain_rms_sigmoid_of_scaled_mixes_plus_base_and_hc_eps_the_collapse()
     {
        let mut prng = Random::new(0x68656164);
        let mut fnw = vec![0f32; STREAMS * WIDE];
        for f in fnw.iter_mut() {
            *f = ((prng.float() * 2.0 - 1.0) * 0.02) as f32;
        }
        let base = [0.3f32, -0.2, 0.1, 0.5];
        let scale = 0.7f32;
        let mut x = [0f64; WIDE];
        let mut t = [0f64; WIDE];
        for v in x.iter_mut() {
            *v = prng.float() * 2.0 - 1.0;
        }
        let mut got = [0f64; WIDTH];
        head(&x, &fnw, scale, &base, 1e-6, 1e-6, &Exact, &mut t, &mut got);
        let mut ss = 0.0f64;
        for &v in x.iter() {
            ss += v * v;
        }
        let r = 1.0 / (ss / WIDE as f64 + 1e-6).sqrt();
        let mut pw = [0.0f64; STREAMS];
        for (m, o) in pw.iter_mut().enumerate() {
            let mut dot = 0.0f64;
            for (&v, &f) in x.iter().zip(fnw[m * WIDE..][..WIDE].iter()) {
                dot += v * f64::from(f);
            }
            *o = 1.0 / (1.0 + (-(dot * r * f64::from(scale) + f64::from(base[m]))).exp()) + 1e-6;
        }
        for (d, &g) in got.iter().enumerate() {
            let mut want = 0.0f64;
            for s in 0..STREAMS {
                want += pw[s] * x[s * WIDTH + d];
            }
            assert!((want - g).abs() <= 1e-12, "got {g} want {want}");
        }
    }

    /// Upstream: `mhc_test.zig:214  test "checkHead refuses narrow or unaligned
    /// rows and more rows than the grid"`.
    #[test]
    fn check_head_refuses_narrow_or_unaligned_rows_and_more_rows_than_the_grid() {
        check_head(HeadShape {
            rows: 1,
            ..HeadShape::default()
        })
        .expect("one row");
        let row1 = HeadShape {
            rows: 1,
            ..HeadShape::default()
        };
        assert_eq!(check_head(HeadShape { xs: WIDTH, ..row1 }), Err(MhcShape));
        assert_eq!(
            check_head(HeadShape {
                os: WIDTH + 4,
                ..row1
            }),
            Err(MhcShape)
        );
        assert_eq!(
            check_head(HeadShape {
                rows: i32::MAX as usize + 1,
                ..HeadShape::default()
            }),
            Err(MhcShape)
        );
    }

    /// Upstream: `mhc_test.zig:221  test "the four checks refuse strides whose
    /// furthest offset, (rows - 1) stride + the row's span - 1, would pass
    /// i64"`.
    #[test]
    fn the_four_checks_refuse_strides_whose_furthest_offset_would_pass_i64() {
        let top = i64::MAX as usize + 1;
        let p = upstream_params();
        let no = Err(MhcShape);
        // two rows: the largest 8-aligned strides are 2^63 less the span the
        // kernel reads or writes a row, then 8 more
        check(
            Shape {
                rows: 2,
                xs: top - WIDE,
                os: top - WIDTH,
            },
            p,
        )
        .expect("exact reach");
        assert_eq!(
            check(
                Shape {
                    rows: 2,
                    xs: top - WIDE + 8,
                    os: top - WIDTH,
                },
                p
            ),
            no
        );
        assert_eq!(
            check(
                Shape {
                    rows: 2,
                    xs: top - WIDE,
                    os: top - WIDTH + 8,
                },
                p
            ),
            no
        );
        // the launch's cast traps
        assert_eq!(
            check(
                Shape {
                    rows: 1,
                    xs: top,
                    ..Shape::default()
                },
                p
            ),
            no
        );
        check_bcast(
            BcastShape {
                rows: 2,
                es: top - WIDTH,
                rs: top - WIDE,
                os: top - WIDTH,
            },
            p,
        )
        .expect("exact reach");
        assert_eq!(
            check_bcast(
                BcastShape {
                    rows: 2,
                    es: top - WIDTH + 8,
                    rs: top - WIDE,
                    os: top - WIDTH,
                },
                p
            ),
            no
        );
        assert_eq!(
            check_bcast(
                BcastShape {
                    rows: 2,
                    es: top - WIDTH,
                    rs: top - WIDE + 8,
                    os: top - WIDTH,
                },
                p
            ),
            no
        );
        assert_eq!(
            check_bcast(
                BcastShape {
                    rows: 2,
                    es: top - WIDTH,
                    rs: top - WIDE,
                    os: top - WIDTH + 8,
                },
                p
            ),
            no
        );
        check_post(PostShape {
            rows: 2,
            xs: top - WIDTH,
            rs: top - WIDE,
            os: top - WIDE,
        })
        .expect("exact reach");
        assert_eq!(
            check_post(PostShape {
                rows: 2,
                xs: top - WIDTH + 8,
                rs: top - WIDE,
                os: top - WIDE,
            }),
            no
        );
        assert_eq!(
            check_post(PostShape {
                rows: 2,
                xs: top - WIDTH,
                rs: top - WIDE + 8,
                os: top - WIDE,
            }),
            no
        );
        assert_eq!(
            check_post(PostShape {
                rows: 2,
                xs: top - WIDTH,
                rs: top - WIDE,
                os: top - WIDE + 8,
            }),
            no
        );
        check_head(HeadShape {
            rows: 2,
            xs: top - WIDE,
            os: top - WIDTH,
        })
        .expect("exact reach");
        assert_eq!(
            check_head(HeadShape {
                rows: 2,
                xs: top - WIDE + 8,
                os: top - WIDTH,
            }),
            no
        );
        assert_eq!(
            check_head(HeadShape {
                rows: 2,
                xs: top - WIDE,
                os: top - WIDTH + 8,
            }),
            no
        );
        // three rows: half the room
        check(
            Shape {
                rows: 3,
                xs: (top - WIDE) / 2,
                os: WIDTH,
            },
            p,
        )
        .expect("half room");
        assert_eq!(
            check(
                Shape {
                    rows: 3,
                    xs: (top - WIDE) / 2 + 8,
                    os: WIDTH,
                },
                p
            ),
            no
        );
    }

    /// Port-added: the earlier shape checks and an all-ones row through pre,
    /// post, head and the exact sum. Upstream's ten walks in `mhc_test.zig`
    /// are mirrored above.
    #[test]
    fn the_mhc_row_is_analytic_on_ones() {
        let p = params();
        check(Shape::default(), p).expect("the default shape");
        assert!(
            check(
                Shape {
                    xs: WIDE - 1,
                    ..Shape::default()
                },
                p
            )
            .is_err()
        );
        assert!(
            check(
                Shape {
                    rows: i32::MAX as usize + 1,
                    ..Shape::default()
                },
                p
            )
            .is_err()
        );
        assert!(check(Shape::default(), Params { iters: 0, ..p }).is_err());
        check_bcast(BcastShape::default(), p).expect("the default bcast");
        check_post(PostShape::default()).expect("the default post");
        check_head(HeadShape::default()).expect("the default head");

        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(mix_rms(0.0, 0.5), 2.0);
        assert_eq!(Exact.of(&[1.0, 2.0, 3.0]), 6.0);

        let x = [1.0f64; WIDE];
        // pre's mix matrix is [mixes][wide] (upstream `fnw[i * wide ..][0..wide]`);
        // a heap Vec keeps this test's frame small.
        let fnw = vec![0f32; MIXES * WIDE];
        let scale = [0f32; 3];
        let base = [0f32; MIXES];
        let w = [1.0f64; WIDTH];
        let mut t = [0f64; WIDE];
        let mut r = Row::default();
        pre(&x, &fnw, &scale, &base, &w, p, &Exact, &mut t, &mut r);
        for v in r.post {
            assert_eq!(v, 1.0);
        }
        for v in r.comb {
            assert_eq!(v, 0.25);
        }
        for v in r.out {
            assert!((v - 1.0).abs() < 1e-15);
        }

        let res = [1.0f64; WIDE];
        let pw = [1f32; STREAMS];
        let comb = [0f32; STREAMS * STREAMS];
        let mut out = [0f64; WIDE];
        let xw = [1.0f64; WIDTH];
        post(&xw, &res, &pw, &comb, &Exact, &mut out);
        assert!(out.iter().all(|&v| v == 1.0));

        let mut t = [0f64; WIDE];
        let mut head_out = [0f64; WIDTH];
        head(
            &x,
            &fnw[..STREAMS * WIDE],
            0.0,
            &[0f32; STREAMS],
            0.0,
            0.0,
            &Exact,
            &mut t,
            &mut head_out,
        );
        // four streams of weight 0.5 over ones
        for v in head_out {
            assert!((v - 2.0).abs() < 1e-15);
        }
    }
}
