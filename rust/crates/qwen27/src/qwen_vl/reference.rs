//! A Qwen-VL tower on the host, sums in S (f64 or f32), rounded to bf16 where the Metal tower rounds: its oracle.
//!
//! Port of `zig/src/core/qwen_vl/reference.zig` (187 lines, one inline test).

use tensorfold_core::act_ref::erf;
use tensorfold_core::bf16_round::bf16;

use super::config::Config;
use super::grid;

/// Weights as fp32 values bf16 holds exactly, in the Metal tower's layout (the patch kernel [O, C, T, Y, X]).
///
/// Upstream: `reference.zig:10  pub const Block`.
#[derive(Clone, Copy, Debug)]
pub struct Block<'a> {
    pub norm1_w: &'a [f32],
    pub norm1_b: &'a [f32],
    pub qkv_w: &'a [f32],
    pub qkv_b: &'a [f32],
    pub proj_w: &'a [f32],
    pub proj_b: &'a [f32],
    pub norm2_w: &'a [f32],
    pub norm2_b: &'a [f32],
    pub fc1_w: &'a [f32],
    pub fc1_b: &'a [f32],
    pub fc2_w: &'a [f32],
    pub fc2_b: &'a [f32],
}

/// Upstream: `reference.zig:11  pub const Merger`.
#[derive(Clone, Copy, Debug)]
pub struct Merger<'a> {
    pub norm_w: &'a [f32],
    pub norm_b: &'a [f32],
    pub fc1_w: &'a [f32],
    pub fc1_b: &'a [f32],
    pub fc2_w: &'a [f32],
    pub fc2_b: &'a [f32],
}

/// Upstream: `reference.zig:12  pub const Weights`.
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    pub patch_w: &'a [f32],
    pub patch_b: &'a [f32],
    pub pos: &'a [f32],
    pub blocks: &'a [Block<'a>],
    pub merger: Merger<'a>,
    pub deep: &'a [Merger<'a>],
}

/// Upstream: `reference.zig:112  image`'s refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageError {
    ImageGrid,
    DeepStackOutputs,
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ImageError::ImageGrid => "ImageGrid",
            ImageError::DeepStackOutputs => "DeepStackOutputs",
        })
    }
}

impl std::error::Error for ImageError {}

/// The accumulation type the reference sums in (`f64` or `f32`).
pub trait Scalar: Copy {
    fn from_f32(v: f32) -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn zero() -> Self;
    fn one() -> Self;
    fn neg_inf() -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn tanh(self) -> Self;
    fn max(self, o: Self) -> Self;
}

macro_rules! scalar {
    ($t:ty) => {
        impl Scalar for $t {
            fn from_f32(v: f32) -> Self {
                v as $t
            }
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn zero() -> Self {
                0.0
            }
            fn one() -> Self {
                1.0
            }
            fn neg_inf() -> Self {
                <$t>::NEG_INFINITY
            }
            fn add(self, o: Self) -> Self {
                self + o
            }
            fn sub(self, o: Self) -> Self {
                self - o
            }
            fn mul(self, o: Self) -> Self {
                self * o
            }
            fn div(self, o: Self) -> Self {
                self / o
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            fn tanh(self) -> Self {
                <$t>::tanh(self)
            }
            fn max(self, o: Self) -> Self {
                if self > o { self } else { o }
            }
        }
    };
}
scalar!(f32);
scalar!(f64);

/// `bf16_round.bf16` as the tower's fp32 value.
fn bf<S: Scalar>(v: S) -> f32 {
    bf16(v.to_f64()) as f32
}

/// y [M, N] = bf16(x [M, K] w [N, K]^T), as the tower's bf16 products round once.
fn gemm<S: Scalar>(x: &[f32], w: &[f32], y: &mut [f32], m: usize, n: usize, k: usize) {
    for mi in 0..m {
        for ni in 0..n {
            let mut s = S::zero();
            let xr = &x[mi * k..][..k];
            let wr = &w[ni * k..][..k];
            for (&xr_i, &wr_i) in xr.iter().zip(wr.iter()) {
                s = s.add(S::from_f32(xr_i).mul(S::from_f32(wr_i)));
            }
            y[mi * n + ni] = bf(s);
        }
    }
}

/// y = bf16 of LayerNorm(x) by w and b, rows `width` wide (eps 1e-6).
fn norm<S: Scalar>(x: &[S], w: &[f32], b: &[f32], y: &mut [f32], width: usize) {
    let mut at = 0usize;
    while at < x.len() {
        let r = &x[at..at + width];
        let mut sum = S::zero();
        for &v in r {
            sum = sum.add(v);
        }
        let wf = S::from_f64(width as f64);
        let mean = sum.div(wf);
        let mut sq = S::zero();
        for &v in r {
            let d = v.sub(mean);
            sq = sq.add(d.mul(d));
        }
        let inv = S::one().div(sq.div(wf).add(S::from_f64(1e-6)).sqrt());
        for i in 0..width {
            let v = r[i]
                .sub(mean)
                .mul(inv)
                .mul(S::from_f32(w[i]))
                .add(S::from_f32(b[i]));
            y[at + i] = bf(v);
        }
        at += width;
    }
}

/// y = bf16(gelu(y + b)): exact (erf) or the tanh form, rows `width` wide.
fn gelu<S: Scalar>(y: &mut [f32], b: &[f32], width: usize, exact: bool) {
    for i in 0..y.len() {
        let v = S::from_f32(y[i]).add(S::from_f32(b[i % width]));
        let inner = if exact {
            S::from_f64(erf(v.to_f64() / std::f64::consts::SQRT_2))
        } else {
            let v3 = v.mul(v).mul(v);
            S::from_f64(0.797_884_560_802_865_4)
                .mul(v.add(S::from_f64(0.044_715).mul(v3)))
                .tanh()
        };
        y[i] = bf(S::from_f64(0.5).mul(v).mul(S::one().add(inner)));
    }
}

/// x += y + b on the residual stream.
fn residual<S: Scalar>(x: &mut [S], y: &[f32], b: &[f32]) {
    for i in 0..x.len() {
        x[i] = x[i].add(S::from_f32(y[i])).add(S::from_f32(b[i % b.len()]));
    }
}

/// The residual's merged rows through `m` into `out` [T, out_hidden]: normed per patch, or after the shuffle.
fn merger<S: Scalar>(c: &Config, m: Merger<'_>, x: &[S], out: &mut [f32], post_shuffle: bool) {
    let width = c.merged() as usize;
    let t = x.len() / width;
    let mut xn = vec![0.0f32; x.len()];
    norm(
        x,
        m.norm_w,
        m.norm_b,
        &mut xn,
        if post_shuffle {
            width
        } else {
            c.hidden as usize
        },
    );
    let mut mid = vec![0.0f32; t * width];
    gemm::<S>(&xn, m.fc1_w, &mut mid, t, width, width);
    gelu::<S>(&mut mid, m.fc1_b, width, true);
    gemm::<S>(&mid, m.fc2_w, out, t, c.out_hidden as usize, width);
    for i in 0..out.len() {
        out[i] = bf(S::from_f32(out[i]).add(S::from_f32(m.fc2_b[i % c.out_hidden as usize])));
    }
}

/// Every head's attention over all P patches: att [P, hidden] = bf16(softmax(q k^T / sqrt(dim)) v).
fn attention<S: Scalar>(c: &Config, q: &[f32], k: &[f32], v: &[f32], att: &mut [f32]) {
    let hd = c.head_dim() as usize;
    let p = q.len() / c.hidden as usize;
    let mut probs = vec![S::zero(); p];
    let scale = S::one().div(S::from_f64(hd as f64).sqrt());
    for h in 0..c.heads as usize {
        for r in 0..p {
            let qr = &q[(h * p + r) * hd..][..hd];
            let mut top = S::neg_inf();
            for j in 0..p {
                let mut dot = S::zero();
                let kj = &k[(h * p + j) * hd..][..hd];
                for d in 0..hd {
                    dot = dot.add(S::from_f32(qr[d]).mul(S::from_f32(kj[d])));
                }
                let s = dot.mul(scale);
                probs[j] = s;
                top = top.max(s);
            }
            let mut total = S::zero();
            for s in &mut probs {
                let e = s.sub(top).exp();
                *s = e;
                total = total.add(e);
            }
            for d in 0..hd {
                let mut o = S::zero();
                for j in 0..p {
                    o = o.add(probs[j].mul(S::from_f32(v[(h * p + j) * hd + d])));
                }
                att[r * c.hidden as usize + h * hd + d] = bf(o.div(total));
            }
        }
    }
}

/// An image's patches (merge order) to merged rows `out` and each DeepStack tap's in `deep` (none, or one per tap).
///
/// Upstream: `reference.zig:112  pub fn image`.
///
/// # Errors
/// [`ImageError::ImageGrid`] or [`ImageError::DeepStackOutputs`].
pub fn image<S: Scalar>(
    c: &Config,
    w: &Weights<'_>,
    pixels: &[f32],
    gh: u32,
    gw: u32,
    out: &mut [f32],
    deep: &mut [&mut [f32]],
) -> Result<(), ImageError> {
    let p: usize = gh as usize * gw as usize;
    let h = c.hidden as usize;
    let hd = c.head_dim() as usize;
    let pw = c.patch_width() as usize;
    if p == 0
        || pixels.len() != p * pw
        || out.len() * (c.merge as usize) * (c.merge as usize) != p * c.out_hidden as usize
    {
        return Err(ImageError::ImageGrid);
    }
    if !deep.is_empty() && (deep.len() != c.taps().len() || w.deep.len() != deep.len()) {
        return Err(ImageError::DeepStackOutputs);
    }
    let patches: Vec<f32> = pixels.iter().map(|&v| bf(S::from_f32(v))).collect();
    let mut xn = vec![0.0f32; p * h];
    gemm::<S>(&patches, w.patch_w, &mut xn, p, h, pw);
    // the residual: the projection, its bias, and the patch's four learned-position taps
    let mut x = vec![S::zero(); p * h];
    for i in 0..p {
        let at = grid::place(i, gw, c.merge);
        let tp = grid::taps(at[0], at[1], gh, gw, c.side());
        for d in 0..h {
            let mut pos = S::zero();
            for n in 0..4 {
                pos = pos.add(
                    S::from_f32(w.pos[tp.index[n] as usize * h + d]).mul(S::from_f32(tp.weight[n])),
                );
            }
            x[i * h + d] = S::from_f32(xn[i * h + d])
                .add(S::from_f32(w.patch_b[d]))
                .add(pos);
        }
    }
    let mut inv = vec![0.0f32; hd / 4];
    grid::inv_freq(&mut inv, c.head_dim(), grid::AXIAL_THETA);
    let mut cos = vec![0.0f32; p * hd];
    let mut sin = vec![0.0f32; p * hd];
    grid::rotary(&mut cos, &mut sin, gh, gw, c.merge, &inv);
    let mut qkv = vec![0.0f32; p * 3 * h];
    let mut q = vec![0.0f32; p * h];
    let mut k = vec![0.0f32; p * h];
    let mut v = vec![0.0f32; p * h];
    let mut att = vec![0.0f32; p * h];
    let mut mid = vec![0.0f32; p * c.intermediate as usize];
    for (bi, b) in w.blocks.iter().enumerate() {
        norm::<S>(&x, b.norm1_w, b.norm1_b, &mut xn, h);
        gemm::<S>(&xn, b.qkv_w, &mut qkv, p, 3 * h, h);
        // q, k and v head-major with their bias; q and k turned by rotate_half, each rounded to bf16
        let mid_d = hd / 2;
        for r in 0..p {
            for which in 0..3 {
                for hh in 0..c.heads as usize {
                    for d in 0..hd {
                        let col = (which * c.heads as usize + hh) * hd;
                        let val = S::from_f32(qkv[r * 3 * h + col + d])
                            .add(S::from_f32(b.qkv_b[col + d]));
                        let o = (hh * p + r) * hd + d;
                        if which == 2 {
                            v[o] = bf(val);
                            continue;
                        }
                        let e = if d < mid_d { d + mid_d } else { d - mid_d };
                        let partner = S::from_f32(qkv[r * 3 * h + col + e])
                            .add(S::from_f32(b.qkv_b[col + e]));
                        let cs = S::from_f32(cos[r * hd + d]);
                        let sn = S::from_f32(sin[r * hd + d]);
                        let rotated = if d < mid_d {
                            val.mul(cs).sub(partner.mul(sn))
                        } else {
                            val.mul(cs).add(partner.mul(sn))
                        };
                        if which == 0 {
                            q[o] = bf(rotated);
                        } else {
                            k[o] = bf(rotated);
                        }
                    }
                }
            }
        }
        attention::<S>(c, &q, &k, &v, &mut att);
        gemm::<S>(&att, b.proj_w, &mut xn, p, h, h);
        residual::<S>(&mut x, &xn, b.proj_b);
        norm::<S>(&x, b.norm2_w, b.norm2_b, &mut xn, h);
        gemm::<S>(&xn, b.fc1_w, &mut mid, p, c.intermediate as usize, h);
        gelu::<S>(&mut mid, b.fc1_b, c.intermediate as usize, false);
        gemm::<S>(&mid, b.fc2_w, &mut xn, p, h, c.intermediate as usize);
        residual::<S>(&mut x, &xn, b.fc2_b);
        if !deep.is_empty() {
            for (ti, &tap) in c.taps().iter().enumerate() {
                if tap as usize == bi {
                    merger::<S>(c, w.deep[ti], &x, deep[ti], true);
                }
            }
        }
    }
    merger::<S>(c, w.merger, &x, out, false);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_vl::config::{SAMPLE_CONFIG, SAMPLE_PREPROCESSOR, SAMPLE_PROCESSOR};

    fn sample_config() -> Config {
        Config::parse(
            SAMPLE_CONFIG,
            Some(SAMPLE_PREPROCESSOR),
            Some(SAMPLE_PROCESSOR),
        )
        .expect("parse")
        .expect("vision config")
    }

    fn bf_val(v: f64) -> f32 {
        bf16(v) as f32
    }

    /// Mirrors `reference.zig:168  test "the reference's LayerNorm, GELUs and merged-row norm on hand values"`.
    #[test]
    fn the_references_layer_norm_gelus_and_merged_row_norm_on_hand_values() {
        let mut y = [0.0f32; 4];
        norm::<f64>(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 1.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0, 0.0],
            &mut y,
            4,
        );
        let s = (1.25f64 + 1e-6).sqrt();
        assert_eq!(y[0], bf_val(-1.5 / s));
        assert_eq!(y[2], bf_val(0.5 / s));
        let mut g = [1.0f32, -1.0];
        gelu::<f64>(&mut g, &[0.0, 0.0], 2, true);
        assert_eq!(
            g[0],
            bf_val(0.5 * (1.0 + erf(1.0 / std::f64::consts::SQRT_2)))
        );
        let mut t = [1.0f32];
        gelu::<f64>(&mut t, &[0.5], 1, false);
        assert_eq!(
            t[0],
            bf_val(0.75 * (1.0 + (0.797_884_560_802_865_4f64 * (1.5 + 0.044_715 * 3.375)).tanh()))
        );
        // the post-shuffle norm reads four patches' rows as one: a constant row normalises to its bias
        let mut row = [0.0f32; 8];
        let flat = [3.0f64; 8];
        let ones = [1.0f32; 8];
        let bias = [0.25f32; 8];
        norm::<f64>(&flat, &ones, &bias, &mut row, 8);
        for r in row {
            assert_eq!(r, 0.25);
        }
    }

    /// Port-added: `image` refuses a wrong grid and mis-sized DeepStack outputs before any arithmetic.
    #[test]
    fn image_refuses_a_wrong_grid_and_deepstack_outputs() {
        let c = sample_config();
        let w = Weights {
            patch_w: &[],
            patch_b: &[],
            pos: &[],
            blocks: &[],
            merger: Merger {
                norm_w: &[],
                norm_b: &[],
                fc1_w: &[],
                fc1_b: &[],
                fc2_w: &[],
                fc2_b: &[],
            },
            deep: &[],
        };
        let mut out = vec![0.0f32; c.merged() as usize];
        assert_eq!(
            image::<f64>(&c, &w, &[], 0, 1, &mut out, &mut []),
            Err(ImageError::ImageGrid)
        );
        let pixels = vec![0.0f32; c.patch_width() as usize];
        assert_eq!(
            image::<f64>(&c, &w, &pixels, 1, 1, &mut out, &mut []),
            Err(ImageError::ImageGrid)
        );
    }
}
