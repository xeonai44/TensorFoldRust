//! A PEFT LoRA folded into a projection, onto its shipped grid or into
//! dense weights quantized fresh; FP64 error.
//!
//! Port of `zig/src/core/lora_merge.zig` (255 lines). Upstream's allocator
//! arguments become owning scratch vectors; the arithmetic is unchanged.

use crate::affine4_host;
use crate::lora_quant as lq;

pub use lq::{
    agreement, alloc_quant, differing_groups, quantize, to_f32, view_of, Agreement, Quant, View,
};

/// The explicit refusals of the merge, fold and measurement paths.
///
/// Upstream: `lora_merge.zig:17  pub const Error = error{ BadShape, BadGroup,
/// NonFinite }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadShape,
    BadGroup,
    NonFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadShape => "BadShape",
            Error::BadGroup => "BadGroup",
            Error::NonFinite => "NonFinite",
        })
    }
}

impl std::error::Error for Error {}

fn quant_error(e: lq::Error) -> Error {
    match e {
        lq::Error::BadGroup => Error::BadGroup,
        lq::Error::BadLength | lq::Error::UnsupportedDType => Error::BadShape,
    }
}

/// Which LoRA factor a tensor holds (upstream `lora_merge.zig:19  pub const
/// Side`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

/// A PEFT tensor name split into the checkpoint's module key and the LoRA
/// side it holds (upstream `lora_merge.zig:22  pub const AdapterKey`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterKey<'a> {
    pub module: &'a str,
    pub side: Side,
}

/// `base_model.model.<module>.lora_{A,B}[.default].weight`, or `None` when
/// the name is anything else.
///
/// Upstream: `lora_merge.zig:25  pub fn parseAdapterKey`.
pub fn parse_adapter_key(name: &str) -> Option<AdapterKey<'_>> {
    const HEAD: &str = "base_model.model.";
    const ENDS: [(&str, Side); 4] = [
        (".lora_A.weight", Side::A),
        (".lora_B.weight", Side::B),
        (".lora_A.default.weight", Side::A),
        (".lora_B.default.weight", Side::B),
    ];
    let rest = name.strip_prefix(HEAD)?;
    for (suffix, side) in ENDS {
        if let Some(module) = rest.strip_suffix(suffix) {
            return Some(AdapterKey { module, side });
        }
    }
    None
}

/// The factors: `a` is r x k, `b` is n x r, and `scale` is alpha / r.
///
/// Upstream: `lora_merge.zig:38  pub const Lora`.
#[derive(Clone, Copy, Debug)]
pub struct Lora<'a> {
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub r: usize,
    pub scale: f64,
}

fn check_shape(n: usize, k: usize, group: usize, l: &Lora<'_>) -> Result<(), Error> {
    if group != 32 && group != 64 && group != 128 {
        return Err(Error::BadGroup);
    }
    let ak = l.r.checked_mul(k).ok_or(Error::BadShape)?;
    let bn = n.checked_mul(l.r).ok_or(Error::BadShape)?;
    n.checked_mul(k).ok_or(Error::BadShape)?;
    if n == 0 || k == 0 || k % group != 0 || l.a.len() != ak || l.b.len() != bn {
        return Err(Error::BadShape);
    }
    Ok(())
}

/// Row `o` of `scale * (B * A)`: FP64 products accumulated in order, then
/// scaled once; a zero sum stays zero.
///
/// Upstream: `lora_merge.zig:49  pub fn deltaRow`.
pub fn delta_row(l: &Lora<'_>, k: usize, o: usize, out: &mut [f64]) {
    out[..k].fill(0.0);
    for j in 0..l.r {
        let c = f64::from(l.b[o * l.r + j]);
        if c == 0.0 {
            continue;
        }
        for (d, a) in out[..k].iter_mut().zip(&l.a[j * k..j * k + k]) {
            *d += c * f64::from(*a);
        }
    }
    for d in &mut out[..k] {
        *d *= l.scale;
    }
}

fn dequant64(g: usize, v: View<'_>, i: usize) -> f64 {
    let q = (v.words[i / 8] >> (4 * (i % 8))) & 0xf;
    f64::from(affine4_host::f32_of(v.scales[i / g])) * f64::from(q)
        + f64::from(affine4_host::f32_of(v.biases[i / g]))
}

/// `dense + scale * B * A` in FP64, rounded to f32, quantized fresh into
/// `out`; `bad` is the group NonFinite names.
///
/// Upstream: `lora_merge.zig:65  pub fn mergeDense`.
///
/// # Errors
/// [`Error::BadShape`], [`Error::BadGroup`], or [`Error::NonFinite`] naming
/// the offending group in `bad`.
pub fn merge_dense(
    group: usize,
    n: usize,
    k: usize,
    dense: &[f32],
    l: &Lora<'_>,
    out: &mut Quant,
    bad: &mut usize,
) -> Result<(), Error> {
    check_shape(n, k, group, l)?;
    if dense.len() != n * k {
        return Err(Error::BadShape);
    }
    let mut delta = vec![0.0f64; k];
    let mut row = vec![0.0f32; k];
    for o in 0..n {
        delta_row(l, k, o, &mut delta);
        for ((r, &d), &x) in row
            .iter_mut()
            .zip(&dense[o * k..o * k + k])
            .zip(&delta)
        {
            *r = (f64::from(d) + x) as f32;
        }
        let words_at = o * k / 8;
        let groups_at = o * k / group;
        let q = lq::quantize_into(
            group,
            &row,
            &mut out.words[words_at..words_at + k / 8],
            &mut out.scales[groups_at..groups_at + k / group],
            &mut out.biases[groups_at..groups_at + k / group],
        )
        .map_err(quant_error)?;
        if let Some(g) = q {
            *bad = o * (k / group) + g;
            return Err(Error::NonFinite);
        }
    }
    Ok(())
}

/// The groups of `merged` that differ from `dense + scale * B * A` computed
/// again here, by the merge's own arithmetic.
///
/// Upstream: `lora_merge.zig:84  pub fn recompute`.
///
/// # Errors
/// [`Error::BadShape`], [`Error::BadGroup`], or [`Error::NonFinite`] naming
/// the offending group in `bad`.
pub fn recompute(
    group: usize,
    n: usize,
    k: usize,
    dense: &[f32],
    l: &Lora<'_>,
    merged: View<'_>,
    bad: &mut usize,
) -> Result<usize, Error> {
    let mut fresh = alloc_quant(n, k, group).map_err(quant_error)?;
    merge_dense(group, n, k, dense, l, &mut fresh, bad)?;
    Ok(differing_groups(group, view_of(&fresh), merged))
}

fn check_shipped(n: usize, k: usize, group: usize, v: View<'_>) -> Result<(), Error> {
    if v.words.len() != n * k / 8
        || v.scales.len() != n * k / group
        || v.biases.len() != v.scales.len()
    {
        return Err(Error::BadShape);
    }
    Ok(())
}

/// The nearest code to `t` on the grid `s * q + b`, q from 0 to 15,
/// whichever sign the scale has.
fn nearest(t: f64, s: f64, b: f64) -> u32 {
    ((t - b) / s).round().clamp(0.0, 15.0) as u32
}

fn code_of(words: &[u32], i: usize) -> u32 {
    (words[i / 8] >> (4 * (i % 8))) & 0xf
}

/// `shipped + scale * B * A` on each group's own grid: nearest codes, the
/// shipped tables; `bad` as in mergeDense.
///
/// Upstream: `lora_merge.zig:105  pub fn foldShipped`.
///
/// # Errors
/// [`Error::BadShape`], [`Error::BadGroup`], or [`Error::NonFinite`] naming
/// the offending group in `bad`.
pub fn fold_shipped(
    group: usize,
    n: usize,
    k: usize,
    shipped: View<'_>,
    l: &Lora<'_>,
    out: &mut Quant,
    bad: &mut usize,
) -> Result<(), Error> {
    check_shape(n, k, group, l)?;
    check_shipped(n, k, group, shipped)?;
    check_shipped(n, k, group, view_of(out))?;
    out.words.copy_from_slice(shipped.words);
    out.scales.copy_from_slice(shipped.scales);
    out.biases.copy_from_slice(shipped.biases);
    let mut delta = vec![0.0f64; k];
    for o in 0..n {
        delta_row(l, k, o, &mut delta);
        for (c, &d) in delta.iter().enumerate() {
            if d == 0.0 {
                continue; // an unchanged value keeps its shipped code
            }
            let i = o * k + c;
            let s = f64::from(affine4_host::f32_of(shipped.scales[i / group]));
            let b = f64::from(affine4_host::f32_of(shipped.biases[i / group]));
            let t = dequant64(group, shipped, i) + d;
            if !t.is_finite() || !s.is_finite() || !b.is_finite() {
                *bad = i / group;
                return Err(Error::NonFinite);
            }
            if s == 0.0 {
                continue; // every code of a zero-scale group decodes to its bias
            }
            let shift = 4 * (i % 8);
            out.words[i / 8] =
                (out.words[i / 8] & !(0xfu32 << shift)) | (nearest(t, s, b) << shift);
        }
    }
    Ok(())
}

/// The groups of `merged` that differ from `shipped + scale * B * A` folded
/// again here, by the fold's own arithmetic.
///
/// Upstream: `lora_merge.zig:134  pub fn refold`.
///
/// # Errors
/// [`Error::BadShape`], [`Error::BadGroup`], or [`Error::NonFinite`] naming
/// the offending group in `bad`.
pub fn refold(
    group: usize,
    n: usize,
    k: usize,
    shipped: View<'_>,
    l: &Lora<'_>,
    merged: View<'_>,
    bad: &mut usize,
) -> Result<usize, Error> {
    let mut again = alloc_quant(n, k, group).map_err(quant_error)?;
    fold_shipped(group, n, k, shipped, l, &mut again, bad)?;
    Ok(differing_groups(group, view_of(&again), merged))
}

/// Codes of `merged` off the nearest step to `shipped + scale * B * A`, by
/// distance, or in a group whose table moved.
///
/// Upstream: `lora_merge.zig:142  pub fn offGrid`.
///
/// # Errors
/// [`Error::BadShape`] or [`Error::BadGroup`].
pub fn off_grid(
    group: usize,
    n: usize,
    k: usize,
    shipped: View<'_>,
    l: &Lora<'_>,
    merged: View<'_>,
) -> Result<usize, Error> {
    check_shape(n, k, group, l)?;
    check_shipped(n, k, group, shipped)?;
    check_shipped(n, k, group, merged)?;
    let mut far = 0usize;
    for g in 0..shipped.scales.len() {
        if shipped.scales[g] != merged.scales[g] || shipped.biases[g] != merged.biases[g] {
            far += group;
        }
    }
    let mut delta = vec![0.0f64; k];
    for o in 0..n {
        delta_row(l, k, o, &mut delta);
        for (c, &d) in delta.iter().enumerate() {
            let i = o * k + c;
            let s = f64::from(affine4_host::f32_of(shipped.scales[i / group]));
            let q = f64::from(code_of(merged.words, i));
            if d == 0.0 || s == 0.0 {
                far += usize::from(code_of(merged.words, i) != code_of(shipped.words, i));
                continue;
            }
            // the code's place on the grid: within half a step of the
            // target, or at the end the target lies past
            let b = f64::from(affine4_host::f32_of(shipped.biases[i / group]));
            let u = (dequant64(group, shipped, i) + d - b) / s;
            far += usize::from(!((q - u).abs() <= 0.5 + 1e-9
                || (q == 0.0 && u < 0.0)
                || (q == 15.0 && u > 15.0)));
        }
    }
    Ok(far)
}

/// The error of a quantization against an FP64 reference, per column
/// (worst over rows) and in aggregate.
///
/// Upstream: `lora_merge.zig:172  pub const Error64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Error64 {
    pub worst_col: usize,
    pub worst_col_err: f64, // the largest |quantized - reference| in that column
    pub worst_col_rms: f64,
    pub rms_err: f64,
    pub max_err: f64,
}

impl Error64 {
    fn finite(&self) -> bool {
        self.worst_col_err.is_finite()
            && self.worst_col_rms.is_finite()
            && self.rms_err.is_finite()
            && self.max_err.is_finite()
    }
}

/// `num / den` as a ratio of errors: two exact zeros are equal (1), a
/// positive error over zero is infinite.
fn ratio(num: f64, den: f64) -> f64 {
    if num == 0.0 && den == 0.0 {
        1.0
    } else {
        num / den
    }
}

/// A sanity net, not a quality gate: only a merged RMS error over twice the
/// shipped one (a wrong scale, a sign) fails.
///
/// Upstream: `lora_merge.zig:190  pub const rms_sanity_bound = 2.0`.
pub const RMS_SANITY_BOUND: f64 = 2.0;

/// A merged tensor's error against `dense + scale * B * A`, beside the
/// shipped quantization's against `dense`.
///
/// Upstream: `lora_merge.zig:193  pub const Report`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub merged: Error64,
    pub shipped: Error64,
}

impl Report {
    /// The merged aggregate RMS error over the shipped one: above 1 where
    /// the delta widens the groups' ranges.
    ///
    /// Upstream: `lora_merge.zig:198  pub fn rmsRatio`.
    pub fn rms_ratio(&self) -> f64 {
        ratio(self.merged.rms_err, self.shipped.rms_err)
    }

    /// The merged worst-column error over the shipped one: printed, not
    /// gated: a chance extreme.
    ///
    /// Upstream: `lora_merge.zig:203  pub fn worstRatio`.
    pub fn worst_ratio(&self) -> f64 {
        ratio(self.merged.worst_col_err, self.shipped.worst_col_err)
    }

    /// Whether the aggregate RMS errors are finite and the merged one is
    /// within `rms_sanity_bound` of the shipped one.
    ///
    /// Upstream: `lora_merge.zig:208  pub fn withinSanity`.
    pub fn within_sanity(&self) -> bool {
        if !self.merged.finite() || !self.shipped.finite() {
            return false;
        }
        self.rms_ratio() <= RMS_SANITY_BOUND
    }
}

/// `q` against `dense + scale * B * A` (a `None` `l` is `dense` alone).
fn error_of(
    group: usize,
    n: usize,
    k: usize,
    dense: &[f32],
    l: Option<&Lora<'_>>,
    q: View<'_>,
) -> Result<Error64, Error> {
    let mut delta = vec![0.0f64; k];
    let cols_len = k.checked_mul(2).ok_or(Error::BadShape)?; // per column: worst error, sum of squares
    let mut cols = vec![0.0f64; cols_len];
    let mut all_sq = 0.0f64;
    let mut all_max = 0.0f64;
    for o in 0..n {
        if let Some(x) = l {
            delta_row(x, k, o, &mut delta);
        }
        for c in 0..k {
            let i = o * k + c;
            let e = (dequant64(group, q, i) - (f64::from(dense[i]) + delta[c])).abs();
            cols[2 * c] = cols[2 * c].max(e);
            cols[2 * c + 1] += e * e;
            all_sq += e * e;
            all_max = all_max.max(e);
        }
    }
    let mut r = Error64 {
        worst_col: 0,
        worst_col_err: 0.0,
        worst_col_rms: 0.0,
        rms_err: (all_sq / (n * k) as f64).sqrt(),
        max_err: all_max,
    };
    for c in 0..k {
        if cols[2 * c] >= r.worst_col_err {
            r.worst_col = c;
            r.worst_col_err = cols[2 * c];
            r.worst_col_rms = (cols[2 * c + 1] / n as f64).sqrt();
        }
    }
    Ok(r)
}

/// Upstream: `lora_merge.zig:248  pub fn measure`.
///
/// # Errors
/// [`Error::BadShape`] or [`Error::BadGroup`].
pub fn measure(
    group: usize,
    n: usize,
    k: usize,
    dense: &[f32],
    l: &Lora<'_>,
    shipped: View<'_>,
    merged: View<'_>,
) -> Result<Report, Error> {
    check_shape(n, k, group, l)?;
    let merged_err = error_of(group, n, k, dense, Some(l), merged)?;
    let shipped_err = error_of(group, n, k, dense, None, shipped)?;
    Ok(Report {
        merged: merged_err,
        shipped: shipped_err,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rng::Rng;

    fn alloc(n: usize, group: usize) -> Quant {
        Quant {
            words: vec![0; n / 8],
            scales: vec![0; n / group],
            biases: vec![0; n / group],
        }
    }

    fn same(a: &Quant, b: &Quant) -> bool {
        a.words == b.words && a.scales == b.scales && a.biases == b.biases
    }

    /// A bf16 dense weight (as the public checkpoints ship) of pseudo-random
    /// values, as f32.
    fn dense(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut prng = Rng::new(seed);
        (0..n * k)
            .map(|_| {
                affine4_host::f32_of(affine4_host::bf16_of((prng.float32() - 0.5) * 0.2))
            })
            .collect()
    }

    fn factors(n: usize, k: usize, r: usize, seed: u64, a: &mut [f32], b: &mut [f32]) {
        let mut prng = Rng::new(seed);
        for x in &mut a[..r * k] {
            *x = (prng.float32() - 0.5) * 0.1;
        }
        for x in &mut b[..n * r] {
            *x = (prng.float32() - 0.5) * 0.1;
        }
    }

    /// Upstream: `lora_merge_test.zig:36  test "a quantization compared with
    /// itself has error ratios of exactly 1 at every group size"`.
    #[test]
    fn a_quantization_compared_with_itself_has_error_ratios_of_exactly_1_at_every_group_size() {
        for group in [32usize, 64, 128] {
            let w = dense(4, 256, 3);
            let mut q = alloc(w.len(), group);
            assert_eq!(quantize(group, &w, &mut q), Ok(None));
            let a = [0.0f32; 256];
            let b = [0.0f32; 4];
            let l = Lora {
                a: &a,
                b: &b,
                r: 1,
                scale: 1.0,
            };
            let rep = measure(group, 4, 256, &w, &l, view_of(&q), view_of(&q))
                .expect("measure");
            assert!(rep.within_sanity() && rep.rms_ratio() == 1.0 && rep.worst_ratio() == 1.0);
            assert!(rep.merged.max_err > 0.0);
        }
    }

    /// Upstream: `lora_merge_test.zig:51  test "a zero adapter is the plain
    /// quantization of the dense weights, byte for byte"`.
    #[test]
    fn a_zero_adapter_is_the_plain_quantization_of_the_dense_weights_byte_for_byte() {
        for group in [32usize, 64, 128] {
            let w = dense(8, 256, 7);
            let mut plain = alloc(w.len(), group);
            assert_eq!(quantize(group, &w, &mut plain), Ok(None));
            let mut a = [0.0f32; 4 * 256];
            let mut b = [0.0f32; 8 * 4];
            factors(8, 256, 4, 1, &mut a, &mut b);
            b.fill(0.0);
            let mut out = alloc(w.len(), group);
            let mut bad = 0usize;
            merge_dense(
                group,
                8,
                256,
                &w,
                &Lora {
                    a: &a,
                    b: &b,
                    r: 4,
                    scale: 2.0,
                },
                &mut out,
                &mut bad,
            )
            .expect("merge");
            assert!(same(&plain, &out));
            assert!(agreement(group, view_of(&plain), view_of(&out)).identical());
        }
    }

    /// Upstream: `lora_merge_test.zig:71  test "a random adapter equals the
    /// quantization of an independently summed dense + delta"`.
    #[test]
    fn a_random_adapter_equals_the_quantization_of_an_independently_summed_dense_plus_delta() {
        for group in [32usize, 64, 128] {
            let n = 16;
            let k = 256;
            let r = 16;
            let w = dense(n, k, 21);
            let mut a = [0.0f32; 16 * 256];
            let mut b = [0.0f32; 16 * 16];
            factors(n, k, r, 5, &mut a, &mut b);
            let l = Lora {
                a: &a,
                b: &b,
                r,
                scale: 2.0,
            };
            let mut out = alloc(w.len(), group);
            let mut bad = 0usize;
            merge_dense(group, n, k, &w, &l, &mut out, &mut bad).expect("merge");
            // the same sum written out plainly, in FP64
            let mut sum = vec![0.0f32; w.len()];
            for o in 0..n {
                for c in 0..k {
                    let mut d = 0.0f64;
                    for j in 0..r {
                        d += f64::from(b[o * r + j]) * f64::from(a[j * k + c]);
                    }
                    sum[o * k + c] = (f64::from(w[o * k + c]) + 2.0 * d) as f32;
                }
            }
            let mut expect = alloc(w.len(), group);
            assert_eq!(quantize(group, &sum, &mut expect), Ok(None));
            assert!(same(&expect, &out));
            let mut shipped = alloc(w.len(), group);
            assert_eq!(quantize(group, &w, &mut shipped), Ok(None));
            let rep = measure(group, n, k, &w, &l, view_of(&shipped), view_of(&out))
                .expect("measure");
            assert!(rep.merged.rms_err <= rep.merged.max_err && rep.merged.max_err > 0.0);
        }
    }

    fn errors(worst: f64, rms: f64) -> Error64 {
        Error64 {
            worst_col: 0,
            worst_col_err: worst,
            worst_col_rms: rms,
            rms_err: rms,
            max_err: worst,
        }
    }

    /// Upstream: `lora_merge_test.zig:110  test "the aggregate rms is a loose
    /// sanity net: 1.06 passes, 2.0 passes, above 2.0 fails; the worst
    /// column is not gated"`.
    #[test]
    fn the_aggregate_rms_is_a_loose_sanity_net_1_06_passes_2_0_passes_above_2_0_fails_the_worst_column_is_not_gated()
    {
        let shipped = errors(2.478e-2, 2.0e-3);
        let near = Report {
            merged: errors(2.511e-2, 2.0e-3 * 1.0093),
            shipped,
        };
        assert!(near.worst_ratio() > 1.0 && near.within_sanity());
        let wide = Report {
            merged: errors(2.478e-2 * 1.15, 2.0e-3 * 1.0121),
            shipped,
        };
        assert!((wide.worst_ratio() - 1.15).abs() <= 1e-12);
        assert!(wide.within_sanity());
        let measured = Report {
            merged: errors(2.478e-2, 2.0e-3 * 1.0518), // a sound merge that read 1.0518
            shipped,
        };
        assert!(measured.within_sanity());
        let looser = Report {
            merged: errors(2.478e-2, 2.0e-3 * 1.06),
            shipped,
        };
        assert!(looser.within_sanity());
        let edge = Report {
            merged: errors(2.478e-2, 2.0e-3 * 2.0),
            shipped,
        };
        assert!(edge.within_sanity());
        let gross = Report {
            merged: errors(2.478e-2, 2.0e-3 * 2.01),
            shipped,
        };
        assert!(!gross.within_sanity());
        assert!(Report {
            merged: shipped,
            shipped,
        }
        .within_sanity());
    }

    /// Upstream: `lora_merge_test.zig:128  test "recompute counts the groups
    /// of an output that differ from dense + delta"`.
    #[test]
    fn recompute_counts_the_groups_of_an_output_that_differ_from_dense_plus_delta() {
        let w = dense(4, 128, 9);
        let mut a = [0.0f32; 128];
        let mut b = [0.0f32; 4];
        factors(4, 128, 1, 3, &mut a, &mut b);
        let l = Lora {
            a: &a,
            b: &b,
            r: 1,
            scale: 2.0,
        };
        let mut out = alloc(w.len(), 64);
        let mut bad = 0usize;
        merge_dense(64, 4, 128, &w, &l, &mut out, &mut bad).expect("merge");
        assert_eq!(
            recompute(64, 4, 128, &w, &l, view_of(&out), &mut bad).expect("recompute"),
            0
        );
        out.words[9] ^= 1; // one code of one group
        out.scales[5] ^= 1; // one scale of another
        assert_eq!(
            recompute(64, 4, 128, &w, &l, view_of(&out), &mut bad).expect("recompute"),
            2
        );
    }

    /// Upstream: `lora_merge_test.zig:145  test "PEFT names map to
    /// checkpoint modules"`.
    #[test]
    fn peft_names_map_to_checkpoint_modules() {
        let k = parse_adapter_key(
            "base_model.model.backbone.layers.3.mixer.in_proj.lora_A.weight",
        )
        .expect("a lora_A name");
        assert_eq!(k.module, "backbone.layers.3.mixer.in_proj");
        assert_eq!(k.side, Side::A);
        let d = parse_adapter_key(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
        )
        .expect("a lora_B.default name");
        assert_eq!(d.module, "model.layers.0.self_attn.q_proj");
        assert_eq!(d.side, Side::B);
        assert!(parse_adapter_key("backbone.layers.3.mixer.in_proj.lora_A.weight").is_none());
        assert!(parse_adapter_key("base_model.model.x.lora_magnitude_vector").is_none());
        assert!(parse_adapter_key("base_model.model.x.lora_embedding_A").is_none());
    }

    /// Upstream: `lora_merge_test.zig:157  test "shapes that do not fit the
    /// projection, and a group the engine does not serve, are refused"`.
    #[test]
    fn shapes_that_do_not_fit_the_projection_and_a_group_the_engine_does_not_serve_are_refused() {
        let w = dense(4, 64, 2);
        let mut out = alloc(w.len(), 64);
        let z64 = [0.0f32; 64];
        let z8 = [0.0f32; 8];
        let z4 = [0.0f32; 4];
        let mut bad = 0usize;
        assert_eq!(
            merge_dense(
                64,
                4,
                64,
                &w,
                &Lora {
                    a: &z64[..32],
                    b: &z4,
                    r: 1,
                    scale: 1.0,
                },
                &mut out,
                &mut bad,
            ),
            Err(Error::BadShape)
        );
        assert_eq!(
            merge_dense(
                64,
                4,
                64,
                &w,
                &Lora {
                    a: &z64,
                    b: &z8,
                    r: 1,
                    scale: 1.0,
                },
                &mut out,
                &mut bad,
            ),
            Err(Error::BadShape)
        );
        assert_eq!(
            merge_dense(
                64,
                4,
                64,
                &w[..128],
                &Lora {
                    a: &z64,
                    b: &z4,
                    r: 1,
                    scale: 1.0,
                },
                &mut out,
                &mut bad,
            ),
            Err(Error::BadShape)
        );
        assert_eq!(
            merge_dense(
                48,
                4,
                64,
                &w,
                &Lora {
                    a: &z64,
                    b: &z4,
                    r: 1,
                    scale: 1.0,
                },
                &mut out,
                &mut bad,
            ),
            Err(Error::BadGroup)
        );
    }

    /// Upstream: `lora_merge_test.zig:172  test "error ratios: two exact
    /// zeros are equal, a positive error over zero fails, a non-finite metric
    /// fails"`.
    #[test]
    fn error_ratios_two_exact_zeros_are_equal_a_positive_error_over_zero_fails_a_non_finite_metric_fails()
    {
        let zero = errors(0.0, 0.0);
        let equal = Report {
            merged: zero,
            shipped: zero,
        };
        assert_eq!(equal.rms_ratio(), 1.0);
        assert_eq!(equal.worst_ratio(), 1.0);
        assert!(equal.within_sanity());
        let worse = Report {
            merged: errors(1e-3, 1e-3),
            shipped: zero,
        };
        assert!(!worse.within_sanity());
        let nan = Report {
            merged: errors(f64::NAN, 1.0),
            shipped: errors(1.0, 1.0),
        };
        assert!(!nan.within_sanity());
    }

    /// Upstream: `lora_merge_test.zig:184  test "a B*A whose FP64 sum is
    /// exactly zero gives an exactly zero delta, scaled only after the sum"`.
    #[test]
    fn a_b_times_a_whose_fp64_sum_is_exactly_zero_gives_an_exactly_zero_delta_scaled_only_after_the_sum()
    {
        let a: f32 = 3.0 * 1_048_576.0;
        let b: f32 = 7.0 * 1_048_576.0;
        // row of B is (a, b); column of A is (b, -a): a*b - b*a is exactly
        // zero, and 0.1 * 0 is too
        let mut af = [0.0f32; 128];
        for c in 0..64 {
            af[c] = b;
            af[64 + c] = -a;
        }
        let bf = [a, b];
        let l = Lora {
            a: &af,
            b: &bf,
            r: 2,
            scale: 0.1,
        };
        let mut delta = [0.0f64; 64];
        delta_row(&l, 64, 0, &mut delta);
        for d in delta {
            assert_eq!(d, 0.0);
        }
        // and the merge is then the plain quantization of the dense weights
        let w = dense(1, 64, 5);
        let mut plain = alloc(64, 64);
        assert_eq!(quantize(64, &w, &mut plain), Ok(None));
        let mut out = alloc(64, 64);
        let mut bad = 0usize;
        merge_dense(64, 1, 64, &w, &l, &mut out, &mut bad).expect("merge");
        assert!(same(&plain, &out));
    }

    /// Upstream: `lora_merge_test.zig:211  test "the contract is FP64
    /// accumulation then one scaling: a four-term sum that is not exact keeps
    /// its residual"`.
    #[test]
    fn the_contract_is_fp64_accumulation_then_one_scaling_a_four_term_sum_that_is_not_exact_keeps_its_residual()
    {
        // B = (2^100, 1, -2^100, -1) against a column of ones sums to -1 in
        // order, since 2^100 + 1 rounds back to 2^100
        let big: f32 = 1267650600228229401496703205376.0;
        let bf = [big, 1.0, -big, -1.0];
        let af = [1.0f32; 4];
        let l = Lora {
            a: &af,
            b: &bf,
            r: 4,
            scale: 0.1,
        };
        let mut delta = [0.0f64; 1];
        delta_row(&l, 1, 0, &mut delta);
        assert_eq!(delta[0], -(1.0f64 * 0.1));
    }
}
