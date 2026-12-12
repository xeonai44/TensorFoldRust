//! CPU reference for two-stream mHC, with explicit BF16 rounding.
//!
//! Port of `zig/src/cuda/mhc_ref.zig` (181 lines).

/// `x` rounded to bf16 and widened back to f32; a NaN keeps its sign and its
/// top mantissa bits.
///
/// Upstream: `mhc_ref.zig:4  pub fn bf`.
pub fn bf(x: f32) -> f32 {
    let bits = x.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return f32::from_bits((bits & 0xffff_0000) | 0x0040_0000);
    }
    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000)
}

fn lse(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// The Sinkhorn normalization of four logits: alternating row and column
/// softmax passes, then the exponentials.
///
/// Upstream: `mhc_ref.zig:15  pub fn sinkhorn`.
pub fn sinkhorn(input: [f32; 4], iterations: usize) -> [f32; 4] {
    let mut x = input;
    for _ in 0..iterations {
        for i in 0..2 {
            let v = lse(x[i * 2], x[i * 2 + 1]);
            x[i * 2] -= v;
            x[i * 2 + 1] -= v;
        }
        for i in 0..2 {
            let v = lse(x[i], x[i + 2]);
            x[i] -= v;
            x[i + 2] -= v;
        }
    }
    for v in x.iter_mut() {
        *v = v.exp();
    }
    x
}

/// Widens `h` (plus `add` when given) in bf16, storing it twice in `r`.
///
/// Upstream: `mhc_ref.zig:33  pub fn enter`.
pub fn enter(h: &mut [f32], add: Option<&[f32]>, r: &mut [f32]) {
    let d = h.len();
    for (i, v) in h.iter_mut().enumerate() {
        if let Some(a) = add {
            *v = bf(*v + a[i]);
        }
        r[i] = *v;
        r[d + i] = *v;
    }
}

/// Averages `r`'s two halves back into `h` in bf16.
///
/// Upstream: `mhc_ref.zig:42  pub fn leave`.
pub fn leave(r: &[f32], h: &mut [f32]) {
    let d = h.len();
    for (i, v) in h.iter_mut().enumerate() {
        *v = bf((r[i] + r[d + i]) * 0.5);
    }
}

/// Routes `r` through the weights and bias: the inverse-norm scaling, the
/// eight logits, the two pre/post sigmoid coefficients, the Sinkhorn mix of
/// the last four, and the collapsed branch.
///
/// Upstream: `mhc_ref.zig:46  pub fn route`.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream's route signature has eight parameters"
)]
pub fn route(
    r: &[f32],
    w: &[f32],
    b: [f32; 8],
    branch: &mut [f32],
    post: &mut [f32; 2],
    mix: &mut [f32; 4],
    iterations: usize,
    pre_scale: f32,
) {
    let width = r.len();
    let mut scratch = [0f32; 256];
    for (t, s) in scratch.iter_mut().enumerate() {
        let mut i = t;
        while i < width {
            *s += r[i] * r[i];
            i += 256;
        }
    }
    let inv = 1.0 / (reduce(&mut scratch) / width as f32 + 1e-6).sqrt();
    let mut logits = [0f32; 8];
    for k in 0..8 {
        scratch = [0f32; 256];
        for (t, s) in scratch.iter_mut().enumerate() {
            let mut i = t;
            while i < width {
                *s += (r[i] * inv) * w[k * width + i];
                i += 256;
            }
        }
        logits[k] = reduce(&mut scratch) + b[k];
    }
    let mut pre = [0f32; 2];
    for s in 0..2 {
        pre[s] = bf(1.0 / (1.0 + (-logits[s]).exp()));
        post[s] = 2.0 / (1.0 + (-logits[s + 2]).exp());
    }
    *mix = sinkhorn([logits[4], logits[5], logits[6], logits[7]], iterations);
    collapse(r, pre, pre_scale, branch);
}

/// The branch as the two pre coefficients weigh the two streams, in bf16,
/// scaled when `pre_scale` is not one.
///
/// Upstream: `mhc_ref.zig:72  pub fn collapse`.
pub fn collapse(r: &[f32], pre: [f32; 2], pre_scale: f32, branch: &mut [f32]) {
    let d = branch.len();
    for (i, v) in branch.iter_mut().enumerate() {
        let x = bf(pre[0]) * r[i];
        let y = bf(pre[1]) * r[d + i];
        *v = bf(x + y);
        if pre_scale != 1.0 {
            *v = bf(*v * pre_scale);
        }
    }
}

fn reduce(s: &mut [f32; 256]) -> f32 {
    let mut stride = 128;
    while stride > 0 {
        for i in 0..stride {
            s[i] += s[i + stride];
        }
        stride /= 2;
    }
    s[0]
}

/// Mixes the two streams back into `r`'s two halves: the Sinkhorn mix, the
/// fused multiply-add, then the post-weighted branch, each rounded in bf16.
///
/// Upstream: `mhc_ref.zig:89  pub fn merge`.
pub fn merge(r: &mut [f32], branch: &[f32], post: [f32; 2], mix: [f32; 4]) {
    let d = branch.len();
    for i in 0..d {
        let x = r[i];
        let y = r[d + i];
        for s in 0..2 {
            let first = bf(mix[s * 2]) * x + 0.0;
            let mixed = bf(mix[s * 2 + 1]).mul_add(y, first);
            r[s * d + i] = bf(bf(mixed) + bf(bf(post[s]) * branch[i]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f32, want: f32, tol: f32) {
        assert!((got - want).abs() < tol, "{got} vs {want}");
    }

    /// Mirrors mhc_ref.zig:103: sinkhorn fixture and normalization.
    #[test]
    fn sinkhorn_fixture_and_normalization() {
        let x = sinkhorn([1.0, 2.0, 3.0, 5.0], 20);
        let fixture = [0.62245935, 0.37754068, 0.37754068, 0.62245935];
        for (v, expected) in x.iter().zip(fixture) {
            close(*v, expected, 1e-6);
        }
        for i in 0..2 {
            close(x[i] + x[i + 2], 1.0, 1e-6);
            close(x[2 * i] + x[2 * i + 1], 1.0, 1e-6);
        }
    }

    /// Mirrors mhc_ref.zig:112: sinkhorn runs the requested iteration count.
    #[test]
    fn sinkhorn_runs_the_requested_iteration_count() {
        let input = [1.0, 2.0, 3.0, 5.0];
        let one = sinkhorn(input, 1);
        let many = sinkhorn(input, 20);
        // The last pass normalizes columns.
        close(one[0] + one[2], 1.0, 1e-6);
        assert!((one[0] + one[1] - 1.0).abs() > 1e-3);
        assert!((one[0] - many[0]).abs() > 1e-3);
        assert_eq!(many, sinkhorn(input, 20));
        close(many[0], sinkhorn(input, 200)[0], 1e-6);
    }

    /// Mirrors mhc_ref.zig:122: pre_scale scales the routed branch in bf16
    /// and only when not one.
    #[test]
    fn pre_scale_scales_the_routed_branch_in_bf16_and_only_when_not_one() {
        let r = [1.0, 2.0, 3.0, 4.0];
        let mut branch = [0f32; 2];
        collapse(&r, [0.5, 0.75], 1.0, &mut branch);
        assert_eq!(branch, [2.75, 4.0]);
        collapse(&r, [0.5, 0.75], 1.5, &mut branch);
        assert_eq!(branch, [bf(2.75 * 1.5), 6.0]);
        collapse(&r, [0.5, 0.75], 0.3, &mut branch);
        assert_eq!(branch[0], bf(bf(2.75) * 0.3));
    }

    /// Mirrors mhc_ref.zig:132: enter, leave and the residual round.
    #[test]
    fn enter_leave_and_residual_round() {
        let mut h = [1.0, -2.0, 0.5];
        let mut r = [0f32; 6];
        enter(&mut h, None, &mut r);
        let mut out = [0f32; 3];
        leave(&r, &mut out);
        assert_eq!(out, h);
        enter(&mut h, Some(&[0.00390625, 0.0, 0.0]), &mut r);
        assert_eq!(h[0], 1.0);
    }

    /// Mirrors mhc_ref.zig:142: the route and merge fixture.
    #[test]
    fn route_and_merge_fixture() {
        let r = [1.0, 2.0, 3.0, 4.0];
        let w = [0f32; 32];
        let mut branch = [0f32; 2];
        let mut post = [0f32; 2];
        let mut mix = [0f32; 4];
        route(
            &r,
            &w,
            [1.0, -1.0, -2.0, 0.0, 1.0, 2.0, 3.0, 4.0],
            &mut branch,
            &mut post,
            &mut mix,
            20,
            1.0,
        );
        close(post[0], 0.23840584, 1e-6);
        assert_eq!(post[1], 1.0);
        assert_eq!(branch[0], 1.5390625);
        assert_eq!(branch[1], 2.53125);
        let mut merged = r;
        merge(&mut merged, &branch, post, mix);
        assert_eq!(merged, [2.375, 3.59375, 3.53125, 5.53125]);
    }

    /// Mirrors mhc_ref.zig:158: the four planted omissions have witnesses.
    #[test]
    fn the_four_planted_omissions_have_witnesses() {
        let mut h = [1.0];
        let mut r = [0f32; 2];
        enter(&mut h, Some(&[0.5]), &mut r);
        assert_ne!(h[0], 1.0);
        r = [1.0, 3.0];
        leave(&r, &mut h);
        assert_ne!(h[0], r[0]);
        merge(&mut r, &[1.0], [1.0, 1.0], [0.5, 0.5, 0.5, 0.5]);
        assert_ne!(r[0], 2.0);
        let post = 2.0 / (1.0 + 0.4f32.exp());
        assert!(((post + 0.125) - post).abs() > 2e-6);
    }

    /// Mirrors mhc_ref.zig:172: merge starts from positive zero.
    #[test]
    fn merge_starts_from_positive_zero() {
        let mut r = [-0.0, -0.0];
        merge(&mut r, &[-0.0], [1.0, 1.0], [0.5, 0.5, 0.5, 0.5]);
        for v in r {
            assert_eq!(v.to_bits(), 0);
        }
    }

    /// Mirrors mhc_ref.zig:177: the BF16 route coefficient fixtures.
    #[test]
    fn bf16_route_coefficient_fixtures() {
        let inputs: [f32; 4] = [-1.0, 1.0, 0.09861229, 2.0986123];
        let expected: [f32; 4] = [0.26953125, 0.73046875, 0.5234375, 0.890625];
        for (v, e) in inputs.into_iter().zip(expected) {
            assert_eq!(bf(1.0 / (1.0 + (-v).exp())), e, "{v}");
        }
    }
}
