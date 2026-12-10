//! MoE routing and combine in float64, the references every backend's MoE
//! glue is checked against.
//!
//! Port of `zig/src/core/moe_ref.zig` (55 lines).

/// Sigmoid routing (upstream moe_ref.zig:5 Route).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub experts: usize,
    pub topk: usize,
    pub shared: bool,
    pub normalize: bool,
    pub scale: f64,
}

/// A row's picks by the fp32 logit + bias (the kernels' ranking exactly;
/// ties: lower id), weights in float64 (upstream moe_ref.zig:8 topk). The
/// `pick`/`wts` slices hold `topk` (+1 when shared).
pub fn topk(logits: &[f32], bias: Option<&[f32]>, r: Route, pick: &mut [u32], wts: &mut [f64]) {
    let mut taken = vec![false; r.experts.max(1)];
    let mut sum: f64 = 0.0;
    for k in 0..r.topk {
        let mut best: Option<usize> = None;
        let mut bv: f32 = f32::NEG_INFINITY;
        for (e, l) in logits[..r.experts].iter().enumerate() {
            if taken[e] {
                continue;
            }
            // one fp32 rounding, as the kernel's __fadd_rn
            let v = l + bias.map_or(0.0, |b| b[e]);
            if best.is_none() || v > bv {
                best = Some(e);
                bv = v;
            }
        }
        let best = best.expect("an expert");
        taken[best] = true;
        pick[k] = best as u32;
        wts[k] = 1.0 / (1.0 + (-(logits[best] as f64)).exp());
        sum += wts[k];
    }
    for w in &mut wts[..r.topk] {
        *w = (if r.normalize { *w / sum } else { *w }) * r.scale;
    }
    if r.shared {
        pick[r.topk] = r.experts as u32;
        wts[r.topk] = 1.0;
    }
}

/// One row: out\[d\] = sum over slots of w\[k\] * y\[k\]\[d\] (upstream
/// moe_ref.zig:32 combine).
pub fn combine(y: &[f64], w: &[f64], dims: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (k, wk) in w.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(&y[k * dims..][..dims]) {
            *o += wk * v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_rank_by_logit_plus_bias_weigh_by_the_logit_and_ties_go_to_the_lower_id() {
        // upstream moe_ref.zig:39's test
        let mut pick = [0u32; 3];
        let mut wts = [0f64; 3];
        topk(
            &[0.0, 1.0, 1.0, -1.0],
            Some(&[0.0, 0.0, 0.0, 5.0]),
            Route { experts: 4, topk: 2, shared: true, normalize: false, scale: 1.0 },
            &mut pick,
            &mut wts,
        );
        assert_eq!(pick, [3, 1, 4]);
        let want = 1.0 / (1.0 + 1f64.exp());
        assert!((wts[0] - want).abs() <= 1e-15 * want);
        assert_eq!(wts[2], 1.0);
        topk(
            &[2.0, 2.0],
            None,
            Route { experts: 2, topk: 2, shared: false, normalize: true, scale: 2.0 },
            &mut pick[..2],
            &mut wts[..2],
        );
        assert_eq!(pick[..2], [0, 1]);
        assert!((wts[0] - 1.0).abs() <= 1e-15);
        let mut out = [0f64; 2];
        combine(&[1.0, 2.0, 10.0, 20.0], &[0.5, 0.25], 2, &mut out);
        assert_eq!(out, [3.0, 6.0]);
    }
}
