//! ERNIE 5.5's router (vLLM-ERNIE's ernie5_5_routing): two sigmoid scores,
//! the top k of score + bias, weights scaled.
//!
//! Port of `zig/src/families/ernie5_5/route.zig` (55 lines).

/// The released router: 512 experts, each scored from two logits
/// (gate.weight's row, then weight_1's), top 10.
pub const EXPERTS: usize = 512;
pub const TOPK: usize = 10;
/// The most picks a row may ask for (the kernel's shared slots).
pub const MOST_TOPK: usize = 32;

/// A routing row's shape: rows of 2 x experts fp32 logits, `ls` apart; picks
/// (i32) and weights (f32) k a row.
///
/// Upstream: `route.zig:11  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub k: usize,
    pub ls: usize,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            rows: 0,
            k: TOPK,
            ls: 2 * EXPERTS,
        }
    }
}

/// The shape's refusal (upstream's `error.RouteShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteShape;

impl std::fmt::Display for RouteShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RouteShape")
    }
}

impl std::error::Error for RouteShape {}

/// k picks from 1 to [`MOST_TOPK`], logit rows at least both routers wide, and
/// rows that fit the grid.
///
/// Upstream: `route.zig:14  pub fn check`.
///
/// # Errors
/// [`RouteShape`] outside those bounds.
pub fn check(sh: Shape) -> Result<(), RouteShape> {
    if sh.k == 0 || sh.k > MOST_TOPK || sh.ls < 2 * EXPERTS {
        return Err(RouteShape);
    }
    if sh.rows > i32::MAX as usize {
        return Err(RouteShape);
    }
    Ok(())
}

/// The logistic function.
///
/// Upstream: `route.zig:19  pub fn sigmoid`.
pub fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// Expert e's score: sigmoid of the first router's logit plus sigmoid of the
/// second's.
///
/// Upstream: `route.zig:24  pub fn score`.
pub fn score(l: &[f32], e: usize) -> f64 {
    sigmoid(f64::from(l[e])) + sigmoid(f64::from(l[EXPERTS + e]))
}

/// What expert e is ranked by: its score plus its correction bias, a NaN as
/// -inf (never picked ahead of a number).
///
/// Upstream: `route.zig:29  pub fn rank`.
pub fn rank(l: &[f32], bias: &[f32], e: usize) -> f64 {
    let v = score(l, e) + f64::from(bias[e]);
    if v.is_nan() { f64::NEG_INFINITY } else { v }
}

/// A row in float64: the k best ranks (ties to the lower id) in ascending ids,
/// weights `score / max(sum, 1e-20) * scale`.
///
/// Upstream: `route.zig:35  pub fn route`.
pub fn route(l: &[f32], bias: &[f32], scale: &[f32], ids: &mut [u32], w: &mut [f64]) {
    let mut taken = [false; EXPERTS];
    for id in ids.iter_mut() {
        let mut best: usize = EXPERTS;
        for (e, &is_taken) in taken.iter().enumerate() {
            if is_taken {
                continue;
            }
            if best == EXPERTS || rank(l, bias, e) > rank(l, bias, best) {
                best = e;
            }
        }
        taken[best] = true;
        *id = best as u32;
    }
    ids.sort_unstable();
    weights(l, scale, ids, w);
}

/// The picks' weights: each score over the picks' summed scores (at least
/// 1e-20), times the expert's scale.
///
/// Upstream: `route.zig:51  pub fn weights`.
pub fn weights(l: &[f32], scale: &[f32], ids: &[u32], w: &mut [f64]) {
    let mut total: f64 = 0.0;
    for &id in ids {
        total += score(l, id as usize);
    }
    for (x, &id) in w.iter_mut().zip(ids) {
        *x = score(l, id as usize) / total.max(1e-20) * f64::from(scale[id as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the shape checks, the
    /// tie order, the weights and a NaN bias never leading.
    #[test]
    fn the_router_picks_and_weights() {
        check(Shape::default()).expect("the default shape");
        assert!(
            check(Shape {
                k: 0,
                ..Shape::default()
            })
            .is_err()
        );
        assert!(
            check(Shape {
                k: MOST_TOPK + 1,
                ..Shape::default()
            })
            .is_err()
        );
        assert!(
            check(Shape {
                ls: 2 * EXPERTS - 1,
                ..Shape::default()
            })
            .is_err()
        );
        assert_eq!(sigmoid(0.0), 0.5);

        let l = [0f32; 2 * EXPERTS];
        let bias = [0f32; EXPERTS];
        let scale = [2f32; EXPERTS];
        let mut ids = [0u32; 2];
        let mut w = [0f64; 2];
        route(&l, &bias, &scale, &mut ids, &mut w);
        // every score is 1, so ties go to the lower ids and sort ascending
        assert_eq!(ids, [0, 1]);
        assert_eq!(w, [1.0, 1.0]);

        let mut nan_bias = [0f32; EXPERTS];
        nan_bias[0] = f32::NAN;
        let mut ids = [0u32; 1];
        let mut w = [0f64; 1];
        route(&l, &nan_bias, &scale, &mut ids, &mut w);
        assert_eq!(ids, [1], "a NaN rank never leads a number");
        assert_eq!(w, [2.0]);

        // a larger first-router logit makes its expert lead
        let mut l = [0f32; 2 * EXPERTS];
        l[7] = 5.0;
        let mut ids = [0u32; 1];
        let mut w = [0f64; 1];
        route(&l, &bias, &scale, &mut ids, &mut w);
        assert_eq!(ids, [7]);
        assert_eq!(w, [2.0]);
    }
}
