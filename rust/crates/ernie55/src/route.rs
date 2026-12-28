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
    use tensorfold_core::contract::zig_random::Random;

    /// vLLM-ERNIE's `_ernie5_5_routing_torch`: experts by score + bias (then
    /// id), the first k, weighed without the bias.
    ///
    /// Upstream: `route_test.zig:7  fn vendor`.
    fn vendor(l: &[f32], bias: &[f32], scale: &[f32], ids: &mut [u32], w: &mut [f64]) {
        let mut order: Vec<u32> = (0..EXPERTS as u32).collect();
        order.sort_by(|&a, &b| {
            let x = rank(l, bias, a as usize);
            let y = rank(l, bias, b as usize);
            if x > y {
                std::cmp::Ordering::Less
            } else if x < y {
                std::cmp::Ordering::Greater
            } else {
                a.cmp(&b)
            }
        });
        ids.copy_from_slice(&order[..ids.len()]);
        ids.sort_unstable();
        let mut sum = 0.0f64;
        for &id in ids.iter() {
            let i = id as usize;
            sum += sigmoid(f64::from(l[i])) + sigmoid(f64::from(l[EXPERTS + i]));
        }
        for (x, &id) in w.iter_mut().zip(ids.iter()) {
            let i = id as usize;
            *x = (sigmoid(f64::from(l[i])) + sigmoid(f64::from(l[EXPERTS + i]))) / sum.max(1e-20)
                * f64::from(scale[i]);
        }
    }

    /// Upstream: `route_test.zig:25  fn fill`.
    ///
    /// Adaptation: Zig's `Random.floatNorm(f32)` is ziggurat; the core
    /// restatement exposes only `float() -> f64`, so the normal draw is
    /// Box-Muller over two of those draws and the f32 draws are cast. The
    /// vendor comparison is a property of the routing math, not the stream.
    fn fill(
        seed: u64,
        l: &mut [f32; 2 * EXPERTS],
        bias: &mut [f32; EXPERTS],
        scale: &mut [f32; EXPERTS],
    ) {
        let mut prng = Random::new(seed);
        for x in l.iter_mut() {
            let u1 = prng.float().max(f64::MIN_POSITIVE);
            let u2 = prng.float();
            let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            *x = (normal * 2.0) as f32;
        }
        for (i, b) in bias.iter_mut().enumerate() {
            *b = if i % 3 == 0 {
                (0.3 * prng.float()) as f32
            } else {
                0.0
            };
        }
        for s in scale.iter_mut() {
            *s = (0.5 + prng.float() * 2.0) as f32;
        }
    }

    /// Upstream: `route_test.zig:33  test "the router is vLLM-ERNIE's: two
    /// sigmoids summed, picked by score + bias, weighed without it, scaled per
    /// expert"`.
    #[test]
    fn the_router_is_vllm_ernies_two_sigmoids_summed_picked_by_score_plus_bias_weighed_without_it_scaled_per_expert()
     {
        let mut l = [0f32; 2 * EXPERTS];
        let mut bias = [0f32; EXPERTS];
        let mut scale = [0f32; EXPERTS];
        for seed in 0..4 {
            fill(seed, &mut l, &mut bias, &mut scale);
            let mut ids = [0u32; TOPK];
            let mut w = [0f64; TOPK];
            let mut vi = [0u32; TOPK];
            let mut vw = [0f64; TOPK];
            route(&l, &bias, &scale, &mut ids, &mut w);
            vendor(&l, &bias, &scale, &mut vi, &mut vw);
            assert_eq!(vi, ids);
            for (&v, &g) in vw.iter().zip(w.iter()) {
                assert!(
                    (v - g).abs() <= 1e-14 * v.abs().max(g.abs()),
                    "got {g} want {v}"
                );
            }
        }
        // the bias picks an expert its score alone would not, and its weight
        // leaves the bias out
        l.fill(-4.0);
        for v in l[..TOPK].iter_mut() {
            *v = 3.0;
        }
        bias.fill(0.0);
        bias[100] = 5.0;
        scale.fill(1.0);
        let mut ids = [0u32; TOPK];
        let mut w = [0f64; TOPK];
        route(&l, &bias, &scale, &mut ids, &mut w);
        assert_eq!(ids[TOPK - 1], 100);
        assert!(w[TOPK - 1] < 0.01);
    }

    /// Upstream: `route_test.zig:61  test "ties go to the lower id, a NaN is
    /// never picked ahead of a number, and tiny scores divide by 1e-20"`.
    #[test]
    fn ties_go_to_the_lower_id_a_nan_is_never_picked_ahead_of_a_number_and_tiny_scores_divide_by_1e_20()
     {
        let mut l = [-30.0f32; 2 * EXPERTS];
        let mut bias = [0f32; EXPERTS];
        let scale = [2f32; EXPERTS];
        l[1..TOPK].fill(4.0);
        l[20] = 1.0;
        l[22] = 1.0; // 20 and 22 tie for the last pick
        l[0] = f32::NAN;
        bias[0] = 9.0;
        let mut ids = [0u32; TOPK];
        let mut w = [0f64; TOPK];
        route(&l, &bias, &scale, &mut ids, &mut w);
        assert_eq!(ids, [1, 2, 3, 4, 5, 6, 7, 8, 9, 20]);
        l.fill(-100.0);
        route(&l, &bias, &scale, &mut ids, &mut w);
        let want = 2.0 * sigmoid(-100.0) / 1e-20 * 2.0;
        assert!(
            (want - w[0]).abs() <= 1e-12 * want.abs().max(w[0].abs()),
            "got {} want {want}",
            w[0]
        );
    }

    /// Upstream: `route_test.zig:79  test "check refuses no picks, more than
    /// the kernel holds, and logit rows narrower than both routers"`.
    #[test]
    fn check_refuses_no_picks_more_than_the_kernel_holds_and_logit_rows_narrower_than_both_routers()
    {
        check(Shape {
            rows: 300,
            ..Shape::default()
        })
        .expect("300 rows");
        assert_eq!(
            check(Shape {
                rows: 1,
                k: 0,
                ..Shape::default()
            }),
            Err(RouteShape)
        );
        assert_eq!(
            check(Shape {
                rows: 1,
                k: MOST_TOPK + 1,
                ..Shape::default()
            }),
            Err(RouteShape)
        );
        assert_eq!(
            check(Shape {
                rows: 1,
                ls: 2 * EXPERTS - 1,
                ..Shape::default()
            }),
            Err(RouteShape)
        );
    }

    /// Port-added: the earlier shape/pick/weight/NaN-bias spot checks.
    /// Upstream's three walks in `route_test.zig` are mirrored above.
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
