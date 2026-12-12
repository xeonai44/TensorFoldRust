//! Pure Inkling 2 Mini glue launch shapes and independent FP64 arithmetic.
//!
//! Port of `zig/src/families/inkling2/metal_exl3/glue_plan.zig` (260 lines).
//! The AR summation core is the one `small_ops_plan` ports (upstream declares
//! it twice); the shared types are re-exported here.

use crate::small_ops_plan::ar_sum_in;

pub const HIDDEN: usize = 2304;
pub const EXPERT_COUNT: usize = 128;
pub const INTERMEDIATE: usize = 1152;
pub const TOP_K: usize = 8;
/// binary32(0x3caaaaab), widened.
pub const AR_SCALE: f64 = f32::from_bits(0x3caa_aaab) as f64;

/// The AR summation alternatives, shared with [`crate::small_ops_plan`].
pub use crate::small_ops_plan::{ArAccum, ArOrder, ArSum};

/// A glue kernel.
///
/// Upstream: `glue_plan.zig:11  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    EmbedNorm,
    Ar,
    ArBf16,
    ConvStatic,
    ConvDynamic,
    ConvDynamicSegs,
    Router,
    Swiglu,
    Logits,
    Argmax,
    ExpertPick,
    ExpertCombine,
}

impl Kind {
    /// Upstream: `glue_plan.zig:25  pub fn symbol`.
    pub fn symbol(self) -> &'static str {
        match self {
            Kind::EmbedNorm => "tf_inkling2_embed_norm",
            Kind::Ar => "tf_inkling2_ar",
            Kind::ArBf16 => "tf_inkling2_ar_bf16",
            Kind::ConvStatic => "tf_inkling2_conv_static",
            Kind::ConvDynamic => "tf_inkling2_conv_dynamic",
            Kind::ConvDynamicSegs => "tf_inkling2_conv_dynamic_segs",
            Kind::Router => "tf_inkling2_router",
            Kind::Swiglu => "tf_inkling2_swiglu",
            Kind::Logits => "tf_inkling2_logits",
            Kind::Argmax => "tf_inkling2_reduce_argmax",
            Kind::ExpertPick => "tf_inkling2_expert_pick",
            Kind::ExpertCombine => "tf_inkling2_expert_combine",
        }
    }

    /// Upstream: `glue_plan.zig:43  pub fn label`.
    pub fn label(self) -> &'static str {
        match self {
            Kind::EmbedNorm => "metal inkling2 glue embed_norm tf_inkling2_embed_norm",
            Kind::Ar => "metal inkling2 glue ar tf_inkling2_ar",
            Kind::ArBf16 => "metal inkling2 glue ar_bf16 tf_inkling2_ar_bf16",
            Kind::ConvStatic => "metal inkling2 glue conv_static tf_inkling2_conv_static",
            Kind::ConvDynamic => "metal inkling2 glue conv_dynamic tf_inkling2_conv_dynamic",
            Kind::ConvDynamicSegs => {
                "metal inkling2 glue conv_dynamic_segs tf_inkling2_conv_dynamic_segs"
            }
            Kind::Router => "metal inkling2 glue router tf_inkling2_router",
            Kind::Swiglu => "metal inkling2 glue swiglu tf_inkling2_swiglu",
            Kind::Logits => "metal inkling2 glue logits tf_inkling2_logits",
            Kind::Argmax => "metal inkling2 glue argmax tf_inkling2_reduce_argmax",
            Kind::ExpertPick => "metal inkling2 glue expert_pick tf_inkling2_expert_pick",
            Kind::ExpertCombine => "metal inkling2 glue expert_combine tf_inkling2_expert_combine",
        }
    }
}

/// One launch's matrix shape.
///
/// Upstream: `glue_plan.zig:70  pub const Call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

/// Whether a call's shape is the one the kernel takes.
///
/// Upstream: `glue_plan.zig:71  pub fn valid`.
pub fn valid(kind: Kind, c: Call) -> bool {
    let key_depth: usize = if kind == Kind::ExpertCombine {
        TOP_K
    } else {
        4
    };
    let max_width: usize = if kind == Kind::ConvDynamic || kind == Kind::ConvDynamicSegs {
        1024
    } else {
        HIDDEN
    };
    if c.rows == 0 || c.rows > 4096 {
        return false;
    }
    match kind {
        Kind::EmbedNorm => c.k == HIDDEN && c.n == HIDDEN,
        Kind::Router => c.k == HIDDEN && c.n == TOP_K,
        Kind::Logits | Kind::Argmax => c.k == HIDDEN && c.n > 0 && c.n <= 200058,
        Kind::Ar | Kind::ArBf16 => c.k == HIDDEN && c.n == HIDDEN && c.rows >= 2 && c.rows <= 5,
        Kind::ConvStatic | Kind::ConvDynamic | Kind::ConvDynamicSegs | Kind::ExpertCombine => {
            c.k == key_depth && c.n > 0 && c.n <= max_width
        }
        Kind::Swiglu => c.k == 2 && c.n > 0 && c.n <= INTERMEDIATE,
        Kind::ExpertPick => c.k == TOP_K && c.n > 0 && c.n <= HIDDEN,
    }
}

/// The elements one launch writes.
///
/// Upstream: `glue_plan.zig:88  pub fn count`.
pub fn count(kind: Kind, c: Call) -> usize {
    if kind == Kind::Argmax {
        return c.rows;
    }
    let copies: usize = if kind == Kind::ExpertPick { TOP_K } else { 1 };
    c.rows * c.n * copies
}

/// [`crate::tree_plan::round_bf16`]: the same nearest-even bf16 round upstream
/// repeats here (glue_plan.zig:91).
pub fn round_bf16(v: f64) -> f64 {
    crate::tree_plan::round_bf16(v)
}

/// The tanh cap.
///
/// Upstream: `glue_plan.zig:99  pub fn cap`.
pub fn cap(x: f64, c: f64) -> f64 {
    c * (x / c).tanh()
}

/// The plain sigmoid (upstream's exp form, not the stable one).
///
/// Upstream: `glue_plan.zig:102  pub fn sigmoid`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One normalized BF16 embedding result, before its final BF16 store.
///
/// Upstream: `glue_plan.zig:106  pub fn embedValue`.
pub fn embed_value(x: &[f32], weight: &[f32], d: usize) -> f64 {
    let mut ss: f64 = 0.0;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = 1.0 / (ss / x.len() as f64 + 1e-6).sqrt();
    f64::from(weight[d]) * (f64::from(x[d]) * inv)
}

/// Squares for one AR RMS reduction, optionally under a precision/order model.
///
/// Upstream: `glue_plan.zig:150  pub fn arSourceSquares`.
pub fn ar_source_squares(
    blocks: &[f32],
    partial: &[f32],
    sources: usize,
    s: usize,
    sim: Option<ArSum>,
) -> f64 {
    let mut terms = [0f64; HIDDEN];
    for (d, term) in terms.iter_mut().enumerate() {
        let x = if s + 1 == sources {
            partial[d]
        } else {
            blocks[s * HIDDEN + d]
        };
        *term = f64::from(x) * f64::from(x);
    }
    ar_sum_in(&terms, sim)
}

/// One normalized AR query dot. Its terms are in ascending hidden-coordinate
/// order.
///
/// Upstream: `glue_plan.zig:161  pub fn arQueryDot`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's index facts
pub fn ar_query_dot(
    blocks: &[f32],
    partial: &[f32],
    queries: &[f32],
    sources: usize,
    q: usize,
    s: usize,
    inverse: f64,
    sim: Option<ArSum>,
) -> f64 {
    let mut terms = [0f64; HIDDEN];
    for (d, term) in terms.iter_mut().enumerate() {
        let x = if s + 1 == sources {
            partial[d]
        } else {
            blocks[s * HIDDEN + d]
        };
        *term = f64::from(queries[q * HIDDEN + d]) * (f64::from(x) * inverse);
    }
    ar_sum_in(&terms, sim)
}

/// AR with explicitly modeled reductions; non-reduction arithmetic remains
/// FP64.
///
/// Upstream: `glue_plan.zig:172  pub fn blockResidualIn`.
pub fn block_residual_in(
    blocks: &[f32],
    partial: &[f32],
    queries: &[f32],
    sources: usize,
    q: usize,
    sim: Option<ArSum>,
    out: &mut [f64],
) {
    let mut inv = [0f64; 5];
    let mut weight = [0f64; 5];
    let mut peak = f64::NEG_INFINITY;
    for s in 0..sources {
        let ss = ar_source_squares(blocks, partial, sources, s, sim);
        inv[s] = 1.0 / (ss / HIDDEN as f64 + 1e-6).sqrt();
        let dot = ar_query_dot(blocks, partial, queries, sources, q, s, inv[s], sim);
        weight[s] = dot * AR_SCALE;
        peak = peak.max(weight[s]);
    }
    let mut den_terms = [0f64; 5];
    for s in 0..sources {
        den_terms[s] = (weight[s] - peak).exp();
        weight[s] = den_terms[s];
    }
    let den = ar_sum_in(&den_terms[..sources], sim);
    let mut terms = [0f64; 5];
    for d in 0..HIDDEN {
        for s in 0..sources {
            let x = if s + 1 == sources {
                partial[d]
            } else {
                blocks[s * HIDDEN + d]
            };
            terms[s] = weight[s] / den * (f64::from(x) * inv[s]);
        }
        out[d] = ar_sum_in(&terms[..sources], sim);
    }
}

/// AR over BF16 blocks widened to f32 and an unrounded f32 partial; FP64 is
/// only the oracle.
///
/// Upstream: `glue_plan.zig:199  pub fn blockResidual`.
pub fn block_residual(
    blocks: &[f32],
    partial: &[f32],
    queries: &[f32],
    sources: usize,
    q: usize,
    out: &mut [f64],
) {
    block_residual_in(blocks, partial, queries, sources, q, None, out);
}

/// The static convolution reference.
///
/// Upstream: `glue_plan.zig:203  pub fn staticConv`.
pub fn static_conv(taps: &[f32], weight: &[f32], channels: usize, r: usize, c: usize) -> f64 {
    let mut sum = f64::from(taps[(r + 3) * channels + c]);
    for tap in 0..4 {
        sum += f64::from(weight[c * 4 + tap]) * f64::from(taps[(r + tap) * channels + c]);
    }
    sum / 5.0f64.sqrt()
}

/// The dynamic convolution reference.
///
/// Upstream: `glue_plan.zig:209  pub fn dynamicConv`.
pub fn dynamic_conv(
    taps: &[f32],
    input: &[f32],
    static_w: &[f32],
    projection: &[f32],
    channels: usize,
    r: usize,
    c: usize,
) -> f64 {
    let mut sum = f64::from(taps[(r + 3) * channels + c]);
    for lag in 0..4 {
        let mut dot: f64 = 0.0;
        for d in 0..HIDDEN {
            dot += f64::from(projection[(4 * (c / 128) + lag) * HIDDEN + d])
                * f64::from(input[r * HIDDEN + d]);
        }
        let w = f64::from(static_w[lag * channels + c]) + round_bf16(dot);
        sum += w * f64::from(taps[(r + 3 - lag) * channels + c]);
    }
    sum / 3.0
}

/// A route's sorted expert ids and their normalized weights.
///
/// Upstream: `glue_plan.zig:224  pub const Route`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub ids: [u32; TOP_K],
    pub weights: [f64; TOP_K],
}

/// The router reference: sigmoid scores, bias-biased top-k, sorted ids, weights
/// recovered from the scores.
///
/// Upstream: `glue_plan.zig:225  pub fn route`.
pub fn route(x: &[f32], matrix: &[f32], bias: &[f32]) -> Route {
    let mut score = [0f64; EXPERT_COUNT];
    let mut used = [false; EXPERT_COUNT];
    let mut out = Route {
        ids: [0; TOP_K],
        weights: [0.0; TOP_K],
    };
    for e in 0..EXPERT_COUNT {
        let mut dot: f64 = 0.0;
        for d in 0..HIDDEN {
            dot += f64::from(matrix[e * HIDDEN + d]) * f64::from(x[d]);
        }
        score[e] = sigmoid(dot);
    }
    for j in 0..TOP_K {
        let mut best: Option<usize> = None;
        for e in 0..EXPERT_COUNT {
            if used[e] {
                continue;
            }
            match best {
                None => best = Some(e),
                Some(b) => {
                    if score[e] + f64::from(bias[e]) > score[b] + f64::from(bias[b]) {
                        best = Some(e);
                    }
                }
            }
        }
        let b = best.expect("an unused expert");
        out.ids[j] = b as u32;
        out.weights[j] = score[b];
        used[b] = true;
    }
    out.ids.sort_unstable();
    // Recover scores after sorting IDs, not route-order positions.
    let mut den: f64 = 1e-20;
    for (j, &id) in out.ids.iter().enumerate() {
        out.weights[j] = score[id as usize];
        den += score[id as usize];
    }
    for w in &mut out.weights {
        *w = *w / den * 8.0;
    }
    out
}

/// The SwiGLU reference.
///
/// Upstream: `glue_plan.zig:247  pub fn swiglu`.
pub fn swiglu(gate: f32, up: f32) -> f64 {
    cap(f64::from(gate), 4.0) * sigmoid(f64::from(gate)) * cap(f64::from(up), 25.0)
}

/// One logit reference.
///
/// Upstream: `glue_plan.zig:250  pub fn logit`.
pub fn logit(h: &[f32], unembed: &[f32], v: usize) -> f64 {
    let mut dot: f64 = 0.0;
    for d in 0..HIDDEN {
        dot += f64::from(unembed[v * HIDDEN + d]) * f64::from(h[d]);
    }
    cap(round_bf16(dot), 30.0)
}

/// The expert combine reference.
///
/// Upstream: `glue_plan.zig:255  pub fn combine`.
pub fn combine(picked: &[f32], weights: &[f32], channels: usize, d: usize) -> f64 {
    let mut sum: f64 = 0.0;
    for j in 0..TOP_K {
        sum += f64::from(weights[j]) * f64::from(picked[j * channels + d]);
    }
    sum
}

/// The expert pick reference.
///
/// Upstream: `glue_plan.zig:261  pub fn pick`.
pub fn pick(
    all_experts: &[f32],
    ids: &[u32],
    channels: usize,
    row: usize,
    j: usize,
    d: usize,
) -> f32 {
    all_experts[(row * EXPERT_COUNT + ids[row * TOP_K + j] as usize) * channels + d]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walks for this file; these pin the kernel tables and each
    /// reference on an analytic input.
    #[test]
    fn the_kernel_tables_follow_the_kind() {
        for kind in [
            Kind::EmbedNorm,
            Kind::Ar,
            Kind::ArBf16,
            Kind::ConvStatic,
            Kind::ConvDynamic,
            Kind::ConvDynamicSegs,
            Kind::Router,
            Kind::Swiglu,
            Kind::Logits,
            Kind::Argmax,
            Kind::ExpertPick,
            Kind::ExpertCombine,
        ] {
            assert!(kind.symbol().starts_with("tf_inkling2_"));
            assert!(kind.label().contains(kind.symbol()));
        }
        let row = Call {
            rows: 2,
            n: 100,
            k: HIDDEN,
        };
        assert!(valid(Kind::Logits, row));
        assert!(valid(Kind::Argmax, row));
        assert_eq!(count(Kind::Argmax, row), 2);
        assert_eq!(count(Kind::Logits, row), 200);
        let pick_call = Call {
            rows: 1,
            n: HIDDEN,
            k: TOP_K,
        };
        assert!(valid(Kind::ExpertPick, pick_call));
        assert_eq!(count(Kind::ExpertPick, pick_call), TOP_K * HIDDEN);
        assert!(valid(
            Kind::ConvDynamic,
            Call {
                rows: 1,
                n: 1024,
                k: 4
            }
        ));
        assert!(!valid(
            Kind::ConvDynamic,
            Call {
                rows: 1,
                n: 1025,
                k: 4
            }
        ));
        assert!(!valid(Kind::Ar, Call { rows: 1, ..row }));
        assert!(!valid(Kind::ExpertCombine, Call { k: 4, ..pick_call }));
        assert!(!valid(
            Kind::Swiglu,
            Call {
                rows: 1,
                n: 1,
                k: 3
            }
        ));
        assert!(!valid(Kind::Logits, Call { rows: 0, ..row }));
    }

    #[test]
    fn the_scalar_helpers_are_exact() {
        assert_eq!(cap(0.0, 4.0), 0.0);
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(round_bf16(1.0), 1.0);
        let x = vec![1.0f32; HIDDEN];
        let weight = vec![2.0f32; HIDDEN];
        let inv = 1.0 / (1.0 + 1e-6f64).sqrt();
        assert!((embed_value(&x, &weight, 0) - 2.0 * inv).abs() < 1e-15);
        let partial = vec![1.0f32; HIDDEN];
        assert_eq!(ar_source_squares(&[], &partial, 1, 0, None), HIDDEN as f64);
        let queries = vec![1.0f32; HIDDEN];
        assert_eq!(
            ar_query_dot(&[], &partial, &queries, 1, 0, 0, 1.0, None),
            HIDDEN as f64
        );
        let mut out = [0f64; HIDDEN];
        block_residual(&[], &partial, &queries, 1, 0, &mut out);
        assert!((out[0] - inv).abs() < 1e-12);
        assert!((out[HIDDEN - 1] - inv).abs() < 1e-12);
    }

    #[test]
    fn the_convolution_references_sum_taps() {
        let taps = [1.0f32, 2.0, 3.0, 4.0];
        let weight = [0.25f32; 4];
        let got = static_conv(&taps, &weight, 1, 0, 0);
        let want = (4.0 + 0.25 * (1.0 + 2.0 + 3.0 + 4.0)) / 5.0f64.sqrt();
        assert!((got - want).abs() < 1e-12);
        let input = vec![0.0f32; HIDDEN];
        let static_w = [0.0f32; 4];
        let projection = vec![0.0f32; 4 * HIDDEN];
        assert_eq!(
            dynamic_conv(&taps, &input, &static_w, &projection, 1, 0, 0),
            4.0 / 3.0
        );
    }

    #[test]
    fn the_route_reference_sorts_and_normalizes() {
        let x = vec![0.0f32; HIDDEN];
        let matrix = vec![0.0f32; EXPERT_COUNT * HIDDEN];
        let bias: Vec<f32> = (0..EXPERT_COUNT).map(|e| e as f32).collect();
        let r = route(&x, &matrix, &bias);
        let want: Vec<u32> = (120..128).collect();
        assert_eq!(r.ids, want[..]);
        for w in r.weights {
            assert!((w - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn the_output_references_combine() {
        let gate = 0.0f32;
        assert_eq!(swiglu(gate, 0.0), 0.0);
        let h = vec![0.0f32; HIDDEN];
        let unembed = vec![0.0f32; HIDDEN];
        assert_eq!(logit(&h, &unembed, 0), 0.0);
        let picked = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let weights = [0.5f32; TOP_K];
        assert_eq!(combine(&picked, &weights, 1, 0), 18.0);
        let mut all = vec![0.0f32; EXPERT_COUNT];
        all[5] = 42.0;
        let mut ids = [0u32; TOP_K];
        ids[0] = 5;
        assert_eq!(pick(&all, &ids, 1, 0, 0, 0), 42.0);
    }
}
