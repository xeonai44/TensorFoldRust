//! Pure Inkling 2 Small (H=4608, E=384, 8 blocks/taps) launch geometry and
//! FP64 references.
//!
//! Port of `zig/src/families/inkling2/metal/small_ops_plan.zig` (289 lines).

pub const HIDDEN: usize = 4608;
pub const EXPERT_COUNT: usize = 384;
pub const TOPK: usize = 8;
pub const BLOCK_SLOTS: usize = 8;
pub const TAP_CHANNELS: usize = 8;
pub const MAX_SOURCES: usize = BLOCK_SLOTS + 1;
pub const MAX_ROWS: usize = 256;
pub const VOCABULARY: usize = 200058;
pub const EPS: f64 = 1e-6;
/// binary32(1/sqrt(4608)), widened.
pub const AR_SCALE: f64 = f32::from_bits(0x3c71_5bef) as f64;

/// A small-op kernel.
///
/// Upstream: `small_ops_plan.zig:15  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    EmbedNorm,
    Ar,
    ConvDynamic,
    Router,
    Logits,
    AttentionPartial,
    CaptureTap,
}

impl Kind {
    /// Upstream: `small_ops_plan.zig:24  pub fn symbol`.
    pub fn symbol(self) -> &'static str {
        match self {
            Kind::EmbedNorm => "tf_ink2_small_embed_norm",
            Kind::Ar => "tf_ink2_small_ar",
            Kind::ConvDynamic => "tf_ink2_small_conv_dynamic",
            Kind::Router => "tf_ink2_small_router",
            Kind::Logits => "tf_ink2_small_logits",
            Kind::AttentionPartial => "tf_ink2_small_attention_partial",
            Kind::CaptureTap => "tf_ink2_small_capture_tap",
        }
    }

    /// Upstream: `small_ops_plan.zig:36  pub fn label`.
    pub fn label(self) -> &'static str {
        match self {
            Kind::EmbedNorm => "metal inkling2 small embed_norm tf_ink2_small_embed_norm",
            Kind::Ar => "metal inkling2 small ar tf_ink2_small_ar",
            Kind::ConvDynamic => "metal inkling2 small conv_dynamic tf_ink2_small_conv_dynamic",
            Kind::Router => "metal inkling2 small router tf_ink2_small_router",
            Kind::Logits => "metal inkling2 small logits tf_ink2_small_logits",
            Kind::AttentionPartial => {
                "metal inkling2 small attention_partial tf_ink2_small_attention_partial"
            }
            Kind::CaptureTap => "metal inkling2 small capture_tap tf_ink2_small_capture_tap",
        }
    }

    /// Upstream: `small_ops_plan.zig:48  pub fn threads`.
    pub fn threads(self) -> u32 {
        match self {
            Kind::Logits => 32,
            _ => 256,
        }
    }

    /// Upstream: `small_ops_plan.zig:55  pub fn tgMemory`.
    pub fn tg_memory(self) -> u32 {
        match self {
            Kind::EmbedNorm => 48,
            Kind::Ar => 656,
            Kind::ConvDynamic => 128,
            Kind::Router => 4688,
            Kind::Logits | Kind::AttentionPartial | Kind::CaptureTap => 0,
        }
    }
}

/// One launch's matrix shape.
///
/// Upstream: `small_ops_plan.zig:66  pub const Call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

/// Whether a call's shape is the one the kernel takes.
///
/// Upstream: `small_ops_plan.zig:68  pub fn valid`.
pub fn valid(kind: Kind, c: Call) -> bool {
    if c.rows == 0 || c.rows > MAX_ROWS || c.n == 0 {
        return false;
    }
    match kind {
        Kind::EmbedNorm => c.n == HIDDEN && c.k == HIDDEN,
        Kind::Ar => c.rows >= 2 && c.rows <= MAX_SOURCES && c.n == HIDDEN && c.k == HIDDEN,
        Kind::ConvDynamic => c.n <= 1024 && c.n % 128 == 0 && c.k == 4,
        Kind::Router => c.n == TOPK && c.k == HIDDEN,
        Kind::Logits => c.n <= VOCABULARY && c.k == HIDDEN,
        Kind::AttentionPartial => c.n == HIDDEN && c.k <= BLOCK_SLOTS,
        Kind::CaptureTap => c.n == HIDDEN && c.k < TAP_CHANNELS,
    }
}

/// The elements one launch writes.
///
/// Upstream: `small_ops_plan.zig:81  pub fn outputCount`.
pub fn output_count(kind: Kind, c: Call) -> usize {
    match kind {
        Kind::CaptureTap => c.rows * TAP_CHANNELS * HIDDEN,
        _ => c.rows * c.n,
    }
}

/// [`crate::tree_plan::round_bf16`]: the same nearest-even bf16 round upstream
/// repeats here (small_ops_plan.zig:88).
pub fn round_bf16(v: f64) -> f64 {
    crate::tree_plan::round_bf16(v)
}

/// The stable sigmoid.
///
/// Upstream: `small_ops_plan.zig:99  pub fn sigmoid`.
pub fn sigmoid(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    if x < 0.0 {
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + e)
    }
}

/// The tanh soft cap.
///
/// Upstream: `small_ops_plan.zig:104  pub fn softcap`.
pub fn softcap(x: f64, c: f64) -> f64 {
    c * (x / c).tanh()
}

/// The embedding + RMS norm reference.
///
/// Upstream: `small_ops_plan.zig:108  pub fn embedNormRef`.
pub fn embed_norm_ref(ids: &[u32], table: &[f32], weight: &[f32], out: &mut [f64]) {
    for (r, &id) in ids.iter().enumerate() {
        let row = &table[id as usize * HIDDEN..][..HIDDEN];
        let mut ss: f64 = 0.0;
        for &v in row {
            ss += f64::from(v) * f64::from(v);
        }
        let inv = 1.0 / (ss / HIDDEN as f64 + EPS).sqrt();
        for d in 0..HIDDEN {
            out[r * HIDDEN + d] = f64::from(weight[d]) * (f64::from(row[d]) * inv);
        }
    }
}

/// An accumulation precision.
///
/// Upstream: `small_ops_plan.zig:118  pub const ArAccum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArAccum {
    None,
    F32,
    F16,
    Bf16,
}

/// A summation order.
///
/// Upstream: `small_ops_plan.zig:119  pub const ArOrder`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArOrder {
    Sequential,
    Pairwise,
    Strided,
}

/// How a reference sums.
///
/// Upstream: `small_ops_plan.zig:120  pub const ArSum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArSum {
    pub accum: ArAccum,
    pub order: ArOrder,
}

/// f64 rounded to f16's grid (nearest, ties to even), returned exactly.
fn round_f16(v: f64) -> f64 {
    if v.is_nan() {
        return v;
    }
    let x = v as f32;
    let e = if x == 0.0 {
        0
    } else {
        (x.abs().to_bits() >> 23) as i32 - 127
    };
    let ulp = if e < -14 {
        2f64.powi(-24)
    } else {
        2f64.powi(e - 10)
    };
    let y = (f64::from(x) / ulp).round_ties_even() * ulp;
    if y.abs() > 65504.0 {
        f64::from(f32::from_bits((x.to_bits() & 0x8000_0000) | 0x7f80_0000))
    } else {
        y
    }
}

pub(crate) fn ar_round(v: f64, accum: ArAccum) -> f64 {
    match accum {
        ArAccum::None => v,
        ArAccum::F32 => f64::from(v as f32),
        ArAccum::F16 => round_f16(v),
        ArAccum::Bf16 => round_bf16(v),
    }
}

pub(crate) fn ar_chain(terms: &[f64], sim: ArSum, stride: usize, first: usize) -> f64 {
    let mut total: f64 = 0.0;
    let mut i = first;
    while i < terms.len() {
        total = ar_round(total + ar_round(terms[i], sim.accum), sim.accum);
        i += stride;
    }
    total
}

pub(crate) fn ar_halves(terms: &[f64], sim: ArSum) -> f64 {
    if terms.is_empty() {
        return 0.0;
    }
    if terms.len() == 1 {
        return ar_round(terms[0], sim.accum);
    }
    let mid = terms.len() / 2;
    ar_round(
        ar_halves(&terms[..mid], sim) + ar_halves(&terms[mid..], sim),
        sim.accum,
    )
}

pub(crate) fn ar_sum_in(terms: &[f64], sim: Option<ArSum>) -> f64 {
    if let Some(s) = sim {
        return match s.order {
            ArOrder::Sequential => ar_chain(terms, s, 1, 0),
            ArOrder::Pairwise => ar_halves(terms, s),
            ArOrder::Strided => {
                let mut lanes = [0f64; 32];
                for (i, lane) in lanes.iter_mut().enumerate() {
                    *lane = ar_chain(terms, s, 32, i);
                }
                ar_halves(&lanes, s)
            }
        };
    }
    let mut total: f64 = 0.0;
    for &term in terms {
        total += term;
    }
    total
}

/// The attention-residual reference: normalize each source, then blend the
/// queries over them.
///
/// Upstream: `small_ops_plan.zig:160  pub fn arIn`.
pub fn ar_in(
    blocks: &[f32],
    partial: &[f32],
    queries: &[f32],
    sources: usize,
    q_count: usize,
    sim: Option<ArSum>,
    out: &mut [f64],
) {
    let mut inv = [0f64; MAX_SOURCES];
    let mut terms = [0f64; HIDDEN];
    for s in 0..sources {
        for (d, term) in terms.iter_mut().enumerate() {
            let v: f64 = if s + 1 == sources {
                f64::from(partial[d])
            } else {
                f64::from(blocks[s * HIDDEN + d])
            };
            *term = v * v;
        }
        let ss = ar_sum_in(&terms, sim);
        inv[s] = 1.0 / (ss / HIDDEN as f64 + EPS).sqrt();
    }
    for q in 0..q_count {
        let mut w = [0f64; MAX_SOURCES];
        let mut peak: f64 = f64::NEG_INFINITY;
        for s in 0..sources {
            for (d, term) in terms.iter_mut().enumerate() {
                let v: f64 = if s + 1 == sources {
                    f64::from(partial[d])
                } else {
                    f64::from(blocks[s * HIDDEN + d])
                };
                *term = f64::from(queries[q * HIDDEN + d]) * (v * inv[s]);
            }
            w[s] = ar_sum_in(&terms, sim) * AR_SCALE;
            if w[s] > peak {
                peak = w[s];
            }
        }
        let mut den_terms = [0f64; MAX_SOURCES];
        for s in 0..sources {
            den_terms[s] = (w[s] - peak).exp();
            w[s] = den_terms[s];
        }
        let den = ar_sum_in(&den_terms[..sources], sim);
        for x in &mut w[..sources] {
            *x /= den;
        }
        let mut src_terms = [0f64; MAX_SOURCES];
        for d in 0..HIDDEN {
            for s in 0..sources {
                let v: f64 = if s + 1 == sources {
                    f64::from(partial[d])
                } else {
                    f64::from(blocks[s * HIDDEN + d])
                };
                src_terms[s] = w[s] * (v * inv[s]);
            }
            out[q * HIDDEN + d] = ar_sum_in(&src_terms[..sources], sim);
        }
    }
}

/// [`ar_in`] with the plain summation.
///
/// Upstream: `small_ops_plan.zig:200  pub fn arRef`.
pub fn ar_ref(
    blocks: &[f32],
    partial: &[f32],
    queries: &[f32],
    sources: usize,
    q_count: usize,
    out: &mut [f64],
) {
    ar_in(blocks, partial, queries, sources, q_count, None, out);
}

/// The dynamic convolution reference.
///
/// Upstream: `small_ops_plan.zig:204  pub fn convDynamicRef`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's index facts
pub fn conv_dynamic_ref(
    taps: &[f32],
    input: &[f32],
    static_w: &[f32],
    proj: &[f32],
    rows: usize,
    channels: usize,
    out: &mut [f64],
) {
    let mut projected = [0f64; 32];
    for r in 0..rows {
        for (t_i, p) in projected.iter_mut().enumerate() {
            let mut dot: f64 = 0.0;
            for d in 0..HIDDEN {
                dot += f64::from(proj[t_i * HIDDEN + d]) * f64::from(input[r * HIDDEN + d]);
            }
            *p = round_bf16(dot);
        }
        for c in 0..channels {
            let mut sum = f64::from(taps[(r + 3) * channels + c]);
            for lag in 0..4 {
                let w = f64::from(static_w[lag * channels + c]) + projected[4 * (c / 128) + lag];
                sum += w * f64::from(taps[(r + 3 - lag) * channels + c]);
            }
            out[r * channels + c] = sum / 3.0;
        }
    }
}

/// The router reference: sigmoid scores, bias-biased top-k, ids sorted, weights
/// normalized and scaled.
///
/// Upstream: `small_ops_plan.zig:223  pub fn routerRef`.
pub fn router_ref(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    ids_out: &mut [u32],
    weights_out: &mut [f64],
) {
    let mut scores = [0f64; EXPERT_COUNT];
    let mut keys = [0f64; EXPERT_COUNT];
    for r in 0..rows {
        for e in 0..EXPERT_COUNT {
            let mut dot: f64 = 0.0;
            for d in 0..HIDDEN {
                dot += f64::from(weight[e * HIDDEN + d]) * f64::from(x[r * HIDDEN + d]);
            }
            scores[e] = sigmoid(dot);
            keys[e] = scores[e] + f64::from(bias[e]);
        }
        let mut used = [false; EXPERT_COUNT];
        let mut picked = [0u32; TOPK];
        let mut chosen = [0f64; TOPK];
        for j in 0..TOPK {
            let mut best: usize = EXPERT_COUNT;
            for e in 0..EXPERT_COUNT {
                if used[e] {
                    continue;
                }
                if best == EXPERT_COUNT || keys[e] > keys[best] {
                    best = e;
                }
            }
            used[best] = true;
            picked[j] = best as u32;
            chosen[j] = scores[best];
        }
        for j in 1..TOPK {
            let id = picked[j];
            let sc = chosen[j];
            let mut k = j;
            while k > 0 && picked[k - 1] > id {
                picked[k] = picked[k - 1];
                chosen[k] = chosen[k - 1];
                k -= 1;
            }
            picked[k] = id;
            chosen[k] = sc;
        }
        let mut den: f64 = 1e-20;
        for sc in chosen {
            den += sc;
        }
        for j in 0..TOPK {
            ids_out[r * TOPK + j] = picked[j];
            weights_out[r * TOPK + j] = (chosen[j] / den) * 8.0;
        }
    }
}

/// The logits reference: a bf16-rounded dot, soft-capped.
///
/// Upstream: `small_ops_plan.zig:266  pub fn logitsRef`.
pub fn logits_ref(h: &[f32], unembed: &[f32], rows: usize, vocab: usize, out: &mut [f64]) {
    for r in 0..rows {
        for v in 0..vocab {
            let mut dot: f64 = 0.0;
            for d in 0..HIDDEN {
                dot += f64::from(unembed[v * HIDDEN + d]) * f64::from(h[r * HIDDEN + d]);
            }
            out[r * vocab + v] = softcap(round_bf16(dot), 30.0);
        }
    }
}

/// The attention partial: the boundary row passes `x`, the rest add it.
///
/// Upstream: `small_ops_plan.zig:276  pub fn attentionPartialRef`.
pub fn attention_partial_ref(p: f32, x: f32, boundary: usize) -> f64 {
    debug_assert!(boundary <= BLOCK_SLOTS);
    if boundary != 0 {
        f64::from(x)
    } else {
        f64::from(p + x)
    }
}

/// The block's first element for a row and boundary.
///
/// Upstream: `small_ops_plan.zig:281  pub fn blockOffset`.
pub fn block_offset(row: usize, boundary: usize) -> usize {
    debug_assert!(row < MAX_ROWS && (1..=BLOCK_SLOTS).contains(&boundary));
    (row * BLOCK_SLOTS + boundary - 1) * HIDDEN
}

/// The tap's first element for a row and channel.
///
/// Upstream: `small_ops_plan.zig:286  pub fn tapOffset`.
pub fn tap_offset(row: usize, channel: usize) -> usize {
    debug_assert!(row < MAX_ROWS && channel < TAP_CHANNELS);
    (row * TAP_CHANNELS + channel) * HIDDEN
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walks for this file; these pin the launch tables, the
    /// simple helpers and each FP64 reference on an analytic input.
    #[test]
    fn the_kernel_tables_follow_the_kind() {
        for kind in [
            Kind::EmbedNorm,
            Kind::Ar,
            Kind::ConvDynamic,
            Kind::Router,
            Kind::Logits,
            Kind::AttentionPartial,
            Kind::CaptureTap,
        ] {
            assert!(kind.symbol().starts_with("tf_ink2_small_"));
            assert!(kind.label().contains(kind.symbol()));
            assert_eq!(kind.threads(), if kind == Kind::Logits { 32 } else { 256 });
        }
        assert_eq!(Kind::Router.tg_memory(), 4688);
        assert_eq!(Kind::Logits.tg_memory(), 0);
        let embed = Call {
            rows: 1,
            n: HIDDEN,
            k: HIDDEN,
        };
        assert!(valid(Kind::EmbedNorm, embed));
        assert_eq!(output_count(Kind::EmbedNorm, embed), HIDDEN);
        let tap = Call {
            rows: 2,
            n: HIDDEN,
            k: 1,
        };
        assert!(valid(Kind::CaptureTap, tap));
        assert_eq!(
            output_count(Kind::CaptureTap, tap),
            2 * TAP_CHANNELS * HIDDEN
        );
        assert!(!valid(
            Kind::CaptureTap,
            Call {
                k: TAP_CHANNELS,
                ..tap
            }
        ));
        assert!(!valid(Kind::Ar, Call { rows: 1, ..embed }));
        assert!(!valid(Kind::AttentionPartial, Call { k: 9, ..tap }));
        assert!(!valid(
            Kind::ConvDynamic,
            Call {
                rows: 1,
                n: 100,
                k: 4
            }
        ));
        assert!(valid(
            Kind::ConvDynamic,
            Call {
                rows: 1,
                n: 128,
                k: 4
            }
        ));
        assert!(!valid(Kind::Logits, Call { rows: 0, ..embed }));
    }

    #[test]
    fn the_scalar_helpers_are_exact() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(1.0) + sigmoid(-1.0) - 1.0).abs() < 1e-15);
        assert_eq!(softcap(0.0, 30.0), 0.0);
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(attention_partial_ref(1.0, 2.0, 0), 3.0);
        assert_eq!(attention_partial_ref(1.0, 2.0, 1), 2.0);
        assert_eq!(block_offset(0, 1), 0);
        assert_eq!(block_offset(1, 1), BLOCK_SLOTS * HIDDEN);
        assert_eq!(block_offset(0, 2), HIDDEN);
        assert_eq!(tap_offset(1, 1), (TAP_CHANNELS + 1) * HIDDEN);
        assert_eq!(AR_SCALE, f64::from(f32::from_bits(0x3c71_5bef)));
    }

    #[test]
    fn the_embedding_norm_reference_normalizes() {
        let table = vec![1.0f32; HIDDEN];
        let weight = vec![2.0f32; HIDDEN];
        let mut out = [0f64; HIDDEN];
        embed_norm_ref(&[0], &table, &weight, &mut out);
        let inv = 1.0 / (1.0 + EPS).sqrt();
        assert!((out[0] - 2.0 * inv).abs() < 1e-15);
        assert!((out[HIDDEN - 1] - 2.0 * inv).abs() < 1e-15);
    }

    #[test]
    fn the_attention_residual_reference_blends_one_source() {
        let partial = vec![1.0f32; HIDDEN];
        let queries = vec![1.0f32; HIDDEN];
        let mut out = [0f64; HIDDEN];
        ar_ref(&[], &partial, &queries, 1, 1, &mut out);
        let inv = 1.0 / (1.0 + EPS).sqrt();
        assert!((out[0] - inv).abs() < 1e-12);
        // the exact orders agree on a uniform row; the hardware simulations are
        // deliberately lossy but stay finite and positive
        for order in [ArOrder::Sequential, ArOrder::Pairwise, ArOrder::Strided] {
            let mut got = [0f64; HIDDEN];
            ar_in(
                &[],
                &partial,
                &queries,
                1,
                1,
                Some(ArSum {
                    accum: ArAccum::None,
                    order,
                }),
                &mut got,
            );
            assert!((got[0] - inv).abs() < 1e-12, "{order:?}: {}", got[0]);
        }
        for sim in [
            ArSum {
                accum: ArAccum::F32,
                order: ArOrder::Pairwise,
            },
            ArSum {
                accum: ArAccum::Bf16,
                order: ArOrder::Sequential,
            },
            ArSum {
                accum: ArAccum::F16,
                order: ArOrder::Strided,
            },
        ] {
            let mut got = [0f64; HIDDEN];
            ar_in(&[], &partial, &queries, 1, 1, Some(sim), &mut got);
            assert!(got[0].is_finite() && got[0] > 0.0, "{sim:?}: {}", got[0]);
        }
        // f16 keeps a value on its grid, and a tie goes to even
        assert_eq!(round_f16(1.000_976_562_5), 1.000_976_562_5);
        assert_eq!(round_f16(1.000_488_281_25), 1.0);
        assert_eq!(round_f16(65520.0), f64::INFINITY);
        assert_eq!(round_f16(-65520.0), f64::NEG_INFINITY);
    }

    #[test]
    fn the_dynamic_conv_reference_sums_taps() {
        let taps = [1.0f32, 2.0, 3.0, 4.0];
        let input = vec![0.0f32; HIDDEN];
        let static_w = [0.0f32; 4];
        let proj = vec![0.0f32; 32 * HIDDEN];
        let mut out = [0f64; 1];
        conv_dynamic_ref(&taps, &input, &static_w, &proj, 1, 1, &mut out);
        assert_eq!(out[0], 4.0 / 3.0);
    }

    #[test]
    fn the_router_reference_picks_the_biased_top_k() {
        let x = vec![0.0f32; HIDDEN];
        let weight = vec![0.0f32; EXPERT_COUNT * HIDDEN];
        let bias: Vec<f32> = (0..EXPERT_COUNT).map(|e| e as f32).collect();
        let mut ids = [0u32; TOPK];
        let mut weights = [0f64; TOPK];
        router_ref(&x, &weight, &bias, 1, &mut ids, &mut weights);
        // every score is 0.5, so the eight largest biases win, sorted by id
        assert_eq!(ids, [376, 377, 378, 379, 380, 381, 382, 383]);
        for w in weights {
            assert!((w - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn the_logits_reference_softcaps() {
        let h = vec![0.0f32; HIDDEN];
        let unembed = vec![0.0f32; HIDDEN];
        let mut out = [1f64; 1];
        logits_ref(&h, &unembed, 1, 1, &mut out);
        assert_eq!(out[0], 0.0);
    }
}
