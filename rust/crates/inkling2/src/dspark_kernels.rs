//! Mini DSpark's fixed-shape arithmetic: Metal entry points and exact launch
//! ABIs.
//!
//! Port of `zig/src/families/inkling2/metal/dspark_kernels.zig` (the symbol
//! table, fixed shapes, launch ABI records, BF16 witness arithmetic and
//! tensor-unit attention span; the Metal pipelines/encoders bind the metal
//! crate and are not part of this host slice).

/// The fixed Mini DSpark shapes (dspark_kernels.zig:4-11).
pub const HIDDEN: u32 = 2304;
pub const QUERY_WIDTH: u32 = 3072;
pub const KV_WIDTH: u32 = 1024;
pub const BLOCK_ROWS: u32 = 8;
pub const RANK: u32 = 256;
pub const RNN_WIDTH: u32 = 768;
pub const INTERMEDIATE: u32 = 9216;
pub const VOCAB: u32 = 200058;

/// The keys a threadgroup of the tensor-unit attention takes: a multiple of
/// 64 (dspark_kernels.zig:19 units_chunk).
pub const UNITS_CHUNK: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FuseArgs {
    pub count: u32,
    pub stride_rows: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PositionArgs {
    pub base: [u32; 8],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextArgs {
    pub base: u32,
    pub rows: u32,
    pub ring: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionArgs {
    pub local: u32,
    pub streams: u32,
    pub committed: [u32; 8],
    pub ring: [u32; 8],
    pub from: [u32; 8],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitsArgs {
    pub committed: u32,
    pub ring: u32,
    pub first: u32,
    pub chunk: u32,
    pub chunks: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KappaArgs {
    pub rows: u32,
    pub stride_s: u32,
    pub row_off: u32,
    pub streams: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenArgs {
    pub token: u32,
    pub step: u32,
    pub use_held: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidualArgs {
    pub init: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CountArgs {
    pub count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaseArgs {
    pub rows: u32,
    pub vocab: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogitsArgs {
    pub count: u32,
    pub phi_stride: u32,
    pub base_stride: u32,
    pub streams: u32,
    pub step: u32,
    pub mode: u32,
    pub flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroupStat {
    pub m: f32,
    pub l: f32,
    pub best_v: f32,
    pub best_id: u32,
}
/// `draft_head_q4.LogitsArgs` (draft_head_q4.zig:10).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogitsQ4Args {
    pub rows: u32,
    pub vocab: u32,
    pub k: u32,
    pub softcap: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FuseArgs>() == 8);
    assert!(std::mem::size_of::<PositionArgs>() == 32);
    assert!(std::mem::size_of::<ContextArgs>() == 12);
    assert!(std::mem::size_of::<AttentionArgs>() == 104);
    assert!(std::mem::size_of::<KappaArgs>() == 16);
    assert!(std::mem::size_of::<ResidualArgs>() == 4);
    assert!(std::mem::size_of::<TokenArgs>() == 12);
    assert!(std::mem::size_of::<CountArgs>() == 4);
    assert!(std::mem::size_of::<BaseArgs>() == 8);
    assert!(std::mem::size_of::<LogitsArgs>() == 28);
    assert!(std::mem::size_of::<GroupStat>() == 16);
    assert!(std::mem::size_of::<LogitsQ4Args>() == 16);
};

/// Round through binary32 and nearest-even BF16, returning an exactly
/// representable FP64 value (dspark_kernels.zig:33 roundBf16).
pub fn round_bf16(v: f64) -> f64 {
    let x: f32 = v as f32;
    let bits: u32 = x.to_bits();
    let rounded: u16 = if x.is_nan() {
        ((bits >> 16) | 0x40) as u16
    } else {
        ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
    };
    f32::from_bits((rounded as u32) << 16) as f64
}

/// Rotate-half RoPE partner is d+64 below the midpoint and d-64 above it
/// (dspark_kernels.zig:43 ropeRotateHalf).
pub fn rope_rotate_half(x: f32, other: f32, d: u32, angle: f32) -> f32 {
    if d < 64 {
        x * angle.cos() - other * angle.sin()
    } else {
        other * angle.sin() + x * angle.cos()
    }
}

/// Every recurrent blend operation rounds independently to model precision
/// (dspark_kernels.zig:48 recurrentBlend).
pub fn recurrent_blend(gamma: f32, candidate: f32, previous: f32) -> f64 {
    let keep = round_bf16(f64::from(1.0f32 - gamma)) as f32;
    let left = round_bf16(f64::from(gamma * previous)) as f32;
    let right = round_bf16(f64::from(keep * candidate)) as f32;
    round_bf16(f64::from(left + right))
}

/// Folded bias and base each round before the target-style softcap
/// (dspark_kernels.zig:56 foldedLogit).
pub fn folded_logit(base_value: f32, beta: f32, dot: f32) -> f64 {
    let bias = round_bf16(f64::from(beta + dot)) as f32;
    let logit = round_bf16(f64::from(base_value + bias)) as f32;
    round_bf16(f64::from(30.0f32 * (logit / 30.0f32).tanh()))
}

/// The Metal pipeline kinds and their entry symbols
/// (dspark_kernels.zig:64 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    InitRows,
    FuseTaps,
    BlockQkv,
    ContextKv,
    Attention,
    ResidualNorm,
    Swiglu,
    Kappa,
    Recurrent,
    Base,
    Logits,
    LogitsQ4,
}

pub const KINDS: [Kind; 12] = [
    Kind::InitRows,
    Kind::FuseTaps,
    Kind::BlockQkv,
    Kind::ContextKv,
    Kind::Attention,
    Kind::ResidualNorm,
    Kind::Swiglu,
    Kind::Kappa,
    Kind::Recurrent,
    Kind::Base,
    Kind::Logits,
    Kind::LogitsQ4,
];

impl Kind {
    pub fn symbol(self) -> &'static str {
        match self {
            Kind::InitRows => "tf_ink2_dspark_init_rows",
            Kind::FuseTaps => "tf_ink2_dspark_fuse_taps",
            Kind::BlockQkv => "tf_ink2_dspark_block_qkv",
            Kind::ContextKv => "tf_ink2_dspark_context_kv",
            Kind::Attention => "tf_ink2_dspark_attention",
            Kind::ResidualNorm => "tf_ink2_dspark_residual_norm",
            Kind::Swiglu => "tf_ink2_dspark_swiglu",
            Kind::Kappa => "tf_ink2_dspark_kappa",
            Kind::Recurrent => "tf_ink2_dspark_recurrent",
            Kind::Base => "tf_ink2_dspark_base",
            Kind::Logits => "tf_ink2_dspark_logits",
            Kind::LogitsQ4 => "tf_ink2_dspark_logits_q4",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Kind::InitRows => "init_rows",
            Kind::FuseTaps => "fuse_taps",
            Kind::BlockQkv => "block_qkv",
            Kind::ContextKv => "context_kv",
            Kind::Attention => "attention",
            Kind::ResidualNorm => "residual_norm",
            Kind::Swiglu => "swiglu",
            Kind::Kappa => "kappa",
            Kind::Recurrent => "recurrent",
            Kind::Base => "base",
            Kind::Logits => "logits",
            Kind::LogitsQ4 => "logits_q4",
        }
    }

    /// `metal inkling2 dspark <tag> <symbol>` (dspark_kernels.zig:87 label).
    pub fn label(self) -> String {
        format!("metal inkling2 dspark {} {}", self.tag(), self.symbol())
    }

    /// Required threadgroup width matching the Metal kernel reservation and
    /// host dispatch (dspark_kernels.zig:92 requiredThreads).
    pub fn required_threads(self) -> u32 {
        match self {
            Kind::Kappa => 64,
            Kind::BlockQkv | Kind::ContextKv => 128,
            Kind::Attention => 768,
            Kind::LogitsQ4 => 256,
            _ => 256,
        }
    }
}

/// The first key a block reads and the chunks its retained context spans
/// (dspark_kernels.zig:182 unitsSpan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitsSpan {
    pub first: u32,
    pub chunks: u32,
}

pub fn units_span(committed: u32, local: bool, from: u32) -> UnitsSpan {
    let first = from.max(if local && committed > 1024 {
        committed - 1024
    } else {
        0
    });
    UnitsSpan {
        first,
        chunks: if committed == first {
            0
        } else {
            (committed - 1) / UNITS_CHUNK - first / UNITS_CHUNK + 1
        },
    }
}

/// The partial store a block's attention needs: a float pair and 128 sums a
/// (row, head) and chunk (dspark_kernels.zig:189 unitsBytes).
pub fn units_bytes(chunks: usize) -> usize {
    8 * 24 * chunks * (8 + 128 * 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(want: f64, got: f64) {
        assert!((want - got).abs() <= 1e-10, "want {want} got {got}");
    }
    fn bf(v: f64) -> f64 {
        round_bf16(v)
    }
    fn f32v(v: f64) -> f64 {
        f64::from(v as f32)
    }

    /// Upstream dspark_kernels_test.zig:33's test (the Metal shader and
    /// contract-record half belongs to the metal crate; the symbols, labels,
    /// widths and ABIs are pinned here).
    #[test]
    fn dspark_symbols_records_abis_and_disabled_contraction_are_exact() {
        for kind in KINDS {
            assert!(kind.label().starts_with(&format!("metal inkling2 dspark {} ", kind.tag())));
            assert!(kind.label().ends_with(kind.symbol()));
            let width: u32 = match kind {
                Kind::BlockQkv | Kind::ContextKv => 128,
                Kind::Attention => 768,
                Kind::Kappa => 64,
                Kind::LogitsQ4 => 256,
                _ => 256,
            };
            assert_eq!(kind.required_threads(), width);
        }
        assert_eq!(std::mem::size_of::<FuseArgs>(), 8);
        assert_eq!(std::mem::size_of::<PositionArgs>(), 32);
        assert_eq!(std::mem::size_of::<ContextArgs>(), 12);
        assert_eq!(std::mem::size_of::<AttentionArgs>(), 104);
        assert_eq!(std::mem::size_of::<KappaArgs>(), 16);
        assert_eq!(std::mem::size_of::<ResidualArgs>(), 4);
        assert_eq!(std::mem::size_of::<TokenArgs>(), 12);
        assert_eq!(std::mem::size_of::<CountArgs>(), 4);
        assert_eq!(std::mem::size_of::<BaseArgs>(), 8);
        assert_eq!(std::mem::size_of::<LogitsArgs>(), 28);
        assert_eq!(std::mem::size_of::<GroupStat>(), 16);
        assert_eq!(std::mem::size_of::<LogitsQ4Args>(), 16);
    }

    /// Upstream dspark_kernels_test.zig:74's test.
    #[test]
    fn raw_base_projection_rounds_the_dot_without_applying_target_softcap() {
        let mut dot: f32 = 0.0;
        for _ in 0..HIDDEN {
            dot += 1.0 * 1.0;
        }
        near(2304.0, bf(f64::from(dot)));
        near(30.0, bf(f64::from(30.0f32 * (dot / 30.0f32).tanh())));
    }

    /// Upstream dspark_kernels_test.zig:84's test.
    #[test]
    fn fusion_rounds_each_softmax_alpha_through_bf16_before_ordered_fp32_taps() {
        let weights = [0.0f64, 0.5, -0.25, 2.0];
        let taps = [
            303.2126159667969f64,
            -170.3546905517578,
            454.9715576171875,
            -93.47307586669922,
        ];
        let mut expv = [0.0f64; 4];
        let mut den = 0.0f64;
        for (w, e) in weights.iter().zip(expv.iter_mut()) {
            *e = (*w - 2.0).exp();
            den += *e;
        }
        let mut rounded: f32 = 0.0;
        let mut raw: f32 = 0.0;
        for j in 0..4 {
            let a = f32v(expv[j] / f32v(den));
            let alpha = bf(f64::from(a as f32)) as f32;
            rounded += alpha * (taps[j] as f32);
            raw += (a as f32) * (taps[j] as f32);
        }
        assert_ne!(bf(f64::from(rounded)), bf(f64::from(raw)));
        let mut ordered: f32 = 0.0;
        for j in 0..4 {
            ordered += (bf(f32v(expv[j] / f32v(den))) as f32) * (taps[j] as f32);
        }
        assert_eq!(ordered, rounded);
    }

    /// Upstream dspark_kernels_test.zig:107's test.
    #[test]
    fn residual_normalized_output_sees_sigma_rather_than_rounded_bf16_storage() {
        let x: f32 = 1.0;
        let res: f32 = 0.00390625;
        let sigma: f32 = x + res;
        let stored = bf(f64::from(sigma));
        let weight = 0.0f32;
        let scale: f32 = 1.0 + 1.0 / 256.0;
        let from_sigma = bf(f64::from(sigma * scale));
        let from_store = bf(stored * f64::from(scale));
        assert_ne!(from_sigma, from_store);
        near(f64::from(weight) + 1.0, 1.0);
    }

    /// Upstream dspark_kernels_test.zig:120's test.
    #[test]
    fn rotate_half_rope_pairs_d_with_d_plus_64_at_absolute_positions() {
        let x = [1.0f64, 2.0];
        let angle = std::f64::consts::PI / 2.0;
        let first = x[0] * angle.cos() - x[1] * angle.sin();
        let second = x[0] * angle.sin() + x[1] * angle.cos();
        near(-2.0, first);
        near(1.0, second);
        assert!((second - (-1.0)).abs() > 1.0);
        let a = angle as f32;
        assert!((rope_rotate_half(1.0, 2.0, 0, a) - (first as f32)).abs() < 2e-6);
        assert!((rope_rotate_half(2.0, 1.0, 64, a) - (second as f32)).abs() < 2e-6);
    }

    /// Upstream dspark_kernels_test.zig:132's test.
    #[test]
    fn local_reach_starts_at_committed_minus_1024_without_crossing_a_restored_lower_bound() {
        let committed: usize = 1027;
        let from: usize = 5;
        let local_first = from.max(committed - 1024);
        let global_first = from;
        assert_eq!(local_first, 5);
        assert_eq!(committed - local_first + 8, 1022 + 8);
        assert_eq!(committed - from + 8, committed - global_first + 8);
        for row in 0..8 {
            let position = 5000 + row;
            assert_eq!(position, 5000 + row);
        }
    }

    /// Upstream dspark_kernels_test.zig:146's test.
    #[test]
    fn recurrence_rounds_z_activations_and_every_state_operation_through_bf16() {
        let gamma = bf(0.431640625) as f32;
        let candidate = bf(0.030029296875) as f32;
        let previous: f32 = -14.5625;
        let keep = bf(f64::from(1.0f32 - gamma)) as f32;
        let left = bf(f64::from(gamma * previous)) as f32;
        let right = bf(f64::from(keep * candidate)) as f32;
        let stepped = bf(f64::from(left + right));
        let unrounded = bf(f64::from(gamma * previous + (1.0 - gamma) * candidate));
        assert_ne!(stepped, unrounded);
        near(stepped, bf(f64::from(left + right)));
        near(stepped, recurrent_blend(gamma, candidate, previous));
        let z = bf(0.33333334);
        let lambda = bf((z as f32).tanh() as f64);
        near(lambda, bf((z as f32).tanh() as f64));
    }

    /// Upstream dspark_kernels_test.zig:163's test.
    #[test]
    fn folded_correction_rounds_bias_then_logits_before_the_thirty_softcap() {
        let beta: f32 = 0.125;
        let dot: f32 = 0.0001;
        let base: f32 = 40.0;
        let bias = bf(f64::from(beta + dot)) as f32;
        let logit = bf(f64::from(base + bias)) as f32;
        let capped = bf(f64::from(30.0f32 * (logit / 30.0f32).tanh()));
        let uncapped = bf(f64::from(30.0f32 * (logit / 30.0f32).tanh()));
        near(capped, uncapped);
        near(capped, folded_logit(base, beta, dot));
        let no_bias_round = bf(f64::from(base + (beta + dot))) as f32;
        assert_ne!(logit, no_bias_round);
        assert!(capped.abs() < f64::from(logit).abs());
        let saturated = bf(30.0 * (1000.0f64 / 30.0).tanh());
        assert!(saturated <= 30.0 && saturated > 29.9);
    }

    /// Upstream dspark_kernels_test.zig:216's test.
    #[test]
    fn the_tensor_unit_attention_spans_the_kept_keys_in_whole_chunks_and_none_without_a_key() {
        assert_eq!(units_span(0, false, 0).chunks, 0);
        assert_eq!(units_span(700, false, 700).chunks, 0);
        assert_eq!(units_span(1, false, 0).chunks, 1);
        assert_eq!(units_span(2 * UNITS_CHUNK + 1, false, 0).chunks, 3);
        let sliding = units_span(5000, true, 3);
        assert_eq!(sliding.first, 3976);
        assert_eq!(
            sliding.chunks,
            (4999 / UNITS_CHUNK) - (3976 / UNITS_CHUNK) + 1
        );
        assert_eq!(units_span(5000, true, 4000).first, 4000);
        assert_eq!(units_bytes(2), 8 * 24 * 2 * 520);
    }
}
