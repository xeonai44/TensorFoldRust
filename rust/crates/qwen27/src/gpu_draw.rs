//! Bit-exact Qwen27 Metal GPU BF16 top-k + binary64 keyed sampler and safe
//! pick-to-id copy.
//!
//! Port of the host selection/record half of `zig/src/families/qwen27/
//! gpu_draw.zig` (189 lines): the constants, the 64-byte `SampleRule` record,
//! the seeded-draw gate and `supportsSampling`. `Ops` (Metal pipelines and
//! launches) stays a device-bound gap.

use std::sync::atomic::{AtomicU8, Ordering};

/// Upstream: `gpu_draw.zig:8  pub const slices`.
pub const SLICES: u32 = 32;
/// Upstream: `gpu_draw.zig:9  pub const kmax`.
pub const KMAX: u32 = 64;
/// Upstream: `gpu_draw.zig:10  pub const invalid_token`.
pub const INVALID_TOKEN: u32 = 0xffff_ffff;
/// Upstream: `gpu_draw.zig:11  pub const max_jobs`.
pub const MAX_JOBS: usize = 128;

/// Upstream: `gpu_draw.zig:13  pub const Pick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Pick {
    pub token: u32,
    pub nonfinite: u32,
}

/// Upstream: `gpu_draw.zig:14  pub const SliceCand`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SliceCand {
    pub word: u16,
    pub pad: u16,
    pub id: u32,
}

/// Upstream: `gpu_draw.zig:15  pub const CopyArgs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct CopyArgs {
    pub from_slot: u32,
    pub vocab: u32,
}

/// Upstream: `gpu_draw.zig:17  pub const SampleRule`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SampleRule {
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub pos_lo: u32,
    pub pos_hi: u32,
    pub temp_bits: u64,
    pub top_p_bits: u64,
    pub min_log_bits: u64,
    pub top_k: u32,
    pub vocab: u32,
    pub stride: u32,
    pub row_in: u32,
    pub pick_out: u32,
    pub has_min_p: u32,
}

impl SampleRule {
    /// Upstream: `gpu_draw.zig:26  SampleRule.init`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn init(
        seed: u64,
        position: u64,
        temperature: f64,
        top_k: u32,
        top_p: f64,
        min_p: f64,
        min_log: f64,
        vocab: u32,
        stride: u32,
        row_in: u32,
        pick_out: u32,
    ) -> SampleRule {
        let t = temperature.max(1e-6);
        SampleRule {
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            pos_lo: position as u32,
            pos_hi: (position >> 32) as u32,
            temp_bits: t.to_bits(),
            top_p_bits: top_p.to_bits(),
            min_log_bits: min_log.to_bits(),
            top_k,
            vocab,
            stride,
            row_in,
            pick_out,
            has_min_p: u32::from(min_p > 0.0),
        }
    }
}

// 0: unset (read the environment), 1: seeded armed, 2: seeded disarmed
static SEEDED_ENV: AtomicU8 = AtomicU8::new(0);

/// `TF_Q27_GPU_SEEDED_DRAW=1`: the seeded GPU sampler's binary64 polynomials
/// vs host libm.
///
/// Upstream: `gpu_draw.zig:58  pub fn seededDraw`.
#[must_use]
pub fn seeded_draw() -> bool {
    let state = SEEDED_ENV.load(Ordering::Relaxed);
    match state {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("TF_Q27_GPU_SEEDED_DRAW")
                .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            SEEDED_ENV.store(if on { 2 } else { 0 }, Ordering::Relaxed);
            on
        }
    }
}

/// Tests: arm the seeded gate without touching the process environment.
#[cfg(test)]
pub fn arm_seeded_for_test() {
    SEEDED_ENV.store(1, Ordering::Relaxed);
}

/// Tests: disarm the seeded gate.
#[cfg(test)]
pub fn disarm_seeded_for_test() {
    SEEDED_ENV.store(2, Ordering::Relaxed);
}

/// Greedy always (main's argmax); seeded only under
/// `TF_Q27_GPU_SEEDED_DRAW` (polys vs host libm).
///
/// Upstream: `gpu_draw.zig:51  pub fn supportsSampling`.
#[must_use]
pub fn supports_sampling(temperature: f64, top_k: u32, vocab: u32) -> bool {
    if vocab == 0 {
        return false;
    }
    if temperature <= 0.0 {
        return true;
    }
    if !seeded_draw() {
        return false;
    }
    top_k > 0 && top_k <= KMAX
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors gpu_draw.zig:170: supportsSampling accepts greedy and top_k
    /// 1..64, refuses wide/zero top_k.
    #[test]
    fn supports_sampling_accepts_greedy_and_top_k_1_to_64_refuses_wide_and_zero_top_k() {
        assert_eq!(8, std::mem::size_of::<Pick>());
        assert_eq!(8, std::mem::size_of::<SliceCand>());
        assert_eq!(8, std::mem::size_of::<CopyArgs>());
        assert_eq!(64, std::mem::size_of::<SampleRule>());
        // default: seeded GPU draw is off (the polynomials differ from host
        // libm), greedy stays on
        disarm_seeded_for_test();
        assert!(!seeded_draw());
        assert!(supports_sampling(0.0, 0, 248_320));
        assert!(!supports_sampling(0.7, 1, 248_320));
        assert!(!supports_sampling(0.7, 20, 248_320));
        assert!(!supports_sampling(1.0, 64, 248_320));
        assert!(!supports_sampling(0.7, 0, 248_320));
        assert!(!supports_sampling(0.7, 65, 248_320));
        assert!(!supports_sampling(0.0, 20, 0));
        // the opt-in arms the seeded GPU draw with the same top_k bounds
        arm_seeded_for_test();
        assert!(supports_sampling(0.7, 1, 248_320));
        assert!(supports_sampling(0.7, 20, 248_320));
        assert!(supports_sampling(1.0, 64, 248_320));
        assert!(!supports_sampling(0.7, 0, 248_320));
        assert!(!supports_sampling(0.7, 65, 248_320));
        assert!(!supports_sampling(0.0, 20, 0));
        disarm_seeded_for_test();
    }

    /// Port-added: SampleRule.init clamps temperature and masks the 64-bit
    /// seed/position fields into their two halves.
    #[test]
    fn port_added_sample_rule_init_clamps_temperature_and_splits_words() {
        let r = SampleRule::init(
            0x1234_5678_9abc_def0,
            0x0000_0001_0000_0002,
            0.0,
            32,
            0.95,
            0.05,
            -5.0,
            248_320,
            4096,
            2,
            7,
        );
        assert_eq!(0x9abc_def0, r.seed_lo);
        assert_eq!(0x1234_5678, r.seed_hi);
        assert_eq!(0x0000_0002, r.pos_lo);
        assert_eq!(0x0000_0001, r.pos_hi);
        assert_eq!(1e-6f64.to_bits(), r.temp_bits);
        assert_eq!(1, r.has_min_p);
        assert_eq!((32, 248_320, 4096, 2, 7), (r.top_k, r.vocab, r.stride, r.row_in, r.pick_out));
        let plain = SampleRule::init(1, 2, 1.0, 1, 1.0, 0.0, 0.0, 1, 1, 0, 0);
        assert_eq!(0, plain.has_min_p);
        assert_eq!(1.0f64.to_bits(), plain.temp_bits);
    }
}
