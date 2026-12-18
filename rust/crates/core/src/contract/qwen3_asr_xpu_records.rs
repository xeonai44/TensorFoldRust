//! Qwen3-ASR's Gen12LP launches (qwen3_asr.cl, its _mv, lfm3.cl at GQ 2) and
//! what the driver builds of their SPIR-V.
//!
//! Port of `zig/src/core/contract/qwen3_asr_xpu_records.zig` (84 lines). The
//! comptime helpers are `const fn`s and the notes collect in a `String`.

use crate::contract::xpu_limits::{self, Format, XpuLaunch, XpuUsage};

/// A launch as the binding sets it, what the driver reports for it, and its
/// kernel's argument count.
///
/// Upstream: `qwen3_asr_xpu_records.zig:9  pub const Record`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub launch: XpuLaunch<'static>,
    pub usage: XpuUsage,
    pub args: u32,
}

/// A kernel the driver builds at its own SIMD width (no required sub-group),
/// with the spill it reports.
///
/// Upstream: `qwen3_asr_xpu_records.zig:18  fn built`.
#[allow(clippy::too_many_arguments)]
const fn built(
    name: &'static str,
    symbol: &'static str,
    image: &'static str,
    threads: [u32; 3],
    slm: u32,
    args: u32,
    sub_group: u32,
    spill: u32,
) -> Record {
    Record {
        launch: XpuLaunch {
            name,
            symbol,
            image,
            format: Format::Spirv,
            threads,
            slm,
            sub_group,
            grf: 128,
        },
        usage: XpuUsage {
            threads,
            slm,
            sub_group,
            grf: 128,
            spill,
            private: 0,
        },
        args,
    }
}

/// A launch at the 16-lane sub-group.
///
/// Upstream: `qwen3_asr_xpu_records.zig:13  fn rec`.
const fn rec(
    name: &'static str,
    symbol: &'static str,
    image: &'static str,
    threads: [u32; 3],
    slm: u32,
    args: u32,
) -> Record {
    built(name, symbol, image, threads, slm, args, 16, 0)
}

/// Every launch tf-qwen3-asr-xpu makes of these images (glue's add_bf16 is
/// Nemotron's, outside this family).
///
/// Upstream: `qwen3_asr_xpu_records.zig:27  pub const records`.
pub const RECORDS: [Record; 12] = [
    // the 64 x 64 tile builds at SIMD 8; the Linear's spills 1,024 bytes, the
    // conv's none (Iris Xe's driver)
    built(
        "qwen3-asr asr_gemm",
        "asr_gemm",
        "qwen3_asr",
        [16, 16, 1],
        8192,
        12,
        8,
        1024,
    ),
    built(
        "qwen3-asr asr_conv",
        "asr_conv",
        "qwen3_asr",
        [16, 16, 1],
        8192,
        10,
        8,
        0,
    ),
    rec(
        "qwen3-asr asr_flatten",
        "asr_flatten",
        "qwen3_asr",
        [256, 1, 1],
        0,
        6,
    ),
    rec(
        "qwen3-asr asr_layernorm",
        "asr_layernorm",
        "qwen3_asr",
        [256, 1, 1],
        64,
        6,
    ),
    rec(
        "qwen3-asr asr_gelu",
        "asr_gelu",
        "qwen3_asr",
        [256, 1, 1],
        0,
        3,
    ),
    rec(
        "qwen3-asr asr_attn_full",
        "asr_attn_full",
        "qwen3_asr",
        [16, 1, 1],
        0,
        5,
    ),
    rec(
        "qwen3-asr asr_qk_rope",
        "asr_qk_rope",
        "qwen3_asr",
        [16, 1, 1],
        0,
        14,
    ),
    rec(
        "qwen3-asr asr_gemv",
        "asr_gemv",
        "qwen3_asr_mv",
        [64, 1, 1],
        0,
        5,
    ),
    rec(
        "qwen3-asr lfm3_gq2 lfm3_rmsnorm",
        "lfm3_rmsnorm",
        "lfm3_gq2",
        [256, 1, 1],
        64,
        5,
    ),
    rec(
        "qwen3-asr lfm3_gq2 lfm3_attn_partial",
        "lfm3_attn_partial",
        "lfm3_gq2",
        [32, 1, 1],
        0,
        13,
    ),
    rec(
        "qwen3-asr lfm3_gq2 lfm3_attn_merge_gate",
        "lfm3_attn_merge_gate",
        "lfm3_gq2",
        [16, 1, 1],
        0,
        10,
    ),
    rec(
        "qwen3-asr lfm3_gq2 lfm3_swiglu",
        "lfm3_swiglu",
        "lfm3_gq2",
        [64, 1, 1],
        0,
        4,
    ),
];

/// Gate 5's planted control: the norm at 1,024 work-items, twice what a
/// Gen12LP work-group holds.
///
/// Upstream: `qwen3_asr_xpu_records.zig:44  pub const control`.
pub const CONTROL: Record = {
    let mut r = rec(
        "control: qwen3-asr asr_layernorm at 1024 work-items",
        "asr_layernorm",
        "qwen3_asr",
        [1024, 1, 1],
        64,
        6,
    );
    r.usage.threads = [256, 1, 1];
    r
};

/// Every problem the records have against the Gen12LP row from their
/// declarations alone; returns how many.
///
/// Upstream: `qwen3_asr_xpu_records.zig:51  pub fn check`.
pub fn check(out: &mut String) -> usize {
    let mut n = 0;
    for r in &RECORDS {
        n += xpu_limits::fits(&r.launch, &xpu_limits::GEN12LP, out);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `qwen3_asr_xpu_records.zig:57  test "every Qwen3-ASR XPU
    /// launch fits Gen12LP, and the planted control does not"`.
    #[test]
    fn every_qwen3_asr_xpu_launch_fits_gen12lp_and_the_planted_control_does_not() {
        let mut out = String::new();
        assert_eq!(check(&mut out), 0);
        assert!(xpu_limits::fits(&CONTROL.launch, &xpu_limits::GEN12LP, &mut out) > 0);
        // the control is only red for its work-group: at the norm's own 256 it
        // fits
        let mut legal = CONTROL.launch;
        legal.threads = [256, 1, 1];
        assert_eq!(xpu_limits::fits(&legal, &xpu_limits::GEN12LP, &mut out), 0);
    }

    /// Upstream: `qwen3_asr_xpu_records.zig:69  test "Gen12LP has no 256-GRF
    /// mode, and a work-group of 512 fits at sub-group 16"`.
    #[test]
    fn gen12lp_has_no_256_grf_mode_and_a_work_group_of_512_fits_at_sub_group_16() {
        let mut out = String::new();
        let t = xpu_limits::GEN12LP;
        let mut l = RECORDS[2].launch;
        l.grf = 256;
        assert_eq!(xpu_limits::fits(&l, &t, &mut out), 1);
        l = RECORDS[2].launch;
        l.threads = [512, 1, 1];
        assert_eq!(xpu_limits::fits(&l, &t, &mut out), 0);
        // at SIMD 8 a subslice holds 8 EUs x 7 threads x 8 lanes = 448
        // work-items: 512 does not fit
        l.sub_group = 8;
        assert_eq!(xpu_limits::fits(&l, &t, &mut out), 1);
        assert_eq!(u64::from(t.eus_xe_core) * u64::from(t.xe_cores), 96);
    }
}
