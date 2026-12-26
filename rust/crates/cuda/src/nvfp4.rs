//! NVFP4 checkpoints (e2m1 codes, e4m3 scales a 16 inputs, fp32 global
//! scale) for the lane matmul and the prompt GEMM.
//!
//! Port of the pure host packing/view half of `zig/src/cuda/nvfp4.zig`
//! (lines 14-64). The loaded `Prompt` kernels and launches stay device gaps.

use crate::qmmf;

/// Inputs one kernel stage reads (upstream `pub const group = qmmf.group`).
pub const GROUP: usize = qmmf::GROUP;

/// Rows padded as qmm.pack pads them: whole 128-row blocks.
///
/// Upstream: `nvfp4.zig:19  pub fn padded`.
#[must_use]
pub fn padded(n: usize) -> usize {
    n.div_ceil(128) * 128
}

/// The lane matmul's view of a packed NVFP4 projection.
///
/// Upstream: `nvfp4.zig:59  pub fn weight`.
#[must_use]
pub fn weight(words: u64, scales: u64, global_scale: f32, n: usize, k: usize) -> qmmf::Weight {
    qmmf::Weight {
        mode: qmmf::Mode::Fp4,
        codes: words,
        scales,
        scale: global_scale,
        n: n as u32,
        k: k as u32,
        npad: padded(n) as u32,
        act: 0.0,
        sk: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the padded rows and the packed weight view.
    #[test]
    fn port_added_nvfp4_weight_pads_rows_and_carries_the_global_scale() {
        assert_eq!(padded(0), 0);
        assert_eq!(padded(1), 128);
        assert_eq!(padded(500), 512);
        let w = weight(0x10, 0x20, 0.5, 130, 128);
        assert_eq!(w.mode, qmmf::Mode::Fp4);
        assert_eq!(w.codes, 0x10);
        assert_eq!(w.scales, 0x20);
        assert_eq!(w.scale, 0.5);
        assert_eq!((w.n, w.k, w.npad), (130, 128, 256));
    }
}
