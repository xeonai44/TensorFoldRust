//! ModelOpt checkpoints' pure host weight views and row padding.
//!
//! Port of the pure host half of `zig/src/cuda/modelopt.zig` (lines 14,
//! 83-94): `padded`, `fp8Weight`, `bf16Weight`. The `Packer` kernels and
//! launches stay device gaps.

use crate::qmmf;

/// Rows padded to whole 128-row blocks, as every lane format pads them.
///
/// Upstream: `modelopt.zig:14  pub const padded`.
pub use crate::nvfp4::padded;

/// The lane matmul's view of a packed per-tensor FP8 projection.
///
/// Upstream: `modelopt.zig:85  pub fn fp8Weight`.
#[must_use]
pub fn fp8_weight(codes: u64, scale: f32, n: usize, k: usize) -> qmmf::Weight {
    qmmf::Weight {
        mode: qmmf::Mode::Fp8,
        codes,
        scales: 0,
        scale,
        n: n as u32,
        k: k as u32,
        npad: padded(n) as u32,
        act: 0.0,
        sk: 0,
    }
}

/// The lane matmul's view of a packed bf16 projection.
///
/// Upstream: `modelopt.zig:90  pub fn bf16Weight`.
#[must_use]
pub fn bf16_weight(w: u64, n: usize, k: usize) -> qmmf::Weight {
    qmmf::Weight {
        mode: qmmf::Mode::Bf16,
        codes: w,
        scales: 0,
        scale: 1.0,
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

    /// Mirrors `modelopt.zig:96  test "lane views carry their mode, padded rows and scale"`.
    #[test]
    fn lane_views_carry_their_mode_padded_rows_and_scale() {
        let f = fp8_weight(1, 0.5, 10304, 2688);
        assert_eq!(f.mode, qmmf::Mode::Fp8);
        assert_eq!(f.npad, 10368);
        assert_eq!(f.scale, 0.5);
        let b = bf16_weight(1, 256, 2688);
        assert_eq!(b.mode, qmmf::Mode::Bf16);
        assert_eq!(b.npad, 256);
        assert_eq!(b.scale, 1.0);
    }
}
