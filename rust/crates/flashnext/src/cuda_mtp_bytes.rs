//! The Flash Next MTP head's device bytes beyond the main model's: its weights,
//! scratch and shared expert by form.
//!
//! Port of `zig/src/families/flashnext/cuda_mtp_bytes.zig` (80 lines), with all
//! three inline walks (`:44`, `:52`, `:62`). Pure host arithmetic only; no
//! device allocation is performed.

use crate::cuda_mtp::ROUND_ROWS;
use crate::cuda_mtp_draw::TOPK_MAX;
use crate::cuda_prompt_wt::{DIMS, EXPERTS_N, MOE_W, PROJ_N};

/// The draft-lane count of `cuda_draft_draw.zig:5 lanes_max`.
const LANES_MAX: usize = 16;

/// The split best's scratch: each warp's best and id bits, its exponent sum,
/// then a counter a row (`round_rows` rows).
///
/// Upstream: `cuda_mtp_bytes.zig:9  pub const split_bytes`.
pub const SPLIT_BYTES: usize = ROUND_ROWS * 32 * 8 + ROUND_ROWS * 32 * 4 + ROUND_ROWS * 4;

/// `cuda_draw_batch.zig:10-12`: `rows_max` rows of best values, bf16 candidates
/// and i32 columns.
///
/// Upstream: `cuda_mtp_bytes.zig:35` (`cuda_draw_batch.zig:bytes`).
pub const DRAW_BATCH_BYTES: usize = {
    let rows_max = ROUND_ROWS;
    let vals_at = rows_max * 16;
    let cols_at = vals_at + rows_max * TOPK_MAX * 2;
    cols_at + rows_max * TOPK_MAX * 4
};

/// `cuda_draft_draw.zig:8  scoreBytes(v)`: `lanes_max * v` bf16 scores.
///
/// Upstream: `cuda_mtp_bytes.zig:35` (`cuda_draft_draw.zig:scoreBytes`).
#[must_use]
pub const fn score_bytes(v: usize) -> usize {
    LANES_MAX * v * 2
}

/// A shared projection's stored form: the affine pair, a whole BF16 tensor, or
/// MXFP8 codes with their scales.
///
/// Upstream: `cuda_mtp_bytes.zig:12  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Affine,
    Bf16,
    Mxfp8,
}

/// The head's shared expert on the device: its intermediate width and each of
/// the three projections' stored form.
///
/// Upstream: `cuda_mtp_bytes.zig:15  pub const Shared`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shared {
    pub width: usize,
    pub gate: Format,
    pub up: Format,
    pub down: Format,
}

impl Shared {
    /// The affine default of all three projections.
    #[must_use]
    pub fn affine(width: usize) -> Shared {
        Shared {
            width,
            gate: Format::Affine,
            up: Format::Affine,
            down: Format::Affine,
        }
    }
}

/// Device bytes a shared projection of `n` rows by `k` takes in `form`: 5/8 a
/// weight affine, two BF16, 33/32 MXFP8.
///
/// Upstream: `cuda_mtp_bytes.zig:25  fn sharedBytes`.
fn shared_bytes(n: usize, k: usize, form: Format) -> usize {
    let count = n * k;
    match form {
        Format::Affine => count / 2 * 5 / 4,
        Format::Bf16 => 2 * count,
        Format::Mxfp8 => count + count / 32,
    }
}

/// Device bytes the head's weights take beyond the main model's: `fp8` routed
/// experts, `shared` the shared expert.
///
/// Upstream: `cuda_mtp_bytes.zig:35  pub fn headBytes`.
#[must_use]
pub fn head_bytes(fp8: bool, shared: Shared) -> usize {
    let weights = 3 * MOE_W * DIMS;
    let nvfp4 = weights / 2 * 5 / 4;
    let routed = if fp8 {
        weights + 3 * (MOE_W / 128) * (DIMS / 128) * 4
    } else {
        nvfp4
    };
    let gate_up =
        shared_bytes(shared.width, DIMS, shared.gate) + shared_bytes(shared.width, DIMS, shared.up);
    let experts = EXPERTS_N * routed + gate_up + shared_bytes(DIMS, shared.width, shared.down);
    let attn = (PROJ_N + DIMS) * DIMS / 2 * 5 / 4;
    let draft = 79_591 * DIMS / 2 * 5 / 4;
    experts
        + attn
        + draft
        + 2 * DIMS * DIMS / 2 * 5 / 4
        + DRAW_BATCH_BYTES
        + score_bytes(79_591)
        + SPLIT_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_mtp_bytes.zig:44  test "the head's bytes: NVFP4 experts as before, FP8 routed experts a byte a weight and their f32 block scales"`.
    #[test]
    fn head_bytes_nvfp4_versus_fp8_routed_experts() {
        let before = (EXPERTS_N + 1) * 3 * MOE_W * DIMS / 2 * 5 / 4
            + (PROJ_N + DIMS) * DIMS / 2 * 5 / 4
            + 79_591 * DIMS / 2 * 5 / 4
            + 2 * DIMS * DIMS / 2 * 5 / 4;
        assert_eq!(24_832, SPLIT_BYTES);
        assert_eq!(
            before + DRAW_BATCH_BYTES + score_bytes(79_591) + SPLIT_BYTES,
            head_bytes(false, Shared::affine(MOE_W))
        );
        // an expert's three projections: 640 x 2560 bytes and 5 x 20 scales each,
        // against 5/8 of a byte a weight
        assert_eq!(
            EXPERTS_N * (3 * (640 * 2560 + 5 * 20 * 4) - 3 * 640 * 2560 * 5 / 8),
            head_bytes(true, Shared::affine(MOE_W)) - head_bytes(false, Shared::affine(MOE_W))
        );
    }

    /// Upstream: `cuda_mtp_bytes.zig:52  test "a 1280-wide shared expert adds its three projections: the 3,072,000 bytes the 640 width undercounted"`.
    #[test]
    fn a_1280_wide_shared_expert_adds_three_projections() {
        let added = 3 * (1280 - MOE_W) * DIMS / 2 * 5 / 4;
        assert_eq!(3_072_000, added);
        assert_eq!(
            added,
            head_bytes(false, Shared::affine(1280)) - head_bytes(false, Shared::affine(MOE_W))
        );
        assert_eq!(
            added,
            head_bytes(true, Shared::affine(1280)) - head_bytes(true, Shared::affine(MOE_W))
        );
        assert_eq!(
            head_bytes(true, Shared::affine(MOE_W)) - head_bytes(false, Shared::affine(MOE_W)),
            head_bytes(true, Shared::affine(1280)) - head_bytes(false, Shared::affine(1280))
        );
    }

    /// Upstream: `cuda_mtp_bytes.zig:62  test "the shared expert's bytes follow the form it is stored in: affine, BF16 and MXFP8 at both widths"`.
    #[test]
    fn shared_expert_bytes_follow_the_stored_form() {
        let bf16 = Shared {
            width: 1280,
            gate: Format::Bf16,
            up: Format::Bf16,
            down: Format::Bf16,
        };
        let mxfp8 = Shared {
            width: 1280,
            gate: Format::Mxfp8,
            up: Format::Mxfp8,
            down: Format::Mxfp8,
        };
        assert_eq!(
            6_144_000,
            head_bytes(false, Shared::affine(1280)) - head_bytes(false, Shared::affine(0))
        );
        assert_eq!(
            19_660_800,
            head_bytes(false, bf16) - head_bytes(false, Shared::affine(0))
        );
        assert_eq!(
            10_137_600,
            head_bytes(false, mxfp8) - head_bytes(false, Shared::affine(0))
        );
        let affine_added =
            head_bytes(false, Shared::affine(1280)) - head_bytes(false, Shared::affine(MOE_W));
        let bf16_wide = Shared {
            width: MOE_W,
            gate: Format::Bf16,
            up: Format::Bf16,
            down: Format::Bf16,
        };
        let mxfp8_wide = Shared {
            width: MOE_W,
            gate: Format::Mxfp8,
            up: Format::Mxfp8,
            down: Format::Mxfp8,
        };
        let bf16_added = head_bytes(false, bf16) - head_bytes(false, bf16_wide);
        let mxfp8_added = head_bytes(false, mxfp8) - head_bytes(false, mxfp8_wide);
        assert_eq!(9_830_400, bf16_added);
        assert_eq!(5_068_800, mxfp8_added);
        assert_eq!(6_758_400, bf16_added - affine_added);
        assert_eq!(1_996_800, mxfp8_added - affine_added);
        let bf16_down = Shared {
            width: 1280,
            gate: Format::Mxfp8,
            up: Format::Mxfp8,
            down: Format::Bf16,
        };
        assert_eq!(
            shared_bytes(DIMS, 1280, Format::Bf16) - shared_bytes(DIMS, 1280, Format::Mxfp8),
            head_bytes(false, bf16_down) - head_bytes(false, mxfp8)
        );
    }
}
