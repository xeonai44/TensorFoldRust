//! Host planning half of MiniMax-M3's CUDA DSpark drafter: the fully-connected
//! input cut across TP ranks, the per-layer tap map and a drafter cache's byte
//! count.
//!
//! Port of the host helpers of `zig/src/families/minimax_m3/cuda_dspark.zig`:
//! `fcCut` `:100`, `tapAt` `:179`, `Caches.bytes` `:94`, the layout constants
//! `pick_stride` `:187`, `max_blocks` `:189` and `pick_set` `:191`, with both
//! inline walks (`:326`, `:332`) mirrored. `Caches`/`Drafter` device buffers,
//! kernels, NCCL gathers and the forward stay device-bound gaps.

use crate::dspark::Config;
use crate::state::WINDOW_ROWS;

/// A rank's `(value, id)` in the picks' gather, padded so two ranks' gathers
/// can go by RoCE writes (16-byte rows).
///
/// Upstream: `cuda_dspark.zig:187  const pick_stride`.
pub const PICK_STRIDE: usize = 16;
/// Blocks a pass may hold: as many as a decode window's rows take
/// (`perPass`).
///
/// Upstream: `cuda_dspark.zig:189  const max_blocks = state.window_rows`.
pub const MAX_BLOCKS: usize = WINDOW_ROWS;
/// One block's picks: up to 8 ranks' `(value, id)`, then its walk i32 `[17]`;
/// 256 keeps the gathers 16-byte aligned.
///
/// Upstream: `cuda_dspark.zig:191  const pick_set`.
pub const PICK_SET: usize = 256;

// The upstream comptime assertion (`cuda_dspark.zig:192`):
// 8 * pick_stride + 17 * 4 <= pick_set.
const _: () = assert!(8 * PICK_STRIDE + 17 * 4 <= PICK_SET);

/// The DSpark host refusals (upstream's `error.UnexpectedMiniMaxTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedMiniMaxTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedMiniMaxTensor => "UnexpectedMiniMaxTensor",
        })
    }
}

impl std::error::Error for Error {}

/// fc's input columns a rank takes: `5 x hidden` cut evenly, in whole 64-input
/// groups (`qmmf.packBf16`'s k).
///
/// Upstream: `cuda_dspark.zig:100  pub fn fcCut`.
///
/// Labelled adaptation: the `5 * hidden` product is checked and refused as
/// [`Error::UnexpectedMiniMaxTensor`] instead of trapping on overflow.
///
/// # Errors
/// [`Error::UnexpectedMiniMaxTensor`] for a zero or uneven world, a share
/// that is not a whole 64-input group, or an overflowing hidden width.
pub fn fc_cut(hidden: usize, world: usize) -> Result<usize, Error> {
    let taps_in = hidden
        .checked_mul(5)
        .ok_or(Error::UnexpectedMiniMaxTensor)?;
    if world == 0 || taps_in % world != 0 || (taps_in / world) % 64 != 0 {
        return Err(Error::UnexpectedMiniMaxTensor);
    }
    Ok(taps_in / world)
}

/// The five tapped layers' slots in order, `-1` elsewhere.
///
/// Upstream: `cuda_dspark.zig:179  pub fn tapAt`.
///
/// Labelled adaptation: `out` is a safe slice; upstream's slice `out[0..layers]`
/// is mirrored and a shorter slice would panic at the same point.
pub fn tap_at(c: &Config, layers: usize, out: &mut [i32]) {
    let out = &mut out[..layers];
    out.fill(-1);
    for (i, &t) in c.taps.iter().enumerate() {
        if (t as usize) < layers {
            out[t as usize] = i as i32;
        }
    }
}

/// Bytes a rank's DSpark caches take: `layers * capacity * kv_heads * 128`
/// keys and the same values, bf16.
///
/// Upstream: `cuda_dspark.zig:94  Caches.bytes`.
///
/// Labelled adaptation: a free function replaces the `Caches` associated
/// function; the count is identical.
#[must_use]
pub fn caches_bytes(layers: usize, kv_heads: usize, capacity: usize) -> usize {
    layers * capacity * kv_heads * 128 * 2 * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_dspark.zig:326  test "fc cut: MiniMax-M3.1-Flash's 6144
    /// cuts at every admitted world; a cut off the 64-input group is refused"`.
    #[test]
    fn fc_cut_minimax_m3_1_flashs_6144_cuts_at_every_admitted_world_and_a_cut_off_the_64_input_group_is_refused()
     {
        for world in [1usize, 2, 3, 4, 5, 6, 8] {
            assert_eq!(5 * 6144 / world, fc_cut(6144, world).unwrap());
        }
        assert_eq!(Err(Error::UnexpectedMiniMaxTensor), fc_cut(6144, 7)); // not even
        assert_eq!(Err(Error::UnexpectedMiniMaxTensor), fc_cut(768, 8)); // 480 columns: 7.5 groups
        assert_eq!(Err(Error::UnexpectedMiniMaxTensor), fc_cut(6144, 0));
        assert_eq!(Err(Error::UnexpectedMiniMaxTensor), fc_cut(usize::MAX, 1));
    }

    /// Mirrors `cuda_dspark.zig:332  test "tap slots: the five tapped layers
    /// in order, -1 elsewhere"`.
    #[test]
    fn tap_slots_the_five_tapped_layers_in_order_minus_one_elsewhere() {
        let c = Config::default();
        let mut at = [0i32; 60];
        tap_at(&c, 60, &mut at);
        assert_eq!(0, at[3]);
        assert_eq!(4, at[59]);
        assert_eq!(-1, at[4]);
        assert_eq!(5 * 32896 * 2 * 128 * 2 * 2, caches_bytes(5, 2, 32896));
    }
}
