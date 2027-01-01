//! MiniMax-M3.1-Flash's native CUDA family metadata and host admission checks.
//!
//! Port of the host half of `zig/src/families/minimax_m3/cuda_native.zig`
//! (369 lines): the family root constants, rank placement, `admit` (GB10
//! sm_121 at two TP ranks), `capacity`, refusal texts, ROCE cap parsing, peer
//! room selection, the weight-share arithmetic and the tower scratch constant.
//! Driver/NCCL/rendezvous/engine setup (`open`, `openRank`, `Tool.place`'s
//! environment reader, `snap_*`, `Loaded`) needs CUDA devices and stays a gap.

use crate::config::{Config, MAX_LAYERS};
use crate::cuda_shard::{ShardError, Share};

/// `config.json`'s name in the release and its published packs.
///
/// Upstream: `cuda_native.zig:16  pub const model_type`.
pub const MODEL_TYPE: &str = "minimax_m3_vl";
/// Upstream: `cuda_native.zig:17  pub const formats`.
pub const FORMATS: &[&str] = &["exl3"];
/// Upstream: `cuda_native.zig:18  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = 32768;
/// Upstream: `cuda_native.zig:19  pub const max_segments`.
pub const MAX_SEGMENTS: u32 = 1;
/// Upstream: `cuda_native.zig:20  pub const prompt_rows` (`cuda_engine.zig:15`
/// -> `cuda_state.zig:13`).
pub const PROMPT_ROWS: u32 = 2048;
/// Kept prompt states are taken where a prompt chunk starts.
///
/// Upstream: `cuda_native.zig:22  pub const snap_grid`.
pub const SNAP_GRID: u32 = PROMPT_ROWS;
/// Upstream: `cuda_native.zig:23  pub const explains_open`.
pub const EXPLAINS_OPEN: bool = true;
/// A request's images 4096 tokens in all unless `--vision-image-tokens` says
/// otherwise.
///
/// Upstream: `cuda_native.zig:41  pub const default_image_tokens`.
pub const DEFAULT_IMAGE_TOKENS: u32 = 4096;
/// Rows a decode window takes at most (`cuda_state.zig:9` via
/// `cuda_engine.zig:16`).
///
/// Upstream: `cuda_native.zig:141  pub const window_rows`.
pub const WINDOW_ROWS: u32 = 16;

/// The vision tower's scratch bytes at 2,304 patches: `px32`; `x`, `xn`, `o`;
/// `qkv`; `mid`; `p1`, `p2`; `acc`; `cs`, `sn`.
///
/// Upstream: `cuda_vision.zig:160  pub const scratch_bytes`.
pub const TOWER_SCRATCH_BYTES: u64 = {
    let max_patches: u64 = 576 * 2 * 2;
    let patch_width: u64 = 3 * 2 * 14 * 14;
    let width: u64 = 1280;
    let mlp_inter: u64 = 5120;
    let hidden: u64 = 6144;
    max_patches
        * (patch_width * 4
            + 3 * width * 2
            + 3 * width * 2
            + mlp_inter * 2
            + 2 * hidden * 2
            + hidden * 4
            + 2 * 39 * 4)
};

/// The family's host-visible refusals (the names `explain` answers).
///
/// Upstream: `cuda_native.zig:329  pub fn explain` (its switch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeError {
    NoRank,
    NoCommId,
    RendezvousDisagree,
    MasterTooLong,
    MiniMaxM3RequiresSm121,
    MiniMaxM3RequiresTwoRanks,
    NotExl3,
    UnsupportedExl3,
    UnexpectedMiniMaxTensor,
    NoVision,
    BadRoceCap,
}

impl NativeError {
    /// The error's upstream name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            NativeError::NoRank => "NoRank",
            NativeError::NoCommId => "NoCommId",
            NativeError::RendezvousDisagree => "RendezvousDisagree",
            NativeError::MasterTooLong => "MasterTooLong",
            NativeError::MiniMaxM3RequiresSm121 => "MiniMaxM3RequiresSm121",
            NativeError::MiniMaxM3RequiresTwoRanks => "MiniMaxM3RequiresTwoRanks",
            NativeError::NotExl3 => "NotExl3",
            NativeError::UnsupportedExl3 => "UnsupportedExl3",
            NativeError::UnexpectedMiniMaxTensor => "UnexpectedMiniMaxTensor",
            NativeError::NoVision => "NoVision",
            NativeError::BadRoceCap => "BadRoceCap",
        }
    }
}

impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for NativeError {}

/// This rank's place: `rank` of `world`.
///
/// Upstream: `cuda_native.zig:65  pub const Place`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub rank: usize,
    pub world: usize,
}

/// The smallest room among the other ranks and whose it is.
///
/// Upstream: `cuda_native.zig:43  pub const Peer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peer {
    pub bytes: u64,
    pub rank: usize,
}

/// The place check: a positive world and a rank inside it.
///
/// Upstream: `cuda_native.zig:72  fn checked`.
///
/// # Errors
/// [`NativeError::NoRank`] when `p.world < 1` or `p.rank >= p.world`.
pub fn checked(p: Place) -> Result<Place, NativeError> {
    if p.world < 1 || p.rank >= p.world {
        return Err(NativeError::NoRank);
    }
    Ok(p)
}

/// This rank's place as the launch resolved it (`rank` of `world`).
///
/// Upstream: `cuda_native.zig:68  pub fn place`.
///
/// # Errors
/// [`NativeError::NoRank`] when the rank is outside the world.
pub fn place(rank: u32, world: u32) -> Result<Place, NativeError> {
    checked(Place {
        rank: rank as usize,
        world: world as usize,
    })
}

/// The dump tool's place from `TF_MINIMAX_RANK`/`TF_MINIMAX_WORLD` values:
/// both, or neither for one rank.
///
/// Upstream: `cuda_native.zig:78  pub fn toolPlace` (its environment read is
/// split out as explicit values).
///
/// # Errors
/// [`NativeError::NoRank`] when only one variable is present, a value does not
/// fit `usize`, or the place is outside its world.
pub fn tool_place(rank: Option<u64>, world: Option<u64>) -> Result<Place, NativeError> {
    if rank.is_none() && world.is_none() {
        return Ok(Place { rank: 0, world: 1 });
    }
    let (Some(rank), Some(world)) = (rank, world) else {
        return Err(NativeError::NoRank);
    };
    let rank = usize::try_from(rank).map_err(|_| NativeError::NoRank)?;
    let world = usize::try_from(world).map_err(|_| NativeError::NoRank)?;
    checked(Place { rank, world })
}

/// MiniMax-M3.1-Flash on CUDA is served only on GB10 (sm_121), at two TP ranks.
///
/// Upstream: `cuda_native.zig:95  pub fn admit`.
///
/// # Errors
/// [`NativeError::MiniMaxM3RequiresSm121`] or
/// [`NativeError::MiniMaxM3RequiresTwoRanks`].
pub fn admit(sm: u32, world: usize) -> Result<(), NativeError> {
    if sm != 121 {
        return Err(NativeError::MiniMaxM3RequiresSm121);
    }
    if world != 2 {
        return Err(NativeError::MiniMaxM3RequiresTwoRanks);
    }
    Ok(())
}

/// Slots for `context` plus a verify window, whole 128-slot index blocks.
///
/// Upstream: `cuda_native.zig:137  pub fn capacity`. Labelled adaptation: the
/// alignment saturates on `usize` overflow instead of wrapping.
#[must_use]
pub fn capacity(context: usize) -> usize {
    let x = context.saturating_add(WINDOW_ROWS as usize);
    let rem = x % 128;
    if rem == 0 {
        x
    } else {
        x.saturating_add(128 - rem)
    }
}

/// The tower's bytes on this rank: the last rank holds it, sized from its
/// tensors; every rank's staging is small. An invalid place counts no tower.
///
/// Upstream: `cuda_native.zig:60  pub fn visionBytes` (the checkpoint walk is
/// the caller's `tower_bytes`).
///
/// # Errors
/// Propagates `tower_bytes`'s error on the last rank.
pub fn vision_bytes<E>(
    rank: u32,
    world: u32,
    tower_bytes: impl FnOnce() -> Result<u64, E>,
) -> Result<u64, E> {
    let Ok(p) = checked(Place {
        rank: rank as usize,
        world: world as usize,
    }) else {
        return Ok(0);
    };
    if p.rank + 1 == p.world {
        tower_bytes()
    } else {
        Ok(0)
    }
}

/// Bytes this rank's weights take: its share of the split axes; the
/// embeddings, the routers and `dspark/` counted whole. An invalid place or
/// share counts `total`.
///
/// Upstream: `cuda_native.zig:124  pub fn weightShare` (the config and
/// dspark-folder reads are the caller's inputs).
#[must_use]
pub fn weight_share(
    total: u64,
    c: &Config,
    share: Result<Share, ShardError>,
    draft_bytes: u64,
) -> u64 {
    let Ok(share) = share else {
        return total;
    };
    let f = share.part(c);
    let layers = (c.layers as usize).min(MAX_LAYERS);
    let moe = c.layer[..layers].iter().filter(|l| l.moe).count() as u64;
    let hidden = u128::from(c.hidden);
    let experts = u128::from(c.experts);
    let vocab = u128::from(c.vocab);
    let whole = vocab * hidden * 2
        + u128::from(moe) * (experts * hidden + experts) * 4
        + u128::from(draft_bytes);
    let total = u128::from(total);
    if total < whole {
        return u64::try_from(total).unwrap_or(u64::MAX);
    }
    let scaled = (total - whole) * u128::from(f[0]) / u128::from(f[1].max(1)) + whole;
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

/// `TF_ROCE_MAX_KB` in KiB (default 4 MiB): a rank's largest gather by ROCE
/// writes.
///
/// Upstream: `cuda_native.zig:309  fn roceBytes`.
///
/// # Errors
/// [`NativeError::BadRoceCap`] when the text is not a non-zero `usize` or
/// exceeds `u32::MAX / 1024` KiB.
pub fn roce_bytes(text: Option<&str>) -> Result<usize, NativeError> {
    let Some(text) = text else {
        return Ok(4096 << 10);
    };
    let n = text.parse::<usize>().map_err(|_| NativeError::BadRoceCap)?;
    if n == 0 || n > (u32::MAX as usize) / 1024 {
        return Err(NativeError::BadRoceCap);
    }
    n.checked_mul(1024).ok_or(NativeError::BadRoceCap)
}

/// The smallest room among the other ranks (rank order, the first on a tie).
///
/// Upstream: `cuda_native.zig:219`-`:235` (`all[1..]`).
#[must_use]
pub fn peer_room(all: &[u64]) -> Option<Peer> {
    let mut peer: Option<Peer> = None;
    for (q, &r) in all.iter().enumerate().skip(1) {
        if peer.is_none_or(|p| r < p.bytes) {
            peer = Some(Peer { bytes: r, rank: q });
        }
    }
    peer
}

/// The server's words for this family's refusals.
///
/// Upstream: `cuda_native.zig:329  pub fn explain`.
#[must_use]
pub fn explain(err: NativeError) -> Option<&'static str> {
    Some(match err {
        NativeError::NoRank => {
            "MiniMax-M3.1-Flash runs at TP over two hosts: launch both with --tp 2 and --rank 0 or 1"
        }
        NativeError::NoCommId => {
            "MiniMax-M3.1-Flash's ranks meet over NCCL: give --master (rank 0's address) or set NCCL_COMM_ID to rank 0's address:port on both hosts"
        }
        NativeError::RendezvousDisagree => {
            "NCCL_COMM_ID differs from --master:--master-port: give one of them, or equal values"
        }
        NativeError::MasterTooLong => {
            "--master: too long for NCCL's root address (host:port in 320 bytes); give rank 0's address"
        }
        NativeError::MiniMaxM3RequiresSm121 => {
            "MiniMax-M3.1-Flash on CUDA is served on GB10 (sm_121) only so far, and this GPU is another"
        }
        NativeError::MiniMaxM3RequiresTwoRanks => {
            "MiniMax-M3.1-Flash on CUDA is served at two TP ranks only so far: launch both hosts with --tp 2"
        }
        NativeError::NotExl3 => {
            "MiniMax-M3.1-Flash on CUDA serves a published EXL3 pack (quantization_config quant_method \"exl3\"), e.g. Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw"
        }
        NativeError::UnsupportedExl3 => {
            "this EXL3 pack is not one the CUDA kernels read: exllamav3 1.x on the mul1 codebook, every projection at a width the dense kernels build"
        }
        NativeError::UnexpectedMiniMaxTensor => {
            "a tensor is not stored as MiniMax-M3.1-Flash's EXL3 packs store it (the log names it)"
        }
        NativeError::NoVision => {
            "images need --vision on every rank (the last rank runs the tower)"
        }
        NativeError::BadRoceCap => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_native.zig:345`: refusals explain themselves; a capacity
    /// holds the window plus a verify window in whole blocks.
    #[test]
    fn refusals_explain_themselves_and_capacity_holds_the_window_in_whole_blocks() {
        assert!(explain(NativeError::MiniMaxM3RequiresSm121).is_some());
        assert!(explain(NativeError::MiniMaxM3RequiresTwoRanks).is_some());
        assert!(explain(NativeError::NotExl3).is_some());
        assert_eq!(capacity(32768), 32768 + 128);
        assert_eq!(capacity(0), 128);
        assert_eq!(capacity(128), 256);
    }

    /// Mirrors `cuda_native.zig:352`: MiniMax-M3.1-Flash is admitted on GB10
    /// (sm_121) at two TP ranks only.
    #[test]
    fn minimax_m3_is_admitted_on_gb10_sm_121_at_two_tp_ranks_only() {
        assert_eq!(admit(121, 2), Ok(()));
        assert_eq!(admit(120, 2), Err(NativeError::MiniMaxM3RequiresSm121));
        assert_eq!(admit(90, 2), Err(NativeError::MiniMaxM3RequiresSm121));
        assert_eq!(admit(121, 1), Err(NativeError::MiniMaxM3RequiresTwoRanks));
        assert_eq!(admit(121, 4), Err(NativeError::MiniMaxM3RequiresTwoRanks));
    }

    /// Mirrors `cuda_native.zig:360`: the tower's scratch is load's buffers at
    /// the largest image.
    #[test]
    fn the_towers_scratch_is_loads_buffers_at_the_largest_image() {
        assert_eq!(TOWER_SCRATCH_BYTES, 183_785_472);
    }

    /// Mirrors `cuda_native.zig:365`: MiniMax's place is the launch's; the
    /// tower counts only on the last rank.
    #[test]
    fn minimaxs_place_is_the_launchs_and_the_tower_counts_only_on_the_last_rank() {
        assert_eq!(place(1, 2), Ok(Place { rank: 1, world: 2 }));
        assert_eq!(place(2, 2), Err(NativeError::NoRank));
        assert_eq!(vision_bytes(0, 2, || Ok::<u64, NativeError>(999)), Ok(0));
        assert_eq!(
            vision_bytes(1, 2, || Ok::<u64, NativeError>(TOWER_SCRATCH_BYTES)),
            Ok(TOWER_SCRATCH_BYTES)
        );
        assert_eq!(vision_bytes(0, 0, || Ok::<u64, NativeError>(1)), Ok(0));
    }

    /// Port-added: the root constants, tool place, ROCE cap, peer room and
    /// weight-share arithmetic follow `cuda_native.zig:15`-`:141` and `:219`-`:314`.
    #[test]
    fn port_added_root_metadata_roce_peer_and_weight_share_arithmetic() {
        assert_eq!(MODEL_TYPE, "minimax_m3_vl");
        assert_eq!(FORMATS, &["exl3"]);
        assert_eq!(DEFAULT_CONTEXT, 32768);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(PROMPT_ROWS, 2048);
        assert_eq!(SNAP_GRID, PROMPT_ROWS);
        const { assert!(EXPLAINS_OPEN) };
        assert_eq!(DEFAULT_IMAGE_TOKENS, 4096);
        assert_eq!(tool_place(None, None), Ok(Place { rank: 0, world: 1 }));
        assert_eq!(
            tool_place(Some(1), Some(2)),
            Ok(Place { rank: 1, world: 2 })
        );
        assert_eq!(tool_place(Some(1), None), Err(NativeError::NoRank));
        assert_eq!(tool_place(None, Some(2)), Err(NativeError::NoRank));
        assert_eq!(tool_place(Some(2), Some(2)), Err(NativeError::NoRank));
        assert_eq!(roce_bytes(None), Ok(4_194_304));
        assert_eq!(roce_bytes(Some("1024")), Ok(1_048_576));
        assert_eq!(roce_bytes(Some("0")), Err(NativeError::BadRoceCap));
        assert_eq!(roce_bytes(Some("x")), Err(NativeError::BadRoceCap));
        assert_eq!(roce_bytes(Some("4194305")), Err(NativeError::BadRoceCap));
        assert_eq!(peer_room(&[100, 50, 70]), Some(Peer { bytes: 50, rank: 1 }));
        assert_eq!(peer_room(&[100, 70, 70]), Some(Peer { bytes: 70, rank: 1 }));
        assert_eq!(peer_room(&[100]), None);
        let mut c = Config {
            layers: 2,
            ..Config::default()
        };
        c.layer[0].moe = false;
        c.layer[1].moe = true;
        let share = Share::of(&c, 0, 2).expect("the release splits in two");
        let whole = 200_064u64 * 6144 * 2 + (128 * 6144 + 128) * 4 + 100;
        assert_eq!(weight_share(whole - 1, &c, Ok(share), 100), whole - 1);
        let total = whole + 10_000_000u64;
        let f = share.part(&c);
        let expected = ((u128::from(total - whole) * u128::from(f[0]) / u128::from(f[1]))
            + u128::from(whole)) as u64;
        assert_eq!(weight_share(total, &c, Ok(share), 100), expected);
        assert_eq!(
            weight_share(total, &c, Err(ShardError::BadRank), 100),
            total
        );
    }
}
