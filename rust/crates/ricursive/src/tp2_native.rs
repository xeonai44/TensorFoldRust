//! Host pieces of Ripple's two-rank native CUDA registry: constants, slot fit
//! in the memory room, drafter-bits admission and refusal wording.
//!
//! Port of the host half of `zig/src/families/ricursive/tp2_native.zig`
//! (`model_type`, `formats`, `default_context`, `max_segments`, `prompt_rows`,
//! `snap_lookahead`, `takes_drafter`, `explains_open`, `window_rows`, `ranks`,
//! `ranks_refusal`, `reasoning_optional`, `thinking_budget`, `Options`, `Room`,
//! `fit`, `drafterBits`, `explain`). The CUDA model load, plan link, follower
//! loop, prompt-cache snapshots and device walks need a driver and are not part
//! of this slice.

use crate::cuda_backend;

pub const MODEL_TYPE: &str = "ricursive";
pub const FORMATS: [&str; 1] = ["exl3"];
/// The publisher's served window (config.json allows 2M): one stream at 1M by
/// default.
pub const DEFAULT_CONTEXT: i64 = 1_048_576;
pub const MAX_SEGMENTS: u32 = 1;
/// A prompt step's rows: `tp2_lanes.prompt_rows` = `tp2_forward.max_rows`.
pub const PROMPT_ROWS: u32 = 128;
/// A kept state holds the caches through its position and nothing past it (the
/// drafter's context is not kept).
pub const SNAP_LOOKAHEAD: u32 = 0;
/// `--drafter`: the publisher's DFlash2 draft (BF16, cut over both ranks as the
/// target).
pub const TAKES_DRAFTER: bool = true;
/// `explain` words this family's open refusals too.
pub const EXPLAINS_OPEN: bool = true;
/// A request's verify reserve past its prompt and reply:
/// `tp2_lanes.round_rows` = `tp2_forward.tree_rows`.
pub const WINDOW_ROWS: u32 = 16;
/// The ranks this family serves at (`--tp 2`); the registry passes other
/// counts to another ricursive family.
pub const RANKS: u32 = 2;
pub const RANKS_REFUSAL: &str = "Ripple's CUDA path here runs on two GB10s: serve it with --tp 2 (rank 0 serves, rank 1 follows)";
/// The server's think block rules: Ripple opens ` thinking` itself or answers
/// bare, and its markers take no budget.
pub const REASONING_OPTIONAL: bool = true;
pub const THINKING_BUDGET: bool = false;
/// Streams one round holds at most (`tp2_forward.max_streams`).
pub const MAX_STREAMS: u32 = 16;

/// The server's memory-room hook.
///
/// Upstream: `tp2_native.zig:32  pub const Room`.
pub struct Room {
    pub ctx: *mut (),
    pub read: fn(*mut ()) -> Option<u64>,
}

/// The server's settings.
///
/// Upstream: `tp2_native.zig:33  pub const Options`.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub context: usize,
    pub drafts: bool,
    pub segments: usize,
    pub slide: bool,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub tp: u32,
    pub rank: u32,
    pub master: Option<String>,
    pub master_port: u16,
    pub drafter: Option<String>,
}

impl Options {
    #[must_use]
    pub fn new(context: usize, drafts: bool) -> Options {
        Options {
            context,
            drafts,
            segments: 1,
            slide: false,
            lanes: 1,
            lanes_fixed: false,
            tp: 1,
            rank: 0,
            master: None,
            master_port: 29551,
            drafter: None,
        }
    }
}

/// Why slot fit or drafter admission refuses (tp2_native.zig's names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeError {
    ParallelPastRound,
    ParallelPastMemory,
    NoStreamFits,
    DrafterBitsUnsupported,
}

impl NativeError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            NativeError::ParallelPastRound => "ParallelPastRound",
            NativeError::ParallelPastMemory => "ParallelPastMemory",
            NativeError::NoStreamFits => "NoStreamFits",
            NativeError::DrafterBitsUnsupported => "DrafterBitsUnsupported",
        }
    }
}

impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for NativeError {}

/// Slots to allocate in `room` (`per` bytes a slot past `fixed`): as asked,
/// else (not fixed) the most that fit.
///
/// Upstream: `tp2_native.zig:49  fn fit`.
///
/// # Errors
/// [`NativeError`] naming the refusal.
pub fn fit(
    room: u64,
    asked: u32,
    fixed: bool,
    per: u64,
    fixed_bytes: u64,
) -> Result<usize, NativeError> {
    if asked > MAX_STREAMS {
        return Err(NativeError::ParallelPastRound);
    }
    let mut n = asked.max(1) as usize;
    while fixed_bytes.saturating_add(n as u64 * per) > room {
        if fixed {
            return Err(NativeError::ParallelPastMemory);
        }
        if n == 1 {
            return Err(NativeError::NoStreamFits);
        }
        n -= 1;
    }
    Ok(n)
}

/// `--drafter-bits`: the drafter runs its BF16 weights as published, so 0
/// (bf16) only; 4 is refused by name.
///
/// Upstream: `tp2_native.zig:122  fn drafterBits`.
///
/// # Errors
/// [`NativeError::DrafterBitsUnsupported`] for any nonzero bit count.
pub fn drafter_bits(bits: u8) -> Result<(), NativeError> {
    if bits != 0 {
        return Err(NativeError::DrafterBitsUnsupported);
    }
    Ok(())
}

/// A request or load this engine refuses, in words; None leaves it to the
/// server.
///
/// Upstream: `tp2_native.zig:184  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<&'static str> {
    match err {
        "PastContext" => Some("the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"),
        "NoFreeSlot" => Some("every stream's caches are in use: retry once another request ends"),
        "NoDraftHead" => Some("Ripple on CUDA drafts with --drafter (the DFlash2 draft) or the prompt's own text only"),
        "StructuresUnsupported" => Some("structured output is not built for Ripple on CUDA yet"),
        "CapturedKernels" => Some("Ripple runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS"),
        "RicursiveRequiresSm121" => Some("Ripple's two-rank CUDA path runs on GB10 (sm_121) only so far, and this GPU is another"),
        "RicursiveNeedsTwoRanks" => Some("Ripple's two-rank CUDA path serves at --tp 2 only (rank 0 serves, rank 1 follows)"),
        "RicursiveRankPastWorld" => Some("--rank: Ripple's two ranks are 0 (serves) and 1 (follows)"),
        "NoCommId" => Some("Ripple's two ranks meet over NCCL: set NCCL_COMM_ID to rank 0's address:port on both hosts"),
        "ParallelPastRound" => Some("--parallel: Ripple on CUDA holds at most 16 streams"),
        "ParallelPastMemory" => Some("--parallel: the CUDA memory budget fits fewer Ripple streams than asked at this --context: lower --parallel or --context, or adjust TENSORFOLD_MEMORY_RESERVE_GIB"),
        "NoStreamFits" => Some("the CUDA memory budget fits no Ripple stream after the weights: lower --context, or adjust TENSORFOLD_MEMORY_RESERVE_GIB"),
        "UnmeasuredRicursiveBitrate" => Some("Ripple's two-rank CUDA path serves one measured ExLlamaV3 pack, 5.0 bits a weight with an 8-bit head (ajensenwaud/Ripple-65B-Preview-exl3-5.0bpw): this pack is another"),
        "UnsupportedRicursivePrecision" => Some("Ripple's two-rank CUDA path serves an ExLlamaV3 pack that keeps the release's bf16 values: this checkpoint is another"),
        "DrafterBitsUnsupported" => Some("--drafter-bits: Ripple's DFlash2 drafter runs its BF16 weights as published: serve it with --drafter-bits 0"),
        "RicursiveRanksDisagree" => Some("Ripple's ranks serve different slots or contexts: start both ranks with the same --parallel and --context"),
        _ => None,
    }
}

/// A prompt is physically accepted where it fits the window rows.
#[must_use]
pub fn prompt_rows() -> u32 {
    PROMPT_ROWS
}

/// The widest round a stream verifies.
#[must_use]
pub fn round_rows() -> u32 {
    WINDOW_ROWS
}

/// A verify reserve past a reply in the context pricing (re-exported from the
/// CUDA backend's facts).
#[must_use]
pub fn reserve() -> usize {
    cuda_backend::RESERVE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2_native.zig:215  test "the slots allocated at open fit the room: auto takes what fits, a fixed count refuses"`.
    #[test]
    fn the_slots_allocated_at_open_fit_the_room_auto_takes_what_fits_a_fixed_count_refuses() {
        let g: u64 = 1 << 30;
        assert_eq!(fit(10 * g, 4, false, 4 * g, g), Ok(2));
        assert_eq!(
            fit(10 * g, 4, true, 4 * g, g),
            Err(NativeError::ParallelPastMemory)
        );
        assert_eq!(fit(g, 1, false, 4 * g, g), Err(NativeError::NoStreamFits));
        assert_eq!(
            fit(1000 * g, 17, false, g, 0),
            Err(NativeError::ParallelPastRound)
        );
        assert!(explain("PastContext").is_some() && explain("OutOfMemory").is_none());
    }

    /// Upstream: `tp2_native.zig:224  test "--drafter-bits: 0 (bf16, as published) is served, 4 refused by name"`.
    #[test]
    fn drafter_bits_0_bf16_as_published_is_served_4_refused_by_name() {
        drafter_bits(0).unwrap();
        assert_eq!(
            drafter_bits(4),
            Err(NativeError::DrafterBitsUnsupported)
        );
        assert!(explain("DrafterBitsUnsupported").is_some());
    }

    /// Port-added: native registry constants and every refusal name are worded.
    #[test]
    fn port_added_registry_constants_and_refusal_words() {
        assert_eq!(MODEL_TYPE, "ricursive");
        assert_eq!(FORMATS, ["exl3"]);
        assert_eq!(DEFAULT_CONTEXT, 1_048_576);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(prompt_rows(), 128);
        assert_eq!(round_rows(), 16);
        assert_eq!(SNAP_LOOKAHEAD, 0);
        const { assert!(TAKES_DRAFTER && EXPLAINS_OPEN) };
        assert_eq!(RANKS, 2);
        assert!(RANKS_REFUSAL.contains("--tp 2"));
        const { assert!(REASONING_OPTIONAL && !THINKING_BUDGET) };
        assert_eq!(reserve(), 16);
        let o = Options::new(4096, true);
        assert_eq!(o.context, 4096);
        assert_eq!(o.lanes, 1);
        assert_eq!(o.master_port, 29551);
        for name in [
            "PastContext",
            "NoFreeSlot",
            "NoDraftHead",
            "StructuresUnsupported",
            "CapturedKernels",
            "RicursiveRequiresSm121",
            "RicursiveNeedsTwoRanks",
            "RicursiveRankPastWorld",
            "NoCommId",
            "ParallelPastRound",
            "ParallelPastMemory",
            "NoStreamFits",
            "UnmeasuredRicursiveBitrate",
            "UnsupportedRicursivePrecision",
            "DrafterBitsUnsupported",
            "RicursiveRanksDisagree",
        ] {
            assert!(explain(name).is_some(), "missing {name}");
        }
    }
}
