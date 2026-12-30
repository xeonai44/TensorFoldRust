//! Gemma 4 on CUDA: the bounded host-side rules of the native registry and
//! the open refusals in words.
//!
//! Port of the host logic of `zig/src/families/gemma4/cuda_native.zig` (371
//! lines): the prompt/round/max-window constants (`:17-21`), `fit`
//! (`:77`), `pagesOn` (`:102`), `visionBytes` (`:109`), `drafterBytes`
//! (`:115`), `positions` (`:133`), `gib` (`:170`), `fitFirst` (`:179`) and
//! `explain` (`:234`), with its three inline walks (`:301`, `:345`, `:361`)
//! mirrored. The `Family` registry, device `open`, kernels, streams, graphs
//! and drafter runtime stay device-bound gaps.

use std::path::Path;

use tensorfold_core::profile::{self, Switch};

use crate::config;
use crate::cuda_dflash;
use crate::image;
use crate::vision;
use crate::vision_unified;

/// Rows a prompt chunk takes (`cuda_forward.zig:16  prompt_rows`).
pub const PROMPT_ROWS: usize = 512;
/// Rows a decode forward takes over every stream's window
/// (`cuda_forward.zig:17  round_rows`).
pub const ROUND_ROWS: usize = 128;
/// The widest window a stream verifies (`cuda_backend.zig:21  max_window`).
pub const MAX_WINDOW: u32 = 16;
/// The two model types the native registry serves
/// (`cuda_native.zig:17  Family`).
pub const MODEL_TYPES: [&str; 2] = ["gemma4_unified", "gemma4"];
/// `explains_open` (`cuda_native.zig:34`).
pub const EXPLAINS_OPEN: bool = true;

/// Why a stream count was refused (`cuda_native.zig:77  fit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitError {
    ParallelPastRound,
    ParallelPastMemory,
    NoStreamFits,
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FitError::ParallelPastRound => "ParallelPastRound",
            FitError::ParallelPastMemory => "ParallelPastMemory",
            FitError::NoStreamFits => "NoStreamFits",
        })
    }
}

impl std::error::Error for FitError {}

/// Streams to allocate in `room`: as asked, else (auto) the most that fit; a
/// fixed count past them or a round refuses (`cuda_native.zig:77  fn fit`).
///
/// Labelled adaptation: `plan` is a closure returning the byte count rather
/// than Zig's generic `plan.bytes(n) !u64`; the host rule itself is exact.
///
/// # Errors
/// [`FitError::ParallelPastRound`] for a fixed count over 128,
/// [`FitError::ParallelPastMemory`] when a fixed count exceeds the room, or
/// [`FitError::NoStreamFits`] when even one stream does not fit.
pub fn fit(
    room: u64,
    asked: u32,
    fixed: bool,
    bytes: impl Fn(usize) -> u64,
) -> Result<usize, FitError> {
    if fixed && asked as usize > ROUND_ROWS {
        return Err(FitError::ParallelPastRound);
    }
    let mut n = (asked as usize).clamp(1, ROUND_ROWS);
    while bytes(n) > room {
        if fixed {
            return Err(FitError::ParallelPastMemory);
        }
        if n == 1 {
            return Err(FitError::NoStreamFits);
        }
        n -= 1;
    }
    Ok(n)
}

/// `fitFirst`: one stream or refusal (`cuda_native.zig:179`).
///
/// # Errors
/// [`FitError::NoStreamFits`] when one stream does not fit.
pub fn fit_first(room: u64, bytes: impl Fn(usize) -> u64) -> Result<usize, FitError> {
    if bytes(1) > room {
        return Err(FitError::NoStreamFits);
    }
    Ok(1)
}

/// Global caches in pool pages: asked, no drafter (its paged verify trails
/// main), `TENSORFOLD_GEMMA4_KV_PAGES` not 0 (`cuda_native.zig:102  pagesOn`).
#[must_use]
pub fn pages_on(kv_pages: bool, drafts: bool, has_drafter: bool) -> bool {
    let off = profile::get(Switch::TensorfoldGemma4KvPages).as_deref() == Some("0");
    pages_on_with(kv_pages, drafts, has_drafter, off)
}

/// The rule with the profile's `off` bit supplied (`cuda_native.zig:102`).
#[must_use]
pub fn pages_on_with(kv_pages: bool, drafts: bool, has_drafter: bool, profile_off: bool) -> bool {
    kv_pages && !(drafts && has_drafter) && !profile_off
}

/// Positions a stream's caches hold: whole 1,024s (`cuda_native.zig:133
/// fn positions`). Labelled equivalent: `div_ceil` cannot overflow.
#[must_use]
pub fn positions(context: usize) -> usize {
    context.div_ceil(1024) * 1024
}

/// The 31B image tower's workspace bytes (`cuda_tower.zig:64
/// workspaceBytes`).
#[must_use]
pub fn tower_workspace_bytes() -> u64 {
    let p = u64::from(image::MAX_BUDGET) * u64::from(image::POOL) * u64::from(image::POOL);
    let n = u64::from(image::MAX_BUDGET);
    let w = vision::WIDTH as u64;
    let inter = vision::MLP_INTER as u64;
    let d = vision::HEAD_DIM as u64;
    let patch_width = 3 * u64::from(image::PATCH) * u64::from(image::PATCH);
    p * patch_width * 2
        + 11 * p * w * 2
        + 3 * p * inter * 2
        + 2 * p * 4
        + 2 * p * d * 2
        + 2 * n * w * 2
        + p * w * 4
}

/// The 12B embedder's workspace bytes (`cuda_vision.zig:82
/// workspaceBytes`).
#[must_use]
pub fn embedder_workspace_bytes() -> u64 {
    let t = u64::from(image::MAX_BUDGET);
    let merged = u64::from(image::MERGED_WIDTH);
    let width = vision_unified::WIDTH as u64;
    2 * t * merged * 2 + 6 * t * width * 2 + t * width * 4 + 2 * t * 4
}

/// The device bytes of the image path's workspace (the 31B's tower or the
/// 12B's embedder), 0 without `--vision` (`cuda_native.zig:109  visionBytes`).
#[must_use]
pub fn vision_bytes(vision: bool, tower: bool) -> u64 {
    if !vision {
        return 0;
    }
    if tower {
        tower_workspace_bytes()
    } else {
        embedder_workspace_bytes()
    }
}

/// The drafter's weights on the device: the checkpoint's files, a DFlash
/// drafter's bf16 linears made 4-bit (5/16) (`cuda_native.zig:115
/// drafterBytes`).
///
/// # Errors
/// The directory's read or the DFlash config probe's error.
pub fn drafter_bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total: u64 = 0;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.ends_with(".safetensors") {
            total += entry.metadata()?.len();
        }
    }
    if cuda_dflash::is_dflash(dir).unwrap_or(false) {
        Ok(total / 16 * 5)
    } else {
        Ok(total)
    }
}

/// Bytes in GiB (`cuda_native.zig:170  fn gib`).
#[must_use]
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The open refusals Gemma 4 on CUDA words itself (`cuda_native.zig:234
/// pub fn explain`); `None` leaves the rest to the server.
///
/// Labelled adaptation: takes Zig's error name string, matching the port's
/// other `explain` functions.
#[must_use]
pub fn explain(err: &str) -> Option<&'static str> {
    Some(match err {
        "SharedCacheOwnersNotServed" => {
            "TF_KV_SHARE: Gemma shared-layer cache owners are not served by this page adapter; unset TF_KV_SHARE"
        }
        "SharedDFlashNotServed" => {
            "TF_KV_SHARE: Gemma keeps the MTP assistant's state, but DFlash needs its own context snapshots; unset TF_KV_SHARE with a DFlash drafter"
        }
        "BadKvShare" => {
            "TF_KV_SHARE takes a nonnegative count of kept prompt states (0 or unset: copies)"
        }
        "PastContext" => {
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"
        }
        "NoFreeSlot" => {
            "every stream's caches are in use: retry once another request ends"
        }
        "NoDraftHead" => {
            "Gemma 4 on CUDA drafts with an assistant loaded by --drafter, or from the prompt's own text"
        }
        "GemmaDrafterNotServed" => {
            "--drafter: Gemma 4 on CUDA loads the target's MTP assistant (gemma4_unified_assistant for the 12B, gemma4_assistant for the 31B) or a DFlash drafter (DFlashDraftModel)"
        }
        "DraftForAnotherTarget" => {
            "--drafter: this DFlash drafter was trained for another target (its width or tapped layers do not fit)"
        }
        "NotDFlashV1" | "UnsupportedDraftMask" | "UnsupportedDraftShape" => {
            "--drafter: this DFlash drafter's layout is not the stock one this engine serves"
        }
        "AssistantForAnotherTarget" => {
            "--drafter: this assistant was trained for another Gemma 4 target (its backbone width or key heads differ)"
        }
        "UnsupportedAssistantGeometry"
        | "UnsupportedAssistantType"
        | "UnsupportedAssistantRotary"
        | "UnsupportedAssistantQuantization"
        | "AssistantOrderedEmbeddingsNotServed" => {
            "--drafter: this Gemma 4 assistant's layout is not the stock one this engine serves"
        }
        "DrafterBitsUnsupported" => {
            "--drafter-bits: the Gemma 4 assistant runs at 4 bits on CUDA"
        }
        "NoGemmaVision" => {
            "--vision: this Gemma 4 checkpoint has no image embedder (vision_embedder. and embed_vision. tensors)"
        }
        "GemmaVisionDenseQuantized" => {
            "--vision: this checkpoint's patch_dense is quantized, and the embedder reads it as bf16 (as the reference does): use a conversion that keeps it bf16"
        }
        "GemmaServedWithoutVision" => {
            "this request has images, and the server was started without --vision"
        }
        "StructuresUnsupported" => {
            "structured output is not built for Gemma 4 on CUDA yet"
        }
        "NonFiniteLogits" => {
            "the model's logits went non-finite at this row: the request is stopped rather than answered from them"
        }
        "CapturedKernels" => {
            "Gemma 4 runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS"
        }
        "ParallelPastRound" => {
            "--parallel: Gemma 4 on CUDA holds at most 128 streams (a round's rows): serve --parallel 128 or fewer, or auto"
        }
        "ParallelPastMemory" => {
            "--parallel: the CUDA memory budget fits fewer Gemma 4 streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        "DrafterPastMemory" => {
            "--drafter: the CUDA memory budget leaves less room than the drafter's weights need after the streams: lower --parallel or --context, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        "BadChunkSolo" => {
            "TF_GEMMA4_CHUNK_SOLO: a solo prompt pass's rows, a multiple of 512 up to 4096"
        }
        "NoStreamFits" => {
            "the CUDA memory budget fits no Gemma 4 stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        _ => return None,
    })
}

/// The family's geometry name (`cuda_native.zig:17  Family`): the two
/// admitted model types.
#[must_use]
pub fn is_model_type(name: &str) -> bool {
    MODEL_TYPES.contains(&name)
}

/// The config constants the native registry's `Family` pins
/// (`cuda_native.zig:19  formats`, `:20  default_context`, `:30
/// default_image_tokens`).
pub const FORMATS: [&str; 6] = [
    "mlx-q2g64",
    "mlx-q3g64",
    "mlx-q4g64",
    "mlx-q5g64",
    "mlx-q6g64",
    "mlx-q8g64",
];
pub const DEFAULT_CONTEXT: i64 = 32768;
pub const DEFAULT_IMAGE_TOKENS: u32 = 280;
/// `config::VOCAB` is the shared vocabulary.
pub const VOCAB: usize = config::VOCAB;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_native.zig:301  test "every refusal of its own is
    /// worded, the rest left to the server"`.
    #[test]
    fn every_refusal_of_its_own_is_worded_the_rest_left_to_the_server() {
        for e in [
            "PastContext",
            "NoFreeSlot",
            "NoDraftHead",
            "StructuresUnsupported",
            "NonFiniteLogits",
            "CapturedKernels",
            "ParallelPastRound",
            "ParallelPastMemory",
            "NoStreamFits",
            "DrafterPastMemory",
            "GemmaDrafterNotServed",
            "AssistantForAnotherTarget",
            "DrafterBitsUnsupported",
            "NoGemmaVision",
            "GemmaVisionDenseQuantized",
        ] {
            assert!(explain(e).is_some(), "{e}");
        }
        assert_eq!(None, explain("OutOfMemory"));
        assert!(is_model_type("gemma4_unified"));
        assert!(is_model_type("gemma4"));
        assert!(!is_model_type("gemma4_other"));
        assert_eq!("gemma4_unified", MODEL_TYPES[0]);
    }

    /// Mirrors `cuda_native.zig:345  test "the streams allocated at open fit
    /// the room the weights leave: auto takes what fits, a fixed count
    /// refuses"`.
    #[test]
    fn the_streams_allocated_at_open_fit_the_room_the_weights_leave() {
        let g: u64 = 1 << 30;
        let one = |n: usize| n as u64 * g;
        assert_eq!(Ok(2), fit(2 * g, 8, false, one));
        assert_eq!(
            Err(FitError::ParallelPastMemory),
            fit(2 * g, 8, true, one)
        );
        assert_eq!(Err(FitError::NoStreamFits), fit(g - 1, 8, false, one));
        assert_eq!(
            Err(FitError::ParallelPastRound),
            fit(1024 * g, ROUND_ROWS as u32 + 1, true, one)
        );
    }

    /// Mirrors `cuda_native.zig:361  test "admission counts the vision
    /// workspace: more bytes per open, fewer streams under a tight room"`.
    #[test]
    fn admission_counts_the_vision_workspace() {
        let g: u64 = 1 << 30;
        assert_eq!(0, vision_bytes(false, true));
        assert!(vision_bytes(true, true) > 0 && vision_bytes(true, false) > 0);
        assert!(vision_bytes(true, true) > vision_bytes(true, false));
        let plain = |n: usize| n as u64 * g + vision_bytes(false, true);
        let with = |n: usize| n as u64 * g + vision_bytes(true, true);
        assert!(with(2) > plain(2));
        let room = 4 * g + vision_bytes(true, true) / 2;
        assert_eq!(Ok(4), fit(room, 8, false, plain));
        assert_eq!(Ok(3), fit(room, 8, false, with));
        assert_eq!(Err(FitError::NoStreamFits), fit_first(0, with));
        assert_eq!(Ok(1), fit_first(room, with));
    }

    /// Port-added: the clock positions and the paged-cache rule (with the
    /// profile's off bit supplied).
    #[test]
    fn port_added_positions_and_pages_on_follow_the_host_rule() {
        assert_eq!(1024, positions(1));
        assert_eq!(1024, positions(1024));
        assert_eq!(2048, positions(1025));
        assert_eq!(262_144, positions(262_144));
        assert!(pages_on_with(true, false, false, false));
        assert!(pages_on_with(true, true, false, false));
        assert!(!pages_on_with(true, true, true, false));
        assert!(!pages_on_with(true, false, false, true));
        assert!(!pages_on_with(false, false, false, false));
        assert_eq!(1.0, gib(1 << 30));
        assert_eq!(0.5, gib(1 << 29));
        assert_eq!(1.0, 0.0_f64.max(1.0));
    }
}
