//! Ripple behind the native CUDA registry: the family constants, think rules,
//! stream admission, open-room fit and refusal wording.
//!
//! Port of the host parts of `zig/src/families/ricursive/cuda_native.zig`
//! (constants `:13-31`, `thinking` `:26`, `gb10_bytes` `:31`, `Options` `:35`,
//! `admit` `:52`, `contextOf` `:65`, `fit` `:71`, `explain` `:213`; inline
//! walks `:227`, `:233`, `:242`, `:265`, `:277`). Device open/attach/fits
//! hooks, the forward and the prompt-cache functions need a driver and are
//! not part of this slice (the vtable walk `:295` and refAllDecls `:300` are
//! omitted with them).
//!
//! Labelled adaptations: `thinking` takes `&mut Thinking` instead of Zig's
//! `anytype` info record; `explain` matches error-name strings instead of
//! Zig's `anyerror`; `fit` takes a closure `Fn(usize) -> Result<u64, Error>`
//! instead of a generic `plan` with a `bytes` method; logs are dropped.

use crate::cuda_backend;

/// Upstream: `cuda_native.zig:13  pub const model_type`.
pub const MODEL_TYPE: &str = "ricursive";
/// Upstream: `cuda_native.zig:14  pub const formats`.
pub const FORMATS: [&str; 1] = ["modelopt-nvfp4"];
/// Upstream: `cuda_native.zig:15  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = 32_768;
/// Upstream: `cuda_native.zig:16  pub const max_segments`.
pub const MAX_SEGMENTS: u32 = 1;
/// Upstream: `cuda_native.zig:17  pub const prompt_rows`.
pub const PROMPT_ROWS: u32 = cuda_backend::PROMPT_ROWS;
/// A kept state is the caches through its position and nothing past it (no
/// draft head reads a token on).
///
/// Upstream: `cuda_native.zig:19  pub const snap_lookahead`.
pub const SNAP_LOOKAHEAD: u32 = 0;
/// Upstream: `cuda_native.zig:20  pub const takes_drafter`.
pub const TAKES_DRAFTER: bool = false;
/// Upstream: `cuda_native.zig:21  pub const drafter_refusal`.
pub const DRAFTER_REFUSAL: &str =
    "--drafter: Ripple on CUDA loads no drafter yet; serve it without --drafter";
/// `explain` words this family's open refusals too.
///
/// Upstream: `cuda_native.zig:23  pub const explains_open`.
pub const EXPLAINS_OPEN: bool = true;

/// GB10's memory (121.7 GiB), the budget when the server gives no reading of
/// its room.
///
/// Upstream: `cuda_native.zig:31  pub const gb10_bytes`.
pub const GB10_BYTES: u64 = 130_674_379_980;

/// The server's think block rules: Ripple opens ` thinking` itself or answers
/// bare, and its markers take no budget.
///
/// Upstream: `cuda_native.zig:26  pub fn thinking`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thinking {
    pub reasoning_optional: bool,
    pub thinking_budget: bool,
}

/// Applies Ripple's think-block rules to `info`.
pub fn thinking(info: &mut Thinking) {
    info.reasoning_optional = true;
    info.thinking_budget = false;
}

/// Refusals this family words or returns through the host admission.
///
/// Upstream: the `error.{...}` set in `cuda_native.zig:52-107`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PastContext,
    NoFreeSlot,
    NoStreamFits,
    ParallelPastRound,
    ParallelPastMemory,
    SegmentsUnsupported,
    NoDraftHead,
    StructuresUnsupported,
    CapturedKernels,
    BuiltWithoutKernels,
    RicursiveCudaNeedsNvfp4,
    UnsupportedRicursiveCudaShape,
    Unimplemented,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::PastContext => "PastContext",
            Error::NoFreeSlot => "NoFreeSlot",
            Error::NoStreamFits => "NoStreamFits",
            Error::ParallelPastRound => "ParallelPastRound",
            Error::ParallelPastMemory => "ParallelPastMemory",
            Error::SegmentsUnsupported => "SegmentsUnsupported",
            Error::NoDraftHead => "NoDraftHead",
            Error::StructuresUnsupported => "StructuresUnsupported",
            Error::CapturedKernels => "CapturedKernels",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::RicursiveCudaNeedsNvfp4 => "RicursiveCudaNeedsNvfp4",
            Error::UnsupportedRicursiveCudaShape => "UnsupportedRicursiveCudaShape",
            Error::Unimplemented => "Unimplemented",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// `need` bytes in `room`, or the refusal: the caches of the asked context do
/// not fit.
///
/// Upstream: `cuda_native.zig:52  fn admit`.
///
/// # Errors
/// [`Error::NoStreamFits`] when `need` exceeds `room`.
pub fn admit(need: u64, room: u64, _context: usize) -> Result<(), Error> {
    if need <= room {
        Ok(())
    } else {
        Err(Error::NoStreamFits)
    }
}

/// The request's context option, refused past the model's or empty.
///
/// Upstream: `cuda_native.zig:65  fn contextOf`.
///
/// # Errors
/// [`Error::PastContext`] for 0 or past `config::MAX_CONTEXT`.
pub fn context_of(context: usize) -> Result<usize, Error> {
    if context == 0 || context > crate::config::MAX_CONTEXT {
        return Err(Error::PastContext);
    }
    Ok(context)
}

/// Streams to allocate in `room`: as asked, else (auto) the most that fit; a
/// fixed count past them or a round refuses.
///
/// Upstream: `cuda_native.zig:71  fn fit`.
///
/// # Errors
/// [`Error::ParallelPastRound`], [`Error::ParallelPastMemory`],
/// [`Error::NoStreamFits`], or the plan's own error.
pub fn fit<F>(room: u64, asked: u32, fixed: bool, plan: F) -> Result<usize, Error>
where
    F: Fn(usize) -> Result<u64, Error>,
{
    let most = (cuda_backend::ROUND_ROWS / cuda_backend::MAX_WINDOW) as usize;
    if fixed && asked as usize > most {
        return Err(Error::ParallelPastRound);
    }
    let mut n = (asked as usize).clamp(1, most);
    while plan(n)? > room {
        if fixed {
            return Err(Error::ParallelPastMemory);
        }
        if n == 1 {
            return Err(Error::NoStreamFits);
        }
        n -= 1;
    }
    Ok(n)
}

/// A request or load this engine refuses, in words; null: none of its own.
///
/// Upstream: `cuda_native.zig:213  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<&'static str> {
    match err {
        "PastContext" => Some(
            "the prompt and its reply exceed this server's context window: shorten it, lower max_tokens or raise --context (at most 262,144)",
        ),
        "NoFreeSlot" => Some("every stream's caches are in use: retry once another request ends"),
        "NoStreamFits" => Some(
            "the CUDA memory budget fits no Ripple stream at this context after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        ),
        "ParallelPastRound" => Some(
            "--parallel: Ripple on CUDA holds at most 8 streams (a round's rows over 16-row windows): serve --parallel 8 or fewer, or auto",
        ),
        "ParallelPastMemory" => Some(
            "--parallel: the CUDA memory budget fits fewer Ripple streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        ),
        "SegmentsUnsupported" => Some(
            "--segments: Ripple on CUDA runs its prompt chunks one after another: serve without --segments",
        ),
        "NoDraftHead" => {
            Some("Ripple on CUDA has no draft head: drafts come from the prompt's own text only")
        }
        "StructuresUnsupported" => Some("structured output is not built for Ripple on CUDA yet"),
        "CapturedKernels" => {
            Some("Ripple runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS")
        }
        "BuiltWithoutKernels" => {
            Some("this build carries no CUDA kernel images: build with -Dnvcc")
        }
        "RicursiveCudaNeedsNvfp4" => Some(
            "Ripple on CUDA serves the NVFP4 release (ModelOpt W4A16 MLPs, bf16 attention): the BF16 checkpoint's 130 GB do not fit GB10",
        ),
        "UnsupportedRicursiveCudaShape" => Some(
            "this Ripple checkpoint's shape is not one the CUDA kernels take (group of 2 to 16 query heads in pairs, hidden size at most 8,192, widths in whole 128s)",
        ),
        "Unimplemented" => Some("Ripple's CUDA global-layer decode is not in this build yet"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    fn release() -> config::Config {
        let mut c = config::parse(config::FIXTURE).unwrap();
        c.fp4_mlp = true;
        c
    }

    /// Mirrors `cuda_native.zig:227` — a reply thinks or answers bare, with no
    /// thinking budget, as on Metal.
    #[test]
    fn ricursive_cuda_native_reply_think_rules_match_metal() {
        let mut info = Thinking {
            reasoning_optional: false,
            thinking_budget: true,
        };
        thinking(&mut info);
        assert!(info.reasoning_optional && !info.thinking_budget);
    }

    /// Mirrors `cuda_native.zig:233` — every refusal of its own is worded, the
    /// rest left to the server.
    #[test]
    fn ricursive_cuda_native_refusals_are_worded_and_others_left_alone() {
        for e in [
            Error::PastContext,
            Error::NoFreeSlot,
            Error::NoStreamFits,
            Error::ParallelPastRound,
            Error::ParallelPastMemory,
            Error::SegmentsUnsupported,
            Error::NoDraftHead,
            Error::StructuresUnsupported,
            Error::CapturedKernels,
            Error::BuiltWithoutKernels,
            Error::RicursiveCudaNeedsNvfp4,
            Error::UnsupportedRicursiveCudaShape,
            Error::Unimplemented,
        ] {
            assert!(explain(e.name()).is_some(), "{e:?}");
        }
        for other in [
            "OutOfMemory",
            "SamplingUnsupported",
            "LogprobsUnsupported",
            "WindowTooWide",
        ] {
            assert_eq!(explain(other), None);
        }
        assert_eq!(
            explain("ParallelPastRound"),
            Some(
                "--parallel: Ripple on CUDA holds at most 8 streams (a round's rows over 16-row windows): serve --parallel 8 or fewer, or auto"
            )
        );
    }

    /// Mirrors `cuda_native.zig:242` — the release at 32,768 and 262,144
    /// positions on GB10; a context past the room refused.
    #[test]
    fn ricursive_cuda_native_release_contexts_fit_gb10_and_past_context_refuses() {
        let c = release();
        let weights = crate::cuda_weights::device_bytes(&c) as u64;
        let scratch: u64 = 1_200_000_000; // the forward's 2,048 rows
        for context in [32_768usize, 262_144] {
            let need = crate::cuda_model::arena_bytes(&c, cuda_backend::physical(context), 1)
                as u64
                + scratch;
            assert_eq!(admit(need, GB10_BYTES - weights, context), Ok(()));
        }
        assert_eq!(context_of(32_768), Ok(32_768));
        assert_eq!(context_of(config::MAX_CONTEXT + 1), Err(Error::PastContext));
        assert_eq!(context_of(0), Err(Error::PastContext));
    }

    /// Mirrors `cuda_native.zig:265` — the streams made at open fit the room;
    /// auto takes what fits, a fixed count refuses.
    #[test]
    fn ricursive_cuda_native_stream_fit_takes_what_fits_and_refuses_fixed_counts() {
        let g: u64 = 1 << 30;
        let one = |n: usize| Ok(n as u64 * g);
        assert_eq!(fit(2 * g, 8, false, one), Ok(2));
        assert_eq!(fit(2 * g, 8, true, one), Err(Error::ParallelPastMemory));
        assert_eq!(fit(5 * g / 2, 8, false, |n| Ok(g + n as u64 * g)), Ok(1));
        assert_eq!(fit(g - 1, 8, false, one), Err(Error::NoStreamFits));
        assert_eq!(fit(u64::MAX, 8, false, one), Ok(8));
        assert_eq!(fit(u64::MAX, 64, false, one), Ok(8));
        assert_eq!(fit(1024 * g, 9, true, one), Err(Error::ParallelPastRound));
    }

    /// Mirrors `cuda_native.zig:277` — streams at a context on GB10 by the
    /// release's slot bytes.
    #[test]
    fn ricursive_cuda_native_gb10_streams_follow_the_release_slot_bytes() {
        let c = release();
        let room = GB10_BYTES - crate::cuda_weights::device_bytes(&c) as u64;
        let scratch: u64 = 1_400_000_000; // a round's and a chunk's scratch
        let at_32k = |n: usize| {
            Ok(scratch
                + crate::cuda_model::arena_bytes(&c, cuda_backend::physical(32_768), n) as u64)
        };
        assert_eq!(fit(room, 8, false, at_32k), Ok(8));
        let at_256k = |n: usize| {
            Ok(scratch
                + crate::cuda_model::arena_bytes(&c, cuda_backend::physical(262_144), n) as u64)
        };
        assert!(fit(room, 8, false, at_256k).unwrap() < 8);
        assert_eq!(MODEL_TYPE, "ricursive");
        assert_eq!(FORMATS, ["modelopt-nvfp4"]);
        assert_eq!(DEFAULT_CONTEXT, 32_768);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(PROMPT_ROWS, 2048);
        assert_eq!(SNAP_LOOKAHEAD, 0);
        const {
            assert!(!TAKES_DRAFTER);
            assert!(EXPLAINS_OPEN);
        }
    }
}
