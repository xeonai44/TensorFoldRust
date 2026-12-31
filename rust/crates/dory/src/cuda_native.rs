//! Dory behind the native CUDA registry: host admission, paging choice and
//! refusal wording.
//!
//! Port of the host portions of `zig/src/families/dory/cuda_native.zig` (284
//! lines): registry constants `:14`-`:24`, `Options`/`Room` `:27`-`:29`,
//! `fit` `:49`-`:59`, `pagedBy` `:66`-`:70`, `envOff`/`gib` `:158`-`:165`,
//! `explain` `:203`-`:220`, and the four host inline walks (`:237`, `:244`,
//! `:261`, `:273`, plus the `Kv a stream` walk). `open`, device streams,
//! `attach`, `snap_*` and `release` stay unported.

use crate::cuda_backend::{MAX_WINDOW, PROMPT_ROWS, ROUND_ROWS};

/// Upstream: `cuda_native.zig:14  pub const model_type`.
pub const MODEL_TYPE: &str = "dory";
/// Upstream: `cuda_native.zig:15  pub const formats`.
pub const FORMATS: &[&str] = &["modelopt-nvfp4"];
/// Upstream: `cuda_native.zig:16  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = 32768;
/// Upstream: `cuda_native.zig:17  pub const max_segments`.
pub const MAX_SEGMENTS: u32 = 1;
/// Upstream: `cuda_native.zig:18  pub const prompt_rows`.
pub const PROMPT_ROWS_NATIVE: u32 = PROMPT_ROWS as u32;
/// Upstream: `cuda_native.zig:20  pub const snap_lookahead`.
pub const SNAP_LOOKAHEAD: u32 = 0;
/// Upstream: `cuda_native.zig:22  pub const takes_drafter`.
pub const TAKES_DRAFTER: bool = false;
/// Upstream: `cuda_native.zig:23  pub const drafter_refusal`.
pub const DRAFTER_REFUSAL: &str =
    "--drafter: Dory on CUDA loads no drafter; drafts come from the prompt's own text";
/// Upstream: `cuda_native.zig:24  pub const explains_open`.
pub const EXPLAINS_OPEN: bool = true;

/// The server's reading of the room left after the weights; null if
/// unreadable.
pub struct Room {
    pub read: fn() -> Option<u64>,
}

/// `--loops`: passes over the recurrent block (null: the checkpoint's
/// `n_recurrent_loops`); no vision, no precision.
///
/// Upstream: `cuda_native.zig:29  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub drafts: bool,
    pub segments: usize,
    pub slide: bool,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub loops: Option<u32>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            context: 0,
            drafts: false,
            segments: 1,
            slide: false,
            lanes: 0,
            lanes_fixed: false,
            loops: None,
        }
    }
}

/// The native admission and paging refusals (`cuda_native.zig`'s named
/// errors). `Other` stands for errors left to the server in `explain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PastContext,
    NoFreeSlot,
    NoDraftHead,
    StructuresUnsupported,
    CapturedKernels,
    BuiltWithoutKernels,
    UnsupportedDoryCudaQuantization,
    BadLoops,
    UnsupportedKvMode,
    ParallelPastRound,
    ParallelPastMemory,
    NoStreamFits,
    KvShareWithoutPages,
    Other,
}

impl Error {
    /// The upstream error name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::PastContext => "PastContext",
            Error::NoFreeSlot => "NoFreeSlot",
            Error::NoDraftHead => "NoDraftHead",
            Error::StructuresUnsupported => "StructuresUnsupported",
            Error::CapturedKernels => "CapturedKernels",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::UnsupportedDoryCudaQuantization => "UnsupportedDoryCudaQuantization",
            Error::BadLoops => "BadLoops",
            Error::UnsupportedKvMode => "UnsupportedKvMode",
            Error::ParallelPastRound => "ParallelPastRound",
            Error::ParallelPastMemory => "ParallelPastMemory",
            Error::NoStreamFits => "NoStreamFits",
            Error::KvShareWithoutPages => "KvShareWithoutPages",
            Error::Other => "Other",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Streams to allocate in `room`: as asked, else (auto) the most that fit; a
/// fixed count past them or a round refuses.
///
/// Upstream: `cuda_native.zig:49  fn fit`.
/// Labelled adaptation: the plan is an infallible byte-count closure.
///
/// # Errors
/// [`Error::ParallelPastRound`], [`Error::ParallelPastMemory`] or
/// [`Error::NoStreamFits`].
pub fn fit(
    room: u64,
    asked: u32,
    fixed: bool,
    plan: impl Fn(usize) -> u64,
) -> Result<usize, Error> {
    let most = ROUND_ROWS / MAX_WINDOW;
    if fixed && asked as usize > most {
        return Err(Error::ParallelPastRound);
    }
    let mut n = (asked as usize).clamp(1, most);
    while plan(n) > room {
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

/// `pages` set (not 0) or TF_KV_SHARE on: pages; TF_KV_SHARE with `pages`
/// exactly 0 is refused, never overridden.
///
/// Upstream: `cuda_native.zig:66  fn pagedBy`.
///
/// # Errors
/// [`Error::KvShareWithoutPages`] when sharing is on while pages are off.
pub fn paged_by(share: usize, pages_env: Option<&str>) -> Result<bool, Error> {
    let off = pages_env.is_some_and(|v| v == "0");
    if share > 0 && off {
        return Err(Error::KvShareWithoutPages);
    }
    Ok(share > 0 || (pages_env.is_some() && !off))
}

/// `TENSORFOLD_DORY_GRAPHS=0`: every decode forward eager.
///
/// Upstream: `cuda_native.zig:158  fn envOff`.
#[must_use]
pub fn env_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| v == "0")
}

/// Bytes as GiB, for the server's diagnostic line.
///
/// Upstream: `cuda_native.zig:163  fn gib`.
#[must_use]
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// A request or load this engine refuses, in words; null: none of its own.
///
/// Upstream: `cuda_native.zig:203  pub fn explain`.
#[must_use]
pub fn explain(err: Error) -> Option<&'static str> {
    match err {
        Error::PastContext => Some(
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        ),
        Error::NoFreeSlot => {
            Some("every stream's caches are in use: retry once another request ends")
        }
        Error::NoDraftHead => {
            Some("Dory on CUDA has no draft head: drafts come from the prompt's own text only")
        }
        Error::StructuresUnsupported => Some("structured output is not built for Dory on CUDA yet"),
        Error::CapturedKernels => {
            Some("Dory runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS")
        }
        Error::BuiltWithoutKernels => {
            Some("this build carries no CUDA kernel images: build with -Dnvcc")
        }
        Error::UnsupportedDoryCudaQuantization => Some(
            "Dory on CUDA requires ModelOpt W4A16 NVFP4 weights; BF16 and MXFP8 maps are host-only",
        ),
        Error::BadLoops => Some("--loops: passes over Dory's recurrent block, 1 to 4"),
        Error::UnsupportedKvMode => Some(
            "this checkpoint asks for last_loop KV, whose output depends on chunk boundaries: Dory serves per_loop only",
        ),
        Error::ParallelPastRound => Some(
            "--parallel: Dory on CUDA holds at most 8 streams (a round's rows over 16-row windows): serve --parallel 8 or fewer, or auto",
        ),
        Error::ParallelPastMemory => Some(
            "--parallel: the CUDA memory budget fits fewer Dory streams than asked (each stream's caches, 8 + 20 per loop + 8, are allocated at load): lower --parallel, --context or --loops, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        ),
        Error::NoStreamFits => Some(
            "the CUDA memory budget fits no Dory stream after the weights: lower --context or --loops, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        ),
        Error::KvShareWithoutPages => Some(
            "TF_KV_SHARE keeps Dory's prompts as pool pages, and TENSORFOLD_DORY_KV_PAGES=0 turns pages off: unset one of the two",
        ),
        Error::Other => None,
    }
}

/// Bytes a state at `at` prompt tokens takes (TF_KV_SHARE: the pool pages
/// its rings take, past the store's pages).
///
/// Upstream: `cuda_native.zig:172  pub fn snap_bytes`'s non-share branch.
#[must_use]
pub fn snap_bytes(m: &crate::cuda_snap::ModelView<'_>, at: usize) -> u64 {
    crate::cuda_snap::bytes(m, at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Config, MAX_LOOPS};
    use crate::cuda_backend::capacity;
    use crate::cuda_model::ring_size;
    use crate::memory;

    /// The pinned config at each loop count, for the `streamBytes` walk.
    fn pinned() -> Config {
        let text = config::pinned_text();
        let mut why = config::Why::default();
        config::parse(&text, &mut why).unwrap()
    }

    /// Mirrors `cuda_native.zig:237` test "every refusal of its own is
    /// worded, the rest left to the server".
    #[test]
    fn every_refusal_of_its_own_is_worded_the_rest_left_to_the_server() {
        for e in [
            Error::PastContext,
            Error::NoFreeSlot,
            Error::NoDraftHead,
            Error::StructuresUnsupported,
            Error::CapturedKernels,
            Error::UnsupportedDoryCudaQuantization,
            Error::BadLoops,
            Error::UnsupportedKvMode,
            Error::ParallelPastRound,
            Error::ParallelPastMemory,
            Error::NoStreamFits,
            Error::KvShareWithoutPages,
        ] {
            assert!(explain(e).is_some(), "{e:?} has no wording");
        }
        assert!(explain(Error::BuiltWithoutKernels).is_some());
        assert!(explain(Error::Other).is_none());
        assert_eq!(4, MAX_LOOPS);
        assert_eq!(2048, PROMPT_ROWS_NATIVE);
        assert_eq!(MODEL_TYPE, "dory");
        assert_eq!(FORMATS, &["modelopt-nvfp4"]);
        assert_eq!(DEFAULT_CONTEXT, 32768);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(SNAP_LOOKAHEAD, 0);
        const { assert!(!TAKES_DRAFTER) };
        assert!(DRAFTER_REFUSAL.contains("--drafter"));
        const { assert!(EXPLAINS_OPEN) };
        assert!(env_off(Some("0")) && !env_off(Some("1")) && !env_off(None));
        assert_eq!(1.0, gib(1 << 30));
        assert_eq!(Options::default().segments, 1);
        let _ = Room { read: || None };
    }

    /// Mirrors `cuda_native.zig:244` test "TF_KV_SHARE pages Dory's caches;
    /// with TENSORFOLD_DORY_KV_PAGES=0 it is refused, not overridden".
    #[test]
    fn tf_kv_share_pages_dorys_caches_and_zero_pages_refuses() {
        assert_eq!(Err(Error::KvShareWithoutPages), paged_by(4, Some("0")));
        for v in [None, Some("1"), Some(""), Some("00")] {
            assert_eq!(Ok(true), paged_by(4, v));
        }
        assert_eq!(Ok(false), paged_by(0, None));
        assert_eq!(Ok(false), paged_by(0, Some("0")));
        assert_eq!(Ok(true), paged_by(0, Some("1")));
    }

    /// Mirrors `cuda_native.zig:261` test "the streams allocated at open fit
    /// the room: auto takes what fits, a fixed count refuses, a round holds
    /// 8".
    #[test]
    fn the_streams_allocated_at_open_fit_the_room() {
        let g: u64 = 1 << 30;
        let one = |n: usize| n as u64 * g;
        assert_eq!(Ok(2), fit(2 * g, 8, false, one));
        assert_eq!(Err(Error::ParallelPastMemory), fit(2 * g, 8, true, one));
        assert_eq!(Ok(1), fit(5 * g / 2, 8, false, |n| g + n as u64 * g));
        assert_eq!(Err(Error::NoStreamFits), fit(g - 1, 8, false, one));
        assert_eq!(Ok(8), fit(u64::MAX, 8, false, one));
        assert_eq!(Ok(8), fit(u64::MAX, 64, false, one));
        assert_eq!(Err(Error::ParallelPastRound), fit(1024 * g, 9, true, one));
    }

    /// Mirrors `cuda_native.zig:273` test "KV a stream by loops and context:
    /// the 1,024-key window kept as a 3,072-key ring beside each prompt
    /// chunk".
    #[test]
    fn kv_a_stream_by_loops_and_context_keeps_a_3072_key_ring() {
        let c = pinned();
        let ctx = capacity(32768).unwrap();
        for (loops, full, sliding) in [(1usize, 9usize, 27usize), (2, 14, 42), (4, 24, 72)] {
            let cl = c.with_loops(loops).unwrap();
            assert_eq!(ring_size(PROMPT_ROWS, cl.window), 3072);
            assert_eq!(
                (full * ctx + sliding * 3072) * 4096,
                memory::stream_bytes(&cl, ctx, ring_size(PROMPT_ROWS, cl.window))
            );
            let sched = crate::schedule::build(&cl);
            let ks = vec![0u64; sched.caches];
            let vs = vec![0u64; sched.caches];
            let view = crate::cuda_snap::ModelView {
                c: &cl,
                sched: &sched,
                context: ctx,
                paged: false,
                paging: None,
                ring: 3072,
                k: &ks[..sched.caches],
                v: &vs[..sched.caches],
            };
            assert_eq!(
                crate::cuda_snap::bytes(&view, 1024),
                snap_bytes(&view, 1024)
            );
        }
    }
}
