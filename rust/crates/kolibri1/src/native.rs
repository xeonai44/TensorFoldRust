//! Host pieces of Kolibri-1's native CUDA registry: constants, the context
//! ceiling, room admission for streams, paged-cache policy, drafter-bits
//! admission and refusal wording.
//!
//! Port of the host half of `zig/src/families/kolibri1/native.zig`
//! (`model_type`, `cuda_also_model_types`, `formats`, `default_context`,
//! `max_segments`, `prompt_rows`, `snap_lookahead`, `takes_drafter`,
//! `explains_open`, `window_rows`, `ceilingOf`, `Room`, `Options`, `fit`,
//! `pagesOn`, `positions`, `openDrafter`'s bits check, `explain` and the
//! prompt-cache hook signatures). The CUDA model, plan, pool and snapshot
//! copies need a driver and are not part of this slice.

use std::path::Path;

use crate::config::{self, ConfigError, Why};
use crate::context;

pub const MODEL_TYPE: &str = "kolibri1";
/// Kolibri 1.1 (`config_v11.zig`): the same family, its dense layers, shared
/// caches and window read from config.json.
pub const CUDA_ALSO_MODEL_TYPES: [&str; 1] = ["kolibri1_1"];
pub const FORMATS: [&str; 1] = ["fp8-block"];
pub const DEFAULT_CONTEXT: i64 = 65536;
pub const MAX_SEGMENTS: u32 = 1;
/// Prompt rows a step takes (`forward.zig:21  pub const prompt_rows`).
pub const PROMPT_ROWS: u32 = 8192;
/// A kept state is the caches through its position and nothing past it (a
/// drafter reads the target's taps).
pub const SNAP_LOOKAHEAD: u32 = 0;
/// `--drafter`: a published EAGLE-3 release (drafter.zig), off unless named.
pub const TAKES_DRAFTER: bool = true;
/// `explain` words this family's open refusals too.
pub const EXPLAINS_OPEN: bool = true;
/// A request's verify reserve: its pages hold that many rows past its prompt
/// and reply (`backend.zig:23  pub const max_window = limits.reserve`).
pub const WINDOW_ROWS: u32 = context::RESERVE as u32;
/// Rows a round takes over every stream (`forward.zig:23  pub const round_rows`).
pub const ROUND_ROWS: u32 = 64;

/// The server's reading of the room left after the weights; None if unreadable.
///
/// Upstream: `native.zig:57  pub const Room`.
pub struct Room {
    pub ctx: *mut (),
    pub read: fn(*mut ()) -> Option<u64>,
}

/// No `vision` or `precision` field (refused by name). `kv_pages` false, or
/// `TENSORFOLD_KOLIBRI_KV_PAGES=0`: linear caches.
///
/// Upstream: `native.zig:59  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub drafts: bool,
    pub segments: usize,
    pub slide: bool,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub kv_pages: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            context: 0,
            drafts: false,
            segments: 1,
            slide: false,
            lanes: 8,
            lanes_fixed: false,
            kv_pages: true,
        }
    }
}

/// Why a host admission or context calculation refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeError {
    ParallelPastRound,
    ParallelPastMemory,
    NoStreamFits,
    DrafterBitsUnsupported,
    BadContext,
    Overflow,
}

impl NativeError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            NativeError::ParallelPastRound => "ParallelPastRound",
            NativeError::ParallelPastMemory => "ParallelPastMemory",
            NativeError::NoStreamFits => "NoStreamFits",
            NativeError::DrafterBitsUnsupported => "DrafterBitsUnsupported",
            NativeError::BadContext => "BadContext",
            NativeError::Overflow => "Overflow",
        }
    }
}

impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for NativeError {}

/// The longest window: Kolibri 1.1 to one scoring stage (`index_pool_size`,
/// 16,384), else `max_position_embeddings`.
///
/// Upstream: `native.zig:41  fn ceilingOf`.
///
/// # Errors
/// The config parse refusal.
pub fn ceiling_of(text: &str) -> Result<i64, ConfigError> {
    let mut why = Why::default();
    let c = config::parse(text, &mut why)?;
    if c.max_context != 0 {
        return Ok(c.max_context as i64);
    }
    let doc: serde_json::Value =
        serde_json::from_str(text).map_err(|_| ConfigError::BadConfig)?;
    let v = doc
        .as_object()
        .and_then(|o| o.get("max_position_embeddings"))
        .and_then(serde_json::Value::as_i64)
        .filter(|&v| v > 0)
        .unwrap_or(0);
    Ok(v)
}

/// [`ceiling_of`] over `dir/config.json`.
///
/// Upstream: `native.zig:33  pub fn contextCeiling`.
///
/// # Errors
/// [`ConfigError::BadConfig`] when the file cannot be read.
pub fn context_ceiling(dir: &Path) -> Result<i64, ConfigError> {
    let text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|_| ConfigError::BadConfig)?;
    ceiling_of(&text)
}

/// Streams to allocate in `room`: as asked, else (auto) the most that fit; a
/// fixed count past them or a round refuses.
///
/// Upstream: `native.zig:84  fn fit`.
///
/// # Errors
/// [`NativeError`] naming the refusal; a plan error is returned unchanged.
pub fn fit<F>(room: u64, asked: u32, fixed: bool, mut plan: F) -> Result<usize, NativeError>
where
    F: FnMut(usize) -> Result<u64, NativeError>,
{
    if fixed && asked > ROUND_ROWS {
        return Err(NativeError::ParallelPastRound);
    }
    let mut n = (asked as usize).clamp(1, ROUND_ROWS as usize);
    while plan(n)? > room {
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

/// Whether the full layers' caches lease the pool's pages: asked, and not
/// turned off by TENSORFOLD_KOLIBRI_KV_PAGES=0.
///
/// Upstream: `native.zig:108  fn pagesOn`.
#[must_use]
pub fn pages_on(o: Options, lookup: Option<&str>) -> bool {
    let Some(v) = lookup else {
        return o.kv_pages;
    };
    o.kv_pages && v != "0"
}

/// Paged: the first stream's rings and the scratch must fit; the host plans the
/// pool after.
///
/// Upstream: `native.zig:114  fn fitFirst`.
///
/// # Errors
/// [`NativeError::NoStreamFits`] when the first stream does not fit.
pub fn fit_first<F>(room: u64, mut plan: F) -> Result<usize, NativeError>
where
    F: FnMut(usize) -> Result<u64, NativeError>,
{
    if plan(1)? > room {
        return Err(NativeError::NoStreamFits);
    }
    Ok(1)
}

/// Physical positions include the verification reserve, in whole 1,024s; the
/// served window is unchanged.
///
/// Upstream: `native.zig:138  fn positions`.
///
/// # Errors
/// [`NativeError::BadContext`] for zero, [`NativeError::Overflow`] past usize.
pub fn positions(context: usize) -> Result<usize, NativeError> {
    context::capacity(context).map_err(|e| match e {
        context::ContextError::BadContext => NativeError::BadContext,
        context::ContextError::Overflow => NativeError::Overflow,
    })
}

/// `--drafter-bits`: the releases are bf16: default or 0 only.
///
/// Upstream: `native.zig:191  openDrafter` digits check.
///
/// # Errors
/// [`NativeError::DrafterBitsUnsupported`] for any other count.
pub fn open_drafter_bits(bits: u8) -> Result<(), NativeError> {
    if bits != 4 && bits != 0 {
        return Err(NativeError::DrafterBitsUnsupported);
    }
    Ok(())
}

/// A request or load this engine refuses, in words; None leaves it to the
/// server.
///
/// Upstream: `native.zig:259  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<&'static str> {
    match err {
        "PastContext" => Some("the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"),
        "NoFreeSlot" => Some("every stream's caches are in use: retry once another request ends"),
        "NoDraftHead" => Some("Kolibri-1 on CUDA drafts from the prompt's own text, or from a drafter named by --drafter"),
        "BadDrafterRelease" | "AdapterMismatch" => Some("--drafter: the folder is not a drafter release for Kolibri-1 (the log line names what is wrong)"),
        "DrafterArchitectureNotServed" => Some("--drafter: Kolibri-1 on CUDA serves the EAGLE-3 release (josch15366/Kolibri-1-EAGLE3-drafter) only"),
        "DrafterBitsUnsupported" => Some("--drafter-bits: Kolibri-1's drafter releases are bf16; serve without --drafter-bits"),
        "DrafterPastMemory" => Some("--drafter: the CUDA memory budget leaves too little for the drafter's weights, scratch and caches (the log line names the bytes): lower --parallel or --context"),
        "StructuresUnsupported" => Some("structured output is not built for Kolibri-1 on CUDA yet"),
        "CapturedKernels" => Some("Kolibri-1 runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS"),
        "ParallelPastRound" => Some("--parallel: Kolibri-1 on CUDA holds at most 64 streams (a round's rows): serve --parallel 64 or fewer, or auto"),
        "ParallelPastMemory" => Some("--parallel: the CUDA memory budget fits fewer Kolibri-1 streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"),
        "NoStreamFits" => Some("the CUDA memory budget fits no Kolibri-1 stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"),
        _ => None,
    }
}

/// The prompt-cache store's vtable, as the native hooks fill it.
///
/// Mirrors `native.zig:287  test "the prompt cache's hooks compile against the
/// store's vtable"` (`snap_bytes`, `snap_save`, `snap_restore`, `snap_drop`).
pub struct PromptCacheHooks {
    pub bytes: fn(*mut (), u32) -> u64,
    pub save: fn(*mut (), Option<*mut ()>, u32) -> Result<*mut (), NativeError>,
    pub restore: fn(*mut (), Option<*mut ()>, *mut ()) -> Result<(), NativeError>,
    pub drop: fn(*mut (), *mut ()),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `native.zig:51  test "the window: Kolibri 1.1 up to one scoring stage (16,384), Kolibri-1 its max_position_embeddings"`.
    #[test]
    fn the_window_kolibri_1_1_up_to_one_scoring_stage_16384_kolibri_1_its_max_position_embeddings() {
        assert_eq!(ceiling_of(crate::config_v11::PINNED), Ok(16384));
        assert_eq!(ceiling_of(config::PINNED), Ok(0));
    }

    /// Upstream: `native.zig:287  test "the prompt cache's hooks compile against the store's vtable"`.
    /// Adaptation: the device snapshots are a gap; the safe host vtable
    /// record compiles and carries all four hooks.
    #[test]
    fn the_prompt_cache_hooks_compile_against_the_stores_vtable() {
        fn bytes(_: *mut (), _: u32) -> u64 {
            0
        }
        fn save(_: *mut (), _: Option<*mut ()>, _: u32) -> Result<*mut (), NativeError> {
            Err(NativeError::NoStreamFits)
        }
        fn restore(_: *mut (), _: Option<*mut ()>, _: *mut ()) -> Result<(), NativeError> {
            Ok(())
        }
        fn drop(_: *mut (), _: *mut ()) {}
        let pc = PromptCacheHooks {
            bytes,
            save,
            restore,
            drop,
        };
        assert!(pc.save as usize != 0);
        assert!(pc.restore as usize != 0);
    }

    /// Upstream: `native.zig:292  test "every refusal of its own is worded, the rest left to the server"`.
    #[test]
    fn every_refusal_of_its_own_is_worded_the_rest_left_to_the_server() {
        for e in [
            "PastContext",
            "NoFreeSlot",
            "NoDraftHead",
            "StructuresUnsupported",
            "CapturedKernels",
            "ParallelPastRound",
            "ParallelPastMemory",
            "NoStreamFits",
            "BadDrafterRelease",
            "AdapterMismatch",
            "DrafterArchitectureNotServed",
            "DrafterBitsUnsupported",
            "DrafterPastMemory",
        ] {
            assert!(explain(e).is_some(), "missing {e}");
        }
        assert!(explain("OutOfMemory").is_none());
        assert_eq!(positions(65000), Ok(65536));
        assert_eq!(open_drafter_bits(0), Ok(()));
        assert_eq!(open_drafter_bits(4), Ok(()));
        assert_eq!(
            open_drafter_bits(8),
            Err(NativeError::DrafterBitsUnsupported)
        );
    }

    /// A synthetic plan: `stream` bytes a stream plus `fixed` bytes of scratch.
    struct Fake {
        stream: u64,
        fixed: u64,
    }

    impl Fake {
        fn bytes(&self, n: usize) -> Result<u64, NativeError> {
            Ok(self.fixed + n as u64 * self.stream)
        }
    }

    /// Upstream: `native.zig:309  test "the streams allocated at open fit the room the weights leave: auto takes what fits, a fixed count refuses"`.
    #[test]
    fn the_streams_allocated_at_open_fit_the_room_the_weights_leave_auto_takes_what_fits_a_fixed_count_refuses()
    {
        let g: u64 = 1 << 30;
        let one = Fake {
            stream: g,
            fixed: 0,
        };
        // 70 GiB of weights under a 72 GiB cap leave 2 GiB: eight 1 GiB streams would hold 78 GiB
        assert_eq!(fit(72 * g - 70 * g, 8, false, |n| one.bytes(n)), Ok(2));
        assert_eq!(
            fit(72 * g - 70 * g, 8, true, |n| one.bytes(n)),
            Err(NativeError::ParallelPastMemory)
        );
        // the reserve instead of a cap: 10 GiB free less an 8 GiB reserve
        assert_eq!(fit(10 * g - 8 * g, 8, false, |n| one.bytes(n)), Ok(2));
        // scratch counts: 2.5 GiB of room, 1 GiB of it scratch, holds one stream
        let scratch = Fake { stream: g, fixed: g };
        assert_eq!(fit(5 * g / 2, 8, false, |n| scratch.bytes(n)), Ok(1));
        assert_eq!(
            fit(g - 1, 8, false, |n| one.bytes(n)),
            Err(NativeError::NoStreamFits)
        );
        assert_eq!(fit(8 * g, 8, true, |n| one.bytes(n)), Ok(8));
        assert_eq!(fit(u64::MAX, 8, false, |n| one.bytes(n)), Ok(8)); // no room hook: as asked
    }

    /// Upstream: `native.zig:324  test "a fixed --parallel past a round's rows refuses, whatever the room"`.
    #[test]
    fn a_fixed_parallel_past_a_rounds_rows_refuses_whatever_the_room() {
        let g: u64 = 1 << 30;
        let one = Fake {
            stream: g,
            fixed: 0,
        };
        assert_eq!(
            fit(1024 * g, ROUND_ROWS + 1, true, |n| one.bytes(n)),
            Err(NativeError::ParallelPastRound)
        );
        assert_eq!(
            fit(1024 * g, ROUND_ROWS, true, |n| one.bytes(n)),
            Ok(ROUND_ROWS as usize)
        );
    }

    /// Upstream: `native.zig:331  test "Kolibri context: native capacity producer covers the logical limit and rejects overflow"`.
    #[test]
    fn kolibri_context_native_capacity_producer_covers_the_logical_limit_and_rejects_overflow() {
        let physical = positions(262144).unwrap();
        assert_eq!(physical, 263168);
        assert!(context::fits(physical, 262080, 64));
        assert_eq!(positions(usize::MAX), Err(NativeError::Overflow));
    }

    /// Port-added: paged policy and registry constants follow native.zig's host rules.
    #[test]
    fn port_added_registry_constants_and_pages_policy() {
        assert_eq!(MODEL_TYPE, "kolibri1");
        assert_eq!(CUDA_ALSO_MODEL_TYPES, ["kolibri1_1"]);
        assert_eq!(FORMATS, ["fp8-block"]);
        assert_eq!(DEFAULT_CONTEXT, 65536);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(PROMPT_ROWS, 8192);
        assert_eq!(SNAP_LOOKAHEAD, 0);
        const { assert!(TAKES_DRAFTER && EXPLAINS_OPEN) };
        assert_eq!(WINDOW_ROWS, 16);
        assert_eq!(ROUND_ROWS, 64);
        let o = Options::default();
        assert!(o.kv_pages && o.lanes == 8 && o.segments == 1);
        assert!(pages_on(o, None));
        assert!(!pages_on(o, Some("0")));
        let off = Options {
            kv_pages: false,
            ..o
        };
        assert!(!pages_on(off, Some("1")));
        assert_eq!(
            fit_first(0, |n| Fake { stream: 1, fixed: 0 }.bytes(n)),
            Err(NativeError::NoStreamFits)
        );
        assert_eq!(fit_first(10, |n| Fake { stream: 1, fixed: 0 }.bytes(n)), Ok(1));
    }
}
