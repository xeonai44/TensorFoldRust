//! Engine readiness and status values, read without entering a device
//! context.
//!
//! Port of `zig/src/core/engine_status.zig` (153 lines). The nested Zig
//! declarations are flat Rust types; the type-erased callback handles keep
//! their fn-pointer shape, and calling one needs no `unsafe` (Rust ABI).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

/// Set by a host whose teardown kept GPU backing after an incomplete command
/// buffer: the server exits without freeing.
///
/// Upstream: `engine_status.zig:5  pub var retained_backing`.
pub static RETAINED_BACKING: AtomicBool = AtomicBool::new(false);

/// Set or clear the retained-backing flag.
pub fn set_retained_backing(retained: bool) {
    RETAINED_BACKING.store(retained, Ordering::Release);
}

/// Whether GPU backing was retained.
pub fn retained_backing() -> bool {
    RETAINED_BACKING.load(Ordering::Acquire)
}

/// Thread-safe backend readiness; no GPU context or blocking device work is
/// allowed on HTTP threads.
///
/// Upstream: `engine_status.zig:8  pub const HealthSource`.
#[derive(Clone, Copy, Debug)]
pub struct HealthSource {
    pub ctx: *mut c_void,
    pub read: fn(*mut c_void) -> bool,
    pub reason: Option<fn(*mut c_void) -> Option<&'static str>>,
    pub stop: Option<fn(*mut c_void) -> Option<&'static str>>,
}

impl HealthSource {
    /// The backend's readiness.
    pub fn is_healthy(&self) -> bool {
        (self.read)(self.ctx)
    }

    /// Why it is not ready, if the backend says.
    pub fn reason(&self) -> Option<&'static str> {
        self.reason.and_then(|f| f(self.ctx))
    }

    /// Why it was stopped, if the backend says.
    pub fn stop(&self) -> Option<&'static str> {
        self.stop.and_then(|f| f(self.ctx))
    }
}

/// A backend's SSD-expert cache counts, copied by its engine thread; read
/// under a lane host's lock, never the arena.
///
/// Upstream: `engine_status.zig:16  pub const FsrSource`.
#[derive(Clone, Copy, Debug)]
pub struct FsrSource {
    pub ctx: *mut c_void,
    pub read: fn(*mut c_void) -> Option<FsrCache>,
}

impl FsrSource {
    /// The copied counts.
    pub fn read(&self) -> Option<FsrCache> {
        (self.read)(self.ctx)
    }
}

/// A backend's memory counts.
///
/// Upstream: `engine_status.zig:22  pub const Memory`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub active: u64,
    pub cache: u64,
    pub peak: u64,
    pub pinned: u64,
    pub limit: Option<u64>,
}

/// A backend's own memory counts for the lane host; read from HTTP threads, so
/// it must not touch the GPU.
///
/// Upstream: `engine_status.zig:24  pub const MemorySource`.
#[derive(Clone, Copy, Debug)]
pub struct MemorySource {
    pub ctx: Option<*mut c_void>,
    pub read: fn(Option<*mut c_void>, bool) -> Option<Memory>,
}

impl MemorySource {
    /// The counts, optionally resetting the peak.
    pub fn read(&self, reset_peak: bool) -> Option<Memory> {
        (self.read)(self.ctx, reset_peak)
    }
}

/// One prompt-cache entry as the status shows it.
///
/// Upstream: `engine_status.zig:60  pub const EntryView`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryView {
    /// The name stem: the `.st` file's name on a disk tier.
    pub id: [u8; 16],
    pub at: u32,
    pub bytes: u64,
    pub shared: bool,
    pub branched: bool,
    pub borrowers: u32,
    pub last_access_ms: i64,
    pub created_at_ms: i64,
    pub hits: u64,
}

/// The prompt cache's copied snapshot.
///
/// Upstream: `engine_status.zig:42  pub const PromptCache`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptCache {
    pub states: u64,
    pub miss_reasons: [u64; MISS_REASON_NAMES.len()],
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub kept: u64,
    pub evicted: u64,
    pub refused: u64,
    pub failed: u64,
    pub budget_bytes: u64,
    pub spare_bytes: u64,
    pub hold: bool,
    pub last_access_ms: i64,
    pub entries: [EntryView; 64],
    pub entry_count: u64,
}

/// The miss reasons' fixed names, in the enum's order: bounded labels, no
/// request value becomes one.
pub const MISS_REASON_NAMES: [&str; 17] = [
    "none",
    "cold",
    "too_short",
    "prompt_changed",
    "reply_changed",
    "image_changed",
    "frame_changed",
    "rows_changed",
    "ends_inside",
    "off_grid",
    "between_marks",
    "evicted",
    "shed",
    "expired",
    "cleared",
    "not_kept",
    "restore_failed",
];

impl Default for PromptCache {
    fn default() -> Self {
        PromptCache {
            states: 0,
            miss_reasons: [0; MISS_REASON_NAMES.len()],
            bytes: 0,
            hits: 0,
            misses: 0,
            kept: 0,
            evicted: 0,
            refused: 0,
            failed: 0,
            budget_bytes: 0,
            spare_bytes: 0,
            hold: false,
            last_access_ms: 0,
            entries: [EntryView::default(); 64],
            entry_count: 0,
        }
    }
}

/// The disk tier's copied snapshot.
///
/// Upstream: `engine_status.zig:63  pub const DiskCache`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DiskCache {
    pub states: u64,
    pub held_bytes: u64,
    pub cap_bytes: u64,
    pub daily_cap_bytes: u64,
    pub queue_len: u64,
    pub read_rate_bps: f64,
    pub read_ms_last: f64,
    pub read_ms_ema: f64,
    pub write_ms_last: f64,
    pub write_ms_ema: f64,
    /// Fixed-bucket histogram percentiles (0: no reads yet).
    pub read_ms_p50: f64,
    pub read_ms_p95: f64,
    pub write_ms_p50: f64,
    pub write_ms_p95: f64,
    /// Wall-clock ms since epoch of the last disk read (0: none).
    pub last_read_ms: i64,
    /// Wall-clock ms since epoch of the last disk write (0: none).
    pub last_write_ms: i64,
    pub written_bytes: u64,
    pub read_bytes: u64,
    pub reads: u64,
    pub writes: u64,
    pub skipped: u64,
    pub failed: u64,
    pub evicted: u64,
    pub verified: u64,
    pub differed: u64,
    /// Learned saves that waited for staging, a job slot or a same-name write.
    pub waited: u64,
    pub failure_count: u64,
    pub last_error: String,
    pub admission_retry_at: u64,
    pub imprint_states: u64,
    pub imprint_bytes: u64,
    pub prefetch_made: u64,
    pub prefetch_used: u64,
    pub prefetch_freed: u64,
    pub prefetch_failed: u64,
    pub prefetch_cancelled: u64,
    pub prefetch_timeouts: u64,
    pub prefetch_held_reads: u64,
    pub prefetch_held_bytes: u64,
}

/// The FSR SSD-expert cache's copied snapshot.
///
/// Upstream: `engine_status.zig:109  pub const FsrCache`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FsrCache {
    pub io_bytes: u64,
    pub io_calls: u64,
    pub io_size_checks: u64,
    pub io_logical_bytes: u64,
    pub demand_misses: u64,
    pub forecast_misses: u64,
    pub demand_keys: u64,
    pub unique_demand_keys: u64,
    pub worker_joins: u64,
    pub cancelled_forecasts: u64,
    pub occupancy: u64,
    pub capacity: u64,
    pub cache_hits: u64,
    pub evictions: u64,
}

/// A backend's own counts struct, which fills an [`FsrCache`] field by field
/// (Zig reflects over the names; Rust needs the impl where that struct lives).
pub trait Counts {
    /// This cache's fields from the backend's counts.
    fn fsr_cache(&self) -> FsrCache;
}

/// Everything the status shows.
///
/// Upstream: `engine_status.zig:33  pub const Status`.
#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub healthy: bool,
    pub failure: Option<&'static str>,
    pub stop: Option<&'static str>,
    /// Engine-thread publication; all retained states, including long-message
    /// interior cuts and spare storage.
    pub prompt_cache: Option<PromptCache>,
    /// The disk tier's copied snapshot: None when the host keeps none.
    pub disk: Option<DiskCache>,
    /// The FSR SSD-expert cache's copied snapshot: None when FSR is off.
    pub fsr: Option<FsrCache>,
    /// Requests in prefill or decode, and those waiting for a lane.
    pub running: u32,
    pub waiting: u32,
    pub decode_tokens_per_second: f64,
    pub prefill_tokens_per_second: f64,
    /// Requests that gave a lane up to a later one; None when not counted.
    pub preemptions: Option<u64>,
    pub warming: bool,
    /// Live streams written to the caller's buffer: tokens each holds.
    pub streams: usize,
    /// Generated tokens held by live streams, excluding their prompts.
    pub generation_tokens: u64,
    /// Filling prompts' total tokens and those still to prefill (None: no
    /// prompt is going in).
    pub fill_prompt_tokens: Option<u32>,
    pub fill_tokens_left: Option<u32>,
    /// A prompt pass is running whose backend reports no `fill_at`: the totals
    /// stay None rather than guessed.
    pub fill_unknown: bool,
    /// Changes whenever the filling set does: a reader pairs its drain samples
    /// with one fill.
    pub fill_run: u64,
}

impl Default for Status {
    fn default() -> Self {
        Status {
            healthy: true,
            failure: None,
            stop: None,
            prompt_cache: None,
            disk: None,
            fsr: None,
            running: 0,
            waiting: 0,
            decode_tokens_per_second: 0.0,
            prefill_tokens_per_second: 0.0,
            preemptions: None,
            warming: false,
            streams: 0,
            generation_tokens: 0,
            fill_prompt_tokens: None,
            fill_tokens_left: None,
            fill_unknown: false,
            fill_run: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy(_: *mut c_void) -> bool {
        false
    }
    fn reason(_: *mut c_void) -> Option<&'static str> {
        Some("overheated")
    }
    fn no_stop(_: *mut c_void) -> Option<&'static str> {
        None
    }

    /// Upstream has no walks for this file; these pin the defaults, the source
    /// handles and the retained-backing flag.
    #[test]
    fn the_defaults_and_the_source_handles() {
        let s = Status::default();
        assert!(s.healthy);
        assert_eq!(s.failure, None);
        assert_eq!(s.preemptions, None);
        assert_eq!(s.fill_run, 0);
        assert_eq!(s.prompt_cache, None);
        let pc = PromptCache::default();
        assert_eq!(pc.miss_reasons, [0; MISS_REASON_NAMES.len()]);
        assert_eq!(pc.entries[63], EntryView::default());
        assert_eq!(DiskCache::default().last_error, "");
        assert_eq!(FsrCache::default().capacity, 0);
        assert_eq!(Memory::default().limit, None);

        let mut ctx = 0u8;
        let source = HealthSource {
            ctx: &mut ctx as *mut u8 as *mut c_void,
            read: healthy,
            reason: Some(reason),
            stop: Some(no_stop),
        };
        assert!(!source.is_healthy());
        assert_eq!(source.reason(), Some("overheated"));
        assert_eq!(source.stop(), None);
        assert!(!retained_backing());
        set_retained_backing(true);
        assert!(retained_backing());
        set_retained_backing(false);
    }
}
