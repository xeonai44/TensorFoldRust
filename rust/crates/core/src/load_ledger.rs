//! The shared data shapes of the load ledger: the groups a host publishes and
//! the producer seam a ledger implements.
//!
//! Extracted from `zig/src/core/load_ledger.zig` (the server's `load_ledger`
//! module keeps the ledger, its attach/detach epochs and its snapshots). Both
//! the server and the lane host publish the same groups, so they live here in
//! the common crate.

use crate::wait_reason as reasons;

use reasons::Failure;

/// How an engine holds its KV state: a window a lane, one page pool, or both.
///
/// Upstream: `load_ledger.zig:12  pub const Mode = enum { window, paged, mixed };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Window,
    Paged,
    Mixed,
}

/// The `requests` group: counts, queued prompt work and the host's lane
/// give-ups.
///
/// Upstream: `load_ledger.zig:15  pub const Requests = struct { ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requests {
    pub running: u32,
    pub waiting: u32,
    pub waiting_prompt_tokens: u64,
    /// Prompt tokens left in the passes filling now: 0 when none fills, `None`
    /// when one fills without progress.
    pub filling_left: Option<u64>,
    pub fill_unknown: bool,
    pub started: u64,
    pub requeued: u64,
    pub yields: u64,
    /// The queued requests by their stored wait reason: they sum to `waiting`.
    pub waiting_by_reason: [u32; reasons::WAITS],
    /// Requests the host took and ended failed, by reason.
    pub failures: [u64; reasons::FAILURES],
    /// Saved prefixes that could not be restored, so the request prefilled
    /// from zero and was served.
    pub restore_fallbacks: u64,
}

impl Default for Requests {
    /// Zig's field defaults (`load_ledger.zig:15`), notably
    /// `filling_left = 0` wrapped in `?u64` (`Some(0)`), not `None`.
    fn default() -> Self {
        Requests {
            running: 0,
            waiting: 0,
            waiting_prompt_tokens: 0,
            filling_left: Some(0),
            fill_unknown: false,
            started: 0,
            requeued: 0,
            yields: 0,
            waiting_by_reason: [0; reasons::WAITS],
            failures: [0; reasons::FAILURES],
            restore_fallbacks: 0,
        }
    }
}

impl Requests {
    /// The queued requests over every wait reason: `waiting` when each queued
    /// request holds one reason.
    ///
    /// Upstream: `load_ledger.zig:33  pub fn waitingTotal(r: Requests) u64`.
    pub fn waiting_total(&self) -> u64 {
        self.waiting_by_reason.iter().map(|&x| x as u64).sum()
    }
}

/// The `work` group: prompt and output tokens as they are computed, and the
/// engine time of their prompt calls.
///
/// Upstream: `load_ledger.zig:41  pub const Work = struct { ... }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub prefill_compute: u64,
    pub prefill_cache: u64,
    pub decode: u64,
    pub prefill_busy_ns: u64,
}

/// A page pool's census in tokens; `run` is `None` when the family needs no
/// contiguous run.
///
/// Upstream: `load_ledger.zig:44  pub const Pool = struct { ... }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pool {
    pub capacity: u64,
    pub available: u64,
    pub reclaimable: u64,
    pub promised: u64,
    pub run: Option<bool>,
}

/// The `capacity` group's host part; a paged mode also needs a published pool.
///
/// Upstream: `load_ledger.zig:47  pub const Capacity = struct { ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub mode: Mode,
    pub lanes_free: u32,
}

/// A host's handle on a ledger: the safe seam for upstream's
/// `load_ledger.zig:50  pub const Producer` (the ledger pointer and epoch stay
/// inside whoever implements it). A stale handle is dropped by the
/// implementation.
pub trait LoadProducer: Send + Sync {
    /// The host's groups (`None`: a group it does not fill).
    ///
    /// Upstream: `load_ledger.zig:55  pub fn publish`.
    fn publish(
        &self,
        requests: Option<Requests>,
        work: Option<Work>,
        capacity: Option<Capacity>,
    );

    /// The pool's census, from the thread that changed the pool.
    ///
    /// Upstream: `load_ledger.zig:66  pub fn publishPool`.
    fn publish_pool(&self, pool: Pool);
}

/// The host side's failure count index.
pub fn failure_index(why: Failure) -> usize {
    why as usize
}
