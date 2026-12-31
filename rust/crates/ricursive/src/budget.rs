//! What a Ripple load on Metal may hold: the longest context Ripple's caches
//! fit, with an optional drafter ring.
//!
//! Port of `zig/src/families/ricursive/budget.zig` (57 lines).

use crate::config::{self, Config};
use crate::dflash2_config;
use crate::state;

/// One budget for every cache a load holds.
///
/// Upstream: `budget.zig:7  pub const Ledger` (re-exported from
/// `families/llama/budget.zig:24`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub limit: u64,
    pub held: u64,
}

impl Ledger {
    /// Whether `bytes` more fit now.
    ///
    /// Upstream: `llama/budget.zig:28  pub fn fits`.
    #[must_use]
    pub fn fits(&self, bytes: u64) -> bool {
        self.held + bytes <= self.limit
    }

    /// Take `bytes` (the caller has checked `fits`).
    ///
    /// Upstream: `llama/budget.zig:32  pub fn take`.
    pub fn take(&mut self, bytes: u64) {
        assert!(self.fits(bytes));
        self.held += bytes;
    }

    /// Give `bytes` back.
    ///
    /// Upstream: `llama/budget.zig:37  pub fn give`.
    pub fn give(&mut self, bytes: u64) {
        self.held -= bytes;
    }

    /// Bytes left.
    ///
    /// Upstream: `llama/budget.zig:41  pub fn left`.
    #[must_use]
    pub fn left(&self) -> u64 {
        self.limit - self.held
    }
}

/// The admission refusals (`error.LaneMemory`, and a host `prepare` refusal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitError {
    LaneMemory,
    PrepareFailed,
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmitError::LaneMemory => f.write_str("LaneMemory"),
            AdmitError::PrepareFailed => f.write_str("PrepareFailed"),
        }
    }
}

impl std::error::Error for AdmitError {}

/// What admission asks of the caller's cache plan: growth, kept-state trimming
/// and preparation (upstream `llama/budget.zig:47  pub fn admitStream`'s
/// `anytype h`). Methods default to a plan with no growth or kept states.
pub trait Admission {
    /// Bytes a growth copy needs during preparation.
    fn growth(&self) -> u64 {
        0
    }
    /// Shed up to `bytes` of kept states when the peak does not fit.
    fn shed(&mut self, _bytes: u64) {}
    /// Bytes the restore entry holds.
    fn restore_bytes(&self) -> u64 {
        0
    }
    /// Drop the restore entry.
    fn drop_restore(&mut self) {}
    /// Trim kept states to `bytes` of room.
    fn trim(&mut self, _bytes: u64) {}
    /// Allocate the stream's caches and growth copies.
    fn prepare(&mut self) -> Result<(), AdmitError> {
        Ok(())
    }
}

/// A stream's admission inside the limit: peak checked, kept states (and an
/// unfitting restore) trimmed, then made.
///
/// Upstream: `budget.zig:9  pub const admitStream` (re-exported from
/// `families/llama/budget.zig:47`).
///
/// # Errors
/// [`AdmitError::LaneMemory`] when the need and growth peak do not fit after
/// shedding; the plan's own `prepare` refusal, with `need` given back.
pub fn admit_stream<H: Admission>(l: &mut Ledger, need: u64, h: &mut H) -> Result<(), AdmitError> {
    let mut peak = h.growth();
    if !l.fits(need + peak) {
        h.shed(need + peak);
        peak = h.growth();
    }
    if !l.fits(need + peak) {
        return Err(AdmitError::LaneMemory);
    }
    let room = l.left() - need - peak;
    if h.restore_bytes() > room {
        h.drop_restore();
    }
    h.trim(room);
    l.take(need);
    if let Err(e) = h.prepare() {
        l.give(need);
        return Err(e);
    }
    Ok(())
}

/// A stream's ledger bytes from admission to release: its caches, and its
/// drafter ring if it drafts.
///
/// Upstream: `budget.zig:12  pub fn charge`.
#[must_use]
pub fn charge(c: &Config, capacity: usize, drafts: bool, ring: u64) -> u64 {
    state::cache_bytes(c, capacity) as u64 + if drafts { ring } else { 0 }
}

/// The longest context whose stream (its caches and logits row) fits in `bytes`,
/// at most `most`.
///
/// Upstream: `budget.zig:17  pub fn longest`.
#[must_use]
pub fn longest(c: &Config, bytes: u64, most: usize) -> usize {
    if state::cache_bytes(c, 2) as u64 > bytes {
        return 0;
    }
    let mut lo = 1usize;
    let mut hi = most;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if state::cache_bytes(c, mid + 1) as u64 <= bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The longest context whose first stream fits in `bytes` with its drafter ring
/// (`ring`; 0 without a drafter).
///
/// Upstream: `budget.zig:29  pub fn longestDrafted`.
#[must_use]
pub fn longest_drafted(c: &Config, bytes: u64, ring: u64, most: usize) -> usize {
    if ring > bytes {
        0
    } else {
        longest(c, bytes - ring, most)
    }
}

/// Device bytes one stream's drafter context takes (`Drafter.laneBytes`):
/// each drafter layer's ring rows of kv heads x 128 bf16 keys and values.
///
/// Upstream: `dflash2.zig:138  pub fn laneBytes`.
#[must_use]
pub fn drafter_lane_bytes(c: &dflash2_config::Config) -> usize {
    let mut n = 0usize;
    for l in 0..c.layers as usize {
        n += c.ring(l) as usize * c.kv_heads as usize * config::HEAD_DIM * 2 * 2;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `budget.zig:33  test "ricursive budget: a drafter's first ring bounds the context, C + D fits the window and C + D - 1 does not"`.
    #[test]
    fn ricursive_budget_a_drafters_first_ring_bounds_the_context_c_plus_d_fits_the_window_and_c_plus_d_1_does_not()
    {
        let c = config::parse(config::FIXTURE).unwrap();
        let dcfg = dflash2_config::parse(dflash2_config::FIXTURE, &c).unwrap();
        let ring = drafter_lane_bytes(&dcfg) as u64;
        let n = 262144usize;
        let caches_n = state::cache_bytes(&c, n + 1) as u64;
        assert_eq!(longest_drafted(&c, caches_n + ring, ring, n), n);
        assert!(longest_drafted(&c, caches_n + ring - 1, ring, n) < n);
        assert_eq!(longest_drafted(&c, caches_n, 0, n), n);
        assert!(longest_drafted(&c, caches_n - 1, 0, n) < n);
        assert_eq!(
            longest(&c, caches_n + ring - 1, n),
            longest_drafted(&c, caches_n + ring - 1, 0, n)
        );
        assert_eq!(longest_drafted(&c, ring - 1, ring, n), 0);
    }

    /// Upstream: `budget.zig:51  test "ricursive budget: a 262,144-token stream's caches fit 17 GiB, not 16"`.
    #[test]
    fn ricursive_budget_a_262144_token_streams_caches_fit_17_gib_not_16() {
        let c = config::parse(config::FIXTURE).unwrap();
        let gib = 1u64 << 30;
        assert!(longest(&c, 17 * gib, 1 << 20) >= 262144);
        assert!(longest(&c, 16 * gib, 1 << 20) < 262144);
        assert_eq!(longest(&c, 1 << 20, 1 << 20), 0);
    }

    /// Port-added: the charge adds a drafter ring only when drafting.
    #[test]
    fn port_added_charge_adds_a_drafter_ring_only_when_drafting() {
        let c = config::parse(config::FIXTURE).unwrap();
        let base = state::cache_bytes(&c, 4096) as u64;
        assert_eq!(charge(&c, 4096, false, 1234), base);
        assert_eq!(charge(&c, 4096, true, 1234), base + 1234);
    }
}
