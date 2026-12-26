//! Isolated Flash Next sessions sharing target rounds and MTP command buffers.
//!
//! Port of `zig/src/families/flashnext/backend.zig` (597 lines): the host batch
//! record defaults and its settlement policy fields. The shared verifier
//! round, session binding, prompt fill and snapshot callbacks need the Metal
//! engine/session runtime and stay gaps; upstream's recording-device
//! `Backend.verify`/`Backend.keep` equality test (`backend.zig:593`) is the
//! documented gap.

use crate::replay::MAXR;

/// The host-side batch counters and mode switches of upstream's `Backend`
/// (`backend.zig:30-60`), without the engine, sessions or GPU buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostRecord {
    pub window_count: u64,
    pub shared_count: u64,
    pub chain_drafts: bool,
    pub draft_calls: u64,
    pub draft_waits: u64,
    pub draft_seconds: f64,
    pub lone_handoffs: u64,
    pub sized: bool,
    /// reply tokens a session must hold at admission past the prompt
    pub grow: usize,
    pub moves: u64,
    pub serial_drafts: bool,
    pub overlap: bool,
    pub taps: bool,
}

impl Default for HostRecord {
    fn default() -> HostRecord {
        HostRecord {
            window_count: 0,
            shared_count: 0,
            chain_drafts: false,
            draft_calls: 0,
            draft_waits: 0,
            draft_seconds: 0.0,
            lone_handoffs: 0,
            sized: false,
            grow: usize::MAX,
            moves: 0,
            serial_drafts: false,
            overlap: true,
            taps: false,
        }
    }
}

/// Upstream: `backend.zig:62  Backend.init` capacity admission rule (the first
/// check before any session or buffer allocation).
///
/// # Errors
/// [`BackendError::BadBatchSlots`] when capacities are empty, exceed MAXR, or
/// speed-up mode is paired (upstream `backend.zig:63`).
pub fn admits_slots(capacities: &[usize], tp: bool) -> Result<(), BackendError> {
    if capacities.is_empty() || capacities.len() > MAXR || tp {
        return Err(BackendError::BadBatchSlots);
    }
    Ok(())
}

/// Upstream's session-capacity refusal (`error.BadBatchSlots`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    BadBatchSlots,
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadBatchSlots")
    }
}

impl std::error::Error for BackendError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the upstream `Backend` host record defaults and the
    /// one host-checkable part of `Backend.init` (bad slot capacities).
    #[test]
    fn host_record_defaults_and_slot_admission_match_the_batch_backend() {
        let r = HostRecord::default();
        assert_eq!(0, r.window_count);
        assert_eq!(0, r.shared_count);
        assert!(!r.chain_drafts);
        assert_eq!(usize::MAX, r.grow);
        assert!(r.overlap);
        assert!(!r.taps);
        assert!(!r.serial_drafts);
        assert_eq!(Ok(()), admits_slots(&[1024], false));
        assert_eq!(Err(BackendError::BadBatchSlots), admits_slots(&[], false));
        assert_eq!(
            Err(BackendError::BadBatchSlots),
            admits_slots(&[1; MAXR + 1], false)
        );
        assert_eq!(Err(BackendError::BadBatchSlots), admits_slots(&[1024], true));
    }
}
