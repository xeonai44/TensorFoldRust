//! Fixed reasons: a queued request's wait (the first three are the
//! server's codes), refusals, failures.
//!
//! Port of `zig/src/core/wait_reason.zig` (51 lines).

/// Why a queued request has not started: the hold its last admission
/// attempt met (upstream wait_reason.zig:5 Wait; the order is the wire code).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Wait {
    /// No lane is free, or nothing more specific held it yet.
    EngineBusy,
    /// The device is stale: a put-back has not reached it, so no reply starts.
    EngineUnavailable,
    /// Memory pressure holds admission to the streams already running.
    MemoryPressure,
    /// The family's planner waits for KV pool pages that running requests hold.
    KvPool,
    /// The family's planner waits for the memory floor; never counted as `memory_pressure`.
    MemoryFloor,
    /// The family's planner passes over a long prompt while others prefill.
    PrefillConcurrent,
    /// It waits for a cut another prompt is filling.
    PrefixCut,
    /// It waits for its disk state's read ahead.
    StateRead,
    /// Its caches' bytes do not fit the host's KV ledger now.
    LedgerBytes,
    /// The family's own pool has no room for it now.
    PoolRoom,
}

/// The values in order (`std.enums.values`).
pub const WAIT_VALUES: [Wait; 10] = [
    Wait::EngineBusy,
    Wait::EngineUnavailable,
    Wait::MemoryPressure,
    Wait::KvPool,
    Wait::MemoryFloor,
    Wait::PrefillConcurrent,
    Wait::PrefixCut,
    Wait::StateRead,
    Wait::LedgerBytes,
    Wait::PoolRoom,
];

/// A refusal by the code its client sees: the capacity codes, the engine's
/// 400, the admission flags' 429s (upstream wait_reason.zig:29 Refusal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Refusal {
    EngineBusy,
    EngineUnavailable,
    MemoryPressure,
    InvalidRequest,
    MaxInflightExceeded,
    MaxInflightPerKeyExceeded,
    AdmissionCapacityExceeded,
    RequestsPerSecondExceeded,
}

/// Ended failed with its own words, no refusal code: the host's four, its
/// planner's refusal, a stale device at submit (upstream wait_reason.zig:41
/// Failure).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Failure {
    BackendPrompt,
    BackendRound,
    LaneMemoryAlone,
    PromptTooLarge,
    PlannerRefused,
    EngineStale,
}

pub const WAITS: usize = 10;
pub const REFUSALS: usize = 8;
pub const FAILURES: usize = 6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_client_codes_lead_the_set_each_tag_at_its_own_index() {
        // upstream wait_reason.zig:47's test
        assert_eq!(WAITS, 10);
        for (i, r) in WAIT_VALUES.into_iter().enumerate() {
            assert_eq!(i, r as usize);
        }
        assert_eq!(format!("{:?}", WAIT_VALUES[2]).to_lowercase(), "memorypressure");
        assert_eq!(REFUSALS, 8);
        assert_eq!(FAILURES, 6);
    }
}
