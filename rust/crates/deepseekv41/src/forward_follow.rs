//! The forward's plan link: the leader's operation messages and a follower's
//! loop that runs them.
//!
//! Host part of `zig/src/families/deepseek_v41/forward_follow.zig` (384
//! lines): the operation numbers, the small operation constructors and the
//! follower's recoverable-refusal rule. The message send/follow loops drive
//! GPU `Forward` state and are skipped.

/// Upstream: `forward_follow.zig:10  pub const op_window`.
pub const OP_WINDOW: i64 = 1;
pub const OP_GREEDY: i64 = 2;
pub const OP_KEEP: i64 = 3;
pub const OP_STOP: i64 = 4;
pub const OP_DS_INGEST: i64 = 5;
pub const OP_DS_PROPOSE: i64 = 6;
pub const OP_PREFILL: i64 = 7;
/// 60: [op, ids...] the next prompt piece's ids for the coming prefill's
/// Engram read-ahead (`forward_follow.zig:18  pub const op_ahead`).
pub const OP_AHEAD: i64 = 60;
pub const OP_SESS_SAVE: i64 = 8;
pub const OP_SESS_RESTORE: i64 = 9;
pub const OP_RELEASE: i64 = 10;
pub const OP_DS_RESET: i64 = 11;
pub const OP_SAMPLE: i64 = 12;
pub const OP_SAMPLE_MANY: i64 = 13;
pub const OP_TREE_DROP: i64 = 20;
pub const OP_CED_FINISH: i64 = 44;
pub const OP_SESS_PROMPT: i64 = 45;
pub const OP_SESS_ADMIT: i64 = 48;
pub const OP_PF_MULTI: i64 = 52;
pub const OP_CED_MULTI: i64 = 53;
pub const OP_GRAMMAR: i64 = 28;
pub const OP_CALIB_MARK: i64 = 64;
pub const OP_CALIB_GATHER: i64 = 65;

/// `slots.zig:13  pub const op_rows`.
pub const SLOTS_OP_ROWS: i64 = 17;

/// The errors `recoverable` classifies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowError {
    MissingTritonVariant,
    PoolExhausted,
    CudaFailed,
    CudaContextLost,
    BackendFailed,
    PeerFailed,
    Timeout,
    Other,
}

impl FollowError {
    /// The upstream error's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            FollowError::MissingTritonVariant => "MissingTritonVariant",
            FollowError::PoolExhausted => "PoolExhausted",
            FollowError::CudaFailed => "CudaFailed",
            FollowError::CudaContextLost => "CudaContextLost",
            FollowError::BackendFailed => "BackendFailed",
            FollowError::PeerFailed => "PeerFailed",
            FollowError::Timeout => "Timeout",
            FollowError::Other => "Other",
        }
    }
}

/// `forward_follow.zig:18  pub fn dsResetOp`.
#[must_use]
pub fn ds_reset_op() -> [i64; 1] {
    [OP_DS_RESET]
}

/// `forward_follow.zig:178  pub fn dsIngestOp`.
#[must_use]
pub fn ds_ingest_op(start: u64, row0: u32, n: u32, avail: u32) -> [i64; 5] {
    [
        OP_DS_INGEST,
        start as i64,
        i64::from(row0),
        i64::from(n),
        i64::from(avail),
    ]
}

/// `forward_follow.zig:183  pub fn dsProposeOp`.
#[must_use]
pub fn ds_propose_op(anchor: u32, start: u64) -> [i64; 3] {
    [OP_DS_PROPOSE, i64::from(anchor), start as i64]
}

/// `forward_follow.zig:373  fn recoverable`: only agreed pre-launch pool
/// operations continue; device and transport errors remain fatal.
#[must_use]
pub fn recoverable(op: i64, err: FollowError) -> bool {
    if err == FollowError::MissingTritonVariant {
        return true;
    }
    if err != FollowError::PoolExhausted {
        return false;
    }
    matches!(op, OP_WINDOW | OP_PREFILL | OP_PF_MULTI | SLOTS_OP_ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `forward_follow.zig:374  test "follower refusals: only agreed
    /// pre-launch pool operations continue; device and transport errors remain
    /// fatal"`.
    #[test]
    fn follower_refusals_only_agreed_pre_launch_pool_operations_continue_device_and_transport_errors_remain_fatal() {
        for op in [OP_WINDOW, OP_PREFILL, OP_PF_MULTI, SLOTS_OP_ROWS] {
            assert!(recoverable(op, FollowError::PoolExhausted));
            for err in [
                FollowError::CudaFailed,
                FollowError::CudaContextLost,
                FollowError::BackendFailed,
                FollowError::PeerFailed,
                FollowError::Timeout,
            ] {
                assert!(!recoverable(op, err));
            }
        }
        assert!(!recoverable(OP_SESS_RESTORE, FollowError::PoolExhausted));
        assert!(!recoverable(9999, FollowError::PoolExhausted));
        assert!(recoverable(OP_WINDOW, FollowError::MissingTritonVariant));
    }
}
