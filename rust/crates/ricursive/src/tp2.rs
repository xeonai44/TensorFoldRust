//! Ripple (model_type ricursive) on two GB10s (sm_121, --tp 2): placement weight
//! share and hello agreement.
//!
//! Port of the host pure helpers of `zig/src/families/ricursive/tp2.zig`
//! (`share`, `admit` and `agree` with `Header`/`Op.hello`). Directory scans,
//! placement admission and the TP session need a device/filesystem and are not
//! part of this slice.

/// Plan-link ops of the two-rank forward: stop, rows, prompt, kept states,
/// hello, a drafter's calls.
///
/// Upstream: `tp2_forward.zig:61  pub const Op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Op {
    Stop = 0,
    Rows = 1,
    Prompt = 2,
    Save = 3,
    Restore = 4,
    Drop = 5,
    Copy = 6,
    Hello = 7,
    Taps = 8,
    DraftOpen = 9,
    DraftAbsorb = 10,
    DraftHold = 11,
}

/// Rank 0's plan header fields the hello check reads.
///
/// Upstream: `tp2_forward.zig:64  pub const Header` (the hello-relevant fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub op: i32,
    pub n: i32,
    pub p0: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpError {
    RicursiveRequiresSm121,
    RicursiveNeedsTwoRanks,
    RicursiveRankPastWorld,
    RicursiveRanksDisagree,
}

impl std::fmt::Display for TpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TpError {}

/// Bytes this rank's weights take: its share of the cut matrices, plus the bf16
/// embedding every rank holds whole.
///
/// Upstream: `tp2.zig:23  fn share`.
#[must_use]
pub fn share(total: u64, whole: u64, world: usize) -> u64 {
    if total < whole {
        return total;
    }
    (total - whole) / world as u64 + whole
}

/// What has been validated: sm_121 (GB10) at exactly two ranks; every other SM
/// or rank count is refused by name.
///
/// Upstream: `tp2_forward.zig:32  pub fn admit`.
///
/// # Errors
/// [`TpError`] naming the refusal.
pub fn admit(sm: Option<u32>, world: usize, rank: usize) -> Result<(), TpError> {
    if sm.is_some_and(|sm| sm != 121) {
        return Err(TpError::RicursiveRequiresSm121);
    }
    if world != 2 {
        return Err(TpError::RicursiveNeedsTwoRanks);
    }
    if rank >= world {
        return Err(TpError::RicursiveRankPastWorld);
    }
    Ok(())
}

/// Both ranks' hello words, which each rank checks alike: a hello from each,
/// with the same slots and context.
///
/// Upstream: `tp2_forward.zig:39  pub fn agree`.
///
/// # Errors
/// [`TpError::RicursiveRanksDisagree`] on any mismatch.
pub fn agree(both: [Header; 2]) -> Result<(), TpError> {
    for h in both {
        if h.op != Op::Hello as i32 || h.n != both[0].n || h.p0 != both[0].p0 {
            return Err(TpError::RicursiveRanksDisagree);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2.zig:41  test "ricursive weight share: the cut part halves, the embedding stays whole"`.
    #[test]
    fn ricursive_weight_share_the_cut_part_halves_the_embedding_stays_whole() {
        assert_eq!(share(1000, 2000, 2), 1000);
        assert_eq!(share(1000, 200, 2), 600);
    }

    /// Upstream: `tp2.zig:46  test "ricursive two-rank admission: sm_121 at exactly two ranks"`.
    #[test]
    fn ricursive_two_rank_admission_sm_121_at_exactly_two_ranks() {
        admit(Some(121), 2, 0).unwrap();
        admit(Some(121), 2, 1).unwrap();
        for sm in [80u32, 86, 89, 90, 100, 120] {
            assert_eq!(
                admit(Some(sm), 2, 0),
                Err(TpError::RicursiveRequiresSm121)
            );
        }
        for w in [0usize, 1, 3, 4, 8] {
            assert_eq!(
                admit(Some(121), w, 0),
                Err(TpError::RicursiveNeedsTwoRanks)
            );
        }
        assert_eq!(
            admit(Some(121), 2, 2),
            Err(TpError::RicursiveRankPastWorld)
        );
        admit(None, 2, 1).unwrap();
        assert_eq!(admit(None, 1, 0), Err(TpError::RicursiveNeedsTwoRanks));
    }

    /// Upstream: `tp2.zig:56  test "ricursive hello: both ranks refuse unless each sent a hello with the same slots and context"`.
    #[test]
    fn ricursive_hello_both_ranks_refuse_unless_each_sent_a_hello_with_the_same_slots_and_context() {
        let h = Header {
            op: Op::Hello as i32,
            n: 2,
            p0: 4096,
        };
        agree([h, h]).unwrap();
        for x in [
            Header { n: 3, ..h },
            Header { p0: 8192, ..h },
            Header { op: 0, ..h },
        ] {
            assert_eq!(agree([h, x]), Err(TpError::RicursiveRanksDisagree));
            assert_eq!(agree([x, h]), Err(TpError::RicursiveRanksDisagree));
        }
    }
}
