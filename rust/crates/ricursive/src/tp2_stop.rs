//! How a failure on one rank stops both: the parity tool's planted faults.
//!
//! Port of the host fault check of `zig/src/families/ricursive/tp2_stop.zig`
//! (`Fault`, `Fault.Stage`, `Fault.hit`). The CUDA `tp_watch` fatal path needs a
//! live TP process and is not part of this slice.

/// A failure the parity tool plants on one rank (its fault mode); a serve never
/// sets one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub rank: Option<usize>,
    pub at: Stage,
}

/// Before NCCL connects, after this rank's weights load (before the hello), or
/// in the first call's rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Start,
    Load,
    Call,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlantedFault;

impl std::fmt::Display for PlantedFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PlantedFault")
    }
}

impl std::error::Error for PlantedFault {}

impl Fault {
    /// Upstream: `tp2_stop.zig:13  pub fn hit`.
    ///
    /// # Errors
    /// [`PlantedFault`] on the planted rank and stage.
    pub fn hit(self, rank: usize, at: Stage) -> Result<(), PlantedFault> {
        if self.rank == Some(rank) && self.at == at {
            return Err(PlantedFault);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2_stop.zig:26  test "a planted fault fires on its own rank and stage only"`.
    #[test]
    fn a_planted_fault_fires_on_its_own_rank_and_stage_only() {
        let f = Fault {
            rank: Some(1),
            at: Stage::Load,
        };
        assert_eq!(f.hit(1, Stage::Load), Err(PlantedFault));
        f.hit(0, Stage::Load).unwrap();
        f.hit(1, Stage::Start).unwrap();
        f.hit(1, Stage::Call).unwrap();
        let none = Fault::default();
        for at in [Stage::Start, Stage::Load, Stage::Call] {
            for r in 0..2 {
                none.hit(r, at).unwrap();
            }
        }
    }
}
