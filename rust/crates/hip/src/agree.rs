//! What a tensor-parallel group's ranks agree on: what they run at join,
//! each startup step, each round's graph vote.
//!
//! Port of `zig/src/hip/agree.zig` (138 lines).

use std::fmt;

/// What a rank runs; every rank's must equal rank 0's (paths may differ,
/// contents may not).
///
/// Upstream: `agree.zig:6  pub const Identity`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    /// sha256 of the executable: the collective schedule is its code.
    pub program: [u8; 32],
    /// sha256 of the checkpoint's config.json.
    pub config: [u8; 32],
    /// sha256 of the weight index and each shard's size, header and sampled
    /// tensor bytes.
    pub weights: [u8; 32],
}

/// What a rank's join can differ in from rank 0's, in the order they are
/// compared.
///
/// Upstream: `agree.zig:16  pub const Field`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Field {
    #[default]
    Layout,
    World,
    Rank,
    Gpu,
    Rccl,
    Program,
    Config,
    Weights,
}

impl Field {
    /// The refusal's words for it.
    ///
    /// Upstream: `agree.zig:27  pub fn what`.
    pub fn what(self) -> &'static str {
        match self {
            Field::Layout => "join handshake (another TensorFold build)",
            Field::World => "--tp (the ranks were started with different world sizes)",
            Field::Rank => "--rank (outside the world, or given to two ranks)",
            Field::Gpu => "GPU (a group needs one kind of GPU)",
            Field::Rccl => "RCCL version",
            Field::Program => "executable (run the same build on every rank)",
            Field::Config => "config.json",
            Field::Weights => "weights (the shards' headers or sampled tensor bytes)",
        }
    }
}

/// The rank whose join differs from rank 0's, and in what (filled when a
/// join fails with `RanksDiffer`).
///
/// Upstream: `agree.zig:42  pub const Fault`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub field: Field,
    pub rank: u32,
}

/// A startup step's outcome on one rank: two values, or why it cannot go on
/// (the first 96 bytes).
///
/// Upstream: `agree.zig:45  pub const Step`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub refused: u32,
    pub len: u32,
    pub values: [u64; 2],
    pub why: [u8; 96],
}

impl Default for Step {
    fn default() -> Step {
        Step {
            refused: 0,
            len: 0,
            values: [0, 0],
            why: [0; 96],
        }
    }
}

impl Step {
    /// A successful step with its values.
    ///
    /// Upstream: `agree.zig:51  pub fn ok`.
    pub fn ok(values: [u64; 2]) -> Step {
        Step {
            values,
            ..Step::default()
        }
    }

    /// A refused step carrying the first 96 bytes of `why`.
    ///
    /// Upstream: `agree.zig:55  pub fn refuse`.
    pub fn refuse(why: &[u8]) -> Step {
        let mut s = Step {
            refused: 1,
            ..Step::default()
        };
        s.len = why.len().min(s.why.len()) as u32;
        s.why[..s.len as usize].copy_from_slice(&why[..s.len as usize]);
        s
    }
}

/// Every rank's verdict on a step: the values combined, or the first rank
/// (in rank order) that refused and why.
///
/// Upstream: `agree.zig:64  pub const Verdict`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub refused: u32,
    pub rank: u32,
    pub values: [u64; 2],
    pub len: u32,
    pub pad: u32,
    pub why: [u8; 96],
}

impl Default for Verdict {
    fn default() -> Verdict {
        Verdict {
            refused: 0,
            rank: 0,
            values: [0, 0],
            len: 0,
            pad: 0,
            why: [0; 96],
        }
    }
}

impl Verdict {
    /// The refusal text, the first 96 bytes at most.
    ///
    /// Upstream: `agree.zig:72  pub fn reason`.
    pub fn reason(&self) -> &[u8] {
        &self.why[..(self.len as usize).min(self.why.len())]
    }
}

/// How a step's values combine: rank 0's (what it was asked for), or the
/// least over the ranks (what every rank fits).
///
/// Upstream: `agree.zig:78  pub const How`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    First,
    Least,
}

/// The verdict on `steps`, one per rank in rank order: the first refusal
/// stands for every rank.
///
/// Upstream: `agree.zig:81  pub fn combine`.
///
/// # Panics
/// When `steps` is empty (upstream indexes `steps[0]` too).
pub fn combine(steps: &[Step], how: How) -> Verdict {
    for (r, s) in steps.iter().enumerate() {
        if s.refused != 0 {
            return Verdict {
                refused: 1,
                rank: r as u32,
                len: s.len,
                why: s.why,
                ..Verdict::default()
            };
        }
    }
    let mut v = Verdict {
        values: steps[0].values,
        ..Verdict::default()
    };
    if how == How::Least {
        for s in &steps[1..] {
            v.values[0] = v.values[0].min(s.values[0]);
            v.values[1] = v.values[1].min(s.values[1]);
        }
    }
    v
}

/// A rank's word on a round it recorded: every rank replays, every rank runs
/// it eagerly, or every rank stops.
///
/// Upstream: `agree.zig:97  pub const Vote`.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vote {
    Declined = 0,
    Kept = 1,
    Failed = 2,
}

/// The round's outcome on every rank from each rank's vote: one failure
/// stops all, one decline runs all eagerly.
///
/// Upstream: `agree.zig:100  pub fn tally`.
pub fn tally(votes: &[u64]) -> Vote {
    let mut all = Vote::Kept;
    for &v in votes {
        match v {
            1 => {}
            0 => all = Vote::Declined,
            _ => return Vote::Failed,
        }
    }
    all
}

impl fmt::Display for Field {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.what())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors agree.zig:112: a step's verdict is rank 0's values, the least
    /// of each, or the first refusal by rank.
    #[test]
    fn a_steps_verdict_is_rank_zero_least_or_first_refusal() {
        let steps = [Step::ok([8, 30]), Step::ok([6, 40]), Step::ok([7, 20])];
        assert_eq!(combine(&steps, How::First).values, [8, 30]);
        assert_eq!(combine(&steps, How::Least).values, [6, 20]);
        assert_eq!(combine(&steps, How::Least).refused, 0);

        let two = [
            Step::ok([1, 1]),
            Step::refuse(b"--parallel 4 needs 9.5 GiB"),
            Step::refuse(b"later"),
        ];
        let v = combine(&two, How::Least);
        assert_eq!(v.refused, 1);
        assert_eq!(v.rank, 1);
        assert_eq!(v.reason(), b"--parallel 4 needs 9.5 GiB");

        let text = [b'x'; 200];
        let long = Step::refuse(&text);
        assert_eq!(long.len, 96);
    }

    /// Mirrors agree.zig:127: a round's votes -- all kept replays, a decline
    /// runs eagerly, a failure or an unknown word stops every rank.
    #[test]
    fn a_rounds_votes_kept_declined_failed_or_unknown() {
        assert_eq!(tally(&[1, 1, 1, 1]), Vote::Kept);
        assert_eq!(tally(&[1, 0, 1, 1]), Vote::Declined);
        assert_eq!(tally(&[0, 1, 2, 1]), Vote::Failed);
        assert_eq!(tally(&[1, 7]), Vote::Failed);
    }

    /// Mirrors agree.zig:134: the wire layouts keep their sizes.
    #[test]
    fn the_wire_layouts_keep_their_sizes() {
        assert_eq!(std::mem::size_of::<Identity>(), 96);
        assert_eq!(std::mem::size_of::<Step>(), 120);
        assert_eq!(std::mem::size_of::<Verdict>(), 128);
    }
}
