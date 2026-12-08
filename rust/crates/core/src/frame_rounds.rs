//! Bounded frame work shared by generation backends; one ready lane
//! advances at each round boundary.
//!
//! Port of `zig/src/core/frame_rounds.zig` (64 lines).

/// The lanes a queue holds at most.
pub const CAPACITY: usize = 8;

/// What a lane is doing in the round.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Free,
    Prompt,
    Frame,
}

/// One lane's turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub lane: usize,
    pub stage: Stage,
    pub cancelled: bool,
}

/// The bad lane count (upstream's `error.BadLaneCount`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadLaneCount;

impl std::fmt::Display for BadLaneCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLaneCount")
    }
}

impl std::error::Error for BadLaneCount {}

/// The busy refusal (upstream's `error.Busy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy;

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Busy")
    }
}

impl std::error::Error for Busy {}

/// The round queue over the lanes (upstream frame_rounds.zig:7 Queue).
#[derive(Clone, Debug)]
pub struct Queue {
    pub stages: [Stage; CAPACITY],
    pub cancelled: [bool; CAPACITY],
    pub cursor: usize,
    pub lanes: usize,
}

impl Queue {
    /// A queue serving `lanes` (1 to the capacity) (upstream
    /// frame_rounds.zig:13 init).
    pub fn init(lanes: usize) -> Result<Queue, BadLaneCount> {
        if lanes == 0 || lanes > CAPACITY {
            return Err(BadLaneCount);
        }
        Ok(Queue {
            stages: [Stage::Free; CAPACITY],
            cancelled: [false; CAPACITY],
            cursor: 0,
            lanes,
        })
    }

    /// The first free lane, now a prompt (upstream frame_rounds.zig:19
    /// admit).
    pub fn admit(&mut self) -> Result<usize, Busy> {
        for (lane, stage) in self.stages[..self.lanes].iter().enumerate() {
            if *stage == Stage::Free {
                self.stages[lane] = Stage::Prompt;
                self.cancelled[lane] = false;
                return Ok(lane);
            }
        }
        Err(Busy)
    }

    /// The next ready lane, advancing the cursor (upstream
    /// frame_rounds.zig:28 next).
    #[allow(clippy::should_implement_trait)] // upstream's name; the Iterator form below delegates
    pub fn next(&mut self) -> Option<Work> {
        for _ in 0..self.lanes {
            let lane = self.cursor;
            self.cursor = (lane + 1) % self.lanes;
            if self.stages[lane] != Stage::Free {
                return Some(Work {
                    lane,
                    stage: self.stages[lane],
                    cancelled: self.cancelled[lane],
                });
            }
        }
        None
    }

    /// The ready rounds as an iterator (the std trait's form of `next`).
    pub fn rounds(&mut self) -> Rounds<'_> {
        Rounds { q: self }
    }

    /// The lane is free again (upstream frame_rounds.zig:38 release).
    pub fn release(&mut self, lane: usize) {
        self.stages[lane] = Stage::Free;
        self.cancelled[lane] = false;
    }
}

/// The ready rounds, one `Queue::next` a step.
pub struct Rounds<'a> {
    q: &'a mut Queue,
}

impl Iterator for Rounds<'_> {
    type Item = Work;
    fn next(&mut self) -> Option<Work> {
        self.q.next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_and_more_requests_share_prompt_and_frame_rounds_cancellation_and_reuse() {
        // upstream frame_rounds.zig:43's test
        for n in [4usize, 8] {
            let mut q = Queue::init(n).unwrap();
            for i in 0..n {
                assert_eq!(q.admit(), Ok(i));
            }
            assert_eq!(q.admit(), Err(Busy));
            for i in 0..n {
                let w = q.next().expect("ready");
                assert_eq!(w.lane, i);
                assert_eq!(w.stage, Stage::Prompt);
                q.stages[i] = Stage::Frame;
            }
            q.cancelled[1] = true;
            for i in 0..n {
                let w = q.next().expect("ready");
                assert_eq!(w.lane, i);
                assert_eq!(w.cancelled, i == 1);
                q.release(i);
            }
            assert!(q.next().is_none());
            assert_eq!(q.admit(), Ok(0));
            assert!(!q.next().expect("ready").cancelled);
        }
    }
}
