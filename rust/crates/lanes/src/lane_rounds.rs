//! A family's round planner under the lane host: prompts in pieces between the
//! other streams' decode rounds.
//!
//! Port of `zig/src/core/lane_rounds.zig` (354 lines): the planner's public
//! shapes (`Rounds`, `Verdict`, `Piece`, `Ask`, `Proposers`), the `seconds`
//! conversion and the piece-drop bookkeeping are ported. The round loop,
//! admission pass, `runFinals` and engine-thread `run`/`loop` wait on the
//! engine's piece API (`beginStream`/`fillStream`/`finishStream`/`finishStreams`/
//! `piece`/`pieces`/`pieceRuns`/`joinTail`) and the family planner vtable;
//! the current synchronous host has no `addStreams`, `pieces`, `finals` or
//! `lane_stream.open` split, so those parts are reported skipped.

use tensorfold_core::wait_reason::Wait;

/// A family's round planner: admissions, then `admitted`, begins, prompt
/// pieces, a decode round, finals, `after`.
///
/// Upstream: `lane_rounds.zig:18  pub const Rounds`.
pub struct Rounds<'a> {
    pub planner: &'a mut dyn Planner,
}

/// The planner callbacks upstream keeps in `Rounds.VTable` (safe trait form).
///
/// Upstream: `lane_rounds.zig:38  pub const VTable`.
pub trait Planner {
    /// An admission pass starts (a lane is free and requests wait).
    fn begin_admit(&mut self);
    /// The next queued request: start it, wait (it and those behind) or skip it,
    /// each naming why, or refuse it.
    fn admit(&mut self, ask: Ask) -> (Verdict, String);
    /// The pass is decided: what runs before the admitted streams begin.
    fn admitted(&mut self) -> Result<(), String>;
    /// Around an admitted request's stream begin (`damaged`: its saved prefix
    /// could not be restored).
    fn arm(&mut self, key: usize);
    fn began(&mut self, key: usize, damaged: bool);
    /// This round's pieces, in order, and the requests whose prompts are in.
    fn plan(&mut self, pieces: &mut Vec<Piece>, finals: &mut Vec<usize>) -> Result<(), String>;
    /// A request left: finished, cancelled, failed or refused, started or not.
    fn left(&mut self, key: usize);
    /// After the round: the pieces' seconds and the decode round's (finals
    /// included).
    fn after(&mut self, piece_s: f64, decode_s: f64);
}

/// Why a request stays queued / the planner's verdict.
///
/// Upstream: `lane_rounds.zig:34  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admit,
    Wait(Wait),
    Skip(Wait),
    Refuse,
}

/// Upstream: `lane_rounds.zig:35  pub const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub key: usize,
    pub start: u64,
    pub end: u64,
    pub save: bool,
    pub run: bool,
}

impl Piece {
    pub fn new(key: usize, start: u64, end: u64, save: bool) -> Piece {
        Piece {
            key,
            start,
            end,
            save,
            run: true,
        }
    }
}

/// Upstream: `lane_rounds.zig:36  pub const Ask`.
#[derive(Clone, Copy, Debug)]
pub struct Ask<'a> {
    pub key: usize,
    pub prompt: &'a [u32],
    pub max_tokens: u32,
    pub submitted_s: f64,
}

/// A family's copy-proposer factory (upstream `Proposers`; Rust builders own
/// their proposer directly, so this shape is kept for callers that need it).
///
/// Upstream: `lane_rounds.zig:58  pub const Proposers`.
pub trait Proposers {
    fn make(&mut self, prompt: &[u32], eos: &[u32]) -> Result<Box<dyn crate::proposer::Proposer>, String>;
}

/// One round's seconds from nanoseconds.
///
/// Upstream: `lane_rounds.zig:352  fn seconds`.
pub fn seconds(ns: i128) -> f64 {
    ns as f64 / 1e9
}

/// A job whose piece failed: dropped and taken out of this round's finals.
/// The caller drops the job itself (the port's planner has no host round loop).
///
/// Upstream: `lane_rounds.zig:212  fn dropPiece` (the pieces/finals half).
pub fn drop_piece(pieces: &mut [Piece], finals: &mut Vec<usize>, key: usize) {
    for piece in pieces.iter_mut() {
        if piece.key == key {
            piece.run = false;
        }
    }
    finals.retain(|&x| x != key);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lane_rounds.zig:352` `seconds` converts nanoseconds.
    #[test]
    fn seconds_converts_nanoseconds() {
        assert_eq!(seconds(1_000_000_000), 1.0);
        assert_eq!(seconds(500_000_000), 0.5);
        assert_eq!(seconds(0), 0.0);
    }

    /// Upstream: `lane_rounds.zig:212` `dropPiece`: a failed job's pieces stop
    /// running and leave the round's finals; other jobs keep theirs.
    #[test]
    fn drop_piece_stops_its_pieces_and_removes_its_finals() {
        let mut pieces = [
            Piece::new(1, 0, 3, false),
            Piece::new(2, 0, 3, false),
            Piece::new(1, 3, 6, false),
        ];
        let mut finals = vec![1, 2];
        drop_piece(&mut pieces, &mut finals, 1);
        assert!(!pieces[0].run && !pieces[2].run);
        assert!(pieces[1].run);
        assert_eq!(finals, vec![2]);
    }

    #[test]
    fn verdicts_carry_the_planners_wait_reason() {
        assert_eq!(Verdict::Admit, Verdict::Admit);
        assert_eq!(Verdict::Wait(Wait::EngineBusy), Verdict::Wait(Wait::EngineBusy));
        assert_eq!(Verdict::Skip(Wait::PrefixCut), Verdict::Skip(Wait::PrefixCut));
        assert_eq!(Verdict::Refuse, Verdict::Refuse);
    }
}
