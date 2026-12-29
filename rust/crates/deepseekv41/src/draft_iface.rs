//! The lanes backend's contract with the model: `Target` (verify windows) and
//! `Pass` (DSpark over its own rings).
//!
//! Port of `zig/src/families/deepseek_v41/draft/iface.zig` (233 lines). The
//! Zig raw-pointer vtables become safe Rust traits with default methods and
//! explicit `has_*` capability queries (mirroring `lanes::backend::Backend`),
//! because a plain default method cannot distinguish "slot absent" from
//! "slot present and no-op". Upstream error names (`NoImages`,
//! `StructuresUnsupported`, `NoPieces`, `LogprobsUnsupported`) are carried as
//! `tensorfold_lanes::Error::Backend("<Name>")` until dedicated variants exist.
//! Zero-length slice passes stay borrowed; `Segment::logrows` is a mutable
//! output slice and `window` takes `&mut [Segment]`/`&mut [Vec<u32>]` for safe
//! simultaneous mutation (upstream `[]const Segment` + `[][]u32` through raw
//! pointers).

use crate::draft_dspark::Markov;
use tensorfold_core::session_store::{Miss, Reason as StoreReason};
use tensorfold_lanes::stream::Image;
use tensorfold_lanes::sampling::Sampling;
use tensorfold_lanes::why::{Reason as WhyReason, Why};
use tensorfold_lanes::{Error, LogprobRow};

/// One slot's verify rows: row 0 the pending token at `start`; row r attends
/// cache + `parents`, keyed at `draws[r]`
/// (`iface.zig:8  pub const Segment`).
pub struct Segment<'a> {
    pub slot: u32,
    pub start: u64,
    pub tokens: &'a [u32],
    /// each row's parent row (row 0: -1); None: a chain
    pub parents: Option<&'a [i32]>,
    pub draws: &'a [u64],
    pub sampling: Option<Sampling>,
    /// structured output: each row's allowed bits (rows x words); empty: none
    pub masks: &'a [u32],
    pub logprobs: Option<u8>,
    pub logrows: &'a mut [LogprobRow],
}

/// A slot's last rows' taps (floats, row r at `r*stride ..`); `map`:
/// tree window row -> taps row (`iface.zig:21  pub const Taps`). The
/// upstream raw `address: u64` plus unbounded pointer reads become a borrowed
/// `data` slice so host targets and the twin stay memory-safe.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Taps<'a> {
    pub data: &'a [f32],
    pub rows: u32,
    pub stride: u32,
    pub map: Option<&'a [u32]>,
}

/// `iface.zig:102  pub const Begun`: `at` the rows kept state resumed,
/// `damaged` its entry failed to restore, `miss` why it resumed no deeper.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Begun {
    pub at: u64,
    pub damaged: bool,
    pub miss: Option<Miss>,
}

/// A slot's whole prompt whose rows but the last are in (`iface.zig:92
/// pub const Final`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Final<'a> {
    pub slot: u32,
    pub ids: &'a [u32],
}

/// A slot's prompt `ids` (the whole prompt) rows [start, end) of a round;
/// `save`: its snapshot right after them (`iface.zig:95  pub const Piece`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece<'a> {
    pub slot: u32,
    pub ids: &'a [u32],
    pub start: u64,
    pub end: u64,
    pub save: bool,
}

/// An Engram warm ask (`iface.zig:233  pub const Warm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Warm<'a> {
    pub slot: u32,
    pub start: u64,
    pub ids: &'a [u32],
}

/// Upstream's named error carried on `lanes::Error::Backend`.
#[must_use]
pub fn named_error(name: &'static str) -> Error {
    Error::Backend(name.to_owned())
}

/// The session store's miss account as the lanes reason set the reply reports
/// (`iface.zig:105  pub fn missWhy`).
#[must_use]
pub fn miss_why(m: Miss) -> Why {
    let reason = match m.reason {
        StoreReason::None => WhyReason::None,
        StoreReason::Cold => WhyReason::Cold,
        StoreReason::PromptChanged => WhyReason::PromptChanged,
        StoreReason::EndsInside => WhyReason::EndsInside,
        StoreReason::BetweenMarks => WhyReason::BetweenMarks,
        StoreReason::Evicted => WhyReason::Evicted,
        StoreReason::Expired => WhyReason::Expired,
        StoreReason::NotKept => WhyReason::NotKept,
    };
    Why {
        reason,
        shared: m.shared,
        resumed: m.resumed,
    }
}

/// `iface.zig:23  pub const Target` (verify-window model contract).
pub trait Target {
    /// `iface.zig:29` optional `scored_prompt` slot: whether the target
    /// provides the scored prompt path. Rust's capability query for Zig's
    /// nullable vtable slot (used by wrappers such as `phases_timed`).
    fn has_scored_prompt(&self) -> bool {
        false
    }

    /// Prompt plus its first raw logprob row; `finish` runs only the last row
    /// after pieces (`iface.zig:29` optional `scored_prompt` slot).
    ///
    /// # Errors
    /// The target's own failure; absent slot is `LogprobsUnsupported`.
    #[allow(clippy::too_many_arguments, reason = "mirrors upstream scored_prompt vtable slot")]
    fn scored_prompt(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
        k: u8,
        row: &mut LogprobRow,
        finish: bool,
    ) -> Result<u32, Error> {
        let _ = (slot, ids, sampling, draw, k, row, finish);
        Err(named_error("LogprobsUnsupported"))
    }

    /// Run the prompt into the slot's state; the keyed choice after its last
    /// row (drawn at `draw`) (`iface.zig:31`).
    ///
    /// # Errors
    /// The target's own failure.
    fn prefill(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error>;

    /// One forward over every segment into `choices[i][r]`; rows stay until
    /// `keep` (`iface.zig:33`).
    ///
    /// # Errors
    /// The target's own failure.
    fn window(
        &mut self,
        segments: &mut [Segment<'_>],
        choices: &mut [Vec<u32>],
    ) -> Result<(), Error>;

    /// Keep the listed rows of the slot's last window (`iface.zig:35`).
    ///
    /// # Errors
    /// The target's own failure.
    fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error>;

    /// The taps of the slot's last window (or its prompt, after prefill)
    /// (`iface.zig:37`).
    fn taps(&self, slot: u32) -> Taps<'_>;

    /// Release the slot's state (`iface.zig:38`).
    fn release(&mut self, slot: u32);

    /// `iface.zig:39` optional `release_checked` slot.
    fn has_release_checked(&self) -> bool {
        false
    }

    /// Release with the target's checked failure path, else plain `release`.
    ///
    /// # Errors
    /// The target's own failure.
    fn release_checked(&mut self, slot: u32) -> Result<(), Error> {
        self.release(slot);
        Ok(())
    }

    /// `iface.zig:40` optional `available` slot.
    fn has_available(&self) -> bool {
        false
    }

    /// Whether the slot has state to release; absent slot means true.
    fn available(&self, slot: u32) -> bool {
        let _ = slot;
        true
    }

    /// `iface.zig:42` optional `admit` slot (max new tokens for page pool
    /// admission).
    fn has_admit(&self) -> bool {
        false
    }

    fn admit(&mut self, slot: u32, max_new: u64) {
        let _ = (slot, max_new);
    }

    /// `iface.zig:44` optional pieces `begin`.
    fn has_begin(&self) -> bool {
        false
    }

    /// `iface.zig:136` `begin`; absent slot is `NoPieces`.
    ///
    /// # Errors
    /// The target's own failure or `NoPieces`.
    fn begin(&mut self, slot: u32, ids: &[u32]) -> Result<Begun, Error> {
        let _ = (slot, ids);
        Err(named_error("NoPieces"))
    }

    /// `iface.zig:45` optional pieces `piece`.
    fn has_piece(&self) -> bool {
        false
    }

    /// `iface.zig:139` `piece`; absent slot is `NoPieces`.
    ///
    /// # Errors
    /// The target's own failure or `NoPieces`.
    fn piece(
        &mut self,
        slot: u32,
        ids: &[u32],
        start: u64,
        end: u64,
        save: bool,
    ) -> Result<(), Error> {
        let _ = (slot, ids, start, end, save);
        Err(named_error("NoPieces"))
    }

    /// `iface.zig:46` optional pieces `finish`.
    fn has_finish(&self) -> bool {
        false
    }

    /// `iface.zig:142` `finish`; absent slot is `NoPieces`.
    ///
    /// # Errors
    /// The target's own failure or `NoPieces`.
    fn finish(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error> {
        let _ = (slot, ids, sampling, draw);
        Err(named_error("NoPieces"))
    }

    /// `iface.zig:48` optional `tail` slot (TF_DSV41_TAIL_JOIN).
    fn has_tail(&self) -> bool {
        false
    }

    /// Short `finish` so a round's shared window runs the last token
    /// (`iface.zig:152`); absent slot falls back to `finish`.
    ///
    /// # Errors
    /// The target's own failure.
    fn tail(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<Option<u32>, Error> {
        // default body is the null-slot fallback; implementers with a tail
        // override this method and report has_tail() == true.
        Ok(Some(self.finish(slot, ids, sampling, draw)?))
    }

    /// `iface.zig:50` optional batched `pieces` run.
    fn has_pieces_run(&self) -> bool {
        false
    }

    /// Batched pieces forward; only called when `has_pieces_run` is true.
    ///
    /// # Errors
    /// The target's own failure.
    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        let _ = list;
        Err(named_error("NoPieces"))
    }

    /// Batched pieces when available, else `piece` each (`iface.zig:148`).
    ///
    /// # Errors
    /// The target's own failure.
    fn run_pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        if self.has_pieces_run() {
            return self.pieces(list);
        }
        for p in list {
            self.piece(p.slot, p.ids, p.start, p.end, p.save)?;
        }
        Ok(())
    }

    /// `iface.zig:52` optional `replays` slot.
    fn has_replays(&self) -> bool {
        false
    }

    /// Batched CED decoder replays; only called when `has_replays` is true.
    ///
    /// # Errors
    /// The target's own failure.
    fn replays(&mut self, list: &[Final<'_>]) -> Result<(), Error> {
        let _ = list;
        Ok(())
    }

    /// `iface.zig:145` `runReplays` (absent slot does nothing).
    ///
    /// # Errors
    /// The target's own failure.
    fn run_replays(&mut self, list: &[Final<'_>]) -> Result<(), Error> {
        if self.has_replays() {
            self.replays(list)
        } else {
            Ok(())
        }
    }

    /// `iface.zig:54` optional `warm` slot.
    fn has_warm(&self) -> bool {
        false
    }

    /// Engram reads ahead of the next window; absent slot does nothing.
    fn warm(&mut self, asks: &[Warm<'_>]) {
        let _ = asks;
    }

    /// `iface.zig:56` optional `images` slot.
    fn has_images(&self) -> bool {
        false
    }

    /// Prompt images for the slot's next `prefill`; absent slot is
    /// `NoImages` (`iface.zig:77` `setImages`).
    ///
    /// # Errors
    /// The target's own failure or `NoImages`.
    fn images(&mut self, slot: u32, images: &[Image<'_>]) -> Result<(), Error> {
        let _ = (slot, images);
        Err(named_error("NoImages"))
    }

    /// `iface.zig:77  setImages` helper.
    ///
    /// # Errors
    /// The target's own failure or `NoImages`.
    fn set_images(&mut self, slot: u32, images: &[Image<'_>]) -> Result<(), Error> {
        self.images(slot, images)
    }

    /// `iface.zig:58` optional `first_mask` slot.
    fn has_first_mask(&self) -> bool {
        false
    }

    /// `iface.zig:128  firstMask`: absent slot refuses non-empty bits with
    /// `StructuresUnsupported`, empty bits are a no-op.
    ///
    /// # Errors
    /// The target's own failure or `StructuresUnsupported`.
    fn first_mask(&mut self, slot: u32, bits: &[u32]) -> Result<(), Error> {
        let _ = slot;
        if !bits.is_empty() {
            return Err(named_error("StructuresUnsupported"));
        }
        Ok(())
    }

    /// `iface.zig:123  masks`: whether the target draws rows among grammar
    /// tokens (`first_mask` present).
    fn masks(&self) -> bool {
        self.has_first_mask()
    }

    /// `iface.zig:60` optional `resumed` slot.
    fn has_resumed(&self) -> bool {
        false
    }

    /// Prompt rows taken from kept state after `prefill` (`iface.zig:82`).
    fn resumed(&self, slot: u32) -> u64 {
        let _ = slot;
        0
    }

    /// `iface.zig:82  resumedRows` helper.
    fn resumed_rows(&self, slot: u32) -> u64 {
        if self.has_resumed() {
            self.resumed(slot)
        } else {
            0
        }
    }

    /// `iface.zig:62` optional `missed` slot.
    fn has_missed(&self) -> bool {
        false
    }

    /// Why the slot's prompt resumed no deeper (`iface.zig:87`).
    fn missed(&self, slot: u32) -> Option<Miss> {
        let _ = slot;
        None
    }

    /// `iface.zig:87  lastMiss` helper.
    fn last_miss(&self, slot: u32) -> Option<Miss> {
        if self.has_missed() {
            self.missed(slot)
        } else {
            None
        }
    }

    /// `iface.zig:64` optional `history` slot.
    fn has_history(&self) -> bool {
        false
    }

    /// Committed rows' taps for [start, start + rows) (`iface.zig:72`).
    fn history(&self, slot: u32, start: u64, rows: u32) -> Option<Taps<'_>> {
        let _ = (slot, start, rows);
        None
    }

    /// `iface.zig:68  keepsHistory`.
    fn keeps_history(&self) -> bool {
        self.has_history()
    }

    /// `iface.zig:133  pieces`: whether begin+piece+finish are all present
    /// (renamed `has_pieces` in Rust because `pieces` is the batched forward).
    fn has_pieces(&self) -> bool {
        self.has_begin() && self.has_piece() && self.has_finish()
    }
}

/// One slot of a DSpark pass (re-exported from `draft_spec`).
pub type Ask = crate::draft_spec::Ask;
/// One slot's pass results (re-exported from `draft_spec`).
pub type Proposal<'a> = crate::draft_spec::Proposal<'a>;

/// `iface.zig:191  pub const Pass` (DSpark drafter contract).
pub trait Pass {
    /// Committed rows into the slot's context rings: `taps` rows `rows[i]`
    /// land at positions start + i (`iface.zig:197`).
    ///
    /// # Errors
    /// The pass's own failure.
    fn ingest(
        &mut self,
        slot: u32,
        start: u64,
        taps: Taps<'_>,
        rows: &[u32],
    ) -> Result<(), Error>;

    /// One pass over every ask; results into `out` in ask order
    /// (`iface.zig:199`).
    ///
    /// # Errors
    /// The pass's own failure.
    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error>;

    /// A new request on the slot: its context restarts at position 0
    /// (`iface.zig:201`).
    fn reset(&mut self, slot: u32);

    /// The Markov / confidence heads on the host, for trees
    /// (`iface.zig:209`).
    fn markov(&self) -> Option<Markov<'_>>;

    /// `iface.zig:209` optional `begin` slot (TF_DSV41_SPEC_DRAFT).
    fn has_begin(&self) -> bool {
        false
    }

    /// Start a pass `collect` finishes; only called when `has_begin`.
    ///
    /// # Errors
    /// The pass's own failure.
    fn begin(&mut self, asks: &[Ask]) -> Result<(), Error> {
        let _ = asks;
        Err(named_error("NoPieces"))
    }

    /// `iface.zig:209` optional `collect` slot.
    fn has_collect(&self) -> bool {
        false
    }

    /// The begun pass's results in ask order; only called when `has_collect`.
    ///
    /// # Errors
    /// The pass's own failure.
    fn collect(&mut self, out: &mut [Proposal<'_>]) -> Result<(), Error> {
        let _ = out;
        Err(named_error("NoPieces"))
    }

    /// `iface.zig:209` optional `arm` slot (before a speculated verify window).
    fn has_arm(&self) -> bool {
        false
    }

    /// Start from the device pick (`sampled`: keyed); absent slot does
    /// nothing.
    fn arm(&mut self, slot: u32, start: u64, rows: u32, sampled: bool) {
        let _ = (slot, start, rows, sampled);
    }
}

/// Result of `ingest_span` (`iface.zig:227  pub fn ingestSpan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IngestSpan {
    pub skip: usize,
    pub count: usize,
}

/// Which committed rows an ingest writes: only the last `window` (older ones
/// are never read).
#[must_use]
pub fn ingest_span(n: usize, window: usize) -> IngestSpan {
    let skip = n.saturating_sub(window);
    IngestSpan {
        skip,
        count: n - skip,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_dspark::Params;
    use tensorfold_core::session_store::Reason as SR;
    use tensorfold_lanes::why::Reason as WR;

    struct MinimalTarget {
        released: Vec<u32>,
        next: u32,
    }

    impl Target for MinimalTarget {
        fn prefill(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<u32, Error> {
            Ok(self.next)
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            for (seg, out) in segments.iter_mut().zip(choices) {
                assert!(seg.logrows.is_empty() || seg.logrows.len() >= seg.tokens.len());
                for r in 0..seg.tokens.len() {
                    out[r] = seg.tokens[r];
                    if let Some(row) = seg.logrows.get_mut(r) {
                        row.token = seg.tokens[r];
                    }
                }
            }
            Ok(())
        }
        fn keep(&mut self, _slot: u32, _path: &[u32]) -> Result<(), Error> {
            Ok(())
        }
        fn taps(&self, _slot: u32) -> Taps<'_> {
            Taps {
                data: &[0.0, 1.0, 2.0, 3.0],
                rows: 2,
                stride: 2,
                map: None,
            }
        }
        fn release(&mut self, slot: u32) {
            self.released.push(slot);
        }
    }

    struct FullTarget;

    impl Target for FullTarget {
        fn prefill(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<u32, Error> {
            Ok(7)
        }
        fn window(
            &mut self,
            _segments: &mut [Segment<'_>],
            _choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn keep(&mut self, _slot: u32, _path: &[u32]) -> Result<(), Error> {
            Ok(())
        }
        fn taps(&self, _slot: u32) -> Taps<'_> {
            Taps::default()
        }
        fn release(&mut self, _slot: u32) {}
        fn has_release_checked(&self) -> bool {
            true
        }
        fn release_checked(&mut self, slot: u32) -> Result<(), Error> {
            if slot == 9 {
                return Err(named_error("NoSlot"));
            }
            self.release(slot);
            Ok(())
        }
        fn has_available(&self) -> bool {
            true
        }
        fn available(&self, slot: u32) -> bool {
            slot != 4
        }
        fn has_admit(&self) -> bool {
            true
        }
        fn admit(&mut self, _slot: u32, _max_new: u64) {}
        fn has_begin(&self) -> bool {
            true
        }
        fn begin(&mut self, slot: u32, ids: &[u32]) -> Result<Begun, Error> {
            Ok(Begun {
                at: u64::from(slot),
                damaged: false,
                miss: Some(Miss {
                    reason: SR::Evicted,
                    shared: ids.len() as u32,
                    resumed: 1,
                }),
            })
        }
        fn has_piece(&self) -> bool {
            true
        }
        fn piece(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _start: u64,
            _end: u64,
            _save: bool,
        ) -> Result<(), Error> {
            Ok(())
        }
        fn has_finish(&self) -> bool {
            true
        }
        fn finish(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<u32, Error> {
            Ok(11)
        }
        fn has_tail(&self) -> bool {
            true
        }
        fn tail(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<Option<u32>, Error> {
            Ok(None)
        }
        fn has_pieces_run(&self) -> bool {
            true
        }
        fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
            if list.iter().any(|p| p.end > 99) {
                return Err(named_error("PiecesFailed"));
            }
            Ok(())
        }
        fn has_replays(&self) -> bool {
            true
        }
        fn replays(&mut self, list: &[Final<'_>]) -> Result<(), Error> {
            if list.is_empty() {
                return Err(named_error("NoReplays"));
            }
            Ok(())
        }
        fn has_warm(&self) -> bool {
            true
        }
        fn warm(&mut self, asks: &[Warm<'_>]) {
            assert!(asks.iter().all(|w| w.slot < 16));
        }
        fn has_images(&self) -> bool {
            true
        }
        fn images(&mut self, slot: u32, images: &[Image<'_>]) -> Result<(), Error> {
            if slot == 0 || images.is_empty() {
                return Err(named_error("BadImage"));
            }
            Ok(())
        }
        fn has_first_mask(&self) -> bool {
            true
        }
        fn first_mask(&mut self, _slot: u32, bits: &[u32]) -> Result<(), Error> {
            if bits.len() > 2 {
                return Err(named_error("MaskTooLong"));
            }
            Ok(())
        }
        fn has_resumed(&self) -> bool {
            true
        }
        fn resumed(&self, _slot: u32) -> u64 {
            5
        }
        fn has_missed(&self) -> bool {
            true
        }
        fn missed(&self, slot: u32) -> Option<Miss> {
            Some(Miss {
                reason: SR::Cold,
                shared: slot,
                resumed: 0,
            })
        }
        fn has_history(&self) -> bool {
            true
        }
        fn history(&self, _slot: u32, _start: u64, rows: u32) -> Option<Taps<'_>> {
            Some(Taps {
                data: &[],
                rows,
                stride: 4,
                map: None,
            })
        }
    }

    struct MinimalPass;

    impl Pass for MinimalPass {
        fn ingest(
            &mut self,
            _slot: u32,
            _start: u64,
            _taps: Taps<'_>,
            _rows: &[u32],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
            for (a, o) in asks.iter().zip(out.iter_mut()) {
                let _ = a.params;
                o.drafts[0] = a.slot;
                o.conf[0] = 0.5;
            }
            Ok(())
        }
        fn reset(&mut self, _slot: u32) {}
        fn markov(&self) -> Option<Markov<'_>> {
            None
        }
    }

    /// Port-added: default Target/Pass capability methods, fallback dispatch,
    /// error names, ingestSpan and missWhy mappings.
    #[test]
    fn iface_defaults_fallbacks_and_error_names() {
        let mut t = MinimalTarget {
            released: Vec::new(),
            next: 3,
        };
        assert!(!t.keeps_history());
        assert_eq!(None, t.history(0, 0, 1));
        assert!(t.set_images(0, &[]).unwrap_err().to_string().contains("NoImages"));
        assert_eq!(0, t.resumed_rows(1));
        assert_eq!(None, t.last_miss(1));
        t.warm(&[]);
        assert!(!t.masks());
        t.first_mask(0, &[]).unwrap();
        assert!(t.first_mask(0, &[1]).unwrap_err().to_string().contains("StructuresUnsupported"));
        assert!(!t.has_pieces());
        assert!(t.begin(0, &[]).unwrap_err().to_string().contains("NoPieces"));
        assert!(t.piece(0, &[], 0, 1, false).unwrap_err().to_string().contains("NoPieces"));
        assert!(t.finish(0, &[], None, 0).unwrap_err().to_string().contains("NoPieces"));
        // tail with absent slot falls through to finish (which is absent here)
        assert!(t.tail(0, &[], None, 0).unwrap_err().to_string().contains("NoPieces"));
        assert!(!t.has_scored_prompt());
        assert!(t.scored_prompt(0, &[], None, 0, 5, &mut LogprobRow::default(), false)
            .unwrap_err()
            .to_string()
            .contains("LogprobsUnsupported"));
        t.run_pieces(&[Piece { slot: 1, ids: &[1], start: 0, end: 1, save: false }])
            .unwrap_err();
        t.run_replays(&[Final { slot: 1, ids: &[1] }]).unwrap();
        t.admit(1, 100);
        assert!(t.available(1));
        t.release_checked(2).unwrap();
        assert_eq!(vec![2], t.released);
        let taps = t.taps(0);
        assert_eq!(4, taps.data.len());
        assert_eq!(2, taps.rows);
        assert_eq!(2, taps.stride);

        // window/logrows mutable slices work together
        let tok = [5u32, 6];
        let draws = [1u64, 2];
        let mut rows = [LogprobRow::default(); 2];
        let mut choices = vec![vec![0u32; 2]];
        let mut segs = [Segment {
            slot: 0,
            start: 4,
            tokens: &tok,
            parents: None,
            draws: &draws,
            sampling: None,
            masks: &[],
            logprobs: Some(2),
            logrows: &mut rows,
        }];
        t.window(&mut segs, &mut choices).unwrap();
        assert_eq!(vec![5, 6], choices[0]);
        assert_eq!(5, rows[0].token);
        assert_eq!(6, rows[1].token);
        assert_eq!(&[] as &[u32], t.taps(1).map.unwrap_or(&[]));

        // full target exercises every optional path
        let mut f = FullTarget;
        assert!(!f.has_scored_prompt());
        assert!(f.keeps_history());
        assert_eq!(Some(3), f.history(0, 5, 3).map(|x| x.rows));
        assert_eq!(Some(7), f.last_miss(7).map(|m| m.shared));
        assert_eq!(5, f.resumed_rows(0));
        let img = Image {
            pixels: &[],
            gh: 1,
            gw: 1,
            at: 0,
            tokens: 0,
            content_size: None,
            hash: 0,
        };
        assert!(f.set_images(1, std::slice::from_ref(&img)).is_ok());
        assert!(f.set_images(0, std::slice::from_ref(&img)).unwrap_err().to_string().contains("BadImage"));
        assert!(f.masks());
        assert!(f.first_mask(0, &[1, 2, 3]).unwrap_err().to_string().contains("MaskTooLong"));
        assert!(f.has_pieces());
        assert_eq!(2, f.begin(2, &[1, 2]).unwrap().at);
        assert_eq!(11, f.finish(0, &[], None, 0).unwrap());
        assert_eq!(None, f.tail(0, &[], None, 0).unwrap());
        f.run_pieces(&[Piece { slot: 1, ids: &[1], start: 0, end: 1, save: true }]).unwrap();
        assert!(f.run_pieces(&[Piece { slot: 1, ids: &[1], start: 0, end: 100, save: false }])
            .unwrap_err()
            .to_string()
            .contains("PiecesFailed"));
        assert!(f.run_replays(&[Final { slot: 1, ids: &[1] }]).is_ok());
        assert!(f.run_replays(&[]).unwrap_err().to_string().contains("NoReplays"));
        f.warm(&[Warm { slot: 1, start: 0, ids: &[1] }]);
        assert!(f.available(1));
        assert!(!f.available(4));
        assert!(f.available(1));
        assert!(f.release_checked(9).unwrap_err().to_string().contains("NoSlot"));
        assert!(f.release_checked(1).is_ok());
        assert_eq!(7, f.prefill(0, &[], None, 0).unwrap());

        // Pass defaults and imports
        let mut p = MinimalPass;
        assert!(!p.has_begin());
        assert!(!p.has_collect());
        assert!(!p.has_arm());
        assert!(p.begin(&[]).unwrap_err().to_string().contains("NoPieces"));
        let asks = [Ask {
            slot: 2,
            anchor: 5,
            start: 1,
            params: Params::default(),
        }];
        let mut drafts = [0u32; 2];
        let mut conf = [0.0f32; 2];
        let mut out = [Proposal {
            drafts: &mut drafts,
            conf: &mut conf,
            cand: None,
            base: None,
        }];
        p.propose(&asks, &mut out).unwrap();
        assert_eq!(2, drafts[0]);
        assert_eq!(0.5, conf[0]);
        p.ingest(2, 0, Taps::default(), &[1]).unwrap();
        p.reset(2);
        p.arm(2, 0, 1, true);
        assert!(p.markov().is_none());
        let mut empty_out: [Proposal<'_>; 0] = [];
        assert!(p.collect(&mut empty_out).unwrap_err().to_string().contains("NoPieces"));

        // ingestSpan edges and missWhy mapping
        assert_eq!(IngestSpan { skip: 0, count: 3 }, ingest_span(3, 10));
        assert_eq!(IngestSpan { skip: 2, count: 1 }, ingest_span(3, 1));
        assert_eq!(IngestSpan { skip: 0, count: 0 }, ingest_span(0, 1));
        let pairs = [
            (SR::None, WR::None),
            (SR::Cold, WR::Cold),
            (SR::PromptChanged, WR::PromptChanged),
            (SR::EndsInside, WR::EndsInside),
            (SR::BetweenMarks, WR::BetweenMarks),
            (SR::Evicted, WR::Evicted),
            (SR::Expired, WR::Expired),
            (SR::NotKept, WR::NotKept),
        ];
        for (sr, wr) in pairs {
            let why = miss_why(Miss {
                reason: sr,
                shared: 9,
                resumed: 4,
            });
            assert_eq!(wr, why.reason);
            assert_eq!(9, why.shared);
            assert_eq!(4, why.resumed);
        }
    }
}
