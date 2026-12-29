//! Phase timers around the lanes' contract: a `Target` and a `Pass` that time
//! their inner calls and pass them through.
//!
//! Port of `zig/src/families/deepseek_v41/phases_timed.zig` (201 lines):
//! [`TimedTarget`] (`:8`) with [`TimedTarget::target`] (`:16`), and
//! [`TimedPass`] (`:143`) with [`TimedPass::pass`] (`:147`). The timing phases
//! and `round`/`flush` accounting live in the already-ported [`crate::phases`]
//! module and are not duplicated here.
//!
//! Adaptations (labelled):
//! - Upstream's raw `iface.Target`/`iface.Pass` handles (pointer + vtable)
//!   become generic implementations of the safe `draft_iface::{Target, Pass}`
//!   traits; [`TimedTarget::target`]/[`TimedPass::pass`] return `&mut Self` so
//!   the wrapper keeps its selectively exposed capabilities.
//! - Upstream's `gpa`/`io` fields only serve `Phases.round`/`Phases.flush`;
//!   Rust [`Phases`] owns both, so the wrapper holds just `inner`, `p` and
//!   `pending`.
//! - Upstream chooses one of two vtables: `scored_prompt` is exposed only when
//!   the inner target has the slot, and `begin`/`collect`/`arm` only when the
//!   inner pass has `begin`. In Rust this is mirrored with the capability
//!   queries (`has_scored_prompt`, `has_begin`, `has_collect`, `has_arm`) and
//!   the same inner-slot checks; wrappers forwarded unconditionally by
//!   upstream's base vtable report those slots present (`has_admit`,
//!   `has_begin`, `has_piece`, `has_finish`, `has_tail`, `has_pieces_run`,
//!   `has_replays`, `has_warm`, `has_images`, `has_first_mask`, `has_resumed`).
//! - Upstream's timed target vtable deliberately omits `release_checked`,
//!   `available`, `missed` and `history`, so the trait defaults for those
//!   queries apply; `first_mask` silently drops bits when the inner target has
//!   no mask slot (upstream `if (inner.vtable.first_mask) |f| ...`).
//! - Zig's `defer tm.stop()` becomes an explicit stop after the inner call
//!   result is captured, so the phase still records on `Err` returns.

use tensorfold_lanes::sampling::Sampling;
use tensorfold_lanes::stream::Image;
use tensorfold_lanes::{Error, LogprobRow};

use crate::draft_dspark::Markov;
use crate::draft_iface::{
    Ask, Begun, Final, Pass, Piece, Proposal, Segment, Taps, Target, Warm, named_error,
};
use crate::phases::{self, Name, Phases};

/// A `Target` that times the calls upstream charges to a phase.
///
/// Upstream: `phases_timed.zig:8  pub const TimedTarget`.
pub struct TimedTarget<'a, T: Target> {
    pub inner: T,
    pub p: &'a Phases,
    /// rows of the last window not kept yet
    pub pending: usize,
}

impl<'a, T: Target> TimedTarget<'a, T> {
    /// A wrapper over `inner` recording into `p`, nothing pending.
    #[must_use]
    pub fn new(inner: T, p: &'a Phases) -> Self {
        Self {
            inner,
            p,
            pending: 0,
        }
    }

    /// The lanes-facing target handle.
    ///
    /// Upstream: `phases_timed.zig:16  pub fn target` (selects the scored
    /// vtable only when the inner target has `scored_prompt`).
    pub fn target(&mut self) -> &mut Self {
        self
    }
}

impl<T: Target> Target for TimedTarget<'_, T> {
    fn has_scored_prompt(&self) -> bool {
        self.inner.has_scored_prompt()
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream scored_prompt vtable slot"
    )]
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
        if !self.inner.has_scored_prompt() {
            return Err(named_error("LogprobsUnsupported"));
        }
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self
            .inner
            .scored_prompt(slot, ids, sampling, draw, k, row, finish);
        tm.stop();
        r
    }

    fn prefill(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.prefill(slot, ids, sampling, draw);
        tm.stop();
        r
    }

    fn window(
        &mut self,
        segments: &mut [Segment<'_>],
        choices: &mut [Vec<u32>],
    ) -> Result<(), Error> {
        if self.pending > 0 {
            self.p.round(self.pending);
        }
        let rows: usize = segments.iter().map(|s| s.tokens.len()).sum();
        self.pending = rows;
        let tm = phases::start(Some(self.p), Name::Window);
        let r = self.inner.window(segments, choices);
        tm.stop();
        r
    }

    fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::Commit);
        let r = self.inner.keep(slot, path);
        tm.stop();
        r?;
        self.p.round(path.len());
        self.pending = 0;
        Ok(())
    }

    fn taps(&self, slot: u32) -> Taps<'_> {
        self.inner.taps(slot)
    }

    fn release(&mut self, slot: u32) {
        self.inner.release(slot);
        self.pending = 0;
        self.p.flush();
    }

    fn has_admit(&self) -> bool {
        true
    }

    fn admit(&mut self, slot: u32, max_new: u64) {
        self.inner.admit(slot, max_new);
    }

    fn has_begin(&self) -> bool {
        true
    }

    fn begin(&mut self, slot: u32, ids: &[u32]) -> Result<Begun, Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.begin(slot, ids);
        tm.stop();
        r
    }

    fn has_piece(&self) -> bool {
        true
    }

    fn piece(
        &mut self,
        slot: u32,
        ids: &[u32],
        start: u64,
        end: u64,
        save: bool,
    ) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.piece(slot, ids, start, end, save);
        tm.stop();
        r
    }

    fn has_finish(&self) -> bool {
        true
    }

    fn finish(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.finish(slot, ids, sampling, draw);
        tm.stop();
        r
    }

    fn has_tail(&self) -> bool {
        true
    }

    fn tail(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<Option<u32>, Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.tail(slot, ids, sampling, draw);
        tm.stop();
        r
    }

    fn has_pieces_run(&self) -> bool {
        true
    }

    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.run_pieces(list);
        tm.stop();
        r
    }

    fn has_replays(&self) -> bool {
        true
    }

    fn replays(&mut self, list: &[Final<'_>]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::Prefill);
        let r = self.inner.run_replays(list);
        tm.stop();
        r
    }

    fn has_warm(&self) -> bool {
        true
    }

    fn warm(&mut self, asks: &[Warm<'_>]) {
        self.inner.warm(asks);
    }

    fn has_images(&self) -> bool {
        true
    }

    fn images(&mut self, slot: u32, images: &[Image<'_>]) -> Result<(), Error> {
        self.inner.set_images(slot, images)
    }

    fn has_first_mask(&self) -> bool {
        true
    }

    fn first_mask(&mut self, slot: u32, bits: &[u32]) -> Result<(), Error> {
        if self.inner.has_first_mask() {
            self.inner.first_mask(slot, bits)
        } else {
            Ok(())
        }
    }

    fn has_resumed(&self) -> bool {
        true
    }

    fn resumed(&self, slot: u32) -> u64 {
        self.inner.resumed_rows(slot)
    }
}

/// A `Pass` that times its inner calls and passes them through.
///
/// Upstream: `phases_timed.zig:143  pub const TimedPass`.
pub struct TimedPass<'a, P: Pass> {
    pub inner: P,
    pub p: &'a Phases,
}

impl<'a, P: Pass> TimedPass<'a, P> {
    /// A wrapper over `inner` recording into `p`.
    #[must_use]
    pub fn new(inner: P, p: &'a Phases) -> Self {
        Self { inner, p }
    }

    /// The lanes-facing pass handle.
    ///
    /// Upstream: `phases_timed.zig:147  pub fn pass` (selects the
    /// `begin`/`collect`/`arm` vtable only when the inner pass has `begin`).
    pub fn pass(&mut self) -> &mut Self {
        self
    }
}

impl<P: Pass> Pass for TimedPass<'_, P> {
    fn ingest(&mut self, slot: u32, start: u64, taps: Taps<'_>, rows: &[u32]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::Draft);
        let r = self.inner.ingest(slot, start, taps, rows);
        tm.stop();
        r
    }

    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::DraftPass);
        let r = self.inner.propose(asks, out);
        tm.stop();
        r
    }

    fn has_begin(&self) -> bool {
        self.inner.has_begin()
    }

    fn begin(&mut self, asks: &[Ask]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::Spec);
        let r = if self.inner.has_begin() {
            self.inner.begin(asks)
        } else {
            Err(named_error("NoBegin"))
        };
        tm.stop();
        r
    }

    fn has_collect(&self) -> bool {
        // Upstream's `vtable_begin` (and its `collect` slot) exists whenever
        // the inner pass has `begin`, regardless of the inner `collect` slot.
        self.inner.has_begin()
    }

    fn collect(&mut self, out: &mut [Proposal<'_>]) -> Result<(), Error> {
        let tm = phases::start(Some(self.p), Name::DraftPass);
        let r = if self.inner.has_collect() {
            self.inner.collect(out)
        } else {
            Err(named_error("NoBegin"))
        };
        tm.stop();
        r
    }

    fn reset(&mut self, slot: u32) {
        self.inner.reset(slot);
    }

    fn has_arm(&self) -> bool {
        // The `arm` slot rides upstream's `vtable_begin`.
        self.inner.has_begin()
    }

    fn arm(&mut self, slot: u32, start: u64, rows: u32, sampled: bool) {
        if self.inner.has_arm() {
            self.inner.arm(slot, start, rows, sampled);
        }
    }

    fn markov(&self) -> Option<Markov<'_>> {
        self.inner.markov()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_dspark::Params;
    use crate::phases::Mode;
    use tensorfold_core::session_store::{Miss, Reason as StoreReason};

    fn phase_n(p: &Phases, key: &str) -> u64 {
        let mut s = String::new();
        p.write(&mut s).unwrap();
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        v.get(key)
            .and_then(|x| x.get("n"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
    }

    struct ScoredTarget {
        scored: bool,
        finishes: u32,
    }

    impl Target for ScoredTarget {
        fn has_scored_prompt(&self) -> bool {
            self.scored
        }

        fn prefill(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<u32, Error> {
            Err(named_error("WrongPrefill"))
        }

        fn finish(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<u32, Error> {
            Err(named_error("WrongFinish"))
        }

        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors upstream scored_prompt vtable slot"
        )]
        fn scored_prompt(
            &mut self,
            _slot: u32,
            ids: &[u32],
            _sampling: Option<Sampling>,
            draw: u64,
            k: u8,
            row: &mut LogprobRow,
            finishing: bool,
        ) -> Result<u32, Error> {
            if !self.scored {
                return Err(named_error("LogprobsUnsupported"));
            }
            assert!(finishing);
            assert_eq!(ids.len() as u64, draw);
            assert_eq!(3, k);
            self.finishes += 1;
            row.token = 17;
            row.logprob = -1.25;
            row.count = 1;
            row.ids[0] = 17;
            row.logprobs[0] = -1.25;
            Ok(17)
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
    }

    /// Mirrors `logprob_pieces_test.zig:62 test "DeepSeek logprobs: the phase
    /// wrapper preserves scored and unscored target admission"`.
    #[test]
    fn logprobs_phase_wrapper_preserves_scored_and_unscored_target_admission() {
        let p = Phases::new(Mode::Off);
        let mut timed = TimedTarget::new(
            ScoredTarget {
                scored: true,
                finishes: 0,
            },
            &p,
        );
        assert!(timed.target().has_scored_prompt());
        let mut row = LogprobRow::default();
        assert_eq!(
            17,
            timed
                .target()
                .scored_prompt(0, &[3, 2, 1, 4], None, 4, 3, &mut row, true)
                .unwrap()
        );
        assert_eq!(17, row.token);
        assert_eq!(-1.25, row.logprob);
        assert_eq!(1, timed.inner.finishes);

        timed.inner.scored = false;
        assert!(!timed.target().has_scored_prompt());
        let before = phase_n(&p, "prefill");
        assert!(
            timed
                .target()
                .scored_prompt(0, &[1], None, 1, 3, &mut row, true)
                .unwrap_err()
                .to_string()
                .contains("LogprobsUnsupported")
        );
        assert_eq!(before, phase_n(&p, "prefill"));
        assert_eq!(1, timed.inner.finishes);
    }

    #[derive(Default)]
    struct ProbeTarget {
        calls: Vec<&'static str>,
        fail_keep: bool,
        fail_prefill: bool,
        mask: bool,
    }

    impl Target for ProbeTarget {
        #[allow(
            clippy::too_many_arguments,
            reason = "mirrors upstream scored_prompt vtable slot"
        )]
        fn scored_prompt(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
            _k: u8,
            row: &mut LogprobRow,
            _finish: bool,
        ) -> Result<u32, Error> {
            self.calls.push("scored");
            row.token = 7;
            Ok(7)
        }

        fn has_scored_prompt(&self) -> bool {
            true
        }

        fn prefill(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _sampling: Option<Sampling>,
            _draw: u64,
        ) -> Result<u32, Error> {
            self.calls.push("prefill");
            if self.fail_prefill {
                return Err(named_error("PrefillFailed"));
            }
            Ok(3)
        }

        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            self.calls.push("window");
            for (seg, out) in segments.iter_mut().zip(choices) {
                out.resize(seg.tokens.len(), 0);
            }
            Ok(())
        }

        fn keep(&mut self, _slot: u32, _path: &[u32]) -> Result<(), Error> {
            self.calls.push("keep");
            if self.fail_keep {
                return Err(named_error("KeepFailed"));
            }
            Ok(())
        }

        fn taps(&self, _slot: u32) -> Taps<'_> {
            Taps::default()
        }

        fn release(&mut self, _slot: u32) {
            self.calls.push("release");
        }

        fn has_release_checked(&self) -> bool {
            true
        }

        fn release_checked(&mut self, _slot: u32) -> Result<(), Error> {
            self.calls.push("release_checked");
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

        fn admit(&mut self, _slot: u32, _max_new: u64) {
            self.calls.push("admit");
        }

        fn has_begin(&self) -> bool {
            true
        }

        fn begin(&mut self, _slot: u32, _ids: &[u32]) -> Result<Begun, Error> {
            self.calls.push("begin");
            Ok(Begun::default())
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
            self.calls.push("piece");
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
            self.calls.push("finish");
            Ok(9)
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
            self.calls.push("tail");
            Ok(Some(8))
        }

        fn has_pieces_run(&self) -> bool {
            true
        }

        fn pieces(&mut self, _list: &[Piece<'_>]) -> Result<(), Error> {
            self.calls.push("pieces");
            Ok(())
        }

        fn has_replays(&self) -> bool {
            true
        }

        fn replays(&mut self, _list: &[Final<'_>]) -> Result<(), Error> {
            self.calls.push("replays");
            Ok(())
        }

        fn has_warm(&self) -> bool {
            true
        }

        fn warm(&mut self, _asks: &[Warm<'_>]) {
            self.calls.push("warm");
        }

        fn has_images(&self) -> bool {
            true
        }

        fn images(&mut self, _slot: u32, _images: &[Image<'_>]) -> Result<(), Error> {
            self.calls.push("images");
            Ok(())
        }

        fn has_first_mask(&self) -> bool {
            self.mask
        }

        fn first_mask(&mut self, _slot: u32, bits: &[u32]) -> Result<(), Error> {
            self.calls.push("first_mask");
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

        fn missed(&self, _slot: u32) -> Option<Miss> {
            Some(Miss {
                reason: StoreReason::Cold,
                shared: 1,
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

    fn window_once(timed: &mut TimedTarget<'_, ProbeTarget>, tokens: &[u32]) {
        let draws = vec![0u64; tokens.len()];
        let mut rows: Vec<LogprobRow> = (0..tokens.len()).map(|_| LogprobRow::default()).collect();
        let mut segs = [Segment {
            slot: 0,
            start: 0,
            tokens,
            parents: None,
            draws: &draws,
            sampling: None,
            masks: &[],
            logprobs: None,
            logrows: &mut rows,
        }];
        let mut choices = vec![Vec::new()];
        timed.window(&mut segs, &mut choices).unwrap();
    }

    /// Port-added: the timed target charges prefill, window and commit phases,
    /// accounts pending window rows on the next window/keep and on release,
    /// keeps an erroring keep pending, and hides the slots upstream's timed
    /// vtable omits.
    #[test]
    fn port_added_timed_target_phases_pending_and_capabilities() {
        let path = std::env::temp_dir().join(format!(
            "tf-dsv41-phases-timed-{}-{}.json",
            std::process::id(),
            phases::now_ns()
        ));
        let mut p = Phases::new(Mode::Wall);
        p.path = Some(path.to_string_lossy().into_owned());
        let mut timed = TimedTarget::new(
            ProbeTarget {
                mask: true,
                ..ProbeTarget::default()
            },
            &p,
        );

        // Capabilities exposed by upstream's forward vtable.
        {
            let t = timed.target();
            assert!(t.has_scored_prompt());
            assert!(t.has_admit());
            assert!(t.has_begin());
            assert!(t.has_piece());
            assert!(t.has_finish());
            assert!(t.has_tail());
            assert!(t.has_pieces_run());
            assert!(t.has_replays());
            assert!(t.has_warm());
            assert!(t.has_images());
            assert!(t.has_first_mask());
            assert!(t.masks());
            assert!(t.has_pieces());
            assert!(t.has_resumed());
            // Slots omitted by upstream's timed vtable fall back to defaults.
            assert!(!t.has_release_checked());
            assert!(!t.has_available());
            assert!(t.available(4));
            assert!(!t.has_missed());
            assert!(t.last_miss(0).is_none());
            assert!(!t.has_history());
            assert!(!t.keeps_history());
            assert!(t.history(0, 0, 1).is_none());
        }

        // Every timed call charges one prefill (including errors), and the
        // untimed forwarders pass through without phase counts.
        let mut row = LogprobRow::default();
        assert_eq!(
            7,
            timed
                .target()
                .scored_prompt(0, &[1, 2], None, 2, 1, &mut row, false)
                .unwrap()
        );
        assert_eq!(1, phase_n(&p, "prefill"));
        assert_eq!(3, timed.prefill(0, &[1], None, 1).unwrap());
        assert_eq!(2, phase_n(&p, "prefill"));
        assert!(timed.begin(0, &[1]).is_ok());
        assert!(timed.piece(0, &[1], 0, 1, false).is_ok());
        assert_eq!(9, timed.finish(0, &[1], None, 1).unwrap());
        assert_eq!(Some(8), timed.tail(0, &[1], None, 1).unwrap());
        timed
            .pieces(&[Piece {
                slot: 0,
                ids: &[1],
                start: 0,
                end: 1,
                save: false,
            }])
            .unwrap();
        timed.replays(&[Final { slot: 0, ids: &[1] }]).unwrap();
        assert_eq!(8, phase_n(&p, "prefill"));
        timed.inner.fail_prefill = true;
        assert!(timed.prefill(0, &[1], None, 1).is_err());
        assert_eq!(9, phase_n(&p, "prefill"));

        // Untimed calls keep their phase counts unchanged.
        let prefill_before = phase_n(&p, "prefill");
        timed.admit(0, 12);
        timed.warm(&[Warm {
            slot: 0,
            start: 0,
            ids: &[1],
        }]);
        timed
            .images(
                0,
                &[Image {
                    pixels: &[],
                    gh: 1,
                    gw: 1,
                    at: 0,
                    tokens: 0,
                    content_size: None,
                    hash: 0,
                }],
            )
            .unwrap();
        timed.inner.mask = true;
        timed.first_mask(0, &[1]).unwrap();
        assert_eq!(
            Taps::default().rows,
            timed.taps(0).rows,
            "taps is forwarded untimed"
        );
        assert_eq!(5, timed.resumed(0));
        assert_eq!(prefill_before, phase_n(&p, "prefill"));
        timed.release_checked(1).unwrap();
        assert!(timed.inner.calls.contains(&"release"));
        assert!(!timed.inner.calls.contains(&"release_checked"));
        timed.inner.calls.clear();

        // Window rows are pending until the next window, keep, or release.
        window_once(&mut timed, &[1, 2, 3, 4]);
        assert_eq!(4, timed.pending);
        assert_eq!(1, phase_n(&p, "window"));
        assert_eq!(0, p.rounds.get());
        window_once(&mut timed, &[1, 2, 3]);
        assert_eq!(2, phase_n(&p, "window"));
        assert_eq!(1, p.rounds.get());
        assert_eq!(4, p.tokens.get());
        assert_eq!(3, timed.pending);

        timed.inner.fail_keep = true;
        assert!(timed.keep(0, &[1, 2]).is_err());
        assert_eq!(1, phase_n(&p, "commit"));
        assert_eq!(1, p.rounds.get());
        assert_eq!(3, timed.pending);

        timed.inner.fail_keep = false;
        timed.keep(0, &[1, 2]).unwrap();
        assert_eq!(2, phase_n(&p, "commit"));
        assert_eq!(2, p.rounds.get());
        assert_eq!(6, p.tokens.get());
        assert_eq!(0, timed.pending);

        // Release drops pending rows and flushes the report to the path.
        window_once(&mut timed, &[1, 2]);
        assert_eq!(2, timed.pending);
        timed.release(2);
        assert_eq!(0, timed.pending);
        let report = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let v: serde_json::Value = serde_json::from_str(&report).unwrap();
        assert_eq!(2, v.get("rounds").unwrap().as_u64().unwrap());
        assert_eq!(6, v.get("tokens").unwrap().as_u64().unwrap());
        assert_eq!(
            3,
            v.get("window").unwrap().get("n").unwrap().as_u64().unwrap()
        );
        assert_eq!(
            2,
            v.get("commit").unwrap().get("n").unwrap().as_u64().unwrap()
        );
    }

    /// Port-added: the timed target silently drops `first_mask` when the
    /// inner target has no mask slot (upstream `firstMask` null check), while
    /// still advertising `masks()` through its own vtable slot.
    #[test]
    fn port_added_timed_target_first_mask_without_inner_slot_is_noop() {
        let p = Phases::new(Mode::Off);
        let mut timed = TimedTarget::new(ProbeTarget::default(), &p);
        assert!(timed.has_first_mask());
        assert!(timed.masks());
        assert!(!timed.inner.has_first_mask());
        timed.first_mask(0, &[1, 2, 3, 4]).unwrap();
        assert!(!timed.inner.calls.contains(&"first_mask"));

        timed.inner.mask = true;
        assert!(timed.first_mask(0, &[1, 2, 3]).is_err());
        assert!(timed.inner.calls.contains(&"first_mask"));
    }

    struct ProbePass {
        calls: Vec<&'static str>,
        begin: bool,
        collect: bool,
        arm: bool,
        fail_propose: bool,
        markov: bool,
    }

    impl Pass for ProbePass {
        fn ingest(
            &mut self,
            _slot: u32,
            _start: u64,
            _taps: Taps<'_>,
            _rows: &[u32],
        ) -> Result<(), Error> {
            self.calls.push("ingest");
            Ok(())
        }

        fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
            self.calls.push("propose");
            if self.fail_propose {
                return Err(named_error("ProposeFailed"));
            }
            for (a, o) in asks.iter().zip(out.iter_mut()) {
                let _ = a.params;
                o.drafts[0] = a.slot;
            }
            Ok(())
        }

        fn reset(&mut self, _slot: u32) {
            self.calls.push("reset");
        }

        fn markov(&self) -> Option<Markov<'_>> {
            if self.markov {
                static W1: [u16; 1] = [0];
                static W2: [u16; 1] = [0];
                Some(Markov {
                    w1: &W1,
                    w2: &W2,
                    rank: 1,
                    conf: None,
                })
            } else {
                None
            }
        }

        fn has_begin(&self) -> bool {
            self.begin
        }

        fn begin(&mut self, _asks: &[Ask]) -> Result<(), Error> {
            self.calls.push("begin");
            Ok(())
        }

        fn has_collect(&self) -> bool {
            self.collect
        }

        fn collect(&mut self, _out: &mut [Proposal<'_>]) -> Result<(), Error> {
            self.calls.push("collect");
            Ok(())
        }

        fn has_arm(&self) -> bool {
            self.arm
        }

        fn arm(&mut self, _slot: u32, _start: u64, _rows: u32, _sampled: bool) {
            self.calls.push("arm");
        }
    }

    fn probe_pass() -> ProbePass {
        ProbePass {
            calls: Vec::new(),
            begin: true,
            collect: true,
            arm: true,
            fail_propose: false,
            markov: true,
        }
    }

    /// Port-added: the timed pass charges draft for ingest, draft.pass for
    /// propose/collect and spec for begin, forwards reset/arm/markov untimed,
    /// and preserves the inner pass's begin/collect/arm slot selection.
    #[test]
    fn port_added_timed_pass_phases_and_capabilities() {
        let p = Phases::new(Mode::Wall);
        let mut timed = TimedPass::new(probe_pass(), &p);
        {
            let t = timed.pass();
            assert!(t.has_begin());
            assert!(t.has_collect());
            assert!(t.has_arm());
        }
        timed.ingest(0, 0, Taps::default(), &[1]).unwrap();
        assert_eq!(1, phase_n(&p, "draft"));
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
        timed.propose(&asks, &mut out).unwrap();
        assert_eq!(1, phase_n(&p, "draft.pass"));
        timed.begin(&asks).unwrap();
        assert_eq!(1, phase_n(&p, "spec"));
        timed.collect(&mut out).unwrap();
        assert_eq!(2, phase_n(&p, "draft.pass"));
        timed.inner.fail_propose = true;
        assert!(timed.propose(&asks, &mut out).is_err());
        assert_eq!(3, phase_n(&p, "draft.pass"));
        timed.inner.fail_propose = false;

        let prefill_before = phase_n(&p, "prefill");
        timed.reset(2);
        timed.arm(2, 0, 1, true);
        assert!(timed.markov().is_some());
        assert_eq!(prefill_before, phase_n(&p, "prefill"));
        assert_eq!(
            vec![
                "ingest", "propose", "begin", "collect", "propose", "reset", "arm"
            ],
            timed.inner.calls
        );

        // Without inner begin: the vtable_begin is not selected, so all three
        // slots are absent and the wrapper's begin/collect refuse NoBegin.
        let p2 = Phases::new(Mode::Wall);
        let mut plain = TimedPass::new(
            ProbePass {
                begin: false,
                collect: false,
                arm: false,
                fail_propose: false,
                markov: false,
                calls: Vec::new(),
            },
            &p2,
        );
        assert!(!plain.has_begin());
        assert!(!plain.has_collect());
        assert!(!plain.has_arm());
        assert_eq!("NoBegin", plain.begin(&asks).unwrap_err().to_string());
        assert_eq!(1, phase_n(&p2, "spec"));
        assert_eq!("NoBegin", plain.collect(&mut out).unwrap_err().to_string());
        assert_eq!(1, phase_n(&p2, "draft.pass"));
        plain.arm(2, 0, 1, false);
        plain.reset(2);
        assert!(plain.markov().is_none());
        assert_eq!(vec!["reset"], plain.inner.calls);

        // Inner begin without collect/arm: vtable_begin exposes collect/arm
        // slots, the wrappers refuse collect and ignore arm.
        let p3 = Phases::new(Mode::Wall);
        let mut partial = TimedPass::new(
            ProbePass {
                begin: true,
                collect: false,
                arm: false,
                fail_propose: false,
                markov: false,
                calls: Vec::new(),
            },
            &p3,
        );
        assert!(partial.has_begin());
        assert!(partial.has_collect());
        assert!(partial.has_arm());
        assert_eq!(
            "NoBegin",
            partial.collect(&mut out).unwrap_err().to_string()
        );
        partial.arm(2, 0, 1, true);
        partial.begin(&asks).unwrap();
        assert_eq!(vec!["begin"], partial.inner.calls);
        assert_eq!(1, phase_n(&p3, "draft.pass"));
        assert_eq!(1, phase_n(&p3, "spec"));
        assert_eq!(2, drafts[0]);
    }
}
