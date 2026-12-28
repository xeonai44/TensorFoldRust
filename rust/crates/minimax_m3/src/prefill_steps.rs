//! MiniMax-M3 Metal's prompt pass a chunk a call (#3021): today's cuts, a chunk
//! a step, marks after the absorb.
//!
//! Port of `zig/src/families/minimax_m3/prefill_steps.zig` (52 lines) and its
//! pure host tests from `prefill_steps_test.zig`. The lanes engine and drafter
//! integration tests (a stream decoding between another's chunks, a drafter
//! absorbing each chunk's taps) need the Metal backend wrapper and stay gaps.

use std::sync::atomic::Ordering;

use tensorfold_lanes::Stream;

/// A chunk from `at`: `rows` at most, cut at a planned chunk start and a kept
/// mark inside it (main's feed loop body).
///
/// Upstream: `prefill_steps.zig:7  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(len: usize, at: usize, rows: usize, chunks: &[u32], marks: &[u32]) -> usize {
    let mut end = len.min(at + rows);
    for &x in chunks {
        let x = x as usize;
        if x > at && x < end {
            end = x;
        }
    }
    for &x in marks {
        let x = x as usize;
        if x > at && x < end {
            end = x;
        }
    }
    end
}

/// A stream's pass in progress: its next chunk's first row, and a mark kept
/// once its drafter has absorbed the chunk.
///
/// Upstream: `prefill_steps.zig:19  pub const Fill`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub mark: Option<u32>,
}

/// What `step` drives on a backend: one chunk's forward and one kept mark.
///
/// Upstream: `prefill_steps.zig:22  pub fn step` (its `r` parameter, `run` and
/// `keep`).
pub trait Runner {
    /// Run the chunk `[at, end)`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), tensorfold_lanes::Error>;

    /// Keep the prompt state through `at` tokens.
    fn keep(&mut self, s: &mut Stream<'_>, at: u32);
}

/// One chunk of `s` from `f.at` through `r` (`run`, `keep`); `later` keeps
/// marks at the next call. True once all in.
///
/// Upstream: `prefill_steps.zig:22  pub fn step`.
///
/// # Errors
/// `Cancelled` when the stream is cancelled before the chunk, or the runner's
/// refusal.
pub fn step<R: Runner>(
    r: &mut R,
    s: &mut Stream<'_>,
    f: &mut Fill,
    rows: usize,
    later: bool,
) -> Result<bool, tensorfold_lanes::Error> {
    if let Some(m) = f.mark {
        // the drafter absorbed the last chunk: the state kept there carries its
        // context
        r.keep(s, m);
    }
    f.mark = None;
    if s.is_cancelled() {
        return Err(tensorfold_lanes::Error::Cancelled);
    }
    let len = s.prompt().len();
    let end = chunk_end(len, f.at, rows, s.chunks, s.reuse.marks);
    r.run(s, f.at, end)?;
    s.fill_at
        .store(u32::try_from(end).unwrap_or(u32::MAX), Ordering::Relaxed);
    f.at = end;
    let end32 = u32::try_from(end).unwrap_or(u32::MAX);
    if s.reuse.marks.contains(&end32) {
        if later && end < len {
            f.mark = Some(end32);
        } else {
            r.keep(s, end32);
        }
    }
    Ok(end == len)
}

/// The host cancels between chunks: the state at the pass's last chunk end is
/// kept (no prompt work runs).
///
/// Upstream: `prefill_steps.zig:38  pub fn cancel` and
/// `stream.zig:397  keepInterruptedPrefill`.
pub fn cancel(s: &mut Stream<'_>, f: Option<Fill>) {
    if let Some(x) = f {
        let sp: *mut Stream<'_> = s;
        if let Some(hook) = s.reuse.hook.as_mut() {
            hook.at(sp, u32::try_from(x.at).unwrap_or(u32::MAX));
        }
    }
}

/// Rows a scratch holds: `rows` from `start`, written at forward `gen` (until
/// the next forward rewrites it).
///
/// Upstream: `prefill_steps.zig:43  pub const Held`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub start: u64,
    pub rows: usize,
    /// Upstream's `gen`: the forward generation that wrote the rows.
    pub generation: u64,
}

/// Whether `h` holds `[start, start + count)` and no forward has rewritten the
/// scratch since (its gen is `now`).
///
/// Upstream: `prefill_steps.zig:46  pub fn holds`.
#[must_use]
pub fn holds(h: Held, now: u64, start: u64, count: u32) -> bool {
    h.generation == now
        && count > 0
        && start >= h.start
        && start + u64::from(count) <= h.start + h.rows as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    use tensorfold_lanes::stream::{Reuse, Spec};
    use tensorfold_lanes::Stream;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Chunk { at: usize, end: usize },
        Keep(u32),
    }

    /// Records each chunk run and each kept mark, as `prompt_pass.zig`'s `Run`
    /// does on the device.
    ///
    /// Upstream: `prefill_steps_test.zig:27  const Rec`.
    struct Rec {
        log: Vec<Event>,
    }

    impl Runner for Rec {
        fn run(
            &mut self,
            _s: &mut Stream<'_>,
            at: usize,
            end: usize,
        ) -> Result<(), tensorfold_lanes::Error> {
            self.log.push(Event::Chunk { at, end });
            Ok(())
        }

        fn keep(&mut self, _s: &mut Stream<'_>, at: u32) {
            self.log.push(Event::Keep(at));
        }
    }

    /// The cuts of main's feed loop (backend.zig before #3021), copied as they
    /// were: rows from `base`, cuts inside a chunk.
    ///
    /// Upstream: `prefill_steps_test.zig:11  fn mainCuts`.
    fn main_cuts(
        total: usize,
        base: usize,
        rows: usize,
        planned: &[u32],
        kept_marks: &[u32],
    ) -> Vec<[usize; 2]> {
        let mut out = Vec::new();
        let n = total - base; // feed's ids: the prompt past the restored state
        let mut at: usize = 0;
        while at < n {
            let mut end = n.min(at + rows);
            for &x in planned {
                let x = x as usize;
                if x > base + at && x < base + end {
                    end = x - base;
                }
            }
            for &x in kept_marks {
                let x = x as usize;
                if x > base + at && x < base + end {
                    end = x - base;
                }
            }
            out.push([base + at, base + end]);
            at = end;
        }
        out
    }

    /// A 29-token prompt at an 8-row cap: planned starts at 3 and 20, a kept
    /// mark at 11.
    const LEN: usize = 29;
    const CAP: usize = 8;
    const CHUNKS: [u32; 2] = [3, 20];
    const MARKS: [u32; 1] = [11];

    fn stream<'a>(prompt: &'a [u32], id: &'a str) -> Stream<'a> {
        let mut spec = Spec::new(id, prompt, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            ..Reuse::default()
        };
        Stream::init(spec)
    }

    /// Mirrors prefill_steps_test.zig:51: grouped expert widths require the Q8
    /// opt-in (the same table as expert_choice.rs).
    #[test]
    fn grouped_expert_widths_require_the_q8_opt_in() {
        use crate::expert_choice::grouped_expert_slot;
        for q8_opt_in in [false, true] {
            assert_eq!(grouped_expert_slot(3, q8_opt_in), Some(0));
            assert_eq!(grouped_expert_slot(4, q8_opt_in), Some(1));
            for bits in [0, 1, 2, 5, 6, 7, 9, 255] {
                assert_eq!(grouped_expert_slot(bits, q8_opt_in), None);
            }
        }
        assert_eq!(grouped_expert_slot(8, false), None);
        assert_eq!(grouped_expert_slot(8, true), Some(2));
    }

    /// Mirrors prefill_steps_test.zig:64: one call runs one chunk at today's
    /// cut, and the calls' chunks are the whole loop's.
    #[test]
    fn one_call_runs_one_chunk_at_todays_cut_and_the_calls_chunks_are_the_whole_loops() {
        let ids: Vec<u32> = (0..LEN).map(|i| (i % 97 + 3) as u32).collect();
        let want = main_cuts(LEN, 0, CAP, &CHUNKS, &MARKS);
        assert_eq!(
            want,
            vec![
                [0, 3],
                [3, 11],
                [11, 19],
                [19, 20],
                [20, 28],
                [28, 29]
            ]
        );
        for later in [false, true] {
            let mut s = stream(&ids, "s");
            let mut rec = Rec { log: Vec::new() };
            let mut f = Fill { at: 0, mark: None };
            for (i, w) in want.iter().enumerate() {
                let before = rec.log.len();
                let done =
                    step(&mut rec, &mut s, &mut f, CAP, later).expect("the fake runner runs");
                assert_eq!(i + 1 == want.len(), done);
                let mut chunks = 0usize;
                let mut ran = None;
                for e in &rec.log[before..] {
                    if let Event::Chunk { at, end } = *e {
                        chunks += 1;
                        if ran.is_none() {
                            ran = Some([at, end]);
                        }
                    }
                }
                assert_eq!(ran, Some(*w)); // exactly today's chunk
                assert_eq!(chunks, 1); // and only one a call
                assert_eq!(s.fill_at.load(Ordering::Relaxed), w[1] as u32);
                // the mark at 11: kept at once by the whole pass, at the next
                // call's start by a drafting stream
                if i == 1 {
                    assert_eq!(rec.log.len(), if later { 2 } else { 3 });
                }
            }
            assert_eq!(rec.log.len(), 7);
            assert_eq!(rec.log[2], Event::Keep(11)); // before the chunk after it, in both
            assert_eq!(rec.log.last(), Some(&Event::Chunk { at: 28, end: 29 }));
        }
        // a pass resumed from a kept state at 11 cuts as main's loop does from
        // there
        let resumed = main_cuts(LEN, 11, CAP, &CHUNKS, &MARKS);
        let mut s = stream(&ids, "s");
        let mut rec = Rec { log: Vec::new() };
        let mut f = Fill {
            at: 11,
            mark: None,
        };
        while !step(&mut rec, &mut s, &mut f, CAP, false).expect("the fake runner runs") {}
        let got: Vec<[usize; 2]> = rec
            .log
            .iter()
            .filter_map(|e| match *e {
                Event::Chunk { at, end } => Some([at, end]),
                Event::Keep(_) => None,
            })
            .collect();
        assert_eq!(got, resumed);
    }

    /// Mirrors prefill_steps_test.zig:109: a cancel between chunks keeps the
    /// state at the last chunk's end.
    #[test]
    fn a_cancel_between_chunks_keeps_the_state_at_the_last_chunks_end() {
        let ids: Vec<u32> = (0..LEN).map(|i| (i + 3) as u32).collect();
        let kept = Rc::new(Cell::new(None::<u32>));
        let hook_kept = Rc::clone(&kept);
        let mut spec = Spec::new("x", &ids, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            hook: Some(tensorfold_lanes::stream::MarkHook::new(
                move |_s: *mut Stream<'_>, row: u32| {
                    hook_kept.set(Some(row));
                },
            )),
            ..Reuse::default()
        };
        let mut s = Stream::init(spec);
        let mut rec = Rec { log: Vec::new() };
        let mut f = Fill { at: 0, mark: None };
        for _ in 0..3 {
            assert!(!step(&mut rec, &mut s, &mut f, CAP, false).expect("the fake runner runs"));
        }
        cancel(&mut s, Some(f));
        assert_eq!(kept.get(), Some(19)); // rows 0..19 are in; no chunk ran for the cancel
        let chunks = rec
            .log
            .iter()
            .filter(|e| matches!(e, Event::Chunk { .. }))
            .count();
        assert_eq!(chunks, 3);
        kept.set(None);
        cancel(&mut s, None); // no pass in progress: nothing kept
        assert_eq!(kept.get(), None);
    }

    /// Port-added: a cancelled stream refuses the next chunk before running it.
    #[test]
    fn port_added_cancelled_stream_stops_before_the_next_chunk() {
        struct Cancelled;
        impl tensorfold_lanes::stream::CancelCheck for Cancelled {
            fn is_cancelled(&mut self) -> bool {
                true
            }
        }
        let ids: Vec<u32> = (0..LEN).map(|i| i as u32).collect();
        let mut spec = Spec::new("c", &ids, 4);
        spec.chunks = &CHUNKS;
        spec.cancel_check = Some(Box::new(Cancelled));
        let mut s = Stream::init(spec);
        let mut rec = Rec { log: Vec::new() };
        let mut f = Fill { at: 0, mark: None };
        assert_eq!(
            step(&mut rec, &mut s, &mut f, CAP, false),
            Err(tensorfold_lanes::Error::Cancelled)
        );
        assert!(rec.log.is_empty());
        assert_eq!(f.at, 0);
    }

    /// Port-added: the tap-held window checks generation and range (upstream
    /// prefill_steps_test.zig:215's generation rule).
    #[test]
    fn port_added_tap_holds_are_contiguous_and_generation_checked() {
        let h = Held {
            start: 8,
            rows: 4,
            generation: 7,
        };
        assert!(holds(h, 7, 8, 4));
        assert!(holds(h, 7, 10, 2));
        assert!(!holds(h, 8, 8, 4)); // stale scratch
        assert!(!holds(h, 7, 8, 0)); // no rows
        assert!(!holds(h, 7, 11, 2)); // past the window
        assert!(!holds(h, 7, 7, 2)); // before the window
        assert!(!holds(
            Held {
                start: 0,
                rows: 0,
                generation: 0
            },
            0,
            0,
            1
        ));
    }
}
