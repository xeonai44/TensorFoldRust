//! Gemma 4's prompt pass a chunk a call: today's cuts, a chunk a step, marks
//! after the drafter's absorb.
//!
//! Port of `zig/src/families/gemma4/prefill_steps.zig` (50 lines) and its
//! host-testable stepping rule. The Metal `Run` (prompt encode, taps, logits)
//! stays a device-bound gap.

use std::sync::atomic::Ordering;

use tensorfold_lanes::{Error, Stream};

/// A chunk's image span (upstream `prompt.Span` fields the cut reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub n: usize,
}

/// A chunk from `at`: `rows` at most, cut at planned starts and kept marks,
/// never inside an image's span (prefill_steps.zig:7 `chunkEnd`).
#[must_use]
pub fn chunk_end(
    len: usize,
    at: usize,
    rows: usize,
    chunks: &[u32],
    marks: &[u32],
    spans: &[Span],
) -> usize {
    let mut end = len.min(at.saturating_add(rows));
    // planned chunk starts and kept marks cut a chunk (resumed and fresh
    // passes cut alike past them)
    for cuts in [chunks, marks] {
        for &x in cuts {
            let x = x as usize;
            if x > at && x < end {
                end = x;
            }
        }
    }
    // an image's rows see each other on sliding layers: no cut inside one
    // (before it, or past it when it leads)
    for span in spans {
        if span.at < end && span.at + span.n > end {
            end = if span.at > at { span.at } else { span.at + span.n };
        }
    }
    end
}

/// A stream's pass in progress: its next chunk's first row, and a mark kept
/// once its drafter has absorbed the chunk (prefill_steps.zig:21 `Fill`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub mark: Option<u32>,
}

/// One chunk's work (upstream's `r: anytype` with `run` and `keep`).
pub trait Run {
    fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error>;
    fn keep(&mut self, s: &mut Stream<'_>, at: u32);
}

/// One chunk of `s` from `f.at` through `r` (`run`, `keep`); `later` keeps
/// marks at the next call. True once all in (prefill_steps.zig:24 `step`).
///
/// # Errors
/// [`Error::Cancelled`] when the stream was cancelled, or the run's refusal.
pub fn step<R: Run>(
    r: &mut R,
    s: &mut Stream<'_>,
    f: &mut Fill,
    rows: usize,
    spans: &[Span],
    later: bool,
) -> Result<bool, Error> {
    if let Some(m) = f.mark {
        // the drafter absorbed the last chunk: the state kept there carries
        // its context
        r.keep(s, m);
    }
    f.mark = None;
    if s.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let len = s.prompt().len();
    let end = chunk_end(len, f.at, rows, s.chunks, s.reuse.marks, spans);
    r.run(s, f.at, end)?;
    s.fill_at.store(end as u32, Ordering::Relaxed);
    f.at = end;
    if s.reuse.marks.contains(&(end as u32)) {
        if later && end < len {
            f.mark = Some(end as u32);
        } else {
            r.keep(s, end as u32);
        }
    }
    Ok(end == len)
}

/// Rows a tap holds: `rows` from `start`, written at generation `gen` (None:
/// current until rewritten by the stream) (prefill_steps.zig:40 `Held`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub start: u64,
    pub rows: usize,
    pub generation: Option<u64>,
}

/// Whether `h` holds `[start, start + count)` and nothing has overwritten it
/// since (its generation is `now`) (prefill_steps.zig:43 `holds`).
#[must_use]
pub fn holds(h: Held, now: u64, start: u64, count: u32) -> bool {
    if let Some(g) = h.generation {
        if g != now {
            return false;
        }
    }
    count > 0
        && start >= h.start
        && start.saturating_add(count as u64) <= h.start.saturating_add(h.rows as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use tensorfold_lanes::stream::{Spec, Stream};

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Chunk { id: u8, at: usize, end: usize },
        Keep(u32),
    }

    struct Rec<'a> {
        log: &'a mut Vec<Event>,
    }

    impl Run for Rec<'_> {
        fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error> {
            self.log.push(Event::Chunk {
                id: s.id.as_bytes()[0],
                at,
                end,
            });
            Ok(())
        }

        fn keep(&mut self, _: &mut Stream<'_>, at: u32) {
            self.log.push(Event::Keep(at));
        }
    }

    /// The cuts of main's whole loop (backend.zig before #3021), copied as
    /// they were: every stepped pass must equal them (prefill_steps_test.zig:13).
    fn main_cuts(
        len: usize,
        from: usize,
        rows: usize,
        chunks: &[u32],
        marks: &[u32],
        spans: &[Span],
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        while at < len {
            let end = chunk_end(len, at, rows, chunks, marks, spans);
            out.push((at, end));
            at = end;
        }
        out
    }

    const PROMPT_LEN: usize = 1300;
    const PLANNED: [u32; 1] = [700];
    const KEPT: [u32; 1] = [900];
    const IMAGES: [Span; 1] = [Span { at: 480, n: 100 }];

    /// Mirrors prefill_steps_test.zig:51 (host half): one call runs one chunk
    /// at today's cut, and the calls' chunks are the whole loop's. The engine
    /// and stepped wrapper walks (prefill_steps_test.zig:170,237) need the
    /// deferred lane stepped pass and stay documented gaps.
    #[test]
    fn gemma_metal_steps_one_call_runs_one_chunk_at_todays_cut_and_the_callss_chunks_are_the_whole_loops()
    {
        let ids: Vec<u32> = (0..PROMPT_LEN).map(|i| (i % 97 + 3) as u32).collect();
        let want = main_cuts(PROMPT_LEN, 0, 512, &PLANNED, &KEPT, &IMAGES);
        assert_eq!(want, vec![(0, 480), (480, 700), (700, 900), (900, 1300)]);
        for later in [false, true] {
            let mut s = Stream::init(Spec {
                chunks: &PLANNED,
                ..Spec::new("s", &ids, 4)
            });
            s.reuse.marks = &KEPT;
            let mut log = Vec::new();
            let mut f = Fill::default();
            for (i, w) in want.iter().enumerate() {
                let before = log.len();
                let done = step(&mut Rec { log: &mut log }, &mut s, &mut f, 512, &IMAGES, later).unwrap();
                assert_eq!(i + 1 == want.len(), done);
                let ran = log[before..]
                    .iter()
                    .find_map(|e| match e {
                        Event::Chunk { id, at, end } => Some((*id, *at, *end)),
                        Event::Keep(_) => None,
                    })
                    .expect("a chunk ran");
                assert_eq!(ran, (b's', w.0, w.1));
                assert_eq!(
                    1,
                    log[before..]
                        .iter()
                        .filter(|e| matches!(e, Event::Chunk { .. }))
                        .count()
                );
                assert_eq!(w.1 as u32, s.fill_at.load(Ordering::Relaxed));
            }
            assert_eq!(5, log.len());
            assert_eq!(Event::Keep(900), log[3]);
        }
        // a resumed pass from the planned start at 700 cuts as the whole loop
        // does from there
        let resumed = main_cuts(PROMPT_LEN, 700, 512, &PLANNED, &KEPT, &IMAGES);
        let mut s = Stream::init(Spec {
            chunks: &PLANNED,
            ..Spec::new("s", &ids, 4)
        });
        s.reuse.marks = &KEPT;
        let mut log = Vec::new();
        let mut f = Fill { at: 700, mark: None };
        while !step(&mut Rec { log: &mut log }, &mut s, &mut f, 512, &IMAGES, false).unwrap() {}
        let got: Vec<(usize, usize)> = log
            .iter()
            .filter_map(|e| match e {
                Event::Chunk { at, end, .. } => Some((*at, *end)),
                Event::Keep(_) => None,
            })
            .collect();
        assert_eq!(resumed, got);
    }

    /// Port-added: a cancelled stream stops before its chunk runs.
    #[test]
    fn port_added_a_cancelled_stream_stops_before_its_chunk_runs() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct Cancel(Rc<Cell<bool>>);
        impl tensorfold_lanes::stream::CancelCheck for Cancel {
            fn is_cancelled(&mut self) -> bool {
                self.0.get()
            }
        }
        let flag = Rc::new(Cell::new(true));
        let ids = [1u32, 2, 3];
        let mut s = Stream::init(Spec {
            cancel_check: Some(Box::new(Cancel(flag))),
            ..Spec::new("c", &ids, 1)
        });
        let mut log = Vec::new();
        let mut f = Fill::default();
        assert_eq!(
            step(&mut Rec { log: &mut log }, &mut s, &mut f, 4, &[], false).err(),
            Some(Error::Cancelled)
        );
        assert!(log.is_empty());
        let _ = VecDeque::<u32>::new();
    }

    /// Port-added: a tap's held range and generation follow `holds`.
    #[test]
    fn port_added_a_taps_held_range_and_generation_follow_holds() {
        let h = Held {
            start: 10,
            rows: 5,
            generation: Some(7),
        };
        assert!(holds(h, 7, 10, 1));
        assert!(holds(h, 7, 13, 2));
        assert!(!holds(h, 7, 14, 2));
        assert!(!holds(h, 7, 9, 1));
        assert!(!holds(h, 8, 10, 1));
        assert!(!holds(h, 7, 10, 0));
        let current = Held {
            generation: None,
            ..h
        };
        assert!(holds(current, 99, 10, 5));
    }
}
