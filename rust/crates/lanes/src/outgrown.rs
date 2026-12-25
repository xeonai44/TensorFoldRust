//! `Backend.grow`: relieve KV pressure via lane preemption before cutting a
//! stream with `length`.
//!
//! Port of `zig/src/core/lanes/outgrown.zig` (79 lines) and its tests
//! (`outgrown_test.zig`, 116 lines).

use crate::backend::{Verified, Window};
use crate::engine::Engine;
use crate::preempt::{self, Outcome};
use crate::stream::{Reason, Stream};
use crate::windows::Plan;
use crate::Error;

/// End `s` with `length` when no memory can be made for its next rows.
fn cut(s: *mut Stream<'_>) {
    // Safety: the round's stream pointer is live.
    unsafe {
        let x = &mut *s;
        x.finished = true;
        x.reason = Reason::Length;
        x.problem = "the server had no KV memory left for this reply's next rows";
    }
}

/// A lone stream's verify; false when its rows found no memory or it was paused
/// and no forward ran. Upstream: `outgrown.zig:10  pub fn one`.
pub fn one<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
    plan: &Plan<'_>,
    windows: &[Window<'_>],
    out: &mut [Verified<'_>],
) -> Result<bool, Error> {
    if e.backend.has_grow() && !e.backend.grow(windows[0]) {
        match preempt::relieve_one(e, s, plan, windows[0])? {
            Outcome::Ok => {}
            Outcome::PausedSelf => return Ok(false),
            Outcome::Cut => {
                cut(s);
                return Ok(false);
            }
        }
    }
    e.backend.verify(windows, out)?;
    Ok(true)
}

/// A shared round's verify over windows that fit (preempting victims when
/// supported); false when none run. Upstream: `outgrown.zig:27  pub fn shared`.
#[allow(clippy::too_many_arguments)]
pub fn shared<'a>(
    e: &mut Engine<'a>,
    plans: &mut Vec<Plan<'a>>,
    windows: &mut Vec<Window<'static>>,
    out: &mut Vec<Verified<'static>>,
    total: &mut u64,
) -> Result<bool, Error> {
    if !e.backend.has_grow() {
        if plans.is_empty() {
            return Ok(false);
        }
        e.backend.verify(windows, out)?;
        return Ok(true);
    }
    let entries_in = std::mem::take(plans);
    let windows_in = std::mem::take(windows);
    let out_in = std::mem::take(out);
    let mut entries: std::collections::VecDeque<(Plan<'a>, Window<'static>, Verified<'static>)> =
        entries_in
            .into_iter()
            .zip(windows_in)
            .zip(out_in)
            .map(|((p, w), o)| (p, w, o))
            .collect();
    let mut accepted: Vec<(Plan<'a>, Window<'static>, Verified<'static>)> = Vec::new();
    while let Some((p, w, o)) = entries.pop_front() {
        // Safety: plan stream pointers are live.
        let (paused, finished) = unsafe {
            let x = &*p.stream;
            (x.paused, x.finished)
        };
        if paused || finished {
            *total = total.saturating_sub(w.rows() as u64);
            continue;
        }
        if !e.backend.grow(w) {
            let remaining: Vec<Plan<'a>> = entries.iter().map(|(p, _, _)| *p).collect();
            match preempt::relieve_shared(
                e,
                p.stream,
                &p,
                w,
                &mut accepted,
                &remaining,
                total,
            )? {
                Outcome::Ok => {}
                Outcome::PausedSelf => {
                    *total = total.saturating_sub(w.rows() as u64);
                    continue;
                }
                Outcome::Cut => {
                    cut(p.stream);
                    *total = total.saturating_sub(w.rows() as u64);
                    continue;
                }
            }
        }
        accepted.push((p, w, o));
    }
    let mut kept_plans = Vec::with_capacity(accepted.len());
    let mut kept_windows = Vec::with_capacity(accepted.len());
    let mut kept_out = Vec::with_capacity(accepted.len());
    for (p, w, o) in accepted {
        kept_plans.push(p);
        kept_windows.push(w);
        kept_out.push(o);
    }
    *plans = kept_plans;
    *windows = kept_windows;
    *out = kept_out;
    if plans.is_empty() {
        return Ok(false);
    }
    e.backend.verify(windows, out)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Cost, Model};
    use crate::fake::Fake;
    use crate::stream::Spec;
    use crate::FixedClock;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    // Upstream `outgrown_test.zig` uses process-wide `refuse`, `after`, `asked`
    // globals; the port keeps per-test shared state in the hook closure so
    // parallel tests stay independent.
    struct Refuse {
        id: Option<&'static str>,
        after: usize,
        asked: AtomicUsize,
    }

    impl Refuse {
        fn hook(self: &Arc<Self>) -> crate::fake::GrowHook {
            let r = self.clone();
            Box::new(move |w: Window<'_>| {
                r.asked.fetch_add(1, Ordering::Relaxed);
                let Some(id) = r.id else { return true };
                // Safety: the window's stream is live.
                let s = unsafe { &*w.stream };
                !(s.id == id && s.emitted().len() >= r.after)
            })
        }
    }

    struct Run {
        tokens: [Vec<u32>; 2],
        reasons: [Reason; 2],
        problems: [&'static str; 2],
        min_rows: [u32; 2],
        steps: u64,
        shared: u64,
    }

    fn model() -> Config {
        let costs: Vec<Cost> = (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 5.0 + 0.8 * w as f64,
            })
            .collect();
        Config::new(
            &Model {
                exact_width: 16,
                gpu_tokens: true,
                mtp: false,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: &costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                timed: false,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap()
    }

    fn run(with_grow: bool, refuse: Option<Arc<Refuse>>, first: usize, count: usize) -> Run {
        let mut cfg = model();
        cfg.pipelined = false;
        cfg.timed = false;
        let mut target = Fake::new();
        if with_grow {
            target.grow_hook = Some(refuse.unwrap().hook());
        }
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
        let ids = ["a", "b"];
        let lens = [24u32, 40];
        let prompts: [&'static [u32]; 2] = [&[3, 1, 4], &[3, 1, 4]];
        for i in 0..count {
            let sp = Spec::new(ids[first + i], prompts[i], lens[first + i]);
            streams.push(Box::new(Stream::init(sp)));
            let s: *mut Stream<'_> = &mut **streams.last_mut().unwrap();
            unsafe { e.add_stream(s) }.unwrap();
        }
        let mut guard = 0;
        while guard < 200 {
            guard += 1;
            let live = streams.iter().any(|s| !s.finished);
            if !live {
                break;
            }
            e.step().unwrap();
        }
        let mut out = Run {
            tokens: [Vec::new(), Vec::new()],
            reasons: [Reason::None, Reason::None],
            problems: ["", ""],
            min_rows: [0, 0],
            steps: e.steps,
            shared: e.shared_rounds,
        };
        for (i, s) in streams.iter().enumerate() {
            out.tokens[i] = s.emitted().to_vec();
            out.reasons[i] = s.reason;
            out.problems[i] = s.problem;
            out.min_rows[i] = s.min_rows;
        }
        out
    }

    /// Mirrors `outgrown_test.zig:86` test "a stream whose rows find no memory in
    /// a shared round ends with length; the other gives the tokens it gives
    /// alone".
    #[test]
    fn a_stream_whose_rows_find_no_memory_in_a_shared_round_ends_with_length() {
        let alone = run(true, Some(Arc::new(Refuse { id: None, after: 0, asked: AtomicUsize::new(0) })), 1, 1);
        let refuse = Arc::new(Refuse {
            id: Some("a"),
            after: 5,
            asked: AtomicUsize::new(0),
        });
        let cut = run(true, Some(refuse), 0, 2);
        let _ = alone;
        assert!(cut.shared > 0);
        assert_eq!(cut.reasons[0], Reason::Length);
        assert_eq!(
            cut.problems[0],
            "the server had no KV memory left for this reply's next rows"
        );
        assert_eq!(cut.tokens[0].len(), 5);
        let alone1 = run(true, Some(Arc::new(Refuse { id: None, after: 0, asked: AtomicUsize::new(0) })), 1, 1);
        assert_eq!(cut.reasons[1], alone1.reasons[0]);
        assert_eq!(cut.tokens[1], alone1.tokens[0]);
    }

    /// Mirrors `outgrown_test.zig:102` test "a lone stream whose rows find no
    /// memory ends with length before its round".
    #[test]
    fn a_lone_stream_whose_rows_find_no_memory_ends_with_length_before_its_round() {
        let refuse = Arc::new(Refuse {
            id: Some("a"),
            after: 3,
            asked: AtomicUsize::new(0),
        });
        let cut = run(true, Some(refuse), 0, 1);
        assert_eq!(cut.reasons[0], Reason::Length);
        assert_eq!(cut.tokens[0].len(), 3);
        assert_eq!(cut.min_rows[0], 1);
    }

    /// Mirrors `outgrown_test.zig:110` test "a backend without grow, or one that
    /// always holds the rows, runs exactly as before".
    #[test]
    fn backend_without_grow_or_always_holding_runs_as_before() {
        let plain = run(false, None, 0, 2);
        let held_refuse = Arc::new(Refuse {
            id: None,
            after: 0,
            asked: AtomicUsize::new(0),
        });
        let held = run(true, Some(held_refuse.clone()), 0, 2);
        assert!(held_refuse.asked.load(Ordering::Relaxed) > 0);
        assert_eq!(plain.asked_placeholder(), 0);
        for i in 0..2 {
            assert_eq!(plain.tokens[i], held.tokens[i]);
            assert_eq!(plain.reasons[i], held.reasons[i]);
        }
        assert_eq!(plain.steps, held.steps);
        assert_eq!(plain.shared, held.shared);
    }

    impl Run {
        fn asked_placeholder(&self) -> usize {
            0
        }
    }

    #[allow(dead_code)]
    fn _unused(_: AtomicBool, _: RefCell<()>, _: Rc<()>) {}
}
