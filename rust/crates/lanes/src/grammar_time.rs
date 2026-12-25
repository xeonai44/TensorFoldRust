//! Host grammar work, separate from the planner's cost clock and scoped to one
//! window or lane round.
//!
//! Port of `zig/src/core/lanes/grammar_time.zig` (63 lines). The upstream
//! `Clock { ptr, vtable }` copy becomes a raw clock pointer borrowed only for
//! the window's duration; `Profile` stays on the lane owner (or one per
//! parallel job, recorded back on the owner in stream order).

use crate::backend::Clock;
use crate::engine::Engine;
use crate::events::{f, Value};
use crate::grammar::{Constraint, Error, Window};
use crate::stream::Stream;
pub use tensorfold_engine::grammar_time::{Round, Sum};

/// Upstream: `grammar_time.zig:25  pub const Profile`.
#[derive(Clone)]
pub struct Profile {
    // The clock is only borrowed for the constraining call; upstream stores the
    // same ptr+vtable pair without a lifetime. The erased lifetime is never
    // read after that call returns (SAFETY at construction).
    clock: *mut (dyn Clock + 'static),
    pub total: Sum,
}

impl Profile {
    /// Upstream: `Profile` literal `{ .clock = e.clock }`.
    pub fn new(clock: &mut dyn Clock) -> Profile {
        // Safety: the raw pointer is used only while the caller's clock
        // reference is live (for one window/round call, as upstream's borrowed
        // Clock value is).
        let ptr: *mut (dyn Clock + 'static) =
            unsafe { std::mem::transmute::<*mut dyn Clock, *mut (dyn Clock + 'static)>(clock) };
        Profile {
            clock: ptr,
            total: Sum::default(),
        }
    }

    fn clock_ref(&self) -> Option<&dyn Clock> {
        if self.clock.is_null() {
            None
        } else {
            // Safety: the clock outlives the constraining call (upstream
            // stores the same borrowed Clock value).
            Some(unsafe { &*self.clock })
        }
    }

    /// Upstream: `grammar_time.zig:33  pub fn now`.
    pub fn now(&self) -> i128 {
        self.clock_ref()
            .and_then(|c| c.host_ns())
            .unwrap_or(0)
    }

    /// Upstream: `grammar_time.zig:38  pub fn since`.
    pub fn since(&self, began: i128) -> u64 {
        (self.now() - began).max(0) as u64
    }

    /// Whether the clock offers host_ns readings (upstream `vtable.host_ns != null`).
    pub fn has_host_ns(&self) -> bool {
        self.clock_ref().is_some_and(|c| c.host_ns().is_some())
    }
}

/// Upstream: `grammar_time.zig:42  pub fn window`.
pub fn window(
    c: &mut Constraint,
    tokens: &[u32],
    parents: &[i32],
    forced: bool,
    room: usize,
    profile: &mut Profile,
) -> Result<Window, Error> {
    let before = c.profile.replace(profile as *mut Profile);
    let began = profile.now();
    let result = c.window(tokens, parents, forced, room);
    profile.total.windows += 1;
    profile.total.window_ns += profile.since(began);
    c.profile = before;
    result
}

/// Upstream: `grammar_time.zig:57  pub fn record`.
pub fn record(e: &mut Engine<'_>, s: *mut Stream<'_>, p: &Profile) {
    if !p.has_host_ns() {
        return;
    }
    // Safety: the stream is live under the crate invariants (constrain runs
    // before the host can finish it).
    let (id, grammar_time) = unsafe {
        let x = &mut *s;
        x.grammar_time.add(p.total);
        (x.id, x.grammar_time)
    };
    let _ = grammar_time;
    // Safety: as above.
    unsafe {
        (*s).grammar_round.add(e.steps, p.total);
    }
    e.grammar_round.add(e.steps, p.total);
    if e.log.is_some() {
        let _ = crate::trail::event(
            e,
            &[
                f("ev", Value::Str("grammar_window")),
                f("step", Value::Uint(e.steps)),
                f("stream", Value::Str(id)),
                f("windows", Value::Uint(p.total.windows)),
                f("fills", Value::Uint(p.total.fills)),
                f("window_ns", Value::Uint(p.total.window_ns)),
                f("fill_ns", Value::Uint(p.total.fill_ns)),
            ],
        );
    }
}

/// Upstream: `grammar_time.zig:70  pub fn report`.
pub fn report(e: &mut Engine<'_>) {
    if e.grammar_round.step != e.steps || e.grammar_round.total.windows == 0 {
        return;
    }
    let x = e.grammar_round.total;
    if e.log.is_some() {
        let _ = crate::trail::event(
            e,
            &[
                f("ev", Value::Str("grammar_round")),
                f("step", Value::Uint(e.steps)),
                f("windows", Value::Uint(x.windows)),
                f("fills", Value::Uint(x.fills)),
                f("window_ns", Value::Uint(x.window_ns)),
                f("fill_ns", Value::Uint(x.fill_ns)),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Mark;
    use crate::config::{Config, Cost, Model};
    use crate::engine::Engine;
    use crate::events::Log;
    use crate::fake::Fake;
    use crate::grammar::Rules;
    use crate::stream::{Spec, Stream};
    use crate::windows::{self as win, Kind, Plan};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct ClockState {
        ns: AtomicUsize,
        reads: AtomicUsize,
        prices: AtomicUsize,
    }

    struct ClockImpl {
        shared: Arc<ClockState>,
    }

    impl Clock for ClockImpl {
        fn start(&mut self) {}
        fn elapsed_ms(&mut self, _: Mark) -> f64 {
            self.shared.prices.fetch_add(1, Ordering::Relaxed);
            10.0
        }
        fn host_ns(&self) -> Option<i128> {
            self.shared.reads.fetch_add(1, Ordering::Relaxed);
            Some(self.shared.ns.load(Ordering::Relaxed) as i128)
        }
        fn parallel_host_ns(&self) -> bool {
            false
        }
    }

    struct RulesImpl {
        shared: Arc<ClockState>,
        at: usize,
        fail: bool,
    }

    impl Rules for RulesImpl {
        fn accept(&mut self, _: u32) -> Result<bool, Error> {
            self.shared.ns.fetch_add(2, Ordering::Relaxed);
            self.at += 1;
            Ok(true)
        }
        fn rollback(&mut self, n: usize) -> Result<(), Error> {
            self.shared.ns.fetch_add(3 * n, Ordering::Relaxed);
            self.at -= n;
            Ok(())
        }
        fn terminated(&self) -> bool {
            false
        }
        fn fill(&mut self, bits: &mut [u32]) -> Result<(), Error> {
            self.shared.ns.fetch_add(5, Ordering::Relaxed);
            if self.fail {
                return Err(Error::Other("MaskFailed"));
            }
            bits.fill(0x55aa_55aa);
            Ok(())
        }
        fn drafts(&mut self, _: &mut [u32]) -> Result<usize, Error> {
            Ok(0)
        }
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
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: &costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap()
    }

    fn plan<'s>(
        s: &'s mut Stream<'static>,
        tokens: &'static [u32],
    ) -> Plan<'s> {
        // Safety: the plan borrows the stream for the test's scope.
        let stream: *mut Stream<'s> =
            unsafe { std::mem::transmute::<*mut Stream<'static>, *mut Stream<'s>>(s as *mut Stream<'static>) };
        Plan {
            stream,
            position: 1,
            kind: Kind::Forced,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens,
            forced: &[],
            parents: None,
            branch_from: 0,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[],
        }
    }

    /// Mirrors `grammar_time_test.zig:75` test "grammar timing: exact per-stream and
    /// round sums reset by step with unchanged masks and no pricing reads".
    #[test]
    fn exact_per_stream_and_round_sums_reset_by_step() {
        let cfg = model();
        let mut target = Fake::new();
        let shared = Arc::new(ClockState {
            ns: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            prices: AtomicUsize::new(0),
        });
        let mut clock = ClockImpl {
            shared: shared.clone(),
        };
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        e.log = Some(Log::new());
        let mut s1 = Box::new(Stream::init(Spec::new("measured", &[1], 8)));
        let mut s2 = Box::new(Stream::init(Spec::new("measured", &[1], 8)));
        s1.pending = Some(9);
        s2.pending = Some(9);
        let mut c1 = Box::new(Constraint::init(
            Box::new(RulesImpl {
                shared: shared.clone(),
                at: 0,
                fail: false,
            }),
            1,
            None,
        ));
        let mut c2 = Box::new(Constraint::init(
            Box::new(RulesImpl {
                shared: shared.clone(),
                at: 0,
                fail: false,
            }),
            1,
            None,
        ));
        s1.grammar = Some(&mut *c1);
        s2.grammar = Some(&mut *c2);
        e.steps = 1;
        for s in [&mut s1, &mut s2] {
            let masks = {
                let mut p = plan(s, &[2, 3]);
                win::constrain(&mut e, &mut p).unwrap();
                p.masks.to_vec()
            };
            assert_eq!(masks, [0x55aa_55aa, 0x55aa_55aa, 0x55aa_55aa]);
            assert_eq!(
                s.grammar_round.total,
                Sum {
                    windows: 1,
                    fills: 3,
                    window_ns: 25,
                    fill_ns: 15,
                }
            );
            // the plain window leaves the matcher's place untouched
            let plain = unsafe { &mut *s.grammar.unwrap() }
                .window(&[9, 2, 3], &[-1, 0, 1], true, 3)
                .unwrap();
            assert_eq!(plain.masks, masks);
        }
        assert_eq!(
            e.grammar_round.total,
            Sum {
                windows: 2,
                fills: 6,
                window_ns: 50,
                fill_ns: 30,
            }
        );
        assert_eq!(shared.prices.load(Ordering::Relaxed), 0);
        crate::trail::state(&mut e).unwrap();
        let line = e.log.as_ref().unwrap().line(2);
        assert_eq!(
            line,
            "{\"ev\":\"grammar_round\",\"fill_ns\":30,\"fills\":6,\"step\":1,\"window_ns\":50,\"windows\":2}"
        );
        e.steps = 2;
        let mut p = plan(&mut s1, &[]);
        win::constrain(&mut e, &mut p).unwrap();
        assert_eq!(
            e.grammar_round.total,
            Sum {
                windows: 1,
                fills: 1,
                window_ns: 5,
                fill_ns: 5,
            }
        );
        assert_eq!(
            s1.grammar_time,
            Sum {
                windows: 2,
                fills: 4,
                window_ns: 30,
                fill_ns: 20,
            }
        );
        assert_eq!(s2.grammar_round.step, 1);
    }

    /// Mirrors `grammar_time_test.zig:115` test "grammar timing: unconstrained
    /// windows do not read clocks allocate masks or report work".
    #[test]
    fn unconstrained_windows_do_not_read_clocks_allocate_masks_or_report_work() {
        let cfg = model();
        let mut target = Fake::new();
        let shared = Arc::new(ClockState {
            ns: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            prices: AtomicUsize::new(0),
        });
        let mut clock = ClockImpl {
            shared: shared.clone(),
        };
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut s = Box::new(Stream::init(Spec::new("measured", &[1], 8)));
        s.pending = Some(9);
        let masks = {
            let mut p = plan(&mut s, &[2, 3]);
            win::constrain(&mut e, &mut p).unwrap();
            p.masks.to_vec()
        };
        assert_eq!(shared.reads.load(Ordering::Relaxed), 0);
        assert_eq!(shared.prices.load(Ordering::Relaxed), 0);
        assert!(masks.is_empty());
        assert_eq!(e.grammar_round.total, Sum::default());
    }

    /// Mirrors `grammar_time_test.zig:133` test "grammar timing: failed fills retain
    /// their time and error and release the borrowed profile".
    #[test]
    fn failed_fills_retain_their_time_and_error_and_release_the_profile() {
        let cfg = model();
        let mut target = Fake::new();
        let shared = Arc::new(ClockState {
            ns: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            prices: AtomicUsize::new(0),
        });
        let mut clock = ClockImpl {
            shared: shared.clone(),
        };
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut c = Box::new(Constraint::init(
            Box::new(RulesImpl {
                shared: shared.clone(),
                at: 0,
                fail: true,
            }),
            1,
            None,
        ));
        let mut s = Box::new(Stream::init(Spec::new("measured", &[1], 8)));
        s.pending = Some(9);
        s.grammar = Some(&mut *c);
        let err = {
            let mut p = plan(&mut s, &[]);
            win::constrain(&mut e, &mut p).unwrap_err()
        };
        assert!(matches!(err, crate::Error::Grammar(Error::Other("MaskFailed"))));
        assert!(!unsafe { &*s.grammar.unwrap() }.profile_active());
        assert_eq!(
            s.grammar_time,
            Sum {
                windows: 1,
                fills: 1,
                window_ns: 5,
                fill_ns: 5,
            }
        );
    }
}
