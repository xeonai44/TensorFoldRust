//! Disjoint awake-clock startup phases; calibration completes during open
//! before the lane thread starts.
//!
//! Port of `zig/src/families/qwen3_5/cuda_startup_profile.zig` (54 lines) and
//! `cuda_startup_profile_test.zig` (59 lines). The upstream inline walk (`:47`)
//! and both deterministic phase-boundary controls (`timing`, `failure`) are
//! mirrored.
//!
//! Labelled adaptations: Zig's `std.Io.Clock.awake` becomes the safe [`Clock`]
//! trait ([`AwakeClock`] by default, a scripted clock in tests); `Cache.init`/
//! `deinit`/`e.warmCache` become the `init`/`deinit`/`warm` closures passed to
//! [`with_cache`], preserving the exact phase order and cleanup on a failed
//! warm; `Times::line` returns an owned `String` instead of writing a caller
//! buffer.

use std::sync::OnceLock;
use std::time::Instant;

/// `Cache.init(gpa, e, 64)`.
///
/// Upstream: `cuda_startup_profile.zig:25`.
pub const CACHE_CAPACITY: usize = 64;

/// Startup phase durations in nanoseconds (upstream's `i96`).
///
/// Upstream: `cuda_startup_profile.zig:4  pub const Times`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Times {
    pub load: i128,
    pub reserve: i128,
    pub warmups: i128,
    pub calibration: i128,
}

impl Times {
    /// Adds `other`'s phases into `self`.
    ///
    /// Upstream: `cuda_startup_profile.zig:10  pub fn add`.
    pub fn add(&mut self, other: Times) {
        self.load += other.load;
        self.reserve += other.reserve;
        self.warmups += other.warmups;
        self.calibration += other.calibration;
    }

    /// The one startup line, seconds with three decimals.
    ///
    /// Upstream: `cuda_startup_profile.zig:13  pub fn line`.
    #[must_use]
    pub fn line(&self) -> String {
        format!(
            "CUDA family startup phases: load={:.3}s reserve={:.3}s warmups={:.3}s calibration={:.3}s",
            seconds(self.load),
            seconds(self.reserve),
            seconds(self.warmups),
            seconds(self.calibration)
        )
    }

    /// Prints the startup line to stderr.
    ///
    /// Upstream: `cuda_startup_profile.zig:16  pub fn print`.
    pub fn print(&self) {
        eprintln!("{}", self.line());
    }
}

/// A monotonic awake clock in nanoseconds.
pub trait Clock {
    fn now_ns(&self) -> i128;
}

/// The process's monotonic awake clock (`std.Io.Clock.awake`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AwakeClock;

static EPOCH: OnceLock<Instant> = OnceLock::new();

impl Clock for AwakeClock {
    fn now_ns(&self) -> i128 {
        let start = EPOCH.get_or_init(Instant::now);
        start.elapsed().as_nanos() as i128
    }
}

/// The awake clock's current nanosecond reading.
///
/// Upstream: `cuda_startup_profile.zig:37  pub fn now`.
#[must_use]
pub fn now() -> i128 {
    AwakeClock.now_ns()
}

/// Nanoseconds since `start`, clamped at zero.
///
/// Upstream: `cuda_startup_profile.zig:40  pub fn elapsed`.
#[must_use]
pub fn elapsed<C: Clock + ?Sized>(clock: &C, start: i128) -> i128 {
    (clock.now_ns() - start).max(0)
}

fn seconds(ns: i128) -> f64 {
    ns as f64 / 1e9
}

/// The base target's temporary cache and its warm forwards, with cleanup on a
/// failed warm.
///
/// Upstream: `cuda_startup_profile.zig:23  pub fn withCache`.
///
/// # Errors
/// The `init` or `warm` closure's refusal; `deinit` still runs after a failed
/// warm, as upstream's `errdefer cache.deinit(gpa)` does.
pub fn with_cache<C, Err, K, I, W, D>(clock: &K, init: I, warm: W, deinit: D) -> Result<Times, Err>
where
    K: Clock + ?Sized,
    I: FnOnce(usize) -> Result<C, Err>,
    W: FnOnce(&mut C) -> Result<(), Err>,
    D: FnOnce(C),
{
    let started = clock.now_ns();
    let mut cache = init(CACHE_CAPACITY)?;
    let mut phases = Times {
        reserve: elapsed(clock, started),
        ..Times::default()
    };
    let warming = clock.now_ns();
    if let Err(err) = warm(&mut cache) {
        deinit(cache);
        return Err(err);
    }
    phases.warmups = elapsed(clock, warming);
    let freeing = clock.now_ns();
    deinit(cache);
    phases.reserve += elapsed(clock, freeing);
    Ok(phases)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Mirrors `cuda_startup_profile.zig:47  test "startup phases: one line
    /// keeps separately accumulated seconds with three decimals"`.
    #[test]
    fn startup_phases_one_line_keeps_separately_accumulated_seconds_with_three_decimals() {
        let mut times = Times {
            load: 1_234_000_000,
            reserve: 2_345_000_000,
            ..Times::default()
        };
        times.add(Times {
            load: 1_000_000_000,
            warmups: 3_456_000_000,
            calibration: 4_567_000_000,
            ..Times::default()
        });
        assert_eq!(
            "CUDA family startup phases: load=2.234s reserve=2.345s warmups=3.456s calibration=4.567s",
            times.line()
        );
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Allocate,
        Zero,
        Forward,
        Drain,
        Free,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Planted {
        PlantedWarmFailure,
    }

    struct ProbeClock {
        ns: RefCell<i128>,
    }

    impl ProbeClock {
        fn new() -> ProbeClock {
            ProbeClock {
                ns: RefCell::new(0),
            }
        }
        fn record(&self, event: Event, ms: i128, events: &Rc<RefCell<Vec<Event>>>) {
            events.borrow_mut().push(event);
            *self.ns.borrow_mut() += ms * 1_000_000;
        }
        fn ns(&self) -> i128 {
            *self.ns.borrow()
        }
    }

    impl Clock for ProbeClock {
        fn now_ns(&self) -> i128 {
            self.ns()
        }
    }

    struct Cache {
        clock: Rc<ProbeClock>,
        events: Rc<RefCell<Vec<Event>>>,
    }

    /// Mirrors `cuda_startup_profile_test.zig:45  pub fn timing`.
    #[test]
    fn deterministic_phase_boundaries_through_the_cache_lifecycle() {
        let clock = Rc::new(ProbeClock::new());
        let events = Rc::new(RefCell::new(Vec::new()));
        let phases = with_cache(
            clock.as_ref(),
            |cap| {
                assert_eq!(64, cap);
                clock.record(Event::Allocate, 5, &events);
                clock.record(Event::Zero, 7, &events);
                Ok::<Cache, Planted>(Cache {
                    clock: Rc::clone(&clock),
                    events: Rc::clone(&events),
                })
            },
            |_cache| {
                clock.record(Event::Forward, 19, &events);
                clock.record(Event::Drain, 3, &events);
                Ok(())
            },
            |cache| {
                cache.clock.record(Event::Free, 11, &cache.events);
            },
        )
        .unwrap();
        assert_eq!(
            &events.borrow()[..],
            [
                Event::Allocate,
                Event::Zero,
                Event::Forward,
                Event::Drain,
                Event::Free
            ]
        );
        assert_eq!(23_000_000, phases.reserve);
        assert_eq!(22_000_000, phases.warmups);
        assert_eq!(clock.ns(), phases.reserve + phases.warmups);
        assert_eq!(0, phases.load + phases.calibration);
    }

    /// Mirrors `cuda_startup_profile_test.zig:55  pub fn failure`.
    #[test]
    fn a_failed_warm_still_frees_the_cache() {
        let clock = Rc::new(ProbeClock::new());
        let events = Rc::new(RefCell::new(Vec::new()));
        let fail = Rc::new(RefCell::new(true));
        let result = with_cache(
            clock.as_ref(),
            |cap| {
                assert_eq!(64, cap);
                clock.record(Event::Allocate, 5, &events);
                clock.record(Event::Zero, 7, &events);
                Ok::<Cache, Planted>(Cache {
                    clock: Rc::clone(&clock),
                    events: Rc::clone(&events),
                })
            },
            |_cache| {
                clock.record(Event::Forward, 19, &events);
                if *fail.borrow() {
                    return Err(Planted::PlantedWarmFailure);
                }
                clock.record(Event::Drain, 3, &events);
                Ok(())
            },
            |cache| {
                cache.clock.record(Event::Free, 11, &cache.events);
            },
        );
        assert_eq!(Err(Planted::PlantedWarmFailure), result);
        assert_eq!(
            &events.borrow()[..],
            [Event::Allocate, Event::Zero, Event::Forward, Event::Free]
        );
        let _ = now();
    }
}
