//! Independent matcher walks share a bounded CPU pool; engine state and round
//! scratch stay on the lane owner.
//!
//! Port of `zig/src/core/lanes/grammar_parallel.zig` (108 lines). The upstream
//! `Io.Threaded` pool becomes scoped OS threads with inline fallback;
//! `Rules::parallel_walk` carries the same concurrency contract (non-Send test
//! grammars stay serial). Timing profiles (`grammar_time.zig`) are not ported,
//! so the profile fields stay absent.

use crate::engine::Engine;
use crate::grammar::{self, Constraint};
use crate::grammar_window::{self, Prepared};
use crate::windows::Plan;
use crate::Error;

/// The pool marker: tests read whether the parallel path was taken, and
/// `inline_only` models a pool whose async workers are unavailable.
#[derive(Default)]
pub struct Pool {
    /// Upstream's `setAsyncLimit(.nothing)`: run every walk on the owner.
    pub inline_only: bool,
}

/// Upstream: `grammar_parallel.zig:46  pub const State`.
#[derive(Default)]
pub struct State {
    pub pool: Option<Pool>,
}

impl State {
    /// Upstream: `grammar_parallel.zig:49  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.pool = None;
    }
}

/// A matcher can be shared by a custom caller; it must never be walked by two
/// workers at once.
///
/// Upstream: `grammar_parallel.zig:56  pub fn independent`.
pub fn independent(plans: &[Plan<'_>]) -> bool {
    for (i, p) in plans.iter().enumerate() {
        // Safety: the stream pointer is live under the crate invariants.
        let Some(c) = (unsafe { (*p.stream).grammar }) else {
            continue;
        };
        // Safety: the constraint belongs to the live stream.
        let c = unsafe { &*c };
        if !c.parallel_walk() {
            return false;
        }
        for before in &plans[..i] {
            // Safety: as above.
            let Some(other) = (unsafe { (*before.stream).grammar }) else {
                continue;
            };
            if std::ptr::eq(c as *const Constraint, other as *const Constraint) {
                return false;
            }
            let ok = c.rules_key();
            // Safety: as above.
            let other_ref = unsafe { &*other };
            if ok != 0 && ok == other_ref.rules_key() {
                return false;
            }
        }
    }
    true
}

struct WalkJob<'a> {
    constraint: *mut Constraint,
    rows: &'a [u32],
    parents: &'a [i32],
    room: usize,
    forced: bool,
    profile: crate::grammar_time::Profile,
    result: Option<Result<grammar::Window, grammar::Error>>,
}

// Safety: `constrain` only builds jobs after `independent(plans)` proved every
// matcher distinct and `parallel_walk` true; each job walks its own matcher
// with its own buffers and touches no engine state or backend.
unsafe impl Send for WalkJob<'_> {}

impl WalkJob<'_> {
    fn run(&mut self) {
        // Safety: the constraint pointer belongs to a live plan stream and no
        // other job shares this matcher (independent()).
        let c = unsafe { &mut *self.constraint };
        self.result = Some(crate::grammar_time::window(
            c,
            self.rows,
            self.parents,
            self.forced,
            self.room,
            &mut self.profile,
        ));
    }
}

/// Upstream: `grammar_parallel.zig:77  pub fn constrain`.
pub fn constrain(e: &mut Engine<'_>, plans: &mut [Plan<'_>]) -> Result<(), Error> {
    let mut count: usize = 0;
    let mut runnable: usize = 0;
    for p in plans.iter() {
        // Safety: the plan's stream is live.
        let Some(c) = (unsafe { (*p.stream).grammar }) else {
            continue;
        };
        count += 1;
        // Safety: the constraint belongs to the live stream.
        let c = unsafe { &*c };
        let reaches = c.active()
            || p.held > 0
            || c.after().is_some_and(|a| p.tokens.contains(&a));
        runnable += usize::from(!c.finished() && reaches);
    }
    let clock_safe = e.clock.host_ns().is_none() || e.clock.parallel_host_ns();
    if runnable < 4 || !clock_safe || !independent(plans) {
        for p in plans.iter_mut() {
            grammar_window::constrain(e, p)?;
        }
        return Ok(());
    }
    if e.grammar_workers.pool.is_none() {
        e.grammar_workers.pool = Some(Pool::default());
    }
    let inline_only = e
        .grammar_workers
        .pool
        .as_ref()
        .is_none_or(|p| p.inline_only);
    let mut prepared: Vec<Option<Prepared>> = Vec::with_capacity(plans.len());
    // Held GPU drafts, row allocation and every engine/backend access run on the
    // owner before dispatch.
    for p in plans.iter_mut() {
        if grammar_window::plan_grammar(p).is_some() {
            prepared.push(Some(grammar_window::prepare(e, p)?));
        } else {
            prepared.push(None);
        }
    }
    // Every job profiles against the same clock pointer; `clock_safe` above
    // verified `host_ns` may be read concurrently (`parallel_host_ns`) or the
    // clock gives no host_ns at all.
    let clock_ptr: *mut dyn crate::backend::Clock = e.clock as *mut dyn crate::backend::Clock;
    let mut jobs: Vec<Option<WalkJob<'_>>> = prepared
        .iter()
        .map(|p| {
            p.as_ref().map(|prep| WalkJob {
                constraint: prep.constraint,
                rows: &prep.rows,
                parents: &prep.parents,
                room: prep.room,
                forced: prep.forced,
                // Safety: the clock outlives this constraining call.
                profile: crate::grammar_time::Profile::new(unsafe { &mut *clock_ptr }),
                result: None,
            })
        })
        .collect();
    let mut active: Vec<&mut WalkJob<'_>> = jobs.iter_mut().filter_map(|j| j.as_mut()).collect();
    if inline_only || active.len() <= 1 {
        for job in active.iter_mut() {
            job.run();
        }
    } else {
        let (first, rest) = active.split_first_mut().expect("a first job");
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for job in rest.iter_mut() {
                let addr = (&raw mut **job) as usize;
                // Safety: `addr` points at a distinct job for the scope's life;
                // each job owns its own matcher and buffers (independent()).
                match std::thread::Builder::new()
                    .name("grammar-walk".into())
                    .spawn_scoped(scope, move || unsafe {
                        (*(addr as *mut WalkJob<'_>)).run()
                    })
                {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        // unavailable workers run the walk inline, byte-identically
                        unsafe { (*(addr as *mut WalkJob<'_>)).run() };
                    }
                }
            }
            first.run();
            for h in handles {
                h.join().expect("a grammar worker");
            }
        });
    }
    let mut results: Vec<Option<Result<grammar::Window, grammar::Error>>> = Vec::new();
    let mut profiles: Vec<Option<crate::grammar_time::Profile>> = Vec::new();
    for j in jobs.iter_mut() {
        match j.as_mut() {
            Some(j) => {
                results.push(j.result.take());
                profiles.push(Some(j.profile.clone()));
            }
            None => {
                results.push(None);
                profiles.push(None);
            }
        }
    }
    drop(jobs);
    // Matchers and job arenas stay live through the join; results and errors are
    // consumed in stream order, recording each profile before its window applies.
    for (i, p) in plans.iter_mut().enumerate() {
        if let Some(prep) = prepared[i].take() {
            if let Some(profile) = profiles[i].take() {
                crate::grammar_time::record(e, p.stream, &profile);
            }
            let w = results[i]
                .as_ref()
                .expect("a grammar job result")
                .clone()?;
            grammar_window::apply(e, p, &prep, w)?;
        }
    }
    let _ = count;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Clock, Mark};
    use crate::config::{Config, Cost, Model};
    use crate::fake::Fake;
    use crate::grammar::{self, Constraint, Rules};
    use crate::stream::{Spec, Stream};
    use crate::windows::{self, Kind, Plan};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::ThreadId;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Plain,
        Forced,
        Copied,
        Tree,
        Growing,
        Inactive,
        Opening,
        Finished,
        Budget,
    }

    const MODES: [Mode; 9] = [
        Mode::Plain,
        Mode::Forced,
        Mode::Copied,
        Mode::Tree,
        Mode::Growing,
        Mode::Inactive,
        Mode::Opening,
        Mode::Finished,
        Mode::Budget,
    ];

    #[derive(Default)]
    struct Shared {
        at: AtomicU32,
        fail: AtomicBool,
        fills: AtomicUsize,
        budgets: AtomicUsize,
        busy: AtomicBool,
        worker_faults: AtomicUsize,
        fault_owner: Mutex<Option<ThreadId>>,
    }

    struct Matcher {
        id: u32,
        shared: Arc<Shared>,
        parallel: bool,
        key: usize,
    }

    impl Matcher {
        fn token(&self, at: u32) -> u32 {
            1000 + 8 * self.id + at
        }
    }

    impl Rules for Matcher {
        fn accept(&mut self, token_id: u32) -> Result<bool, grammar::Error> {
            let at = self.shared.at.load(Ordering::Relaxed);
            if token_id != self.token(at) {
                return Ok(false);
            }
            self.shared.at.store(at + 1, Ordering::Relaxed);
            Ok(true)
        }

        fn rollback(&mut self, n: usize) -> Result<(), grammar::Error> {
            let at = self.shared.at.load(Ordering::Relaxed);
            self.shared.at.store(at - n as u32, Ordering::Relaxed);
            Ok(())
        }

        fn terminated(&self) -> bool {
            self.shared.at.load(Ordering::Relaxed) > 3
        }

        fn fill(&mut self, words: &mut [u32]) -> Result<(), grammar::Error> {
            if self.shared.busy.swap(true, Ordering::AcqRel) {
                return Err(grammar::Error::Other("ConcurrentMatcher"));
            }
            struct Guard<'a>(&'a AtomicBool);
            impl Drop for Guard<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _g = Guard(&self.shared.busy);
            self.shared.fills.fetch_add(1, Ordering::Relaxed);
            if self.shared.fail.load(Ordering::Relaxed) {
                return Err(grammar::Error::Other(if self.id == 1 {
                    "FirstStreamFailure"
                } else {
                    "LaterStreamFailure"
                }));
            }
            words.fill(0);
            let next = self.token(self.shared.at.load(Ordering::Relaxed));
            words[(next / 32) as usize] |= 1u32 << (next % 32);
            let owner = *self.shared.fault_owner.lock().unwrap();
            if let Some(owner) = owner {
                if std::thread::current().id() != owner {
                    words[0] ^= 1;
                    self.shared.worker_faults.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(())
        }

        fn drafts(&mut self, out: &mut [u32]) -> Result<usize, grammar::Error> {
            let at = self.shared.at.load(Ordering::Relaxed);
            let n = out.len().min(3u32.saturating_sub(at) as usize);
            for (i, v) in out[..n].iter_mut().enumerate() {
                *v = self.token(at + i as u32);
            }
            Ok(n)
        }

        fn budget(&mut self, words: &mut [u32], left: u32) -> Result<bool, grammar::Error> {
            self.shared.budgets.fetch_add(1, Ordering::Relaxed);
            if !words.is_empty() && left == 0 {
                words.fill(0);
            }
            Ok(true)
        }

        fn parallel_walk(&self) -> bool {
            self.parallel
        }

        fn rules_key(&self) -> usize {
            self.key
        }
    }

    struct TestClock {
        calls: u64,
        host_ns_supported: bool,
    }

    impl Clock for TestClock {
        fn start(&mut self) {}
        fn elapsed_ms(&mut self, _: Mark) -> f64 {
            self.calls += 1;
            6.0 + (self.calls % 7) as f64 * 0.5
        }
        fn host_ns(&self) -> Option<i128> {
            if self.host_ns_supported { Some(0) } else { None }
        }
        fn parallel_host_ns(&self) -> bool {
            false
        }
    }

    struct Run {
        masks: Vec<Vec<u32>>,
        tokens: Vec<Vec<u32>>,
        parents: Vec<Option<Vec<i32>>>,
        kinds: Vec<Kind>,
        grammar_from: Vec<u32>,
        branch_from: Vec<u32>,
        graft_recalled: Vec<Vec<bool>>,
        at: Vec<u32>,
        budgets: Vec<usize>,
        fills: Vec<usize>,
        worker_faults: usize,
        pool_used: bool,
        error: Option<String>,
    }

    struct Options {
        threaded: bool,
        runs: usize,
        fail: Vec<(usize, bool)>,
        fault_owner: bool,
        parallel_off: Option<usize>,
        alias_same_constraint: bool,
        alias_same_rules: bool,
        host_ns: bool,
        inline_second: bool,
        held_probe: bool,
    }

    impl Default for Options {
        fn default() -> Options {
            Options {
                threaded: false,
                runs: 1,
                fail: Vec::new(),
                fault_owner: false,
                parallel_off: None,
                alias_same_constraint: false,
                alias_same_rules: false,
                host_ns: false,
                inline_second: false,
                held_probe: false,
            }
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

    fn run_fixture(n: usize, mode: Mode, opts: &Options) -> Run {
        const PROMPT: &[u32] = &[1];
        let cfg = model();
        let mut target = Fake::new();
        let mut clock = TestClock {
            calls: 0,
            host_ns_supported: opts.host_ns,
        };
        let held_calls = Arc::new(AtomicUsize::new(0));
        let held_owner = Arc::new(Mutex::new(std::thread::current().id()));
        if opts.held_probe {
            let calls = held_calls.clone();
            let owner = held_owner.clone();
            target.held_drafts_hook = Some(Box::new(move |_s, out| {
                assert_eq!(std::thread::current().id(), *owner.lock().unwrap());
                calls.fetch_add(1, Ordering::Relaxed);
                if let Some(first) = out.first_mut() {
                    for (i, v) in first.iter_mut().enumerate() {
                        *v = 1000 + i as u32;
                    }
                }
                Ok(true)
            }));
        }
        let mut engine = Engine::init(&cfg, &mut target, &mut clock);
        engine.steps = 1;
        engine.alone = mode == Mode::Growing;

        let words = 7760;
        let mut shares: Vec<Arc<Shared>> = Vec::new();
        let mut fills_counts: Vec<Arc<Shared>> = Vec::new();
        let mut constraints: Vec<Box<Constraint>> = Vec::with_capacity(n);
        for i in 0..n {
            let shared = Arc::new(Shared::default());
            if let Some((_, fail)) = opts.fail.iter().find(|(idx, _)| *idx == i) {
                shared.fail.store(*fail, Ordering::Relaxed);
            }
            if opts.fault_owner {
                *shared.fault_owner.lock().unwrap() = Some(std::thread::current().id());
            }
            shares.push(shared.clone());
            fills_counts.push(shared.clone());
            let id = i as u32;
            let at = if mode == Mode::Finished { 4 } else { 0 };
            shared.at.store(at, Ordering::Relaxed);
            let parallel = opts.parallel_off != Some(i);
            let key = i + 1;
            let matcher = Matcher {
                id,
                shared,
                parallel,
                key,
            };
            let after = match mode {
                Mode::Inactive | Mode::Opening => Some(99),
                _ => None,
            };
            let mut c = Constraint::init(Box::new(matcher), words, after);
            if mode == Mode::Budget {
                c.arm().unwrap();
                c.budget_mut().unwrap().max_new = 16;
            }
            constraints.push(Box::new(c));
        }
        if opts.alias_same_rules {
            // share the first matcher's state under the same rules key
            let shared = shares[0].clone();
            let mut c1 = Constraint::init(
                Box::new(Matcher {
                    id: 0,
                    shared,
                    parallel: true,
                    key: 1,
                }),
                words,
                None,
            );
            if mode == Mode::Budget {
                c1.arm().unwrap();
                c1.budget_mut().unwrap().max_new = 16;
            }
            *constraints[1] = c1;
            fills_counts[1] = fills_counts[0].clone();
        }
        let mut streams: Vec<Box<Stream<'static>>> = Vec::with_capacity(n);
        for i in 0..n {
            let grammar = if opts.alias_same_constraint && i == 1 {
                (&mut *constraints[0]) as *mut Constraint
            } else {
                (&mut *constraints[i]) as *mut Constraint
            };
            let s = Stream::init(Spec {
                id: "masks",
                prompt: PROMPT,
                max_new: 16,
                drafts: mode == Mode::Growing,
                grammar: Some(grammar),
                ..Spec::new("masks", PROMPT, 16)
            });
            streams.push(Box::new(s));
        }
        for (i, s) in streams.iter_mut().enumerate() {
            s.pending = Some(9);
            if opts.held_probe {
                let _ = i;
            }
        }
        let mut token_storage: Vec<&'static [u32]> = Vec::with_capacity(n);
        let mut parent_storage: Vec<Option<&'static [i32]>> = Vec::with_capacity(n);
        for i in 0..n {
            let id = i as u32;
            let token = |at: u32| 1000 + 8 * id + at;
            let arr: [u32; 4] = if mode == Mode::Opening {
                [99, token(0), 777, token(1)]
            } else {
                [token(0), token(1), 777, token(0)]
            };
            let tokens: &'static [u32] = Box::leak(Box::new(arr));
            token_storage.push(tokens);
            parent_storage.push(if mode == Mode::Tree {
                Some(Box::leak(Box::new([-1i32, 0, -1, -1])))
            } else {
                None
            });
        }
        let mut plans: Vec<Plan<'static>> = Vec::with_capacity(n);
        for i in 0..n {
            let tokens: &'static [u32] = if mode == Mode::Plain || mode == Mode::Growing {
                &[]
            } else {
                token_storage[i]
            };
            let kind = match mode {
                Mode::Forced => Kind::Forced,
                Mode::Plain => Kind::None,
                _ => Kind::Copy,
            };
            plans.push(Plan {
                stream: (&mut *streams[i]) as *mut Stream<'static>,
                position: 1,
                kind,
                held: if opts.held_probe { 2 } else { 0 },
                cost_probe_rows: None,
                probe_rows: None,
                tokens: if opts.held_probe { &[] } else { tokens },
                forced: &[],
                parents: if opts.held_probe {
                    None
                } else {
                    parent_storage[i]
                },
                branch_from: if mode == Mode::Tree { 3 } else { 0 },
                tried: false,
                recalled: false,
                lanes: None,
                masks: &[],
                context_copy: false,
                copy_trusted: true,
                deferred_copy: &[],
                grammar_from: 0,
                graft_recalled: if mode == Mode::Tree { &[true, false] } else { &[] },
            });
        }
        if opts.held_probe {
            for p in plans.iter_mut() {
                p.kind = Kind::Head;
            }
        }
        let mut error = None;
        for run_no in 0..opts.runs {
            let threaded = if run_no == 1 && opts.inline_second {
                true
            } else {
                opts.threaded
            };
            if run_no == 1 && opts.inline_second {
                engine.steps += 1;
                if let Some(pool) = engine.grammar_workers.pool.as_mut() {
                    pool.inline_only = true;
                }
            }
            if threaded {
                if let Err(e) = constrain(&mut engine, &mut plans) {
                    error = Some(format!("{e:?}"));
                    break;
                }
            } else {
                for p in plans.iter_mut() {
                    if let Err(e) = windows::constrain(&mut engine, p) {
                        error = Some(format!("{e:?}"));
                        break;
                    }
                }
                if error.is_some() {
                    break;
                }
            }
        }
        Run {
            masks: plans.iter().map(|p| p.masks.to_vec()).collect(),
            tokens: plans.iter().map(|p| p.tokens.to_vec()).collect(),
            parents: plans.iter().map(|p| p.parents.map(|x| x.to_vec())).collect(),
            kinds: plans.iter().map(|p| p.kind).collect(),
            grammar_from: plans.iter().map(|p| p.grammar_from).collect(),
            branch_from: plans.iter().map(|p| p.branch_from).collect(),
            graft_recalled: plans.iter().map(|p| p.graft_recalled.to_vec()).collect(),
            at: shares.iter().map(|s| s.at.load(Ordering::Relaxed)).collect(),
            budgets: shares.iter().map(|s| s.budgets.load(Ordering::Relaxed)).collect(),
            fills: fills_counts.iter().map(|s| s.fills.load(Ordering::Relaxed)).collect(),
            worker_faults: shares
                .iter()
                .map(|s| s.worker_faults.load(Ordering::Relaxed))
                .sum(),
            pool_used: engine.grammar_workers.pool.is_some(),
            error,
        }
    }

    fn compare(a: &Run, b: &Run) {
        assert_eq!(a.masks, b.masks);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.parents, b.parents);
        assert_eq!(a.kinds, b.kinds);
        assert_eq!(a.grammar_from, b.grammar_from);
        assert_eq!(a.branch_from, b.branch_from);
        assert_eq!(a.graft_recalled, b.graft_recalled);
        assert_eq!(a.at, b.at);
        assert_eq!(a.budgets, b.budgets);
    }

    /// Mirrors `grammar_parallel_test.zig:91` test "grammar parallel: 1/4/8/16/32
    /// streams keep every serial mask byte and pruned plan".
    #[test]
    fn one_four_eight_sixteen_thirty_two_streams_keep_every_serial_mask() {
        for n in [1usize, 4, 8, 16, 32] {
            for mode in MODES {
                let serial = run_fixture(n, mode, &Options::default());
                let threaded = run_fixture(
                    n,
                    mode,
                    &Options {
                        threaded: true,
                        ..Options::default()
                    },
                );
                compare(&serial, &threaded);
            }
        }
    }

    /// Mirrors `grammar_parallel_test.zig:103` test "grammar parallel: real mask
    /// results catch wrong-stream and changed-bit planted controls".
    #[test]
    fn planted_wrong_stream_and_changed_bit_controls_are_caught() {
        let serial = run_fixture(8, Mode::Plain, &Options::default());
        let threaded = run_fixture(
            8,
            Mode::Plain,
            &Options {
                threaded: true,
                ..Options::default()
            },
        );
        compare(&serial, &threaded);
        assert!(!serial.masks[0].is_empty());
        let mut wrong = threaded.masks.clone();
        wrong[0] = threaded.masks[1].clone();
        assert_ne!(serial.masks, wrong);
        let mut bits = threaded.masks.clone();
        bits[0][0] ^= 1;
        assert_ne!(serial.masks, bits);
    }

    /// Mirrors `grammar_parallel_test.zig:117` test "grammar parallel: worker
    /// errors join, release profiles and return the first stream failure".
    #[test]
    fn worker_errors_join_and_return_the_first_stream_failure() {
        let f = run_fixture(
            8,
            Mode::Plain,
            &Options {
                threaded: true,
                fail: vec![(1, true), (3, true)],
                ..Options::default()
            },
        );
        assert!(f.error.as_deref().unwrap_or("").contains("FirstStreamFailure"));
        assert_eq!(f.fills, vec![1; 8]);
        assert!(!f.masks[0].is_empty());
        assert!(f.masks[1..].iter().all(|m| m.is_empty()));
    }

    /// Mirrors `grammar_parallel_test.zig:131` test "grammar parallel: aliased
    /// constraints and matchers retain serial ownership".
    #[test]
    fn aliased_constraints_and_matchers_retain_serial_ownership() {
        for same_constraint in [false, true] {
            let opts = Options {
                threaded: true,
                alias_same_constraint: same_constraint,
                alias_same_rules: !same_constraint,
                ..Options::default()
            };
            let f = run_fixture(4, Mode::Plain, &opts);
            assert!(!f.pool_used);
            assert_eq!(f.masks[0], f.masks[1]);
            assert_eq!(f.fills[0], 2);
        }
    }

    /// Mirrors `grammar_parallel_test.zig:143` test "grammar parallel: unavailable
    /// async workers run every walk inline with the same bytes".
    #[test]
    fn unavailable_async_workers_run_every_walk_inline_with_the_same_bytes() {
        let serial = run_fixture(8, Mode::Plain, &Options::default());
        let threaded = run_fixture(
            8,
            Mode::Plain,
            &Options {
                threaded: true,
                runs: 2,
                inline_second: true,
                ..Options::default()
            },
        );
        compare(&serial, &threaded);
        assert_eq!(threaded.fills, vec![2; 8]);
    }

    /// Mirrors `grammar_parallel_test.zig:161` test "grammar parallel: dormant
    /// thinking and finished matchers keep the serial fast path".
    #[test]
    fn dormant_thinking_and_finished_matchers_keep_the_serial_fast_path() {
        for mode in [Mode::Inactive, Mode::Finished] {
            let f = run_fixture(
                16,
                mode,
                &Options {
                    threaded: true,
                    ..Options::default()
                },
            );
            assert!(!f.pool_used);
            assert_eq!(f.fills, vec![0; 16]);
        }
    }

    /// Mirrors `grammar_parallel_test.zig:172` test "grammar parallel: callbacks
    /// without a concurrency contract keep serial ownership".
    #[test]
    fn callbacks_without_a_concurrency_contract_keep_serial_ownership() {
        let f = run_fixture(
            8,
            Mode::Plain,
            &Options {
                threaded: true,
                parallel_off: Some(2),
                ..Options::default()
            },
        );
        assert!(!f.pool_used);
        assert_eq!(f.fills, vec![1; 8]);
    }

    /// Mirrors `grammar_parallel_test.zig:182` test "grammar parallel: a custom
    /// clock without a thread-safety contract stays on the owner".
    #[test]
    fn a_custom_clock_without_a_thread_safety_contract_stays_on_the_owner() {
        let f = run_fixture(
            8,
            Mode::Plain,
            &Options {
                threaded: true,
                host_ns: true,
                ..Options::default()
            },
        );
        assert!(!f.pool_used);
        assert_eq!(f.fills, vec![1; 8]);
    }

    /// Mirrors `grammar_parallel_test.zig:195` test "grammar parallel: held device
    /// drafts are read on the owner before any matcher work".
    #[test]
    fn held_device_drafts_are_read_on_the_owner_before_any_matcher_work() {
        let serial = run_fixture(
            8,
            Mode::Plain,
            &Options {
                held_probe: true,
                ..Options::default()
            },
        );
        let threaded = run_fixture(
            8,
            Mode::Plain,
            &Options {
                threaded: true,
                held_probe: true,
                ..Options::default()
            },
        );
        compare(&serial, &threaded);
    }

    /// Mirrors `grammar_parallel_test.zig:226` test "grammar parallel: byte oracle
    /// catches a fault produced inside worker fill callbacks".
    #[test]
    fn byte_oracle_catches_a_fault_produced_inside_worker_fill_callbacks() {
        let serial = run_fixture(
            32,
            Mode::Plain,
            &Options {
                fault_owner: true,
                ..Options::default()
            },
        );
        let faulty = run_fixture(
            32,
            Mode::Plain,
            &Options {
                threaded: true,
                fault_owner: true,
                ..Options::default()
            },
        );
        assert!(faulty.worker_faults > 0);
        assert_ne!(serial.masks, faulty.masks);
        assert_eq!(serial.worker_faults, 0);
        let clean = run_fixture(
            32,
            Mode::Plain,
            &Options {
                threaded: true,
                ..Options::default()
            },
        );
        compare(&serial, &clean);
    }
    // --- port-added mixed constrained/free engine-step walk (upstream
    // grammar_parallel_test.zig:300): uses the friendly `Classes` grammar of
    // engine_test.zig, which had not yet been mirrored in this crate's test
    // support. The public API and serial-vs-threaded contract are unchanged.

    mod mixed {
        use super::*;
        use crate::stream::Reason;
        use std::cell::RefCell;
        use std::rc::Rc;

        #[derive(Clone)]
        struct Classes {
            length: u32,
            spell: bool,
            at: u32,
            done: bool,
        }

        impl Classes {
            fn allows(&self, t: u32) -> bool {
                if self.done {
                    return false;
                }
                if self.at == self.length {
                    return t == 96;
                }
                if self.spell {
                    return t == Self::want(self.at);
                }
                t != 96
            }
            fn want(i: u32) -> u32 {
                (5 + 7 * i) % 89
            }
        }

        #[derive(Clone)]
        struct Rules_ {
            inner: Rc<RefCell<Classes>>,
        }

        impl Rules for Rules_ {
            fn accept(&mut self, t: u32) -> Result<bool, grammar::Error> {
                let mut c = self.inner.borrow_mut();
                if !c.allows(t) {
                    return Ok(false);
                }
                if c.at == c.length {
                    c.done = true;
                } else {
                    c.at += 1;
                }
                Ok(true)
            }
            fn rollback(&mut self, n: usize) -> Result<(), grammar::Error> {
                let mut c = self.inner.borrow_mut();
                for _ in 0..n {
                    if c.done {
                        c.done = false;
                    } else {
                        c.at = c.at.saturating_sub(1);
                    }
                }
                Ok(())
            }
            fn terminated(&self) -> bool {
                self.inner.borrow().done
            }
            fn fill(&mut self, words: &mut [u32]) -> Result<(), grammar::Error> {
                let c = self.inner.borrow();
                words.fill(0);
                for t in 0..crate::fake::VOCAB {
                    if c.allows(t) {
                        words[(t / 32) as usize] |= 1u32 << (t % 32);
                    }
                }
                Ok(())
            }
            fn drafts(&mut self, out: &mut [u32]) -> Result<usize, grammar::Error> {
                let c = self.inner.borrow();
                if !c.spell || c.done {
                    return Ok(0);
                }
                let mut n = 0usize;
                while n < out.len() && c.at + (n as u32) < c.length {
                    out[n] = Classes::want(c.at + (n as u32));
                    n += 1;
                }
                Ok(n)
            }
            fn parallel_walk(&self) -> bool {
                true
            }
        }

        struct TestClock {
            parallel: bool,
        }
        impl Clock for TestClock {
            fn start(&mut self) {}
            fn elapsed_ms(&mut self, _: Mark) -> f64 {
                0.0
            }
            fn host_ns(&self) -> Option<i128> {
                Some(0)
            }
            fn parallel_host_ns(&self) -> bool {
                self.parallel
            }
        }

        struct Outcome {
            emitted: Vec<Vec<u32>>,
            reasons: Vec<Reason>,
            masks: Vec<Vec<u32>>,
            pool_used: bool,
            classes_at: Vec<u32>,
        }

        fn run(threaded: bool) -> Outcome {
            let costs: Vec<Cost> = (1..=16)
                .map(|w| Cost {
                    width: w,
                    ms: 5.0 + 0.8 * f64::from(w),
                })
                .collect();
            let cfg = Config::new(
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
            .unwrap();
            const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
            let mut target = Fake::new();
            let masks = Arc::new(Mutex::new(vec![Vec::new(); 8]));
            let addresses = Arc::new(Mutex::new(Vec::<usize>::new()));
            let mut clock = TestClock { parallel: threaded };
            // Wire the capture closure through a map keyed by stream address.
            let masks2 = masks.clone();
            let addresses2 = addresses.clone();
            target.verify_windows_hook = Some(Box::new(move |ws: &[crate::backend::Window<'_>]| {
                let addrs = addresses2.lock().unwrap();
                let mut m = masks2.lock().unwrap();
                for w in ws {
                    if let Some(i) = addrs.iter().position(|&a| a == w.stream as usize) {
                        m[i] = w.masks.to_vec();
                    }
                }
            }));
            let mut engine = Engine::init(&cfg, &mut target, &mut clock);
            let mut handles: Vec<Rc<RefCell<Classes>>> = (0..8)
                .map(|i| {
                    Rc::new(RefCell::new(Classes {
                        length: if i == 0 { 2 } else { 7 },
                        spell: true,
                        at: 0,
                        done: false,
                    }))
                })
                .collect();
            let mut constraints: Vec<Box<Constraint>> = handles
                .iter()
                .map(|h| Box::new(Constraint::init(Box::new(Rules_ { inner: h.clone() }), 4, None)))
                .collect();
            let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
            for (i, constraint) in constraints.iter_mut().enumerate() {
                let spec = Spec {
                    eos: &[96],
                    drafts: false,
                    grammar: if i < 6 {
                        Some(&mut **constraint as *mut Constraint)
                    } else {
                        None
                    },
                    ..Spec::new("mixed", &P1, 12)
                };
                streams.push(Box::new(Stream::init(spec)));
                let ptr: *mut Stream<'_> = &mut **streams.last_mut().unwrap();
                unsafe { engine.add_stream(ptr) }.unwrap();
            }
            *addresses.lock().unwrap() = streams
                .iter()
                .map(|s| s.as_ref() as *const Stream<'_> as usize)
                .collect();
            let mut steps = 0usize;
            while engine.active_count() > 0 {
                assert!(steps < 20);
                steps += 1;
                engine.step().unwrap();
            }
            let pool_used = engine.grammar_workers.pool.is_some();
            let emitted: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            let reasons: Vec<Reason> = streams.iter().map(|s| s.reason).collect();
            drop(engine);
            let masks = masks.lock().unwrap().clone();
            let classes_at = handles.iter().map(|h| h.borrow().at).collect();
            let _ = &mut handles;
            Outcome {
                emitted,
                reasons,
                masks,
                pool_used,
                classes_at,
            }
        }

        /// Mirrors `grammar_parallel_test.zig:300` test "grammar parallel: mixed
        /// constrained and free streams keep serial bytes when one finishes
        /// mid-batch".
        #[test]
        fn mixed_constrained_and_free_streams_keep_serial_bytes_when_one_finishes_mid_batch() {
            let serial = run(false);
            let threaded = run(true);
            assert_eq!(serial.emitted, threaded.emitted);
            assert_eq!(serial.reasons, threaded.reasons);
            assert!(!serial.pool_used);
            assert!(threaded.pool_used);
            for i in 0..8 {
                assert_eq!(serial.masks[i], threaded.masks[i]);
                if i >= 6 {
                    assert!(threaded.masks[i].is_empty());
                }
            }
            for i in 0..6 {
                assert_eq!(serial.classes_at[i], threaded.classes_at[i]);
            }
        }
    }

}
