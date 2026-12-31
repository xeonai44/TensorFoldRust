//! The loop guard's stop policy on the fake target: the reply ends at the
//! fire, drafted, shared and in a grammar.
//!
//! Port of `zig/src/core/lanes/loop_stop_test.zig` (120 lines; 4 walks).
//! Labelled adaptations: `engine_test.zig`'s `model`/`p2`/`Classes` are local
//! (`model()` mirrors `engine_test.zig:95`, `P2` is `:212`, `Classes` is
//! `:26`); the grammar's `Rules` is shared through `Rc<RefCell<Classes>>`
//! so `terminated` stays readable after the stream; upstream's
//! `Stream.loop_guard`/`loop_stop` fields exist on the port after this walk
//! exposed their absence (production fix: `Spec.loop_stop`, `Stream.loop_stop`
//! and the fire branch of `Stream::commit`, stream.zig:139/181/521).

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::grammar::{Constraint, Error as GrammarError, Rules};
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Reason, Spec, Stream};

const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];

/// `engine_test.zig:95  pub fn modelWith(true)`.
fn model() -> Config {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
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

#[derive(Clone, Copy)]
struct Case {
    drafts: bool,
    stop: bool,
    grammar: bool,
}

impl Default for Case {
    fn default() -> Case {
        Case {
            drafts: true,
            stop: true,
            grammar: false,
        }
    }
}

/// A test grammar: `length` tokens, the i-th of class i % 3 (any but 96 when
/// `free`), then 96; it starts after `after` (engine_test.zig:26 Classes).
struct Classes {
    length: u32,
    free: bool,
    at: u32,
    done: bool,
}

impl Default for Classes {
    fn default() -> Classes {
        Classes {
            length: 12,
            free: true,
            at: 0,
            done: false,
        }
    }
}

impl Classes {
    fn allows(&self, t: u32) -> bool {
        if self.done {
            return false;
        }
        if self.at == self.length {
            return t == 96;
        }
        t != 96 && (self.free || t % 3 == self.at % 3)
    }
}

struct SharedClasses(Rc<RefCell<Classes>>);

impl Rules for SharedClasses {
    fn accept(&mut self, token: u32) -> Result<bool, GrammarError> {
        let mut c = self.0.borrow_mut();
        if !c.allows(token) {
            return Ok(false);
        }
        if c.at == c.length {
            c.done = true;
        } else {
            c.at += 1;
        }
        Ok(true)
    }

    fn rollback(&mut self, n: usize) -> Result<(), GrammarError> {
        let mut c = self.0.borrow_mut();
        for _ in 0..n {
            if c.done {
                c.done = false;
            } else {
                c.at -= 1;
            }
        }
        Ok(())
    }

    fn terminated(&self) -> bool {
        self.0.borrow().done
    }

    fn fill(&mut self, words: &mut [u32]) -> Result<(), GrammarError> {
        let c = self.0.borrow();
        words.fill(0);
        for t in 0..fake::VOCAB {
            if c.allows(t) {
                words[(t / 32) as usize] |= 1 << (t % 32);
            }
        }
        Ok(())
    }

    fn drafts(&mut self, _out: &mut [u32]) -> Result<usize, GrammarError> {
        Ok(0)
    }
}

struct Out {
    emitted: Vec<u32>,
    reason: Reason,
    period: Option<u32>,
    steps: usize,
    grammar_done: bool,
}

/// Every case on one engine over the looping fake target, stepped until all
/// finish: each one's tokens and end (loop_stop_test.zig:18 run).
fn run(cases: &[Case]) -> Vec<Out> {
    let cfg = model();
    let mut target = Fake::new();
    target.cycle_after = Some(70);
    target.probe_prompt = P2.len();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    let mut classes: Vec<Option<Rc<RefCell<Classes>>>> = Vec::new();
    for c in cases {
        let lookup = SuffixLookup::new(Params {
            min_match: 4,
            ..Params::default()
        })
        .unwrap();
        let rc = if c.grammar {
            let rc = Rc::new(RefCell::new(Classes::default()));
            Some(rc)
        } else {
            None
        };
        let grammar = rc.as_ref().map(|rc| {
            let words = (fake::VOCAB as usize).div_ceil(32);
            Box::new(Constraint::init(
                Box::new(SharedClasses(Rc::clone(rc))),
                words,
                Some(91),
            ))
        });
        let mut spec = Spec::new("stop", &P2, 400);
        spec.eos = &[96];
        spec.drafts = c.drafts;
        spec.proposer = Some(Box::new(lookup));
        spec.think_close = &[90, 91, 92];
        spec.think_end = 91;
        spec.loop_guard = true;
        spec.loop_stop = c.stop;
        spec.grammar_owned = grammar;
        streams.push(Box::new(Stream::init(spec)));
        classes.push(rc);
    }
    for s in streams.iter_mut() {
        // SAFETY: boxed, unmoved streams alive until the engine releases them.
        unsafe { engine.add_stream(&mut **s) }.unwrap();
    }
    let mut done = vec![0usize; cases.len()];
    let mut steps: usize = 0;
    while engine.active_count() > 0 && steps < 5000 {
        engine.step().unwrap();
        steps += 1;
        for (s, d) in streams.iter().zip(done.iter_mut()) {
            if s.finished && *d == 0 {
                *d = steps;
            }
        }
    }
    streams
        .iter()
        .zip(done)
        .zip(classes)
        .zip(cases)
        .map(|(((s, d), rc), c)| {
            assert!(s.finished);
            Out {
                emitted: s.emitted().to_vec(),
                reason: s.reason,
                period: s.loop_period,
                steps: d,
                grammar_done: c.grammar && rc.as_ref().is_some_and(|rc| rc.borrow().done),
            }
        })
        .collect()
}

/// Where the guarded reply on this target forces its close
/// (engine_test.zig's loop guard test).
const FIRE_END: usize = 329;

/// Upstream: `loop_stop_test.zig:66  test "with the stop policy a firing commit
/// finishes the stream there and forces no close"`.
#[test]
fn with_the_stop_policy_a_firing_commit_finishes_the_stream_there_and_forces_no_close() {
    let mut tokens: Vec<u32> = Vec::new();
    for i in 0..tensorfold_lanes::stream::LOOP_WARM_IN {
        tokens.push(1000 + i as u32);
    }
    tokens.extend(std::iter::repeat_n(7u32, 257));
    let mut s = Stream::init(Spec {
        think_close: &[90, 91, 92],
        think_end: 91,
        loop_guard: true,
        loop_stop: true,
        ..Spec::new("loop", &[1], 400)
    });
    assert_eq!(s.commit(&tokens, &[]).unwrap(), 321);
    assert!(
        s.finished && s.reason == Reason::Stop && s.loop_period == Some(1) && s.force.is_empty()
    );
    assert_eq!(s.commit(&[8], &[]).unwrap(), 0);
}

/// Upstream: `loop_stop_test.zig:78  test "the stop policy ends the reply at the
/// fire: the guarded reply's prefix, drafted equal to plain"`.
#[test]
fn the_stop_policy_ends_the_reply_at_the_fire_the_guarded_replys_prefix_drafted_equal_to_plain() {
    let off = run(&[Case {
        stop: false,
        ..Case::default()
    }]);
    let on = run(&[Case::default()]);
    let plain = run(&[Case {
        drafts: false,
        ..Case::default()
    }]);
    // the default answers after its close
    assert_eq!(&off[0].emitted[FIRE_END..FIRE_END + 3], &[90, 91, 92]);
    assert_eq!(&off[0].emitted[..FIRE_END], on[0].emitted.as_slice());
    assert_eq!(on[0].emitted, plain[0].emitted);
    for o in [&on[0], &plain[0]] {
        assert!(o.reason == Reason::Stop && o.period == Some(3));
        assert!(!o.emitted.contains(&90) && !o.emitted.contains(&91));
    }
    // its rounds end at the fire: the engine holds the stream no longer
    assert!(on[0].steps < off[0].steps);
}

/// Upstream: `loop_stop_test.zig:93  test "with the stop policy shared rounds
/// commit what each stream commits alone"`.
#[test]
fn with_the_stop_policy_shared_rounds_commit_what_each_stream_commits_alone() {
    let cases = [
        Case::default(),
        Case {
            stop: false,
            ..Case::default()
        },
        Case {
            drafts: false,
            ..Case::default()
        },
    ];
    let together = run(&cases);
    for (c, got) in cases.iter().zip(&together) {
        let alone = run(&[*c]);
        assert_eq!(alone[0].emitted, got.emitted);
        assert_eq!(alone[0].period, got.period);
        assert_eq!(alone[0].reason, got.reason);
    }
}

/// Upstream: `loop_stop_test.zig:105  test "with the stop policy a structured
/// reply ends in its reasoning, before its grammar starts"`.
#[test]
fn with_the_stop_policy_a_structured_reply_ends_in_its_reasoning_before_its_grammar_starts() {
    let on = run(&[Case {
        grammar: true,
        ..Case::default()
    }]);
    let plain = run(&[Case {
        grammar: true,
        drafts: false,
        ..Case::default()
    }]);
    let off = run(&[Case {
        grammar: true,
        stop: false,
        ..Case::default()
    }]);
    assert_eq!(on[0].emitted, plain[0].emitted);
    assert_eq!(&off[0].emitted[..FIRE_END], on[0].emitted.as_slice());
    assert!(on[0].reason == Reason::Stop && on[0].period == Some(3) && !on[0].grammar_done);
    assert!(!on[0].emitted.contains(&91));
    assert!(off[0].grammar_done && off[0].emitted.contains(&91));
}
