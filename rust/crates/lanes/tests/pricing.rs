//! Window pricing on the fake target: sampled streams' host draws never
//! reach a later greedy stream's windows.
//!
//! Port of `zig/src/core/lanes/pricing_test.zig` (59 lines; 1 walk). Labelled
//! adaptations: `RowClock` reads the shared fake through
//! `harness::SharedBackend` (`Rc<RefCell<Fake>>`) instead of a raw
//! `*const Fake`, and implements the `Clock` trait; `Sampling` defaults are
//! the engine crate's matching defaults; `s.rounds`/`s.drafted` are the
//! port's public counters.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use harness::SharedBackend;
use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::{Clock, Mark};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};

/// A round's ms: the model's window cost for its rows, plus 3 ms a row of
/// host draws when a stream in it samples (pricing_test.zig:15 RowClock).
struct RowClock {
    target: Rc<RefCell<Fake>>,
}

impl Clock for RowClock {
    fn start(&mut self) {}
    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        let target = self.target.borrow();
        let rows = target.last_rows as f64;
        let sampled = target.last_sampled;
        5.0 + 0.8 * rows + if sampled { 3.0 * rows } else { 0.0 }
    }
}

/// The greedy stream's rounds and drafted rows after `sampled` sampled
/// streams ran on the same engine (pricing_test.zig:32 greedyAfter).
fn greedy_after(node_probabilities: bool, sampled: usize) -> [u64; 2] {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 8,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            draft_probabilities: node_probabilities,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let target = Rc::new(RefCell::new(Fake::new()));
    let mut backend = SharedBackend(Rc::clone(&target));
    let mut clock = RowClock {
        target: Rc::clone(&target),
    };
    let mut engine = Engine::init(&cfg, &mut backend, &mut clock);
    let prompts: [&[u32]; 2] = [&[2, 7, 1, 8, 2, 8, 1, 8], &[3, 1, 4, 1, 5, 9, 2, 6, 5]];
    for i in 0..sampled + 1 {
        let greedy = i == sampled;
        let mut spec = Spec::new("s", prompts[usize::from(greedy)], 96);
        spec.sampling = if greedy {
            None
        } else {
            Some(Sampling {
                seed: 5 + i as u64,
                temperature: 0.8,
                ..Sampling::default()
            })
        };
        let mut s = Box::new(Stream::init(spec));
        // SAFETY: the boxed stream is live and unmoved until the engine releases it.
        unsafe { engine.add_stream(&mut *s) }.unwrap();
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        if greedy {
            return [s.rounds, s.drafted];
        }
    }
    unreachable!();
}

/// Upstream: `pricing_test.zig:52  test "a greedy stream after sampled streams
/// drafts as on a fresh engine, by depth or by node chances"`.
#[test]
fn a_greedy_stream_after_sampled_streams_drafts_as_on_a_fresh_engine_by_depth_or_by_node_chances() {
    for node_probabilities in [false, true] {
        let fresh = greedy_after(node_probabilities, 0);
        let after = greedy_after(node_probabilities, 2);
        assert_eq!(fresh, after);
        assert!(fresh[1] > fresh[0]); // it drafted
    }
}
