//! The observed row residual and the next-draft allocator use the same head
//! batching switch.
//!
//! Port of `zig/src/core/lanes/shared_head_price_test.zig` (97 lines; 1 walk
//! at `:83`). The walk is mirrored.
//!
//! Labelled adaptations: upstream copies the fake's vtable to wrap `draft`
//! and keep pointers; `pricing_support::HookedFake` provides the draft
//! override and a shared `Rc<RefCell<Fake>>` handle for `last_rows`; the
//! custom `Clock` shares the counters through `Rc<RefCell<HeadState>>`;
//! `FZ_PRICE_BATCHED` is set/restored with edition-2024 `unsafe` env calls
//! (this binary has one test, so no in-process env reader races).

mod pricing_support;

use std::cell::RefCell;
use std::rc::Rc;

use pricing_support::HookedFake;
use tensorfold_lanes::backend::{Backend, Clock, Mark};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::stream::{Spec, Stream};

const PROMPT: [u32; 3] = [1, 2, 3];

struct HeadState {
    step: f64,
    extra: f64,
    batched: bool,
    sum: u32,
    firsts: u32,
    deepest: u32,
}

struct HeadClock {
    state: Rc<RefCell<HeadState>>,
}

impl Clock for HeadClock {
    fn start(&mut self) {
        let mut s = self.state.borrow_mut();
        s.sum = 0;
        s.firsts = 0;
        s.deepest = 0;
    }

    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        let s = self.state.borrow();
        let steps = if s.batched { s.deepest } else { s.sum };
        let extra = if s.batched {
            s.deepest.saturating_sub(1)
        } else {
            s.sum - s.firsts
        };
        12.0 + s.step * f64::from(steps) + s.extra * f64::from(extra)
    }
}

/// Upstream: `shared_head_price_test.zig:50  fn run`.
fn run(batched: bool, step: f64, extra: f64) {
    let costs = [Cost { width: 1, ms: 10.0 }, Cost { width: 8, ms: 10.0 }];
    let cfg = Config::new(
        &Model {
            exact_width: 8,
            mtp: true,
            speculate: true,
            drafts: 2,
            draft_prior: &[1.0, 1.0],
            mtp_step_ms: step,
            draft_step_ms: extra,
            draft_streams: true,
            plain_guard: true,
            hidden_rows: true,
            window_costs: &costs,
            ..Model::default()
        },
        8,
        7,
    )
    .unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let state = Rc::new(RefCell::new(HeadState {
        step,
        extra,
        batched,
        sum: 0,
        firsts: 0,
        deepest: 0,
    }));
    let mut target = HookedFake::new();
    target.inner.borrow_mut().head_accepts = Some(8);
    let inner = Rc::clone(&target.inner);
    let hook_state = Rc::clone(&state);
    target.draft_hook = Some(Box::new(move |inner_ref, requests| {
        {
            let mut s = hook_state.borrow_mut();
            for r in requests {
                s.sum += r.depth;
                s.firsts += u32::from(r.depth > 0);
                s.deepest = s.deepest.max(r.depth);
            }
        }
        inner_ref.borrow_mut().draft(requests)
    }));
    let clock: &'static mut HeadClock = Box::leak(Box::new(HeadClock {
        state: Rc::clone(&state),
    }));
    let target: &'static mut HookedFake = Box::leak(Box::new(target));
    let mut e = Engine::init(cfg, target, clock);
    e.rule
        .observe_shared(2, 2, 12.0, false, 0.0, true, false)
        .unwrap();
    let mut streams: Vec<Box<Stream<'static>>> = (0..2)
        .map(|_| {
            Box::new(Stream::init(Spec {
                id: "heads",
                prompt: &PROMPT,
                ..Spec::new("heads", &PROMPT, 64)
            }))
        })
        .collect();
    for s in &mut streams {
        // Safety: boxed streams live and stay unmoved for the run.
        unsafe { e.add_stream(&mut **s) }.unwrap();
    }
    let mut measured_rounds: usize = 0;
    for _ in 0..3 {
        e.step().unwrap();
        {
            let s = state.borrow();
            assert!(s.firsts == 2 && s.sum > s.deepest);
            assert_eq!(if batched || step < 1.0 { 4 } else { 3 }, s.sum);
        }
        let rows = inner.borrow().last_rows;
        measured_rounds += usize::from(rows > 2);
        let price = e.rule.shared_price(2, false).unwrap();
        assert!((2.0 - price.plain).abs() <= 1e-9);
        assert!((0.0 - price.row).abs() <= 1e-9);
    }
    assert!(measured_rounds >= 2);
}

struct EnvGuard {
    name: &'static str,
    old: Option<std::ffi::OsString>,
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // Safety: this binary runs one test thread; no other code reads the
        // environment concurrently.
        unsafe {
            match &self.old {
                Some(v) => std::env::set_var(self.name, v),
                None => std::env::remove_var(self.name),
            }
        }
    }
}

/// Upstream: `shared_head_price_test.zig:83  test "shared prices: unbatched
/// priced heads cannot leak into the learned row slope"`.
#[test]
fn unbatched_priced_heads_cannot_leak_into_the_learned_row_slope() {
    let variable = "FZ_PRICE_BATCHED";
    let old = std::env::var_os(variable);
    let _guard = EnvGuard {
        name: variable,
        old,
    };
    for batched in [false, true] {
        // Safety: this integration binary has one test; the guard restores
        // the variable on exit.
        unsafe {
            std::env::set_var(variable, if batched { "1" } else { "0" });
        }
        run(batched, 3.0, 2.0);
        run(batched, 0.2, 0.1);
    }
}
