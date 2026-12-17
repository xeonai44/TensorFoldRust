//! Scripted GPU-free measurements exercise the same pass used by Metal
//! timing.
//!
//! Port of `zig/src/core/lanes/cost_rule_test.zig` (96 lines). The scripted
//! timers share one script behind a `RefCell` (upstream shares one pointer),
//! and the head timer's refusal is the `UnexpectedHead` error tag.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::Error;
use tensorfold_lanes::cost_rule::{Timer, drifted, measure};

/// The scripted calls a walk records.
struct Script {
    at: usize,
    window_calls: usize,
    head_calls: usize,
    events: [u8; 128],
    count: usize,
    retry: bool,
    reject_head: bool,
}

impl Script {
    fn new() -> Script {
        Script {
            at: 0,
            window_calls: 0,
            head_calls: 0,
            events: [0; 128],
            count: 0,
            retry: false,
            reject_head: false,
        }
    }

    fn record(&mut self, event: u8) {
        self.events[self.count] = event;
        self.count += 1;
    }
}

/// The widths timer: records the width and returns its scripted time.
struct Windows {
    script: Rc<RefCell<Script>>,
}

impl Timer for Windows {
    fn time(&mut self, i: usize) -> Result<f64, Error> {
        let s = &mut *self.script.borrow_mut();
        s.at = i;
        s.window_calls += 1;
        s.record(i as u8);
        Ok(if s.retry {
            if i == 0 { 12.0 } else { 18.0 }
        } else if i == 0 {
            10.0
        } else {
            20.0
        })
    }
}

/// The head timer: records itself as 255 and returns its scripted time.
struct Heads {
    script: Rc<RefCell<Script>>,
}

impl Timer for Heads {
    fn time(&mut self, _: usize) -> Result<f64, Error> {
        let s = &mut *self.script.borrow_mut();
        s.head_calls += 1;
        s.record(255);
        if s.reject_head {
            return Err(Error::UnexpectedHead);
        }
        Ok(if s.at == 0 {
            if s.retry { 0.35 } else { 0.34 }
        } else {
            0.61
        })
    }
}

/// Upstream: `cost_rule_test.zig:42  test "the head is sampled once between
/// widths and keeps the pass minimum"`.
#[test]
fn the_head_is_sampled_once_between_widths_and_keeps_the_pass_minimum() {
    let script = Rc::new(RefCell::new(Script::new()));
    let mut windows = Windows {
        script: Rc::clone(&script),
    };
    let mut heads = Heads {
        script: Rc::clone(&script),
    };
    let mut ms = [0f64; 3];
    let mut head = 0.0;
    measure(&mut windows, &mut heads, &mut ms, Some(&mut head), false).unwrap();
    assert_eq!(head, 0.34);
    let s = script.borrow();
    assert_eq!(s.head_calls, 3);
    assert_eq!(s.window_calls, 24);
    let mut window = 0;
    for event in &s.events[..s.count] {
        if *event == 255 {
            continue;
        }
        let pass = window / 3;
        let slot = window % 3;
        let index = if pass > 0 && pass % 2 == 1 {
            2 - slot
        } else {
            slot
        };
        assert_eq!(index as u8, *event);
        window += 1;
    }
}

/// Upstream: `cost_rule_test.zig:61  test "an end-only slow stretch cannot
/// set the head level"`.
#[test]
fn an_end_only_slow_stretch_cannot_set_the_head_level() {
    let script = Rc::new(RefCell::new(Script::new()));
    let mut windows = Windows {
        script: Rc::clone(&script),
    };
    let mut heads = Heads {
        script: Rc::clone(&script),
    };
    let mut ms = [0f64; 2];
    let mut head = 0.0;
    measure(&mut windows, &mut heads, &mut ms, Some(&mut head), false).unwrap();
    assert_eq!(ms, [10.0, 20.0]);
    assert_eq!(head, 0.34);
}

/// Upstream: `cost_rule_test.zig:70  test "head-only drift retries the head
/// and windows while retaining faster values"`.
#[test]
fn head_only_drift_retries_the_head_and_windows_while_retaining_faster_values() {
    let script = Rc::new(RefCell::new(Script::new()));
    let mut windows = Windows {
        script: Rc::clone(&script),
    };
    let mut heads = Heads {
        script: Rc::clone(&script),
    };
    let mut ms = [0f64; 2];
    let mut head = 0.5;
    measure(&mut windows, &mut heads, &mut ms, None, false).unwrap();
    assert!(!drifted(&ms, &[10.0, 20.0]));
    assert!(drifted(&[head], &[0.34]));
    script.borrow_mut().retry = true;
    measure(&mut windows, &mut heads, &mut ms, Some(&mut head), true).unwrap();
    assert_eq!(ms, [10.0, 18.0]);
    assert_eq!(head, 0.35);
    assert_eq!(script.borrow().head_calls, 2);
    script.borrow_mut().retry = false;
    script.borrow_mut().at = 1;
    head = 0.2;
    measure(&mut windows, &mut heads, &mut ms, Some(&mut head), true).unwrap();
    assert_eq!(head, 0.2);
}

/// Upstream: `cost_rule_test.zig:89  test "headless passes never invoke the
/// head timer and head errors propagate"`.
#[test]
fn headless_passes_never_invoke_the_head_timer_and_head_errors_propagate() {
    let script = Rc::new(RefCell::new(Script {
        reject_head: true,
        ..Script::new()
    }));
    let mut windows = Windows {
        script: Rc::clone(&script),
    };
    let mut heads = Heads {
        script: Rc::clone(&script),
    };
    let mut ms = [0f64; 2];
    measure(&mut windows, &mut heads, &mut ms, None, false).unwrap();
    assert_eq!(script.borrow().head_calls, 0);
    let mut head = 0.0;
    assert_eq!(
        measure(&mut windows, &mut heads, &mut ms, Some(&mut head), false).unwrap_err(),
        Error::UnexpectedHead
    );
}
