//! Opt-in, thread-local pass receipts; scopes partition host time without
//! splitting GPU command buffers.
//!
//! Port of `zig/src/metal/pass_metrics.zig` (177 lines). The thread-local
//! state is Rust's `thread_local!`; the counting allocator helper stands in
//! for Zig's allocator vtable (Rust has no local allocator interface), and
//! both keep the same observable counts.

use std::cell::{Cell, RefCell};

/// The phases a pass partitions into (upstream pass_metrics.zig:3 Phase).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(usize)]
pub enum Phase {
    #[default]
    Planning,
    Drafter,
    Selector,
    Verify,
    Sampling,
    Keep,
}

/// The phases in their order.
pub const PHASES: [Phase; 6] = [
    Phase::Planning,
    Phase::Drafter,
    Phase::Selector,
    Phase::Verify,
    Phase::Sampling,
    Phase::Keep,
];

/// One phase's accumulated receipt (upstream pass_metrics.zig:4 Bucket).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bucket {
    pub ms: f64,
    pub wait_ms: f64,
    pub gpu_ms: f64,
    pub waits: u64,
    pub commits: u64,
    pub allocations: u64,
    pub bytes: u64,
    pub buffers: u64,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CLOCK: Cell<Option<fn() -> f64>> = const { Cell::new(None) };
    static BUCKETS: RefCell<[Bucket; 6]> = const { RefCell::new([Bucket { ms: 0.0, wait_ms: 0.0, gpu_ms: 0.0, waits: 0, commits: 0, allocations: 0, bytes: 0, buffers: 0 }; 6]) };
    static CURRENT: Cell<Phase> = const { Cell::new(Phase::Planning) };
    static CHANGED: Cell<f64> = const { Cell::new(0.0) };
    static STARTED: Cell<f64> = const { Cell::new(0.0) };
    static MODE: RefCell<String> = const { RefCell::new(String::new()) };
    static WIDTH: Cell<u32> = const { Cell::new(0) };
    static VERIFIED_ROWS: Cell<u32> = const { Cell::new(0) };
}

fn active() -> bool {
    ACTIVE.with(Cell::get)
}

fn index(p: Phase) -> usize {
    p as usize
}

/// Record the verified rows (when the metrics are on) (upstream
/// pass_metrics.zig:14 rows).
pub fn rows(n: usize) {
    if active() {
        VERIFIED_ROWS.with(|v| v.set(n as u32));
    }
}

/// The pass clock's reading, or zero when the metrics are off (upstream
/// pass_metrics.zig:17 time).
pub fn time() -> f64 {
    if !active() {
        return 0.0;
    }
    CLOCK.with(|c| c.get().expect("a clock while active")())
}

/// Bank the current phase's host time since the last change (upstream
/// pass_metrics.zig:20 charge).
fn charge() {
    if !active() {
        return;
    }
    let now = time();
    let changed = CHANGED.with(Cell::get);
    BUCKETS.with(|b| b.borrow_mut()[index(CURRENT.with(Cell::get))].ms += (now - changed) * 1000.0);
    CHANGED.with(|c| c.set(now));
}

/// Start a pass (closing an open one first) (upstream pass_metrics.zig:27
/// begin).
pub fn begin(enabled: bool, label: &str, window: u32, now: fn() -> f64) {
    if !enabled {
        return;
    }
    if active() {
        end();
    }
    ACTIVE.with(|a| a.set(true));
    CLOCK.with(|c| c.set(Some(now)));
    BUCKETS.with(|b| *b.borrow_mut() = [Bucket::default(); 6]);
    CURRENT.with(|c| c.set(Phase::Planning));
    MODE.with(|m| *m.borrow_mut() = label.to_string());
    WIDTH.with(|w| w.set(window));
    VERIFIED_ROWS.with(|v| v.set(0));
    let started = time();
    STARTED.with(|s| s.set(started));
    CHANGED.with(|c| c.set(started));
}

/// A phase's scope: ending it restores the previous phase (upstream
/// pass_metrics.zig:40 Scope).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    pub previous: Option<Phase>,
}

impl Scope {
    /// Close the scope, charging its phase and restoring the previous one
    /// (nothing when it never opened) (upstream's `end`).
    pub fn end(self) {
        let Some(previous) = self.previous else {
            return;
        };
        if active() {
            charge();
            CURRENT.with(|c| c.set(previous));
        }
    }
}

/// Enter a phase, returning its scope (upstream pass_metrics.zig:50
/// phase).
pub fn phase(p: Phase) -> Scope {
    if !active() {
        return Scope::default();
    }
    let old = CURRENT.with(Cell::get);
    charge();
    CURRENT.with(|c| c.set(p));
    Scope {
        previous: Some(old),
    }
}

/// Count one wait and its host and GPU times (upstream pass_metrics.zig:59
/// wait).
pub fn wait(start: f64, gpu_seconds: f64) {
    if !active() {
        return;
    }
    let i = index(CURRENT.with(Cell::get));
    let now = time();
    BUCKETS.with(|b| {
        let mut b = b.borrow_mut();
        let bucket = &mut b[i];
        bucket.waits += 1;
        bucket.wait_ms += (now - start) * 1000.0;
        bucket.gpu_ms += gpu_seconds * 1000.0;
    });
}

/// Count one command-buffer commit (upstream pass_metrics.zig:66 commit).
pub fn commit() {
    if active() {
        BUCKETS.with(|b| b.borrow_mut()[index(CURRENT.with(Cell::get))].commits += 1);
    }
}

/// Count one buffer (upstream pass_metrics.zig:69 buffer).
pub fn buffer() {
    if active() {
        BUCKETS.with(|b| b.borrow_mut()[index(CURRENT.with(Cell::get))].buffers += 1);
    }
}

/// Count one allocation and its bytes (upstream pass_metrics.zig:72
/// allocation).
pub fn allocation(bytes: usize) {
    if active() {
        let i = index(CURRENT.with(Cell::get));
        BUCKETS.with(|b| {
            let mut b = b.borrow_mut();
            b[i].allocations += 1;
            b[i].bytes += bytes as u64;
        });
    }
}

/// Close the pass, logging every phase's receipt (upstream
/// pass_metrics.zig:79 end).
pub fn end() {
    if !active() {
        return;
    }
    charge();
    let total = (time() - STARTED.with(Cell::get)) * 1000.0;
    ACTIVE.with(|a| a.set(false));
    let mode = MODE.with(|m| m.borrow().clone());
    let width = WIDTH.with(Cell::get);
    let rows = VERIFIED_ROWS.with(Cell::get);
    BUCKETS.with(|b| {
        for (i, bucket) in b.borrow().iter().enumerate() {
            eprintln!(
                "q27_pass loop={mode} width={width} rows={rows} phase={:?} ms={:.6} wait_ms={:.6} gpu_ms={:.6} waits={} commits={} allocations={} bytes={} buffers={} total_ms={:.6}",
                PHASES[i],
                bucket.ms,
                bucket.wait_ms,
                bucket.gpu_ms,
                bucket.waits,
                bucket.commits,
                bucket.allocations,
                bucket.bytes,
                bucket.buffers,
                total
            );
        }
    });
}

/// The host owns this forwarding allocator for the whole serving lifetime,
/// including escaped round plans (upstream pass_metrics.zig:87 Counting).
/// The port's stand-in: an allocator-shaped helper whose successful
/// allocations count through [`allocation`], since Rust's stable allocator
/// interface is the global one.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counting;

impl Counting {
    /// Allocate `n` zeroed bytes through the system allocator, counting
    /// them.
    pub fn alloc(&mut self, n: usize) -> Vec<u8> {
        let out = vec![0u8; n];
        allocation(n);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static TEST_TIME: Cell<f64> = const { Cell::new(1.0) };
    }

    fn test_clock() -> f64 {
        TEST_TIME.with(Cell::get)
    }

    fn advance(dt: f64) {
        TEST_TIME.with(|t| t.set(t.get() + dt));
    }

    fn buckets() -> [Bucket; 6] {
        BUCKETS.with(|b| *b.borrow())
    }

    #[test]
    fn nested_scopes_count_actual_allocations_and_partition_waits_without_extra_synchronization() {
        // upstream pass_metrics.zig:117's test (each test thread has its
        // own metrics, as Zig's threadlocal does)
        let mut counted = Counting;
        begin(true, "test", 16, test_clock);
        let b = counted.alloc(17);
        advance(0.001);
        let scope = phase(Phase::Verify);
        commit();
        buffer();
        let start = time();
        advance(0.003);
        wait(start, 0.002);
        scope.end();
        advance(0.001);
        charge();
        let bs = buckets();
        assert_eq!(bs[0].allocations, 1);
        assert_eq!(bs[0].bytes, 17);
        let verify = bs[Phase::Verify as usize];
        assert_eq!(verify.waits, 1);
        assert_eq!(verify.commits, 1);
        assert_eq!(verify.buffers, 1);
        assert!((verify.wait_ms - 3.0).abs() <= 1e-8);
        assert!((verify.gpu_ms - 2.0).abs() <= 1e-8);
        assert!((bs[0].ms - 2.0).abs() <= 1e-8);
        end();
        drop(b);
    }

    #[test]
    fn disabled_scopes_neither_call_the_clock_nor_count_work() {
        // upstream pass_metrics.zig:144's test
        let previous = buckets();
        begin(false, "off", 16, test_clock);
        let scope = phase(Phase::Verify);
        allocation(17);
        commit();
        buffer();
        wait(0.0, 1.0);
        scope.end();
        end();
        assert_eq!(buckets(), previous);
    }

    #[test]
    fn a_deferred_keep_may_close_the_previous_pass_before_the_next_proposal() {
        // upstream pass_metrics.zig:157's test
        begin(true, "first", 16, test_clock);
        allocation(9);
        begin(true, "next", 32, test_clock);
        assert_eq!(WIDTH.with(Cell::get), 32);
        assert_eq!(buckets()[0].allocations, 0);
        end();
    }

    #[test]
    fn a_disabled_scope_cannot_charge_or_redirect_a_later_recording() {
        // upstream pass_metrics.zig:166's test
        let idle = phase(Phase::Keep);
        begin(true, "later", 16, test_clock);
        let verify = phase(Phase::Verify);
        advance(0.001);
        idle.end();
        advance(0.002);
        verify.end();
        let bs = buckets();
        assert!((bs[Phase::Verify as usize].ms - 3.0).abs() <= 1e-8);
        assert_eq!(bs[Phase::Keep as usize].ms, 0.0);
        end();
    }
}
