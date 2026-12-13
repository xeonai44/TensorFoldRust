//! Deterministic scheduling at the registry's detached-list boundary.
//!
//! Port of `zig/src/native/load_barrier_test.zig` (18 lines). The Zig
//! global atomics become safe statics here.

use std::sync::atomic::{AtomicBool, Ordering};

static ARRIVED: AtomicBool = AtomicBool::new(false);
static RELEASED: AtomicBool = AtomicBool::new(false);

/// Rearms both flags.
///
/// Upstream: `native/load_barrier_test.zig:5  pub fn reset`.
pub fn reset() {
    ARRIVED.store(false, Ordering::Release);
    RELEASED.store(false, Ordering::Release);
}

/// Announces arrival and waits for the release.
///
/// Upstream: `native/load_barrier_test.zig:9  pub fn pause`.
pub fn pause() {
    ARRIVED.store(true, Ordering::Release);
    while !RELEASED.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}

/// Waits for an arrival.
///
/// Upstream: `native/load_barrier_test.zig:13  pub fn wait`.
pub fn wait() {
    while !ARRIVED.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}

/// Releases a paused thread.
///
/// Upstream: `native/load_barrier_test.zig:16  pub fn release`.
pub fn release() {
    RELEASED.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk (the module is test support); the port pins the
    /// pause/release handoff.
    #[test]
    fn pause_and_wait_hand_off() {
        reset();
        let t = std::thread::spawn(pause);
        wait();
        release();
        t.join().expect("released");
        assert!(ARRIVED.load(Ordering::Acquire) && RELEASED.load(Ordering::Acquire));
    }
}
