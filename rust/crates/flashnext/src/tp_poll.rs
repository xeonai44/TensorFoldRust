//! Short handoffs poll briefly before sleeping; both time and count bound
//! the CPU spin.
//!
//! Port of `zig/src/families/flashnext/tp_poll.zig` (22 lines).

pub const SPIN_NS: u64 = 100_000;
pub const SPIN_POLLS: u32 = 4096;
pub const SLEEP_NS: u64 = 50_000;
/// The step both ranks take spins through a normal step's skew before it
/// sleeps: decode never waits on a sleep.
pub const STEP_SPIN_NS: u64 = 50 * 1_000_000;
pub const STEP_SPIN_POLLS: u32 = 1 << 22;

/// The sleeping half of the backoff (upstream's `Clock.pause`).
pub trait Clock {
    fn pause(ns: u64);
}

/// The bounded spin (upstream tp_poll.zig:10 Backoff).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backoff {
    pub spins: u32,
    pub limit_ns: u64,
    pub limit_polls: u32,
}

impl Default for Backoff {
    fn default() -> Backoff {
        Backoff {
            spins: 0,
            limit_ns: SPIN_NS,
            limit_polls: SPIN_POLLS,
        }
    }
}

impl Backoff {
    /// Spin while under both bounds, then sleep (upstream's `pause`).
    pub fn pause<C: Clock>(&mut self, elapsed_ns: u64) {
        if elapsed_ns < self.limit_ns && self.spins < self.limit_polls {
            self.spins += 1;
            std::hint::spin_loop();
        } else {
            C::pause(SLEEP_NS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn both_bounds_end_the_spin() {
        thread_local! {
            static SLEPT: Cell<u64> = const { Cell::new(0) };
        }
        struct C;
        impl Clock for C {
            fn pause(ns: u64) {
                SLEPT.with(|s| s.set(s.get() + ns));
            }
        }
        let mut b = Backoff::default();
        b.pause::<C>(0);
        assert_eq!(b.spins, 1);
        assert_eq!(SLEPT.with(|s| s.get()), 0);
        // the time bound sleeps
        b.pause::<C>(SPIN_NS);
        assert_eq!(SLEPT.with(|s| s.get()), SLEEP_NS);
        // the count bound sleeps
        let mut b = Backoff { limit_polls: 1, ..Backoff::default() };
        b.pause::<C>(0);
        b.pause::<C>(0);
        assert_eq!(SLEPT.with(|s| s.get()), 2 * SLEEP_NS);
    }
}
