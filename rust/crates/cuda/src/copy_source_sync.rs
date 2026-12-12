//! Blocking custody synchronization, independent of the caller's cancelable
//! I/O or worker pool.
//!
//! Port of `zig/src/cuda/copy_source_sync.zig` (22 lines).
//!
//! Only the portable futex operations are used; this backend creates no
//! workers and owns no resources.

use std::sync::{Condvar, MutexGuard};

/// The blocking custody mutex: a plain std mutex with no cancelable I/O.
///
/// Upstream: `copy_source_sync.zig:5  pub const Mutex`. Upstream's explicit
/// `unlock` (:10) is the guard's `Drop` here.
#[derive(Default)]
pub struct Mutex {
    inner: std::sync::Mutex<()>,
}

impl Mutex {
    /// A fresh unlocked mutex.
    pub const fn new() -> Mutex {
        Mutex {
            inner: std::sync::Mutex::new(()),
        }
    }

    /// Blocks until the mutex is held; the guard unlocks on drop.
    ///
    /// # Panics
    /// When a holder panicked while holding the mutex.
    pub fn lock(&self) -> Guard<'_> {
        Guard(self.inner.lock().expect("lock poisoned"))
    }
}

/// The held custody lock; dropping it unlocks.
pub struct Guard<'a>(MutexGuard<'a, ()>);

/// The blocking custody condition.
///
/// Upstream: `copy_source_sync.zig:14  pub const Condition`.
#[derive(Default)]
pub struct Condition {
    inner: Condvar,
}

impl Condition {
    /// A fresh condition.
    pub const fn new() -> Condition {
        Condition {
            inner: Condvar::new(),
        }
    }

    /// Blocks until the broadcast, releasing the lock while it waits.
    ///
    /// # Panics
    /// When a holder panicked while holding the mutex.
    pub fn wait<'a>(&self, guard: Guard<'a>) -> Guard<'a> {
        Guard(self.inner.wait(guard.0).expect("lock poisoned"))
    }

    /// Wakes every waiter.
    pub fn broadcast(&self) {
        self.inner.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    /// Upstream has no walk; the port pins the guard's unlock and a waiter
    /// waking on the broadcast without a missed wakeup (the flag is set and
    /// the broadcast made under the lock the waiter checks it under).
    #[test]
    fn the_guard_unlocks_and_a_waiter_wakes_on_the_broadcast() {
        let m = Mutex::new();
        drop(m.lock());
        let _again = m.lock();

        let pair = Arc::new((Mutex::new(), Condition::new(), AtomicBool::new(false)));
        thread::scope(|s| {
            let waiter = s.spawn(|| {
                let (m, c, ready) = &*pair;
                let mut guard = m.lock();
                while !ready.load(Ordering::Acquire) {
                    guard = c.wait(guard);
                }
            });
            {
                let (m, c, ready) = &*pair;
                let _guard = m.lock();
                ready.store(true, Ordering::Release);
                c.broadcast();
            }
            waiter.join().expect("waiter");
        });
    }
}
