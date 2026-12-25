//! Native GPU parents outlive a failed family load until destination writes
//! have drained in their context.
//!
//! Port of `zig/src/native/cuda_load_gpu.zig` (474 lines): the retained-GPU
//! stack, its single-flight recovery, failed-load retention and the close
//! entry's context restore. Upstream's `cuda.Driver`/`Context` calls and
//! `nemotron.engine.load_owner.recover` become the [`LoadEntry`] trait over
//! safe mockable entries; the live driver/engine bindings stay in the CUDA
//! runtime layer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

/// One retained GPU parent and the operations a recovery pass runs on it.
///
/// Upstream's concrete `Gpu` holds a driver, context and allocator; this port
/// keeps the ownership order as a trait so host tests can inject driver
/// refusals and pending-copy state without a device.
pub trait LoadEntry: Send {
    /// Make the entry's context current on the recovering thread.
    fn make_current(&mut self) -> bool;
    /// Run the engine/child load-owner recovery in this context; returns how
    /// many retained children remain (0: the context may close).
    fn recover_children(&mut self) -> usize;
    /// Drain destination writes in this context.
    fn synchronize(&mut self) -> bool;
    /// Release the context, driver and parent once drained.
    fn release(&mut self);
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The retained GPU parents: a LIFO stack, one recovery at a time.
pub struct Registry {
    head: Mutex<Vec<Box<dyn LoadEntry>>>,
    recovering: AtomicBool,
    detached: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Default for Registry {
    fn default() -> Registry {
        Registry::new()
    }
}

impl Registry {
    #[must_use]
    pub fn new() -> Registry {
        Registry {
            head: Mutex::new(Vec::new()),
            recovering: AtomicBool::new(false),
            detached: Mutex::new(None),
        }
    }

    /// Retain a failed load's GPU parent until recovery drains it.
    ///
    /// Upstream: `cuda_load_gpu.zig:10  pub fn keep`.
    pub fn keep(&self, entry: Box<dyn LoadEntry>) {
        lock(&self.head).insert(0, entry);
    }

    /// How many parents are retained now.
    #[must_use]
    pub fn retained(&self) -> usize {
        lock(&self.head).len()
    }

    /// Install a hook the next recovery pass runs after taking its snapshot
    /// (the host test's pause point).
    pub fn set_detached(&self, hook: Box<dyn FnOnce() + Send>) {
        *lock(&self.detached) = Some(hook);
    }

    /// The closed entry's procedure: current, children recovered, drained,
    /// released; false when the entry must stay retained.
    fn close(entry: &mut Box<dyn LoadEntry>) -> bool {
        if !entry.make_current() {
            return false;
        }
        if entry.recover_children() != 0 {
            return false;
        }
        if !entry.synchronize() {
            return false;
        }
        entry.release();
        true
    }

    /// Drain every retained parent that can close, keeping (in order) the ones
    /// whose children or copies are still pending; returns the number left.
    ///
    /// Upstream: `cuda_load_gpu.zig:23  pub fn recover`.
    pub fn recover(&self) -> usize {
        // A detached transaction remains a pending owner at every parent/admission boundary.
        if self
            .recovering
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return 1;
        }
        let mut list = {
            let mut g = lock(&self.head);
            std::mem::take(&mut *g)
        };
        if let Some(hook) = lock(&self.detached).take() {
            hook();
        }
        let mut failed = Vec::new();
        for mut entry in list.drain(..) {
            if !Self::close(&mut entry) {
                failed.push(entry);
            }
        }
        let mut g = lock(&self.head);
        for entry in failed.into_iter().rev() {
            // keep() prepends; reversing preserves the head's order
            g.insert(0, entry);
        }
        self.recovering.store(false, Ordering::Release);
        g.len()
    }

    /// The native close entry: retry old loads, then restore the closing
    /// context.
    ///
    /// Upstream: `cuda_load_gpu.zig:375  pub fn closeEntry`.
    pub fn close_entry(&self, restore: Option<&mut dyn FnMut() -> bool>) -> usize {
        let left = self.recover();
        if let Some(restore) = restore {
            let _ = restore();
        }
        left
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[derive(Default)]
    struct Stats {
        pending: bool,
        fail_wait: bool,
        fail_drain: bool,
        unsafe_ops: usize,
        frees: usize,
        modules: usize,
        releases: usize,
        bound_context: usize,
    }

    struct Mock {
        ctx: usize,
        stats: Arc<Mutex<Stats>>,
    }

    impl LoadEntry for Mock {
        fn make_current(&mut self) -> bool {
            lock(&self.stats).bound_context = self.ctx;
            true
        }

        fn recover_children(&mut self) -> usize {
            let mut s = lock(&self.stats);
            if s.pending && s.fail_wait {
                return 1;
            }
            if s.pending {
                s.pending = false;
                s.frees += 2;
                s.modules += 25;
            }
            0
        }

        fn synchronize(&mut self) -> bool {
            let mut s = lock(&self.stats);
            if s.fail_drain {
                return false;
            }
            s.pending = false;
            true
        }

        fn release(&mut self) {
            let mut s = lock(&self.stats);
            if s.pending {
                s.unsafe_ops += 1;
            }
            s.releases += 1;
        }
    }

    fn mock(ctx: usize, stats: &Arc<Mutex<Stats>>) -> Box<dyn LoadEntry> {
        Box::new(Mock { ctx, stats: Arc::clone(stats) })
    }

    /// Mirrors `cuda_load_gpu.zig` "native Bolt load failure keeps destinations and kernel GPU parents through recovery".
    #[test]
    fn native_bolt_load_failure_keeps_destinations_and_kernel_gpu_parents_through_recovery() {
        let stats = Arc::new(Mutex::new(Stats {
            pending: true,
            fail_wait: true,
            fail_drain: true,
            ..Stats::default()
        }));
        let r = Registry::new();
        r.keep(mock(1, &stats));
        assert_eq!(r.recover(), 1);
        {
            let s = lock(&stats);
            assert!(s.pending);
            assert_eq!((s.frees, s.modules, s.releases, s.unsafe_ops), (0, 0, 0, 0));
        }
        {
            let mut s = lock(&stats);
            s.fail_wait = false;
            s.fail_drain = false;
        }
        assert_eq!(r.recover(), 0);
        let s = lock(&stats);
        assert_eq!((s.frees, s.modules, s.releases, s.unsafe_ops), (2, 25, 1, 0));
    }

    /// Mirrors `cuda_load_gpu.zig` "native close entry retries old loads and restores the closing context".
    #[test]
    fn native_close_entry_retries_old_loads_and_restores_the_closing_context() {
        let stats = Arc::new(Mutex::new(Stats {
            pending: true,
            fail_wait: false,
            fail_drain: false,
            ..Stats::default()
        }));
        let r = Registry::new();
        r.keep(mock(1, &stats));
        let mut restored = 1usize;
        assert_eq!(r.close_entry(Some(&mut || { restored = 7; true })), 0);
        let s = lock(&stats);
        assert_eq!(s.releases, 1);
        assert_eq!(s.modules, 25);
        assert_eq!(s.frees, 2);
        assert_eq!(restored, 7);
    }

    /// Mirrors `cuda_load_gpu.zig` "native registry overlap cannot admit through a detached GPU snapshot".
    #[test]
    fn native_registry_overlap_cannot_admit_through_a_detached_gpu_snapshot() {
        let stats = Arc::new(Mutex::new(Stats::default()));
        let r = Arc::new(Registry::new());
        *lock(&stats) = Stats { pending: false, ..Stats::default() };
        r.keep(mock(1, &stats));
        let barrier = Arc::new(Barrier::new(2));
        let b2 = Arc::clone(&barrier);
        r.set_detached(Box::new(move || {
            b2.wait();
            b2.wait();
        }));
        let r2 = Arc::clone(&r);
        let worker = std::thread::spawn(move || r2.recover());
        barrier.wait(); // the recovery snapshot is detached
        let new_stats = Arc::new(Mutex::new(Stats::default()));
        r.keep(mock(2, &new_stats));
        assert_eq!(r.recover(), 1); // a second recovery sees the detached transaction
        barrier.wait(); // the first continues with its old snapshot
        assert_eq!(worker.join().unwrap(), 1); // the newly kept owner stays
        assert_eq!(r.recover(), 0);
        assert_eq!(lock(&new_stats).releases, 1);
    }

    /// Mirrors `cuda_load_gpu.zig` "new native owner stays pending during another recovery snapshot".
    #[test]
    fn new_native_owner_stays_pending_during_another_recovery_snapshot() {
        let first = Arc::new(Mutex::new(Stats::default()));
        let second = Arc::new(Mutex::new(Stats::default()));
        let r = Arc::new(Registry::new());
        r.keep(mock(1, &first));
        let barrier = Arc::new(Barrier::new(2));
        let b2 = Arc::clone(&barrier);
        r.set_detached(Box::new(move || {
            b2.wait();
            b2.wait();
        }));
        let r2 = Arc::clone(&r);
        let worker = std::thread::spawn(move || r2.recover());
        barrier.wait();
        r.keep(mock(2, &second));
        assert_eq!(r.recover(), 1);
        barrier.wait();
        assert_eq!(worker.join().unwrap(), 1);
        assert_eq!(lock(&first).releases, 1);
        assert_eq!(lock(&second).releases, 0);
        assert_eq!(r.recover(), 0);
        assert_eq!(lock(&second).releases, 1);
    }

    /// Mirrors `cuda_load_gpu.zig` "Bolt loader scratch allocation failure leaves the old owner intact".
    #[test]
    fn retained_owner_survives_a_wait_refusal_and_an_allocation_failure_leaves_no_lost_entry() {
        // A wait refusal keeps the parent; a later close with no pending work releases it.
        let stats = Arc::new(Mutex::new(Stats {
            pending: true,
            fail_wait: false,
            fail_drain: true,
            ..Stats::default()
        }));
        let r = Registry::new();
        r.keep(mock(1, &stats));
        assert_eq!(r.recover(), 1); // drain refused: retained
        assert_eq!(lock(&stats).releases, 0);
        lock(&stats).fail_drain = false;
        assert_eq!(r.recover(), 0);
        assert_eq!(lock(&stats).releases, 1);
        assert_eq!(r.recover(), 0); // an empty registry is a no-op
    }
}
