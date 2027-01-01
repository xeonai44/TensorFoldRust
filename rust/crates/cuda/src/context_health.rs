//! Sticky device faults belong to the retained CUDA context, shared across
//! its streams and host threads.
//!
//! Host-only port of `zig/src/cuda/context_health.zig` (97 lines, 2 inline
//! walks). Labelled adaptations: the process-local custody table keys entries
//! by caller-supplied `DriverId`/`ContextId` tokens (upstream compares
//! `@intFromPtr(driver)` and the `abi.Context` pointer); a `std::sync::Mutex`
//! serialises the table instead of the upstream spinlock; the first mirrored
//! walk drives `observe` with the non-sticky/sticky result codes directly in
//! place of `Driver.result` and `copy_source.setCurrent`; and both mirrored
//! walks take a test lock because the upstream table is process-global.
//! The table never binds a context, calls the driver or waits on the GPU.

use crate::abi;
use std::sync::Mutex;

/// Stable host identity of the driver a context belongs to. Upstream:
/// `@intFromPtr(d)` in `context_health.zig:21`.
pub type DriverId = usize;

/// Host identity of a retained context. Upstream: `abi.Context` equality in
/// `context_health.zig:21`.
pub type ContextId = usize;

/// The number of contexts the custody table holds. Upstream: `entries: [64]`
/// (`context_health.zig:6`).
pub const MAX_ENTRIES: usize = 64;

#[derive(Clone, Copy)]
struct Entry {
    driver: DriverId,
    context: ContextId,
    refs: usize,
    fault: abi::Result,
}

const EMPTY: Entry = Entry {
    driver: 0,
    context: 0,
    refs: 0,
    fault: 0,
};

static ENTRIES: Mutex<[Entry; MAX_ENTRIES]> = Mutex::new([EMPTY; MAX_ENTRIES]);

/// The refusal when every custody slot is taken. Upstream:
/// `error.OutOfMemory` (`context_health.zig:29`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CUDA context health custody is full")
    }
}

impl std::error::Error for Error {}

/// CUDA reports these asynchronous execution faults as requiring context
/// destruction before further work.
///
/// Upstream: `sticky` (`context_health.zig:10`).
#[must_use]
pub fn sticky(code: abi::Result) -> bool {
    matches!(
        code,
        214 | 700 | 702 | 709 | 710 | 714 | 715 | 716 | 717 | 718 | 719
    )
}

/// Register before the context escapes; a second retain cannot clear an
/// existing fault.
///
/// Upstream: `retain` (`context_health.zig:18`).
pub fn retain(driver: DriverId, context: ContextId) -> Result<(), Error> {
    let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    for e in entries.iter_mut() {
        if e.refs > 0 && e.driver == driver && e.context == context {
            e.refs += 1;
            return Ok(());
        }
    }
    for e in entries.iter_mut() {
        if e.refs == 0 {
            *e = Entry {
                driver,
                context,
                refs: 1,
                fault: 0,
            };
            return Ok(());
        }
    }
    Err(Error::OutOfMemory)
}

/// Only the last owner removes a context; an engine close/reopen must still
/// pass the driver's load checks.
///
/// Upstream: `release` (`context_health.zig:33`).
pub fn release(driver: DriverId, context: ContextId) {
    let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    for e in entries.iter_mut() {
        if e.refs > 0 && e.driver == driver && e.context == context {
            e.refs -= 1;
            if e.refs == 0 {
                *e = EMPTY;
            }
            return;
        }
    }
}

/// Record a sticky execution fault on the first owner; later faults do not
/// overwrite the first.
///
/// Upstream: `observe` (`context_health.zig:43`).
pub fn observe(driver: DriverId, context: ContextId, code: abi::Result) {
    if !sticky(code) {
        return;
    }
    let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    for e in entries.iter_mut() {
        if e.refs > 0 && e.driver == driver && e.context == context {
            if e.fault == 0 {
                e.fault = code;
            }
            return;
        }
    }
}

/// Host-only readiness: no context binding, driver call or GPU wait on the
/// HTTP thread. A context that is not retained reads healthy, as upstream.
///
/// Upstream: `healthy` (`context_health.zig:54`).
#[must_use]
pub fn healthy(driver: DriverId, context: ContextId) -> bool {
    let entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    for e in entries.iter() {
        if e.refs > 0 && e.driver == driver && e.context == context {
            return e.fault == 0;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn serial() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    struct ReleaseOnDrop {
        driver: DriverId,
        contexts: Vec<ContextId>,
    }

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            for context in self.contexts.drain(..) {
                release(self.driver, context);
            }
        }
    }

    /// Mirrors `context_health.zig:61`: sticky faults survive success and
    /// another retain; other contexts and 800 stay healthy.
    #[test]
    fn cuda_context_health_sticky_faults_survive_success_and_another_retain_other_contexts_and_800_stay_healthy()
     {
        let _guard = serial();
        let d: DriverId = 0xD1;
        let first: ContextId = 0x3251;
        let other: ContextId = 0x3252;
        let mut custody = ReleaseOnDrop {
            driver: d,
            contexts: Vec::new(),
        };
        retain(d, first).expect("retain first");
        custody.contexts.push(first);
        retain(d, other).expect("retain other");
        custody.contexts.push(other);

        // Upstream's `d.result(800)`/`d.result(2)`/`d.result(700)`/`d.result(0)`
        // go through the driver; the host table only sees `observe` for the
        // sticky code, non-sticky codes leave health untouched.
        observe(d, first, 800);
        assert!(healthy(d, first));
        observe(d, first, 2);
        assert!(healthy(d, first));
        observe(d, first, 700);
        assert!(!healthy(d, first));
        observe(d, first, 0);
        assert!(!healthy(d, first));
        retain(d, first).expect("second retain");
        custody.contexts.push(first);
        assert!(!healthy(d, first));
        release(d, first);
        custody.contexts.pop();
        assert!(!healthy(d, first));
        assert!(healthy(d, other));
        for code in [214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719] {
            assert!(sticky(code));
        }
        for code in [0, 1, 2, 600, 701, 800, 801] {
            assert!(!sticky(code));
        }
        // The two deferred releases in upstream drop both remaining refs;
        // ReleaseOnDrop does the same if an assertion returns early.
        custody.contexts.clear();
        release(d, other);
        release(d, first);
        assert!(healthy(d, first));
        assert!(healthy(d, other));
    }

    /// Mirrors `context_health.zig:87`: exhausted custody refuses another
    /// context before it can escape.
    #[test]
    fn cuda_context_health_exhausted_custody_refuses_another_context_before_it_can_escape() {
        let _guard = serial();
        let d: DriverId = 0xD2;
        let mut custody = ReleaseOnDrop {
            driver: d,
            contexts: Vec::new(),
        };
        for i in 0..MAX_ENTRIES {
            retain(d, 0x10000 + i).expect("custody slot");
            custody.contexts.push(0x10000 + i);
        }
        assert_eq!(retain(d, 0x20000), Err(Error::OutOfMemory));
    }

    /// Port-added: an unknown context reads healthy, a non-sticky observation
    /// is ignored, and the first sticky fault is the one retained.
    #[test]
    fn port_added_unknown_context_is_healthy_and_the_first_sticky_fault_is_kept() {
        let _guard = serial();
        let d: DriverId = 0xD3;
        let context: ContextId = 0x7777;
        assert!(healthy(d, context));
        observe(d, context, 700);
        assert!(healthy(d, context));
        retain(d, context).expect("retain");
        observe(d, context, 2);
        assert!(healthy(d, context));
        observe(d, context, 700);
        assert!(!healthy(d, context));
        observe(d, context, 719);
        assert!(!healthy(d, context));
        release(d, context);
        assert!(healthy(d, context));
    }
}
