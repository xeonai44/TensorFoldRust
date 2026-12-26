//! The process closes an engine before releasing that reload's scratch owner.
//!
//! Port of `zig/src/server/idle_unload_closer.zig` (45 lines). The Zig
//! pointer callbacks become owned boxed closures and the arena pointer
//! becomes an owned scratch value dropped at the same points; no allocation
//! crosses an unsafe boundary.

/// One opened engine's close and optional halt callbacks.
///
/// Upstream: `api.Opened` fields `close`/`halt` used by `Closer`
/// (`idle_unload_closer.zig:6,19,35`).
type CloseFn = Box<dyn FnOnce()>;
type HaltFn = Box<dyn Fn(&str)>;

pub struct Opened {
    close: Option<CloseFn>,
    halt: Option<HaltFn>,
}

impl Opened {
    /// An opened engine with its close callback and optional halt callback.
    pub fn new(close: impl FnOnce() + 'static, halt: Option<HaltFn>) -> Opened {
        Opened {
            close: Some(Box::new(close)),
            halt,
        }
    }
}

/// Closes the current reload's engine once, and its scratch owner after it.
///
/// Upstream: `idle_unload_closer.zig:5  pub const Closer`.
pub struct Closer {
    opened: Opened,
    closed: bool,
    scratch: Option<Box<dyn std::any::Any>>,
}

impl Closer {
    /// A closer around an opened engine that has not closed yet.
    pub fn new(opened: Opened) -> Closer {
        Closer {
            opened,
            closed: false,
            scratch: None,
        }
    }

    /// Adopt the freshly opened engine and scratch after the old owner closed.
    ///
    /// Upstream: `idle_unload_closer.zig:9  pub fn adopt`.
    pub fn adopt(&mut self, opened: Opened, scratch: Option<Box<dyn std::any::Any>>) {
        assert!(self.closed, "adopt before the previous owner closed");
        self.scratch = None; // drop the old scratch owner first
        self.opened = opened;
        self.scratch = scratch;
        self.closed = false;
    }

    /// Close the engine once; a second call does nothing.
    ///
    /// Upstream: `idle_unload_closer.zig:16  pub fn closeOnce`.
    pub fn close_once(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(close) = self.opened.close.take() {
            close();
        }
    }

    /// Final teardown: close the engine, then release its scratch owner.
    ///
    /// Upstream: `idle_unload_closer.zig:22  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.close_once();
        self.scratch = None;
    }

    /// The close callback (`Reopen.close_held`): closes once.
    ///
    /// Upstream: `idle_unload_closer.zig:27  pub fn close`.
    pub fn close(&mut self) {
        self.close_once();
    }

    /// Halt the current owner at the drain deadline; a closed owner is ignored.
    ///
    /// Upstream: `idle_unload_closer.zig:31  pub fn halt`.
    pub fn halt(&self, reason: &str) {
        if self.closed {
            return;
        }
        if let Some(halt) = &self.opened.halt {
            halt(reason);
        }
    }

    /// Whether the current engine has closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Count {
        closed: bool,
        halts: u32,
        unsafe_halts: u32,
    }

    fn counted(count: Arc<Mutex<Count>>) -> Opened {
        let on_close = Arc::clone(&count);
        let on_halt = Arc::clone(&count);
        Opened::new(
            move || {
                on_close.lock().unwrap().closed = true;
            },
            Some(Box::new(move |_reason: &str| {
                let mut c = on_halt.lock().unwrap();
                if c.closed {
                    c.unsafe_halts += 1;
                }
                c.halts += 1;
            })),
        )
    }

    struct DropCount(Arc<AtomicUsize>);
    impl Drop for DropCount {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Mirrors `idle_unload_deadline_test.zig:23  test "idle deadline: the
    /// fallback closer ignores a closed owner and halts the replacement"`.
    #[test]
    fn fallback_closer_ignores_a_closed_owner_and_halts_the_replacement() {
        let a = Arc::new(Mutex::new(Count::default()));
        let b = Arc::new(Mutex::new(Count::default()));
        let drops = Arc::new(AtomicUsize::new(0));
        let mut closer = Closer::new(counted(Arc::clone(&a)));
        closer.close_once();
        assert!(closer.is_closed());
        assert!(a.lock().unwrap().closed);
        closer.halt("restarting");
        assert_eq!(a.lock().unwrap().halts, 0);
        assert_eq!(a.lock().unwrap().unsafe_halts, 0);
        // adopting a replacement releases the old scratch and re-arms close/halt
        closer.adopt(
            counted(Arc::clone(&b)),
            Some(Box::new(DropCount(Arc::clone(&drops)))),
        );
        assert!(!closer.is_closed());
        closer.halt("restarting");
        assert_eq!(a.lock().unwrap().halts, 0);
        assert_eq!(b.lock().unwrap().halts, 1);
        assert_eq!(drops.load(Ordering::Acquire), 0);
        closer.close_once();
        assert!(b.lock().unwrap().closed);
        closer.halt("restarting");
        assert_eq!(b.lock().unwrap().halts, 1);
        assert_eq!(b.lock().unwrap().unsafe_halts, 0);
        closer.deinit();
        assert_eq!(drops.load(Ordering::Acquire), 1);
    }

    /// Port-added: `adopt` releases the old scratch owner before installing
    /// the new one and `deinit` closes the current engine once (`idle_unload_closer.zig:9,22,27`).
    #[test]
    fn adopt_and_deinit_release_scratch_once_and_close_once() {
        let a = Arc::new(Mutex::new(Count::default()));
        let b = Arc::new(Mutex::new(Count::default()));
        let drops = Arc::new(AtomicUsize::new(0));
        let mut closer = Closer::new(counted(Arc::clone(&a)));
        closer.close_once();
        closer.adopt(
            counted(Arc::clone(&b)),
            Some(Box::new(DropCount(Arc::clone(&drops)))),
        );
        assert!(a.lock().unwrap().closed);
        closer.deinit();
        assert_eq!(drops.load(Ordering::Acquire), 1);
        assert!(b.lock().unwrap().closed);
        // close and deinit after deinit are no-ops on the closed owner
        closer.close();
        closer.halt("restarting");
        assert_eq!(b.lock().unwrap().halts, 0);
    }
}
