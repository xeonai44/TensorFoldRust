//! Completion evidence gates reuse and release of asynchronous readback
//! storage.
//!
//! Port of `zig/src/families/drama3/completion.zig` (53 lines).

/// One asynchronous readback wait.
pub trait Wait {
    /// The wait's refusal.
    type Error;
    fn call(&mut self) -> Result<(), Self::Error>;
}

/// Every wait is called; the first error is returned after all have run.
///
/// Upstream: `completion.zig:4  pub fn drain`.
///
/// # Errors
/// The first wait's error.
pub fn drain<W: Wait>(waits: &mut [W]) -> Result<(), W::Error> {
    let mut first: Option<W::Error> = None;
    for w in waits.iter_mut() {
        if let Err(err) = w.call() {
            if first.is_none() {
                first = Some(err);
            }
        }
    }
    match first {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Admission state: a failed drain closes it.
///
/// Upstream: `completion.zig:11  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub closed: bool,
}

impl State {
    /// Drain the waits; a failure closes admission and returns false.
    ///
    /// Upstream: `completion.zig:13  pub fn settle`.
    pub fn settle<W: Wait>(&mut self, waits: &mut [W]) -> bool {
        if drain(waits).is_err() {
            self.closed = true;
            return false;
        }
        true
    }
}

/// An owner whose storage is released once its completion is proved.
pub trait Owner {
    /// The completion's refusal.
    type Error;
    fn complete(&mut self) -> Result<(), Self::Error>;
    fn release_owned(&mut self);
}

/// Prove completion, then release; false (and no release) on a failure.
///
/// Upstream: `completion.zig:21  pub fn release`.
pub fn release<O: Owner>(owner: &mut O) -> bool {
    if owner.complete().is_err() {
        return false;
    }
    owner.release_owned();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    struct Waiter {
        failed: bool,
        calls: Rc<Cell<usize>>,
    }

    impl Wait for Waiter {
        type Error = &'static str;
        fn call(&mut self) -> Result<(), &'static str> {
            self.calls.set(self.calls.get() + 1);
            if self.failed {
                Err("DrainFailed")
            } else {
                Ok(())
            }
        }
    }

    struct Holder {
        failed: bool,
        calls: Rc<Cell<usize>>,
        released: usize,
    }

    impl Owner for Holder {
        type Error = &'static str;
        fn complete(&mut self) -> Result<(), &'static str> {
            // the two readbacks a completion proves
            let mut waits = [
                Waiter {
                    failed: self.failed,
                    calls: self.calls.clone(),
                },
                Waiter {
                    failed: self.failed,
                    calls: self.calls.clone(),
                },
            ];
            drain(&mut waits)
        }
        fn release_owned(&mut self) {
            self.released += 1;
        }
    }

    /// Mirrors completion.zig:26: a failed drain closes admission and retains
    /// readback storage until completion is proved.
    #[test]
    fn a_failed_drain_closes_admission_and_retains_storage() {
        let calls = Rc::new(Cell::new(0));
        let mut o = Holder {
            failed: true,
            calls: calls.clone(),
            released: 0,
        };
        let mut state = State::default();
        let mut one = [Waiter {
            failed: true,
            calls: calls.clone(),
        }];
        assert!(!state.settle(&mut one));
        assert!(state.closed);
        assert!(!release(&mut o));
        assert_eq!(o.released, 0);
        assert_eq!(calls.get(), 3);
        o.failed = false;
        assert!(release(&mut o));
        assert!(state.closed);
        assert_eq!(o.released, 1);
        assert_eq!(calls.get(), 5);
    }
}
