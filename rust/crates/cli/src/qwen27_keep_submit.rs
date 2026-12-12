//! Submit an owned keep before publishing its completed tap rows; the caller
//! owns every GPU resource.
//!
//! Port of `zig/src/native/qwen27_keep_submit.zig` (132 lines).

/// Whether `path` is a non-empty prefix of `gathered`.
///
/// Upstream: `qwen27_keep_submit.zig:3  pub fn prefix`.
pub fn prefix(gathered: &[u32], path: &[u32]) -> bool {
    !path.is_empty() && path.len() <= gathered.len() && path == &gathered[..path.len()]
}

/// The head row's refusal (upstream's `error.BadHeadRow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadHeadRow;

impl std::fmt::Display for BadHeadRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadHeadRow")
    }
}

impl std::error::Error for BadHeadRow {}

/// Shared logits are complete at the existing verify wait; keep writes only
/// cache state on the ready path.
///
/// Upstream: `qwen27_keep_submit.zig:7  pub fn restoreHead`.
///
/// # Errors
/// [`BadHeadRow`] for a zero width, a width that does not divide the logits,
/// or a row past them.
pub fn restore_head(logits: &mut [u16], width: usize, row: u32) -> Result<(), BadHeadRow> {
    if width == 0 || logits.len() % width != 0 || row as usize >= logits.len() / width {
        return Err(BadHeadRow);
    }
    if row == 0 {
        return Ok(());
    }
    let at = row as usize * width;
    logits.copy_within(at..at + width, 0);
    Ok(())
}

/// A committed command buffer.
pub trait Buffer {
    fn commit(&self);
    fn wait(&self);
}

/// The GPU resources one keep submission owns.
pub trait KeepSubmit {
    type Buffer: Buffer;
    type Error;

    fn encode(&mut self, ready: bool) -> Result<Self::Buffer, Self::Error>;
    fn keep(&mut self) -> Result<Self::Buffer, Self::Error>;
    fn check(&mut self, cb: &Self::Buffer) -> Result<(), Self::Error>;
    fn hold(&mut self, cb: &Self::Buffer);
    fn publish(&mut self) -> Result<(), Self::Error>;
    fn drain(&mut self) -> Result<(), Self::Error>;
}

/// Encode and submit the keep, then publish its rows.
///
/// Upstream: `qwen27_keep_submit.zig:12  pub fn run`.
///
/// # Errors
/// The first failure: a keep that cannot encode (after its taps wait), a
/// failed check or publication (after a drain attempt).
pub fn run<C: KeepSubmit>(c: &mut C, ready: bool) -> Result<(), C::Error> {
    let cb = c.encode(ready)?;
    cb.commit();
    if ready {
        c.hold(&cb);
    } else {
        // the drafter waits only for the taps and head; the keep runs behind it
        // until the next settle
        let keep = match c.keep() {
            Ok(keep) => keep,
            Err(err) => {
                cb.wait();
                return Err(err);
            }
        };
        keep.commit();
        c.hold(&keep);
        cb.wait();
        if let Err(err) = c.check(&cb) {
            let _ = c.drain();
            return Err(err);
        }
    }
    if let Err(err) = c.publish() {
        let _ = c.drain();
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Counts {
        waits: usize,
        commits: usize,
        retained: bool,
        published: bool,
        drained: usize,
    }

    #[derive(Clone)]
    struct RecBuffer {
        counts: Rc<RefCell<Counts>>,
    }

    impl Buffer for RecBuffer {
        fn commit(&self) {
            self.counts.borrow_mut().commits += 1;
        }
        fn wait(&self) {
            self.counts.borrow_mut().waits += 1;
        }
    }

    struct Recording {
        counts: Rc<RefCell<Counts>>,
        fail_check: bool,
        fail_publish: bool,
        fail_keep: bool,
    }

    impl Default for Recording {
        fn default() -> Self {
            Recording {
                counts: Rc::new(RefCell::new(Counts::default())),
                fail_check: false,
                fail_publish: false,
                fail_keep: false,
            }
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum TestError {
        KeepEncode,
        GpuFailed,
        BadTaps,
    }

    impl KeepSubmit for Recording {
        type Buffer = RecBuffer;
        type Error = TestError;

        fn encode(&mut self, _ready: bool) -> Result<RecBuffer, TestError> {
            Ok(RecBuffer {
                counts: self.counts.clone(),
            })
        }
        fn keep(&mut self) -> Result<RecBuffer, TestError> {
            if self.fail_keep {
                return Err(TestError::KeepEncode);
            }
            Ok(RecBuffer {
                counts: self.counts.clone(),
            })
        }
        fn check(&mut self, _cb: &RecBuffer) -> Result<(), TestError> {
            if self.fail_check {
                return Err(TestError::GpuFailed);
            }
            Ok(())
        }
        fn hold(&mut self, _cb: &RecBuffer) {
            self.counts.borrow_mut().retained = true;
        }
        fn publish(&mut self) -> Result<(), TestError> {
            if self.fail_publish {
                return Err(TestError::BadTaps);
            }
            self.counts.borrow_mut().published = true;
            Ok(())
        }
        fn drain(&mut self) -> Result<(), TestError> {
            let mut c = self.counts.borrow_mut();
            c.drained += 1;
            c.retained = false;
            Ok(())
        }
    }

    /// Mirrors qwen27_keep_submit.zig:74: prefetched taps publish with no
    /// blocking keep wait before the next drafter.
    #[test]
    fn prefetched_taps_publish_without_a_blocking_wait() {
        let mut r = Recording::default();
        run(&mut r, true).expect("the ready path");
        {
            let c = r.counts.borrow();
            assert_eq!(c.commits, 1);
            assert_eq!(c.waits, 0);
            assert!(c.retained && c.published);
        }
        r.drain().expect("drain");
        assert!(!r.counts.borrow().retained);
    }

    /// Mirrors qwen27_keep_submit.zig:83: a non-prefetched keep waits and
    /// refuses publication on failure.
    #[test]
    fn a_non_prefetched_keep_waits_and_refuses_publication() {
        let mut r = Recording {
            fail_check: true,
            ..Recording::default()
        };
        assert_eq!(run(&mut r, false), Err(TestError::GpuFailed));
        let c = r.counts.borrow();
        assert_eq!(c.waits, 1);
        assert!(!c.published && !c.retained);
    }

    /// Mirrors qwen27_keep_submit.zig:89: a non-prefetched keep waits for its
    /// taps alone and runs behind the next drafter.
    #[test]
    fn a_non_prefetched_keep_runs_behind_the_next_drafter() {
        let mut r = Recording::default();
        run(&mut r, false).expect("the keep path");
        {
            let c = r.counts.borrow();
            assert_eq!(c.commits, 2);
            assert_eq!(c.waits, 1);
            assert!(c.retained && c.published);
        }
        r.drain().expect("drain");
        assert!(!r.counts.borrow().retained);
    }

    /// Mirrors qwen27_keep_submit.zig:98: a keep that cannot encode waits out
    /// its taps and holds nothing.
    #[test]
    fn a_keep_that_cannot_encode_waits_out_its_taps() {
        let mut r = Recording {
            fail_keep: true,
            ..Recording::default()
        };
        assert_eq!(run(&mut r, false), Err(TestError::KeepEncode));
        let c = r.counts.borrow();
        assert_eq!(c.commits, 1);
        assert_eq!(c.waits, 1);
        assert!(!c.retained && !c.published);
    }

    /// Mirrors qwen27_keep_submit.zig:105: publication failure drains the
    /// submitted asynchronous keep.
    #[test]
    fn publication_failure_drains_the_submitted_keep() {
        let mut r = Recording {
            fail_publish: true,
            ..Recording::default()
        };
        assert_eq!(run(&mut r, true), Err(TestError::BadTaps));
        let c = r.counts.borrow();
        assert_eq!(c.drained, 1);
        assert!(!c.retained && !c.published);
    }

    /// Mirrors qwen27_keep_submit.zig:111: the core may keep a prefix, but a
    /// changed path needs its own tap gather.
    #[test]
    fn the_core_may_keep_a_prefix() {
        assert!(prefix(&[0, 2, 7], &[0, 2]));
        assert!(prefix(&[0, 2, 7], &[0, 2, 7]));
        assert!(!prefix(&[0, 2, 7], &[0, 3]));
        assert!(!prefix(&[0, 2, 7], &[0, 2, 7, 8]));
        assert!(!prefix(&[0, 2, 7], &[]));
    }

    /// Mirrors qwen27_keep_submit.zig:119: completed shared logits restore the
    /// authoritative row without a GPU submission.
    #[test]
    fn completed_shared_logits_restore_the_authoritative_row() {
        let mut words = [0u16, 1, 2, 0x8000, 0x7f80, 0x7fc1, 0xffff, 0x0001, 0x3f80];
        let untouched = words;
        restore_head(&mut words, 3, 2).expect("row 2");
        assert_eq!(words[0..3], untouched[6..9]);
        assert_eq!(words[3..], untouched[3..]);
        let restored = words;
        restore_head(&mut words, 3, 0).expect("row 0");
        assert_eq!(words, restored);
        assert_eq!(restore_head(&mut words, 3, 3), Err(BadHeadRow));
        assert_eq!(restore_head(&mut words, 2, 1), Err(BadHeadRow));
        assert_eq!(restore_head(&mut words, 0, 0), Err(BadHeadRow));
        assert_eq!(words, restored);
    }
}
