//! A folded-memory prefix a backend could not restore: its pass stops before a
//! placeholder row is fed as text.
//!
//! Port of `zig/src/core/lanes/memory_restore.zig` (7 lines).

use crate::stream::Stream;

/// Why a fallback was refused.
///
/// Upstream: `memory_restore.zig:5  pub fn refuseFallback`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MemoryRestoreFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MemoryRestoreFailed")
    }
}

impl std::error::Error for Error {}

/// A failed restore of the stream's reuse, before a fallback feeds row 0: a
/// memory stream refuses (its prefix is placeholders).
///
/// Upstream: `memory_restore.zig:5  pub fn refuseFallback`.
///
/// # Errors
/// [`Error::MemoryRestoreFailed`] when the stream's folded-memory state is
/// active.
pub fn refuse_fallback(s: &Stream<'_>) -> Result<(), Error> {
    if s.memory_active {
        return Err(Error::MemoryRestoreFailed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::Spec;

    /// A memory stream refuses the fallback; a plain one does not.
    #[test]
    fn a_memory_stream_refuses_the_fallback() {
        let plain = Stream::init(Spec::new("a", &[1], 1));
        assert_eq!(refuse_fallback(&plain), Ok(()));
        let memory = Stream::init(Spec {
            memory_active: true,
            ..Spec::new("a", &[1], 1)
        });
        assert_eq!(
            refuse_fallback(&memory),
            Err(Error::MemoryRestoreFailed)
        );
    }
}
