//! MTLPurgeableState's values (Metal's ABI) and the two transitions the Qwen
//! idle weight release asks for.
//!
//! Port of `zig/src/metal/purgeable.zig` (21 lines).

/// MTLPurgeableState's values (Metal's ABI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum State {
    KeepCurrent = 1,
    NonVolatile = 2,
    Volatile = 3,
    Empty = 4,
}

/// Released weights: the OS may discard the buffer's contents while no GPU
/// work reads them.
pub const RELEASE: usize = State::Volatile as usize;
/// Restored weights: the contents must stay valid before any GPU command
/// reads them again.
pub const RESTORE: usize = State::NonVolatile as usize;

/// `setPurgeableState`: returns the buffer's previous state; Empty means the
/// OS discarded the contents (purgeable.zig:12).
pub fn discarded(previous: usize) -> bool {
    previous == State::Empty as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The idle release asks Metal for Volatile, restores to NonVolatile and
    /// reads Empty as discarded (purgeable.zig:15).
    #[test]
    fn the_release_transitions_and_the_discarded_read() {
        assert_eq!(RELEASE, 3);
        assert_eq!(RESTORE, 2);
        assert!(discarded(4));
        for previous in [1usize, 2, 3] {
            assert!(!discarded(previous));
        }
    }
}
