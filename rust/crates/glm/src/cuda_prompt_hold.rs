//! A sequence arena owns the prompt row until its first draft consumes it,
//! across every admission pass.
//!
//! Port of `zig/src/families/glm/cuda_prompt_hold.zig` (7 lines). Upstream
//! reads `e.cur.st.prompt_hidden` and `e.c.hidden` through `anytype`;
//! [`PromptHold`] names those fields and the row copy, and the two free
//! functions keep upstream's exact destination/byte-count rule. The GLM CUDA
//! engine's `Engine.copy`, per-slot sequence arena and `holdPrompt`/`input`
//! wiring (`cuda_engine.zig:431`, `:448`) are unported, so this host helper
//! has no production caller yet.

/// The engine/sequence-arena fields `save` and `input` touch (upstream
/// `e.copy`, `e.cur.st.prompt_hidden`, `e.c.hidden`).
pub trait PromptHold {
    type Error;

    /// The model's hidden width (`e.c.hidden`, `cuda_prompt_hold.zig:3`).
    fn hidden(&self) -> usize;

    /// The current sequence arena's prompt-hidden row (`e.cur.st.prompt_hidden`,
    /// `cuda_prompt_hold.zig:3` and `:6`).
    fn prompt_hidden(&self) -> u64;

    /// `e.copy(dst, src, bytes)` (`cuda_prompt_hold.zig:3`).
    fn copy(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), Self::Error>;
}

/// Copy the prompt hidden row into the sequence arena's owned row
/// (`cuda_prompt_hold.zig:2-4`).
///
/// Labelled adaptation: upstream's unchecked `e.c.hidden * 2` uses a
/// saturating doubling here so a malformed width cannot wrap in release or
/// panic in debug; realistic widths are unaffected.
///
/// # Errors
/// Propagates [`PromptHold::copy`]'s error unchanged (upstream `try`).
pub fn save<E: PromptHold>(e: &mut E, src: u64) -> Result<(), E::Error> {
    let dst = e.prompt_hidden();
    let bytes = e.hidden().saturating_mul(2);
    e.copy(dst, src, bytes)
}

/// The prompt row's device address in the current sequence arena
/// (`cuda_prompt_hold.zig:5-7`).
pub fn input<E: PromptHold>(e: &E) -> u64 {
    e.prompt_hidden()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CopyError {
        CopyFailed,
    }

    struct Arena {
        hidden: usize,
        prompt_hidden: u64,
        copies: Vec<(u64, u64, usize)>,
        fail: bool,
    }

    impl PromptHold for Arena {
        type Error = CopyError;

        fn hidden(&self) -> usize {
            self.hidden
        }

        fn prompt_hidden(&self) -> u64 {
            self.prompt_hidden
        }

        fn copy(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), Self::Error> {
            if self.fail {
                return Err(CopyError::CopyFailed);
            }
            self.copies.push((dst, src, bytes));
            Ok(())
        }
    }

    /// Upstream carries no inline test; this pins `save` copying
    /// `hidden * 2` bytes to the arena's current `prompt_hidden` row
    /// (`cuda_prompt_hold.zig:3`).
    #[test]
    fn prompt_hold_save_copies_hidden_row_bytes_to_the_arena_row() {
        let mut e = Arena {
            hidden: 5_120,
            prompt_hidden: 0x1000,
            copies: Vec::new(),
            fail: false,
        };
        save(&mut e, 0x2000).unwrap();
        assert_eq!(vec![(0x1000, 0x2000, 10_240)], e.copies);
        assert_eq!(0x1000, input(&e));
    }

    /// The copy error propagates unchanged and `input` keeps reading the
    /// current sequence arena's row (`cuda_prompt_hold.zig:3`, `:6`).
    #[test]
    fn prompt_hold_save_propagates_copy_failure_and_input_follows_the_sequence_arena() {
        let mut e = Arena {
            hidden: 16,
            prompt_hidden: 0x3000,
            copies: Vec::new(),
            fail: true,
        };
        assert_eq!(Err(CopyError::CopyFailed), save(&mut e, 0x4000));
        assert!(e.copies.is_empty());
        assert_eq!(0x3000, input(&e));

        e.fail = false;
        e.prompt_hidden = 0x5000; // another admission pass selects a different arena
        assert_eq!(0x5000, input(&e));
        save(&mut e, 0x6000).unwrap();
        assert_eq!(vec![(0x5000, 0x6000, 32)], e.copies);
    }

    /// Saving does not move the arena's row address, so the first draft's
    /// `input` reads the same address `save` wrote (`cuda_prompt_hold.zig:4-6`).
    #[test]
    fn prompt_hold_input_returns_the_saved_arena_row_address() {
        let mut e = Arena {
            hidden: 2_048,
            prompt_hidden: 0x7000,
            copies: Vec::new(),
            fail: false,
        };
        let before = input(&e);
        save(&mut e, 0x8000).unwrap();
        assert_eq!(before, input(&e));
        assert_eq!(vec![(0x7000, 0x8000, 4_096)], e.copies);
    }
}
