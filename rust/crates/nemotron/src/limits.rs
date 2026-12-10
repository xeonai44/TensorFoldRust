//! Nemotron Metal's position allocation and prefill boundary, without
//! device dependencies.
//!
//! Port of `zig/src/families/nemotron/limits.zig` (16 lines).

/// The window words a round reserves (limits.zig:2).
pub const MAX_WINDOW: usize = 16;

/// The lanes a round reserves (limits.zig:3).
pub const MAX_LANES: usize = 64;

/// The window a round takes when the model declares none (limits.zig:4).
pub const FALLBACK: usize = 1 << 18;

/// The positions a round allocates: its window (or the fallback), the lanes
/// and one more (limits.zig:6 positions).
pub fn positions(window: usize) -> usize {
    (if window > 0 { window } else { FALLBACK }) + MAX_LANES + 1
}

/// The positions reported to the engine: the window, or the allocation less
/// the reserved words (limits.zig:10 reported).
pub fn reported(window: usize, allocated: usize) -> u32 {
    (if window > 0 {
        window
    } else {
        allocated - MAX_WINDOW
    }) as u32
}

/// Why a prompt does not fit (limits.zig:14 check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PromptTooLong,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PromptTooLong")
    }
}

impl std::error::Error for Error {}

/// The prompt (and reply) inside the allocation, with the window's room.
///
/// # Errors
/// [`Error::PromptTooLong`] for an empty prompt or one past the allocation.
pub fn check(prompt: usize, reply: usize, allocated: usize) -> Result<(), Error> {
    if prompt == 0 || prompt + reply + MAX_WINDOW > allocated {
        return Err(Error::PromptTooLong);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_reserves_its_window_lanes_and_one() {
        assert_eq!(positions(0), FALLBACK + MAX_LANES + 1);
        assert_eq!(positions(8), 8 + MAX_LANES + 1);
    }

    #[test]
    fn the_reported_positions_are_the_window_or_the_allocation_less_the_words() {
        assert_eq!(reported(8, 1000), 8);
        assert_eq!(reported(0, 1000), 1000 - MAX_WINDOW as u32);
    }

    #[test]
    fn the_prompt_and_reply_must_fit_the_allocation() {
        assert_eq!(check(10, 5, 100), Ok(()));
        assert_eq!(check(0, 5, 100), Err(Error::PromptTooLong));
        assert_eq!(check(90, 0, 100), Err(Error::PromptTooLong));
        // the window's room is required
        assert_eq!(check(84, 0, 100), Ok(()));
        assert_eq!(check(85, 0, 100), Err(Error::PromptTooLong));
        assert_eq!(check(80, 4, 100), Ok(()));
        assert_eq!(check(80, 5, 100), Err(Error::PromptTooLong));
    }
}
