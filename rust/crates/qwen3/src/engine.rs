//! One Qwen3 dense model on one HIP device for prompt-only heads: the
//! host-testable batch gate. The HIP `Engine` (device buffers, uploads and the
//! batched prompt pass) is not ported here.
//!
//! Port of `zig/src/families/qwen3/engine.zig` (160 lines).

/// Inputs one pass pools at most (the embedding lane's default batch).
/// Upstream: `engine.zig:10  pub const max_inputs`.
pub const MAX_INPUTS: usize = 128;
/// The least window the budget may shrink a load to.
/// Upstream: `engine.zig:12  pub const least_window`.
pub const LEAST_WINDOW: usize = 2048;

/// Refusal from [`check_batch`]. Upstream: `engine.zig:15  error{InvalidBatch}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidBatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidBatch")
    }
}
impl std::error::Error for Error {}

/// A pass's arguments before any upload: tokens = trunk ++ branches, each
/// branch past the trunk and ending at `ends`.
/// Upstream: `engine.zig:15  pub fn checkBatch`.
///
/// # Errors
/// [`Error::InvalidBatch`] when any bound is violated.
pub fn check_batch(
    tokens: &[u32],
    trunk: u32,
    ends: &[u32],
    out_len: usize,
    window: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), Error> {
    let last = *ends.last().ok_or(Error::InvalidBatch)?;
    if tokens.is_empty()
        || tokens.len() > window
        || ends.is_empty()
        || ends.len() > MAX_INPUTS
        || ends[0] <= trunk
        || last as usize != tokens.len()
        || out_len != ends.len() * hidden
    {
        return Err(Error::InvalidBatch);
    }
    for &t in tokens {
        if t as usize >= vocab {
            return Err(Error::InvalidBatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `engine.zig:136` — a pass's arguments are checked before any
    /// upload: the trunk, the ends, the window, the vocabulary and the rows.
    #[test]
    fn a_passs_arguments_are_checked_before_any_upload() {
        let tokens = [1u32, 2, 3, 4];
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 8, 10, 3), Ok(()));
        assert_eq!(check_batch(&tokens, 1, &[2, 4], 6, 4, 10, 3), Ok(()));
        let bad = Err(Error::InvalidBatch);
        assert_eq!(check_batch(&tokens, 2, &[2, 4], 6, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 3, &[2, 4], 6, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[], 0, 8, 10, 3), bad);
        assert_eq!(check_batch(&[], 0, &[0], 3, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[2, 3], 6, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 5, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 3, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 8, 4, 3), bad);
        let mut many = [0u32; MAX_INPUTS + 1];
        for (e, i) in many.iter_mut().zip(1..) {
            *e = i as u32;
        }
        let ids = [0u32; MAX_INPUTS + 1];
        assert_eq!(
            check_batch(
                &ids[..MAX_INPUTS],
                0,
                &many[..MAX_INPUTS],
                MAX_INPUTS,
                1024,
                10,
                1
            ),
            Ok(())
        );
        assert_eq!(
            check_batch(&ids, 0, &many, MAX_INPUTS + 1, 1024, 10, 1),
            bad
        );
        assert_eq!(MAX_INPUTS, 128);
        assert_eq!(LEAST_WINDOW, 2048);
    }
}
