//! Qwen3 embedding batches on the dense Metal forward: the host gate that
//! refuses bad bounds before any Metal work.
//!
//! Port of `zig/src/families/qwen3/metal/engine.zig` host subset (`max_inputs`
//! `:9`, `least_window` `:10`, `checkBatch` `:11`, inline walk `:82`). The
//! Metal `Engine` (device buffers, weights uploads, pipelines, `size`/`run`)
//! needs Metal and is not part of this slice.

/// Inputs one pass pools at most.
///
/// Upstream: `metal/engine.zig:9  pub const max_inputs`.
pub const MAX_INPUTS: usize = 128;
/// The least window for the embedding engine.
///
/// Upstream: `metal/engine.zig:10  pub const least_window`.
pub const LEAST_WINDOW: usize = 2048;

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

/// Refuses an embedding batch before Metal touches the inputs: no trunk, 1 to
/// 128 strictly increasing ends, the last ending at `tokens.len`, one `hidden`
/// row per input in `out`, tokens within `vocab`, and at most `window` tokens.
///
/// Upstream: `metal/engine.zig:11  pub fn checkBatch`.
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
    if trunk != 0
        || tokens.is_empty()
        || tokens.len() > window
        || ends.is_empty()
        || ends.len() > MAX_INPUTS
        || last as usize != tokens.len()
        || out_len != ends.len() * hidden
    {
        return Err(Error::InvalidBatch);
    }
    let mut begin: u32 = 0;
    for &end in ends {
        if end <= begin {
            return Err(Error::InvalidBatch);
        }
        begin = end;
    }
    for &id in tokens {
        if id as usize >= vocab {
            return Err(Error::InvalidBatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `metal/engine.zig:82  test "embedding batches refuse bad bounds before any Metal work"`.
    #[test]
    fn embedding_batches_refuse_bad_bounds_before_any_metal_work() {
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 3], 8, 3, 4, 4), Ok(()));
        let bad = Err(Error::InvalidBatch);
        assert_eq!(check_batch(&[1, 2, 3], 1, &[1, 3], 8, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[2, 2, 3], 12, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 4, 3], 0, &[1, 3], 8, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 3], 8, 2, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 2], 8, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 3], 7, 3, 4, 4), bad);
        assert_eq!(check_batch(&[], 0, &[], 0, 3, 4, 4), bad);
    }

    /// Port-added: the constants and the 128-input ceiling.
    #[test]
    fn port_added_constants_and_input_cap() {
        assert_eq!(MAX_INPUTS, 128);
        assert_eq!(LEAST_WINDOW, 2048);
        let ends: Vec<u32> = (1..=MAX_INPUTS as u32 + 1).collect();
        let tokens = vec![0u32; MAX_INPUTS + 1];
        assert_eq!(
            check_batch(
                &tokens[..MAX_INPUTS],
                0,
                &ends[..MAX_INPUTS],
                MAX_INPUTS,
                1024,
                4,
                1
            ),
            Ok(())
        );
        assert_eq!(
            check_batch(&tokens, 0, &ends, MAX_INPUTS + 1, 1024, 4, 1),
            bad()
        );
    }

    fn bad() -> Result<(), Error> {
        Err(Error::InvalidBatch)
    }
}
