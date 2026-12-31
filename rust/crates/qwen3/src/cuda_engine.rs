//! Host admission and scratch sizing for the Qwen3 dense CUDA engine: the
//! pass's argument gate before any upload, and the block the count reports.
//!
//! Port of the host parts of `zig/src/families/qwen3/cuda/engine.zig`
//! (`max_inputs` `:10`, `least_window` `:12`, `checkBatch` `:15`,
//! `Engine.scratchBytes` `:106`; inline walks `:35`, `:155`). The CUDA
//! `Engine` (driver, context, stream, weights upload, scratch allocation and
//! the prompt pass) needs a CUDA driver and is not part of this slice.
//!
//! Labelled adaptations: `scratch_bytes` is the free function over the spec
//! where upstream reads `e.m.spec`; section arithmetic keeps upstream's plain
//! `usize` arithmetic.

use crate::config::Spec;
use crate::cuda_lm::Scratch;

/// Inputs one pass pools at most (the embedding lane's default batch).
///
/// Upstream: `cuda/engine.zig:10  pub const max_inputs`.
pub const MAX_INPUTS: usize = 128;
/// The least window the budget may shrink a load to.
///
/// Upstream: `cuda/engine.zig:12  pub const least_window`.
pub const LEAST_WINDOW: usize = 2048;

/// Refusal from [`check_batch`].
///
/// Upstream: `cuda/engine.zig:15  error{InvalidBatch}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidBatch,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidBatch => "InvalidBatch",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A pass's arguments before any upload: the trunk's tokens, then inputs
/// ending at strictly rising `ends` past it.
///
/// Upstream: `cuda/engine.zig:15  pub fn checkBatch`.
///
/// # Errors
/// [`Error::InvalidBatch`] when any bound is violated: empty or over-window
/// tokens, no or too many ends, an end that does not rise past the previous
/// one (the trunk for the first), a last end that is not the token count,
/// rows that do not fit `out_len`, or a token outside the vocabulary.
pub fn check_batch(
    tokens: &[u32],
    trunk: u32,
    ends: &[u32],
    out_len: usize,
    window: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), Error> {
    let Some(&last) = ends.last() else {
        return Err(Error::InvalidBatch);
    };
    if tokens.is_empty()
        || tokens.len() > window
        || ends.len() > MAX_INPUTS
        || last as usize != tokens.len()
        || out_len != ends.len() * hidden
    {
        return Err(Error::InvalidBatch);
    }
    let mut begin = trunk;
    for &x in ends {
        if x <= begin {
            return Err(Error::InvalidBatch);
        }
        begin = x;
    }
    for &t in tokens {
        if t as usize >= vocab {
            return Err(Error::InvalidBatch);
        }
    }
    Ok(())
}

/// Device bytes `size(window)` will hold beside the weights: the pass's
/// scratch block pooling [`MAX_INPUTS`] rows.
///
/// Upstream: `cuda/engine.zig:106  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(spec: &Spec, window: usize) -> usize {
    Scratch::of(spec, window, MAX_INPUTS).total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/engine.zig:35` — a pass's arguments are checked before
    /// any upload: the trunk, the ends, the window, the vocabulary and the
    /// rows.
    #[test]
    fn a_passs_arguments_are_checked_before_any_upload() {
        let tokens = [1u32, 2, 3, 4];
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 8, 10, 3), Ok(()));
        assert_eq!(check_batch(&tokens, 1, &[2, 4], 6, 4, 10, 3), Ok(()));
        let bad = Err(Error::InvalidBatch);
        // the first input is empty
        assert_eq!(check_batch(&tokens, 2, &[2, 4], 6, 8, 10, 3), bad);
        // the trunk passes it
        assert_eq!(check_batch(&tokens, 3, &[2, 4], 6, 8, 10, 3), bad);
        // ends that fall
        assert_eq!(check_batch(&tokens, 0, &[3, 2, 4], 9, 8, 10, 3), bad);
        // an empty input between
        assert_eq!(check_batch(&tokens, 0, &[2, 2, 4], 9, 8, 10, 3), bad);
        assert_eq!(check_batch(&tokens, 0, &[], 0, 8, 10, 3), bad);
        assert_eq!(check_batch(&[], 0, &[0], 3, 8, 10, 3), bad);
        // the last end is not the count
        assert_eq!(check_batch(&tokens, 0, &[2, 3], 6, 8, 10, 3), bad);
        // the rows do not fit `out`
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 5, 8, 10, 3), bad);
        // past the window
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 3, 10, 3), bad);
        // a token outside the vocabulary
        assert_eq!(check_batch(&tokens, 0, &[2, 4], 6, 8, 4, 3), bad);
        let many: Vec<u32> = (1..=(MAX_INPUTS + 1) as u32).collect();
        let ids = vec![1u32; MAX_INPUTS + 1];
        // more inputs than the rows hold
        assert_eq!(
            check_batch(&ids, 0, &many, many.len() * 3, many.len(), 10, 3),
            bad
        );
        assert_eq!(MAX_INPUTS, 128);
        assert_eq!(LEAST_WINDOW, 2048);
    }

    /// Mirrors `cuda/engine.zig:155` — the scratch the count reports is the
    /// block size, and its sections never share a unit.
    #[test]
    fn the_scratch_the_count_reports_is_the_block_size_and_its_sections_never_share_a_unit() {
        let spec = Spec {
            layers: 1,
            hidden: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 128,
            inter: 256,
            vocab: 32,
            eps: 1e-6,
            theta: 1e6,
            max_positions: 4096,
            tied: false,
        };
        let sc = Scratch::of(&spec, 2048, 4);
        assert_eq!(
            scratch_bytes(&spec, 2048),
            Scratch::of(&spec, 2048, MAX_INPUTS).total
        );
        assert!(scratch_bytes(&spec, 2048) > sc.total);
        assert!(sc.total >= sc.rows + 2 * 4 * spec.hidden);
        assert!(
            sc.po < sc.pm
                && sc.pm < sc.pl
                && sc.pl < sc.xs
                && sc.xs < sc.rows
                && sc.rows < sc.total
        );
        assert_eq!(sc.ids % 256, 0);
        // two windows: the sections only grow
        let wide = Scratch::of(&spec, 4096, 4);
        assert!(wide.total > sc.total && wide.x > sc.x && wide.po > sc.po);
    }
}
