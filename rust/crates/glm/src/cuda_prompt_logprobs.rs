//! `prompt_logprobs` at TP: a chunk's rows through each rank's head columns,
//! made whole (`Sampler.gather`) for rank 0.
//!
//! Port of the host constants, row/buffer arithmetic, `Want`/`Reader` seam
//! and both inline walks of `zig/src/families/glm/cuda_prompt_logprobs.zig`
//! (130 lines). The device `Buffers`/`Output`, the `run` head-pass loop and
//! `prepare`/`buffers`/`projectionSet` engine glue stay CUDA gaps. Labelled
//! adaptation: `Reader` is a safe trait over borrowed `words`/`picks` instead
//! of Zig's `ctx`/`call` function-pointer pair (no production `unsafe`).

/// The words the kernel writes for one row (`lanes.logprob.words`).
///
/// Upstream: `cuda_prompt_logprobs.zig:13  pub const row_words`.
pub const ROW_WORDS: usize = tensorfold_lanes::row_words;

/// Rows a head pass takes with buffers of its own (the head's columns read
/// once for all); else a verify window's.
///
/// Upstream: `cuda_prompt_logprobs.zig:16  pub const batch_rows`.
pub const BATCH_ROWS: usize = 128;

/// The host-mapped words of a pass's rows, then their picks
/// (`Engine.prompt_out`).
///
/// Upstream: `cuda_prompt_logprobs.zig:49  pub const out_bytes`.
pub const OUT_BYTES: usize = BATCH_ROWS * (ROW_WORDS + 1) * 4;

// Upstream `cuda_prompt_logprobs.zig:115`: batch_rows >= fw.window_rows.
const _: () = assert!(BATCH_ROWS >= crate::cuda_pages::WINDOW_ROWS);

/// Why `run` refused.
///
/// Upstream: `cuda_prompt_logprobs.zig:72  return error.SharesOneRankEach`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SharesOneRankEach,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::SharesOneRankEach => "SharesOneRankEach",
        })
    }
}

impl std::error::Error for Error {}

/// Rank 0's reader of a pass's words: `words` (rows of [`ROW_WORDS`]) for
/// `picks`, the prompt tokens the rows score, in prompt order.
///
/// Upstream: `cuda_prompt_logprobs.zig:25  pub const Reader` (the safe trait
/// adaptation of its `ctx`/`call` pair).
pub trait Reader {
    /// Consume one head pass's words and picks.
    ///
    /// # Errors
    /// Any refusal the reader raises.
    fn read(
        &mut self,
        words: &[u32],
        picks: &[u32],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;
}

/// A prompt pass with `prompt_logprobs`: every rank runs the head on its
/// rows; rank 0 has the reader of their words.
///
/// Upstream: `cuda_prompt_logprobs.zig:19  pub const Want`.
#[derive(Default)]
pub struct Want<'a> {
    pub k: u8,
    pub reader: Option<&'a mut dyn Reader>,
}

/// The head's columns at TP=2 and TP=3 take no K slices: a pass of any rows
/// needs no partial sums.
///
/// Mirrors `cuda_prompt_logprobs.zig:119` test "the head's columns at TP=2 and
/// TP=3 take no K slices: a pass of any rows needs no partial sums".
#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::cuda_b16::split_k;
    use crate::cuda_shard::Share;

    /// Mirrors `cuda_prompt_logprobs.zig:119` test.
    #[test]
    fn head_columns_at_tp2_and_tp3_take_no_k_slices() {
        let c = Config::default();
        for world in [2usize, 3] {
            for rank in 0..world {
                let s = Share::of(&c, rank, world).unwrap();
                assert_eq!(1, split_k(s.vocab.len(), c.hidden as usize));
            }
        }
    }

    /// Port-added: the host constants and the `Want` default (upstream has no
    /// walk for `batch_rows`/`out_bytes` beyond the comptime assertion).
    #[test]
    fn host_words_and_out_bytes_are_the_128_row_head_pass() {
        assert_eq!(43, ROW_WORDS);
        assert_eq!(128, BATCH_ROWS);
        assert_eq!(128 * (43 + 1) * 4, OUT_BYTES);
        assert_eq!(22_528, OUT_BYTES);
        let want = Want::default();
        assert_eq!(0, want.k);
        assert!(want.reader.is_none());
    }
}
