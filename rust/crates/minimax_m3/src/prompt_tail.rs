//! MiniMax-M3's facts for core's prompt tail on CUDA: the prompt rows its
//! last layer runs past its cache writes.
//!
//! Port of `zig/src/families/minimax_m3/cuda_prompt_tail.zig` (58 lines) and
//! its two inline tests. Only the host planning half is ported; the CUDA
//! caller stays device-bound.

use tensorfold_core::prompt_tail::{self, Facts};

/// The tail starts on a 64-row boundary of its chunk, so its rows keep the
/// tiles they have in the whole chunk.
///
/// Upstream: `cuda_prompt_tail.zig:5  pub const align_rows`.
pub const ALIGN_ROWS: usize = 64;

/// What reads a chunk's last layer, as the engine knows it on every rank
/// alike.
///
/// Upstream: `cuda_prompt_tail.zig:8  pub const Chunk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// The chunk's rows.
    pub rows: usize,
    /// Its first row's position in the prompt.
    pub start: usize,
    /// The prompt's tokens.
    pub len: usize,
    /// DSpark's reach (its window and a window's rows): it absorbs the
    /// prompt's last rows' layer-59 taps; null: none.
    pub draft: Option<usize>,
    /// A reference check's per-layer dumps read every row.
    pub watched: bool,
}

/// The last layer's first row: rows before it stop at their cache writes.
/// Null runs every row; `rows` runs none.
///
/// Upstream: `cuda_prompt_tail.zig:22  pub fn first`.
#[must_use]
pub fn first(c: Chunk) -> Option<usize> {
    if c.watched || c.rows == 0 {
        return None;
    }
    let last = c.start + c.rows == c.len;
    // the prompt's last chunk keeps its last row (the first token's logits);
    // an earlier chunk's head is unread
    let mut from = if !last {
        c.rows
    } else {
        (prompt_tail::start(Facts::new(c.rows, 1))? / ALIGN_ROWS) * ALIGN_ROWS
    };
    if let Some(reach) = c.draft {
        // DSpark's absorb reads the taps of the rows from here: they run the
        // layer too
        let read = c.start.max(c.len.saturating_sub(reach));
        if read < c.start + c.rows {
            from = from.min(((read - c.start) / ALIGN_ROWS) * ALIGN_ROWS);
        }
    }
    if from == 0 { None } else { Some(from) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(rows: usize, start: usize, len: usize) -> Chunk {
        Chunk {
            rows,
            start,
            len,
            draft: None,
            watched: false,
        }
    }

    /// Mirrors `cuda_prompt_tail.zig:35`: an earlier chunk runs no row past
    /// its caches, the last keeps a 64-aligned tile.
    #[test]
    fn an_earlier_chunk_runs_no_row_past_its_caches_the_last_keeps_a_64_aligned_tile() {
        // a 5,000-token prompt in 2,048-row chunks: 0, 2048 and the last 904
        // rows from 4096
        assert_eq!(Some(2048), first(chunk(2048, 0, 5000)));
        assert_eq!(Some(2048), first(chunk(2048, 2048, 5000)));
        // the last: 904 - 128 = 776, down to 768, so rows 768..904 (136 rows,
        // the last among them) run the layer
        assert_eq!(Some(768), first(chunk(904, 4096, 5000)));
        assert_eq!(Some(1920), first(chunk(2048, 2048, 4096)));
        // a last chunk of one tile or less runs every row, as does a watched
        // forward
        assert_eq!(None, first(chunk(128, 0, 128)));
        assert_eq!(None, first(chunk(100, 2048, 2148)));
        assert_eq!(
            None,
            first(Chunk {
                watched: true,
                ..chunk(2048, 0, 5000)
            })
        );
        assert_eq!(Some(64), first(chunk(192, 0, 192))); // 192 - 128 = 64
        assert_eq!(None, first(chunk(191, 0, 191))); // 63 rounds down to 0
    }

    /// Mirrors `cuda_prompt_tail.zig:47`: with DSpark, the rows its absorb
    /// reads run the last layer in every chunk.
    #[test]
    fn with_dspark_the_rows_its_absorb_reads_run_the_last_layer_in_every_chunk() {
        let reach = 4096 + 16; // a 4,096-key window and a 16-row window past it
        let with = |rows: usize, start: usize, len: usize| Chunk {
            draft: Some(reach),
            ..chunk(rows, start, len)
        };
        // a 10,000-token prompt: the drafter reads rows from 10,000 - 4,112 =
        // 5,888
        assert_eq!(Some(2048), first(with(2048, 2048, 10000))); // none read
        assert_eq!(Some(1792), first(with(2048, 4096, 10000))); // 5,888, aligned
        assert_eq!(Some(1728), first(with(2048, 4096, 9950))); // 5,838 -> 1,742 -> 1,728
        assert_eq!(None, first(with(2048, 6144, 10000))); // all read
        assert_eq!(None, first(with(1808, 8192, 10000)));
        // a short prompt: the drafter reads it whole, so no chunk skips a row
        assert_eq!(None, first(with(2048, 0, 3000)));
        assert_eq!(None, first(with(952, 2048, 3000)));
    }
}
