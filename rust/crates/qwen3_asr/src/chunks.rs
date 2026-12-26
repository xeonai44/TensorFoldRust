//! The tower's chunk and window plan: 100-frame chunks through the convolutions,
//! then attention over whole windows.
//!
//! Port of `zig/src/families/qwen3_asr/chunks.zig` (95 lines).

use crate::config::{Audio, HOP};

/// Mel frames of `samples` 16 kHz samples: the STFT's centered frames less the last.
/// Upstream: `chunks.zig:6  pub fn frames`.
#[must_use]
pub fn frames(samples: usize) -> usize {
    samples / HOP
}

fn floor_half(x: i64) -> i64 {
    (x - 1).div_euclid(2) + 1
}

/// Rows the convolutions leave of `len` frames: three stride-2 steps of the
/// remainder, 13 a whole chunk.
/// Upstream: `chunks.zig:15  pub fn rows`.
#[must_use]
pub fn rows(len: usize) -> usize {
    let rem = (len % 100) as i64;
    let tail = floor_half(floor_half(floor_half(rem)));
    tail as usize + (len / 100) * 13
}

/// Windows of n_window_infer frames (vLLM's and flash-attention-2's, what
/// tf-qwen3-asr runs) or SDPA's every row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Windows,
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyClip,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EmptyClip")
    }
}

impl std::error::Error for Error {}

/// A clip's plan: its chunks' frames and rows, and the attention windows over the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub frames: usize,
    pub chunks: usize,
    /// The last chunk's frames (a full chunk when frames divide).
    pub last_frames: usize,
    /// The longest chunk's frames, every chunk padded to it: a lone short chunk
    /// is convolved as is.
    pub chunk_frames: usize,
    pub rows: usize,
    /// Rows of the longest chunk: a row's position inside its chunk runs to this.
    pub chunk_rows: usize,
    /// Rows an attention window spans.
    pub window_rows: usize,
}

impl Plan {
    /// Upstream: `chunks.zig:34  pub fn init`.
    ///
    /// # Errors
    /// [`Error::EmptyClip`] when `n == 0`.
    pub fn init(a: Audio, n: usize) -> Result<Plan, Error> {
        if n == 0 {
            return Err(Error::EmptyClip);
        }
        let cf = a.chunk_frames();
        let chunks = n.div_ceil(cf);
        let last = if n % cf == 0 { cf } else { n % cf };
        let longest = if chunks > 1 { cf } else { last };
        Ok(Plan {
            frames: n,
            chunks,
            last_frames: last,
            chunk_frames: longest,
            rows: rows(n),
            chunk_rows: rows(longest),
            window_rows: rows(longest) * (a.window_infer / cf),
        })
    }

    /// The plan with its attention as given: `Global` is one window over every row.
    /// Upstream: `chunks.zig:44  pub fn attending`.
    #[must_use]
    pub fn attending(self, how: Attention) -> Plan {
        let mut g = self;
        if how == Attention::Global {
            g.window_rows = self.rows;
        }
        g
    }

    /// Rows chunk `i` leaves.
    /// Upstream: `chunks.zig:51  pub fn rowsOf`.
    #[must_use]
    pub fn rows_of(self, i: usize) -> usize {
        rows(if i + 1 == self.chunks {
            self.last_frames
        } else {
            100
        })
    }

    /// Upstream: `chunks.zig:55  pub fn windows`.
    #[must_use]
    pub fn windows(self) -> usize {
        self.rows.div_ceil(self.window_rows)
    }

    /// Window `w`'s first row and its rows.
    /// Upstream: `chunks.zig:60  pub fn window`.
    #[must_use]
    pub fn window(self, w: usize) -> (usize, usize) {
        let start = w * self.window_rows;
        (
            start,
            self.window_rows.min(self.rows - start),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio() -> Audio {
        Audio {
            d: 896,
            layers: 18,
            heads: 14,
            ffn: 3584,
            mels: 128,
            conv: 480,
            out: 1024,
            window: 50,
            window_infer: 800,
            positions: 1500,
            conv_chunks: 500,
        }
    }

    /// Mirrors chunks.zig:66 "rows: three halvings of a chunk's remainder, rounding
    /// up, plus 13 a whole chunk of 100 frames".
    #[test]
    fn rows_three_halvings_of_a_chunks_remainder_plus_thirteen() {
        // values printed by qwen-asr 0.0.6's formula for these frame counts
        let cases = [
            (1usize, 1usize),
            (7, 1),
            (8, 1),
            (9, 2),
            (99, 13),
            (100, 13),
            (101, 14),
            (481, 63),
            (585, 76),
            (2940, 382),
            (3000, 390),
        ];
        for (n, want) in cases {
            assert_eq!(rows(n), want);
        }
    }

    /// Mirrors chunks.zig:72 "plan: chunks, the short last chunk, windows of eight chunks".
    #[test]
    fn plan_chunks_short_last_chunk_and_windows_of_eight_chunks() {
        let a = audio();
        let p = Plan::init(a, 2940).unwrap();
        assert_eq!(p.chunks, 30);
        assert_eq!(p.last_frames, 40);
        assert_eq!(p.rows, 382);
        assert_eq!(p.window_rows, 104);
        assert_eq!(p.windows(), 4);
        assert_eq!(p.window(3).1, 70);
        let mut sum = 0usize;
        for i in 0..p.chunks {
            sum += p.rows_of(i);
        }
        assert_eq!(sum, p.rows);
        assert_eq!(p.chunk_frames, 100);
        let short = Plan::init(a, 60).unwrap();
        // a lone short chunk is not padded
        assert_eq!(short.chunk_frames, 60);
        assert_eq!(short.chunk_rows, 8);
        assert_eq!(short.window_rows, 64);
        assert_eq!(short.windows(), 1);
        assert_eq!(Plan::init(a, 0), Err(Error::EmptyClip));
        let g = p.attending(Attention::Global);
        assert_eq!(g.windows(), 1);
        assert_eq!(g.window(0).1, p.rows);
        assert_eq!(p.attending(Attention::Windows).window_rows, p.window_rows);
    }
}
