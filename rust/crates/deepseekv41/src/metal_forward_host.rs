//! Host geometry of the DeepSeek V4.1 Metal decode forward: command-buffer
//! cuts and the Engram call shape.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/forward.zig`
//! (`buffers`, `first_layers`, `chunkEnd`, `engramCall`) and its two host
//! tests. Metal command buffers, encoders and launches stay device-bound.

use crate::config::Config;

/// Command buffers a round of `run` is cut into (`forward.zig:229  pub const buffers`).
pub const BUFFERS: usize = 5;
/// Layers in a round's first command buffer (`forward.zig:231  pub const first_layers`).
pub const FIRST_LAYERS: usize = 1;
/// Engram head dimension (`engram.zig:7  pub const head`).
pub const ENGRAM_HEAD: u32 = 256;
/// Engram hc width (`engram.zig:8  pub const hc`).
pub const ENGRAM_HC: u32 = 4;

/// The end of the command buffer starting at layer `lo` of `n`: `FIRST_LAYERS`,
/// then the rest in even parts (`forward.zig:237  pub fn chunkEnd`).
#[must_use]
pub fn chunk_end(lo: usize, n: usize) -> usize {
    if lo == 0 {
        return FIRST_LAYERS.min(n);
    }
    let per = (n - FIRST_LAYERS + BUFFERS - 2) / (BUFFERS - 1);
    (lo + per.max(1)).min(n)
}

/// The Engram call of a launch's rows: hash columns of 256 values in, a key
/// per stream and one value out (`forward.zig:29  pub fn engramCall`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Call {
    pub rows: u32,
    pub cols: u32,
    /// wkv outputs: `(hc + 1) * dim`
    pub n: u32,
    pub dim: u32,
    pub eps: f32,
}

impl Default for Call {
    fn default() -> Call {
        Call {
            rows: 0,
            cols: 0,
            n: 0,
            dim: 0,
            eps: 1e-6,
        }
    }
}

/// Upstream: `forward.zig:29  pub fn engramCall`.
#[must_use]
pub fn engram_call(c: &Config, rows: u32) -> Call {
    Call {
        rows,
        cols: c.hash_cols(),
        n: (c.hc_mult + 1) * c.hidden,
        dim: c.hidden,
        eps: c.eps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `forward.zig:339` test "a round's command buffers: one layer, then four even parts of the rest".
    #[test]
    fn metal_forward_chunk_end_one_layer_then_four_even_parts() {
        let mut lo: usize = 0;
        let mut ends = [0usize; 8];
        let mut n: usize = 0;
        while lo < 43 {
            lo = chunk_end(lo, 43);
            ends[n] = lo;
            n += 1;
        }
        assert_eq!([1, 12, 23, 34, 43], ends[..n]);
        assert_eq!(1, chunk_end(0, 1));
    }

    /// Mirrors `forward.zig:351` test "an Engram call of the release: 24 hash columns, a key per stream and the value".
    #[test]
    fn metal_forward_engram_call_of_release() {
        let c = Config::default();
        let call = engram_call(&c, 3);
        assert_eq!(24, call.cols);
        assert_eq!(25600, call.n);
        assert_eq!(ENGRAM_HEAD, 256);
        assert_eq!(ENGRAM_HC, 4);
    }
}
