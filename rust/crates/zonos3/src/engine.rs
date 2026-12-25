//! ZONOS3 Mini's backbone: options and the state/workspace device bytes its
//! allocation sequence counts, without a device.
//!
//! Port of `zig/src/families/zonos3/cuda/engine.zig`'s `Options` and
//! `stateBytes` (the GPU engine and weights are a device gap).

use crate::config::{
    ATTN_INNER, CONDITIONS, DIM, EXPERTS, FFN_HIDDEN, FRAME_WIDTH, GDN_CONV, GDN_HEADS, GDN_DIM,
    GDN_INNER, HEAD_ROWS, KV_WIDTH, LAYERS, MAX_SEQLEN, MOE_HIDDEN, MOE_LATENT, SOURCES, TOP_K,
    uses_gdn,
};

/// The backbone's options.
///
/// Upstream: `cuda/engine.zig:15  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub device: u32,
    /// positions (prompt rows + frames), at most the model's 32768
    pub max_ctx: usize,
    /// rows a pass
    pub max_rows: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            device: 0,
            max_ctx: 4096,
            max_rows: 64,
        }
    }
}

/// Why the backbone's options are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadContext,
    BadPrefillRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadContext => "BadContext",
            Error::BadPrefillRows => "BadPrefillRows",
        })
    }
}

impl std::error::Error for Error {}

impl Options {
    /// Upstream: `cuda/engine.zig:24  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::BadContext`] or [`Error::BadPrefillRows`].
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_ctx < 2 || self.max_ctx > MAX_SEQLEN {
            return Err(Error::BadContext);
        }
        if self.max_rows == 0 || self.max_rows > 1024 {
            return Err(Error::BadPrefillRows);
        }
        Ok(())
    }

    /// Device bytes of the state and workspaces `o` allocates: the allocation code itself, counting.
    ///
    /// Upstream: `cuda/engine.zig:145  pub fn stateBytes`.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        let alloc = |bytes: usize| bytes.max(256);
        let rows = self.max_rows;
        let kvb = self.max_ctx * KV_WIDTH * 4;
        let conv_b = GDN_CONV * 3 * 4;
        let gs_b = GDN_HEADS * GDN_DIM * GDN_DIM * 4;
        let n_gdn = (0..LAYERS).filter(|&l| uses_gdn(l)).count();
        let mut total = alloc(n_gdn * (conv_b + gs_b));
        for l in 0..LAYERS {
            if !uses_gdn(l) {
                total += alloc(kvb) * 2;
            }
        }
        total += alloc(rows * FRAME_WIDTH * 4);
        total += alloc(SOURCES * rows * DIM * 4);
        total += alloc(rows * DIM * 4) * 3;
        total += alloc(rows * 2 * FFN_HIDDEN * 4);
        total += alloc(rows * GDN_CONV * 4);
        total += alloc(rows * GDN_HEADS * 2 * 4);
        total += alloc(rows * GDN_INNER * 4) * 2;
        total += alloc(rows * ATTN_INNER * 4);
        total += alloc(rows * 2 * KV_WIDTH * 4);
        total += alloc(rows * 16 * 4);
        total += alloc(rows * FFN_HIDDEN * 4);
        total += alloc(rows * EXPERTS * 4);
        total += alloc(rows * TOP_K * 4) * 2;
        total += alloc(rows * MOE_LATENT * 4);
        total += alloc(rows * TOP_K * 2 * MOE_HIDDEN * 4);
        total += alloc(rows * TOP_K * MOE_HIDDEN * 4);
        total += alloc(rows * TOP_K * MOE_LATENT * 4);
        total += alloc(rows * MOE_LATENT * 4);
        total += alloc(rows * HEAD_ROWS * 4);
        total += alloc(DIM * 4);
        let _ = CONDITIONS;
        total
    }
}
