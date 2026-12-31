//! Qwen3's dense Metal geometry, read through the shared Qwen3 config
//! admission.
//!
//! Port of the host half of `zig/src/families/qwen3/metal/config.zig` (`dense`
//! `:14`; inline walk `:25`). The Metal `Engine` and checkpoint loader need a
//! device and are not part of this slice.
//!
//! Labelled adaptation: upstream returns `llama.Config`; this host slice keeps
//! its own `Dense` record with the same forward geometry fields and
//! `query_width()` because the llama crate's `Config` also carries admission
//! policy fields this family does not set.

use crate::config::Spec;

/// Llama's geometry ceiling (`llama/config.zig` `max_layers`).
pub const MAX_LAYERS: usize = 128;
/// Llama's query-heads-per-key-head ceiling (`llama/config.zig` `max_group`).
pub const MAX_GROUP: usize = 32;
/// The dense Metal forward's head width.
pub const HEAD_DIM: usize = 128;

/// Refusal from [`dense`].
///
/// Upstream: `metal/config.zig:15  error.UnsupportedQwen3MetalGeometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQwen3MetalGeometry,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedQwen3MetalGeometry => "UnsupportedQwen3MetalGeometry",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The dense 128-wide GQA/SwiGLU forward's geometry.
///
/// Upstream: `metal/config.zig:15  llama.Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dense {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub context: usize,
}

impl Dense {
    /// Query rows a head pass writes (`llama.Config.queryWidth`).
    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * HEAD_DIM
    }
}

/// The existing 128-wide GQA/SwiGLU forward, with Qwen3's separate Q/K norms.
///
/// Upstream: `metal/config.zig:14  pub fn dense`.
///
/// # Errors
/// [`Error::UnsupportedQwen3MetalGeometry`] when the geometry is outside the
/// dense Metal forward. A zero key-head count or non-whole group is refused
/// the same way (upstream traps dividing by zero; safe guard here).
pub fn dense(s: &Spec) -> Result<Dense, Error> {
    if s.head_dim != HEAD_DIM
        || s.hidden % 256 != 0
        || s.inter % 256 != 0
        || s.layers > MAX_LAYERS
        || s.kv_heads == 0
        || s.heads % s.kv_heads != 0
        || s.heads / s.kv_heads > MAX_GROUP
    {
        return Err(Error::UnsupportedQwen3MetalGeometry);
    }
    Ok(Dense {
        hidden: s.hidden,
        intermediate: s.inter,
        layers: s.layers,
        heads: s.heads,
        kv_heads: s.kv_heads,
        vocab: s.vocab,
        eps: s.eps as f32,
        theta: s.theta,
        context: s.max_positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal/config.zig:21` — Qwen3 embedding sizes include query
    /// widths different from hidden.
    #[test]
    fn qwen3_embedding_sizes_include_query_widths_different_from_hidden() {
        // hidden, inter, layers, q heads, vocab, max positions
        let sizes = [
            (
                1024usize,
                3072usize,
                28usize,
                16usize,
                151669usize,
                32768usize,
            ),
            (2560, 9728, 36, 32, 151665, 40960),
            (4096, 12288, 36, 32, 151665, 40960),
        ];
        for (hidden, inter, layers, heads, vocab, max_positions) in sizes {
            let mut s = Spec {
                hidden,
                inter,
                layers,
                heads,
                kv_heads: 8,
                head_dim: 128,
                vocab,
                eps: 1e-6,
                theta: 1e6,
                max_positions,
                tied: true,
            };
            let c = dense(&s).unwrap();
            assert_eq!(c.query_width(), heads * 128);
            assert_eq!(c.hidden, hidden);
            assert_eq!(c.intermediate, inter);
            assert_eq!(c.layers, layers);
            assert_eq!(c.kv_heads, 8);
            assert_eq!(c.vocab, vocab);
            assert_eq!(c.context, max_positions);
            s.head_dim = 64;
            assert_eq!(dense(&s), Err(Error::UnsupportedQwen3MetalGeometry));
        }
        let mut s = Spec {
            hidden: 4096,
            inter: 12288,
            layers: 36,
            heads: 32,
            kv_heads: 0,
            head_dim: 128,
            vocab: 151665,
            eps: 1e-6,
            theta: 1e6,
            max_positions: 40960,
            tied: true,
        };
        assert_eq!(dense(&s), Err(Error::UnsupportedQwen3MetalGeometry));
        s.kv_heads = 8;
        s.hidden = 4000;
        assert_eq!(dense(&s), Err(Error::UnsupportedQwen3MetalGeometry));
    }
}
