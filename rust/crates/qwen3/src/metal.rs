//! Qwen3 embedding-only Metal host side: the dense geometry admission, the
//! folder read and the embedding batch gate, all before any Metal work.
//!
//! Port of `zig/src/families/qwen3/metal/config.zig` (30 lines) and the host
//! `checkBatch` of `zig/src/families/qwen3/metal/engine.zig` (lines 10-23),
//! with their inline walks. The Metal `Engine` (device, pipelines, scratch,
//! forward and weights) stays excluded.

use std::path::Path;

use crate::config::{self, Spec};

/// Query heads a key head at most (`llama/config.zig:8  max_group`).
pub const MAX_GROUP: usize = 32;
/// Dense layers a checkpoint may have (`llama/config.zig:6  max_layers`).
pub const MAX_LAYERS: usize = 128;
/// The fixed head width the dense Metal forward serves (`llama/config.zig:4  head_dim`).
pub const HEAD_DIM: usize = 128;
/// Inputs one embedding batch pools at most (`metal/engine.zig:8  max_inputs`).
pub const MAX_INPUTS: usize = 128;
/// The least window the budget may shrink a load to (`metal/engine.zig:9  least_window`).
pub const LEAST_WINDOW: usize = 2048;
/// `config.json` read limit (`metal/config.zig:9  .limited(1 << 20)`).
pub const CONFIG_LIMIT: u64 = 1 << 20;

/// The dense Metal forward's admitted geometry, the host half of `llama.Config`.
///
/// Upstream: `metal/config.zig:17  dense(s)` returning `llama.Config`.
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
    /// Query width (`llama/config.zig:119  queryWidth`): `heads * 128`.
    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * HEAD_DIM
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io,
    TooLarge,
    InvalidConfig,
    UnsupportedConfig,
    UnsupportedQwen3MetalGeometry,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Io => "Io",
            Error::TooLarge => "StreamTooLong",
            Error::InvalidConfig => "InvalidConfig",
            Error::UnsupportedConfig => "UnsupportedConfig",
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

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        match e {
            config::Error::InvalidConfig => Error::InvalidConfig,
            config::Error::UnsupportedConfig => Error::UnsupportedConfig,
        }
    }
}

/// The existing 128-wide GQA/SwiGLU forward, with Qwen3's separate Q/K norms.
///
/// Upstream: `metal/config.zig:15  dense`.
///
/// # Errors
/// [`Error::UnsupportedQwen3MetalGeometry`] for any width/head/layer the
/// dense Metal forward does not serve. Safe adaptation: a zero `kv_heads`
/// is refused here (Zig's `s.heads / s.kv_heads` would trap).
pub fn dense(s: &Spec) -> Result<Dense, Error> {
    if s.head_dim != HEAD_DIM
        || s.hidden % 256 != 0
        || s.inter % 256 != 0
        || s.layers > MAX_LAYERS
        || s.kv_heads == 0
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

/// Read `dir/config.json` (at most 1 MiB) through the shared Qwen3 config
/// admission and refuse geometry the dense Metal forward does not serve.
///
/// Upstream: `metal/config.zig:6  read`.
///
/// # Errors
/// [`Error::Io`], [`Error::TooLarge`], a config refusal, or
/// [`Error::UnsupportedQwen3MetalGeometry`].
pub fn read(dir: &Path) -> Result<Spec, Error> {
    let path = dir.join("config.json");
    let meta = std::fs::metadata(&path).map_err(|_| Error::Io)?;
    if meta.len() > CONFIG_LIMIT {
        return Err(Error::TooLarge);
    }
    let bytes = std::fs::read(&path).map_err(|_| Error::Io)?;
    if bytes.len() as u64 > CONFIG_LIMIT {
        return Err(Error::TooLarge);
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| Error::InvalidConfig)?;
    let spec = config::parse(text)?;
    dense(&spec)?;
    Ok(spec)
}

/// A pass's arguments before any Metal work: no trunk and every input's end
/// strictly growing from 0 to the token count.
///
/// Upstream: `metal/engine.zig:11  checkBatch`.
///
/// # Errors
/// `InvalidBatch` when any bound is violated.
pub fn check_batch(
    tokens: &[u32],
    trunk: u32,
    ends: &[u32],
    out_len: usize,
    window: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), crate::engine::Error> {
    let bad = Err(crate::engine::Error::InvalidBatch);
    let Some(&last) = ends.last() else {
        return bad;
    };
    if trunk != 0
        || tokens.is_empty()
        || tokens.len() > window
        || ends.is_empty()
        || ends.len() > MAX_INPUTS
        || last as usize != tokens.len()
        || out_len != ends.len() * hidden
    {
        return bad;
    }
    let mut begin: u32 = 0;
    for &end in ends {
        if end <= begin {
            return bad;
        }
        begin = end;
    }
    if tokens.iter().any(|&id| id as usize >= vocab) {
        return bad;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tf_qwen3_metal_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `metal/config.zig:21` — Qwen3 embedding sizes include query
    /// widths different from hidden.
    #[test]
    fn qwen3_embedding_sizes_include_query_widths_different_from_hidden() {
        let sizes = [
            [1024usize, 3072, 28, 16, 151669, 32768],
            [2560, 9728, 36, 32, 151665, 40960],
            [4096, 12288, 36, 32, 151665, 40960],
        ];
        for v in sizes {
            let mut s = Spec {
                hidden: v[0],
                inter: v[1],
                layers: v[2],
                heads: v[3],
                kv_heads: 8,
                head_dim: 128,
                vocab: v[4],
                eps: 1e-6,
                theta: 1e6,
                max_positions: v[5],
                tied: true,
            };
            let c = dense(&s).unwrap();
            assert_eq!(v[3] * 128, c.query_width());
            assert_eq!(c.hidden, v[0]);
            assert_eq!(c.intermediate, v[1]);
            assert_eq!(c.layers, v[2]);
            assert_eq!(c.heads, v[3]);
            assert_eq!(c.kv_heads, 8);
            assert_eq!(c.vocab, v[4]);
            assert_eq!(c.eps, 1e-6f32);
            assert_eq!(c.theta, 1e6f64);
            assert_eq!(c.context, v[5]);
            s.head_dim = 64;
            assert_eq!(dense(&s), Err(Error::UnsupportedQwen3MetalGeometry));
        }
    }

    /// Mirrors `metal/engine.zig:82` — embedding batches refuse bad bounds
    /// before any Metal work.
    #[test]
    fn embedding_batches_refuse_bad_bounds_before_any_metal_work() {
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 3], 8, 3, 4, 4), Ok(()));
        let bad = Err(crate::engine::Error::InvalidBatch);
        assert_eq!(check_batch(&[1, 2, 3], 1, &[1, 3], 8, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[2, 2, 3], 12, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 4, 3], 0, &[1, 3], 8, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 3], 8, 2, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 2], 8, 3, 4, 4), bad);
        assert_eq!(check_batch(&[1, 2, 3], 0, &[1, 3], 7, 3, 4, 4), bad);
        assert_eq!(check_batch(&[], 0, &[], 0, 3, 4, 4), bad);
        // port-added: a falling end and more inputs than the cap refuse
        assert_eq!(check_batch(&[1, 2, 3], 0, &[2, 1, 3], 12, 3, 4, 4), bad);
        let mut many = [0u32; MAX_INPUTS + 1];
        for (i, x) in many.iter_mut().enumerate() {
            *x = (i + 1) as u32;
        }
        let ids = [1u32; MAX_INPUTS + 1];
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

    /// Port-added walk of `metal/config.zig:6  read`: the 1 MiB cap, config
    /// refusals, the dense geometry gate and a valid folder.
    #[test]
    fn read_limits_bounds_and_admits_only_dense_metal_geometries() {
        let dir = temp_dir("read");
        assert_eq!(read(&dir), Err(Error::Io));
        std::fs::write(dir.join("config.json"), config::EMBEDDING).unwrap();
        let s = read(&dir).unwrap();
        assert_eq!(s.hidden, 4096);
        assert_eq!(s.head_dim, 128);
        // the default 128 head_dim is served; a 64-wide head is parsed but refused by dense
        let wide = config::EMBEDDING.replace("\"head_dim\": 128", "\"head_dim\": 64");
        std::fs::write(dir.join("config.json"), wide).unwrap();
        assert_eq!(read(&dir), Err(Error::UnsupportedQwen3MetalGeometry));
        // malformed JSON/config is InvalidConfig, an unrun feature UnsupportedConfig
        std::fs::write(dir.join("config.json"), "{not json").unwrap();
        assert_eq!(read(&dir), Err(Error::InvalidConfig));
        let moe =
            config::EMBEDDING.replace("\"model_type\": \"qwen3\"", "\"model_type\": \"qwen3_moe\"");
        std::fs::write(dir.join("config.json"), moe).unwrap();
        assert_eq!(read(&dir), Err(Error::UnsupportedConfig));
        // 1 MiB + 1 byte refuses before parsing
        let over = vec![b' '; CONFIG_LIMIT as usize + 1];
        std::fs::write(dir.join("config.json"), over).unwrap();
        assert_eq!(read(&dir), Err(Error::TooLarge));
        // exactly 1 MiB is read (and refused as JSON, not as too large)
        let at = vec![b' '; CONFIG_LIMIT as usize];
        std::fs::write(dir.join("config.json"), at).unwrap();
        assert_eq!(read(&dir), Err(Error::InvalidConfig));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
