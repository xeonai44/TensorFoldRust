//! ZONOS3 Mini's geometry (params.json "model"): load() refuses a
//! checkpoint unlike the one the kernels are built for.
//!
//! Port of `zig/src/families/zonos3/config.zig` (131 lines).

pub const DIM: usize = 1024;
pub const LAYERS: usize = 11;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 32;
pub const ROPE_THETA: f32 = 10000.0;
pub const EPS: f32 = 1.0e-5;
pub const SOFTCAP: f32 = 15.0;
pub const MAX_SEQLEN: usize = 32768;
// every gdn_period-th layer is a global attention layer, the rest are Gated
// DeltaNet
pub const GDN_PERIOD: usize = 4;
pub const GDN_HEADS: usize = 4;
pub const GDN_DIM: usize = 128;
pub const GDN_INNER: usize = GDN_HEADS * GDN_DIM;
pub const GDN_CONV: usize = 3 * GDN_INNER;
pub const GDN_KERNEL: usize = 4;
pub const GDN_PROJ: usize = 4 * GDN_INNER + 2 * GDN_HEADS;
pub const ATTN_INNER: usize = HEADS * HEAD_DIM;
pub const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
// feed-forward: layer 0 dense, the rest a latent mixture of experts
pub const FFN_HIDDEN: usize = 2048;
pub const EXPERTS: usize = 64;
pub const TOP_K: usize = 2;
pub const MOE_HIDDEN: usize = 1536;
pub const MOE_LATENT: usize = 256;
// frames: [code 0 .. code 9, text]
pub const CODEBOOKS: usize = 10;
pub const CODEBOOK_SIZE: usize = 4096;
pub const EOA_ID: usize = 4096;
pub const AUDIO_PAD_ID: usize = 4097;
pub const AUDIO_VOCAB: usize = CODEBOOK_SIZE + 2;
pub const FRAME_WIDTH: usize = CODEBOOKS + 1;
pub const TEXT_VOCAB: usize = 8196;
pub const HEAD_ROWS: usize = CODEBOOKS * AUDIO_VOCAB;
pub const SOURCES: usize = 2 * LAYERS + 1;
pub const SPEAKER_DIM: usize = 192;
pub const CONDITIONS: usize = 3;
pub const MAX_BUCKETS: u32 = 30;

/// Whether layer `layer` is Gated DeltaNet (config.zig:43 usesGdn).
pub fn uses_gdn(layer: usize) -> bool {
    (layer + 1) % GDN_PERIOD != 0
}

/// The config's refusals (upstream's error set plus the JSON).
#[derive(Debug)]
pub enum Error {
    BadConfig,
    UnsupportedCheckpoint,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::UnsupportedCheckpoint => "UnsupportedCheckpoint",
            Error::Json(e) => return e.fmt(f),
            Error::Io(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// The admitted checkpoint's variable part (config.zig:47 Config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Buckets of each condition table; id == count is the unknown row.
    pub buckets: [u32; CONDITIONS],
}

impl Config {
    /// Read `dir/params.json` (config.zig:51 load).
    ///
    /// # Errors
    /// The file's or the parse's refusal.
    pub fn load(dir: &std::path::Path) -> Result<Config, Error> {
        let text = std::fs::read(dir.join("params.json")).map_err(Error::Io)?;
        Config::parse(&text)
    }

    /// The `model` object of a params document (config.zig:59 parse).
    ///
    /// # Errors
    /// [`Error::BadConfig`] for a malformed document, or
    /// [`Error::UnsupportedCheckpoint`] for a layout the kernels do not run.
    pub fn parse(text: &[u8]) -> Result<Config, Error> {
        let doc: serde_json::Value = serde_json::from_slice(text)?;
        let root = Self::object(&doc)?;
        let m = match root.get("model") {
            Some(v) => Self::object(v)?,
            None => root,
        };
        for (key, want) in [
            ("n_layers", LAYERS as i64),
            ("dim", DIM as i64),
            ("head_dim", HEAD_DIM as i64),
            ("n_heads", HEADS as i64),
            ("n_kv_heads", KV_HEADS as i64),
            ("max_seqlen", MAX_SEQLEN as i64),
            ("n_codebooks", CODEBOOKS as i64),
            ("codebook_size", CODEBOOK_SIZE as i64),
        ] {
            if Self::int(m, key)? != want {
                return Err(Config::refuse(key));
            }
        }
        for (key, want) in [
            ("eoa_id", EOA_ID as i64),
            ("audio_pad_id", AUDIO_PAD_ID as i64),
            ("text_vocab", TEXT_VOCAB as i64),
            ("moe_n_experts", EXPERTS as i64),
            ("moe_router_topk", TOP_K as i64),
            ("moe_start_from_layer", 1),
            ("moe_end_from_layer", 0),
            ("speaker_embedding_dim", SPEAKER_DIM as i64),
            ("condition_count", CONDITIONS as i64),
        ] {
            if Self::int(m, key)? != want {
                return Err(Config::refuse(key));
            }
        }
        for (key, want) in [
            ("attention_pattern", "gdn3_global1"),
            ("residual_type", "full_attnres"),
            ("moe_router_type", "linear"),
            ("moe_balancing_strategy", "quantile"),
            ("dtype", "bfloat16"),
        ] {
            let v = m.get(key).ok_or_else(|| Config::refuse(key))?;
            if v.as_str() != Some(want) {
                return Err(Config::refuse(key));
            }
        }
        for (key, want) in [
            ("norm_eps", EPS),
            ("rope_theta", ROPE_THETA),
            ("loss_softcap", SOFTCAP),
            ("ffn_dim_multiplier", 2.0),
            ("moe_ffn_dim_multiplier", 1.5),
            ("moe_alpha", 0.25),
        ] {
            if Self::float(m, key)? as f32 != want {
                return Err(Config::refuse(key));
            }
        }
        for name in ["use_xsa", "moe_router_use_eda"] {
            let v = m.get(name).ok_or_else(|| Config::refuse(name))?;
            if v.as_bool() != Some(false) {
                return Err(Config::refuse(name));
            }
        }
        let counts = m
            .get("condition_bucket_counts")
            .ok_or_else(|| Config::refuse("condition_bucket_counts"))?;
        let counts = counts
            .as_array()
            .filter(|a| a.len() == CONDITIONS)
            .ok_or_else(|| Config::refuse("condition_bucket_counts"))?;
        let mut c = Config {
            buckets: [0; CONDITIONS],
        };
        for (i, v) in counts.iter().enumerate() {
            match v.as_u64() {
                Some(n) if (1..=u64::from(MAX_BUCKETS)).contains(&n) => c.buckets[i] = n as u32,
                _ => return Err(Config::refuse("condition_bucket_counts")),
            }
        }
        Ok(c)
    }

    fn refuse(_name: &str) -> Error {
        Error::UnsupportedCheckpoint
    }

    fn object(
        v: &serde_json::Value,
    ) -> Result<&serde_json::Map<String, serde_json::Value>, Error> {
        v.as_object().ok_or(Error::BadConfig)
    }

    fn int(m: &serde_json::Map<String, serde_json::Value>, name: &str) -> Result<i64, Error> {
        let v = m.get(name).ok_or_else(|| Config::refuse(name))?;
        v.as_i64().ok_or_else(|| Config::refuse(name))
    }

    fn float(m: &serde_json::Map<String, serde_json::Value>, name: &str) -> Result<f64, Error> {
        let v = m.get(name).ok_or_else(|| Config::refuse(name))?;
        v.as_f64().ok_or_else(|| Config::refuse(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (config.zig:126): one global attention layer in four.
    #[test]
    fn the_layer_kinds_are_one_global_in_four() {
        let gdn = (0..LAYERS).filter(|l| uses_gdn(*l)).count();
        assert_eq!(gdn, 9);
        assert!(!uses_gdn(3) && !uses_gdn(7) && uses_gdn(10));
    }
}
