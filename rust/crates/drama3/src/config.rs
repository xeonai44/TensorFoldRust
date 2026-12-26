//! Drama 3's geometry (`config.json` "fish_omni"): `parse`/`load` refuse a
//! checkpoint unlike the one the kernels are built for.
//!
//! Port of `zig/src/families/drama3/config.zig` (180 lines).

use serde_json::{Map, Value};

pub const HIDDEN: usize = 2048;
pub const LAYERS: usize = 40;
pub const VOCAB: usize = 252288;
pub const HEADS: usize = 16; // full attention query heads (backbone and tower)
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const ROTARY_DIM: usize = 64;
pub const ROPE_THETA: f32 = 1.0e7;
pub const EPS: f32 = 1.0e-6;
pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const EXPERT_WIDTH: usize = 512; // moe_intermediate_size
pub const SHARED_WIDTH: usize = 512;
// Gated DeltaNet
pub const LIN_K_HEADS: usize = 16;
pub const LIN_V_HEADS: usize = 32;
pub const LIN_DIM: usize = 128;
pub const CONV_CHANNELS: usize = 8192; // q 2048 + k 2048 + v 4096
pub const CONV_KERNEL: usize = 4;
// fused projection rows
pub const GDN_PROJ: usize = CONV_CHANNELS + 4096 + 32 + 32; // qkv | z | b | a = 12352
pub const ATTN_PROJ: usize = 2 * HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM; // 9216
pub const MOE_PROJ: usize = 2 * SHARED_WIDTH + EXPERTS + 8; // shared gate | up | router 256 | shared gate 1 | pad 7 = 1288
// tower
pub const CODEBOOKS: usize = 10;
pub const CODEBOOK_SIZE: usize = 4096;
pub const SHARED_LAYERS: usize = 4;
pub const TOWER_LAYERS: usize = SHARED_LAYERS + CODEBOOKS - 1; // 13
pub const TOWER_FFN: usize = 6144;
// frames: [main token, code 0 .. code 9]
pub const FRAME_WIDTH: usize = 1 + CODEBOOKS;

/// The special token ids (config.zig:42 `Ids`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ids {
    pub eos: i32,
    pub pad: i32,
    pub sem_begin: i32, // <|semantic:0|>
    pub sem_end: i32,   // inclusive
    pub audio_pad: i32,
}

/// The config's refusals (upstream's error set plus the JSON parse and file
/// read).
#[derive(Debug)]
pub enum Error {
    BadConfig,
    UnsupportedConfig,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("BadConfig"),
            Error::UnsupportedConfig => f.write_str("UnsupportedConfig"),
            Error::Json(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// The parsed geometry (config.zig:50 `Config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub ids: Ids,
    /// `layer_types`: true = full_attention, false = linear_attention.
    pub full_attention: [bool; LAYERS],
}

impl Config {
    /// Upstream: `config.zig:55  pub fn candidates`.
    pub fn candidates(&self) -> usize {
        (i64::from(self.ids.sem_end) - i64::from(self.ids.sem_begin) + 1) as usize + 1
    }

    /// Reads `<dir>/config.json` and parses it (config.zig:59 `load`).
    ///
    /// # Errors
    /// [`Error::Io`] for the read, or [`Config::parse`]'s refusals.
    pub fn load(dir: &str) -> Result<Config, Error> {
        let text = std::fs::read_to_string(std::path::Path::new(dir).join("config.json"))?;
        Config::parse(&text)
    }

    /// Upstream: `config.zig:69  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::BadConfig`] for a malformed document, missing field or bad
    /// tag; [`Error::UnsupportedConfig`] for another geometry or a
    /// non-interleaved rotary.
    pub fn parse(text: &str) -> Result<Config, Error> {
        let tree: Value = serde_json::from_str(text)?;
        let root = object(&tree)?;
        let tc = object(root.get("text_config").ok_or(Error::BadConfig)?)?;
        let ac = object(root.get("audio_decoder_config").ok_or(Error::BadConfig)?)?;
        let ids = Ids {
            eos: token(root, "eos_token_id")?,
            pad: token(root, "pad_token_id")?,
            sem_begin: token(root, "semantic_start_token_id")?,
            sem_end: token(root, "semantic_end_token_id")?,
            audio_pad: token(root, "audio_pad_token_id")?,
        };
        let checks: [(&Map<String, Value>, &str, usize); 24] = [
            (tc, "hidden_size", HIDDEN),
            (tc, "num_hidden_layers", LAYERS),
            (tc, "vocab_size", VOCAB),
            (tc, "num_attention_heads", HEADS),
            (tc, "num_key_value_heads", KV_HEADS),
            (tc, "head_dim", HEAD_DIM),
            (tc, "num_experts", EXPERTS),
            (tc, "num_experts_per_tok", TOP_K),
            (tc, "moe_intermediate_size", EXPERT_WIDTH),
            (tc, "shared_expert_intermediate_size", SHARED_WIDTH),
            (tc, "linear_num_key_heads", LIN_K_HEADS),
            (tc, "linear_num_value_heads", LIN_V_HEADS),
            (tc, "linear_key_head_dim", LIN_DIM),
            (tc, "linear_value_head_dim", LIN_DIM),
            (tc, "linear_conv_kernel_dim", CONV_KERNEL),
            (ac, "dim", HIDDEN),
            (ac, "n_head", HEADS),
            (ac, "n_local_heads", KV_HEADS),
            (ac, "head_dim", HEAD_DIM),
            (ac, "intermediate_size", TOWER_FFN),
            (ac, "num_codebooks", CODEBOOKS),
            (ac, "vocab_size", CODEBOOK_SIZE),
            (ac, "shared_enrichment_layers", SHARED_LAYERS),
            (ac, "vq_backbone_codebooks", 1),
        ];
        for &(o, name, want) in &checks {
            let v = int(o, name)?;
            if v != want {
                eprintln!("drama3: config {name} = {v}, the kernels need {want}");
                return Err(Error::UnsupportedConfig);
            }
        }
        if ids.eos >= ids.sem_begin && ids.eos <= ids.sem_end {
            return Err(Error::BadConfig);
        }
        if i64::from(ids.sem_end) - i64::from(ids.sem_begin) + 1 != CODEBOOK_SIZE as i64 {
            return Err(Error::UnsupportedConfig);
        }
        let types = tc.get("layer_types").ok_or(Error::BadConfig)?;
        let lt = types.as_array().ok_or(Error::BadConfig)?;
        if lt.len() != LAYERS {
            return Err(Error::BadConfig);
        }
        let mut full_attention = [false; LAYERS];
        for (i, v) in lt.iter().enumerate() {
            let s = v.as_str().ok_or(Error::BadConfig)?;
            full_attention[i] = s == "full_attention";
            if !full_attention[i] && s != "linear_attention" {
                return Err(Error::BadConfig);
            }
        }
        let rot = ac.get("rotary_interleaved").ok_or(Error::BadConfig)?;
        let rot = rot.as_bool().ok_or(Error::BadConfig)?;
        if !rot {
            return Err(Error::UnsupportedConfig);
        }
        Ok(Config {
            ids,
            full_attention,
        })
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadConfig)
}

fn token(o: &Map<String, Value>, name: &str) -> Result<i32, Error> {
    let n = int(o, name)?;
    if n >= VOCAB {
        return Err(Error::BadConfig);
    }
    Ok(n as i32)
}

fn int(o: &Map<String, Value>, name: &str) -> Result<usize, Error> {
    let v = o.get(name).ok_or_else(|| {
        eprintln!("drama3 config.json has no {name}");
        Error::BadConfig
    })?;
    v.as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or(Error::BadConfig)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIPPED: &str = r#"{"eos_token_id": 248046, "pad_token_id": 248044, "semantic_start_token_id": 248099,
 "semantic_end_token_id": 252194, "audio_pad_token_id": 248076,
 "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 252288,
  "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256,
  "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
  "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
  "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
  "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention"]},
 "audio_decoder_config": {"dim": 2048, "n_head": 16, "n_local_heads": 2, "head_dim": 256,
  "intermediate_size": 6144, "num_codebooks": 10, "vocab_size": 4096, "shared_enrichment_layers": 4,
  "vq_backbone_codebooks": 1, "rotary_interleaved": true}}"#;

    /// Mirrors `config.zig:135`: the shipped Drama 3 config parses.
    #[test]
    fn the_shipped_drama_3_config_parses() {
        let c = Config::parse(SHIPPED).unwrap();
        assert!(c.full_attention[3] && !c.full_attention[0] && c.full_attention[39]);
        assert_eq!(4097, c.candidates());
    }

    /// Mirrors `config.zig:163`: a checkpoint whose shape differs from the
    /// kernels' is refused.
    #[test]
    fn a_checkpoint_whose_shape_differs_from_the_kernels_is_refused() {
        let text = r#"{"eos_token_id": 1, "pad_token_id": 2, "semantic_start_token_id": 10, "semantic_end_token_id": 4105,
 "audio_pad_token_id": 3, "text_config": {"hidden_size": 4096}, "audio_decoder_config": {}}"#;
        assert!(matches!(
            Config::parse(text),
            Err(Error::UnsupportedConfig)
        ));
    }

    /// Mirrors `config.zig:174`: malformed tags and out of vocabulary ids
    /// return errors.
    #[test]
    fn malformed_tags_and_out_of_vocabulary_ids_return_errors() {
        for text in [
            "null",
            "[]",
            "{\"text_config\":[],\"audio_decoder_config\":{}}",
            "{\"text_config\":{},\"audio_decoder_config\":{},\"eos_token_id\":-1}",
            "{\"text_config\":{},\"audio_decoder_config\":{},\"eos_token_id\":4294967296}",
        ] {
            assert!(matches!(Config::parse(text), Err(Error::BadConfig)), "{text}");
        }
    }
}
