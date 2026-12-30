//! z-lab's DFlash drafter for Gemma 4 31B on CUDA: the host config
//! admission, directory probe and leftover-tensor refusal.
//!
//! Port of the host half of `zig/src/families/gemma4/cuda_dflash.zig`
//! (`Config.ts_parse` at `:32`, `isDFlash` at `:92`, `refuseLeftovers` at
//! `:151`) and of `zig/src/families/gemma4/cuda_dflash_test.zig` (52 lines,
//! both walks mirrored at `:12` and `:33`). The CUDA kernels, weights and
//! drafter runtime stay device-bound gaps. Distinct from
//! [`crate::dflash_weights`], which mirrors Metal's `dflash_weights.zig`
//! parse (the CUDA twin is stricter: positive `u32` counts, head-group <= 8
//! and 64-wide head products).

use std::path::Path;

use serde_json::{Map, Value};
use tensorfold_core::checkpoint::Checkpoint;

use crate::config::{self, Geometry};

/// Why a DFlash config or checkpoint was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    NotDFlashV1,
    DraftForAnotherTarget,
    UnsupportedDraftMask,
    UnsupportedDraftShape,
    UnusedDFlashTensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::NotDFlashV1 => "NotDFlashV1",
            Error::DraftForAnotherTarget => "DraftForAnotherTarget",
            Error::UnsupportedDraftMask => "UnsupportedDraftMask",
            Error::UnsupportedDraftShape => "UnsupportedDraftShape",
            Error::UnusedDFlashTensors => "UnusedDFlashTensors",
        })
    }
}

impl std::error::Error for Error {}

/// A block's rows (the pending token and 15 drafts) (`cuda_dflash.zig:22`).
pub const BLOCK_ROWS: usize = 16;
/// The maximum layers admitted (the `layers [8]` array) (`cuda_dflash.zig:29`).
pub const MAX_TAPS: usize = 8;
/// The head dim the CUDA drafter fixes (`cuda_dflash.zig:27`).
pub const DIM: usize = 128;

/// The stock drafter's geometry, admitted as CUDA's `Config`
/// (`cuda_dflash.zig:32  pub const Config`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub taps: [u32; 8],
    pub tap_count: usize,
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    pub mask: u32,
    pub window: usize,
    pub eps: f32,
    pub theta: f64,
    /// Each layer's kind: true for a sliding layer, false for a full one.
    pub sliding: [bool; 8],
}

impl Config {
    /// Admit a DFlash config's JSON against `geo`
    /// (`cuda_dflash.zig:32  Config.parse`).
    ///
    /// # Errors
    /// Each refusal named: not DFlash v1, another target, unsupported mask or
    /// shape, or a malformed/zero/oversized field.
    pub fn parse(bytes: &[u8], geo: &Geometry) -> Result<Config, Error> {
        // Labelled adaptation: serde_json parse failures map to BadDraftConfig
        // (upstream propagates std.json's error set).
        let parsed: Value =
            serde_json::from_slice(bytes).map_err(|_| Error::BadDraftConfig)?;
        let o = parsed.as_object().ok_or(Error::BadDraftConfig)?;
        let archs = o.get("architectures").ok_or(Error::BadDraftConfig)?;
        let arch_ok = archs
            .as_array()
            .is_some_and(|a| a.len() == 1 && a[0].as_str() == Some("DFlashDraftModel"));
        if !arch_ok {
            return Err(Error::NotDFlashV1);
        }
        let d = o
            .get("dflash_config")
            .and_then(Value::as_object)
            .ok_or(Error::BadDraftConfig)?;
        let mut c = Config {
            taps: [0; 8],
            tap_count: 0,
            layers: size(o, "num_hidden_layers")?,
            hidden: size(o, "hidden_size")?,
            intermediate: size(o, "intermediate_size")?,
            heads: size(o, "num_attention_heads")?,
            kv_heads: size(o, "num_key_value_heads")?,
            head_dim: size(o, "head_dim")?,
            block: size(
                if d.get("block_size").is_some() { d } else { o },
                "block_size",
            )?,
            mask: integer::<u32>(d, "mask_token_id")?,
            window: size(o, "sliding_window")?,
            eps: number(o, "rms_norm_eps")? as f32,
            theta: number(o, "rope_theta")?,
            sliding: [true; 8],
        };
        if c.hidden != geo.hidden {
            return Err(Error::DraftForAnotherTarget);
        }
        let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
        let taps = taps.as_array().ok_or(Error::BadDraftConfig)?;
        if taps.is_empty() || taps.len() > MAX_TAPS {
            return Err(Error::BadDraftConfig);
        }
        for (i, t) in taps.iter().enumerate() {
            let Some(v) = t.as_i64() else {
                return Err(Error::BadDraftConfig);
            };
            if v < 0 {
                return Err(Error::BadDraftConfig);
            }
            if v as usize >= geo.layers {
                return Err(Error::DraftForAnotherTarget);
            }
            c.taps[i] = v as u32;
        }
        c.tap_count = taps.len();
        if c.layers == 0 || c.layers > 8 {
            return Err(Error::BadDraftConfig);
        }
        if let Some(kinds) = o.get("layer_types") {
            let arr = kinds.as_array().ok_or(Error::BadDraftConfig)?;
            if arr.len() != c.layers {
                return Err(Error::BadDraftConfig);
            }
            for (i, k) in arr.iter().enumerate() {
                c.sliding[i] = k.as_str() == Some("sliding_attention");
            }
        }
        if o.get("is_causal").is_some() {
            return Err(Error::UnsupportedDraftMask);
        }
        if c.head_dim != DIM
            || c.kv_heads == 0
            || c.heads % c.kv_heads != 0
            || c.heads / c.kv_heads > 8
            || c.block != BLOCK_ROWS
            || c.window < 32
        {
            return Err(Error::UnsupportedDraftShape);
        }
        if c.hidden % 64 != 0
            || c.intermediate % 64 != 0
            || (c.heads * c.head_dim) % 64 != 0
            || (c.kv_heads * c.head_dim) % 64 != 0
        {
            return Err(Error::UnsupportedDraftShape);
        }
        if c.mask as usize >= config::VOCAB {
            return Err(Error::BadDraftConfig);
        }
        Ok(c)
    }

    /// The CUDA drafter's `layer_types` sliding bit at `i`
    /// (`cuda_dflash.zig:32  Config.sliding`).
    #[must_use]
    pub fn head_dim(&self, i: usize) -> usize {
        if self.sliding[i] {
            config::SLIDING_DIM
        } else {
            config::GLOBAL_DIM
        }
    }
}

fn integer<T: TryFrom<i64>>(o: &Map<String, Value>, key: &str) -> Result<T, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    let Some(n) = v.as_i64() else {
        return Err(Error::BadDraftConfig);
    };
    T::try_from(n).map_err(|_| Error::BadDraftConfig)
}

/// A count: positive and within 32 bits, so no product of two overflows
/// (`cuda_dflash.zig:79  fn size`).
fn size(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let n: u32 = integer(o, key)?;
    if n == 0 {
        return Err(Error::BadDraftConfig);
    }
    Ok(n as usize)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadDraftConfig),
        _ => Err(Error::BadDraftConfig),
    }
}

/// Whether `dir` holds a DFlash drafter (its config's single architecture)
/// (`cuda_dflash.zig:92  pub fn isDFlash`).
///
/// # Errors
/// The config file's read error.
pub fn is_dflash(dir: &Path) -> std::io::Result<bool> {
    let bytes = std::fs::read(dir.join("config.json"))?;
    if bytes.len() > 1 << 20 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "config.json exceeds 1 MiB",
        ));
    }
    Ok(bytes
        .windows(b"\"DFlashDraftModel\"".len())
        .any(|w| w == b"\"DFlashDraftModel\""))
}

/// `ck` names `get`/`expect` never took, refused with up to five named
/// (`cuda_dflash.zig:151  pub fn refuseLeftovers`).
///
/// # Errors
/// `err` when any tensor name was not taken.
pub fn refuse_leftovers<E>(ck: &Checkpoint, err: E) -> Result<(), E> {
    if ck.unused() != 0 {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, UNIFIED12B};
    use std::path::PathBuf;
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};
    use tensorfold_core::DType;

    const STOCK: &str = r#"{"architectures":["DFlashDraftModel"],"dflash_config":{"mask_token_id":4,"target_layer_ids":[1,12,23,35,46,57]},"block_size":16,
"hidden_size":5376,"intermediate_size":10752,"num_hidden_layers":5,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,
"sliding_window":2048,"rms_norm_eps":1e-6,"rope_theta":1000000}"#;

    fn refused(from: &str, to: &str) {
        let text = STOCK.replace(from, to);
        assert_ne!(text, STOCK, "{from}");
        assert_eq!(
            Err(Error::BadDraftConfig),
            Config::parse(text.as_bytes(), &DENSE31B).map(|_| ()),
            "{from} -> {to}"
        );
    }

    /// Mirrors `cuda_dflash_test.zig:12  test "a zero, negative or oversized
    /// count is a bad config, not a trap"`.
    #[test]
    fn a_zero_negative_or_oversized_count_is_a_bad_config_not_a_trap() {
        refused("\"num_key_value_heads\":8", "\"num_key_value_heads\":0");
        refused("\"hidden_size\":5376", "\"hidden_size\":-1");
        refused("\"block_size\":16", "\"block_size\":1099511627776");
        refused(
            "\"num_attention_heads\":64",
            "\"num_attention_heads\":9223372036854775807",
        );
        refused("\"sliding_window\":2048", "\"sliding_window\":0");
        refused("\"mask_token_id\":4", "\"mask_token_id\":-4");
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "tf-gemma4-cuda-dflash-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Mirrors `cuda_dflash_test.zig:33  test "a stray draft tensor refuses;
    /// the shared dir's model and vision names never index"`. Labelled
    /// adaptation: `checkpoint_fixture::write` plus a pre-cleaned pid temp dir
    /// replace `std.testing.tmpDir`.
    #[test]
    fn a_stray_draft_tensor_refuses_the_shared_dirs_model_and_vision_names_never_index() {
        let dir = temp_dir("leftovers");
        let data = [0x3f80u16; 4];
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let entries = [
            FixtureEntry {
                name: "fc.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
            FixtureEntry {
                name: "layers.0.self_attn.q_proj.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
            FixtureEntry {
                name: "model.embed_tokens.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
            FixtureEntry {
                name: "vision_tower.patch_embedder.input_proj.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
            FixtureEntry {
                name: "layers.1.stray.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
        ];
        checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open_prefixes(&dir, &["fc.", "hidden_norm.", "norm.", "layers."])
            .unwrap();
        ck.expect("fc.weight", DType::BF16, &[4]).unwrap();
        ck.expect("layers.0.self_attn.q_proj.weight", DType::BF16, &[4])
            .unwrap();
        assert_eq!(
            Err(Error::UnusedDFlashTensors),
            refuse_leftovers(&ck, Error::UnusedDFlashTensors)
        );
        ck.expect("layers.1.stray.weight", DType::BF16, &[4])
            .unwrap();
        refuse_leftovers(&ck, Error::UnusedDFlashTensors).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `cuda_dflash.zig:544  test "the stock drafter config is
    /// admitted against the 31B and refused against the 12B"`.
    #[test]
    fn the_stock_drafter_config_is_admitted_against_the_31b_and_refused_against_the_12b() {
        let c = Config::parse(STOCK.as_bytes(), &DENSE31B).unwrap();
        assert_eq!(6, c.tap_count);
        assert_eq!(57, c.taps[5]);
        assert!(!c.sliding[3] || c.sliding[4]); // no layer_types: every layer stays sliding
        assert!(c.sliding.iter().all(|&s| s));
        assert_eq!(
            Err(Error::DraftForAnotherTarget),
            Config::parse(STOCK.as_bytes(), &UNIFIED12B).map(|_| ())
        );
        let causal = STOCK.replace(
            "\"hidden_size\"",
            "\"is_causal\":false,\"hidden_size\"",
        );
        assert_eq!(
            Err(Error::UnsupportedDraftMask),
            Config::parse(causal.as_bytes(), &DENSE31B).map(|_| ())
        );
        let typed = STOCK.replace(
            "\"hidden_size\"",
            "\"layer_types\":[\"sliding_attention\",\"full_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"hidden_size\"",
        );
        let tc = Config::parse(typed.as_bytes(), &DENSE31B).unwrap();
        assert!(tc.sliding[0] && !tc.sliding[1] && tc.sliding[2] && !tc.sliding[4]);
        assert_eq!(config::SLIDING_DIM, tc.head_dim(0));
        assert_eq!(config::GLOBAL_DIM, tc.head_dim(1));
    }

    /// Port-added: the CUDA twin's stricter shape gates (head group <= 8 and
    /// 64-wide head products).
    #[test]
    fn port_added_head_group_and_64_wide_head_products_are_refused() {
        let group = STOCK.replace(
            "\"num_attention_heads\":64,\"num_key_value_heads\":8",
            "\"num_attention_heads\":72,\"num_key_value_heads\":8",
        );
        assert_eq!(
            Err(Error::UnsupportedDraftShape),
            Config::parse(group.as_bytes(), &DENSE31B).map(|_| ())
        );
        let prod = STOCK.replace("\"num_key_value_heads\":8", "\"num_key_value_heads\":4");
        assert_eq!(
            Err(Error::UnsupportedDraftShape),
            Config::parse(prod.as_bytes(), &DENSE31B).map(|_| ())
        );
        let ok = STOCK.replace("\"num_key_value_heads\":8", "\"num_key_value_heads\":16");
        assert!(Config::parse(ok.as_bytes(), &DENSE31B).is_ok());
    }

    /// Port-added: `is_dflash` recognizes the marker and refuses a missing file.
    #[test]
    fn port_added_is_dflash_reads_the_config_marker() {
        let dir = temp_dir("probe");
        assert!(is_dflash(&dir).is_err());
        std::fs::write(dir.join("config.json"), STOCK).unwrap();
        assert!(is_dflash(&dir).unwrap());
        std::fs::write(dir.join("config.json"), r#"{"architectures":["Other"]}"#).unwrap();
        assert!(!is_dflash(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
