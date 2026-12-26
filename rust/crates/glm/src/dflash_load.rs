//! DFlash2's checkpoint onto the device: the config checked, linears tiled
//! for glm_mm, scratch carved from one buffer.
//!
//! Port of the host-testable parts of `zig/src/families/glm/dflash_load.zig`
//! (327 lines) with both upstream tests mirrored: the safetensors header
//! entries (`addEntries`), `checkConfig`, and the pre-I/O load refusals
//! (`TargetVocab`/`BadDrafterBits` before checkpoint reads). The CUDA
//! tiling, packing and scratch carve ride the device tape.

use std::collections::HashMap;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors;

use crate::dflash::{self, BLOCK, FF, LAYERS, MASK, RANK, TAP_LAYERS, TOPK, VOCAB};

/// One tensor's place in the drafter's data region (`dflash_load.zig:15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ent {
    pub off: u64,
    pub n: u64,
}

/// Why the drafter's load refused (`dflash_load.zig`'s error set on the
/// host paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    BadSafetensors,
    DrafterNotBf16,
    DrafterBits,
    TargetVocab,
    NotDFlash2,
    DrafterConfigUnexpected,
    FileNotFound,
    OpenFailed,
    BadDrafterHeader,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LoadError::BadSafetensors => "BadSafetensors",
            LoadError::DrafterNotBf16 => "DrafterNotBf16",
            LoadError::DrafterBits => "BadDrafterBits",
            LoadError::TargetVocab => "TargetVocab",
            LoadError::NotDFlash2 => "NotDFlash2",
            LoadError::DrafterConfigUnexpected => "DrafterConfigUnexpected",
            LoadError::FileNotFound => "FileNotFound",
            LoadError::OpenFailed => "OpenFailed",
            LoadError::BadDrafterHeader => "BadDrafterHeader",
        })
    }
}

impl std::error::Error for LoadError {}

/// The drafter's tensors from `json`, a header of `data_len` data bytes:
/// core's checks, then every tensor BF16.
///
/// Upstream: `dflash_load.zig:118  fn addEntries`.
///
/// # Errors
/// [`LoadError::BadSafetensors`] for a malformed header or a range past
/// the data; [`LoadError::DrafterNotBf16`] for another dtype.
pub fn add_entries(json: &str, data_len: u64) -> Result<HashMap<String, Ent>, LoadError> {
    let data_len = usize::try_from(data_len).map_err(|_| LoadError::BadDrafterHeader)?;
    let names = safetensors::parse_header(json, data_len).map_err(|_| LoadError::BadSafetensors)?;
    let mut ents = HashMap::with_capacity(names.len());
    for (name, e) in names {
        if e.dtype != DType::BF16 {
            return Err(LoadError::DrafterNotBf16);
        }
        ents.insert(
            name,
            Ent {
                off: 8 + json.len() as u64 + e.start as u64,
                n: (e.end - e.start) as u64,
            },
        );
    }
    Ok(ents)
}

fn int_field(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<i64, LoadError> {
    o.get(key)
        .and_then(serde_json::Value::as_i64)
        .ok_or(LoadError::DrafterConfigUnexpected)
}

/// Device bytes the drafter's scratch takes beside its weights (the memory
/// budget's share, before loading): the config.json checked.
///
/// Upstream: `dflash_load.zig:224  pub fn checkConfig`.
///
/// # Errors
/// [`LoadError::FileNotFound`]/[`LoadError::OpenFailed`] for the file,
/// [`LoadError::NotDFlash2`] without `dflash_config`,
/// [`LoadError::DrafterConfigUnexpected`] for another shape.
pub fn check_config(dir: &str) -> Result<(), LoadError> {
    let path = format!("{dir}/config.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(LoadError::FileNotFound);
        }
        Err(_) => return Err(LoadError::OpenFailed),
    };
    let p: serde_json::Value = serde_json::from_str(&text).map_err(|_| LoadError::NotDFlash2)?;
    let o = p.as_object().ok_or(LoadError::NotDFlash2)?;
    let dc = o
        .get("dflash_config")
        .and_then(serde_json::Value::as_object)
        .ok_or(LoadError::NotDFlash2)?;
    let ok = int_field(o, "hidden_size")? == 4096
        && int_field(o, "num_hidden_layers")? == LAYERS as i64
        && int_field(o, "num_attention_heads")? == 32
        && int_field(o, "num_key_value_heads")? == 8
        && int_field(o, "intermediate_size")? == FF as i64
        && int_field(o, "vocab_size")? == VOCAB as i64
        && int_field(dc, "block_size")? == BLOCK as i64
        && int_field(dc, "mask_token_id")? == i64::from(MASK)
        && int_field(dc, "selector_top_k")? == TOPK as i64
        && int_field(dc, "selector_rank")? == RANK as i64
        && int_field(dc, "conv_kernel_size")? == 2
        && int_field(dc, "conv_group_size")? == 16;
    if !ok {
        return Err(LoadError::DrafterConfigUnexpected);
    }
    let taps = dc
        .get("target_layer_ids")
        .and_then(serde_json::Value::as_array)
        .ok_or(LoadError::DrafterConfigUnexpected)?;
    if taps.len() != TAP_LAYERS.len() {
        return Err(LoadError::DrafterConfigUnexpected);
    }
    for (t, w) in taps.iter().zip(TAP_LAYERS) {
        if t.as_i64() != Some(w as i64) {
            return Err(LoadError::DrafterConfigUnexpected);
        }
    }
    Ok(())
}

/// The pre-device load checks: bits, target vocabulary, then the config
/// read. Upstream `load` refuses a small target before checkpoint I/O
/// (`dflash_load.zig:141`); the callback reproduces its order without the
/// CUDA device.
///
/// Upstream: `dflash_load.zig:141  pub fn load` (the host head).
///
/// # Errors
/// [`LoadError::DrafterBits`], [`LoadError::TargetVocab`], then
/// [`check_config`]'s refusals.
pub fn load_precheck(
    vocab: u32,
    dir: &str,
    _rank: usize,
    world: usize,
    bits: u8,
    wide: bool,
) -> Result<(), LoadError> {
    let _ = dflash::mlp_split(world, wide);
    if bits != 0 && bits != 4 {
        return Err(LoadError::DrafterBits);
    }
    if vocab < VOCAB as u32 {
        return Err(LoadError::TargetVocab);
    }
    check_config(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_malformed_drafter_header_is_refused_with_an_error_and_a_range_past_the_data_is_refused() {
        // upstream dflash_load.zig:294
        let bad = [
            "[]",
            "{\"a\":1}",
            "{\"a\":{\"shape\":[1],\"data_offsets\":[0,2]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,2]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0.0,2]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,999999]}}",
        ];
        for json in bad {
            assert_eq!(
                add_entries(json, 4).err(),
                Some(LoadError::BadSafetensors),
                "{json}"
            );
        }
        let json = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
        let ents = add_entries(json, 4).unwrap();
        assert_eq!(
            Ent {
                off: 8 + json.len() as u64,
                n: 4
            },
            ents["a"]
        );
        assert_eq!(
            add_entries(
                "{\"f\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}",
                4
            )
            .err(),
            Some(LoadError::DrafterNotBf16)
        );
    }

    #[test]
    fn glm_embedding_dflash_refuses_a_small_target_before_checkpoint_io() {
        // upstream dflash_load.zig:321
        assert_eq!(
            load_precheck(128, "missing-dflash-small-target", 0, 1, 0, false),
            Err(LoadError::TargetVocab)
        );
        assert_eq!(
            load_precheck(154880, "missing-dflash-valid-target", 0, 1, 0, false),
            Err(LoadError::FileNotFound)
        );
    }

    #[test]
    fn check_config_accepts_the_matching_dflash_config_and_refuses_another_shape() {
        // port-added: exercises check_config's success/NotDFlash2/refusal paths.
        let dir = std::env::temp_dir().join(format!("tf-dflash-cfg-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        let good = r#"{"hidden_size":4096,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"intermediate_size":12288,"vocab_size":154880,"dflash_config":{"block_size":8,"mask_token_id":154856,"selector_top_k":16,"selector_rank":256,"conv_kernel_size":2,"conv_group_size":16,"target_layer_ids":[5,14,24,33,42]}}"#;
        std::fs::write(&path, good).unwrap();
        let dir_s = dir.to_str().unwrap();
        assert_eq!(check_config(dir_s), Ok(()));
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(check_config(dir_s), Err(LoadError::NotDFlash2));
        std::fs::write(&path, good.replace("\"block_size\":8", "\"block_size\":16")).unwrap();
        assert_eq!(
            check_config(dir_s),
            Err(LoadError::DrafterConfigUnexpected)
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
