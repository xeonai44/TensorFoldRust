//! Resolve checkpoint affine formats and per-module aliases without
//! changing native words or floating metadata.
//!
//! Port of `zig/src/core/dflash_affine.zig` (144 lines).

use crate::quant::keys;
use serde_json::{Map, Value};

/// The affine refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashError {
    BadConfig,
    BadAffine,
    NotAffine,
    ConflictingAliases,
}

impl std::fmt::Display for DflashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DflashError::BadConfig => "BadConfig",
            DflashError::BadAffine => "BadAffine",
            DflashError::NotAffine => "NotAffine",
            DflashError::ConflictingAliases => "ConflictingAliases",
        })
    }
}

impl std::error::Error for DflashError {}

fn object(v: &Value) -> Result<&Map<String, Value>, DflashError> {
    v.as_object().ok_or(DflashError::BadConfig)
}

/// An affine width (upstream dflash_affine.zig:8 Spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub bits: u8,
    pub group_size: usize,
}

impl Spec {
    /// The admitted bit widths and group sizes (upstream
    /// dflash_affine.zig:12 check).
    pub fn check(&self) -> Result<(), DflashError> {
        if ![2u8, 3, 4, 5, 6, 8].contains(&self.bits) || ![32usize, 64, 128].contains(&self.group_size) {
            return Err(DflashError::BadAffine);
        }
        Ok(())
    }
}

fn spec(o: &Map<String, Value>, fallback: Option<u8>) -> Result<Spec, DflashError> {
    let bits = match o.get("bits") {
        Some(v) => {
            let n = v.as_i64().filter(|n| (0..=8).contains(n)).ok_or(DflashError::BadAffine)?;
            n as u8
        }
        None => fallback.ok_or(DflashError::BadAffine)?,
    };
    if ![2u8, 3, 4, 5, 6, 8].contains(&bits) {
        return Err(DflashError::BadAffine);
    }
    let group = match o.get("group_size") {
        Some(v) => {
            let n = v.as_i64().filter(|n| (0..=128).contains(n)).ok_or(DflashError::BadAffine)?;
            n as usize
        }
        None => 64,
    };
    if ![32usize, 64, 128].contains(&group) {
        return Err(DflashError::BadAffine);
    }
    if let Some(v) = o.get("mode") {
        if !v.is_null() && v.as_str() != Some("") && v.as_str() != Some("affine") {
            return Err(DflashError::BadAffine);
        }
    }
    Ok(Spec {
        bits,
        group_size: group,
    })
}

fn block(root: &Map<String, Value>) -> Result<Option<Map<String, Value>>, DflashError> {
    let text = match root.get("text_config") {
        Some(v) => object(v)?,
        None => root,
    };
    for o in [root, text] {
        for key in ["quantization", "quantization_config"] {
            if let Some(Value::Object(m)) = o.get(key) {
                if !m.is_empty() {
                    return Ok(Some(m.clone()));
                }
            }
        }
    }
    Ok(None)
}

/// A checkpoint's affine formats: the quantization block and the global width
/// (upstream dflash_affine.zig:45 Formats; the parsed document rides the owned
/// maps).
pub struct Formats {
    quant: Option<Map<String, Value>>,
    global: Option<Spec>,
}

impl Formats {
    /// Parse the config document and its affine declarations (upstream
    /// dflash_affine.zig:50 init).
    pub fn init(json: &str) -> Result<Formats, DflashError> {
        let doc: Value = serde_json::from_str(json).map_err(|_| DflashError::BadConfig)?;
        let root = object(&doc)?;
        let Some(q) = block(root)? else {
            return Ok(Formats {
                quant: None,
                global: None,
            });
        };
        if let Some(v) = q.get("quant_method") {
            if !v.is_null() && v.as_str() != Some("mlx") && v.as_str() != Some("affine") {
                return Err(DflashError::NotAffine);
            }
        }
        let global = spec(&q, None)?;
        Ok(Formats {
            quant: Some(q),
            global: Some(global),
        })
    }

    /// The width a module resolves to: the global one, a named override, or
    /// none (dense), with conflicting aliases refused (upstream
    /// dflash_affine.zig:68 resolve).
    pub fn resolve(&self, path: Option<&str>) -> Result<Option<Spec>, DflashError> {
        let Some(path) = path else {
            return Ok(self.global);
        };
        let wanted = keys::canonical(path);
        let Some(q) = &self.quant else {
            return Ok(None);
        };
        let mut matched = false;
        let mut found: Option<Spec> = None;
        for (key, v) in q {
            if keys::canonical(key) != wanted {
                continue;
            }
            let own: Option<Spec> = match v {
                Value::Bool(yes) => {
                    if *yes {
                        self.global
                    } else {
                        None
                    }
                }
                Value::Object(o) => {
                    if o.is_empty() {
                        None
                    } else {
                        Some(spec(o, Some(4))?)
                    }
                }
                _ => return Err(DflashError::BadAffine),
            };
            if matched && found != own {
                return Err(DflashError::ConflictingAliases);
            }
            found = own;
            matched = true;
        }
        Ok(if matched { found } else { self.global })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_formats_preserve_all_declared_bit_widths_and_groups() {
        // upstream dflash_affine.zig:90's test
        for bits in [2u8, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let json = format!(
                    "{{\"quantization\":{{\"bits\":{bits},\"group_size\":{group},\"mode\":\"affine\"}}}}"
                );
                let f = Formats::init(&json).unwrap();
                assert_eq!(
                    f.resolve(Some("model.layers.0.self_attn.q_proj")).unwrap(),
                    Some(Spec { bits, group_size: group })
                );
            }
        }
    }

    #[test]
    fn module_overrides_preserve_dense_and_mixed_native_formats() {
        // upstream dflash_affine.zig:101's test
        let f = Formats::init(
            "{\"quantization\":{\"bits\":8,\"layers.0.linear_attn.in_proj_a\":false,\"language_model.model.layers.0.linear_attn.in_proj_b\":{},\"model.layers.0.mlp.up_proj\":{\"group_size\":32}}}",
        )
        .unwrap();
        assert_eq!(
            f.resolve(Some("language_model.model.layers.0.linear_attn.in_proj_a.weight")).unwrap(),
            None
        );
        assert_eq!(f.resolve(Some("model.layers.0.linear_attn.in_proj_b")).unwrap(), None);
        assert_eq!(
            f.resolve(Some("model.layers.0.mlp.up_proj")).unwrap(),
            Some(Spec { bits: 4, group_size: 32 })
        );
        assert_eq!(
            f.resolve(None).unwrap(),
            Some(Spec { bits: 8, group_size: 64 })
        );
    }

    #[test]
    fn root_quantization_precedes_text_aliases_and_nested_metadata_is_accepted() {
        // upstream dflash_affine.zig:113's test
        let root = Formats::init(
            "{\"quantization\":{\"bits\":4},\"text_config\":{\"quantization_config\":{\"bits\":8}}}",
        )
        .unwrap();
        assert_eq!(root.resolve(None).unwrap().unwrap().bits, 4);
        let nested = Formats::init(
            "{\"text_config\":{\"quantization_config\":{\"bits\":6,\"group_size\":128}}}",
        )
        .unwrap();
        assert_eq!(
            nested.resolve(None).unwrap(),
            Some(Spec { bits: 6, group_size: 128 })
        );
    }

    #[test]
    fn conflicting_path_aliases_refuse_the_module() {
        // upstream dflash_affine.zig:122's test
        let f = Formats::init(
            "{\"quantization\":{\"bits\":4,\"model.layers.0.mlp.up_proj\":false,\"language_model.model.layers.0.mlp.up_proj\":true}}",
        )
        .unwrap();
        assert_eq!(
            f.resolve(Some("layers.0.mlp.up_proj")).err(),
            Some(DflashError::ConflictingAliases)
        );
    }

    #[test]
    fn unsupported_methods_and_malformed_native_affine_metadata_refuse() {
        // upstream dflash_affine.zig:128's test
        assert_eq!(
            Formats::init("{\"quantization\":{\"bits\":4,\"quant_method\":\"modelopt\"}}").err(),
            Some(DflashError::NotAffine)
        );
        for json in [
            "{\"quantization\":{\"bits\":7}}",
            "{\"quantization\":{\"bits\":true}}",
            "{\"quantization\":{\"bits\":4,\"group_size\":16}}",
            "{\"quantization\":{\"bits\":4,\"mode\":\"mxfp4\"}}",
        ] {
            assert_eq!(Formats::init(json).err(), Some(DflashError::BadAffine), "{json}");
        }
    }

    #[test]
    fn no_affine_metadata_remains_explicit_rather_than_guessing_four_bits() {
        // upstream dflash_affine.zig:139's test
        let f = Formats::init("{}").unwrap();
        assert_eq!(f.resolve(Some("lm_head")).unwrap(), None);
        assert_eq!(
            keys::canonical("model.language_model.model.layers.3.self_attn.q_proj.weight"),
            "layers.3.self_attn.q_proj"
        );
    }
}
