//! Resolve checkpoint affine formats and per-module aliases without
//! changing native words or floating metadata.
//!
//! Port of `zig/src/families/qwen27/affine.zig` (150 lines).

use serde_json::{Map, Value};

use crate::config;

/// Why an affine block or module refused (upstream affine.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadAffine,
    NotAffine,
    ConflictingAliases,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadAffine => "bad affine metadata",
            Error::NotAffine => "the checkpoint's quant method is not affine",
            Error::ConflictingAliases => "conflicting path aliases",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One module's affine spec (upstream affine.zig:6  Spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub bits: u8,
    pub group_size: usize,
}

impl Spec {
    pub fn check(&self) -> Result<(), Error> {
        if ![2u8, 3, 4, 5, 6, 8].contains(&self.bits)
            || ![32usize, 64, 128].contains(&self.group_size)
        {
            return Err(Error::BadAffine);
        }
        Ok(())
    }
}

/// The module path without a weight suffix or a known prefix (upstream
/// affine.zig:14  canonical).
pub fn canonical(path: &str) -> &str {
    let mut p = path;
    if let Some(stripped) = p.strip_suffix(".weight") {
        p = stripped;
    }
    for prefix in [
        "model.language_model.",
        "language_model.",
        "text_model.",
        "model.",
    ] {
        if let Some(stripped) = p.strip_prefix(prefix) {
            p = stripped;
        }
    }
    p
}

fn spec(o: &Map<String, Value>, fallback: Option<u8>) -> Result<Spec, Error> {
    let bits = match o.get("bits") {
        Some(v) => {
            let Some(i) = v.as_i64() else {
                return Err(Error::BadAffine);
            };
            if !(0..=8).contains(&i) {
                return Err(Error::BadAffine);
            }
            i as u8
        }
        None => fallback.ok_or(Error::BadAffine)?,
    };
    if ![2u8, 3, 4, 5, 6, 8].contains(&bits) {
        return Err(Error::BadAffine);
    }
    let group = match o.get("group_size") {
        Some(v) => {
            let Some(i) = v.as_i64() else {
                return Err(Error::BadAffine);
            };
            if !(0..=128).contains(&i) {
                return Err(Error::BadAffine);
            }
            i as usize
        }
        None => 64,
    };
    if ![32usize, 64, 128].contains(&group) {
        return Err(Error::BadAffine);
    }
    if let Some(v) = o.get("mode") {
        let ok = v.is_null() || v.as_str().is_some_and(|s| s.is_empty() || s == "affine");
        if !ok {
            return Err(Error::BadAffine);
        }
    }
    Ok(Spec { bits, group_size: group })
}

fn block(root: &Map<String, Value>) -> Result<Option<Map<String, Value>>, Error> {
    let text = match root.get("text_config") {
        Some(v) => config::object_of(v).map_err(|_| Error::BadAffine)?,
        None => root,
    };
    for o in [root, text] {
        for key in ["quantization", "quantization_config"] {
            if let Some(v) = o.get(key) {
                if let Some(m) = v.as_object() {
                    if !m.is_empty() {
                        return Ok(Some(m.clone()));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// The parsed block, its quant map and the global spec (upstream
/// affine.zig:39  Formats).
pub struct Formats {
    #[allow(dead_code)] // the parsed tree the per-module aliases ride; upstream keeps it alive the same way
    parsed: Value,
    /// the quantization block's own map (the qualification walk iterates it)
    pub quant: Option<Map<String, Value>>,
    global: Option<Spec>,
}

impl Formats {
    pub fn init(json: &[u8]) -> Result<Formats, Error> {
        let parsed: Value = serde_json::from_slice(json).map_err(|_| Error::BadAffine)?;
        let root = config::object_of(&parsed).map_err(|_| Error::BadAffine)?;
        let q = block(root).map_err(|_| Error::BadAffine)?;
        if let Some(o) = &q {
            if let Some(v) = o.get("quant_method") {
                let ok = v.is_null()
                    || v.as_str().is_some_and(|s| s == "mlx" || s == "affine");
                if !ok {
                    return Err(Error::NotAffine);
                }
            }
            let global = spec(o, None).map_err(|_| Error::BadAffine)?;
            return Ok(Formats { parsed, quant: q, global: Some(global) });
        }
        Ok(Formats { parsed, quant: None, global: None })
    }

    /// The spec a module rides: the most specific alias wins, conflicting
    /// aliases refuse, no alias falls back to the global (upstream
    /// affine.zig:56  resolve).
    pub fn resolve(&self, path: Option<&str>) -> Result<Option<Spec>, Error> {
        let Some(wanted) = path.map(canonical) else {
            return Ok(self.global);
        };
        let Some(q) = &self.quant else {
            return Ok(None);
        };
        let mut matched = false;
        let mut found: Option<Spec> = None;
        for (key, v) in q {
            if canonical(key) != wanted {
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
                _ => return Err(Error::BadAffine),
            };
            if matched && found != own {
                return Err(Error::ConflictingAliases);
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

    /// Affine formats preserve all declared bit widths and groups
    /// (upstream's first test).
    #[test]
    fn the_formats_preserve_bits_and_groups() {
        for bits in [2u8, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let json = format!(
                    r#"{{"quantization":{{"bits":{bits},"group_size":{group},"mode":"affine"}}}}"#
                );
                let f = Formats::init(json.as_bytes()).unwrap();
                assert_eq!(
                    Some(Spec { bits, group_size: group }),
                    f.resolve(Some("model.layers.0.self_attn.q_proj")).unwrap()
                );
            }
        }
    }

    /// Module overrides preserve dense and mixed native formats (upstream's
    /// second test).
    #[test]
    fn the_module_overrides_pin() {
        let f = Formats::init(
            br#"{"quantization":{"bits":8,"layers.0.linear_attn.in_proj_a":false,
"language_model.model.layers.0.linear_attn.in_proj_b":{},"model.layers.0.mlp.up_proj":{"group_size":32}}}"#,
        )
        .unwrap();
        assert_eq!(
            None,
            f.resolve(Some("language_model.model.layers.0.linear_attn.in_proj_a.weight")).unwrap()
        );
        assert_eq!(
            None,
            f.resolve(Some("model.layers.0.linear_attn.in_proj_b")).unwrap()
        );
        assert_eq!(
            Some(Spec { bits: 4, group_size: 32 }),
            f.resolve(Some("model.layers.0.mlp.up_proj")).unwrap()
        );
        assert_eq!(Some(Spec { bits: 8, group_size: 64 }), f.resolve(None).unwrap());
    }

    /// Root quantization precedes text aliases and nested metadata is
    /// accepted (upstream's third test).
    #[test]
    fn the_root_precedes_text_aliases() {
        let root = Formats::init(
            br#"{"quantization":{"bits":4},"text_config":{"quantization_config":{"bits":8}}}"#,
        )
        .unwrap();
        assert_eq!(4, root.resolve(None).unwrap().unwrap().bits);
        let nested = Formats::init(
            br#"{"text_config":{"quantization_config":{"bits":6,"group_size":128}}}"#,
        )
        .unwrap();
        assert_eq!(
            Some(Spec { bits: 6, group_size: 128 }),
            nested.resolve(None).unwrap()
        );
    }

    /// Conflicting path aliases refuse the module (upstream's fourth
    /// test).
    #[test]
    fn the_conflicting_aliases_refuse() {
        let f = Formats::init(
            br#"{"quantization":{"bits":4,"model.layers.0.mlp.up_proj":false,"language_model.model.layers.0.mlp.up_proj":true}}"#,
        )
        .unwrap();
        assert!(matches!(
            f.resolve(Some("layers.0.mlp.up_proj")),
            Err(Error::ConflictingAliases)
        ));
    }

    /// Unsupported methods and malformed native affine metadata refuse
    /// (upstream's fifth test).
    #[test]
    fn the_unsupported_methods_refuse() {
        assert!(matches!(
            Formats::init(br#"{"quantization":{"bits":4,"quant_method":"modelopt"}}"#),
            Err(Error::NotAffine)
        ));
        for json in [
            r#"{"quantization":{"bits":7}}"#,
            r#"{"quantization":{"bits":true}}"#,
            r#"{"quantization":{"bits":4,"group_size":16}}"#,
            r#"{"quantization":{"bits":4,"mode":"mxfp4"}}"#,
        ] {
            assert!(matches!(Formats::init(json.as_bytes()), Err(Error::BadAffine)), "{json}");
        }
    }

    /// No affine metadata remains explicit rather than guessing four bits
    /// (upstream's sixth test).
    #[test]
    fn the_missing_metadata_stays_explicit() {
        let f = Formats::init(b"{}").unwrap();
        assert_eq!(None, f.resolve(Some("lm_head")).unwrap());
        assert_eq!(
            "layers.3.self_attn.q_proj",
            canonical("model.language_model.model.layers.3.self_attn.q_proj.weight")
        );
    }
}
