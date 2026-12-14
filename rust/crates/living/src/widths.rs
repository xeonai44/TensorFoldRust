//! Admission widths from the family descriptor and the checkpoint's
//! effective per-module affine settings.
//!
//! Port of `zig/src/living/widths.zig` (94 lines). serde_json stands in for
//! `std.json`.

use std::fmt;

use serde_json::{Map, Value};

use crate::families;
use crate::family::{Family, Quant};

/// A served matrix whose effective width differs from the family's writable
/// width.
///
/// Upstream: `widths.zig:7  pub const Mismatch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    pub name: String,
    pub quant: Quant,
}

/// Why the widths could not be read.
///
/// Upstream: `widths.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthsError {
    /// The family says nothing about its widths.
    NoWidthDescription,
    /// The config is not an affine quantization the port can read.
    BadConfig,
}

impl fmt::Display for WidthsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WidthsError::NoWidthDescription => f.write_str("no width description"),
            WidthsError::BadConfig => f.write_str("bad config"),
        }
    }
}

impl std::error::Error for WidthsError {}

/// The first served matrix whose effective width differs from the family's
/// writable width; invalid configs load later.
///
/// Upstream: `widths.zig:10  pub fn other`.
///
/// # Errors
/// A family without widths, or a config that is not an affine quantization.
pub fn other(f: Family, root: &Map<String, Value>) -> Result<Option<Mismatch>, WidthsError> {
    let names = f.widths.ok_or(WidthsError::NoWidthDescription)?;
    let o = families::scoped(f, root).ok_or(WidthsError::BadConfig)?;
    let q = quant_block(root).or_else(|| quant_block(o)).ok_or(WidthsError::BadConfig)?;
    if let Some(m) = q.get("mode") {
        if m.as_str() != Some("affine") {
            return Err(WidthsError::BadConfig);
        }
    }
    let global = width(
        q,
        Quant {
            bits: 0,
            group: 64,
        },
    )?;
    if global.bits == 0 || global.group == 0 {
        return Err(WidthsError::BadConfig);
    }
    if let Some(m) = matrix(f, q, global, names.embedding, false)? {
        return Ok(Some(m));
    }
    let kinds = families::kinds(f, o);
    for (i, kind) in kinds.iter().enumerate() {
        let members = match kind {
            b'M' => names.mamba,
            b'*' => names.attention,
            b'E' => names.expert,
            _ => return Err(WidthsError::BadConfig),
        };
        for member in members {
            let path = format!("{}{}.{}{}", f.names.layers, i, names.mixer, member);
            let residual = names.residuals.iter().any(|r| r == member);
            if let Some(m) = matrix(f, q, global, &path, residual)? {
                return Ok(Some(m));
            }
        }
    }
    matrix(f, q, global, names.head, false)
}

fn quant_block(o: &Map<String, Value>) -> Option<&Map<String, Value>> {
    for key in ["quantization", "quantization_config"] {
        if let Some(Value::Object(v)) = o.get(key) {
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn width(o: &Map<String, Value>, fallback: Quant) -> Result<Quant, WidthsError> {
    let bits = families::int_field(o, "bits").unwrap_or(fallback.bits as usize);
    let group = families::int_field(o, "group_size").unwrap_or(fallback.group);
    Ok(Quant {
        bits: u8::try_from(bits).map_err(|_| WidthsError::BadConfig)?,
        group: u16::try_from(group).map_err(|_| WidthsError::BadConfig)? as usize,
    })
}

fn matrix(
    f: Family,
    q: &Map<String, Value>,
    global: Quant,
    name: &str,
    residual: bool,
) -> Result<Option<Mismatch>, WidthsError> {
    let widths = f.widths.ok_or(WidthsError::NoWidthDescription)?;
    let mut got = global;
    for (key, v) in q {
        let mut path = key.as_str();
        for alias in widths.aliases {
            if let Some(rest) = path.strip_prefix(alias) {
                path = rest;
                break;
            }
        }
        if path != name {
            continue;
        }
        got = match v {
            Value::Bool(true) => global,
            Value::Bool(false) => {
                if residual {
                    f.quant
                } else {
                    return Err(WidthsError::BadConfig);
                }
            }
            Value::Object(o) => {
                if o.is_empty() {
                    return Err(WidthsError::BadConfig);
                }
                width(o, Quant { bits: 4, group: 64 })?
            }
            Value::Null => return Err(WidthsError::BadConfig),
            _ => got,
        };
    }
    if got.bits == f.quant.bits && got.group == f.quant.group {
        return Ok(None);
    }
    Ok(Some(Mismatch {
        name: name.to_string(),
        quant: got,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `widths.zig:71  test "Metal learner: effective widths use
    /// the descriptor, module defaults and served matrix order"`.
    #[test]
    fn the_effective_widths_follow_the_descriptor_and_config() {
        let root = json!({
            "hybrid_override_pattern": "ME*",
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "unread.module": { "bits": 8 },
                "backbone.layers.1.mixer.shared_experts.up_proj": { "bits": 8 }
            }
        });
        let mut root = root.as_object().unwrap().clone();
        let f = families::NEMOTRON_H;
        let bad = other(f, &root).expect("read").expect("a mismatch");
        assert_eq!(bad.name, "backbone.layers.1.mixer.shared_experts.up_proj");
        assert_eq!(bad.quant.bits, 8);
        root.get_mut("quantization")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(bad.name.clone(), Value::Bool(true));
        assert_eq!(other(f, &root), Ok(None));
        let mut changed = f;
        changed.quant = Quant { bits: 8, group: 32 };
        let mismatch = other(changed, &root).expect("read").expect("a mismatch");
        assert_eq!(mismatch.name, f.widths.unwrap().embedding);
        {
            let q = root.get_mut("quantization").unwrap().as_object_mut().unwrap();
            q.insert("bits".to_string(), json!(8));
            q.insert("group_size".to_string(), json!(32));
        }
        assert_eq!(other(changed, &root), Ok(None));
        // A module dict inherits affine defaults, rather than the
        // checkpoint's global width.
        root.get_mut("quantization")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(
                changed.widths.unwrap().head.to_string(),
                Value::Object(Map::new()),
            );
        assert_eq!(other(changed, &root), Err(WidthsError::BadConfig));
    }
}
