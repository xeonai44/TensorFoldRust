//! Static YaRN configuration parsing and frequency/scale computation for
//! Qwen27 / SenseNova-Loop.
//!
//! Port of `zig/src/families/qwen27/yarn.zig` (108 lines). Upstream's
//! `Rope.apply` populates the Metal `glue.Rope` descriptor; this crate's
//! `glue::Rope` is the partial host record without the YaRN fields, so
//! `apply` writes a small host [`RopeRecord`] carrying the same two fields.

use serde_json::{Map, Value};
use tensorfold_core::rope_yarn;

/// Upstream: `yarn.zig:7  pub const Yarn`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub trained: usize,
    pub scale: f32,
    pub freq: [f32; 32],
}

/// Upstream: `yarn.zig:14  pub const Rope`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rope {
    Plain,
    Yarn(Yarn),
}

/// The two YaRN fields `Rope.apply` populates on a descriptor
/// (upstream `glue.zig:31-32 yarn_scale` / `yarn_freq`, default 0).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RopeRecord {
    pub yarn_scale: f32,
    pub yarn_freq: [f32; 32],
}

impl Rope {
    /// Populate a descriptor's YaRN fields (leaves `yarn_scale == 0` for plain
    /// RoPE).
    ///
    /// Upstream: `yarn.zig:18  pub fn apply`.
    pub fn apply(self, base: RopeRecord) -> RopeRecord {
        let mut out = base;
        if let Rope::Yarn(y) = self {
            out.yarn_scale = y.scale;
            out.yarn_freq = y.freq;
        }
        out
    }
}

/// Upstream: `yarn.zig:30  pub const Resolved`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resolved {
    pub rope: Rope,
    pub ceiling: usize,
}

/// Upstream: `yarn.zig:32  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedRopeScaling,
    RopeYarnFactor,
    RopeYarnConflict,
    BadConfig,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedRopeScaling => "UnsupportedRopeScaling",
            Error::RopeYarnFactor => "RopeYarnFactor",
            Error::RopeYarnConflict => "RopeYarnConflict",
            Error::BadConfig => "BadConfig",
        })
    }
}

impl std::error::Error for Error {}

/// Resolve YaRN from `rope_parameters` / `rope_scaling` or `--rope-yarn`;
/// non-default YaRN params are refused.
///
/// Upstream: `yarn.zig:35  pub fn resolve`.
///
/// # Errors
/// The upstream refusals for a malformed scaling block or conflicting flag.
pub fn resolve(
    tower: &Map<String, Value>,
    root: &Map<String, Value>,
    rope_opt: Option<&Map<String, Value>>,
    theta: f64,
    max_pos: usize,
    flag: Option<f64>,
) -> Result<Resolved, Error> {
    if let Some(f) = flag {
        if !f.is_finite() || f < 1.0 {
            return Err(Error::RopeYarnFactor);
        }
    }
    let host = if tower.contains_key("rope_scaling") {
        tower
    } else {
        root
    };
    if let Some(lv) = host.get("rope_scaling") {
        match lv {
            Value::Null => {}
            Value::Object(lo) => return resolve_block(lo, true, theta, max_pos, flag),
            _ => return Err(Error::BadConfig),
        }
    }
    if let Some(ro) = rope_opt {
        return resolve_block(ro, false, theta, max_pos, flag);
    }
    apply_flag(theta, max_pos, flag)
}

fn resolve_block(
    block: &Map<String, Value>,
    older: bool,
    theta: f64,
    max_pos: usize,
    flag: Option<f64>,
) -> Result<Resolved, Error> {
    let Some(kind) = block.get("rope_type").or_else(|| block.get("type")) else {
        return if older {
            Err(Error::UnsupportedRopeScaling)
        } else {
            Ok(Resolved {
                rope: Rope::Plain,
                ceiling: max_pos,
            })
        };
    };
    let Some(kind) = kind.as_str() else {
        return Err(Error::UnsupportedRopeScaling);
    };
    if kind == "default" && !older {
        return apply_flag(theta, max_pos, flag);
    }
    if kind != "yarn" {
        return Err(Error::UnsupportedRopeScaling);
    }
    for key in ["mscale", "mscale_all_dim", "attention_factor"] {
        if let Some(v) = block.get(key) {
            if !v.is_null() {
                return Err(Error::UnsupportedRopeScaling);
            }
        }
    }
    for (key, want) in [("beta_fast", 32.0f64), ("beta_slow", 1.0f64)] {
        if let Some(v) = block.get(key) {
            if !v.is_null() && number(v)? != want {
                return Err(Error::UnsupportedRopeScaling);
            }
        }
    }
    if let Some(v) = block.get("truncate") {
        if !v.is_null() && v != &Value::Bool(true) {
            return Err(Error::UnsupportedRopeScaling);
        }
    }
    let factor = number(block.get("factor").ok_or(Error::UnsupportedRopeScaling)?)?;
    let tv = block
        .get("original_max_position_embeddings")
        .ok_or(Error::UnsupportedRopeScaling)?;
    let trained = match tv {
        Value::Number(n) => match n.as_i64() {
            Some(i) if (1..=i64::from(u32::MAX)).contains(&i) => i as usize,
            _ => return Err(Error::UnsupportedRopeScaling),
        },
        _ => return Err(Error::UnsupportedRopeScaling),
    };
    if factor == 1.0 && trained == max_pos {
        return apply_flag(theta, max_pos, flag);
    }
    if factor <= 1.0 || trained as f64 * factor != max_pos as f64 {
        return Err(Error::UnsupportedRopeScaling);
    }
    if let Some(f) = flag {
        if f != factor {
            return Err(Error::RopeYarnConflict);
        }
    }
    let y = rope_yarn::yarn(theta, factor, trained);
    Ok(Resolved {
        rope: Rope::Yarn(Yarn {
            factor,
            trained,
            scale: y.scale,
            freq: y.freq,
        }),
        ceiling: max_pos,
    })
}

fn apply_flag(theta: f64, max_pos: usize, flag: Option<f64>) -> Result<Resolved, Error> {
    let Some(f) = flag else {
        return Ok(Resolved {
            rope: Rope::Plain,
            ceiling: max_pos,
        });
    };
    if f == 1.0 {
        return Ok(Resolved {
            rope: Rope::Plain,
            ceiling: max_pos,
        });
    }
    let ceil = max_pos as f64 * f;
    if ceil != ceil.floor() || ceil > f64::from(u32::MAX) {
        return Err(Error::RopeYarnFactor);
    }
    let y = rope_yarn::yarn(theta, f, max_pos);
    Ok(Resolved {
        rope: Rope::Yarn(Yarn {
            factor: f,
            trained: max_pos,
            scale: y.scale,
            freq: y.freq,
        }),
        ceiling: ceil as usize,
    })
}

fn number(v: &Value) -> Result<f64, Error> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i as f64)
            } else if n.is_f64() {
                let x = n.as_f64().ok_or(Error::UnsupportedRopeScaling)?;
                if x.is_finite() {
                    Ok(x)
                } else {
                    Err(Error::UnsupportedRopeScaling)
                }
            } else {
                Err(Error::UnsupportedRopeScaling)
            }
        }
        _ => Err(Error::UnsupportedRopeScaling),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tensorfold_core::rope_config;

    /// Mirrors yarn.zig:92: SenseNova-Loop-9B 512K static YaRN (theta 1e7,
    /// factor 2 over 262144) matches core.rope_yarn.
    #[test]
    fn sensenova_loop_9b_512k_static_yarn_matches_core_rope_yarn() {
        let text = r#"{"max_position_embeddings":524288,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],
 "partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"yarn","factor":2.0,
 "original_max_position_embeddings":262144,"truncate":true}}"#;
        let parsed: Value = serde_json::from_str(text).unwrap();
        let t = parsed.as_object().unwrap();
        let rope = rope_config::params(t).unwrap();
        let r = resolve(t, t, rope, 10_000_000.0, 524_288, None).unwrap();
        assert_eq!(524_288, r.ceiling);
        let y = rope_yarn::yarn(10_000_000.0, 2.0, 262_144);
        match r.rope {
            Rope::Yarn(yarn) => {
                assert_eq!(y.scale, yarn.scale);
                assert_eq!(y.freq, yarn.freq);
            }
            Rope::Plain => panic!("expected YaRN"),
        }
        assert_eq!(
            Err(Error::RopeYarnConflict),
            resolve(t, t, rope, 10_000_000.0, 524_288, Some(4.0))
        );
    }

    /// Port-added: plain RoPE and the `--rope-yarn` flag's ceiling/factor
    /// rules, plus the block refusals.
    #[test]
    fn port_added_plain_flag_and_refusals() {
        let doc = json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e7}});
        let root = doc.as_object().unwrap();
        let rope = rope_config::params(root).unwrap();
        let r = resolve(root, root, rope, 1e7, 4096, None).unwrap();
        assert_eq!(Rope::Plain, r.rope);
        assert_eq!(4096, r.ceiling);
        let r = resolve(root, root, rope, 1e7, 4096, Some(2.0)).unwrap();
        assert_eq!(8192, r.ceiling);
        assert!(matches!(r.rope, Rope::Yarn(y) if y.factor == 2.0 && y.trained == 4096));
        assert_eq!(
            Err(Error::RopeYarnFactor),
            resolve(root, root, rope, 1e7, 4096, Some(0.5))
        );
        assert_eq!(
            Err(Error::RopeYarnFactor),
            resolve(root, root, rope, 1e7, 4096, Some(1.0001))
        );
        let r = resolve(root, root, rope, 1e7, 4096, Some(1.5)).unwrap();
        assert_eq!(6144, r.ceiling);
        let bad = json!({"rope_parameters": {"rope_type": "yarn", "factor": 2.0,
            "original_max_position_embeddings": 4096, "mscale": 1.0}});
        let b = bad.as_object().unwrap();
        let br = rope_config::params(b).unwrap();
        assert_eq!(
            Err(Error::UnsupportedRopeScaling),
            resolve(b, b, br, 1e7, 8192, None)
        );
        let mut rec = RopeRecord::default();
        assert_eq!(0.0, Rope::Plain.apply(rec).yarn_scale);
        rec.yarn_scale = 3.0;
        assert_eq!(3.0, Rope::Plain.apply(rec).yarn_scale);
        let r = resolve(root, root, rope, 1e7, 4096, Some(2.0)).unwrap();
        let applied = r.rope.apply(rec);
        assert_ne!(0.0, applied.yarn_scale);
        assert_eq!(rope_yarn::yarn(1e7, 2.0, 4096).freq, applied.yarn_freq);
    }
}
