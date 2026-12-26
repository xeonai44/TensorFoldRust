//! A Qwen checkpoint's rope: plain, or static YaRN from its config or
//! `--rope-yarn`, and the window that allows.
//!
//! Port of the host half of `zig/src/families/qwen3_5/cuda_rope.zig` (173
//! lines): `resolve`, `scaling`, `yarn` and the config-form tests.

use serde_json::{Map, Value};
use tensorfold_core::rope_config;
use tensorfold_core::rope_yarn;

use crate::cuda_sm110::{Rope, Yarn};

/// The rope base every admitted Qwen3.5/3.6 checkpoint declares.
///
/// Upstream: `cuda_rope.zig:6  pub const theta`.
pub const THETA: f64 = 10_000_000.0;

/// A resolved rope and its context ceiling (`cuda_rope.zig  Resolved`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resolved {
    pub rope: Rope,
    pub ceiling: usize,
}

fn positive(o: &Map<String, Value>, key: &str) -> Result<usize, crate::Error> {
    let Some(v) = o.get(key) else {
        return Err(crate::Error::BadQwenConfig);
    };
    let Some(n) = v.as_i64() else {
        return Err(crate::Error::BadQwenConfig);
    };
    if !(1..=i64::from(u32::MAX)).contains(&n) {
        return Err(crate::Error::BadQwenConfig);
    }
    Ok(n as usize)
}

fn value(v: &Value) -> Result<f64, crate::Error> {
    v.as_f64().ok_or(crate::Error::UnsupportedQwenRotary)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, crate::Error> {
    value(o.get(key).ok_or(crate::Error::UnsupportedQwenRotary)?)
}

fn yarn(factor: f64, trained: usize) -> Rope {
    let y = rope_yarn::yarn(THETA, factor, trained);
    let mut table = [0f32; 33];
    table[0] = y.scale;
    table[1..].copy_from_slice(&y.freq);
    Rope::Yarn(Yarn {
        factor,
        trained,
        table,
    })
}

/// The YaRN block, `None` for plain rope; anything outside transformers'
/// default formula is refused.
///
/// Upstream: `cuda_rope.zig:52  fn scaling`.
fn scaled_block(
    text: &Map<String, Value>,
    rope: &Map<String, Value>,
) -> Result<Option<Map<String, Value>>, crate::Error> {
    let from =
        rope_config::block(text, rope).map_err(|_| crate::Error::UnsupportedQwenRotary)?;
    let block = from.map;
    let older = from.legacy;
    let kind = match block.get("rope_type").or_else(|| block.get("type")) {
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(crate::Error::UnsupportedQwenRotary),
        None => {
            return if older {
                Err(crate::Error::UnsupportedQwenRotary)
            } else {
                Ok(None)
            };
        }
    };
    if kind == "default" && !older {
        return Ok(None);
    }
    if kind != "yarn" {
        return Err(crate::Error::UnsupportedQwenRotary);
    }
    for key in ["mscale", "mscale_all_dim", "attention_factor"] {
        if let Some(v) = block.get(key) {
            if !v.is_null() {
                return Err(crate::Error::UnsupportedQwenRotary);
            }
        }
    }
    for (key, want) in [("beta_fast", 32.0), ("beta_slow", 1.0)] {
        if let Some(v) = block.get(key) {
            if !v.is_null() && value(v)? != want {
                return Err(crate::Error::UnsupportedQwenRotary);
            }
        }
    }
    if let Some(v) = block.get("truncate") {
        if !v.is_null() && v.as_bool() != Some(true) {
            return Err(crate::Error::UnsupportedQwenRotary);
        }
    }
    Ok(Some(block))
}

/// The tower's rope and ceiling: its YaRN block (`rope_parameters` or
/// `rope_scaling`) or `flag`; both must name one factor.
///
/// Upstream: `cuda_rope.zig:18  pub fn resolve`.
///
/// # Errors
/// The config, scaling, factor and conflict refusals.
pub fn resolve(text: &Map<String, Value>, flag: Option<f64>) -> Result<Resolved, crate::Error> {
    let max = positive(text, "max_position_embeddings")?;
    let Some(rope) = text.get("rope_parameters").and_then(Value::as_object) else {
        return Err(crate::Error::BadQwenConfig);
    };
    if let Some(f) = flag {
        if !f.is_finite() || f < 1.0 {
            return Err(crate::Error::UnsupportedQwenRotary);
        }
    }
    if let Some(y) = scaled_block(text, rope)? {
        let factor = number(&y, "factor")?;
        let trained = positive(&y, "original_max_position_embeddings")?;
        if factor <= 1.0 || trained as f64 * factor != max as f64 {
            return Err(crate::Error::UnsupportedQwenRotary);
        }
        if let Some(f) = flag
            && f != factor
        {
            return Err(crate::Error::UnsupportedQwenRotary);
        }
        return Ok(Resolved {
            rope: yarn(factor, trained),
            ceiling: max,
        });
    }
    let Some(f) = flag else {
        return Ok(Resolved {
            rope: Rope::Plain,
            ceiling: max,
        });
    };
    if f == 1.0 {
        return Ok(Resolved {
            rope: Rope::Plain,
            ceiling: max,
        });
    }
    let ceiling = max as f64 * f;
    if ceiling != ceiling.floor() || ceiling > f64::from(u32::MAX) {
        return Err(crate::Error::UnsupportedQwenRotary);
    }
    Ok(Resolved {
        rope: yarn(f, max),
        ceiling: ceiling as usize,
    })
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;

    fn object(text: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(text)
            .expect("JSON")
            .as_object()
            .expect("object")
            .clone()
    }

    const PLAIN_TEXT: &str = r#"{"max_position_embeddings":262144,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}}"#;
    /// The text_config SGLang's extend-qwen3.6-35b-a3b-nvfp4-context-1m mod stages.
    const SGLANG_TEXT: &str = r#"{"max_position_embeddings":1048576,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144}}"#;

    /// Mirrors `cuda_rope.zig:102  test "the downloaded config with --rope-yarn 4 and SGLang's staged 1M config resolve to one rope and ceiling"`.
    #[test]
    fn the_downloaded_config_with_rope_yarn_4_and_sglang_staged_1m_resolve_to_one_rope_and_ceiling() {
        let plain = object(PLAIN_TEXT);
        let staged = object(SGLANG_TEXT);
        let r0 = resolve(&plain, None).unwrap();
        assert!(matches!(r0.rope, Rope::Plain) && r0.ceiling == 262_144);
        assert!(matches!(resolve(&plain, Some(1.0)).unwrap().rope, Rope::Plain));
        let r1 = resolve(&plain, Some(4.0)).unwrap();
        let r2 = resolve(&staged, None).unwrap();
        let r3 = resolve(&staged, Some(4.0)).unwrap();
        for r in [r1, r2, r3] {
            assert_eq!(1_048_576, r.ceiling);
            let Rope::Yarn(y) = r.rope else {
                panic!("yarn");
            };
            assert_eq!(262_144, y.trained);
            assert_eq!(4.0, y.factor);
            let want = rope_yarn::yarn(THETA, 4.0, 262_144);
            assert_eq!(want.scale, y.table[0]);
            assert_eq!(want.freq, y.table[1..]);
        }
        assert_eq!(
            Err(crate::Error::UnsupportedQwenRotary),
            resolve(&staged, Some(2.0)).map(|_| ())
        );
        for bad in [0.5, 0.0, -4.0, f64::INFINITY, f64::NAN, 1.000_000_1] {
            assert_eq!(
                Err(crate::Error::UnsupportedQwenRotary),
                resolve(&plain, Some(bad)).map(|_| ())
            );
        }
    }

    /// Mirrors `cuda_rope.zig:124  test "a YaRN block outside transformers' default formula, or naming another scaling, is refused by name"`.
    #[test]
    fn a_yarn_block_outside_transformers_default_formula_is_refused() {
        let cases: [(&str, &str); 11] = [
            ("\"factor\":4.0", "\"factor\":2.0"),
            ("\"factor\":4.0", "\"factor\":1.0"),
            ("\"factor\":4.0,", ""),
            ("\"factor\":4.0", "\"factor\":4.0,\"mscale\":1.0"),
            ("\"factor\":4.0", "\"factor\":4.0,\"mscale_all_dim\":1.0"),
            ("\"factor\":4.0", "\"factor\":4.0,\"attention_factor\":1.2"),
            ("\"factor\":4.0", "\"factor\":4.0,\"beta_fast\":16"),
            ("\"factor\":4.0", "\"factor\":4.0,\"beta_slow\":2"),
            ("\"factor\":4.0", "\"factor\":4.0,\"truncate\":false"),
            ("\"rope_type\":\"yarn\"", "\"rope_type\":\"dynamic\""),
            ("\"rope_type\":\"yarn\"", "\"rope_type\":\"longrope\""),
        ];
        for (from, to) in cases {
            let text = SGLANG_TEXT.replace(from, to);
            assert_eq!(
                Err(crate::Error::UnsupportedQwenRotary),
                resolve(&object(&text), None).map(|_| ()),
                "{to}"
            );
        }
        let spelled = SGLANG_TEXT.replace(
            "\"factor\":4.0",
            "\"factor\":4.0,\"beta_fast\":32,\"beta_slow\":1,\"truncate\":true,\"mscale\":null",
        );
        assert_eq!(
            Ok(1_048_576usize),
            resolve(&object(&spelled), None).map(|r| r.ceiling)
        );
        let old = r#"{"max_position_embeddings":1048576,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25},"rope_scaling":{"type":"yarn","factor":4,"original_max_position_embeddings":262144}}"#;
        let r = resolve(&object(old), None).unwrap();
        let Rope::Yarn(y) = r.rope else {
            panic!("yarn");
        };
        assert_eq!(4.0, y.factor);
        let odd = r#"{"max_position_embeddings":262144,"rope_parameters":{"rope_theta":10000000},"rope_scaling":{"type":"default"}}"#;
        assert_eq!(
            Err(crate::Error::UnsupportedQwenRotary),
            resolve(&object(odd), None).map(|_| ())
        );
    }
}
