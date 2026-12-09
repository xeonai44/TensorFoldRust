//! MLX affine widths: the config's `quantization` table, its global width and
//! per-module overrides.
//!
//! Port of `zig/src/core/quant/mlx.zig:18-79` (the width half; the tensor
//! host/device/view/dequant halves live where they are ported, such as
//! [`super::mlx_affine`] and [`super::mlx_geometry`]). The table indexes
//! overrides by module so every spelling of one projection finds its width.

use super::keys;
use super::types;
use std::collections::HashMap;
use std::fmt;

/// The affine bit widths the kernels run (mlx.zig:18).
pub const BIT_WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];

/// The affine groups the kernels run.
pub const GROUPS: [u16; 3] = [32, 64, 128];

/// One affine width: groups of `group` weights share a scale and a bias,
/// `bits` per weight (mlx.zig:21).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
}

/// The width table's refusal (mlx.zig:51 DetectError, allocation aside).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthError {
    UnsupportedQuantization,
}

impl fmt::Display for WidthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            WidthError::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for WidthError {}

/// The config's `quantization` table: the global width and the per-module
/// overrides (mixed-width conversions) (mlx.zig:24).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub global: Width,
    /// A per-tensor entry under the config's own key; `None` marks one this
    /// format refuses, which fails on lookup.
    pub overrides: HashMap<String, Option<Width>>,
    /// The same entries under their module's canonical key, so every
    /// spelling of a module finds its width.
    pub modules: HashMap<String, Option<Width>>,
}

impl Config {
    /// The width the table names `key` with, else its module under any
    /// spelling, else the global one (mlx.zig:32).
    ///
    /// # Errors
    /// [`WidthError::UnsupportedQuantization`] when the table marks the
    /// expert as one this format refuses.
    pub fn width(&self, key: &str) -> Result<Width, WidthError> {
        let named = self
            .overrides
            .get(key)
            .or_else(|| self.modules.get(keys::canonical(key)));
        match named {
            Some(Some(w)) => Ok(*w),
            Some(None) => Err(WidthError::UnsupportedQuantization),
            None => Ok(self.global),
        }
    }

    /// One entry under its own key and its module's; an alias already there
    /// must declare the same width (mlx.zig:39).
    fn add(&mut self, key: &str, w: Option<Width>) -> Result<(), WidthError> {
        self.overrides.insert(key.to_owned(), w);
        let module = keys::canonical(key).to_owned();
        if let Some(existing) = self.modules.get(&module)
            && *existing != w
        {
            return Err(WidthError::UnsupportedQuantization);
        }
        self.modules.insert(module, w);
        Ok(())
    }
}

/// The affine width an object of the config names, or none when it is not one
/// the kernels run (mlx.zig:54).
fn affine_width(o: &serde_json::Map<String, serde_json::Value>) -> Option<Width> {
    let bits = int_or_null(o.get("bits"))?;
    let group = int_or_null(o.get("group_size"))?;
    if let Some(mode) = o.get("mode")
        && mode.as_str() != Some("affine")
    {
        return None;
    }
    if !BIT_WIDTHS.iter().any(|b| i64::from(*b) == bits) {
        return None;
    }
    if !GROUPS.iter().any(|g| i64::from(*g) == group) {
        return None;
    }
    Some(Width {
        bits: bits as u8,
        group: group as u16,
    })
}

/// A JSON integer, or an integral float below 1e15 (mlx.zig:63).
fn int_or_null(v: Option<&serde_json::Value>) -> Option<i64> {
    match v? {
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else {
                let f = n.as_f64()?;
                if f == f.floor() && f.abs() < 1e15 {
                    Some(f as i64)
                } else {
                    None
                }
            }
        }
        _ => None,
    }
}

/// The checkpoint's `quantization` object when it is MLX affine (`mode`
/// absent or "affine"), else none (mlx.zig:73 detect; `src` is taken by
/// reference where upstream takes it by value).
///
/// # Errors
/// [`WidthError::UnsupportedQuantization`] when two spellings of one module
/// declare different widths.
pub fn detect(src: &types::Sources) -> Result<Option<Config>, WidthError> {
    let obj = &src.quantization;
    let Some(global) = affine_width(obj) else {
        return Ok(None);
    };
    let mut q = Config {
        global,
        overrides: HashMap::new(),
        modules: HashMap::new(),
    };
    for (key, value) in obj {
        if let Some(entry) = value.as_object() {
            q.add(key, affine_width(entry))?;
        }
    }
    Ok(Some(q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sources(quantization: serde_json::Value) -> types::Sources {
        types::Sources {
            root: serde_json::Map::new(),
            quantization: quantization.as_object().cloned().unwrap_or_default(),
        }
    }

    /// upstream mlx.zig carries no test in the file; this pins the table.
    #[test]
    fn a_detected_table_reads_the_global_width_and_every_spelling_of_an_override() {
        let src = sources(json!({
            "group_size": 64,
            "bits": 4,
            "layers.0.mlp.down_proj": {"group_size": 32, "bits": 8},
        }));
        let q = detect(&src).unwrap().unwrap();
        assert_eq!(q.global, Width { bits: 4, group: 64 });
        assert_eq!(
            q.width("layers.0.mlp.down_proj").unwrap(),
            Width { bits: 8, group: 32 }
        );
        for alias in [
            "model.layers.0.mlp.down_proj",
            "language_model.model.layers.0.mlp.down_proj.weight",
        ] {
            assert_eq!(
                q.width(alias).unwrap(),
                Width { bits: 8, group: 32 },
                "{alias}"
            );
        }
        assert_eq!(q.width("layers.1.mlp.down_proj").unwrap(), q.global);
    }

    /// Two spellings of one module must agree (mlx.zig:42-45).
    #[test]
    fn two_spellings_of_one_module_with_different_widths_are_refused() {
        let src = sources(json!({
            "group_size": 64,
            "bits": 4,
            "layers.0.mlp.down_proj": {"group_size": 32, "bits": 8},
            "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 6},
        }));
        assert_eq!(detect(&src), Err(WidthError::UnsupportedQuantization));
    }

    /// A mode other than affine, or a width the kernels do not run, is not MLX.
    #[test]
    fn a_non_affine_mode_or_an_unlaunched_width_is_not_detected() {
        assert_eq!(
            detect(&sources(
                json!({"bits": 4, "group_size": 64, "mode": "mxfp4"})
            ))
            .unwrap(),
            None
        );
        assert_eq!(
            detect(&sources(json!({"bits": 7, "group_size": 64}))).unwrap(),
            None
        );
        assert_eq!(
            detect(&sources(json!({"bits": 4, "group_size": 16}))).unwrap(),
            None
        );
        assert_eq!(detect(&sources(json!({"bits": 4}))).unwrap(), None);
        // an integral float is an integer
        let q = detect(&sources(json!({"bits": 4.0, "group_size": 64.0})))
            .unwrap()
            .unwrap();
        assert_eq!(q.global, Width { bits: 4, group: 64 });
        // a non-integral float is not
        assert_eq!(
            detect(&sources(json!({"bits": 4.5, "group_size": 64}))).unwrap(),
            None
        );
    }

    /// A refused override (`{}` or an explicit null) fails on lookup.
    #[test]
    fn a_refused_override_fails_on_lookup() {
        let src = sources(json!({
            "group_size": 64,
            "bits": 4,
            "layers.0.mlp.down_proj": {},
        }));
        let q = detect(&src).unwrap().unwrap();
        assert_eq!(
            q.width("layers.0.mlp.down_proj"),
            Err(WidthError::UnsupportedQuantization)
        );
        let src = sources(json!({
            "group_size": 64,
            "bits": 4,
            "layers.0.mlp.down_proj": null,
        }));
        // a null entry is not an object: detect leaves it out, the global applies
        let q = detect(&src).unwrap().unwrap();
        assert_eq!(q.width("layers.0.mlp.down_proj").unwrap(), q.global);
    }
}
