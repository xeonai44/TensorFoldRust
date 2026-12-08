//! Weight-only format declarations. Activations and caches remain
//! BF16/FP32 in every mode.
//!
//! Port of `zig/src/families/qwen4/quant.zig` (129 lines): the checkpoint's
//! quantization block parsed into a per-projection recipe, with every
//! unsupported shape refused by name.

use crate::fields::{self, Object, Problem, UnsupportedQwen4};
use tensorfold_core::quant::keys;

/// A weight-only format (upstream quant.zig:5 Format).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    Bf16,
    Mlx4,
    Mlx8,
    Fp8,
    Nvfp4,
}

/// One projection's recipe (upstream quant.zig:6 Recipe).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recipe {
    pub format: Format,
    pub group: usize,
}

/// The quantization block's reading mode (upstream quant.zig:9 mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Bf16,
    Mlx,
    Modelopt,
}

/// The parsed quantization block (upstream quant.zig:7 Config).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Config {
    pub block: Object,
    pub mode: Mode,
    pub default: Recipe,
}

impl Config {
    /// Every key of the block names a projection the model actually loads
    /// (the MLX metadata keys aside) (upstream quant.zig:12 validateUsed).
    /// The projections are the loaded tensors' names; a list, since the
    /// walk only ever asks membership by canonical form.
    pub fn validate_used(&self, projections: &[String], p: &mut Problem) -> Result<(), UnsupportedQwen4> {
        if self.mode == Mode::Bf16 {
            return Ok(());
        }
        let block = if self.mode == Mode::Modelopt {
            let Some(v) = self.block.get("quantized_layers") else {
                return Ok(());
            };
            fields::object(v, "quantized_layers", p)?
        } else {
            self.block.clone()
        };
        for name in block.keys() {
            if self.mode == Mode::Mlx && is_metadata(name) {
                continue;
            }
            if !has_canonical(projections, name) {
                return Err(p.reject(name));
            }
        }
        Ok(())
    }

    /// The recipe a named projection loads with (upstream quant.zig:24
    /// of).
    pub fn of(&self, name: &str, p: &mut Problem) -> Result<Recipe, UnsupportedQwen4> {
        if self.mode == Mode::Bf16 {
            return Ok(Recipe::default());
        }
        let wanted = keys::canonical(name);
        let block = if self.mode == Mode::Modelopt && self.block.get("quantized_layers").is_some() {
            fields::object(
                self.block.get("quantized_layers").expect("checked"),
                "quantized_layers",
                p,
            )?
        } else {
            self.block.clone()
        };
        let mut found: Option<Recipe> = None;
        for (key, value) in block.iter() {
            if keys::canonical(key) != wanted {
                continue;
            }
            let recipe = if self.mode == Mode::Mlx {
                match value {
                    serde_json::Value::Bool(b) => {
                        if *b {
                            self.default
                        } else {
                            Recipe::default()
                        }
                    }
                    _ => {
                        let o = fields::object(value, key, p)?;
                        if o.is_empty() {
                            Recipe::default()
                        } else {
                            mlx(&o, Some(4), p)?
                        }
                    }
                }
            } else {
                per_module(&fields::object(value, key, p)?, p)?
            };
            if let Some(prior) = found {
                if prior != recipe {
                    return Err(p.reject(key));
                }
            }
            found = Some(recipe);
        }
        if let Some(recipe) = found {
            return Ok(recipe);
        }
        if self.mode == Mode::Mlx || self.block.get("quantized_layers").is_some() {
            return Ok(self.default);
        }
        for key in ["ignore", "exclude_modules"] {
            if let Some(v) = self.block.get(key) {
                let Some(list) = v.as_array() else {
                    return Err(p.reject(key));
                };
                for item in list {
                    let Some(text) = item.as_str() else {
                        return Err(p.reject(key));
                    };
                    let s = keys::canonical(text);
                    if wanted == s
                        || (s.ends_with('*')
                            && !s.is_empty()
                            && wanted.starts_with(&s[..s.len() - 1]))
                    {
                        return Ok(Recipe::default());
                    }
                }
            }
        }
        Ok(self.default)
    }
}

/// An MLX block's recipe (upstream quant.zig:57 mlx): 4 or 8 bits, a
/// 32/64/128 group, the affine mode only.
fn mlx(o: &Object, default_bits: Option<usize>, p: &mut Problem) -> Result<Recipe, UnsupportedQwen4> {
    let bits = if o.get("bits").is_some() {
        fields::int(o, "bits", p)?
    } else {
        match default_bits {
            Some(b) => b,
            None => return Err(p.reject("quantization.bits")),
        }
    };
    if bits != 4 && bits != 8 {
        return Err(p.reject("quantization.bits"));
    }
    let group = fields::natural(o, "group_size", 64, p)?;
    if group != 32 && group != 64 && group != 128 {
        return Err(p.reject("quantization.group_size"));
    }
    if let Some(v) = o.get("mode") {
        if !v.is_null() && !fields::word(v, "") && !fields::word(v, "affine") {
            return Err(p.reject("quantization.mode"));
        }
    }
    Ok(Recipe {
        format: if bits == 4 { Format::Mlx4 } else { Format::Mlx8 },
        group,
    })
}

/// A modelopt block's recipe (upstream quant.zig:65 modelopt): raw scale
/// encoding, FP8 (no group) or NVFP4 (a 16 group).
fn modelopt(o: &Object, p: &mut Problem) -> Result<Recipe, UnsupportedQwen4> {
    if let Some(v) = o.get("weight_scale_encoding") {
        if !fields::word(v, "raw") {
            return Err(p.reject("weight_scale_encoding"));
        }
    }
    let Some(algo) = o.get("quant_algo") else {
        return Err(p.reject("quant_algo"));
    };
    if fields::word(algo, "FP8") {
        if let Some(v) = o.get("group_size") {
            if !v.is_null() && v.as_i64() != Some(0) {
                return Err(p.reject("group_size"));
            }
        }
        return Ok(Recipe {
            format: Format::Fp8,
            group: 0,
        });
    }
    if fields::word(algo, "NVFP4") || fields::word(algo, "W4A16_NVFP4") {
        let group = fields::natural(o, "group_size", 16, p)?;
        if group != 16 {
            return Err(p.reject("quantization_config.group_size"));
        }
        return Ok(Recipe {
            format: Format::Nvfp4,
            group: 16,
        });
    }
    Err(p.reject("quantization_config.quant_algo"))
}

/// Parse the quantization declarations from the root and text configs
/// (upstream quant.zig:80 parse). Only one non-empty block may declare;
/// activation quantization is refused.
pub fn parse(
    root: &Object,
    text: &Object,
    p: &mut Problem,
) -> Result<Config, UnsupportedQwen4> {
    let mut block: Option<Object> = None;
    for source in [root, text] {
        // When text and root are the same object, visit its declarations once.
        if block.is_some() && std::ptr::eq(source, root) {
            continue;
        }
        for key in ["quantization", "quantization_config"] {
            if let Some(v) = source.get(key) {
                if v.is_null() {
                    continue;
                }
                let o = fields::object(v, key, p)?;
                if o.is_empty() {
                    continue;
                }
                if block.is_some() {
                    return Err(p.reject("quantization"));
                }
                block = Some(o);
            }
        }
    }
    let Some(o) = block else {
        return Ok(Config::default());
    };
    for key in [
        "kv_cache_quant_algo",
        "activation_quantization",
        "activation_quant_algo",
    ] {
        if let Some(v) = o.get(key) {
            if !v.is_null() {
                return Err(p.reject(key));
            }
        }
    }
    let method = o.get("quant_method");
    if method.is_none()
        || method.is_some_and(|m| fields::word(m, "mlx"))
        || method.is_some_and(|m| fields::word(m, "affine"))
    {
        let default = mlx(&o, None, p)?;
        return Ok(Config {
            block: o,
            mode: Mode::Mlx,
            default,
        });
    }
    if !method.is_some_and(|m| fields::word(m, "modelopt")) {
        return Err(p.reject("quantization_config.quant_method"));
    }
    fields::known(
        &o,
        &[
            "quant_method",
            "quant_algo",
            "quantized_layers",
            "group_size",
            "weight_scale_encoding",
            "kv_cache_quant_algo",
            "activation_quantization",
            "activation_quant_algo",
            "ignore",
            "exclude_modules",
        ],
        p,
    )?;
    let Some(algo) = o.get("quant_algo") else {
        return Err(p.reject("quantization_config.quant_algo"));
    };
    if fields::word(algo, "MIXED_PRECISION") {
        let layers = fields::object(
            o.get("quantized_layers")
                .ok_or_else(|| p.reject("quantized_layers"))?,
            "quantized_layers",
            p,
        )?;
        for (key, value) in layers.iter() {
            per_module(&fields::object(value, key, p)?, p)?;
        }
        return Ok(Config {
            block: o,
            mode: Mode::Modelopt,
            default: Recipe::default(),
        });
    }
    let default = modelopt(&o, p)?;
    Ok(Config {
        block: o,
        mode: Mode::Modelopt,
        default,
    })
}

/// One per-module override (upstream quant.zig:115 perModule).
fn per_module(o: &Object, p: &mut Problem) -> Result<Recipe, UnsupportedQwen4> {
    fields::known(
        o,
        &["quant_algo", "group_size", "weight_scale_encoding"],
        p,
    )?;
    modelopt(o, p)
}

fn is_metadata(name: &str) -> bool {
    ["bits", "group_size", "mode", "quant_method"].contains(&name)
}

fn has_canonical(projections: &[String], name: &str) -> bool {
    let want = keys::canonical(name);
    projections
        .iter()
        .any(|known| keys::canonical(known) == want)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: serde_json::Value) -> Object {
        v.as_object().expect("an object").clone()
    }

    #[test]
    fn an_bf16_checkpoint_reads_no_block() {
        let mut p = Problem::new();
        let c = parse(&obj(json!({})), &obj(json!({})), &mut p).unwrap();
        assert_eq!(c.mode, Mode::Bf16);
        assert_eq!(c.of("layers.0.mlp.down_proj", &mut p), Ok(Recipe::default()));
    }

    #[test]
    fn an_mlx_block_parses_its_bits_and_group() {
        // upstream quant.zig:97's MLX path
        let mut p = Problem::new();
        let root = obj(json!({
            "quantization": {"bits": 4, "group_size": 64, "quant_method": "mlx"}
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.mode, Mode::Mlx);
        assert_eq!(c.default, Recipe { format: Format::Mlx4, group: 64 });
        // a projection's own override
        let root = obj(json!({
            "quantization": {"bits": 4, "group_size": 32, "layers.0.mlp.down_proj": {"bits": 8, "group_size": 128}}
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.of("model.layers.0.mlp.down_proj.weight", &mut p), Ok(Recipe { format: Format::Mlx8, group: 128 }));
        assert_eq!(c.of("layers.1.mlp.down_proj", &mut p), Ok(Recipe { format: Format::Mlx4, group: 32 }));
        // the ignore list falls back to bf16 in modelopt mode; the MLX
        // mode returns its default before it (upstream quant.zig:45)
        let root = obj(json!({
            "quantization": {"bits": 4, "ignore": ["layers.9.*"]}
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(
            c.of("layers.9.mlp.down_proj", &mut p),
            Ok(Recipe { format: Format::Mlx4, group: 64 })
        );
        let root = obj(json!({
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8", "ignore": ["layers.9.*"]}
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.of("layers.9.mlp.down_proj", &mut p), Ok(Recipe::default()));
        // the used check: every block key names a loaded projection
        let loaded = vec!["layers.0.mlp.down_proj".to_string()];
        let root = obj(json!({"quantization": {"bits": 4, "layers.0.mlp.down_proj": {}}}));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.validate_used(&loaded, &mut p), Ok(()));
        let root = obj(json!({"quantization": {"bits": 4, "ghost.proj": {}}}));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.validate_used(&loaded, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "ghost.proj");
    }

    #[test]
    fn a_modelopt_block_reads_fp8_nvfp4_and_mixed_precision() {
        // upstream quant.zig:102's modelopt path
        let mut p = Problem::new();
        let root = obj(json!({
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.mode, Mode::Modelopt);
        assert_eq!(c.default, Recipe { format: Format::Fp8, group: 0 });
        let root = obj(json!({
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.default, Recipe { format: Format::Nvfp4, group: 16 });
        // mixed precision: each layer validated, the default bf16
        let root = obj(json!({
            "quantization_config": {
                "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"layers.0.mlp.up_proj": {"quant_algo": "FP8"}}
            }
        }));
        let c = parse(&root, &root, &mut p).unwrap();
        assert_eq!(c.mode, Mode::Modelopt);
        assert_eq!(c.of("layers.0.mlp.up_proj", &mut p), Ok(Recipe { format: Format::Fp8, group: 0 }));
    }

    #[test]
    fn the_unsupported_shapes_refuse_by_name() {
        let mut p = Problem::new();
        // activation quantization
        let root = obj(json!({"quantization": {"bits": 4, "activation_quantization": "fp8"}}));
        assert_eq!(parse(&root, &root, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "activation_quantization");
        // two blocks
        let root = obj(json!({"quantization": {"bits": 4}, "quantization_config": {"bits": 8}}));
        assert_eq!(parse(&root, &root, &mut p), Err(UnsupportedQwen4));
        // a bad bits
        let root = obj(json!({"quantization": {"bits": 6}}));
        assert_eq!(parse(&root, &root, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "quantization.bits");
        // an unknown method
        let root = obj(json!({"quantization_config": {"quant_method": "gptq"}}));
        assert_eq!(parse(&root, &root, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "quantization_config.quant_method");
        // an unknown modelopt key
        let root = obj(json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8", "surprise": 1}}));
        assert_eq!(parse(&root, &root, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "surprise");
        // a bad nvfp4 group
        let root = obj(json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 32}}));
        assert_eq!(parse(&root, &root, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "quantization_config.group_size");
    }
}
