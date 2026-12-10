//! ModelOpt checkpoint metadata.
//!
//! Port of `zig/src/core/modelopt.zig`: the `Why` reason record the format
//! readers fill, the recipe set, the per-module recipe classification and the
//! checkpoint's recipe admission.

use serde_json::{Map, Value};

/// The NVFP4 group and this engine's own csf0 group (modelopt.zig:9-11).
pub const NVFP4_GROUP: i64 = 16;
pub const CSF0_GROUP: i64 = 32;

/// A MIXED_PRECISION module's recipe, as this engine reads it (the
/// activations stay bf16 whatever the recipe names) (modelopt.zig:14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Recipe {
    /// NVFP4: FP4 weights, an e4m3 scale every 16 inputs, a global scale.
    Nvfp4,
    /// NVFP4 whose block scales are csf_32x2_v1.
    Nvfp4Csf,
    /// NVFP4 with an e4m3 scale every 32 inputs: csf0_v1's row base plus
    /// 4-bit offset.
    Nvfp4Csf0,
    /// NVFP4_NZ5: csf0's layout, its code 0b1000 read as +5 in place of -0.
    Nvfp4Nz5,
    /// W4A16_NVFP4: NVFP4 weights without an input scale.
    W4a16Nvfp4,
    /// MXFP8: e4m3 weights, a UE8M0 scale every 32 inputs.
    Mxfp8,
    /// FP8_PB_WO: e4m3 weights, an f32 scale every 128 x 128 block.
    Fp8PbWo,
    /// FP8: e4m3 weights under one f32 weight_scale.
    Fp8,
}

/// The modules a MIXED_PRECISION checkpoint quantizes and their recipes
/// (modelopt.zig:34 Recipes; the arena is Rust's own).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recipes {
    pub modules: std::collections::HashMap<String, Recipe>,
    pub mixed: bool,
}

impl Recipes {
    /// The recipe of `name`, a module or one of its tensors: the longest
    /// declared module it is or lies under (modelopt.zig:41 of).
    pub fn of(&self, name: &str) -> Option<Recipe> {
        let mut n = name;
        loop {
            if let Some(r) = self.modules.get(n) {
                return Some(*r);
            }
            n = &n[..n.rfind('.')?];
        }
    }

    /// Whether a declared module's recipe is `recipe` (modelopt.zig:50 has).
    pub fn has(&self, recipe: Recipe) -> bool {
        self.modules.values().any(|r| *r == recipe)
    }
}

/// Why the admission refused (modelopt.zig's own set plus a parse).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotModelOpt,
    UnsupportedQuant,
    Json,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotModelOpt => "NotModelOpt",
            Error::UnsupportedQuant => "UnsupportedQuant",
            Error::Json => "Json",
        })
    }
}

impl std::error::Error for Error {}

/// The config's `quantization_config` (top level, else text_config's) when it is ModelOpt's
/// (modelopt.zig:200 block).
fn block(root: &Value) -> Option<&Map<String, Value>> {
    let top = object(Some(root))?;
    for source in [Some(top), object(top.get("text_config"))] {
        let Some(source) = source else { continue };
        let Some(q) = object(source.get("quantization_config")) else {
            continue;
        };
        if text(q.get("quant_method"))
            .unwrap_or("")
            .eq_ignore_ascii_case("modelopt")
        {
            return Some(q);
        }
    }
    None
}

/// A single format this engine reads as stored (modelopt.zig:78 singleFormat).
fn single_format(algo: &str, q: &Map<String, Value>, why: &mut Why) -> Result<(), Error> {
    if algo.eq_ignore_ascii_case("FP8") {
        return Ok(());
    }
    // the grouped FP8 formats are named MXFP8 and FP8_PB_WO and stay refusals by module
    nvfp4(q, why)
}

/// The NVFP4 check: quant_algo NVFP4, every config group 4-bit floats in groups of 16
/// (modelopt.zig:172 nvfp4).
fn nvfp4(q: &Map<String, Value>, why: &mut Why) -> Result<(), Error> {
    let algo = text(q.get("quant_algo")).unwrap_or("");
    if !algo.eq_ignore_ascii_case("NVFP4") {
        let named = if !algo.is_empty() {
            algo
        } else {
            "without quant_algo"
        };
        why.set(format!(
            "ModelOpt {named}: this engine reads ModelOpt NVFP4 (nvidia/GLM-5.3-Flash-NVFP4's layout)"
        ));
        return Err(Error::UnsupportedQuant);
    }
    let Some(groups) = object(q.get("config_groups")) else {
        why.set("ModelOpt NVFP4 without config_groups");
        return Err(Error::UnsupportedQuant);
    };
    for (name, g) in groups {
        let w = object(Some(g)).and_then(|o| object(o.get("weights")));
        let bits = w.and_then(|o| int(o.get("num_bits")));
        let size = w.and_then(|o| int(o.get("group_size")));
        let kind = w.and_then(|o| text(o.get("type"))).unwrap_or("");
        if bits != Some(4) || size != Some(NVFP4_GROUP) || kind != "float" {
            why.set(format!(
                "ModelOpt NVFP4 group {name}: weights {}-bit {kind} in groups of {}, expected 4-bit float in groups of 16",
                bits.map_or("null".to_owned(), |b| b.to_string()),
                size.map_or("null".to_owned(), |n| n.to_string())
            ));
            return Err(Error::UnsupportedQuant);
        }
    }
    Ok(())
}

/// The checkpoint's single stored format admitted (modelopt.zig:85 admit).
///
/// # Errors
/// [`Error::NotModelOpt`] without a ModelOpt block, or the format's refusal.
pub fn admit(config_json: &str, why: &mut Why) -> Result<(), Error> {
    let root: Value = serde_json::from_str(config_json).map_err(|_| Error::Json)?;
    let Some(q) = block(&root) else {
        why.set("config.json has no ModelOpt quantization_config");
        return Err(Error::NotModelOpt);
    };
    single_format(text(q.get("quant_algo")).unwrap_or(""), q, why)
}

/// The checkpoint's recipes admitted (modelopt.zig:97 admitRecipes).
///
/// # Errors
/// [`Error::NotModelOpt`] without a ModelOpt block, or a format or module the
/// engine does not read.
pub fn admit_recipes(config_json: &str, why: &mut Why) -> Result<Recipes, Error> {
    let root: Value = serde_json::from_str(config_json).map_err(|_| Error::Json)?;
    let Some(q) = block(&root) else {
        why.set("config.json has no ModelOpt quantization_config");
        return Err(Error::NotModelOpt);
    };
    let mut r = Recipes::default();
    let single = text(q.get("quant_algo")).unwrap_or("");
    if !single.eq_ignore_ascii_case("MIXED_PRECISION") {
        single_format(single, q, why)?;
        return Ok(r);
    }
    r.mixed = true;
    let Some(layers) = object(q.get("quantized_layers")) else {
        why.set("ModelOpt MIXED_PRECISION without quantized_layers");
        return Err(Error::UnsupportedQuant);
    };
    for (name, value) in layers {
        let Some(recipe) = recipe_of(object(Some(value))) else {
            let algo = match object(Some(value)) {
                Some(o) => text(o.get("quant_algo"))
                    .unwrap_or("no quant_algo")
                    .to_owned(),
                None => "no recipe".to_owned(),
            };
            why.set(format!(
                "ModelOpt MIXED_PRECISION {name}: {algo} as declared is not a recipe this engine reads"
            ));
            return Err(Error::UnsupportedQuant);
        };
        r.modules.insert(name.clone(), recipe);
    }
    Ok(r)
}

pub fn object(v: Option<&Value>) -> Option<&Map<String, Value>> {
    v?.as_object()
}

pub fn text(v: Option<&Value>) -> Option<&str> {
    v?.as_str()
}

pub fn int(v: Option<&Value>) -> Option<i64> {
    v?.as_i64()
}

/// `v` is the JSON array `[rows, cols]` (modelopt.zig:160 pair).
pub fn pair(v: Option<&Value>, rows: i64, cols: i64) -> bool {
    let Some(Value::Array(items)) = v else {
        return false;
    };
    items.len() == 2 && int(Some(&items[0])) == Some(rows) && int(Some(&items[1])) == Some(cols)
}

/// A `quantized_layers` entry as a recipe this engine reads, its group,
/// block and scale encoding included; else none (modelopt.zig:131 recipeOf).
pub fn recipe_of(entry: Option<&Map<String, Value>>) -> Option<Recipe> {
    let o = entry?;
    let algo = text(o.get("quant_algo"))?;
    let group = o.get("group_size");
    let blocks = o.get("weight_block_size");
    let encoding = o.get("weight_scale_encoding");
    let map = o.get("code_map");
    let matches = |name: &str| algo.eq_ignore_ascii_case(name);
    if matches("NVFP4_NZ5") {
        let named = map.is_none() || text(map).unwrap_or("") == "e2m1_nz5";
        let csf0 = text(encoding).unwrap_or("") == "csf0_v1";
        return (named && csf0 && int(group) == Some(CSF0_GROUP) && blocks.is_none())
            .then_some(Recipe::Nvfp4Nz5);
    }
    // a code map beside any other recipe: refused, not its values read as E2M1's
    if map.is_some() {
        return None;
    }
    if matches("NVFP4") && text(encoding).unwrap_or("") == "csf0_v1" {
        return (int(group) == Some(CSF0_GROUP) && blocks.is_none()).then_some(Recipe::Nvfp4Csf0);
    }
    if matches("NVFP4") || matches("W4A16_NVFP4") {
        if int(group) != Some(NVFP4_GROUP) || blocks.is_some() {
            return None;
        }
        if matches("W4A16_NVFP4") {
            return encoding.is_none().then_some(Recipe::W4a16Nvfp4);
        }
        if encoding.is_none() {
            return Some(Recipe::Nvfp4);
        }
        return (text(encoding).unwrap_or("") == "csf_32x2_v1").then_some(Recipe::Nvfp4Csf);
    }
    if encoding.is_some() {
        return None;
    }
    if matches("MXFP8") {
        if group.is_none() && blocks.is_none() {
            return None;
        }
        return ((group.is_none() || int(group) == Some(32))
            && (blocks.is_none() || pair(blocks, 1, 32)))
        .then_some(Recipe::Mxfp8);
    }
    if matches("FP8_PB_WO") {
        return (group.is_none() && pair(blocks, 128, 128)).then_some(Recipe::Fp8PbWo);
    }
    if matches("FP8") {
        return (group.is_none() && blocks.is_none()).then_some(Recipe::Fp8);
    }
    None
}

/// A refusal's reason, kept for the log or the error (upstream
/// modelopt.zig:61 Why).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Keep the reason, cut short if it is long (upstream's fixed 320-byte
    /// buffer).
    pub fn set(&mut self, text: impl Into<String>) {
        let text = text.into();
        let mut end = text.len().min(320);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        self.text = text[..end].to_string();
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reason_is_kept_and_cut_at_its_bound() {
        let mut w = Why::default();
        w.set("short");
        assert_eq!(w.text(), "short");
        w.set("x".repeat(400));
        assert_eq!(w.text().len(), 320);
        // a multi-byte character at the bound is not split
        w.set("é".repeat(200));
        assert!(w.text().len() <= 320 && w.text().chars().all(|c| c == 'é'));
    }

    fn entry(text: &str) -> Map<String, Value> {
        serde_json::from_str(text).expect("the walk passes JSON")
    }

    /// Each algorithm's group, block and encoding decides its recipe, and a
    /// code map beside a non-NZ5 algorithm refuses (modelopt.zig:131).
    #[test]
    fn the_recipe_classification_reads_every_algorithm() {
        let cases = [
            (
                r#"{"quant_algo": "NVFP4_NZ5", "group_size": 32, "weight_scale_encoding": "csf0_v1", "code_map": "e2m1_nz5"}"#,
                Some(Recipe::Nvfp4Nz5),
            ),
            (
                r#"{"quant_algo": "NVFP4_NZ5", "group_size": 32, "weight_scale_encoding": "csf0_v1"}"#,
                Some(Recipe::Nvfp4Nz5),
            ),
            (
                r#"{"quant_algo": "NVFP4_NZ5", "group_size": 16, "weight_scale_encoding": "csf0_v1"}"#,
                None,
            ),
            (
                r#"{"quant_algo": "NVFP4", "group_size": 16, "code_map": "e2m1"}"#,
                None,
            ),
            (
                r#"{"quant_algo": "NVFP4", "group_size": 32, "weight_scale_encoding": "csf0_v1"}"#,
                Some(Recipe::Nvfp4Csf0),
            ),
            (
                r#"{"quant_algo": "NVFP4", "group_size": 16}"#,
                Some(Recipe::Nvfp4),
            ),
            (
                r#"{"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1"}"#,
                Some(Recipe::Nvfp4Csf),
            ),
            (
                r#"{"quant_algo": "W4A16_NVFP4", "group_size": 16}"#,
                Some(Recipe::W4a16Nvfp4),
            ),
            (
                r#"{"quant_algo": "MXFP8", "weight_block_size": [1, 32]}"#,
                Some(Recipe::Mxfp8),
            ),
            (r#"{"quant_algo": "MXFP8"}"#, None),
            (
                r#"{"quant_algo": "FP8_PB_WO", "weight_block_size": [128, 128]}"#,
                Some(Recipe::Fp8PbWo),
            ),
            (r#"{"quant_algo": "FP8_PB_WO"}"#, None),
            (r#"{"quant_algo": "FP8"}"#, Some(Recipe::Fp8)),
            (r#"{"quant_algo": "FP8", "group_size": 16}"#, None),
            (r#"{"quant_algo": "INT4"}"#, None),
        ];
        for (text, want) in cases {
            assert_eq!(recipe_of(Some(&entry(text))), want, "{text}");
        }
        assert_eq!(recipe_of(None), None);
    }

    /// A module's lookup walks up its dotted name.
    #[test]
    fn a_recipe_lookup_walks_up_the_module_path() {
        let mut r = Recipes::default();
        r.modules.insert("model.layers.0".into(), Recipe::Nvfp4);
        r.modules.insert("model.layers.0.mlp".into(), Recipe::Mxfp8);
        assert_eq!(
            r.of("model.layers.0.mlp.gate_proj.weight"),
            Some(Recipe::Mxfp8)
        );
        assert_eq!(r.of("model.layers.0.self_attn.q_proj"), Some(Recipe::Nvfp4));
        assert_eq!(r.of("model.layers.1.mlp"), None);
        assert!(r.has(Recipe::Nvfp4));
        assert!(!r.has(Recipe::Fp8));
    }

    /// Other ModelOpt formats, and configs without ModelOpt, are refused by
    /// name (upstream modelopt.zig:239).
    #[test]
    fn other_formats_and_missing_blocks_are_refused_by_name() {
        let refused = |json: &str, want: Error, word: &str| {
            let mut why = Why::default();
            assert_eq!(admit(json, &mut why), Err(want), "{json}");
            assert!(why.text().contains(word), "{json}: {}", why.text());
        };
        refused(r#"{"text_config": {}}"#, Error::NotModelOpt, "no ModelOpt");
        refused(
            r#"{"quantization_config": {"quant_method": "exl3"}}"#,
            Error::NotModelOpt,
            "no ModelOpt",
        );
        refused(
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}"#,
            Error::UnsupportedQuant,
            "MIXED_PRECISION",
        );
        refused(
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups": {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 32}}}}}"#,
            Error::UnsupportedQuant,
            "groups of 32",
        );
        // the text tower's lowercase nvfp4 at group 16 is admitted
        let mut why = Why::default();
        admit(
            r#"{"text_config": {"quantization_config": {"quant_method": "modelopt", "quant_algo": "nvfp4", "config_groups": {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}}"#,
            &mut why,
        )
        .unwrap();
    }

    /// A mixed-precision table admits its named modules and refuses one no
    /// recipe names (modelopt.zig:97).
    #[test]
    fn a_mixed_precision_table_admits_its_named_modules() {
        let json = r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "layers.0.mlp": {"quant_algo": "NVFP8", "group_size": 16},
                "layers.0.mlp.up": {"quant_algo": "MXFP8", "weight_block_size": [1, 32]}
            }}}"#;
        let json = json.replace("NVFP8", "NVFP4");
        let mut why = Why::default();
        let r = admit_recipes(&json, &mut why).unwrap();
        assert!(r.mixed);
        assert_eq!(r.of("layers.0.mlp.down"), Some(Recipe::Nvfp4));
        assert_eq!(r.of("layers.0.mlp.up.weight"), Some(Recipe::Mxfp8));
        // one no recipe names refuses, naming the module
        let bad = r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"layers.0.mlp": {"quant_algo": "INT4"}}}}"#;
        let mut why = Why::default();
        assert_eq!(
            admit_recipes(bad, &mut why).err(),
            Some(Error::UnsupportedQuant)
        );
        assert!(why.text().contains("layers.0.mlp"));
        // a mixed table without its layers refuses
        let none = r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}"#;
        let mut why = Why::default();
        assert_eq!(
            admit_recipes(none, &mut why).err(),
            Some(Error::UnsupportedQuant)
        );
    }
}
