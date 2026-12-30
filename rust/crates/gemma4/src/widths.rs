//! Gemma 4's MLX affine width per module, read once from the config's
//! quantization table (oQ packs among them).
//!
//! Port of `families/gemma4/widths.zig` (223 lines).

use serde_json::{Map, Value};
pub use tensorfold_core::quant::mlx_widths::Width;
use tensorfold_core::quant::mlx_widths;
use tensorfold_core::quant::types::Sources;

use crate::config::{self, MAX_LAYERS};

/// The bits the lane projection and core affine_mm both read; the glue's
/// group sums are 64 wide (widths.zig:9).
pub const BIT_WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];
pub const GROUP: u16 = 64;
/// The width the reg lane kernel and the fused one-row prologues take
/// (widths.zig:12).
pub const FAST: Width = Width {
    bits: 4,
    group: GROUP,
};

/// A layer's linears, in the layer's MLX order (widths.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Module {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

pub const MODULE_NAMES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// Every module's width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Widths {
    pub layers: [[Width; MODULE_NAMES.len()]; MAX_LAYERS],
    /// The tied embedding and head.
    pub embed: Width,
    /// The tower's (and a quantized 12B's) embed_vision projection.
    pub vision: Width,
    /// The E-series' per-layer input linears and token table; none: stored as
    /// BF16 (the table says `false`).
    pub layer_gate: [Option<Width>; MAX_LAYERS],
    pub layer_project: [Option<Width>; MAX_LAYERS],
    pub model_project: Option<Width>,
    pub layer_table: Option<Width>,
}

impl Default for Widths {
    fn default() -> Self {
        Widths {
            layers: [[FAST; MODULE_NAMES.len()]; MAX_LAYERS],
            embed: FAST,
            vision: FAST,
            layer_gate: [Some(FAST); MAX_LAYERS],
            layer_project: [Some(FAST); MAX_LAYERS],
            model_project: Some(FAST),
            layer_table: Some(FAST),
        }
    }
}

impl Widths {
    /// A layer's module width (widths.zig:30).
    pub fn of(&self, layer: usize, m: Module) -> Width {
        self.layers[layer][m as usize]
    }

    /// Every linear at the fast width: the one-row windows may take the fused
    /// pipelines (widths.zig:35).
    pub fn all_fast(&self, layers: usize) -> bool {
        if self.embed != FAST || self.model_project != Some(FAST) || self.layer_table != Some(FAST)
        {
            return false;
        }
        for ((gate, project), layer) in self
            .layer_gate
            .iter()
            .zip(&self.layer_project)
            .zip(&self.layers)
            .take(layers)
        {
            if *gate != Some(FAST) || *project != Some(FAST) {
                return false;
            }
            if layer.iter().any(|x| *x != FAST) {
                return false;
            }
        }
        true
    }
}

/// The widths' refusals (widths.zig:43).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedGemmaQuantization,
    GemmaWidthNotRead,
    GemmaModuleUnquantized,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedGemmaQuantization => "UnsupportedGemmaQuantization",
            Error::GemmaWidthNotRead => "GemmaWidthNotRead",
            Error::GemmaModuleUnquantized => "GemmaModuleUnquantized",
        })
    }
}

impl std::error::Error for Error {}

/// Whether the family's kernels read `w` (widths.zig:46).
pub fn readable(w: Width) -> bool {
    w.group == GROUP && BIT_WIDTHS.contains(&w.bits)
}

/// Whether the key names one of the per-layer input linears or their token
/// table, the modules a table may leave BF16 (widths.zig:51).
fn per_layer_input(key: &str) -> bool {
    for m in [
        "per_layer_input_gate",
        "per_layer_projection",
        "per_layer_model_projection",
        "embed_tokens_per_layer",
    ] {
        if key == m || (key.ends_with(m) && key.as_bytes()[key.len() - m.len() - 1] == b'.') {
            return true;
        }
    }
    false
}

/// The width of a per-layer input module, none when the table marks it
/// `false` (or `{}`) under any spelling: BF16 (widths.zig:59).
fn optional(
    q: &mlx_widths::Config,
    quant: &Map<String, Value>,
    module: &str,
) -> Result<Option<Width>, Error> {
    for (k, v) in quant {
        let unquantized = v.as_bool() == Some(false) || v.as_object().is_some_and(|o| o.is_empty());
        if !unquantized
            || !(k == module
                || (k.ends_with(module) && k.as_bytes()[k.len() - module.len() - 1] == b'.'))
        {
            continue;
        }
        // another spelling of the module has a width
        if let Some(declared) = q.modules.get(module)
            && declared.is_some()
        {
            return Err(Error::UnsupportedGemmaQuantization);
        }
        return Ok(None);
    }
    named(q, module).map(Some)
}

/// Each module's width from `quant`; `global_values`: global layers have a
/// v_proj; `layer_input`: BF16 linears allowed (widths.zig:74).
///
/// # Errors
/// A module marked unquantized (unless a per-layer input), a table that is
/// not MLX affine, a width no kernel reads, or disagreeing spellings.
pub fn read(
    quant: &Map<String, Value>,
    layers: usize,
    layer_input: bool,
    global_values: bool,
) -> Result<Widths, Error> {
    for (k, v) in quant {
        if k == "bits" || k == "group_size" || k == "mode" {
            continue;
        }
        let empty_object = v.as_object().is_some_and(|o| o.is_empty());
        if (!v.is_object() || empty_object) && !(layer_input && per_layer_input(k)) {
            eprintln!(
                "gemma4: {k} is not a width table (false or {{}} marks a module unquantized); every linear is affine"
            );
            return Err(Error::GemmaModuleUnquantized);
        }
    }
    let q = mlx_widths::detect(&Sources {
        root: quant.clone(),
        quantization: quant.clone(),
    })
    .map_err(|_| Error::UnsupportedGemmaQuantization)?
    .ok_or(Error::UnsupportedGemmaQuantization)?;
    let mut w = Widths::default();
    for (i, layer) in w.layers.iter_mut().enumerate().take(layers) {
        for (mi, name) in MODULE_NAMES.iter().enumerate() {
            if config::global(i) && !global_values && mi == Module::V as usize {
                continue;
            }
            layer[mi] = named(&q, &format!("layers.{i}.{name}"))?;
        }
    }
    w.embed = named(&q, "embed_tokens")?;
    if layer_input {
        for i in 0..layers {
            w.layer_gate[i] = optional(&q, quant, &format!("layers.{i}.per_layer_input_gate"))?;
            w.layer_project[i] = optional(&q, quant, &format!("layers.{i}.per_layer_projection"))?;
        }
        w.model_project = optional(&q, quant, "per_layer_model_projection")?;
        w.layer_table = optional(&q, quant, "embed_tokens_per_layer")?;
    }
    w.vision = named(&q, "embed_vision.embedding_projection")?;
    Ok(w)
}

fn named(q: &mlx_widths::Config, key: &str) -> Result<Width, Error> {
    let w = q.width(key).map_err(|_| {
        eprintln!("gemma4: {key}'s width is not MLX affine bits 2-6 or 8");
        Error::GemmaWidthNotRead
    })?;
    if !readable(w) {
        eprintln!(
            "gemma4: {key} is {}-bit in groups of {}; the kernels read bits 2-6 and 8 in groups of 64",
            w.bits, w.group
        );
        return Err(Error::GemmaWidthNotRead);
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(text: &str) -> Result<Widths, Error> {
        let parsed: Value = serde_json::from_str(text).unwrap();
        read(parsed.as_object().unwrap(), 12, false, false)
    }

    fn table_e(text: &str) -> Result<Widths, Error> {
        let parsed: Value = serde_json::from_str(text).unwrap();
        read(parsed.as_object().unwrap(), 12, true, true)
    }

    /// Upstream's first walk (widths.zig:134): a uniform table gives every
    /// module the global width.
    #[test]
    fn a_uniform_table_gives_every_module_the_global_width() {
        let w4 = table(r#"{"bits": 4, "group_size": 64, "mode": "affine"}"#).unwrap();
        assert!(w4.all_fast(12));
        let w8 = table(r#"{"bits": 8, "group_size": 64}"#).unwrap();
        assert!(!w8.all_fast(12));
        assert_eq!(w8.of(11, Module::Down), Width { bits: 8, group: 64 });
        assert_eq!(w8.embed, Width { bits: 8, group: 64 });
    }

    /// Upstream's second walk (widths.zig:143): per-module entries under any
    /// spelling reach their module only.
    #[test]
    fn per_module_entries_reach_their_module_only() {
        let w = table(
            r#"{"bits": 4, "group_size": 64, "mode": "affine",
 "language_model.model.layers.1.self_attn.v_proj": {"bits": 6, "group_size": 64},
 "model.layers.2.mlp.down_proj": {"bits": 6, "group_size": 64, "mode": "affine"},
 "language_model.model.embed_tokens": {"bits": 8, "group_size": 64}}"#,
        )
        .unwrap();
        assert_eq!(w.of(1, Module::V).bits, 6);
        assert_eq!(w.of(1, Module::K).bits, 4);
        assert_eq!(w.of(0, Module::V).bits, 4);
        assert_eq!(w.of(2, Module::Down).bits, 6);
        assert_eq!(w.embed.bits, 8);
        assert!(!w.all_fast(12));
    }

    /// Upstream's third walk (widths.zig:158): widths no kernel reads are
    /// refused by name, never guessed.
    #[test]
    fn unread_widths_are_refused_by_name() {
        let cases: [(&str, Error); 9] = [
            (
                r#"{"bits": 7, "group_size": 64}"#,
                Error::UnsupportedGemmaQuantization,
            ),
            (r#"{"bits": 4, "group_size": 32}"#, Error::GemmaWidthNotRead),
            (
                r#"{"bits": 4, "group_size": 128}"#,
                Error::GemmaWidthNotRead,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "mode": "mxfp4"}"#,
                Error::UnsupportedGemmaQuantization,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.mlp.up_proj": {"bits": 7, "group_size": 64}}"#,
                Error::GemmaWidthNotRead,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.mlp.up_proj": {"bits": 4, "group_size": 64, "mode": "nvfp4"}}"#,
                Error::GemmaWidthNotRead,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.mlp.up_proj": false}"#,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.mlp.up_proj": {}}"#,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.mlp.up_proj": {"bits": 6, "group_size": 64}, "model.layers.3.mlp.up_proj": {"bits": 8, "group_size": 64}}"#,
                Error::UnsupportedGemmaQuantization,
            ),
        ];
        for (text, want) in cases {
            assert_eq!(table(text).err(), Some(want), "{text}");
        }
    }

    /// Upstream's fourth and fifth walks (widths.zig:176-185): a global
    /// layer's missing v_proj takes no entry, an E-series one takes it.
    #[test]
    fn a_global_layers_v_proj_is_skipped_or_taken() {
        let w = table(
            r#"{"bits": 4, "group_size": 64, "layers.5.self_attn.v_proj": {"bits": 4, "group_size": 32}}"#,
        )
        .unwrap();
        assert_eq!(w.of(5, Module::K).bits, 4);
        let e = table_e(
            r#"{"bits": 4, "group_size": 64, "layers.5.self_attn.v_proj": {"bits": 8, "group_size": 64}}"#,
        )
        .unwrap();
        assert_eq!(e.of(5, Module::V).bits, 8);
        assert_eq!(e.of(4, Module::V).bits, 4);
    }

    /// Upstream's sixth walk (widths.zig:187): the per-layer input linears
    /// are BF16 when the table says false, or take their own width.
    #[test]
    fn the_per_layer_inputs_are_bf16_or_their_own_width() {
        let w = table_e(
            r#"{"bits": 4, "group_size": 64, "mode": "affine",
 "language_model.model.layers.2.per_layer_input_gate": false,
 "model.layers.3.per_layer_projection": {},
 "language_model.model.per_layer_model_projection": false,
 "language_model.model.embed_tokens_per_layer": {"bits": 8, "group_size": 64},
 "language_model.model.layers.4.per_layer_projection": {"bits": 8, "group_size": 64},
 "language_model.model.layers.5.self_attn.q_proj": {"bits": 8, "group_size": 64}}"#,
        )
        .unwrap();
        assert_eq!(w.layer_gate[2], None);
        assert_eq!(w.layer_gate[3], Some(FAST));
        assert_eq!(w.layer_project[3], None);
        assert_eq!(w.layer_project[4], Some(Width { bits: 8, group: 64 }));
        assert_eq!(w.layer_project[2], Some(FAST));
        assert_eq!(w.model_project, None);
        assert_eq!(w.layer_table, Some(Width { bits: 8, group: 64 }));
        assert_eq!(w.of(5, Module::Q).bits, 8);
        assert!(!w.all_fast(12));
        assert!(
            table_e(r#"{"bits": 4, "group_size": 64}"#)
                .unwrap()
                .all_fast(12)
        );
    }

    /// Upstream's seventh walk (widths.zig:209): only the per-layer input
    /// modules of an E-series may be BF16, and one spelling cannot name both.
    #[test]
    fn only_the_per_layer_input_modules_of_an_e_series_may_be_bf16_and_one_spelling_cannot_name_both()
    {
        let cases: [(&str, bool, Error); 7] = [
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.per_layer_input_gate": false}"#,
                false,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.self_attn.q_proj": false}"#,
                true,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.mlp.up_proj": {}}"#,
                true,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "embed_tokens": false}"#,
                true,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.per_layer_projection_norm": false}"#,
                true,
                Error::GemmaModuleUnquantized,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.per_layer_projection": false, "model.layers.3.per_layer_projection": {"bits": 8, "group_size": 64}}"#,
                true,
                Error::UnsupportedGemmaQuantization,
            ),
            (
                r#"{"bits": 4, "group_size": 64, "layers.3.per_layer_input_gate": {"bits": 7, "group_size": 64}}"#,
                true,
                Error::GemmaWidthNotRead,
            ),
        ];
        for (text, layer_input_table, want) in cases {
            let got = if layer_input_table {
                table_e(text).unwrap_err()
            } else {
                table(text).unwrap_err()
            };
            assert_eq!(got, want, "{text}");
        }
    }
}
