//! GLM-5.3-Flash's MLX affine width per module: config.json's quantization
//! table, read through core/quant.
//!
//! Port of `zig/src/families/glm/quant.zig` (177 lines), all three upstream
//! tests mirrored. The `Width` type is the core's own
//! ([`tensorfold_core::quant::mlx_widths::Width`]).

pub use tensorfold_core::quant::mlx_widths::Width;
use tensorfold_core::quant::mlx_widths::{self, Config as MlxConfig};
use tensorfold_core::quant::types::Sources;
use tensorfold_core::quant::{self, keys};

/// The width every GLM kernel is generated for: 4 bits in groups of 64.
///
/// Upstream: `quant.zig:7  pub const uniform`.
pub const UNIFORM: Width = Width { bits: 4, group: 64 };

/// Why one width lookup or table parse refused.
///
/// Upstream's error set: core/quant's `UnsupportedQuantization`, GLM's
/// `ConflictingQuantization`, and `BadConfig` for a non-object document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthsError {
    BadConfig,
    UnsupportedQuantization,
    ConflictingQuantization,
}

impl std::fmt::Display for WidthsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WidthsError::BadConfig => "BadConfig",
            WidthsError::UnsupportedQuantization => "UnsupportedQuantization",
            WidthsError::ConflictingQuantization => "ConflictingQuantization",
        })
    }
}

impl std::error::Error for WidthsError {}

/// The checkpoint's widths: the core table with its override keys canonical
/// (`layers.N.x`, `embed_tokens`, `lm_head`).
///
/// Upstream: `quant.zig:12  pub const Widths`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Widths {
    pub table: MlxConfig,
    pub mtp_layer: u32,
}

impl Widths {
    /// The width of the module a tensor name names, in either layout; an
    /// entry the table refuses fails by name.
    ///
    /// Upstream: `quant.zig:18  pub fn of`.
    ///
    /// # Errors
    /// [`WidthsError::UnsupportedQuantization`] for an entry the table
    /// marks as refused.
    pub fn of(&self, name: &str) -> Result<Width, WidthsError> {
        let key = canonical(name, self.mtp_layer);
        self.table.width(&key).map_err(|e| match e {
            mlx_widths::WidthError::UnsupportedQuantization => {
                WidthsError::UnsupportedQuantization
            }
        })
    }

    /// Layer `i`'s routed expert `e`'s `proj`: its own entry, else its
    /// layer's stack's (`switch_mlp`), else the global.
    ///
    /// Upstream: `quant.zig:29  pub fn expert`.
    ///
    /// # Errors
    /// [`WidthsError::ConflictingQuantization`] when the expert's own entry
    /// and its stack's disagree, else [`WidthsError::UnsupportedQuantization`].
    pub fn expert(&self, i: usize, e: usize, proj: &str) -> Result<Width, WidthsError> {
        let own = format!("layers.{i}.mlp.experts.{e}.{proj}");
        let stack = format!("layers.{i}.mlp.switch_mlp.{proj}");
        let x = self.table.overrides.get(&own);
        let y = self.table.overrides.get(&stack);
        if let (Some(a), Some(b)) = (x, y) {
            if a != b {
                return Err(WidthsError::ConflictingQuantization);
            }
        }
        self.of(if x.is_some() { &own } else { &stack })
    }
}

/// core/quant's module key, then GLM's own: `mtp.0.[block.]` as its layer,
/// `self_attn.forget_gate.` as `self_attn.`.
///
/// Upstream: `quant.zig:56  pub fn canonical` (the port returns an owned
/// string; upstream fills the caller's buffer).
#[must_use]
pub fn canonical(name: &str, mtp_layer: u32) -> String {
    let mut short = keys::canonical(name);
    let mut layer = String::new();
    if let Some(rest) = short.strip_prefix("mtp.0.") {
        short = rest;
        if let Some(rest) = short.strip_prefix("block.") {
            short = rest;
        }
        layer = format!("layers.{mtp_layer}.");
    }
    let gate = ".self_attn.forget_gate.";
    match short.find(gate) {
        Some(at) => format!(
            "{layer}{}.self_attn.{}",
            &short[..at],
            &short[at + gate.len()..]
        ),
        None => format!("{layer}{short}"),
    }
}

/// The quantization table of config.json's root, or of its text_config:
/// `quantization`, else `quantization_config`.
///
/// Upstream: `quant.zig:74  fn block`.
fn block(root: &serde_json::Map<String, serde_json::Value>) -> Option<serde_json::Map<String, serde_json::Value>> {
    let text = root
        .get("text_config")
        .and_then(serde_json::Value::as_object);
    for obj in [Some(root), text].into_iter().flatten() {
        for k in ["quantization", "quantization_config"] {
            if let Some(v) = obj.get(k).and_then(serde_json::Value::as_object) {
                return Some(v.clone());
            }
        }
    }
    None
}

/// config.json's widths: MLX affine only, overrides keyed by canonical
/// module, aliases that disagree refused.
///
/// Upstream: `quant.zig:84  pub fn parse`.
///
/// # Errors
/// [`WidthsError::BadConfig`] for a non-object document,
/// [`WidthsError::UnsupportedQuantization`] for no affine table or a
/// refused alias, [`WidthsError::ConflictingQuantization`] for two GLM
/// spellings of one module that disagree.
pub fn parse(json: &str, mtp_layer: u32) -> Result<Widths, WidthsError> {
    let doc: serde_json::Value =
        serde_json::from_str(json).map_err(|_| WidthsError::BadConfig)?;
    let root = doc.as_object().ok_or(WidthsError::BadConfig)?;
    let q = block(root).ok_or(WidthsError::UnsupportedQuantization)?;
    let src = Sources {
        root: root.clone(),
        quantization: q,
    };
    let table = quant::mlx_widths::detect(&src)
        .map_err(|_| WidthsError::UnsupportedQuantization)?
        .ok_or(WidthsError::UnsupportedQuantization)?;
    let mut overrides = std::collections::HashMap::new();
    let mut modules = std::collections::HashMap::new();
    let mut keys_seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for (k, v) in &table.overrides {
        let key = canonical(k, mtp_layer);
        if let Some(old) = overrides.get(&key) {
            if old != v {
                return Err(WidthsError::ConflictingQuantization);
            }
        }
        overrides.insert(key.clone(), *v);
        modules.insert(key.clone(), *v);
        keys_seen.insert(key, k.clone());
    }
    Ok(Widths {
        table: MlxConfig {
            global: table.global,
            overrides,
            modules,
        },
        mtp_layer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_keys_resolve_by_module_whatever_their_prefix_the_mtp_block_as_its_layer() {
        // upstream quant.zig:104
        let cases = [
            (
                "language_model.model.layers.3.self_attn.q_b_proj",
                "layers.3.self_attn.q_b_proj",
            ),
            (
                "model.language_model.layers.3.self_attn.q_b_proj",
                "layers.3.self_attn.q_b_proj",
            ),
            ("model.layers.3.self_attn.q_b_proj", "layers.3.self_attn.q_b_proj"),
            ("language_model.lm_head", "lm_head"),
            ("lm_head", "lm_head"),
            ("language_model.model.embed_tokens", "embed_tokens"),
            (
                "language_model.mtp.0.block.self_attn.o_proj",
                "layers.45.self_attn.o_proj",
            ),
            ("language_model.mtp.0.eh_proj", "layers.45.eh_proj"),
            (
                "model.layers.7.self_attn.forget_gate.f_b_proj",
                "layers.7.self_attn.f_b_proj",
            ),
            (
                "vision_model.blocks.0.attn.qkv",
                "vision_model.blocks.0.attn.qkv",
            ),
        ];
        for (from, want) in cases {
            assert_eq!(canonical(from, 45), want, "{from}");
        }
    }

    /// An oQ-style table: global 4/64, overrides at 8, 5 and 6 bits under
    /// both prefixes, the MTP block's, a stack's.
    const MIXED: &str = concat!(
        r#"{"text_config": {}, "quantization": {"group_size": 64, "bits": 4, "mode": "affine","#,
        r#" "language_model.lm_head": {"group_size": 64, "bits": 8},"#,
        r#" "language_model.model.embed_tokens": {"group_size": 64, "bits": 8},"#,
        r#" "language_model.model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 5},"#,
        r#" "model.layers.0.self_attn.o_proj": {"group_size": 32, "bits": 6},"#,
        r#" "language_model.model.layers.3.mlp.shared_experts.gate_proj": {"group_size": 128, "bits": 3},"#,
        r#" "language_model.model.layers.3.mlp.switch_mlp.down_proj": {"group_size": 64, "bits": 2},"#,
        r#" "language_model.mtp.0.block.self_attn.kv_b_proj": {"group_size": 64, "bits": 6},"#,
        r#" "language_model.model.layers.5.mlp.shared_experts.up_proj": {"group_size": 64, "bits": 7}}}"#,
    );

    #[test]
    fn each_glm_tensor_of_a_mixed_oq_table_resolves_to_its_modules_width_the_rest_to_the_global() {
        // upstream quant.zig:134
        let w = parse(MIXED, 45).unwrap();
        let cases = [
            ("lm_head", Width { bits: 8, group: 64 }),
            ("model.language_model.embed_tokens", Width { bits: 8, group: 64 }),
            (
                "model.language_model.layers.0.self_attn.q_proj",
                Width { bits: 5, group: 64 },
            ),
            ("model.language_model.layers.0.self_attn.k_proj", UNIFORM),
            (
                "model.language_model.layers.0.self_attn.o_proj",
                Width { bits: 6, group: 32 },
            ),
            ("model.language_model.layers.1.self_attn.o_proj", UNIFORM),
            (
                "model.language_model.layers.3.mlp.shared_experts.gate_proj",
                Width { bits: 3, group: 128 },
            ),
            (
                "model.language_model.layers.45.self_attn.kv_b_proj",
                Width { bits: 6, group: 64 },
            ),
            ("model.language_model.layers.44.self_attn.kv_b_proj", UNIFORM),
        ];
        for (name, want) in cases {
            assert_eq!(w.of(name).unwrap(), want, "{name}");
        }
        assert_eq!(
            w.expert(3, 17, "down_proj").unwrap(),
            Width { bits: 2, group: 64 }
        );
        assert_eq!(w.expert(3, 17, "gate_proj").unwrap(), UNIFORM);
        assert_eq!(w.expert(4, 0, "down_proj").unwrap(), UNIFORM);
        assert_eq!(
            w.of("model.language_model.layers.5.mlp.shared_experts.up_proj"),
            Err(WidthsError::UnsupportedQuantization)
        );
    }

    #[test]
    fn a_uniform_table_gives_every_module_4_64_aliases_that_disagree_no_table_and_other_modes_are_refused() {
        // upstream quant.zig:156
        let flat = parse(
            r#"{"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}"#,
            45,
        )
        .unwrap();
        assert_eq!(
            flat.of("model.language_model.layers.12.self_attn.q_proj")
                .unwrap(),
            UNIFORM
        );
        assert_eq!(flat.expert(12, 287, "up_proj").unwrap(), UNIFORM);
        assert_eq!(0, flat.table.overrides.len());
        let agree = r#"{"quantization_config": {"group_size": 64, "bits": 4, "model.layers.1.mlp.down_proj": {"group_size": 64, "bits": 8}, "language_model.model.layers.1.mlp.down_proj": {"group_size": 64, "bits": 8}}}"#;
        assert_eq!(
            parse(agree, 45)
                .unwrap()
                .of("model.language_model.layers.1.mlp.down_proj")
                .unwrap(),
            Width { bits: 8, group: 64 }
        );
        let clash = r#"{"quantization": {"group_size": 64, "bits": 4, "model.layers.1.mlp.down_proj": {"group_size": 64, "bits": 8}, "language_model.model.layers.1.mlp.down_proj": {"group_size": 64, "bits": 6}}}"#;
        assert_eq!(parse(clash, 45), Err(WidthsError::UnsupportedQuantization));
        let both = r#"{"quantization": {"group_size": 64, "bits": 4, "model.layers.3.mlp.experts.2.up_proj": {"group_size": 64, "bits": 8}, "model.layers.3.mlp.switch_mlp.up_proj": {"group_size": 64, "bits": 2}}}"#;
        let mtp = r#"{"quantization": {"group_size": 64, "bits": 4, "language_model.mtp.0.block.self_attn.o_proj": {"group_size": 64, "bits": 6}, "model.layers.45.self_attn.o_proj": {"group_size": 64, "bits": 8}}}"#;
        assert_eq!(parse(mtp, 45), Err(WidthsError::ConflictingQuantization));
        assert_eq!(
            parse(both, 45)
                .unwrap()
                .expert(3, 2, "up_proj"),
            Err(WidthsError::ConflictingQuantization)
        );
        assert_eq!(
            parse(r#"{"text_config": {}}"#, 45),
            Err(WidthsError::UnsupportedQuantization)
        );
        assert_eq!(
            parse(
                r#"{"quantization": {"group_size": 64, "bits": 4, "mode": "mxfp4"}}"#,
                45
            ),
            Err(WidthsError::UnsupportedQuantization)
        );
    }
}
