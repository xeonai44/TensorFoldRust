//! Omni uses Nemotron's existing affine learner, with its wrapped
//! language-model widths checked before loading.
//!
//! Port of `zig/src/families/nemotron/cuda_omni_slide.zig` (67 lines),
//! host only: the config refusal and its `living` width-description check.

use std::path::Path;

use tensorfold_living::families;
use tensorfold_living::widths::{self, WidthsError};

use crate::config::{self, Config, Format, Why};

/// Why `--slide` refuses this omni checkpoint, or `None` when its widths
/// match the family's writable width (upstream `refusal`, cuda_omni_slide.zig:7).
///
/// Labelled adaptations: Zig's allocator/Io arguments become a `Path`, a
/// missing or unparseable `config.json` still reads as `None`, and the
/// `living.widths.other` refusal is carried as [`WidthsError`].
///
/// # Errors
/// [`WidthsError`] when the width description cannot be read.
pub fn refusal(dir: &Path) -> Result<Option<String>, WidthsError> {
    let path = dir.join("config.json");
    let text = match std::fs::read(&path) {
        Ok(bytes) if bytes.len() <= 64 << 20 => bytes,
        _ => return Ok(None),
    };
    let mut why = Why::default();
    let c: Config = match config::parse(&text, &mut why) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };
    if c.format != Format::Mlx {
        return Ok(Some(
            "--slide: nemotron_h_omni learns MLX affine checkpoints on CUDA, not ModelOpt FP4/FP8"
                .to_owned(),
        ));
    }
    if c.latent > 0 || c.bolt {
        return Ok(Some(
            "--slide: nemotron_h_omni latent experts do not learn on CUDA yet".to_owned(),
        ));
    }
    if c.mamba_head_dim != 64 || c.state != 128 || c.top_k > 16 || c.experts > 256 {
        return Ok(Some(
            "--slide: nemotron_h_omni needs Mamba head_dim 64, state 128, at most 16 picks and 256 experts on CUDA"
                .to_owned(),
        ));
    }
    let root: serde_json::Value = match serde_json::from_slice(&text) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let Some(root) = root.as_object() else {
        return Ok(None);
    };
    let family = families::NEMOTRON_H_OMNI;
    let Some(m) = widths::other(family, root)? else {
        return Ok(None);
    };
    Ok(Some(format!(
        "--slide: {} learns {}-bit groups of {} on CUDA; {} is {}-bit groups of {}",
        family.model_type, family.quant.bits, family.quant.group, m.name, m.quant.bits, m.quant.group
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn temp_dir() -> std::path::PathBuf {
        let base = std::env::temp_dir();
        let unique = format!(
            "tf-omni-slide-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = base.join(unique);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `cuda_omni_slide.zig:24` test "Omni learner: wrapped effective
    /// widths come from its family description".
    #[test]
    fn omni_learner_wrapped_effective_widths_come_from_its_family_description() {
        let dir = temp_dir();
        let family = families::NEMOTRON_H_OMNI;
        assert_eq!(
            families::by_model_type(family.model_type)
                .and_then(|f| f.keys.scope),
            Some("llm_config")
        );
        const FIXTURE: &str = include_str!("../fixtures/config.json");
        for mode in 0..6usize {
            let mut doc: Value = serde_json::from_str(FIXTURE).unwrap();
            let mut current = serde_json::Map::new();
            current.insert(
                "model_type".to_owned(),
                Value::String(family.model_type.to_owned()),
            );
            let q = doc
                .as_object_mut()
                .unwrap()
                .remove("quantization")
                .unwrap();
            doc.as_object_mut().unwrap().remove("quantization_config");
            current.insert("llm_config".to_owned(), doc);
            current.insert("quantization".to_owned(), q);
            let quant = current
                .get_mut("quantization")
                .unwrap()
                .as_object_mut()
                .unwrap();
            let path = "language_model.backbone.layers.1.mixer.shared_experts.up_proj";
            quant.insert(
                path.to_owned(),
                if mode == 1 {
                    json!({ "bits": 8 })
                } else {
                    Value::Bool(true)
                },
            );
            if mode == 2 {
                quant.insert("quant_method".to_owned(), Value::String("modelopt".to_owned()));
            }
            let llm = current
                .get_mut("llm_config")
                .unwrap()
                .as_object_mut()
                .unwrap();
            if mode == 3 {
                llm.insert("moe_latent_size".to_owned(), json!(1024));
                llm.insert("moe_intermediate_size".to_owned(), json!(2048));
                llm.insert(
                    "moe_shared_expert_intermediate_size".to_owned(),
                    json!(4096),
                );
            }
            if mode == 4 {
                llm.insert("num_experts_per_tok".to_owned(), json!(17));
            }
            if mode == 5 {
                llm.insert("num_experts_per_tok".to_owned(), json!(6));
            }
            let text = serde_json::to_string(&Value::Object(current)).unwrap();
            std::fs::write(dir.join("config.json"), text).unwrap();
            let got = refusal(&dir).unwrap();
            if mode == 0 || mode == 5 {
                assert!(got.is_none(), "mode {mode}: {got:?}");
            } else {
                let words = [
                    "",
                    "shared_experts.up_proj is 8-bit",
                    "ModelOpt",
                    "latent experts",
                    "16 picks",
                ];
                let got = got.unwrap_or_default();
                assert!(
                    got.starts_with("--slide: nemotron_h_omni"),
                    "mode {mode}: {got}"
                );
                assert!(got.contains(words[mode]), "mode {mode}: {got}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
