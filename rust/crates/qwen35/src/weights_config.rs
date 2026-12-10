//! The HIP loader's configuration: the family's geometry with the
//! checkpoint's quantization table.
//!
//! Port of `zig/src/families/qwen3_5/weights/config.zig` (185 lines).

use serde_json::{Map, Value};
use tensorfold_core::modelopt::{self, Why};
use tensorfold_core::quant::{aggregate, bf16, mlx_widths, types};

use crate::config_checks as checks;
use crate::spec::{self, Spec};

/// One affine width (config.zig:11 Width).
pub type Width = mlx_widths::Width;

/// The loader's configuration (config.zig:39 Config; the arena is Rust's
/// own).
#[derive(Clone, Debug)]
pub struct Config {
    pub spec: Spec,
    pub quant: aggregate::Config,
    /// ModelOpt's weight-only format, NVFP4 as stored: a chat checkpoint,
    /// not a decision backbone.
    pub modelopt: bool,
    /// `tie_word_embeddings`: the output head is the embedding.
    pub tied: bool,
    /// The end ids of config.json and generation_config.json.
    pub eos: Vec<u32>,
}

/// The loader config's refusals (config.zig:8 over the family's).
#[derive(Debug)]
pub enum Error {
    Spec(spec::Error),
    Checks(checks::Error),
    ModelOpt(modelopt::Error),
    Quant,
    Json,
    Io,
    InvalidConfig,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Spec(e) => e.fmt(f),
            Error::Checks(e) => e.fmt(f),
            Error::ModelOpt(e) => e.fmt(f),
            Error::Quant => f.write_str("UnsupportedQuantization"),
            Error::Json => f.write_str("Json"),
            Error::Io => f.write_str("Io"),
            Error::InvalidConfig => f.write_str("InvalidConfig"),
        }
    }
}

impl std::error::Error for Error {}

impl From<modelopt::Error> for Error {
    fn from(e: modelopt::Error) -> Self {
        Error::ModelOpt(e)
    }
}

impl Config {
    /// The config of the checkpoint directory `dir` (config.zig:75 read).
    ///
    /// # Errors
    /// The files' or the config's refusal.
    pub fn read(dir: &std::path::Path) -> Result<Config, Error> {
        let bytes = std::fs::read(dir.join("config.json")).map_err(|_| Error::Io)?;
        let generation = std::fs::read(dir.join("generation_config.json")).ok();
        Config::parse(&bytes, generation.as_deref())
    }

    /// `load()`'s reading of config.json (root or `text_config`, qwen3_5 or
    /// qwen3_5_moe) and generation_config.json (config.zig:91 parse).
    ///
    /// # Errors
    /// A malformed document, an unsupported family shape or quantization, or
    /// a geometry the checks refuse.
    pub fn parse(bytes: &[u8], generation: Option<&[u8]>) -> Result<Config, Error> {
        let doc: Value = serde_json::from_slice(bytes).map_err(|_| Error::Json)?;
        let doc = doc.as_object().ok_or(Error::Json)?.clone();
        let tower = spec::text_tower(&doc).map_err(Error::Spec)?;
        let quantization = spec::pick_object(&doc, &tower, "quantization").map_err(Error::Spec)?;
        let sources = types::Sources {
            root: doc.clone(),
            quantization: quantization.clone(),
        };
        // the family's own order: ModelOpt's NVFP4 as stored, an
        // unquantized BF16 checkpoint, then the shared formats
        let modelopt = is_model_opt(&doc, &quantization);
        if modelopt {
            let mut why = Why::default();
            let text = std::str::from_utf8(bytes).map_err(|_| Error::Json)?;
            let _ = modelopt::admit_recipes(text, &mut why)?;
        }
        let table = if modelopt {
            aggregate::Config::Bf16(())
        } else if let Some(b) = bf16::detect(&sources) {
            aggregate::Config::Bf16(b)
        } else {
            aggregate::detect(&sources).map_err(|_| Error::Quant)?
        };
        let width: Width = match &table {
            aggregate::Config::Bf16(_) => Width { bits: 16, group: 0 },
            _ => table.width("").map_err(|_| Error::Quant)?,
        };
        let spec = spec::geometry(&tower, width.bits, width.group).map_err(Error::Spec)?;
        let generation_doc: Option<Value> = match generation {
            Some(g) => Some(serde_json::from_slice(g).map_err(|_| Error::Json)?),
            None => None,
        };
        if generation_doc.as_ref().is_some_and(|g| !g.is_object()) {
            return Err(Error::InvalidConfig);
        }
        let generation = generation_doc.as_ref().and_then(Value::as_object);
        let mut ids = [0u32; checks::MAX_EOS];
        let eos = checks::eos(&mut ids, &doc, &tower, generation, spec.vocab).map_err(Error::Checks)?;
        Ok(Config {
            spec,
            quant: table,
            modelopt,
            tied: spec::is_tied(&doc, &tower).map_err(Error::Spec)?,
            eos: eos.to_vec(),
        })
    }
}

/// Whether the checkpoint declares ModelOpt's own formats, at the root's
/// `quantization_config` or in `q` (weights/config.zig:16 isModelOpt).
pub fn is_model_opt(root: &Map<String, Value>, q: &Map<String, Value>) -> bool {
    if let Some(qc) = root.get("quantization_config").and_then(Value::as_object)
        && declares_model_opt(qc)
    {
        return true;
    }
    declares_model_opt(q)
}

/// The checks themselves: `quant_method`, `producer`, `quant_algo`, and the
/// per-module table (weights/config.zig:24 declaresModelOpt).
pub fn declares_model_opt(q: &Map<String, Value>) -> bool {
    if q.get("quant_method").and_then(Value::as_str) == Some("modelopt") {
        return true;
    }
    if q.get("producer")
        .and_then(Value::as_object)
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str)
        == Some("modelopt")
    {
        return true;
    }
    if let Some(a) = q.get("quant_algo").and_then(Value::as_str)
        && (a == "NVFP4" || a == "MIXED_PRECISION")
    {
        return true;
    }
    if let Some(layers) = q.get("quantized_layers").and_then(Value::as_object) {
        for spec in layers.values() {
            if let Some(a) = spec
                .as_object()
                .and_then(|o| o.get("quant_algo"))
                .and_then(Value::as_str)
                && (a == "NVFP4" || a == "FP8")
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(text: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(text)
            .expect("the walk passes JSON")
            .as_object()
            .expect("an object")
            .clone()
    }

    /// Every declaration the reader looks for, and a table that declares none
    /// (weights/config.zig:15).
    #[test]
    fn every_modelopt_declaration_is_recognized() {
        for declaring in [
            r#"{"quant_method": "modelopt"}"#,
            r#"{"producer": {"name": "modelopt"}}"#,
            r#"{"quant_algo": "NVFP4"}"#,
            r#"{"quant_algo": "MIXED_PRECISION"}"#,
            r#"{"quantized_layers": {"a": {"quant_algo": "NVFP4"}}}"#,
            r#"{"quantized_layers": {"a": {"quant_algo": "FP8"}}}"#,
        ] {
            assert!(declares_model_opt(&object(declaring)), "{declaring}");
        }
        assert!(!declares_model_opt(&object(
            r#"{"bits": 4, "group_size": 64}"#
        )));
        assert!(!declares_model_opt(&object(
            r#"{"quantized_layers": {"a": {"quant_algo": "INT4"}}}"#
        )));
    }

    /// The root's `quantization_config` counts as much as the quantization map
    /// itself (weights/config.zig:16).
    #[test]
    fn the_root_and_the_map_are_both_read() {
        let none = Map::new();
        assert!(is_model_opt(
            &object(r#"{"quantization_config": {"quant_method": "modelopt"}}"#),
            &none
        ));
        assert!(is_model_opt(&none, &object(r#"{"quant_algo": "NVFP4"}"#)));
        assert!(!is_model_opt(
            &object(r#"{"quantization_config": {"bits": 4}}"#),
            &object(r#"{"bits": 8}"#)
        ));
    }
}
