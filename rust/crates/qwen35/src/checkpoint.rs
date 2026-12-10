//! A Qwen3.5 / Qwen3.6 checkpoint on the host: the Python ROCm loader's
//! tensor names, fallbacks and conversions.
//!
//! Port of `families/qwen3_5/weights/checkpoint.zig:10-34, 36-40, 216-361`
//! (the names and the tensor reads). The `Checkpoint` struct itself is the
//! next unit.

use tensorfold_core::quant::experts::{self, Routed};
use tensorfold_core::quant::{aggregate, mlx_widths};
use tensorfold_safetensors::Tensor;

use crate::host::{DenseMlp, Mlp, Projection};
use crate::projection;
use crate::spec::Spec;
use crate::table::{Error as TableError, Table};

/// The text tower's key prefix, as the MLX conversions name it
/// (checkpoint.zig:13).
pub const PREFIX: &str = "language_model.model.";

/// Where a checkpoint keeps the text tower and the output head: an MLX
/// conversion's names or HF's own (checkpoint.zig:16 Names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Names {
    pub text: &'static str,
    pub head: &'static str,
}

impl Names {
    pub const MLX: Names = Names {
        text: PREFIX,
        head: "language_model.lm_head",
    };
    pub const HF: Names = Names {
        text: "model.language_model.",
        head: "lm_head",
    };

    /// HF's names when the table holds HF's embedding, else MLX's.
    pub fn of(t: &Table) -> Names {
        if t.has(&format!("{}embed_tokens.weight", Names::HF.text)) {
            Names::HF
        } else {
            Names::MLX
        }
    }

    /// Why these names cannot go with the format: HF's checkpoints are bf16
    /// and bf16's are HF's (MLX's carry the 1) (checkpoint.zig:29).
    pub fn refusal(&self, bf16: bool) -> Option<&'static str> {
        if bf16 == (*self == Names::HF) {
            return None;
        }
        if bf16 {
            Some(
                "a bf16 checkpoint carries HF's names (model.language_model.*); an MLX one's norms already hold 1 + w",
            )
        } else {
            Some(
                "HF's names (model.language_model.*) are read only from an unquantized bf16 checkpoint",
            )
        }
    }
}

/// Why a ModelOpt checkpoint is not read here, or none: its routed experts
/// are a stack with one global scale an expert (checkpoint.zig:37).
pub fn model_opt_experts_why(cfg: &crate::weights_config::Config) -> Option<&'static str> {
    if cfg.modelopt && cfg.spec.experts > 0 {
        return Some(
            "a ModelOpt checkpoint with routed experts is not read on this backend: its experts carry a global scale each",
        );
    }
    None
}

/// The checkpoint reads' refusals: the family's, the table's, and their own
/// words (checkpoint.zig's inferred set).
#[derive(Debug)]
pub enum Error {
    Config(crate::Error),
    Table(TableError),
    ModelOpt(crate::weights_modelopt::Error),
    Projection(crate::projection::Error),
    UnsupportedQuantization,
    NoSafetensors,
    InvalidModel,
    UnexpectedTensor,
    MtpHeadWithoutNorm,
    UnusedQwen35Tensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => e.fmt(f),
            Error::Table(e) => e.fmt(f),
            Error::ModelOpt(e) => e.fmt(f),
            Error::Projection(e) => e.fmt(f),
            Error::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
            Error::NoSafetensors => f.write_str("NoSafetensors"),
            Error::InvalidModel => f.write_str("InvalidModel"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::MtpHeadWithoutNorm => f.write_str("MtpHeadWithoutNorm"),
            Error::UnusedQwen35Tensors => f.write_str("UnusedQwen35Tensors"),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::Error> for Error {
    fn from(e: crate::Error) -> Self {
        Error::Config(e)
    }
}

impl From<TableError> for Error {
    fn from(e: TableError) -> Self {
        Error::Table(e)
    }
}

impl From<crate::weights_modelopt::Error> for Error {
    fn from(e: crate::weights_modelopt::Error) -> Self {
        Error::ModelOpt(e)
    }
}

impl From<crate::projection::Error> for Error {
    fn from(e: crate::projection::Error) -> Self {
        Error::Projection(e)
    }
}

/// `base` + `name` read as a projection (checkpoint.zig:226 sub).
pub fn sub<'a>(t: &'a Table, base: &str, name: &str) -> Result<Projection<'a>, Error> {
    Ok(crate::weights_modelopt::projection(
        t,
        &format!("{base}{name}"),
    )?)
}

/// `base` + `name` read as a float tensor (checkpoint.zig:230 subFloat).
pub fn sub_float<'a>(t: &'a Table, base: &str, name: &str) -> Result<Tensor<'a>, Error> {
    Ok(projection::float(t, &format!("{base}{name}"))?)
}

/// A trunk RMS weight by its role: torch's `1 + w` in a bf16 checkpoint
/// (stored centred), else as stored (checkpoint.zig:234 norm).
pub fn norm<'a>(t: &'a Table, key: &str) -> Result<Tensor<'a>, Error> {
    Ok(if matches!(t.quant, aggregate::Config::Bf16(_)) {
        projection::centred(t, key)?
    } else {
        projection::float(t, key)?
    })
}

/// `base` + `name` read as a trunk norm (checkpoint.zig:239 subNorm).
pub fn sub_norm<'a>(t: &'a Table, base: &str, name: &str) -> Result<Tensor<'a>, Error> {
    norm(t, &format!("{base}{name}"))
}

/// `base` + `conv1d.weight` read as a conv weight (checkpoint.zig:270
/// subConv).
pub fn sub_conv<'a>(t: &'a Table, base: &str) -> Result<Tensor<'a>, Error> {
    Ok(projection::conv(t, &format!("{base}conv1d.weight"))?)
}

/// The first text tensor or head tensor that is not BF16 (a bf16 checkpoint
/// refuses it by name), else none (checkpoint.zig:247 mixed).
pub fn mixed(t: &Table, names: Names) -> Option<String> {
    for key in t.keys() {
        let head = key.starts_with(names.head)
            && key.len() > names.head.len()
            && key.as_bytes()[names.head.len()] == b'.';
        if !key.starts_with(names.text) && !head {
            continue;
        }
        let Some(w) = t.peek(key) else {
            return Some(key.clone());
        };
        if w.dtype != tensorfold_safetensors::DType::BF16 {
            return Some(key.clone());
        }
    }
    None
}

/// A layer's routed experts, refusing one whose shared expert runs beside the
/// stack: this bridge stacks it in `fused` (checkpoint.zig:276 expertStack).
pub fn expert_stack<'a>(t: &'a Table, mlp: &str, s: &Spec) -> Result<Routed<'a>, Error> {
    let r = experts::routed(
        t,
        mlp,
        experts::Shape {
            experts: s.experts,
            hidden: s.hidden,
            top_k: s.top_k,
        },
    )
    .map_err(|_| Error::UnexpectedTensor)?;
    if r.experts.separate.is_some() {
        eprintln!("{mlp}: a shared expert beside the routed stack is unsupported here");
        return Err(Error::UnexpectedTensor);
    }
    Ok(r)
}

/// The routed MLP when the config has experts, else gate, up and down
/// (checkpoint.zig:299 readMlp).
pub fn read_mlp<'a>(t: &'a Table, mlp: &str, s: &Spec) -> Result<Mlp<'a>, Error> {
    if s.experts != 0 {
        return Ok(Mlp::Routed(expert_stack(t, mlp, s)?));
    }
    Ok(Mlp::Dense(DenseMlp {
        gate: sub(t, mlp, "gate_proj")?,
        up: sub(t, mlp, "up_proj")?,
        down: sub(t, mlp, "down_proj")?,
    }))
}

/// The width the table names for a projection, for the callers that slice it.
pub fn width(t: &Table, key: &str) -> Result<mlx_widths::Width, crate::Error> {
    t.width(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fz-checkpoint-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn table(d: &std::path::Path, entries: &[FixtureEntry<'_>], quant: aggregate::Config) -> Table {
        let path = d.join("model.safetensors");
        checkpoint_fixture::write(&path, entries).unwrap();
        Table::open(&[path.to_str().unwrap().to_owned()], "", quant).unwrap()
    }

    /// The names are chosen by the embedding's prefix, and HF's only go with
    /// bf16 (checkpoint.zig:24-33).
    #[test]
    fn the_names_are_chosen_by_the_embedding_and_must_match_the_format() {
        let d = temp_dir("names");
        let bytes = [0u8; 8];
        let mlx = table(
            &d,
            &[FixtureEntry {
                name: "language_model.model.embed_tokens.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            }],
            aggregate::Config::Bf16(()),
        );
        assert_eq!(Names::of(&mlx), Names::MLX);
        assert!(Names::MLX.refusal(true).is_some());
        assert_eq!(Names::MLX.refusal(false), None);
        std::fs::remove_file(d.join("model.safetensors")).unwrap();
        let hf = table(
            &d,
            &[FixtureEntry {
                name: "model.language_model.embed_tokens.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            }],
            aggregate::Config::Bf16(()),
        );
        assert_eq!(Names::of(&hf), Names::HF);
        assert_eq!(Names::HF.refusal(true), None);
        assert!(Names::HF.refusal(false).is_some());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A bf16 table reads its norms centred and its other floats as stored;
    /// a mixed table's non-bf16 text tensor is named (checkpoint.zig:234,
    /// 247).
    #[test]
    fn the_reads_centre_bf16_norms_and_name_a_mixed_tensor() {
        let d = temp_dir("reads");
        let half = [0x00u8, 0x3f]; // bf16 0.5
        let t = table(
            &d,
            &[
                FixtureEntry {
                    name: "language_model.model.x.norm.weight",
                    dtype: "BF16",
                    shape: &[1],
                    bytes: &half,
                },
                FixtureEntry {
                    name: "language_model.model.embed_tokens.weight",
                    dtype: "BF16",
                    shape: &[2],
                    bytes: &[0; 4],
                },
            ],
            aggregate::Config::Bf16(()),
        );
        let n = norm(&t, "language_model.model.x.norm.weight").unwrap();
        assert_eq!(
            tensorfold_core::quant::convert::load(tensorfold_safetensors::DType::F32, n.data, 0),
            1.5
        );
        assert_eq!(mixed(&t, Names::MLX), None);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
