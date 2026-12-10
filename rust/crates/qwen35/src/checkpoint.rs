//! A Qwen3.5 / Qwen3.6 checkpoint on the host: the Python ROCm loader's
//! tensor names, fallbacks and conversions.
//!
//! Port of `families/qwen3_5/weights/checkpoint.zig:10-40, 42-221, 226-290`
//! (the names, the tensor reads and the checkpoint over them). The MTP head
//! waits on `host::Mtp`.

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
    Loader(crate::weights_config::Error),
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
            Error::Loader(e) => e.fmt(f),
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

impl From<crate::weights_config::Error> for Error {
    fn from(e: crate::weights_config::Error) -> Self {
        Error::Loader(e)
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

impl From<crate::host::SliceError> for Error {
    fn from(_: crate::host::SliceError) -> Self {
        // the MTP fc must split evenly, as its two halves are read
        Error::UnexpectedTensor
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

/// The loaded checkpoint: its configuration, the mapped shards and the names
/// (checkpoint.zig:42 Checkpoint).
pub struct Checkpoint {
    pub config: crate::weights_config::Config,
    pub files: crate::table::Files,
    pub main: Table,
    pub names: Names,
    /// The single MTP source selection; none when there is no head.
    pub mtp_source: Option<crate::table::MtpSource>,
}

impl Checkpoint {
    /// Reads config.json and maps the model's own safetensors files
    /// (checkpoint.zig:53 open).
    ///
    /// # Errors
    /// The config's, the table's, a ModelOpt expert stack, or a name/mixed
    /// format disagreement.
    pub fn open(dir: &std::path::Path) -> Result<Checkpoint, Error> {
        let config = crate::weights_config::Config::read(dir)?;
        if let Some(why) = model_opt_experts_why(&config) {
            eprintln!("{why}");
            return Err(Error::UnsupportedQuantization);
        }
        let dir = dir.to_str().ok_or(Error::InvalidModel)?;
        let bf16 = matches!(config.quant, aggregate::Config::Bf16(_));
        // a bf16 checkpoint's own shards are the index's: side files (a
        // joint head) stay out of the table
        let files = if bf16 {
            crate::table::Files::indexed(dir, config.modelopt)?
        } else {
            crate::table::Files::list(dir)?
        };
        if files.model.is_empty() {
            return Err(Error::NoSafetensors);
        }
        let mut main = Table::open(&files.model, "", config.quant.clone())?;
        main.modelopt = config.modelopt;
        let names = Names::of(&main);
        if let Some(why) = names.refusal(bf16) {
            eprintln!("{why}");
            return Err(Error::UnexpectedTensor);
        }
        // ModelOpt stores FP8 and NVFP4 tensors beside bf16 ones; the loader
        // reads both as stored
        if bf16
            && !config.modelopt
            && let Some(key) = mixed(&main, names)
        {
            eprintln!(
                "{key}: {:?} in a bf16 checkpoint, whose text tensors are all BF16",
                main.peek(&key).map(|w| w.dtype)
            );
            return Err(Error::UnexpectedTensor);
        }
        // one selection, from one presence test
        let mtp_source = files.mtp_source()?;
        Ok(Checkpoint {
            config,
            files,
            main,
            names,
            mtp_source,
        })
    }

    /// The model's Spec (checkpoint.zig:90 spec).
    pub fn spec(&self) -> &Spec {
        &self.config.spec
    }

    /// The text tower's tensor `name` under the checkpoint's own prefix
    /// (checkpoint.zig:95 text).
    fn text(&self, name: &str) -> String {
        format!("{}{name}", self.names.text)
    }

    /// The embedding, MLX affine words or a float table the row gather reads
    /// (checkpoint.zig:100 embed).
    ///
    /// # Errors
    /// The projection's, or a row count off the vocabulary.
    pub fn embed(&self) -> Result<Projection<'_>, Error> {
        let p = crate::weights_modelopt::projection(&self.main, &self.text("embed_tokens"))?;
        if p.rows() != self.spec().vocab {
            return Err(Error::UnexpectedTensor);
        }
        Ok(p)
    }

    /// The final norm (checkpoint.zig:107 finalNorm).
    ///
    /// # Errors
    /// The read's.
    pub fn final_norm(&self) -> Result<Tensor<'_>, Error> {
        norm(&self.main, &self.text("norm.weight"))
    }

    /// The output head, or none when it is the embedding
    /// (checkpoint.zig:113 head).
    ///
    /// # Errors
    /// The projection's, or a row count off the vocabulary.
    pub fn head(&self) -> Result<Option<Projection<'_>>, Error> {
        if self.config.tied {
            return Ok(None);
        }
        let p = crate::weights_modelopt::projection(&self.main, self.names.head)?;
        if p.rows() != self.spec().vocab {
            return Err(Error::UnexpectedTensor);
        }
        Ok(Some(p))
    }

    /// Drops the mapped pages of layer `index` once it is uploaded (none: the
    /// embedding, norm and head) (checkpoint.zig:121 release).
    pub fn release(&self, index: Option<usize>) {
        match index {
            Some(i) => self
                .main
                .release(&format!("{}layers.{i}.", self.names.text)),
            None => {
                self.main.release(&self.text("embed_tokens"));
                self.main.release(&self.text("norm."));
                self.main.release(self.names.head);
            }
        }
        // Windows has no per-range advice: one trim of the process's set
        // after the step, not one per tensor
        tensorfold_core::platform::working_set::release();
    }

    /// Layer `index`, read and converted (checkpoint.zig:136 layer).
    ///
    /// # Errors
    /// An index past the layers, or a tensor read's refusal.
    pub fn layer(&self, index: usize) -> Result<crate::host::Layer<'_>, Error> {
        use crate::host::{Body, Full, Layer, Linear};
        let s = self.spec();
        if index >= s.n_layers {
            return Err(Error::InvalidModel);
        }
        let t = &self.main;
        let base = format!("{}layers.{index}.", self.names.text);
        let input_norm = norm(t, &format!("{base}input_layernorm.weight"))?;
        let post_norm = norm(t, &format!("{base}post_attention_layernorm.weight"))?;
        let mlp = read_mlp(t, &format!("{base}mlp."), s)?;
        if s.full(index) {
            let attn = format!("{base}self_attn.");
            return Ok(Layer {
                body: Body::Full(Full {
                    input_norm,
                    post_norm,
                    q: sub(t, &attn, "q_proj")?,
                    k: sub(t, &attn, "k_proj")?,
                    v: sub(t, &attn, "v_proj")?,
                    o: sub(t, &attn, "o_proj")?,
                    q_norm: sub_norm(t, &attn, "q_norm.weight")?,
                    k_norm: sub_norm(t, &attn, "k_norm.weight")?,
                    mlp,
                }),
            });
        }
        let lin = format!("{base}linear_attn.");
        Ok(Layer {
            body: Body::Linear(Linear {
                input_norm,
                post_norm,
                qkv: sub(t, &lin, "in_proj_qkv")?,
                z: sub(t, &lin, "in_proj_z")?,
                a: sub(t, &lin, "in_proj_a")?,
                b: sub(t, &lin, "in_proj_b")?,
                conv: sub_conv(t, &lin)?,
                a_log: sub_float(t, &lin, "A_log")?,
                dt_bias: sub_float(t, &lin, "dt_bias")?,
                gnorm: sub_float(t, &lin, "norm.weight")?,
                out: sub(t, &lin, "out_proj")?,
                mlp,
            }),
        })
    }

    /// Leftover main-table tensors once the vision tower, a tied head and a
    /// side-file MTP are scoped out (checkpoint.zig:216 unused).
    pub fn unused(&self) -> usize {
        if self.config.tied {
            self.main.skip(self.names.head);
        }
        // the image tower's own reader takes these
        self.main.skip("model.visual.");
        self.main.skip("vision_tower.");
        self.main.unused()
    }
    /// The MTP layer from an MTP side file or the model's own shards; none when
    /// absent (checkpoint.zig:183 mtp).
    ///
    /// # Errors
    /// A tensor read's refusal, a head without its first norm, or leftover
    /// side-file tensors.
    pub fn mtp(&self) -> Result<Option<crate::host::Mtp<'static>>, Error> {
        if matches!(self.config.quant, aggregate::Config::Bf16(_))
            && !self.config.modelopt
            && self.spec().mtp_layers > 0
        {
            eprintln!(
                "a bf16 checkpoint's MTP head is not read: its config declares {} MTP layers",
                self.spec().mtp_layers
            );
            return Err(Error::UnexpectedTensor);
        }
        // the source was selected in open
        let Some(source) = &self.mtp_source else {
            return Ok(None);
        };
        let m = if source.main {
            read_mtp(&self.main, self.spec())?
        } else {
            let mut cand =
                Table::open(&source.paths, "language_model.", self.config.quant.clone())?;
            cand.modelopt = self.config.modelopt;
            // `mtpSource` chose these files for a first norm
            if !cand.has_mtp_norm() {
                return Err(Error::MtpHeadWithoutNorm);
            }
            let m = read_mtp(&cand, self.spec())?;
            if source.side && cand.unused() != 0 {
                return Err(Error::UnusedQwen35Tensors);
            }
            m
        };
        if !source.main {
            self.main.skip("mtp.");
            self.main.skip("language_model.mtp.");
        }
        Ok(Some(m))
    }
}

/// The head's tensors under `mtp.`: the Qwen3 shape
/// (`pre_fc_norm_embedding`) or the Flash Next one (`norm_e`)
/// (checkpoint.zig:315 readMtp).
fn read_mtp(t: &Table, s: &Spec) -> Result<crate::host::Mtp<'static>, Error> {
    use crate::host::{Mtp, projection_static, tensor_static};
    let head = if t.has("mtp.head_proj.weight") {
        Some(projection_static(sub(t, "mtp.head_proj", "")?.clone()))
    } else {
        None
    };
    let fc = |t: &Table, key: &str| -> Result<Tensor<'static>, Error> {
        Ok(tensor_static(projection::float(t, key)?))
    };
    let pr = |t: &Table, key: &str| -> Result<Projection<'static>, Error> {
        Ok(projection_static(crate::weights_modelopt::projection(
            t, key,
        )?))
    };
    if !t.has("mtp.pre_fc_norm_embedding.weight") {
        return Ok(Mtp {
            fc_e_norm: fc(t, "mtp.norm_e.weight")?,
            fc_h_norm: fc(t, "mtp.norm_h.weight")?,
            fc_e: pr(t, "mtp.fc_e")?,
            fc_h: pr(t, "mtp.fc_h")?,
            q_norm: fc(t, "mtp.q_norm.weight")?,
            k_norm: fc(t, "mtp.k_norm.weight")?,
            q: pr(t, "mtp.q_proj")?,
            k: pr(t, "mtp.k_proj")?,
            v: pr(t, "mtp.v_proj")?,
            o: pr(t, "mtp.o_proj")?,
            final_norm: fc(t, "mtp.final_norm.weight")?,
            head,
            input_norm: None,
            post_norm: None,
            mlp: None,
            gated: false,
        });
    }
    let layer = "mtp.layers.0.";
    let attn = format!("{layer}self_attn.");
    let mlp = format!("{layer}mlp.");
    let halves = crate::host::halves(pr(t, "mtp.fc")?)?;
    let routed = t.has(&format!("{mlp}switch_mlp.up_proj.weight"))
        || t.has(&format!("{mlp}switch_mlp.up_proj.qweight"));
    let mut m = Mtp {
        fc_e_norm: fc(t, "mtp.pre_fc_norm_embedding.weight")?,
        fc_h_norm: fc(t, "mtp.pre_fc_norm_hidden.weight")?,
        fc_e: halves[0].clone(),
        fc_h: halves[1].clone(),
        q_norm: fc(t, &format!("{attn}q_norm.weight"))?,
        k_norm: fc(t, &format!("{attn}k_norm.weight"))?,
        q: pr(t, &format!("{attn}q_proj"))?,
        k: pr(t, &format!("{attn}k_proj"))?,
        v: pr(t, &format!("{attn}v_proj"))?,
        o: pr(t, &format!("{attn}o_proj"))?,
        final_norm: fc(t, "mtp.norm.weight")?,
        head,
        input_norm: Some(fc(t, &format!("{layer}input_layernorm.weight"))?),
        post_norm: Some(fc(t, &format!("{layer}post_attention_layernorm.weight"))?),
        mlp: Some(if routed {
            Mlp::Routed(crate::host::routed_static(expert_stack(t, &mlp, s)?))
        } else {
            Mlp::Dense(DenseMlp {
                gate: pr(t, &format!("{mlp}gate_proj"))?,
                up: pr(t, &format!("{mlp}up_proj"))?,
                down: pr(t, &format!("{mlp}down_proj"))?,
            })
        }),
        gated: true,
    };
    uncenter(&mut m);
    Ok(m)
}

/// Norms averaging under 0.5 are zero-centered (mlx-serve bakes only the
/// trunk's `1 + w`): add the 1 (checkpoint.zig:345 uncenter).
fn uncenter(m: &mut crate::host::Mtp<'static>) {
    use crate::host::tensor_static;
    let mut sum = 0f64;
    let mut n: usize = 0;
    let mut add = |t: &Tensor<'_>| {
        for chunk in t.data.chunks_exact(4) {
            sum += f64::from(f32::from_ne_bytes(chunk.try_into().expect("4 bytes")));
            n += 1;
        }
    };
    add(&m.fc_e_norm);
    add(&m.fc_h_norm);
    add(&m.q_norm);
    add(&m.k_norm);
    add(&m.final_norm);
    if let Some(t) = &m.input_norm {
        add(t);
    }
    if let Some(t) = &m.post_norm {
        add(t);
    }
    if sum >= 0.5 * n as f64 {
        return;
    }
    fn one(t: &Tensor<'_>) -> Tensor<'static> {
        let out: Vec<u8> = t
            .data
            .chunks_exact(4)
            .flat_map(|c| {
                let w = f32::from_ne_bytes(c.try_into().expect("4 bytes"));
                (w + 1.0).to_ne_bytes()
            })
            .collect();
        Tensor {
            dtype: t.dtype,
            shape: Box::leak(t.shape.to_vec().into_boxed_slice()),
            data: Box::leak(out.into_boxed_slice()),
        }
    }
    let _ = tensor_static;
    m.fc_e_norm = one(&m.fc_e_norm);
    m.fc_h_norm = one(&m.fc_h_norm);
    m.q_norm = one(&m.q_norm);
    m.k_norm = one(&m.k_norm);
    m.final_norm = one(&m.final_norm);
    if let Some(t) = &m.input_norm {
        m.input_norm = Some(one(t));
    }
    if let Some(t) = &m.post_norm {
        m.post_norm = Some(one(t));
    }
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

    /// The checkpoint reads its linear layer, embedding and head over the
    /// table, and refuses an index past its layers (checkpoint.zig:100-221).
    #[test]
    fn the_checkpoint_reads_its_layer_embedding_and_head() {
        use crate::host::Body;
        let d = temp_dir("struct");
        let small = [0u8; 8];
        let conv = [0u8; 8];
        let big = vec![0u8; 1000 * 8 * 2];
        let base = "language_model.model.layers.0.";
        let lin = "language_model.model.layers.0.linear_attn.";
        let text = "language_model.model.";
        let names: Vec<String> = [
            format!("{base}input_layernorm.weight"),
            format!("{base}post_attention_layernorm.weight"),
            format!("{base}mlp.gate_proj.weight"),
            format!("{base}mlp.up_proj.weight"),
            format!("{base}mlp.down_proj.weight"),
            format!("{lin}in_proj_qkv.weight"),
            format!("{lin}in_proj_z.weight"),
            format!("{lin}in_proj_a.weight"),
            format!("{lin}in_proj_b.weight"),
            format!("{lin}conv1d.weight"),
            format!("{lin}A_log"),
            format!("{lin}dt_bias"),
            format!("{lin}norm.weight"),
            format!("{lin}out_proj.weight"),
            format!("{text}embed_tokens.weight"),
            "language_model.lm_head.weight".to_owned(),
        ]
        .into_iter()
        .collect();
        let entries: Vec<FixtureEntry> = names
            .iter()
            .map(|n| {
                if n.ends_with("conv1d.weight") {
                    FixtureEntry {
                        name: n,
                        dtype: "BF16",
                        shape: &[2, 1, 2],
                        bytes: &conv,
                    }
                } else if n.ends_with("embed_tokens.weight") || n.ends_with("lm_head.weight") {
                    FixtureEntry {
                        name: n,
                        dtype: "BF16",
                        shape: &[1000, 8],
                        bytes: &big,
                    }
                } else {
                    FixtureEntry {
                        name: n,
                        dtype: "BF16",
                        shape: &[2, 2],
                        bytes: &small,
                    }
                }
            })
            .collect();
        let main = table(&d, &entries, aggregate::Config::Bf16(()));
        let c = Checkpoint {
            config: crate::weights_config::Config {
                spec: Spec::sample(),
                quant: aggregate::Config::Bf16(()),
                modelopt: false,
                tied: false,
                eos: vec![],
            },
            files: crate::table::Files::default(),
            main,
            names: Names::MLX,
            mtp_source: None,
        };
        let layer = c.layer(0).unwrap();
        assert!(matches!(layer.body, Body::Linear(_)));
        assert_eq!(c.embed().unwrap().rows(), 1000);
        assert!(c.head().unwrap().is_some());
        assert!(c.layer(24).is_err());
        assert_eq!(c.unused(), 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The MTP head reads from the main shards: its Qwen3-shape tensors load,
    /// and zero norms are uncentred by one; no source is no head
    /// (checkpoint.zig:183, 345).
    #[test]
    fn the_mtp_head_reads_and_uncentres_its_norms() {
        let d = temp_dir("mtp");
        let small = [0u8; 8];
        let fused = [0u8; 16];
        let norm = [0u8; 4];
        let names: Vec<(&str, &[usize], &[u8])> = vec![
            ("mtp.pre_fc_norm_embedding.weight", &[2], &norm),
            ("mtp.pre_fc_norm_hidden.weight", &[2], &norm),
            ("mtp.fc.weight", &[2, 4], &fused),
            ("mtp.layers.0.self_attn.q_norm.weight", &[2], &norm),
            ("mtp.layers.0.self_attn.k_norm.weight", &[2], &norm),
            ("mtp.layers.0.self_attn.q_proj.weight", &[2, 2], &small),
            ("mtp.layers.0.self_attn.k_proj.weight", &[2, 2], &small),
            ("mtp.layers.0.self_attn.v_proj.weight", &[2, 2], &small),
            ("mtp.layers.0.self_attn.o_proj.weight", &[2, 2], &small),
            ("mtp.norm.weight", &[2], &norm),
            ("mtp.layers.0.input_layernorm.weight", &[2], &norm),
            ("mtp.layers.0.post_attention_layernorm.weight", &[2], &norm),
            ("mtp.layers.0.mlp.gate_proj.weight", &[2, 2], &small),
            ("mtp.layers.0.mlp.up_proj.weight", &[2, 2], &small),
            ("mtp.layers.0.mlp.down_proj.weight", &[2, 2], &small),
        ];
        let entries: Vec<FixtureEntry> = names
            .iter()
            .map(|(name, shape, bytes)| FixtureEntry {
                name,
                dtype: "BF16",
                shape,
                bytes,
            })
            .collect();
        let main = table(&d, &entries, aggregate::Config::Bf16(()));
        let c = Checkpoint {
            config: crate::weights_config::Config {
                spec: Spec::sample(),
                quant: aggregate::Config::Bf16(()),
                modelopt: false,
                tied: false,
                eos: vec![],
            },
            files: crate::table::Files::default(),
            main,
            names: Names::MLX,
            mtp_source: Some(crate::table::MtpSource {
                paths: vec![],
                side: false,
                main: true,
            }),
        };
        let m = c.mtp().unwrap().unwrap();
        assert!(m.gated);
        assert!(m.input_norm.is_some() && m.post_norm.is_some());
        assert!(m.head.is_none());
        assert!(m.mlp.is_some());
        // the zero norms average below a half, so each gains one
        let first = f32::from_ne_bytes(m.fc_e_norm.data[..4].try_into().unwrap());
        assert_eq!(first, 1.0);
        // no source, no head
        let none = Checkpoint {
            mtp_source: None,
            ..c
        };
        assert!(none.mtp().unwrap().is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
