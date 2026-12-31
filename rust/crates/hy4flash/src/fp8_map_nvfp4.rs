//! An NVFP4 build's MLP tensors for the served path: dense FFN, shared
//! and routed experts NVFP4.
//!
//! Port of the host map half of `zig/src/families/hy4_flash/fp8_weights_nvfp4.zig`
//! (139 lines). Device uploads/readers stay CUDA gaps.
//!
//! Labelled adaptations: upstream `Stored.read(gpa, io, dir)` uses `std.Io`;
//! the port takes a `Path` and `std::fs`. `Moe.expert` takes the projection
//! name as `&str` instead of Zig's `comptime` string. The checkpoint error
//! maps to [`Error::UnexpectedTensor`].

use std::path::Path;

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::nvfp4_slice;
use tensorfold_safetensors::Tensor;

use crate::config::Text;
use crate::nvfp4_weights;

/// How a build stores its MLP projections: the official W8A16 FP8 release, or
/// a ModelOpt NVFP4 build.
///
/// Upstream: `fp8_weights_nvfp4.zig:13  pub const Stored`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    Fp8,
    Nvfp4,
}

/// The map's refusals (the subset this module raises).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnsupportedQuantization,
    UnsupportedHy4Quant,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnsupportedHy4Quant => "UnsupportedHy4Quant",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl Stored {
    /// An NVFP4 build carries `hf_quant_config.json` (ModelOpt NVFP4, groups
    /// of 16); the FP8 release does not.
    ///
    /// Upstream: `fp8_weights_nvfp4.zig:20  Stored.read`.
    ///
    /// # Errors
    /// [`Error::UnsupportedHy4Quant`] for a malformed or non-NVFP4 config,
    /// and [`Error::Io`] for a non-`NotFound` read failure.
    pub fn read(dir: &Path) -> Result<Stored, Error> {
        let path = dir.join("hf_quant_config.json");
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Stored::Fp8),
            Err(_) => return Err(Error::Io),
        };
        if bytes.len() > (1 << 20) {
            return Err(Error::Io);
        }
        nvfp4_weights::check_quant(&bytes).map_err(|_| Error::UnsupportedHy4Quant)?;
        Ok(Stored::Nvfp4)
    }
}

/// One NVFP4 projection as stored, borrowed from the checkpoint: codes, e4m3
/// scales a 16 inputs, `weight_scale_2`.
///
/// Upstream: `fp8_weights_nvfp4.zig:32  pub const Proj`.
pub type Proj<'a> = nvfp4_slice::Source<'a>;

/// A SwiGLU FFN of NVFP4 projections: the dense layer's MLP or the shared
/// expert, and the norm after it.
///
/// Upstream: `fp8_weights_nvfp4.zig:35  pub const Ffn`.
#[derive(Clone, Debug)]
pub struct Ffn<'a> {
    pub gate: Proj<'a>,
    pub up: Proj<'a>,
    pub down: Proj<'a>,
    pub post_norm: Tensor<'a>,
}

/// A MoE layer: router and latent projections bf16 as released, shared and
/// routed experts NVFP4.
///
/// Upstream: `fp8_weights_nvfp4.zig:38  pub const Moe`.
#[derive(Clone, Debug)]
pub struct Moe<'a> {
    pub router: Tensor<'a>,
    pub bias: Tensor<'a>,
    pub latent_down: Tensor<'a>,
    pub latent_up: Tensor<'a>,
    pub shared: Ffn<'a>,
    /// The routed experts are read one at a time by [`Moe::expert`] while the
    /// checkpoint is open.
    pub ck: &'a Checkpoint,
    pub layer: usize,
    pub experts: usize,
    pub width: usize,
    pub latent: usize,
}

impl<'a> Moe<'a> {
    /// Expert `e`'s projection `which` (`"gate_proj"`, `"up_proj"` or
    /// `"down_proj"`), its shape checked again.
    ///
    /// Upstream: `fp8_weights_nvfp4.zig:52  Moe.expert`.
    ///
    /// # Errors
    /// [`proj`]'s refusals; a name other than the three projections refuses
    /// [`Error::UnexpectedTensor`].
    pub fn expert(&self, e: usize, which: &str) -> Result<Proj<'a>, Error> {
        let down = which == "down_proj";
        if !down && which != "gate_proj" && which != "up_proj" {
            return Err(Error::UnexpectedTensor);
        }
        let module = format!("model.layers.{}.mlp.experts.{e}.{which}", self.layer);
        proj(
            self.ck,
            &module,
            if down { self.latent } else { self.width },
            if down { self.width } else { self.latent },
        )
    }
}

/// `module`'s NVFP4 tensors at `[n, k]`, read as stored and checked; the input
/// scale is marked used, not kept (W4A16).
///
/// Upstream: `fp8_weights_nvfp4.zig:62  pub fn proj`.
///
/// # Errors
/// [`nvfp4_slice::stored`]'s refusals mapped to [`Error::UnexpectedTensor`],
/// or [`Error::UnexpectedTensor`] when the scales are not plain, the input
/// scale is absent, or the logical dimensions differ.
pub fn proj<'a>(ck: &'a Checkpoint, module: &str, n: usize, k: usize) -> Result<Proj<'a>, Error> {
    let p = nvfp4_slice::stored(ck, module).map_err(|_| Error::UnexpectedTensor)?;
    if !matches!(p.scales, nvfp4_slice::Scales::Plain(_)) || p.input.is_none() {
        return Err(Error::UnexpectedTensor);
    }
    let d = nvfp4_slice::shapes(&p).map_err(|_| Error::UnexpectedTensor)?;
    if d.n != n || d.k != k {
        return Err(Error::UnexpectedTensor);
    }
    Ok(p)
}

fn ffn<'a>(
    ck: &'a Checkpoint,
    prefix: &str,
    h: usize,
    width: usize,
    norm: Tensor<'a>,
) -> Result<Ffn<'a>, Error> {
    Ok(Ffn {
        gate: proj(ck, &format!("{prefix}gate_proj"), width, h)?,
        up: proj(ck, &format!("{prefix}up_proj"), width, h)?,
        down: proj(ck, &format!("{prefix}down_proj"), h, width)?,
        post_norm: norm,
    })
}

/// Zero-based layer `i`'s dense MLP: gate, up and down NVFP4, post_fc2_norm
/// bf16.
///
/// Upstream: `fp8_weights_nvfp4.zig:80  pub fn dense`.
///
/// # Errors
/// [`ffn`]'s refusals or a checkpoint lookup refusal.
pub fn dense<'a>(ck: &'a Checkpoint, text: &Text, i: usize) -> Result<Ffn<'a>, Error> {
    let d = text.hidden_size as usize;
    let norm = ck
        .expect(
            &format!("model.layers.{i}.mlp.post_fc2_norm.weight"),
            tensorfold_safetensors::DType::BF16,
            &[d],
        )
        .map_err(|_| Error::UnexpectedTensor)?;
    ffn(
        ck,
        &format!("model.layers.{i}.mlp."),
        d,
        text.intermediate_size as usize,
        norm,
    )
}

/// Zero-based layer `i`'s MoE: every routed expert's three projections checked
/// here, so the map marks them used.
///
/// Upstream: `fp8_weights_nvfp4.zig:91  pub fn moe`.
///
/// # Errors
/// Checkpoint lookup refusals or [`proj`]'s refusals.
pub fn moe<'a>(ck: &'a Checkpoint, text: &Text, i: usize) -> Result<Moe<'a>, Error> {
    use tensorfold_safetensors::DType;
    let e = text.n_routed_experts as usize;
    let w = text.moe_intermediate_size as usize;
    let l = text.routed_expert_hidden_size as usize;
    let d = text.hidden_size as usize;
    let p = format!("model.layers.{i}.mlp.");
    let norm = ck
        .expect(&format!("{p}combine_output_norm.weight"), DType::BF16, &[d])
        .map_err(|_| Error::UnexpectedTensor)?;
    let m = Moe {
        router: ck
            .expect(&format!("{p}gate.weight"), DType::BF16, &[e, d])
            .map_err(|_| Error::UnexpectedTensor)?,
        bias: ck
            .expect(
                &format!("{p}gate.e_score_correction_bias"),
                DType::F32,
                &[e],
            )
            .map_err(|_| Error::UnexpectedTensor)?,
        latent_down: ck
            .expect(
                &format!("{p}routed_expert_down_proj.weight"),
                DType::BF16,
                &[l, d],
            )
            .map_err(|_| Error::UnexpectedTensor)?,
        latent_up: ck
            .expect(
                &format!("{p}routed_expert_up_proj.weight"),
                DType::BF16,
                &[d, l],
            )
            .map_err(|_| Error::UnexpectedTensor)?,
        shared: ffn(
            ck,
            &format!("{p}shared_experts."),
            d,
            w * text.n_shared_experts as usize,
            norm,
        )?,
        ck,
        layer: i,
        experts: e,
        width: w,
        latent: l,
    };
    for x in 0..e {
        let _ = m.expert(x, "gate_proj")?;
        let _ = m.expert(x, "up_proj")?;
        let _ = m.expert(x, "down_proj")?;
    }
    Ok(m)
}
