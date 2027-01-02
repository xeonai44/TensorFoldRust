//! The complete target graph borrows native checkpoint tensors; only its
//! layer records are owned here.
//!
//! Port of `zig/src/families/qwen27/weights.zig` (163 lines) — the builder
//! over the shared checkpoint reader and the affine formats.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_safetensors::Tensor;

use crate::affine::Formats;
use crate::checkpoint::{self, Error, Linear};
use crate::config::{Config, Kind};

/// An MLP's three projections (upstream weights.zig:9  Mlp).
pub struct Mlp {
    pub gate: Linear<'static>,
    pub up: Linear<'static>,
    pub down: Linear<'static>,
}

/// A GDN mixer's five projections and four tensors (upstream weights.zig:10
/// Gdn).
pub struct Gdn {
    pub qkv: Linear<'static>,
    pub z: Linear<'static>,
    pub b: Linear<'static>,
    pub a: Linear<'static>,
    pub out: Linear<'static>,
    pub conv: Tensor<'static>,
    pub a_log: Tensor<'static>,
    pub dt_bias: Tensor<'static>,
    pub norm: Tensor<'static>,
}

/// A sparse attention mixer's four projections and two norms (upstream
/// weights.zig:11  Attention).
pub struct Attention {
    pub q: Linear<'static>,
    pub k: Linear<'static>,
    pub v: Linear<'static>,
    pub o: Linear<'static>,
    pub q_norm: Tensor<'static>,
    pub k_norm: Tensor<'static>,
}

/// The layer's mixer by kind (upstream weights.zig:12  Mixer; the two
/// arms' size difference rides behind the box-free enum as upstream's).
#[allow(clippy::large_enum_variant)]
pub enum Mixer {
    Linear(Gdn),
    Attention(Attention),
}

/// One layer's records (upstream weights.zig:13  Layer).
pub struct Layer {
    pub input_norm: Tensor<'static>,
    pub post_norm: Tensor<'static>,
    pub mlp: Mlp,
    pub mixer: Mixer,
}

/// The target graph (upstream weights.zig:14  Weights; the tensors borrow
/// the checkpoint's mmaps, which the caller keeps open as long as the
/// weights live — the port documents the lifetime instead of freeing).
pub struct Weights {
    /// the text namespace the tensors ride ("", or "language_model.")
    pub prefix: &'static str,
    pub embed: Linear<'static>,
    pub norm: Tensor<'static>,
    pub head: Linear<'static>,
    pub layers: Vec<Layer>,
    /// `head` borrows the embedding's tensors, so their bytes count once
    /// (upstream weights.zig:22).
    pub tied: bool,
}

fn linear_bytes(p: &Linear<'_>) -> usize {
    match p {
        Linear::Dense(t) => t.data.len(),
        Linear::Quantized {
            weight,
            scales,
            biases,
            ..
        } => weight.data.len() + scales.data.len() + biases.data.len(),
    }
}

impl Weights {
    /// The borrowed checkpoint bytes the graph rides (upstream
    /// weights.zig:29  tensorBytes).
    pub fn tensor_bytes(&self) -> Result<usize, Error> {
        let mut total = linear_bytes(&self.embed)
            .checked_add(if self.tied {
                0
            } else {
                linear_bytes(&self.head)
            })
            .and_then(|t| t.checked_add(self.norm.data.len()))
            .ok_or(Error::ProjectionShape)?;
        for l in &self.layers {
            total = total
                .checked_add(l.input_norm.data.len())
                .and_then(|t| t.checked_add(l.post_norm.data.len()))
                .ok_or(Error::ProjectionShape)?;
            for p in [&l.mlp.gate, &l.mlp.up, &l.mlp.down] {
                total = total
                    .checked_add(linear_bytes(p))
                    .ok_or(Error::ProjectionShape)?;
            }
            match &l.mixer {
                Mixer::Linear(g) => {
                    for p in [&g.qkv, &g.z, &g.b, &g.a, &g.out] {
                        total = total
                            .checked_add(linear_bytes(p))
                            .ok_or(Error::ProjectionShape)?;
                    }
                    for t in [&g.conv, &g.a_log, &g.dt_bias, &g.norm] {
                        total = total
                            .checked_add(t.data.len())
                            .ok_or(Error::ProjectionShape)?;
                    }
                }
                Mixer::Attention(a) => {
                    for p in [&a.q, &a.k, &a.v, &a.o] {
                        total = total
                            .checked_add(linear_bytes(p))
                            .ok_or(Error::ProjectionShape)?;
                    }
                    total = total
                        .checked_add(a.q_norm.data.len())
                        .and_then(|t| t.checked_add(a.k_norm.data.len()))
                        .ok_or(Error::ProjectionShape)?;
                }
            }
        }
        Ok(total)
    }
}

/// The text namespace the checkpoint spells its tensors in (upstream
/// weights.zig:62  namespace; both namespaces present is ambiguous).
fn namespace(ck: &Checkpoint) -> Result<&'static str, Error> {
    let mut found: Option<&'static str> = None;
    for prefix in ["", "language_model."] {
        let name = format!("{prefix}model.embed_tokens.weight");
        if ck.get(&name).is_ok() {
            if found.is_some() {
                return Err(Error::AmbiguousTextNamespace);
            }
            found = Some(if prefix.is_empty() {
                ""
            } else {
                "language_model."
            });
        }
    }
    found.ok_or(Error::MissingTensor)
}

/// The builder over the checkpoint and formats (upstream weights.zig:73
/// Builder; the prefix is decided once and the module names ride it).
struct Builder<'a> {
    ck: &'a Checkpoint,
    formats: &'a Formats,
    prefix: &'static str,
}

impl Builder<'_> {
    fn linear(&self, module: &str, n: usize, k: usize) -> Result<Linear<'static>, Error> {
        // Safety: the tensors borrow the checkpoint's mmaps; the caller
        // keeps the checkpoint open as long as the weights live, so the
        // borrowed views are extended to 'static under that contract.
        let name = format!("{}{}", self.prefix, module);
        let linear = checkpoint::linear(self.ck, self.formats, &name, n, k)?;
        Ok(unsafe { std::mem::transmute::<Linear<'_>, Linear<'static>>(linear) })
    }

    fn tensor(&self, module: &str, dims: &[usize]) -> Result<Tensor<'static>, Error> {
        let name = format!("{}{}", self.prefix, module);
        let t = self.ck.get(&name).map_err(|_| Error::MissingTensor)?;
        if !checkpoint::floating(t.dtype) {
            return Err(Error::ProjectionDType);
        }
        checkpoint::shape(&t, dims)?;
        Ok(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) })
    }

    fn conv(&self, module: &str, c: &Config) -> Result<Tensor<'static>, Error> {
        let name = format!("{}{}", self.prefix, module);
        let t = self.ck.get(&name).map_err(|_| Error::MissingTensor)?;
        if !checkpoint::floating(t.dtype) {
            return Err(Error::ProjectionDType);
        }
        if t.shape.len() == 2 {
            checkpoint::shape(&t, &[c.gdn_qkv_dim(), c.conv_kernel])?;
        } else if t.shape.len() == 3 && t.shape[1] == c.conv_kernel && t.shape[2] == 1 {
            checkpoint::shape(&t, &[c.gdn_qkv_dim(), c.conv_kernel, 1])?;
        } else if t.shape.len() == 3 && t.shape[1] == 1 && t.shape[2] == c.conv_kernel {
            checkpoint::shape(&t, &[c.gdn_qkv_dim(), 1, c.conv_kernel])?;
        } else {
            return Err(Error::ProjectionShape);
        }
        Ok(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) })
    }

    fn layer(&self, c: &Config, i: usize) -> Result<Layer, Error> {
        let p = format!("model.layers.{i}.");
        let mixer = match c.kind(i) {
            Kind::Linear => Mixer::Linear(Gdn {
                qkv: self.linear(
                    &format!("{p}linear_attn.in_proj_qkv"),
                    c.gdn_qkv_dim(),
                    c.hidden,
                )?,
                z: self.linear(
                    &format!("{p}linear_attn.in_proj_z"),
                    c.gdn_value_dim(),
                    c.hidden,
                )?,
                b: self.linear(&format!("{p}linear_attn.in_proj_b"), c.v_heads, c.hidden)?,
                a: self.linear(&format!("{p}linear_attn.in_proj_a"), c.v_heads, c.hidden)?,
                out: self.linear(
                    &format!("{p}linear_attn.out_proj"),
                    c.hidden,
                    c.gdn_value_dim(),
                )?,
                conv: self.conv(&format!("{p}linear_attn.conv1d.weight"), c)?,
                a_log: self.tensor(&format!("{p}linear_attn.A_log"), &[c.v_heads])?,
                dt_bias: self.tensor(&format!("{p}linear_attn.dt_bias"), &[c.v_heads])?,
                norm: self.tensor(&format!("{p}linear_attn.norm.weight"), &[c.dv])?,
            }),
            Kind::Attention => Mixer::Attention(Attention {
                q: self.linear(&format!("{p}self_attn.q_proj"), c.q_dim(), c.hidden)?,
                k: self.linear(&format!("{p}self_attn.k_proj"), c.kv_dim(), c.hidden)?,
                v: self.linear(&format!("{p}self_attn.v_proj"), c.kv_dim(), c.hidden)?,
                o: self.linear(
                    &format!("{p}self_attn.o_proj"),
                    c.hidden,
                    c.heads * c.head_dim,
                )?,
                q_norm: self.tensor(&format!("{p}self_attn.q_norm.weight"), &[c.head_dim])?,
                k_norm: self.tensor(&format!("{p}self_attn.k_norm.weight"), &[c.head_dim])?,
            }),
        };
        Ok(Layer {
            input_norm: self.tensor(&format!("{p}input_layernorm.weight"), &[c.hidden])?,
            post_norm: self.tensor(&format!("{p}post_attention_layernorm.weight"), &[c.hidden])?,
            mlp: Mlp {
                gate: self.linear(&format!("{p}mlp.gate_proj"), c.intermediate, c.hidden)?,
                up: self.linear(&format!("{p}mlp.up_proj"), c.intermediate, c.hidden)?,
                down: self.linear(&format!("{p}mlp.down_proj"), c.hidden, c.intermediate)?,
            },
            mixer,
        })
    }
}

/// The whole graph over the checkpoint's tensors (upstream weights.zig:131
/// load).
///
/// Safety/ownership: the tensors borrow the checkpoint's mmaps; the caller
/// keeps the Checkpoint open as long as the Weights live (the engine owns
/// both together). The 'static lifetime names that contract; upstream
/// frees the owned records in deinit and the port leaks nothing (the
/// checkpoint's maps drop with it).
pub fn load(ck: &Checkpoint, formats: &Formats, c: &Config) -> Result<Weights, Error> {
    let prefix = namespace(ck)?;
    let b = Builder {
        ck,
        formats,
        prefix,
    };
    let mut layers = Vec::with_capacity(c.layers);
    for i in 0..c.layers {
        layers.push(b.layer(c, i)?);
    }
    let stored = ck.get(&format!("{}lm_head.weight", b.prefix)).is_ok();
    let head_module =
        crate::tied_head::module(c.tied_head, stored).map_err(|_| Error::TiedHeadInCheckpoint)?;
    let embed = b.linear("model.embed_tokens", c.vocab, c.hidden)?;
    // A tied head reads the embedding's own borrowed tensors; cloning the
    // resolved Linear keeps the very same slices (no second lookup) and
    // `tied` makes tensor_bytes count them once (weights.zig:22, :166-167).
    let head = if c.tied_head {
        embed.clone()
    } else {
        b.linear(head_module, c.vocab, c.hidden)?
    };
    Ok(Weights {
        prefix,
        layers,
        embed,
        norm: b.tensor("model.norm.weight", &[c.hidden])?,
        head,
        tied: c.tied_head,
    })
}
