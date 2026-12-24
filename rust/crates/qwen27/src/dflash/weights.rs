//! Native DFlash tensors remain BF16 borrows; prepared quantized copies and
//! target embedding/head have separate owners.
//!
//! Port of `zig/src/families/qwen27/dflash/weights.zig` (125 lines) — the
//! graph, the inventory, and the name list.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_safetensors::{DType, Tensor};

use crate::checkpoint::{self};
pub use crate::checkpoint::Linear;
use crate::dflash::config::Config;

/// Why a draft graph refused (upstream dflash/weights.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    DraftNativeDType,
    ProjectionShape,
    DraftTensorCoverage,
    TargetBinding,
    BadAffine,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::MissingTensor => "the checkpoint has no tensor",
            Error::DraftNativeDType => "the draft's native tensor is not BF16",
            Error::ProjectionShape => "the projection's shape is wrong",
            Error::DraftTensorCoverage => "the draft tensors' coverage is wrong",
            Error::TargetBinding => "the target binding is wrong",
            Error::BadAffine => "the affine spec is invalid",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One sliding attention layer's pieces (upstream dflash/weights.zig:9
/// Attention).
pub struct Attention {
    pub q: Tensor<'static>,
    pub k: Tensor<'static>,
    pub v: Tensor<'static>,
    pub o: Tensor<'static>,
    pub q_norm: Tensor<'static>,
    pub k_norm: Tensor<'static>,
}

/// One depthwise conv's projection and base kernel (upstream
/// dflash/weights.zig:10  Conv).
pub struct Conv {
    pub projection: Tensor<'static>,
    pub base: Tensor<'static>,
}

/// An MLP's three projections (upstream dflash/weights.zig:11  Mlp).
pub struct Mlp {
    pub gate: Tensor<'static>,
    pub up: Tensor<'static>,
    pub down: Tensor<'static>,
}

/// One drafter layer (upstream dflash/weights.zig:12  Layer).
pub struct Layer {
    pub input_norm: Tensor<'static>,
    pub post_norm: Tensor<'static>,
    pub attention: Attention,
    pub mlp: Mlp,
    pub attention_conv: Conv,
    pub mlp_conv: Conv,
}

/// The source's tensor list (upstream dflash/weights.zig:13  Inventory).
pub struct Inventory<'a> {
    pub names: &'a [&'a str],
}

/// The drafter's whole graph (upstream dflash/weights.zig:14  Graph; the
/// tensors borrow the checkpoint's mmaps for the keep-open lifetime).
pub struct Graph {
    pub config: Config,
    pub layers: Vec<Layer>,
    pub fusion: Tensor<'static>,
    pub hidden_norm: Tensor<'static>,
    pub norm: Tensor<'static>,
    pub hidden_projection: Tensor<'static>,
    pub predecessor: Tensor<'static>,
    pub successor: Tensor<'static>,
    pub embed: Linear<'static>,
    pub head: Linear<'static>,
}

impl Graph {
    /// The borrowed native bytes (upstream dflash/weights.zig:22
    /// nativeBytes).
    pub fn native_bytes(&self) -> Result<usize, Error> {
        let mut total = 0usize;
        for t in [
            &self.fusion,
            &self.hidden_norm,
            &self.norm,
            &self.hidden_projection,
            &self.predecessor,
            &self.successor,
        ] {
            total = total.checked_add(t.data.len()).ok_or(Error::ProjectionShape)?;
        }
        for l in &self.layers {
            for t in [
                &l.input_norm,
                &l.post_norm,
                &l.attention.q,
                &l.attention.k,
                &l.attention.v,
                &l.attention.o,
                &l.attention.q_norm,
                &l.attention.k_norm,
                &l.mlp.gate,
                &l.mlp.up,
                &l.mlp.down,
                &l.attention_conv.projection,
                &l.attention_conv.base,
                &l.mlp_conv.projection,
                &l.mlp_conv.base,
            ] {
                total = total.checked_add(t.data.len()).ok_or(Error::ProjectionShape)?;
            }
        }
        Ok(total)
    }
}

const SUFFIXES: [&str; 15] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "attention_conv.kernel_projection.weight",
    "attention_conv.base_kernel",
    "mlp_conv.kernel_projection.weight",
    "mlp_conv.base_kernel",
];

const GLOBALS: [&str; 6] = [
    "fc.weight",
    "hidden_norm.weight",
    "norm.weight",
    "candidate_selector.hidden_projection.weight",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
];

/// The exact tensor names (upstream dflash/weights.zig:35  names).
pub fn names(c: &Config) -> Vec<String> {
    let mut result = Vec::with_capacity(c.tensor_count());
    for name in GLOBALS {
        result.push(name.to_string());
    }
    for i in 0..c.layers {
        for suffix in SUFFIXES {
            result.push(format!("layers.{i}.{suffix}"));
        }
    }
    result
}

/// The names cover exactly the config's own list (upstream dflash/weights.zig:52
/// inventory).
pub fn inventory(list: &[&str], c: &Config) -> Result<(), Error> {
    let expected = names(c);
    if list.len() != expected.len() {
        return Err(Error::DraftTensorCoverage);
    }
    let mut seen = std::collections::HashSet::new();
    for name in list {
        if !seen.insert(*name) {
            return Err(Error::DraftTensorCoverage);
        }
        if !expected.iter().any(|wanted| wanted == name) {
            return Err(Error::DraftTensorCoverage);
        }
    }
    Ok(())
}

/// The resolved tensor's 'static keep-open form (the engine keeps the
/// checkpoint open as long as the graph lives — the same contract the
/// qwen27 weights name).
type Resolve<'r> =
    &'r dyn Fn(&str) -> Result<Tensor<'static>, tensorfold_core::checkpoint::MissingTensor>;

fn get(resolve: Resolve<'_>, name: &str, dims: &[usize]) -> Result<Tensor<'static>, Error> {
    let t = resolve(name).map_err(|_| Error::MissingTensor)?;
    if t.dtype != DType::BF16 {
        return Err(Error::DraftNativeDType);
    }
    checkpoint::shape(&t, dims).map_err(|_| Error::ProjectionShape)?;
    // Safety: the engine keeps the checkpoint open as long as the graph
    // lives (the same keep-open contract the qwen27 weights name).
    Ok(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) })
}

fn layer_tensor(resolve: Resolve<'_>, i: usize, suffix: &str, dims: &[usize]) -> Result<Tensor<'static>, Error> {
    get(resolve, &format!("layers.{i}.{suffix}"), dims)
}

fn target(p: &Linear<'_>, c: &Config) -> Result<(), Error> {
    match p {
        Linear::Dense(t) => {
            if !checkpoint::floating(t.dtype) {
                return Err(Error::TargetBinding);
            }
            checkpoint::shape(t, &[c.vocab as usize, c.hidden as usize])
                .map_err(|_| Error::ProjectionShape)
        }
        Linear::Quantized { weight, scales, biases, format } => {
            checkpoint::validate(weight.clone(), Some(scales.clone()), Some(biases.clone()), Some(*format), c.vocab as usize, c.hidden as usize)
                .map(|_| ())
                .map_err(|_| Error::BadAffine)
        }
    }
}

/// The graph over the checkpoint's tensors (upstream dflash/weights.zig:77
/// load).
pub fn load(
    ck: &Checkpoint,
    source: &Inventory<'_>,
    c: &Config,
    embed: &Linear<'static>,
    head: &Linear<'static>,
) -> Result<Graph, Error> {
    // the closure's returned borrow outlives the local closure: the host
    // checkpoint outlives the graph by the caller's contract
    load_with(
        &|name| {
            let t = ck
                .get(name)
                .map_err(tensorfold_core::checkpoint::MissingTensor::from)?;
            // Safety: the caller keeps `ck` open as long as the graph.
            Ok(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) })
        },
        source,
        c,
        embed,
        head,
    )
}

/// The graph over a resolver's tensors (upstream's Source vtable: the
/// runtime resolves through the Metal checkpoint's buffers).
pub fn load_with(
    resolve: Resolve<'_>,
    source: &Inventory<'_>,
    c: &Config,
    embed: &Linear<'static>,
    head: &Linear<'static>,
) -> Result<Graph, Error> {
    c.check().map_err(|_| Error::BadAffine)?;
    inventory(source.names, c).map_err(|_| Error::DraftTensorCoverage)?;
    target(embed, c)?;
    target(head, c)?;
    let mut layers = Vec::with_capacity(c.layers as usize);
    for i in 0..c.layers as usize {
        layers.push(Layer {
            input_norm: layer_tensor(resolve, i, "input_layernorm.weight", &[c.hidden as usize])?,
            post_norm: layer_tensor(resolve, i, "post_attention_layernorm.weight", &[c.hidden as usize])?,
            attention: Attention {
                q: layer_tensor(resolve, i, "self_attn.q_proj.weight", &[c.q_width() as usize, c.hidden as usize])?,
                k: layer_tensor(resolve, i, "self_attn.k_proj.weight", &[c.kv_width() as usize, c.hidden as usize])?,
                v: layer_tensor(resolve, i, "self_attn.v_proj.weight", &[c.kv_width() as usize, c.hidden as usize])?,
                o: layer_tensor(resolve, i, "self_attn.o_proj.weight", &[c.hidden as usize, c.q_width() as usize])?,
                q_norm: layer_tensor(resolve, i, "self_attn.q_norm.weight", &[c.head_dim as usize])?,
                k_norm: layer_tensor(resolve, i, "self_attn.k_norm.weight", &[c.head_dim as usize])?,
            },
            mlp: Mlp {
                gate: layer_tensor(resolve, i, "mlp.gate_proj.weight", &[c.intermediate as usize, c.hidden as usize])?,
                up: layer_tensor(resolve, i, "mlp.up_proj.weight", &[c.intermediate as usize, c.hidden as usize])?,
                down: layer_tensor(resolve, i, "mlp.down_proj.weight", &[c.hidden as usize, c.intermediate as usize])?,
            },
            attention_conv: Conv {
                projection: layer_tensor(resolve, i, "attention_conv.kernel_projection.weight", &[c.dynamic_width() as usize, c.hidden as usize])?,
                base: layer_tensor(resolve, i, "attention_conv.base_kernel", &[2, 2, c.hidden as usize])?,
            },
            mlp_conv: Conv {
                projection: layer_tensor(resolve, i, "mlp_conv.kernel_projection.weight", &[c.dynamic_width() as usize, c.hidden as usize])?,
                base: layer_tensor(resolve, i, "mlp_conv.base_kernel", &[2, 2, c.hidden as usize])?,
            },
        });
    }
    Ok(Graph {
        config: *c,
        layers,
        fusion: get(resolve, "fc.weight", &[c.hidden as usize, c.tap_width() as usize])?,
        hidden_norm: get(resolve, "hidden_norm.weight", &[c.hidden as usize])?,
        norm: get(resolve, "norm.weight", &[c.hidden as usize])?,
        hidden_projection: get(
            resolve,
            "candidate_selector.hidden_projection.weight",
            &[c.rank as usize, c.hidden as usize],
        )?,
        predecessor: get(resolve, "candidate_selector.predecessor_codebook", &[c.vocab as usize, c.rank as usize])?,
        successor: get(resolve, "candidate_selector.successor_codebook", &[c.vocab as usize, c.rank as usize])?,
        embed: embed.clone(),
        head: head.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inventory is 81 exact names including unsuffixed BF16 codebooks
    /// (upstream's weights test).
    #[test]
    fn the_inventory_is_exact() {
        let list = names(&Config::default());
        let refs: Vec<&str> = list.iter().map(|s| s.as_str()).collect();
        inventory(&refs, &Config::default()).unwrap();
        assert_eq!(81, list.len());
        // a duplicate coverage refuses
        let mut swapped = refs.clone();
        swapped[0] = swapped[1];
        assert_eq!(Err(Error::DraftTensorCoverage), inventory(&swapped, &Config::default()));
    }
}
