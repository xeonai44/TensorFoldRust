//! Native DFlash tensors remain BF16 borrows; prepared quantized copies and
//! the target embedding have separate owners.
//!
//! Port of `zig/src/families/dflash/weights.zig` (165 lines). The allocator
//! argument and manual free are gone: [`Graph`] owns its layer list and
//! borrows its native tensors from the [`Source`] for the graph's lifetime.

use std::collections::HashSet;

use tensorfold_core::dflash_checkpoint::{self, DType, Linear, Source, Tensor};

use crate::config::{self, Config, Variant};

pub use tensorfold_core::dflash_checkpoint::Tensor as NativeTensor;

/// Why a draft graph was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Config(config::Error),
    MissingTensor,
    ProjectionShape,
    ProjectionDType,
    UndeclaredAffine,
    MissingAffine,
    BadAffine,
    BadConfig,
    NotAffine,
    ConflictingAliases,
    DraftTensorCoverage,
    DraftNativeDType,
    TargetBinding,
    BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Config(e) => return e.fmt(f),
            Error::MissingTensor => "MissingTensor",
            Error::ProjectionShape => "ProjectionShape",
            Error::ProjectionDType => "ProjectionDType",
            Error::UndeclaredAffine => "UndeclaredAffine",
            Error::MissingAffine => "MissingAffine",
            Error::BadAffine => "BadAffine",
            Error::BadConfig => "BadConfig",
            Error::NotAffine => "NotAffine",
            Error::ConflictingAliases => "ConflictingAliases",
            Error::DraftTensorCoverage => "DraftTensorCoverage",
            Error::DraftNativeDType => "DraftNativeDType",
            Error::TargetBinding => "TargetBinding",
            Error::BufferSizeOverflow => "BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<dflash_checkpoint::Error> for Error {
    fn from(e: dflash_checkpoint::Error) -> Self {
        match e {
            dflash_checkpoint::Error::MissingTensor => Error::MissingTensor,
            dflash_checkpoint::Error::ProjectionShape => Error::ProjectionShape,
            dflash_checkpoint::Error::ProjectionDType => Error::ProjectionDType,
            dflash_checkpoint::Error::UndeclaredAffine => Error::UndeclaredAffine,
            dflash_checkpoint::Error::MissingAffine => Error::MissingAffine,
            dflash_checkpoint::Error::BadAffine => Error::BadAffine,
            dflash_checkpoint::Error::BadConfig => Error::BadConfig,
            dflash_checkpoint::Error::NotAffine => Error::NotAffine,
            dflash_checkpoint::Error::ConflictingAliases => Error::ConflictingAliases,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Upstream: `weights.zig:5  pub const Tensor = ck.Tensor`.
pub type TensorRef<'a> = Tensor<'a>;

/// One layer's attention tensors (upstream `weights.zig:6  pub const Attention`).
pub struct Attention<'a> {
    pub q: TensorRef<'a>,
    pub k: TensorRef<'a>,
    pub v: TensorRef<'a>,
    pub o: TensorRef<'a>,
    pub q_norm: TensorRef<'a>,
    pub k_norm: TensorRef<'a>,
}

/// One convolution's projection and base kernel
/// (upstream `weights.zig:7  pub const Conv`).
pub struct Conv<'a> {
    pub projection: TensorRef<'a>,
    pub base: TensorRef<'a>,
}

/// One layer's MLP tensors (upstream `weights.zig:8  pub const Mlp`).
pub struct Mlp<'a> {
    pub gate: TensorRef<'a>,
    pub up: TensorRef<'a>,
    pub down: TensorRef<'a>,
}

/// One layer's tensors (upstream `weights.zig:9  pub const Layer`).
pub struct Layer<'a> {
    pub input_norm: TensorRef<'a>,
    pub post_norm: TensorRef<'a>,
    pub attention: Attention<'a>,
    pub mlp: Mlp<'a>,
    pub attention_conv: Conv<'a>,
    pub mlp_conv: Conv<'a>,
}

/// A source and the names its inventory declares
/// (upstream `weights.zig:10  pub const Inventory`).
pub struct Inventory<'a, S: Source + ?Sized> {
    pub source: &'a S,
    pub names: &'a [String],
}

/// A loaded draft graph borrowing every native tensor from its source
/// (upstream `weights.zig:11  pub const Graph`).
pub struct Graph<'a> {
    pub config: Config,
    pub layers: Vec<Layer<'a>>,
    pub fusion: TensorRef<'a>,
    pub hidden_norm: TensorRef<'a>,
    pub norm: TensorRef<'a>,
    pub hidden_projection: TensorRef<'a>,
    pub predecessor: TensorRef<'a>,
    pub successor: TensorRef<'a>,
    pub embed: Linear<'a>,
}

impl Graph<'_> {
    /// Total native tensor bytes (upstream `weights.zig:26  pub fn nativeBytes`).
    ///
    /// # Errors
    /// [`Error::BufferSizeOverflow`] when the sum overflows.
    pub fn native_bytes(&self) -> Result<usize> {
        let mut total: usize = 0;
        for t in [
            &self.fusion,
            &self.hidden_norm,
            &self.norm,
            &self.hidden_projection,
            &self.predecessor,
            &self.successor,
        ] {
            total = total
                .checked_add(t.data.len())
                .ok_or(Error::BufferSizeOverflow)?;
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
                total = total
                    .checked_add(t.data.len())
                    .ok_or(Error::BufferSizeOverflow)?;
            }
        }
        Ok(total)
    }
}

/// Upstream: `weights.zig:35  const suffixes`.
const V1_SUFFIXES: [&str; 11] = [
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
];
/// All fifteen layer suffixes (upstream `weights.zig:35`).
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

/// The global tensor names, DFlash2's six then v1's three
/// (upstream `weights.zig:36  const globals`).
const GLOBALS: [&str; 6] = [
    "fc.weight",
    "hidden_norm.weight",
    "norm.weight",
    "candidate_selector.hidden_projection.weight",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
];
const V1_GLOBALS: [&str; 3] = ["fc.weight", "hidden_norm.weight", "norm.weight"];

/// A tensor a v1 draft does not have (its conv and selector slots): no
/// bytes, never bound to a kernel (upstream `weights.zig:41  pub const absent`).
pub const ABSENT: Tensor<'static> = Tensor {
    dtype: DType::BF16,
    shape: &[1],
    data: &[],
};

/// The draft's tensor names in load order (upstream `weights.zig:42  pub fn names`).
#[must_use]
pub fn names(c: &Config) -> Vec<String> {
    let v1 = c.variant == Variant::V1;
    let mut result = Vec::with_capacity(c.tensor_count());
    let globals: &[&str] = if v1 { &V1_GLOBALS } else { &GLOBALS };
    for name in globals {
        result.push((*name).to_owned());
    }
    let suffixes: &[&str] = if v1 { &V1_SUFFIXES } else { &SUFFIXES };
    for i in 0..c.layers as usize {
        for suffix in suffixes {
            result.push(format!("layers.{i}.{suffix}"));
        }
    }
    let _ = (V1_SUFFIXES.len(), SUFFIXES.len());
    result
}

/// Check that `list` is exactly the draft's expected names, each once
/// (upstream `weights.zig:64  fn inventory`).
///
/// # Errors
/// [`Error::DraftTensorCoverage`] for any count, duplicate or unknown name.
pub fn inventory(list: &[String], c: &Config) -> Result<()> {
    let expected = names(c);
    if list.len() != expected.len() {
        return Err(Error::DraftTensorCoverage);
    }
    let expected_set: HashSet<&str> = expected.iter().map(String::as_str).collect();
    let mut seen = HashSet::new();
    for name in list {
        if !seen.insert(name.as_str()) {
            return Err(Error::DraftTensorCoverage);
        }
        if !expected_set.contains(name.as_str()) {
            return Err(Error::DraftTensorCoverage);
        }
    }
    Ok(())
}

/// A tensor of BF16 and the declared shape
/// (upstream `weights.zig:80  fn get`).
fn get<'a, S: Source + ?Sized>(
    src: &'a S,
    name: &str,
    dims: &[usize],
) -> Result<TensorRef<'a>> {
    let t = src.get(name)?;
    if t.dtype != DType::BF16 {
        return Err(Error::DraftNativeDType);
    }
    dflash_checkpoint::shape(&t, dims)?;
    Ok(t)
}

/// `layers.i.suffix` of the declared shape
/// (upstream `weights.zig:86  fn layerTensor`).
fn layer_tensor<'a, S: Source + ?Sized>(
    src: &'a S,
    i: usize,
    suffix: &str,
    dims: &[usize],
) -> Result<TensorRef<'a>> {
    get(src, &format!("layers.{i}.{suffix}"), dims)
}

/// Check the target embedding against the draft geometry
/// (upstream `weights.zig:90  fn target`).
fn target(p: &Linear<'_>, c: &Config) -> Result<()> {
    match p {
        Linear::Dense(t) => {
            if !dflash_checkpoint::floating(t.dtype) {
                return Err(Error::TargetBinding);
            }
            dflash_checkpoint::shape(t, &[c.vocab as usize, c.hidden as usize])?;
        }
        Linear::Quantized {
            weight,
            scales,
            biases,
            format,
        } => {
            let _ = dflash_checkpoint::validate(
                weight.clone(),
                Some(scales.clone()),
                Some(biases.clone()),
                Some(*format),
                c.vocab as usize,
                c.hidden as usize,
            )?;
        }
    }
    Ok(())
}

/// Load a draft graph from its inventory and target embedding
/// (upstream `weights.zig:101  pub fn load`).
///
/// # Errors
/// A config, inventory, tensor or target-binding refusal.
pub fn load<'a, S: Source + ?Sized>(
    source: Inventory<'a, S>,
    c: Config,
    embed: Linear<'a>,
) -> Result<Graph<'a>> {
    c.check()?;
    inventory(source.names, &c)?;
    target(&embed, &c)?;
    let src = source.source;
    let layers = if c.variant == Variant::V1 {
        load_v1(src, &c)?
    } else {
        load_dflash2(src, &c)?
    };
    let (fusion, hidden_norm, norm, hidden_projection, predecessor, successor) =
        if c.variant == Variant::V1 {
            (
                get(src, "fc.weight", &[c.hidden as usize, c.tap_width() as usize])?,
                get(src, "hidden_norm.weight", &[c.hidden as usize])?,
                get(src, "norm.weight", &[c.hidden as usize])?,
                ABSENT,
                ABSENT,
                ABSENT,
            )
        } else {
            (
                get(src, "fc.weight", &[c.hidden as usize, c.tap_width() as usize])?,
                get(src, "hidden_norm.weight", &[c.hidden as usize])?,
                get(src, "norm.weight", &[c.hidden as usize])?,
                get(
                    src,
                    "candidate_selector.hidden_projection.weight",
                    &[c.rank as usize, c.hidden as usize],
                )?,
                get(
                    src,
                    "candidate_selector.predecessor_codebook",
                    &[c.vocab as usize, c.rank as usize],
                )?,
                get(
                    src,
                    "candidate_selector.successor_codebook",
                    &[c.vocab as usize, c.rank as usize],
                )?,
            )
        };
    Ok(Graph {
        config: c,
        layers,
        fusion,
        hidden_norm,
        norm,
        hidden_projection,
        predecessor,
        successor,
        embed,
    })
}

fn attention_layer<'a, S: Source + ?Sized>(
    src: &'a S,
    c: &Config,
    i: usize,
) -> Result<Attention<'a>> {
    Ok(Attention {
        q: layer_tensor(
            src,
            i,
            "self_attn.q_proj.weight",
            &[c.q_width() as usize, c.hidden as usize],
        )?,
        k: layer_tensor(
            src,
            i,
            "self_attn.k_proj.weight",
            &[c.kv_width() as usize, c.hidden as usize],
        )?,
        v: layer_tensor(
            src,
            i,
            "self_attn.v_proj.weight",
            &[c.kv_width() as usize, c.hidden as usize],
        )?,
        o: layer_tensor(
            src,
            i,
            "self_attn.o_proj.weight",
            &[c.hidden as usize, c.q_width() as usize],
        )?,
        q_norm: layer_tensor(src, i, "self_attn.q_norm.weight", &[c.head_dim as usize])?,
        k_norm: layer_tensor(src, i, "self_attn.k_norm.weight", &[c.head_dim as usize])?,
    })
}

fn mlp_layer<'a, S: Source + ?Sized>(src: &'a S, c: &Config, i: usize) -> Result<Mlp<'a>> {
    Ok(Mlp {
        gate: layer_tensor(
            src,
            i,
            "mlp.gate_proj.weight",
            &[c.intermediate as usize, c.hidden as usize],
        )?,
        up: layer_tensor(
            src,
            i,
            "mlp.up_proj.weight",
            &[c.intermediate as usize, c.hidden as usize],
        )?,
        down: layer_tensor(
            src,
            i,
            "mlp.down_proj.weight",
            &[c.hidden as usize, c.intermediate as usize],
        )?,
    })
}

fn load_dflash2<'a, S: Source + ?Sized>(src: &'a S, c: &Config) -> Result<Vec<Layer<'a>>> {
    let mut layers = Vec::with_capacity(c.layers as usize);
    for i in 0..c.layers as usize {
        layers.push(Layer {
            input_norm: layer_tensor(
                src,
                i,
                "input_layernorm.weight",
                &[c.hidden as usize],
            )?,
            post_norm: layer_tensor(
                src,
                i,
                "post_attention_layernorm.weight",
                &[c.hidden as usize],
            )?,
            attention: attention_layer(src, c, i)?,
            mlp: mlp_layer(src, c, i)?,
            attention_conv: Conv {
                projection: layer_tensor(
                    src,
                    i,
                    "attention_conv.kernel_projection.weight",
                    &[c.dynamic_width() as usize, c.hidden as usize],
                )?,
                base: layer_tensor(
                    src,
                    i,
                    "attention_conv.base_kernel",
                    &[2, 2, c.hidden as usize],
                )?,
            },
            mlp_conv: Conv {
                projection: layer_tensor(
                    src,
                    i,
                    "mlp_conv.kernel_projection.weight",
                    &[c.dynamic_width() as usize, c.hidden as usize],
                )?,
                base: layer_tensor(
                    src,
                    i,
                    "mlp_conv.base_kernel",
                    &[2, 2, c.hidden as usize],
                )?,
            },
        });
    }
    Ok(layers)
}

/// v1 layers: the qwen3 body alone; the conv and selector slots stay
/// [`ABSENT`] (upstream `weights.zig:121  fn loadV1`).
fn load_v1<'a, S: Source + ?Sized>(src: &'a S, c: &Config) -> Result<Vec<Layer<'a>>> {
    let mut layers = Vec::with_capacity(c.layers as usize);
    for i in 0..c.layers as usize {
        layers.push(Layer {
            input_norm: layer_tensor(
                src,
                i,
                "input_layernorm.weight",
                &[c.hidden as usize],
            )?,
            post_norm: layer_tensor(
                src,
                i,
                "post_attention_layernorm.weight",
                &[c.hidden as usize],
            )?,
            attention: attention_layer(src, c, i)?,
            mlp: mlp_layer(src, c, i)?,
            attention_conv: Conv {
                projection: ABSENT,
                base: ABSENT,
            },
            mlp_conv: Conv {
                projection: ABSENT,
                base: ABSENT,
            },
        });
    }
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{FLINT_TAP_IDS, TAP_IDS};

    fn v1_config() -> Config {
        let mut c = Config {
            variant: Variant::V1,
            hidden: 4096,
            intermediate: 12288,
            layers: 6,
            target_layers: 32,
            block: 16,
            mask: 248077,
            window: 4096,
            group: 0,
            conv: 0,
            rank: 0,
            topk: 16,
            taps: [1, 5, 9, 13, 17, 21, 25, 29],
            tap_count: 8,
            ..Config::default()
        };
        c.full[5] = true;
        c
    }

    /// Mirrors `weights.zig:134  test "a DFlash v1 inventory is its sixty-nine qwen3 names, no conv or selector"`.
    #[test]
    fn a_dflash_v1_inventory_is_its_sixty_nine_qwen3_names_no_conv_or_selector() {
        let c = v1_config();
        c.check().unwrap();
        let list = names(&c);
        inventory(&list, &c).unwrap();
        assert_eq!(69, list.len());
        for name in &list {
            assert!(!name.contains("conv"));
            assert!(!name.contains("selector"));
        }
        assert_eq!("fc.weight", list[0]);
        assert_eq!(
            "layers.5.mlp.down_proj.weight",
            list[list.len() - 1]
        );
    }

    /// Mirrors `weights.zig:151  test "inventory is81exact names including unsuffixed BF16codebooks"`.
    #[test]
    fn inventory_is_81_exact_names_including_unsuffixed_bf16_codebooks() {
        let c = Config::default();
        let mut list = names(&c);
        inventory(&list, &c).unwrap();
        assert_eq!(81, list.len());
        list[0] = list[1].clone();
        assert_eq!(Err(Error::DraftTensorCoverage), inventory(&list, &c));
        let _ = (FLINT_TAP_IDS, TAP_IDS);
    }
}
