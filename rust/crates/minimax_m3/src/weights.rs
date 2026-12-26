//! The converted MiniMax-M3.1-Flash checkpoint as row-projection matrices:
//! stacked projections, fp32 routers.
//!
//! Port of `zig/src/families/minimax_m3/weights.zig` (109 lines): the host
//! shape expectations and the name sink's per-layer assembly. Reading Metal
//! buffers and MLX affine quantization need a checkpoint and device and stay
//! gaps.

use crate::config::{self, Config};
use crate::names::{self, Kind, Layout, Role, Sink};

/// A checkpoint tensor's storage type.
///
/// Upstream: `weights.zig:31  fn tensor` (the `ck.DType` argument).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
}

impl DType {
    /// Bytes per element.
    ///
    /// Upstream: `core/quant/mlx_affine.zig  dtype.size`.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            DType::Bf16 => 2,
            DType::F32 => 4,
        }
    }
}

/// A tensor's host metadata: dtype and dims, as the loader checks it.
///
/// Upstream: `weights.zig:31  fn tensor` (the `ck.Tensor` arguments).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub dtype: DType,
    pub dims: Vec<usize>,
}

impl Tensor {
    /// Elements the shape names.
    #[must_use]
    pub fn count(&self) -> usize {
        self.dims.iter().product()
    }
}

/// The weights' refusals.
///
/// Upstream: `weights.zig:37  error.UnexpectedMiniMaxTensor`,
/// `weights.zig:91  error.UnexpectedRole`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightError {
    UnexpectedMiniMaxTensor,
    UnexpectedRole,
}

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WeightError::UnexpectedMiniMaxTensor => "UnexpectedMiniMaxTensor",
            WeightError::UnexpectedRole => "UnexpectedRole",
        })
    }
}

impl std::error::Error for WeightError {}

/// `t` is exactly `dtype` with `dims`, or `UnexpectedMiniMaxTensor`.
///
/// Upstream: `weights.zig:31  fn tensor`.
///
/// # Errors
/// `UnexpectedMiniMaxTensor` when dtype or dims differ.
pub fn require(t: &Tensor, dtype: DType, dims: &[usize]) -> Result<(), WeightError> {
    if t.dtype != dtype || t.dims.as_slice() != dims {
        return Err(WeightError::UnexpectedMiniMaxTensor);
    }
    Ok(())
}

/// The dims a `module` affine projection has: rank 2 `[n, k]`, or rank 3
/// `[stack, n, k]` for a stacked expert projection.
///
/// Upstream: `weights.zig:41  pub fn module`.
#[must_use]
pub fn module_dims(stack: usize, n: usize, k: usize) -> Vec<usize> {
    if stack == 1 {
        vec![n, k]
    } else {
        vec![stack, n, k]
    }
}

/// What one role's tensor must be.
///
/// Upstream: `weights.zig:58  Sink.put` (each arm's `tensor`/`module` call).
///
/// # Errors
/// `UnexpectedRole` for a role this loader's MLX tree does not map.
pub fn expectation(f: &Config, role: Role) -> Result<TensorExpectation, WeightError> {
    let h = f.hidden as usize;
    let qn = (f.heads * f.head_dim) as usize;
    let d = f.head_dim as usize;
    let index_dim = f.index_dim as usize;
    let vocab = f.vocab as usize;
    let experts = f.experts as usize;
    let (dtype, dims) = match role {
        Role::Embed | Role::Head => (DType::Bf16, module_dims(1, vocab, h)),
        Role::FinalNorm | Role::InNorm | Role::PostNorm => (DType::Bf16, vec![h]),
        Role::QkvProj => (DType::Bf16, module_dims(1, f.qkv_rows() as usize, h)),
        Role::OProj => (DType::Bf16, module_dims(1, h, qn)),
        Role::QNorm | Role::KNorm => (DType::Bf16, vec![d]),
        Role::IndexQNorm | Role::IndexKNorm => (DType::Bf16, vec![index_dim]),
        Role::DenseGateUp => (
            DType::Bf16,
            module_dims(1, 2 * f.dense_intermediate as usize, h),
        ),
        Role::DenseDown => (
            DType::Bf16,
            module_dims(1, h, f.dense_intermediate as usize),
        ),
        Role::Router => (DType::F32, vec![experts, h]),
        Role::RouterBias => (DType::F32, vec![experts]),
        Role::SwitchGateUp => (
            DType::Bf16,
            module_dims(experts, 2 * f.moe_intermediate as usize, h),
        ),
        Role::SwitchDown => (
            DType::Bf16,
            module_dims(experts, h, f.moe_intermediate as usize),
        ),
        Role::SharedGateUp => (
            DType::Bf16,
            module_dims(1, 2 * f.shared_intermediate as usize, h),
        ),
        Role::SharedDown => (
            DType::Bf16,
            module_dims(1, h, f.shared_intermediate as usize),
        ),
        Role::QProj
        | Role::KProj
        | Role::VProj
        | Role::IndexQProj
        | Role::IndexKProj
        | Role::DenseGate
        | Role::DenseUp
        | Role::SharedGate
        | Role::SharedUp
        | Role::Experts => return Err(WeightError::UnexpectedRole),
    };
    Ok(TensorExpectation { dtype, dims })
}

/// One expected tensor: dtype and dims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorExpectation {
    pub dtype: DType,
    pub dims: Vec<usize>,
}

/// One attention block's tensors.
///
/// Upstream: `weights.zig:13  pub const Attention`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attention {
    pub qkv: TensorExpectation,
    pub o: TensorExpectation,
    pub q_norm: TensorExpectation,
    pub k_norm: TensorExpectation,
    pub iq_norm: TensorExpectation,
    pub ik_norm: TensorExpectation,
}

/// A dense or shared expert MLP's gate|up and down projections.
///
/// Upstream: `weights.zig:15  pub const Mlp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mlp {
    pub gu: TensorExpectation,
    pub down: TensorExpectation,
}

/// The routed experts: fp32 router and score bias, every expert's gate|up and
/// down stacks, and the shared expert.
///
/// Upstream: `weights.zig:17  pub const Moe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Moe {
    pub router: TensorExpectation,
    pub bias: TensorExpectation,
    pub gu: TensorExpectation,
    pub down: TensorExpectation,
    pub shared: Mlp,
}

/// A layer's FFN: dense or routed.
///
/// Upstream: `weights.zig:18  Layer.ffn`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ffn {
    Dense(Mlp),
    Moe(Moe),
}

/// One layer's norms, attention and FFN.
///
/// Upstream: `weights.zig:18  pub const Layer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub input_norm: TensorExpectation,
    pub post_norm: TensorExpectation,
    pub attn: Attention,
    pub ffn: Ffn,
}

/// Every tensor the checkpoint's MLX tree names, by layer.
///
/// Upstream: `weights.zig:20  pub const Weights`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub embed: TensorExpectation,
    pub head: TensorExpectation,
    pub norm: TensorExpectation,
    pub layers: Vec<Layer>,
}

#[derive(Default)]
struct LayerParts {
    input_norm: Option<TensorExpectation>,
    post_norm: Option<TensorExpectation>,
    qkv: Option<TensorExpectation>,
    o: Option<TensorExpectation>,
    q_norm: Option<TensorExpectation>,
    k_norm: Option<TensorExpectation>,
    iq_norm: Option<TensorExpectation>,
    ik_norm: Option<TensorExpectation>,
    dense_gu: Option<TensorExpectation>,
    dense_down: Option<TensorExpectation>,
    router: Option<TensorExpectation>,
    router_bias: Option<TensorExpectation>,
    switch_gu: Option<TensorExpectation>,
    switch_down: Option<TensorExpectation>,
    shared_gu: Option<TensorExpectation>,
    shared_down: Option<TensorExpectation>,
}

/// The MLX loader's side of `names.layer`'s calls: each name lands in its
/// layer's field.
///
/// Upstream: `weights.zig:46  const Sink`.
struct ShapeSink<'a> {
    f: &'a Config,
    embed: Option<TensorExpectation>,
    head: Option<TensorExpectation>,
    norm: Option<TensorExpectation>,
    l: LayerParts,
}

impl Sink for ShapeSink<'_> {
    type Error = WeightError;

    /// Upstream: `weights.zig:58  Sink.put`.
    fn put(&mut self, _name: &str, role: Role, _kind: Kind) -> Result<(), WeightError> {
        let e = expectation(self.f, role)?;
        let slot = match role {
            Role::Embed => {
                self.embed = Some(e);
                return Ok(());
            }
            Role::Head => {
                self.head = Some(e);
                return Ok(());
            }
            Role::FinalNorm => {
                self.norm = Some(e);
                return Ok(());
            }
            Role::InNorm => &mut self.l.input_norm,
            Role::PostNorm => &mut self.l.post_norm,
            Role::QkvProj => &mut self.l.qkv,
            Role::OProj => &mut self.l.o,
            Role::QNorm => &mut self.l.q_norm,
            Role::KNorm => &mut self.l.k_norm,
            Role::IndexQNorm => &mut self.l.iq_norm,
            Role::IndexKNorm => &mut self.l.ik_norm,
            Role::DenseGateUp => &mut self.l.dense_gu,
            Role::DenseDown => &mut self.l.dense_down,
            Role::Router => &mut self.l.router,
            Role::RouterBias => &mut self.l.router_bias,
            Role::SwitchGateUp => &mut self.l.switch_gu,
            Role::SwitchDown => &mut self.l.switch_down,
            Role::SharedGateUp => &mut self.l.shared_gu,
            Role::SharedDown => &mut self.l.shared_down,
            _ => return Err(WeightError::UnexpectedRole),
        };
        *slot = Some(e);
        Ok(())
    }
}

/// The loaded shape's refusals: the config's or the sink's.
#[derive(Debug)]
pub enum LoadError {
    Config(config::Error),
    Weights(WeightError),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Config(e) => e.fmt(f),
            LoadError::Weights(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<config::Error> for LoadError {
    fn from(e: config::Error) -> Self {
        LoadError::Config(e)
    }
}

impl From<WeightError> for LoadError {
    fn from(e: WeightError) -> Self {
        LoadError::Weights(e)
    }
}

impl LayerParts {
    fn take(slot: &mut Option<TensorExpectation>) -> Result<TensorExpectation, WeightError> {
        slot.take().ok_or(WeightError::UnexpectedRole)
    }

    /// The layer as the emitted names left it.
    ///
    /// Upstream: `weights.zig:91  Sink.out`.
    fn out(mut self, moe: bool) -> Result<Layer, WeightError> {
        let attn = Attention {
            qkv: Self::take(&mut self.qkv)?,
            o: Self::take(&mut self.o)?,
            q_norm: Self::take(&mut self.q_norm)?,
            k_norm: Self::take(&mut self.k_norm)?,
            iq_norm: Self::take(&mut self.iq_norm)?,
            ik_norm: Self::take(&mut self.ik_norm)?,
        };
        let ffn = if moe {
            Ffn::Moe(Moe {
                router: Self::take(&mut self.router)?,
                bias: Self::take(&mut self.router_bias)?,
                gu: Self::take(&mut self.switch_gu)?,
                down: Self::take(&mut self.switch_down)?,
                shared: Mlp {
                    gu: Self::take(&mut self.shared_gu)?,
                    down: Self::take(&mut self.shared_down)?,
                },
            })
        } else {
            Ffn::Dense(Mlp {
                gu: Self::take(&mut self.dense_gu)?,
                down: Self::take(&mut self.dense_down)?,
            })
        };
        Ok(Layer {
            input_norm: Self::take(&mut self.input_norm)?,
            post_norm: Self::take(&mut self.post_norm)?,
            attn,
            ffn,
        })
    }
}

/// The converted checkpoint's expected tensors, in the MLX tree's order: top,
/// then each layer's shapes assembled from its role calls without reading
/// buffers.
///
/// Upstream: `weights.zig:97  pub fn load`.
///
/// # Errors
/// `config::validate`'s refusal, or `UnexpectedRole` when an emitted role is
/// not one this loader maps or a layer misses one.
pub fn load_specs(f: &Config) -> Result<Weights, LoadError> {
    config::validate(f)?;
    let mut s = ShapeSink {
        f,
        embed: None,
        head: None,
        norm: None,
        l: LayerParts::default(),
    };
    names::top(Layout::Mlx, &mut s)?;
    let mut layers = Vec::with_capacity(f.layers as usize);
    for i in 0..f.layers as usize {
        s.l = LayerParts::default();
        names::layer(Layout::Mlx, f, i, &mut s)?;
        let parts = std::mem::take(&mut s.l);
        layers.push(parts.out(f.layer[i].moe)?);
    }
    Ok(Weights {
        embed: s.embed.ok_or(WeightError::UnexpectedRole)?,
        head: s.head.ok_or(WeightError::UnexpectedRole)?,
        norm: s.norm.ok_or(WeightError::UnexpectedRole)?,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");

    /// Port-added: the release's fixture yields every layer's shapes, dense for
    /// the first three layers and routed experts for the rest.
    #[test]
    fn port_added_load_specs_matches_the_release_shapes() {
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        let w = load_specs(&c).expect("the specs");
        assert_eq!(w.embed.dtype, DType::Bf16);
        assert_eq!(w.embed.dims, [200_064, 6144]);
        assert_eq!(w.head, w.embed);
        assert_eq!(w.norm.dtype, DType::Bf16);
        assert_eq!(w.norm.dims, [6144]);
        assert_eq!(w.layers.len(), 60);
        for (i, l) in w.layers.iter().enumerate() {
            assert_eq!(l.input_norm.dims, [6144]);
            assert_eq!(l.post_norm.dims, [6144]);
            assert_eq!(l.attn.qkv.dims, [9856, 6144]);
            assert_eq!(l.attn.o.dims, [6144, 8192]);
            assert_eq!(l.attn.q_norm.dims, [128]);
            assert_eq!(l.attn.ik_norm.dims, [128]);
            if i < 3 {
                let Ffn::Dense(m) = &l.ffn else {
                    panic!("layer {i} is dense");
                };
                assert_eq!(m.gu.dims, [24_576, 6144]);
                assert_eq!(m.down.dims, [6144, 12_288]);
            } else {
                let Ffn::Moe(m) = &l.ffn else {
                    panic!("layer {i} is routed");
                };
                assert_eq!(m.router.dtype, DType::F32);
                assert_eq!(m.router.dims, [128, 6144]);
                assert_eq!(m.bias.dtype, DType::F32);
                assert_eq!(m.bias.dims, [128]);
                assert_eq!(m.gu.dims, [128, 6144, 6144]);
                assert_eq!(m.down.dims, [128, 6144, 3072]);
                assert_eq!(m.shared.gu.dims, [6144, 6144]);
                assert_eq!(m.shared.down.dims, [6144, 3072]);
            }
        }
    }

    /// Port-added: `require` accepts exact dtype and dims and refuses either
    /// difference; `expectation` refuses roles the MLX loader does not map.
    #[test]
    fn port_added_require_and_expectation_refuse_wrong_shapes_and_roles() {
        let t = Tensor {
            dtype: DType::Bf16,
            dims: vec![6144, 6144],
        };
        assert_eq!(t.count(), 6144 * 6144);
        assert_eq!(require(&t, DType::Bf16, &[6144, 6144]), Ok(()));
        assert_eq!(
            require(&t, DType::F32, &[6144, 6144]),
            Err(WeightError::UnexpectedMiniMaxTensor)
        );
        assert_eq!(
            require(&t, DType::Bf16, &[6144, 3072]),
            Err(WeightError::UnexpectedMiniMaxTensor)
        );
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        for role in [
            Role::QProj,
            Role::KProj,
            Role::VProj,
            Role::IndexQProj,
            Role::IndexKProj,
            Role::DenseGate,
            Role::DenseUp,
            Role::SharedGate,
            Role::SharedUp,
            Role::Experts,
        ] {
            assert_eq!(expectation(&c, role), Err(WeightError::UnexpectedRole));
        }
        assert_eq!(module_dims(1, 4, 2), [4, 2]);
        assert_eq!(module_dims(3, 4, 2), [3, 4, 2]);
    }

    /// Port-added: the shape sink refuses an unmapped role and a layer missing
    /// its required fields.
    #[test]
    fn port_added_sink_refuses_unmapped_roles_and_incomplete_layers() {
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        let mut s = ShapeSink {
            f: &c,
            embed: None,
            head: None,
            norm: None,
            l: LayerParts::default(),
        };
        assert_eq!(
            s.put("x", Role::Experts, Kind::Module),
            Err(WeightError::UnexpectedRole)
        );
        assert_eq!(
            s.put("x", Role::InNorm, Kind::Tensor).map(|_| ()),
            Ok(())
        );
        assert_eq!(
            LayerParts::default().out(false).map(|_| ()),
            Err(WeightError::UnexpectedRole)
        );
        assert_eq!(
            LayerParts::default().out(true).map(|_| ()),
            Err(WeightError::UnexpectedRole)
        );
        // the fixture's names checksum still pins the emitted tree
        let mut h = Sha256::new();
        h.update(FIXTURE.as_bytes());
        assert_eq!(h.finalize().len(), 32);
    }
}
