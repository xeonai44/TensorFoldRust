//! Tiny owned BF16 fixtures exercise native metadata and callback schedules
//! without a model or GPU.
//!
//! Port of `zig/src/families/dflash/fixtures.zig` (88 lines). The arena and
//! allocator arguments are replaced by owned `Vec`s; the [`Source`]
//! implementation lends the same borrowed tensor views.

use tensorfold_core::dflash_checkpoint::{Error as CheckpointError, Linear, Source, Tensor};
use tensorfold_core::dflash_checkpoint::DType;

use crate::config::{Config, TAP_IDS, Variant};
use crate::weights::{self, Graph, Inventory};

/// A tiny DFlash2 draft (upstream `fixtures.zig:6  pub const toy`).
pub const TOY: Config = Config {
    variant: Variant::Dflash2,
    causal: false,
    hidden: 64,
    intermediate: 128,
    layers: 5,
    vocab: 64,
    heads: 8,
    kv_heads: 4,
    head_dim: 8,
    target_layers: 64,
    block: 8,
    mask: 63,
    window: 16,
    group: 16,
    conv: 2,
    rank: 16,
    topk: 2,
    eps: 1e-6,
    theta: 10000000.0,
    taps: TAP_IDS,
    tap_count: 5,
    full: [false; 8],
    history: 0,
};

/// A tiny DFlash v1 draft: three taps of an eight-layer target, a
/// sixteen-row block, its last layer full
/// (upstream `fixtures.zig:8  pub const toy_v1`).
pub const TOY_V1: Config = Config {
    variant: Variant::V1,
    causal: false,
    hidden: 64,
    intermediate: 128,
    layers: 3,
    vocab: 64,
    heads: 8,
    kv_heads: 4,
    head_dim: 8,
    target_layers: 8,
    block: 16,
    mask: 62,
    window: 32,
    group: 0,
    conv: 0,
    rank: 0,
    topk: 2,
    eps: 1e-6,
    theta: 10000000.0,
    taps: [1, 3, 5, 0, 0, 0, 0, 0],
    tap_count: 3,
    full: [false, false, true, false, false, false, false, false],
    history: 0,
};

/// Zeroed tensors for every name a draft of config `c` reads
/// (upstream `fixtures.zig:11  pub const Store`).
pub struct Store {
    pub config: Config,
    keys: Vec<String>,
    names_shapes: Vec<Vec<usize>>,
    tensors: Vec<Vec<u8>>,
    dtypes: Vec<DType>,
    embed_shape: [usize; 2],
    embed_data: Vec<u8>,
}

impl Store {
    /// The tiny DFlash2 store (upstream `fixtures.zig:17  pub fn init`).
    #[must_use]
    pub fn init() -> Store {
        Store::init_config(TOY)
    }

    /// Zeroed tensors for every name the draft of config `c` reads
    /// (upstream `fixtures.zig:21  pub fn initConfig`).
    #[must_use]
    pub fn init_config(c: Config) -> Store {
        let keys = weights::names(&c);
        let mut names_shapes = Vec::with_capacity(keys.len());
        let mut tensors = Vec::with_capacity(keys.len());
        let mut dtypes = Vec::with_capacity(keys.len());
        for name in &keys {
            let shape = dims(&c, name);
            let mut count: usize = 2;
            for n in &shape {
                count = count.checked_mul(*n).expect("tiny fixture tensor size");
            }
            names_shapes.push(shape);
            tensors.push(vec![0u8; count]);
            dtypes.push(DType::BF16);
        }
        let embed_shape = [c.vocab as usize, c.hidden as usize];
        let embed_len = embed_shape[0] * embed_shape[1] * 2;
        let embed_data = vec![0u8; embed_len];
        Store {
            config: c,
            keys,
            names_shapes,
            tensors,
            dtypes,
            embed_shape,
            embed_data,
        }
    }

    /// Load the tiny graph borrowing this store's tensors
    /// (upstream `fixtures.zig:43  pub fn graph`).
    ///
    /// # Errors
    /// The weight-load refusal.
    pub fn graph(&self) -> Result<Graph<'_>, weights::Error> {
        let embed = Tensor {
            dtype: DType::BF16,
            shape: &self.embed_shape,
            data: &self.embed_data,
        };
        weights::load(
            Inventory {
                source: self,
                names: &self.keys,
            },
            self.config,
            Linear::Dense(embed),
        )
    }
}

impl Source for Store {
    fn get(&self, name: &str) -> Result<Tensor<'_>, CheckpointError> {
        for (i, key) in self.keys.iter().enumerate() {
            if key == name {
                return Ok(Tensor {
                    dtype: self.dtypes[i],
                    shape: &self.names_shapes[i],
                    data: &self.tensors[i],
                });
            }
        }
        Err(CheckpointError::MissingTensor)
    }
}

/// The declared shape of one tiny tensor
/// (upstream `fixtures.zig:51  fn dims`).
fn dims(t: &Config, name: &str) -> Vec<usize> {
    if name == "fc.weight" {
        return vec![t.hidden as usize, t.tap_width() as usize];
    }
    if name == "candidate_selector.hidden_projection.weight" {
        return vec![t.rank as usize, t.hidden as usize];
    }
    if name.starts_with("candidate_selector.") {
        return vec![t.vocab as usize, t.rank as usize];
    }
    if name.ends_with("base_kernel") {
        return vec![2, 2, t.hidden as usize];
    }
    if name.ends_with("kernel_projection.weight") {
        return vec![t.dynamic_width() as usize, t.hidden as usize];
    }
    if name.ends_with("q_proj.weight") {
        return vec![t.q_width() as usize, t.hidden as usize];
    }
    if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
        return vec![t.kv_width() as usize, t.hidden as usize];
    }
    if name.ends_with("o_proj.weight") {
        return vec![t.hidden as usize, t.q_width() as usize];
    }
    if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
        return vec![t.intermediate as usize, t.hidden as usize];
    }
    if name.ends_with("down_proj.weight") {
        return vec![t.hidden as usize, t.intermediate as usize];
    }
    if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
        return vec![t.head_dim as usize];
    }
    vec![t.hidden as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `fixtures.zig:68  test "complete tiny graph preserves every native tensor and target binding pointer"`.
    #[test]
    fn complete_tiny_graph_preserves_every_native_tensor_and_target_binding_pointer() {
        let s = Store::init();
        let g = s.graph().unwrap();
        assert_eq!(81, s.keys.len());
        assert_eq!(s.tensors[0].as_ptr(), g.fusion.data.as_ptr());
        assert_eq!(s.embed_data.as_ptr(), match &g.embed {
            Linear::Dense(t) => t.data.as_ptr(),
            Linear::Quantized { .. } => panic!("expected a dense target embedding"),
        });
        assert!(g.native_bytes().unwrap() > 0);
    }

    /// Mirrors `fixtures.zig:79  test "wrong BF16 metadata or shape cannot be fixed through a cast"`.
    #[test]
    fn wrong_bf16_metadata_or_shape_cannot_be_fixed_through_a_cast() {
        let mut s = Store::init();
        s.dtypes[0] = DType::F16;
        assert_eq!(Err(weights::Error::DraftNativeDType), s.graph().map(|_| ()));
        s.dtypes[0] = DType::BF16;
        s.names_shapes[0][1] -= 1;
        assert_eq!(
            Err(weights::Error::ProjectionShape),
            s.graph().map(|_| ())
        );
    }
}
