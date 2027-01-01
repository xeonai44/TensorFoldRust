//! Host admission and tensor metadata for the Qwen3.5-2B Vulkan weight loader.
//!
//! Port of the host slice of
//! `zig/src/families/qwen3_5/backend/vulkan/weights.zig`: the pinned-model
//! field check, the dtype map, the checked tensor shape gate, the 192-byte
//! key cap and the four inline host walks (`:381`, `:388`, `:397`, `:417`).
//! Device buffer creation, staging uploads, `Builder` repacking, `Model.load`
//! and `deinit` stay with the unported Vulkan runtime; nothing here touches a
//! device or driver.

use tensorfold_safetensors::{DType, Tensor};

use crate::config;
use crate::spec::Spec;

/// The vulkan weights admission refusal (weights.zig:14 over the loader's
/// other errors; only `UnsupportedModel` is reachable in this host slice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedModel,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedModel")
    }
}

impl std::error::Error for Error {}

/// The key capacity upstream's `Builder.key` buffer holds (weights.zig:137).
pub const KEY_CAPACITY: usize = 192;

/// The text tower's key prefix (weights.zig:18; `loader.checkpoint.prefix`).
pub const PREFIX: &str = crate::checkpoint::PREFIX;

/// The view kinds the Vulkan tensor wrapper carries (weights.zig:100
/// `kindOf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    Bf16,
    U32,
}

/// Maps exactly f32, bf16 and u32 to a view kind (weights.zig:100).
pub fn kind_of(dt: DType) -> Option<Kind> {
    match dt {
        DType::F32 => Some(Kind::F32),
        DType::BF16 => Some(Kind::Bf16),
        DType::U32 => Some(Kind::U32),
        _ => None,
    }
}

/// The pinned Qwen3.5-2B fields the Vulkan loader admits (weights.zig:65
/// `expectPinnedModel`'s expected table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedModel {
    pub hidden: usize,
    pub vocab: usize,
    pub n_layers: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub rotary_dim: usize,
    pub bits: u8,
    pub group: u16,
    pub experts: usize,
}

impl PinnedModel {
    /// The expected table built from the family constants (weights.zig:66).
    pub fn expected() -> PinnedModel {
        PinnedModel {
            hidden: config::HIDDEN,
            vocab: config::VOCAB,
            n_layers: config::LAYERS,
            intermediate: config::INTERMEDIATE,
            heads: config::QUERY_HEADS,
            kv_heads: config::KV_HEADS,
            head_dim: config::HEAD_DIM,
            key_heads: config::LINEAR_HEADS,
            value_heads: config::LINEAR_HEADS,
            // Spec stores per-head dimensions and conv taps, not channel widths.
            key_dim: config::LINEAR_DIM,
            value_dim: config::LINEAR_DIM,
            conv: config::CONV_TAPS,
            rotary_dim: config::ROTARY_DIM,
            bits: 4,
            group: config::GROUP as u16,
            experts: 0,
        }
    }
}

/// The compile-time checks weights.zig:93 drops on the pinned family
/// constants: the full-attention interval is exact, the conv width is
/// `2*NK*DK + NV*DV`, and the interleaved q/gate row is 4096.
pub const fn pinned_constants_hold() -> bool {
    config::LAYERS % 4 == 0
        && config::CONV_DIM
            == 2 * config::LINEAR_HEADS * config::LINEAR_DIM
                + config::LINEAR_HEADS * config::LINEAR_DIM
        && config::QUERY_HEADS * config::HEAD_DIM * 2 == 4096
}

/// Check every field of the config spec against the pinned model
/// (weights.zig:65 `expectPinnedModel`). Field drift refuses with
/// `UnsupportedModel`; the accepted fields are kept nowhere.
pub fn expect_pinned_model(s: &Spec) -> Result<(), Error> {
    let e = PinnedModel::expected();
    if s.hidden == e.hidden
        && s.vocab == e.vocab
        && s.n_layers == e.n_layers
        && s.intermediate == e.intermediate
        && s.heads == e.heads
        && s.kv_heads == e.kv_heads
        && s.head_dim == e.head_dim
        && s.key_heads == e.key_heads
        && s.value_heads == e.value_heads
        && s.key_dim == e.key_dim
        && s.value_dim == e.value_dim
        && s.conv == e.conv
        && s.rotary_dim == e.rotary_dim
        && s.bits == e.bits
        && s.group == e.group
        && s.experts == e.experts
    {
        Ok(())
    } else {
        Err(Error::UnsupportedModel)
    }
}

/// Concatenates key parts under the 192-byte cap (weights.zig:137
/// `Builder.key`).
///
/// Labelled adaptation: upstream formats into a caller byte buffer and
/// returns a slice of it; the port returns an owned `String` while keeping
/// the exact 192-byte refusal.
pub fn key(parts: &[&str]) -> Result<String, Error> {
    let mut out = String::new();
    for part in parts {
        if out.len() + part.len() > KEY_CAPACITY {
            return Err(Error::UnsupportedModel);
        }
        out.push_str(part);
    }
    Ok(out)
}

/// The named tensor's dtype gate (weights.zig:124 `Builder.named`): only
/// f32, bf16 and u32 are accepted before any bytes are read.
pub fn admit_dtype(dt: DType) -> Result<(), Error> {
    kind_of(dt).map(|_| ()).ok_or(Error::UnsupportedModel)
}

/// The checked dtype/shape gate (weights.zig:110 `expectTensor`): the tensor
/// must carry exactly `dt` and `shape`.
pub fn expect_tensor(t: &Tensor<'_>, dt: DType, shape: &[usize]) -> Result<(), Error> {
    if t.is(dt, shape) {
        Ok(())
    } else {
        Err(Error::UnsupportedModel)
    }
}

/// The quantized projection shapes for an `n x k` row-major matrix
/// (weights.zig:193 `Builder.quant`): u32 `[n, k/8]` words and bf16
/// `[n, k/64]` scales and biases.
pub fn quant_shapes(n: usize, k: usize) -> Result<[([usize; 2], DType); 3], Error> {
    if k % 64 != 0 || n == 0 {
        return Err(Error::UnsupportedModel);
    }
    Ok([
        ([n, k / 8], DType::U32),
        ([n, k / 64], DType::BF16),
        ([n, k / 64], DType::BF16),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec;

    /// Mirrors `weights.zig:381  test "kindOf maps exactly the dtypes the
    /// views carry"`.
    #[test]
    fn kind_of_maps_exactly_the_dtypes_the_views_carry() {
        assert_eq!(kind_of(DType::F32), Some(Kind::F32));
        assert_eq!(kind_of(DType::BF16), Some(Kind::Bf16));
        assert_eq!(kind_of(DType::U32), Some(Kind::U32));
        assert_eq!(kind_of(DType::F16), None);
    }

    /// Mirrors `weights.zig:388  test "tensor keys can extend a prefix in
    /// the destination buffer"`.
    #[test]
    fn tensor_keys_can_extend_a_prefix_in_the_destination_buffer() {
        let base = key(&[PREFIX, "layers.0."]).expect("prefix fits");
        let name = key(&[&base, "input_layernorm.weight"]).expect("name fits");
        assert_eq!(name, format!("{PREFIX}layers.0.input_layernorm.weight"));
        let oversized = "x".repeat(KEY_CAPACITY + 1);
        assert_eq!(key(&[&oversized]), Err(Error::UnsupportedModel));
    }

    /// Mirrors `weights.zig:397  test "the real pinned config geometry is
    /// admitted and field drift is refused"`.
    #[test]
    fn the_real_pinned_config_geometry_is_admitted_and_field_drift_is_refused() {
        use tensorfold_core::sha2::{Digest, Sha256};
        let bytes = include_bytes!("../fixtures/qwen35_2b_config.json");
        let digest = Sha256::digest(bytes);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "beb7fc5a6e0405fe332821cf1a8ef7b69bb390a8c8933171647de5579debf949"
        );
        let doc = spec::declared(bytes).expect("declared qwen3_5");
        let tower = spec::text_tower(&doc).expect("text tower");
        let s = spec::geometry(&tower, 4, 64).expect("pinned geometry");
        assert_eq!(s.key_dim, 128);
        assert_eq!(s.value_dim, 128);
        assert_eq!(s.conv, 4);
        expect_pinned_model(&s).expect("pinned model admitted");
        assert!(pinned_constants_hold());
        let mut drift;
        macro_rules! refuse_field {
            ($field:ident) => {{
                drift = s.clone();
                drift.$field += 1;
                assert_eq!(expect_pinned_model(&drift), Err(Error::UnsupportedModel));
            }};
        }
        refuse_field!(hidden);
        refuse_field!(vocab);
        refuse_field!(n_layers);
        refuse_field!(intermediate);
        refuse_field!(heads);
        refuse_field!(kv_heads);
        refuse_field!(head_dim);
        refuse_field!(key_heads);
        refuse_field!(value_heads);
        refuse_field!(key_dim);
        refuse_field!(value_dim);
        refuse_field!(conv);
        refuse_field!(rotary_dim);
        refuse_field!(bits);
        refuse_field!(group);
        refuse_field!(experts);
    }

    /// Mirrors `weights.zig:417  test "tensor shape checks refuse rank and
    /// dim drift by name"`.
    #[test]
    fn tensor_shape_checks_refuse_rank_and_dim_drift_by_name() {
        let shape = [2048usize];
        let t = Tensor {
            dtype: DType::BF16,
            shape: &shape,
            data: &[],
        };
        assert!(t.is(DType::BF16, &[2048]));
        assert!(!t.is(DType::F32, &[2048]));
        assert!(!t.is(DType::BF16, &[2049]));
        assert!(!t.is(DType::BF16, &[2048, 1]));
        expect_tensor(&t, DType::BF16, &[2048]).expect("exact metadata");
        assert_eq!(
            expect_tensor(&t, DType::F32, &[2048]),
            Err(Error::UnsupportedModel)
        );
        assert_eq!(admit_dtype(DType::BF16), Ok(()));
        assert_eq!(admit_dtype(DType::F16), Err(Error::UnsupportedModel));
        assert_eq!(
            quant_shapes(2048, 64),
            Ok([
                ([2048, 8], DType::U32),
                ([2048, 1], DType::BF16),
                ([2048, 1], DType::BF16)
            ])
        );
        assert_eq!(quant_shapes(2048, 48), Err(Error::UnsupportedModel));
    }
}
