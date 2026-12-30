//! Host helpers of GLM's CUDA weight loader (`cuda_weights.zig` 550 lines):
//! the tensor-name prefix, bf16 rounding/narrowing and the embedding shape
//! check, with their inline walks. The CUDA `Loader`, tensor uploads, format
//! recipes and `load` stay device/loader gaps.

use tensorfold_core::bf16_round;
use tensorfold_safetensors::Tensor;

use crate::config::Config;

/// Why a tensor check refused (`error.UnexpectedTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for Error {}

/// Tensor names' prefix: GLM-5.3-Flash's text model in its multimodal
/// checkpoint, or full GLM-5.3's.
///
/// Upstream: `cuda_weights.zig:23  pub fn prefixOf`.
#[must_use]
pub fn prefix_of(c: &Config) -> &'static str {
    if c.dsa {
        "model."
    } else {
        "model.language_model."
    }
}

/// Host bf16 from fp32: round to nearest even (torch's float -> bfloat16),
/// NaN kept quiet (`cuda_weights.zig:74  const toBf16`).
#[must_use]
pub fn to_bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// A float32 narrowed to bf16 by the loader, or `None` when bf16 does not
/// hold it exactly (NaN stays NaN).
///
/// Upstream: `cuda_weights.zig:77  fn narrow`.
#[must_use]
pub fn narrow(v: f32) -> Option<u16> {
    let h = to_bf16(v);
    if v.is_nan() || f32::from_bits(u32::from(h) << 16) == v {
        Some(h)
    } else {
        None
    }
}

/// The loader requires the configured vocabulary by hidden size
/// (`cuda_weights.zig:82  fn validateEmbedding`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] unless `t` is rank-2 `[vocab, hidden]`.
pub fn validate_embedding(t: &Tensor<'_>, c: &Config) -> Result<(), Error> {
    if t.rank() != 2 || t.dim(0) != c.vocab as usize || t.dim(1) != c.hidden as usize {
        return Err(Error::UnexpectedTensor);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::DType;

    /// Mirrors `cuda_weights.zig:503` test "bf16 rounding of fp32 is to nearest
    /// even".
    #[test]
    fn bf16_rounding_of_fp32_is_to_nearest_even() {
        assert_eq!(0x3f80, to_bf16(1.0));
        assert_eq!(0x3f80, to_bf16(f32::from_bits(0x3f80_8000))); // tie to even (down)
        assert_eq!(0x3f82, to_bf16(f32::from_bits(0x3f81_8000))); // tie to even (up)
        assert_eq!(0x3f81, to_bf16(f32::from_bits(0x3f80_8001)));
    }

    /// Mirrors `cuda_weights.zig:510` test "the loader narrows a float32 to
    /// bf16 only when bf16 holds it, unlike FP4-Local's norms".
    #[test]
    fn loader_narrows_a_float32_only_when_bf16_holds_it() {
        assert_eq!(Some(0x3f80), narrow(1.0));
        assert_eq!(None, narrow(f32::from_bits(0x3f80_8001)));
        assert!(narrow(f32::NAN).is_some());
    }

    /// Mirrors `cuda_weights.zig:516` test "GLM embedding: loader requires the
    /// configured vocabulary by hidden size".
    #[test]
    fn embedding_requires_configured_vocabulary_by_hidden_size() {
        let shape = [128usize, 4096];
        let t = Tensor {
            dtype: DType::BF16,
            shape: &shape,
            data: &[],
        };
        let c = Config {
            vocab: 128,
            hidden: 4096,
            ..Config::default()
        };
        assert_eq!(Ok(()), validate_embedding(&t, &c));
        let bad_vocab = [4usize, 4096];
        let t = Tensor {
            shape: &bad_vocab,
            ..t.clone()
        };
        assert_eq!(Err(Error::UnexpectedTensor), validate_embedding(&t, &c));
        let bad_hidden = [128usize, 4095];
        let t = Tensor {
            shape: &bad_hidden,
            ..t
        };
        assert_eq!(Err(Error::UnexpectedTensor), validate_embedding(&t, &c));
        let rank1 = [128usize];
        let t = Tensor { shape: &rank1, ..t };
        assert_eq!(Err(Error::UnexpectedTensor), validate_embedding(&t, &c));
    }

    /// Port-added: the tensor prefix is full GLM-5.3's `model.` for DSA and
    /// the multimodal text model's otherwise.
    #[test]
    fn prefix_follows_the_dsa_switch() {
        let full = Config {
            dsa: true,
            ..Config::default()
        };
        assert_eq!("model.", prefix_of(&full));
        assert_eq!("model.language_model.", prefix_of(&Config::default()));
    }
    /// Mirrors `cuda_weights.zig:541` test "an empty mixed recipe table cannot
    /// make an undeclared NVFP4 projection look declared" (through the ported
    /// `cuda_formats::{Declared, Format, Refusal, Stored, of}`).
    #[test]
    fn empty_mixed_recipe_table_cannot_make_an_undeclared_nvfp4_projection_look_declared() {
        use crate::cuda_formats::{self, Declared, Format, Refusal, Stored};
        use tensorfold_core::nvfp4::Meta;
        let stored = Stored {
            weight: Meta {
                dtype: DType::U8,
                shape: &[64, 32],
            },
            scale: Some(Meta {
                dtype: DType::F8E4M3,
                shape: &[64, 4],
            }),
            csf: false,
            csf0: None,
        };
        assert_eq!(
            Err(Refusal::FormatMismatch),
            cuda_formats::of(Declared::Mixed(None), stored)
        );
        assert_eq!(Ok(Format::Nvfp4), cuda_formats::of(Declared::Nvfp4, stored));
    }
}
