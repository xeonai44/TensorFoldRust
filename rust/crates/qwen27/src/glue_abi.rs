//! Current native operator ABI and row-local dispatch geometry, without a
//! Metal device dependency.
//!
//! Port of `zig/src/families/qwen27/glue.zig` (62 lines): `Float` `:5`,
//! `floatType` `:7`, `Head` `:16`, `QkNormRope` `:17`, `Embed` `:18`,
//! `EmbedBf16` `:19`, `Rope` `:21`-`:33`, `Element` `:34`, `headThreads`
//! `:36`, `checkEmbed` `:41`, and the two inline walks `:46` and `:57`.
//!
//! Labelled adaptation: `crate::glue` carries an older port of the same
//! header (before the Qwen M-RoPE/YaRN and multi-head norm fields landed);
//! existing callers (`glue_gpu`, `prompt_gpu`, `widths`) stay on that module
//! until they migrate, so the current ABI lives here additively. Errors ride
//! `crate::glue::Error`'s existing names (`BadHead`, `BadAffine`,
//! `BadEmbedding`, `UnsupportedFloat`).

use tensorfold_safetensors::DType;

pub use crate::glue::Error;

/// The float types the kernels unpack (upstream glue.zig:5  Float).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Float {
    Bf16 = 0,
    F16 = 1,
    F32 = 2,
}

/// Upstream: `glue.zig:7  pub fn floatType`.
///
/// # Errors
/// [`Error::UnsupportedFloat`] for any non-floating dtype.
pub fn float_type(dtype: DType) -> Result<Float, Error> {
    match dtype {
        DType::BF16 => Ok(Float::Bf16),
        DType::F16 => Ok(Float::F16),
        DType::F32 => Ok(Float::F32),
        _ => Err(Error::UnsupportedFloat),
    }
}

/// The head norm's record (upstream glue.zig:16  Head). `shift` defaults to
/// 0, `heads` to 1 and `row_stride` to 0 upstream.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Head {
    pub width: u32,
    pub rows: u32,
    pub stride: u32,
    pub activation: Float,
    pub gain: Float,
    pub eps: f32,
    pub shift: u32,
    pub heads: u32,
    pub row_stride: u32,
}

/// The fused Q/K norm + RoPE record (upstream glue.zig:17  QkNormRope).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct QkNormRope {
    pub width: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub rows: u32,
    pub rotary: u32,
    pub key_stride: u32,
    pub eps: f32,
    pub theta: f32,
    pub h_end: u32,
    pub w_end: u32,
    pub plane: u32,
}

/// The embedding's record (upstream glue.zig:18  Embed).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Embed {
    pub width: u32,
    pub rows: u32,
    pub vocab: u32,
    pub bits: u32,
    pub group: u32,
    pub metadata: Float,
}

/// The BF16 embedding's record (upstream glue.zig:19  EmbedBf16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct EmbedBf16 {
    pub width: u32,
    pub rows: u32,
    pub vocab: u32,
}

/// M-RoPE's axis ends (`plane` stride); nonzero `yarn_scale` turns rotated
/// pairs via `yarn_freq` (upstream glue.zig:21  Rope).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Rope {
    pub width: u32,
    pub heads: u32,
    pub rows: u32,
    pub rotary: u32,
    pub activation: Float,
    pub theta: f32,
    pub h_end: u32,
    pub w_end: u32,
    pub plane: u32,
    pub yarn_scale: f32,
    pub yarn_freq: [f32; 32],
}

/// The elementwise record (upstream glue.zig:34  Element).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Element {
    pub width: u32,
    pub heads: u32,
    pub rows: u32,
    pub activation: Float,
}

/// The head norm's threadgroups (upstream glue.zig:36  headThreads).
///
/// # Errors
/// [`Error::BadHead`] for zero heads, a row count not divisible by the
/// heads, a short row stride, an out-of-range or unaligned width, a short
/// stride, zero rows or a non-positive eps.
pub fn head_threads(a: &Head) -> Result<u32, Error> {
    let row_span = u64::from(a.heads.saturating_sub(1)) * u64::from(a.stride) + u64::from(a.width);
    if a.heads == 0
        || a.rows % a.heads != 0
        || (a.row_stride != 0 && u64::from(a.row_stride) < row_span)
        || a.width == 0
        || a.width > 16384
        || a.width % 32 != 0
        || a.stride < a.width
        || a.rows == 0
        || a.eps <= 0.0
    {
        return Err(Error::BadHead);
    }
    Ok(1024.min(32.max(a.width.div_ceil(128) * 32)))
}

/// The embedding's metadata check (upstream glue.zig:41  checkEmbed).
///
/// # Errors
/// [`Error::BadAffine`] for an unsupported bit width or group, and
/// [`Error::BadEmbedding`] for zero geometry, a width not divisible by the
/// group or a row width not a whole number of 32-bit words.
pub fn check_embed(a: &Embed) -> Result<(), Error> {
    crate::affine::Spec {
        bits: u8::try_from(a.bits).map_err(|_| Error::BadAffine)?,
        group_size: a.group as usize,
    }
    .check()
    .map_err(|_| Error::BadAffine)?;
    if a.width == 0
        || a.rows == 0
        || a.vocab == 0
        || a.width % a.group != 0
        || u64::from(a.width) * u64::from(a.bits) % 32 != 0
    {
        return Err(Error::BadEmbedding);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head() -> Head {
        Head {
            width: 5120,
            rows: 8,
            stride: 5120,
            activation: Float::Bf16,
            gain: Float::Bf16,
            eps: 1e-6,
            shift: 0,
            heads: 1,
            row_stride: 0,
        }
    }

    /// Operator parameters match their Metal structs word for word
    /// (upstream `glue.zig:46`).
    #[test]
    fn the_operator_structs_match_their_metal_abi() {
        assert_eq!(44, std::mem::size_of::<QkNormRope>());
        assert_eq!(36, std::mem::size_of::<Head>());
        assert_eq!(24, std::mem::size_of::<Embed>());
        assert_eq!(12, std::mem::size_of::<EmbedBf16>());
        assert_eq!(168, std::mem::size_of::<Rope>());
        assert_eq!(24, std::mem::offset_of!(Rope, h_end));
        assert_eq!(36, std::mem::offset_of!(Rope, yarn_scale));
        assert_eq!(16, std::mem::size_of::<Element>());
    }

    /// Native types and packed shapes are explicit (upstream `glue.zig:57`).
    #[test]
    fn native_types_and_packed_shapes_are_explicit() {
        assert_eq!(Float::F16, float_type(DType::F16).unwrap());
        assert!(matches!(
            float_type(DType::U32),
            Err(Error::UnsupportedFloat)
        ));
        check_embed(&Embed {
            width: 5120,
            rows: 8,
            vocab: 4,
            bits: 3,
            group: 64,
            metadata: Float::F16,
        })
        .unwrap();
        assert!(matches!(
            check_embed(&Embed {
                width: 63,
                rows: 1,
                vocab: 4,
                bits: 4,
                group: 64,
                metadata: Float::Bf16,
            }),
            Err(Error::BadEmbedding)
        ));
    }

    /// Port-added: the current `headThreads` geometry checks (heads div,
    /// row_stride span) and the 32..1024 thread buckets.
    #[test]
    fn head_threads_checks_heads_row_span_and_buckets() {
        let base = head();
        assert_eq!(1024, head_threads(&base).unwrap());
        let mut many = base;
        many.heads = 4;
        many.rows = 8;
        many.row_stride = 4 * many.stride;
        assert_eq!(1024, head_threads(&many).unwrap());
        let mut wide = base;
        wide.width = 64;
        wide.stride = 64;
        assert_eq!(32, head_threads(&wide).unwrap());
        let mut huge = base;
        huge.width = 8192;
        huge.stride = 8192;
        assert_eq!(1024, head_threads(&huge).unwrap());
        let mut bad = base;
        bad.heads = 0;
        assert!(matches!(head_threads(&bad), Err(Error::BadHead)));
        let mut bad = base;
        bad.rows = 7;
        bad.heads = 2;
        assert!(matches!(head_threads(&bad), Err(Error::BadHead)));
        let mut bad = many;
        bad.row_stride = 4 * bad.stride - 1;
        assert!(matches!(head_threads(&bad), Err(Error::BadHead)));
        let mut bad = base;
        bad.width = 5119;
        assert!(matches!(head_threads(&bad), Err(Error::BadHead)));
        let mut bad = base;
        bad.eps = 0.0;
        assert!(matches!(head_threads(&bad), Err(Error::BadHead)));
    }
}
