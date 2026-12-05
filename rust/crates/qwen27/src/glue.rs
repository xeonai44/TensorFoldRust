//! Native operator ABI and row-local dispatch geometry, without a Metal
//! device dependency.
//!
//! Port of `zig/src/families/qwen27/glue.zig` (63 lines) — the six-word ABI
//! records and the dispatch geometry.

use crate::config;
use tensorfold_safetensors::DType;

/// Why an operator record refused (upstream glue.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedFloat,
    BadNorm,
    BadHead,
    BadAffine,
    BadEmbedding,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::UnsupportedFloat => "the float type is unsupported",
            Error::BadNorm => "the norm's parameters are wrong",
            Error::BadHead => "the head norm's parameters are wrong",
            Error::BadAffine => "the affine spec is wrong",
            Error::BadEmbedding => "the embedding's parameters are wrong",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The float types the kernels unpack (upstream glue.zig:5  Float).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Float {
    Bf16 = 0,
    F16 = 1,
    F32 = 2,
}

pub fn float_type(dtype: DType) -> Result<Float, Error> {
    match dtype {
        DType::BF16 => Ok(Float::Bf16),
        DType::F16 => Ok(Float::F16),
        DType::F32 => Ok(Float::F32),
        _ => Err(Error::UnsupportedFloat),
    }
}

/// The norm's record (upstream glue.zig:10  Norm).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Norm {
    pub width: u32,
    pub rows: u32,
    pub activation: Float,
    pub gain: Float,
    pub residual: u32,
    pub eps: f32,
}

/// The head norm's record (upstream glue.zig:11  Head).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Head {
    pub width: u32,
    pub rows: u32,
    pub stride: u32,
    pub activation: Float,
    pub gain: Float,
    pub eps: f32,
}

/// The embedding's record (upstream glue.zig:12  Embed).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Embed {
    pub width: u32,
    pub rows: u32,
    pub vocab: u32,
    pub bits: u32,
    pub group: u32,
    pub metadata: Float,
}

/// The rope's record (upstream glue.zig:13  Rope).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Rope {
    pub width: u32,
    pub heads: u32,
    pub rows: u32,
    pub rotary: u32,
    pub activation: Float,
    pub theta: f32,
}

/// The elementwise record (upstream glue.zig:14  Element).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Element {
    pub width: u32,
    pub heads: u32,
    pub rows: u32,
    pub activation: Float,
}

/// The post-attention record (upstream glue.zig:15  Post).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Post {
    pub width: u32,
    pub heads: u32,
    pub rows: u32,
    pub stride: u32,
    pub offset: u32,
    pub activation: Float,
    pub gain: Float,
    pub eps: f32,
}

/// The norm's threadgroups (upstream glue.zig:18  normThreads).
pub fn norm_threads(a: &Norm) -> Result<u32, Error> {
    if a.width == 0
        || a.width > 16384
        || a.width % 512 != 0
        || a.rows == 0
        || a.residual > 1
        || !a.eps.is_finite()
        || a.eps <= 0.0
    {
        return Err(Error::BadNorm);
    }
    Ok(a.width / 16)
}

/// The head norm's threadgroups (upstream glue.zig:22  headThreads).
pub fn head_threads(a: &Head) -> Result<u32, Error> {
    if a.width == 0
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

/// The embedding's metadata check (upstream glue.zig:26  checkEmbed).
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
        || a.width as u64 * a.bits as u64 % 32 != 0
    {
        return Err(Error::BadEmbedding);
    }
    Ok(())
}

/// The object view the affine check rides (config's re-export).
pub fn object_of(v: &serde_json::Value) -> Result<&serde_json::Map<String, serde_json::Value>, config::Error> {
    config::object_of(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Operator parameters match the six-word Metal ABI (upstream's first
    /// test).
    #[test]
    fn the_abi_sizes_pin() {
        assert_eq!(24, std::mem::size_of::<Norm>());
        assert_eq!(24, std::mem::size_of::<Head>());
        assert_eq!(24, std::mem::size_of::<Embed>());
        assert_eq!(24, std::mem::size_of::<Rope>());
        assert_eq!(16, std::mem::size_of::<Element>());
        assert_eq!(32, std::mem::size_of::<Post>());
        // the eps word's offset (the 4 u32 words then the f32)
        assert_eq!(20, std::mem::offset_of!(Norm, eps));
    }

    /// One and many rows use identical norm reduction geometry (upstream's
    /// second test).
    #[test]
    fn the_norm_geometry_pins() {
        let mut a = Norm {
            width: 5120,
            rows: 1,
            activation: Float::Bf16,
            gain: Float::F16,
            residual: 1,
            eps: 1e-6,
        };
        let one = norm_threads(&a).unwrap();
        a.rows = 128;
        assert_eq!(one, norm_threads(&a).unwrap());
        assert_eq!(320, one);
        a.width = 5119;
        assert!(matches!(norm_threads(&a), Err(Error::BadNorm)));
    }

    /// Native types and packed shapes are explicit (upstream's third
    /// test).
    #[test]
    fn the_native_types_pin() {
        assert_eq!(Float::F16, float_type(DType::F16).unwrap());
        assert!(matches!(float_type(DType::U32), Err(Error::UnsupportedFloat)));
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
}
