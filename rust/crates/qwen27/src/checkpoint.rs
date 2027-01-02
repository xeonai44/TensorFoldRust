//! Borrow native projection tensors from the shared checkpoint reader with
//! declared affine shapes and dtypes checked.
//!
//! Port of `zig/src/families/qwen27/checkpoint.zig` (180 lines) — the
//! validation logic and the linear resolution; the `Source` indirection
//! rides the port's Checkpoint directly (the engines pass it where
//! upstream passes the vtable).

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_safetensors::DType;
pub use tensorfold_safetensors::Tensor;

use crate::affine::{Formats, Spec};

/// Why a projection refused (upstream checkpoint.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    ProjectionShape,
    ProjectionDType,
    UndeclaredAffine,
    MissingAffine,
    BadAffine,
    /// Upstream weights.zig's `namespace`: both text prefixes are present.
    AmbiguousTextNamespace,
    /// Upstream `tied_head.module` refusal: a tied config with its own
    /// stored `lm_head` (tied_head.zig:9).
    TiedHeadInCheckpoint,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::MissingTensor => "the checkpoint has no tensor",
            Error::ProjectionShape => "the projection's shape is wrong",
            Error::ProjectionDType => "the projection's dtype is wrong",
            Error::UndeclaredAffine => "the affine metadata is undeclared",
            Error::MissingAffine => "the affine metadata is missing a tensor",
            Error::BadAffine => "the affine spec is invalid",
            Error::AmbiguousTextNamespace => "two text namespaces are present",
            Error::TiedHeadInCheckpoint => "the tied head is also stored as lm_head",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One module's tensors: dense native, or the quantized trio with its
/// format (upstream checkpoint.zig:26  Linear). The tensors borrow the
/// checkpoint's mmaps for the lifetime of the borrow the caller gives.
#[derive(Debug, Clone)]
pub enum Linear<'a> {
    Dense(Tensor<'a>),
    Quantized {
        weight: Tensor<'a>,
        scales: Tensor<'a>,
        biases: Tensor<'a>,
        format: Spec,
    },
}

pub fn floating(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
}

/// The exact shape and byte count (upstream checkpoint.zig:36  shape).
pub fn shape(t: &Tensor<'_>, dims: &[usize]) -> Result<(), Error> {
    if t.shape.len() != dims.len() || t.shape != dims {
        return Err(Error::ProjectionShape);
    }
    let mut bytes = t.dtype.size();
    for dim in dims {
        bytes = bytes.checked_mul(*dim).ok_or(Error::ProjectionShape)?;
    }
    if t.data.len() != bytes {
        return Err(Error::ProjectionShape);
    }
    Ok(())
}

/// The module's tensors validated against the declared shape and the
/// resolved format (upstream checkpoint.zig:44  validate).
pub fn validate<'a>(
    weight: Tensor<'a>,
    scales: Option<Tensor<'a>>,
    biases: Option<Tensor<'a>>,
    format: Option<Spec>,
    n: usize,
    k: usize,
) -> Result<Linear<'a>, Error> {
    if n == 0 || k == 0 {
        return Err(Error::ProjectionShape);
    }
    let Some(f) = format else {
        if scales.is_some() || biases.is_some() {
            return Err(Error::UndeclaredAffine);
        }
        if !floating(weight.dtype) {
            return Err(Error::ProjectionDType);
        }
        shape(&weight, &[n, k])?;
        return Ok(Linear::Dense(weight));
    };
    f.check().map_err(|_| Error::BadAffine)?;
    let bits = k
        .checked_mul(f.bits as usize)
        .ok_or(Error::ProjectionShape)?;
    if k % f.group_size != 0 || bits % 32 != 0 {
        return Err(Error::ProjectionShape);
    }
    if weight.dtype != DType::U32 && weight.dtype != DType::I32 {
        return Err(Error::ProjectionDType);
    }
    let s = scales.ok_or(Error::MissingAffine)?;
    let b = biases.ok_or(Error::MissingAffine)?;
    if !floating(s.dtype) || !floating(b.dtype) {
        return Err(Error::ProjectionDType);
    }
    shape(&weight, &[n, bits / 32])?;
    shape(&s, &[n, k / f.group_size])?;
    shape(&b, &[n, k / f.group_size])?;
    Ok(Linear::Quantized {
        weight,
        scales: s,
        biases: b,
        format: f,
    })
}

/// A missing tensor is the absence signal; any other error propagates
/// (upstream checkpoint.zig:69  optional — the port's get() only refuses
/// with MissingTensor, so the distinction collapses).
fn optional_or_missing<'a>(src: &'a Checkpoint, name: &str) -> Result<Option<Tensor<'a>>, Error> {
    match src.get(name) {
        Ok(t) => Ok(Some(t)),
        Err(_) => Ok(None),
    }
}

/// The module's weight/scales/biases, validated against the formats'
/// resolution (upstream checkpoint.zig:77  linear).
pub fn linear<'a>(
    ck: &'a Checkpoint,
    formats: &Formats,
    module: &str,
    n: usize,
    k: usize,
) -> Result<Linear<'a>, Error> {
    let w = ck
        .get(&format!("{module}.weight"))
        .map_err(|_| Error::MissingTensor)?;
    let s = optional_or_missing(ck, &format!("{module}.scales"))?;
    let b = optional_or_missing(ck, &format!("{module}.biases"))?;
    let format = formats
        .resolve(Some(module))
        .map_err(|_| Error::BadAffine)?;
    validate(w, s, b, format, n, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic tensor whose bytes outlive the test through the leak
    /// (the checkpoints' shards do the same).
    fn tensor(dtype: DType, rows: usize, cols: usize, bytes: Vec<u8>) -> Tensor<'static> {
        Tensor {
            dtype,
            shape: Box::leak(vec![rows, cols].into_boxed_slice()),
            data: Box::leak(bytes.into_boxed_slice()),
        }
    }

    /// Native packed words and mixed scale dtypes remain borrowed unchanged
    /// (upstream's first test).
    #[test]
    fn the_packed_words_stay_borrowed() {
        let words = vec![0x59u8; 24];
        let scales = vec![0x18u8; 4];
        let biases = vec![0x42u8; 8];
        let words_ptr = words.as_ptr();
        let scales_ptr = scales.as_ptr();
        let biases_ptr = biases.as_ptr();
        let q = match validate(
            tensor(DType::U32, 2, 3, words),
            Some(tensor(DType::F16, 2, 1, scales)),
            Some(tensor(DType::F32, 2, 1, biases)),
            Some(Spec {
                bits: 3,
                group_size: 32,
            }),
            2,
            32,
        )
        .unwrap()
        {
            Linear::Quantized {
                weight,
                scales,
                biases,
                ..
            } => (weight, scales, biases),
            _ => panic!("quantized"),
        };
        assert_eq!(DType::F16, q.1.dtype);
        assert_eq!(DType::F32, q.2.dtype);
        assert_eq!(words_ptr, q.0.data.as_ptr());
        assert_eq!(scales_ptr, q.1.data.as_ptr());
        assert_eq!(biases_ptr, q.2.data.as_ptr());
    }

    /// Dense projections preserve native f16 bf16 and f32 (upstream's
    /// second test).
    #[test]
    fn the_dense_projections_preserve_native_dtypes() {
        let bytes = [0x33u8; 32];
        for (dtype, size) in [(DType::F16, 2), (DType::BF16, 2), (DType::F32, 4)] {
            let t = tensor(dtype, 2, 4, bytes[..8 * size].to_vec());
            let ptr = t.data.as_ptr();
            let got = match validate(t, None, None, None, 2, 4).unwrap() {
                Linear::Dense(d) => d,
                _ => panic!("dense"),
            };
            assert_eq!(dtype, got.dtype);
            assert_eq!(ptr, got.data.as_ptr());
        }
    }

    /// Packed shapes require matching metadata and declared affine format
    /// (upstream's third test).
    #[test]
    fn the_packed_shapes_require_metadata() {
        let words = vec![0u8; 16];
        let metadata = vec![0u8; 4];
        let w = || tensor(DType::U32, 2, 2, words.clone());
        let s = || tensor(DType::BF16, 2, 1, metadata.clone());
        assert!(matches!(
            validate(w(), Some(s()), Some(s()), None, 2, 32),
            Err(Error::UndeclaredAffine)
        ));
        assert!(matches!(
            validate(
                w(),
                Some(s()),
                None,
                Some(Spec {
                    bits: 2,
                    group_size: 32
                }),
                2,
                32
            ),
            Err(Error::MissingAffine)
        ));
        assert!(matches!(
            validate(
                w(),
                Some(s()),
                Some(s()),
                Some(Spec {
                    bits: 4,
                    group_size: 32
                }),
                2,
                32
            ),
            Err(Error::ProjectionShape)
        ));
        assert!(matches!(
            validate(
                w(),
                Some(s()),
                Some(s()),
                Some(Spec {
                    bits: 2,
                    group_size: 64
                }),
                2,
                32
            ),
            Err(Error::ProjectionShape)
        ));
    }

    /// Wrong native tensor dtype and truncated bytes refuse (upstream's
    /// fourth test).
    #[test]
    fn the_wrong_dtype_and_truncated_bytes_refuse() {
        let bytes = vec![0u8; 32];
        assert!(matches!(
            validate(
                tensor(DType::U32, 2, 4, bytes.clone()),
                None,
                None,
                None,
                2,
                4
            ),
            Err(Error::ProjectionDType)
        ));
        assert!(matches!(
            validate(
                tensor(DType::BF16, 2, 4, bytes[..14].to_vec()),
                None,
                None,
                None,
                2,
                4
            ),
            Err(Error::ProjectionShape)
        ));
        assert!(matches!(
            validate(
                tensor(DType::BF16, 2, 4, bytes[..16].to_vec()),
                None,
                None,
                Some(Spec {
                    bits: 4,
                    group_size: 32
                }),
                2,
                32
            ),
            Err(Error::ProjectionDType)
        ));
    }

    /// Source lookup applies a dense module override without converting its
    /// bytes (upstream's fifth test, over the shared checkpoint reader).
    #[test]
    fn the_dense_override_reads_without_converting() {
        let dir = std::env::temp_dir().join(format!("q27-linear-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let header = "{\"model.layers.0.linear_attn.in_proj_a.weight\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
        let mut image = Vec::new();
        image.extend_from_slice(&(header.len() as u64).to_le_bytes());
        image.extend_from_slice(header.as_bytes());
        image.extend(std::iter::repeat_n(0x35, 16));
        std::fs::write(dir.join("model.safetensors"), &image).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let formats =
            Formats::init(br#"{"quantization":{"bits":4,"layers.0.linear_attn.in_proj_a":false}}"#)
                .unwrap();
        let got = match linear(&ck, &formats, "model.layers.0.linear_attn.in_proj_a", 2, 4).unwrap()
        {
            Linear::Dense(d) => d,
            _ => panic!("dense"),
        };
        assert_eq!(DType::F16, got.dtype);
        for b in got.data {
            assert_eq!(0x35, *b);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Invalid affine spec or integer scale cannot reach quantized
    /// arithmetic (upstream's seventh test).
    #[test]
    fn the_invalid_specs_refuse() {
        let bytes = vec![0u8; 16];
        let w = || tensor(DType::U32, 2, 2, bytes.clone());
        let integer_scale = || tensor(DType::U32, 2, 1, bytes[..8].to_vec());
        assert!(matches!(
            validate(
                w(),
                None,
                None,
                Some(Spec {
                    bits: 4,
                    group_size: 0
                }),
                2,
                32
            ),
            Err(Error::BadAffine)
        ));
        assert!(matches!(
            validate(
                w(),
                Some(integer_scale()),
                Some(integer_scale()),
                Some(Spec {
                    bits: 2,
                    group_size: 32
                }),
                2,
                32
            ),
            Err(Error::ProjectionDType)
        ));
    }
}
