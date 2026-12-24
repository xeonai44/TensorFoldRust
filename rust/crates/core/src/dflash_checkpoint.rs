//! Borrow native projection tensors from the shared checkpoint reader with
//! declared affine shapes and dtypes checked.
//!
//! Port of `zig/src/core/dflash_checkpoint.zig` (181 lines).
//!
//! Adaptations from upstream:
//! - Zig's `Source` struct (opaque pointer plus `getFn` vtable) becomes an
//!   object-safe `Source` trait; `Checkpoint` implements it, so upstream's
//!   `Source.from(&ck)` is simply `&ck` (the port keeps the shared reader's
//!   borrowed bytes and used-tensor accounting).
//! - Zig's allocator arguments are gone: module tensor names are owned
//!   `String`s built per lookup, `Formats` owns its parsed document, and the
//!   returned tensors borrow the source for the caller's lifetime.
//! - Zig's `Tensor.rank` and fixed `[max_rank]usize` shape become
//!   `Tensor::shape` (`&[usize]`); the rank ceiling stays
//!   `tensorfold_safetensors::MAX_RANK`.
//! - The upstream error set is an [`Error`] enum with the same variant names
//!   (plus the affine format refusals `linear` propagates from `Formats`).

use crate::dflash_affine::{DflashError, Formats, Spec};
use crate::checkpoint::Checkpoint;
pub use tensorfold_safetensors::{DType, Tensor};
use tensorfold_safetensors::MAX_RANK;

/// Why a projection refused (upstream `dflash_checkpoint.zig`'s error names,
/// plus the `dflash_affine.zig` refusals `linear` propagates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    ProjectionShape,
    ProjectionDType,
    UndeclaredAffine,
    MissingAffine,
    BadAffine,
    BadConfig,
    NotAffine,
    ConflictingAliases,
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
            Error::BadConfig => "the config is not the expected shape",
            Error::NotAffine => "the quantization method is not affine",
            Error::ConflictingAliases => "the module's affine aliases conflict",
        };
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

impl From<DflashError> for Error {
    fn from(err: DflashError) -> Error {
        match err {
            DflashError::BadConfig => Error::BadConfig,
            DflashError::BadAffine => Error::BadAffine,
            DflashError::NotAffine => Error::NotAffine,
            DflashError::ConflictingAliases => Error::ConflictingAliases,
        }
    }
}

/// One named tensor source (upstream `dflash_checkpoint.zig:10  Source`,
/// whose `from` constructor wraps a `Checkpoint`). The returned tensor borrows
/// the source; a missing name is [`Error::MissingTensor`].
pub trait Source {
    fn get(&self, name: &str) -> Result<Tensor<'_>, Error>;
}

/// Upstream `Source::readCheckpoint` (`dflash_checkpoint.zig:22`): the shared
/// checkpoint reader marks the tensor used and lends its mapped bytes.
impl Source for Checkpoint {
    fn get(&self, name: &str) -> Result<Tensor<'_>, Error> {
        Checkpoint::get(self, name).map_err(|_| Error::MissingTensor)
    }
}

/// One module's tensors (upstream `dflash_checkpoint.zig:29  Linear`): dense
/// native bytes, or the quantized trio with its declared format.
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

/// Whether `dtype` is one of the native floating formats (upstream
/// `dflash_checkpoint.zig:34  floating`).
pub fn floating(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
}

/// The exact declared shape and byte count (upstream
/// `dflash_checkpoint.zig:38  shape`).
pub fn shape(t: &Tensor<'_>, dims: &[usize]) -> Result<(), Error> {
    if t.shape.len() > MAX_RANK || t.shape.len() != dims.len() || t.shape != dims {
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

/// The module's tensors validated against the declared shape and resolved
/// format (upstream `dflash_checkpoint.zig:45  validate`).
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
    f.check()?;
    let bits = k.checked_mul(f.bits as usize).ok_or(Error::ProjectionShape)?;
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
/// (upstream `dflash_checkpoint.zig:66  optional`).
fn optional<'a, S: Source + ?Sized>(
    src: &'a S,
    name: &str,
) -> Result<Option<Tensor<'a>>, Error> {
    match src.get(name) {
        Ok(t) => Ok(Some(t)),
        Err(Error::MissingTensor) => Ok(None),
        Err(err) => Err(err),
    }
}

/// The module's weight/scales/biases plus the format its name resolves to
/// (upstream `dflash_checkpoint.zig:73  linear`; the module name suffixes are
/// owned `String`s instead of allocator-freed buffers).
pub fn linear<'a, S: Source + ?Sized>(
    src: &'a S,
    formats: &Formats,
    module: &str,
    n: usize,
    k: usize,
) -> Result<Linear<'a>, Error> {
    let w = src.get(&format!("{module}.weight"))?;
    let s = optional(src, &format!("{module}.scales"))?;
    let b = optional(src, &format!("{module}.biases"))?;
    let format = formats.resolve(Some(module))?;
    validate(w, s, b, format, n, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_fixture::{self, Entry};
    use std::fs;

    /// The fixture tensors borrow their bytes for the test's scope (upstream
    /// `fixture` sets rank 2 over a padded five-dim shape; the port's `Tensor`
    /// carries just the declared dims).
    struct Fixture<'a> {
        dtype: DType,
        shape: Vec<usize>,
        bytes: &'a [u8],
    }

    impl<'a> Fixture<'a> {
        fn new(dtype: DType, rows: usize, cols: usize, bytes: &'a [u8]) -> Fixture<'a> {
            Fixture {
                dtype,
                shape: vec![rows, cols],
                bytes,
            }
        }

        fn tensor(&self) -> Tensor<'_> {
            Tensor {
                dtype: self.dtype,
                shape: &self.shape,
                data: self.bytes,
            }
        }
    }

    /// Upstream `dflash_checkpoint.zig:88`: native packed words and mixed
    /// scale dtypes remain borrowed unchanged.
    #[test]
    fn native_packed_words_and_mixed_scale_dtypes_remain_borrowed_unchanged() {
        let words = vec![0x59u8; 24];
        let scales_bytes = vec![0x18u8; 4];
        let biases_bytes = vec![0x42u8; 8];
        let w = Fixture::new(DType::U32, 2, 3, &words);
        let s = Fixture::new(DType::F16, 2, 1, &scales_bytes);
        let b = Fixture::new(DType::F32, 2, 1, &biases_bytes);
        let (weight, scales, biases) = match validate(
            w.tensor(),
            Some(s.tensor()),
            Some(b.tensor()),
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
            Linear::Dense(_) => panic!("expected quantized"),
        };
        assert_eq!(DType::F16, scales.dtype);
        assert_eq!(DType::F32, biases.dtype);
        assert_eq!(weight.data.as_ptr(), words.as_ptr());
        assert_eq!(scales.data.as_ptr(), scales_bytes.as_ptr());
        assert_eq!(biases.data.as_ptr(), biases_bytes.as_ptr());
        assert_eq!(weight.data, words.as_slice());
    }

    /// Upstream `dflash_checkpoint.zig:99`: dense projections preserve native
    /// f16 bf16 and f32.
    #[test]
    fn dense_projections_preserve_native_f16_bf16_and_f32() {
        let bytes = [0x33u8; 32];
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let t = Fixture::new(dtype, 2, 4, &bytes[..8 * dtype.size()]);
            let ptr = t.bytes.as_ptr();
            let got = match validate(t.tensor(), None, None, None, 2, 4).unwrap() {
                Linear::Dense(dense) => dense,
                Linear::Quantized { .. } => panic!("expected dense"),
            };
            assert_eq!(got.dtype, dtype);
            assert_eq!(got.data.as_ptr(), ptr);
        }
    }

    /// Upstream `dflash_checkpoint.zig:109`: packed shapes require matching
    /// metadata and declared affine format.
    #[test]
    fn packed_shapes_require_matching_metadata_and_declared_affine_format() {
        let words = [0u8; 16];
        let metadata = [0u8; 4];
        let w = Fixture::new(DType::U32, 2, 2, &words);
        let s = Fixture::new(DType::BF16, 2, 1, &metadata);
        assert_eq!(
            validate(
                w.tensor(),
                Some(s.tensor()),
                Some(s.tensor()),
                None,
                2,
                32
            )
            .err(),
            Some(Error::UndeclaredAffine)
        );
        assert_eq!(
            validate(
                w.tensor(),
                Some(s.tensor()),
                None,
                Some(Spec {
                    bits: 2,
                    group_size: 32
                }),
                2,
                32
            )
            .err(),
            Some(Error::MissingAffine)
        );
        assert_eq!(
            validate(
                w.tensor(),
                Some(s.tensor()),
                Some(s.tensor()),
                Some(Spec {
                    bits: 4,
                    group_size: 32
                }),
                2,
                32
            )
            .err(),
            Some(Error::ProjectionShape)
        );
        assert_eq!(
            validate(
                w.tensor(),
                Some(s.tensor()),
                Some(s.tensor()),
                Some(Spec {
                    bits: 2,
                    group_size: 64
                }),
                2,
                32
            )
            .err(),
            Some(Error::ProjectionShape)
        );
    }

    /// Upstream `dflash_checkpoint.zig:120`: wrong native tensor dtype and
    /// truncated bytes refuse.
    #[test]
    fn wrong_native_tensor_dtype_and_truncated_bytes_refuse() {
        let bytes = [0u8; 32];
        let wrong = Fixture::new(DType::U32, 2, 4, &bytes);
        assert_eq!(
            validate(wrong.tensor(), None, None, None, 2, 4).err(),
            Some(Error::ProjectionDType)
        );
        let truncated = Fixture::new(DType::BF16, 2, 4, &bytes[..14]);
        assert_eq!(
            validate(truncated.tensor(), None, None, None, 2, 4).err(),
            Some(Error::ProjectionShape)
        );
        let affine = Fixture::new(DType::BF16, 2, 4, &bytes[..16]);
        assert_eq!(
            validate(
                affine.tensor(),
                None,
                None,
                Some(Spec {
                    bits: 4,
                    group_size: 32
                }),
                2,
                32
            )
            .err(),
            Some(Error::ProjectionDType)
        );
    }

    /// Upstream `dflash_checkpoint.zig:127`: source lookup applies a dense
    /// module override without converting its bytes.
    #[test]
    fn source_lookup_applies_a_dense_module_override_without_converting_its_bytes() {
        struct Fake {
            shape: [usize; 2],
            bytes: [u8; 16],
        }

        impl Source for Fake {
            fn get(&self, name: &str) -> Result<Tensor<'_>, Error> {
                if name == "language_model.model.layers.0.linear_attn.in_proj_a.weight" {
                    return Ok(Tensor {
                        dtype: DType::F16,
                        shape: &self.shape,
                        data: &self.bytes,
                    });
                }
                Err(Error::MissingTensor)
            }
        }

        let src = Fake {
            shape: [2, 4],
            bytes: [0x71; 16],
        };
        let formats = Formats::init(
            "{\"quantization\":{\"bits\":4,\"layers.0.linear_attn.in_proj_a\":false}}",
        )
        .unwrap();
        let got = linear(
            &src,
            &formats,
            "language_model.model.layers.0.linear_attn.in_proj_a",
            2,
            4,
        )
        .unwrap();
        match got {
            Linear::Dense(dense) => {
                assert_eq!(dense.data.as_ptr(), src.bytes.as_ptr());
                assert_eq!(DType::F16, dense.dtype);
            }
            Linear::Quantized { .. } => panic!("expected dense"),
        }
    }

    /// Upstream `dflash_checkpoint.zig:144`: shared checkpoint source preserves
    /// borrowed bytes and used tensor accounting. The image is built through
    /// the port's `checkpoint_fixture::write`, the equivalent of upstream's
    /// hand-written header, and `used` is observed through
    /// `names().count() - unused()` (the port keeps the set private).
    #[test]
    fn shared_checkpoint_source_preserves_borrowed_bytes_and_used_tensor_accounting() {
        let dir = std::env::temp_dir().join(format!(
            "tf-dflash-checkpoint-source-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let payload = [0x35u8; 16];
        let entries = [Entry {
            name: "model.layers.0.linear_attn.in_proj_a.weight",
            dtype: "F16",
            shape: &[2, 4],
            bytes: &payload,
        }];
        checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let formats = Formats::init(
            "{\"quantization\":{\"bits\":4,\"layers.0.linear_attn.in_proj_a\":false}}",
        )
        .unwrap();
        let q = match linear(&ck, &formats, "model.layers.0.linear_attn.in_proj_a", 2, 4).unwrap() {
            Linear::Dense(dense) => dense,
            Linear::Quantized { .. } => panic!("expected dense"),
        };
        let direct = ck
            .get("model.layers.0.linear_attn.in_proj_a.weight")
            .unwrap();
        assert_eq!(q.data.as_ptr(), direct.data.as_ptr());
        assert_eq!(DType::F16, q.dtype);
        for b in q.data {
            assert_eq!(0x35u8, *b);
        }
        assert_eq!(1, ck.names().count() - ck.unused());
        assert_eq!(
            Source::get(&ck, "missing.weight").err(),
            Some(Error::MissingTensor)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream `dflash_checkpoint.zig:172`: invalid affine spec or integer
    /// scale cannot reach quantized arithmetic. The invalid rank 255 is a
    /// 255-long `Tensor::shape` slice (Zig's `rank` field has no separate
    /// Rust field; rank is the shape's length).
    #[test]
    fn invalid_affine_spec_or_integer_scale_cannot_reach_quantized_arithmetic() {
        let bytes = [0u8; 16];
        let w = Fixture::new(DType::U32, 2, 2, &bytes);
        let integer_scale = Fixture::new(DType::U32, 2, 1, &bytes[..8]);
        assert_eq!(
            validate(
                w.tensor(),
                None,
                None,
                Some(Spec {
                    bits: 4,
                    group_size: 0
                }),
                2,
                32
            )
            .err(),
            Some(Error::BadAffine)
        );
        assert_eq!(
            validate(
                w.tensor(),
                Some(integer_scale.tensor()),
                Some(integer_scale.tensor()),
                Some(Spec {
                    bits: 2,
                    group_size: 32
                }),
                2,
                32
            )
            .err(),
            Some(Error::ProjectionDType)
        );
        let mut shape = vec![1usize; 255];
        shape[0] = 2;
        shape[1] = 4;
        let invalid_rank = Tensor {
            dtype: DType::BF16,
            shape: &shape,
            data: &bytes,
        };
        assert_eq!(
            validate(invalid_rank, None, None, None, 2, 4).err(),
            Some(Error::ProjectionShape)
        );
    }
}
