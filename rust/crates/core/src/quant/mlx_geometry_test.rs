//! Affine geometry at the actual reader/upload/view seam, with independent
//! small packed-value expectations.
//!
//! Port of `zig/src/core/quant/mlx_geometry_test.zig` (195 lines; 5 walks).
//! Labelled adaptations: tensors are the port's owned test holder (`Owned`)
//! borrowed through `Tensor`; the never-uploaded uploading check uses the
//! port's `Uploader` trait with a counter; the wide-dimension walk is
//! `cfg(target_pointer_width = "64")` instead of a runtime 32-bit skip.

use super::mlx_dequant::{
    self, Device, Host, UnsupportedTables, dequant, halves, read, reference, slice_cols,
    slice_rows, view,
};
use super::mlx_geometry as geometry;
use super::mlx_widths::Width;
use super::{slice, types};
use tensorfold_safetensors::DType;

#[derive(Clone)]
struct Owned {
    dtype: DType,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Owned {
    fn tensor(&self) -> types::Tensor<'_> {
        types::Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }
}

/// A borrowed host under construction: words and tables plus their width.
struct Table {
    words: Owned,
    scales: Owned,
    biases: Owned,
    bits: u8,
    group: u16,
}

impl Table {
    fn host(&self) -> Host<'_> {
        Host {
            words: self.words.tensor(),
            scales: self.scales.tensor(),
            biases: self.biases.tensor(),
            bits: self.bits,
            group: self.group,
        }
    }
}

impl super::mlx_dequant::Source for Table {
    fn get(&self, key: &str) -> Result<types::Tensor<'_>, types::Error> {
        if key.ends_with(".weight") {
            Ok(self.words.tensor())
        } else if key.ends_with(".scales") {
            Ok(self.scales.tensor())
        } else if key.ends_with(".biases") {
            Ok(self.biases.tensor())
        } else {
            Err(types::Error::UnexpectedTensor)
        }
    }

    fn has(&self, key: &str) -> bool {
        key.ends_with(".weight") || key.ends_with(".scales") || key.ends_with(".biases")
    }

    fn width(&self, _key: &str) -> Result<Width, types::Error> {
        Ok(Width {
            bits: self.bits,
            group: self.group,
        })
    }
}

fn tensor(dtype: DType, rows: usize, columns: usize, bytes: &[u8]) -> Owned {
    Owned {
        dtype,
        shape: vec![rows, columns],
        data: bytes.to_vec(),
    }
}

fn uploaded(t: &types::Tensor<'_>) -> types::Buf {
    let mut shape = [1usize; 5];
    for (i, &n) in t.shape.iter().enumerate() {
        shape[i] = n;
    }
    types::Buf {
        ptr: t.data.as_ptr() as u64,
        len: t.data.len(),
        dtype: t.dtype,
        rank: t.shape.len() as u8,
        shape,
    }
}

fn device(h: &Host<'_>) -> Device {
    Device {
        words: uploaded(&h.words),
        scales: uploaded(&h.scales),
        biases: uploaded(&h.biases),
        bits: h.bits,
        group: h.group,
    }
}

fn put_float(dtype: DType, bytes: &mut [u8], index: usize, value: f32) {
    match dtype {
        DType::F32 => bytes[index * 4..][..4].copy_from_slice(&value.to_le_bytes()),
        DType::F16 => {
            let bits: u16 = if value == 2.0 {
                0x4000
            } else if value == -1.0 {
                0xbc00
            } else {
                panic!("test only writes 2 and -1");
            };
            bytes[index * 2..][..2].copy_from_slice(&bits.to_le_bytes());
        }
        DType::BF16 => {
            let bits = (value.to_bits() >> 16) as u16;
            bytes[index * 2..][..2].copy_from_slice(&bits.to_le_bytes());
        }
        _ => unreachable!(),
    }
}

/// Upstream: `mlx_geometry_test.zig:39  test "affine geometry keeps all admitted widths groups table dtypes and independently decoded values"`.
#[test]
fn affine_geometry_keeps_all_admitted_widths_groups_table_dtypes_and_independently_decoded_values()
{
    for bits in [2usize, 3, 4, 5, 6, 8] {
        for group in [32usize, 64, 128] {
            let k = 2 * group;
            let mut words = vec![0u8; 2 * k * bits / 8];
            let mut wanted = vec![0f64; 2 * k];
            for (i, value) in wanted.iter_mut().enumerate() {
                let code = (i % (1usize << bits)) as u8;
                *value = (code as f64) * 2.0 - 1.0;
                for bit in 0..bits {
                    let offset = i * bits + bit;
                    words[offset / 8] |= ((code >> bit) & 1) << (offset % 8);
                }
            }
            for dtype in [DType::BF16, DType::F16, DType::F32] {
                let mut scale = vec![0u8; 4 * dtype.size()];
                let mut bias = vec![0u8; 4 * dtype.size()];
                for i in 0..4 {
                    put_float(dtype, &mut scale, i, 2.0);
                    put_float(dtype, &mut bias, i, -1.0);
                }
                let table = Table {
                    words: tensor(DType::U32, 2, k * bits / 32, &words),
                    scales: tensor(dtype, 2, 2, &scale),
                    biases: tensor(dtype, 2, 2, &bias),
                    bits: bits as u8,
                    group: group as u16,
                };
                let read = read(&table, "projection").unwrap();
                assert_eq!(read.words.data, words.as_slice());
                assert_eq!(read.scales.data.as_ref(), scale.as_slice());
                assert_eq!(read.biases.data.as_ref(), bias.as_slice());
                let host = read.host();
                let v = view(&device(&host), false).unwrap();
                assert_eq!(v.n, 2);
                assert_eq!(v.k, k as u32);
                assert_eq!(v.matrix.words, table.words.data.as_ptr() as u64);
                let mut got = vec![0f64; 2 * k];
                reference(&host, &mut got).unwrap();
                assert_eq!(got, wanted);
                let decoded = dequant(
                    &read.words,
                    &read.scales.tensor(),
                    &read.biases.tensor(),
                    group,
                )
                .unwrap();
                for (x, y) in decoded.iter().zip(&wanted) {
                    assert_eq!(*y, f64::from(*x));
                }
            }
        }
    }
}

struct Never {
    calls: usize,
}

impl types::Uploader for Never {
    fn put(&mut self, _: &types::Tensor<'_>) -> Result<types::Buf, Box<dyn std::error::Error>> {
        self.calls += 1;
        Err("UploadMustNotRun".into())
    }
}

/// Upstream: `mlx_geometry_test.zig:83  test "affine geometry validates stacks and rejects inconsistent buffers before any device upload"`.
#[test]
fn affine_geometry_validates_stacks_and_rejects_inconsistent_buffers_before_any_device_upload() {
    let words = vec![0u8; 32];
    let table = vec![0u8; 4];
    let mut h = Table {
        words: tensor(DType::U32, 2, 4, &words),
        scales: tensor(DType::BF16, 2, 1, &table),
        biases: tensor(DType::BF16, 2, 1, &table),
        bits: 4,
        group: 32,
    };
    for which in 0..3 {
        let t = match which {
            0 => &mut h.words,
            1 => &mut h.scales,
            _ => &mut h.biases,
        };
        let columns = t.shape[1];
        t.shape = vec![2, 1, columns];
    }
    let host = h.host();
    let v = view(&device(&host), true).unwrap();
    assert_eq!(v.n, 1);
    assert_eq!(v.k, 32);
    assert_eq!(view(&device(&host), false).err(), Some(UnsupportedTables));
    let mut short = device(&host);
    short.words.len -= 1;
    assert_eq!(view(&short, true).err(), Some(UnsupportedTables));
    let mut mismatch = device(&host);
    mismatch.biases.dtype = DType::F16;
    assert_eq!(view(&mismatch, true).err(), Some(UnsupportedTables));
    let mut wrapped = device(&host);
    wrapped.words.ptr = u64::MAX - 7;
    assert_eq!(view(&wrapped, true).err(), Some(UnsupportedTables));
    let mut zero = device(&host);
    zero.bits = 0;
    assert_eq!(view(&zero, true).err(), Some(UnsupportedTables));
    h.scales.shape[0] = 0;
    let host = h.host();
    let mut never = Never { calls: 0 };
    let err = mlx_dequant::upload(&mut never, &host).unwrap_err();
    assert_eq!(err.to_string(), "UnexpectedTensor");
    assert_eq!(never.calls, 0);
}

/// Upstream: `mlx_geometry_test.zig:125  test "affine geometry bounds backend dimensions and intermediate products without device access"`.
#[cfg(target_pointer_width = "64")]
#[test]
fn affine_geometry_bounds_backend_dimensions_and_intermediate_products_without_device_access() {
    let wide: usize = u32::MAX as usize + 1;
    let mut word = types::Buf {
        ptr: 16,
        len: wide * 16,
        dtype: DType::U32,
        rank: 2,
        shape: [wide, 4, 1, 1, 1],
    };
    let mut scale = types::Buf {
        ptr: 16,
        len: wide * 2,
        dtype: DType::BF16,
        rank: 2,
        shape: [wide, 1, 1, 1, 1],
    };
    assert_eq!(
        geometry::shape(&word, &scale, &scale, 4, 32, false),
        Err(types::Error::UnexpectedTensor)
    );
    word.shape = [1, wide / 8, 1, 1, 1];
    word.len = wide / 2;
    scale.shape = [1, wide / 32, 1, 1, 1];
    scale.len = wide / 16;
    assert_eq!(
        geometry::shape(&word, &scale, &scale, 4, 32, false),
        Err(types::Error::UnexpectedTensor)
    );
    assert_eq!(
        geometry::product(usize::MAX, 2),
        Err(types::Error::UnexpectedTensor)
    );
    word.shape = [0, 4, 1, 1, 1];
    word.len = 0;
    assert_eq!(
        geometry::shape(&word, &scale, &scale, 4, 32, false),
        Err(types::Error::UnexpectedTensor)
    );
}

/// Upstream: `mlx_geometry_test.zig:146  test "affine geometry preserves the reader's mixed-table conversion and refuses ordinary shape disagreement"`.
#[test]
fn affine_geometry_preserves_the_readers_mixed_table_conversion_and_refuses_ordinary_shape_disagreement()
 {
    let words = vec![0u8; 16];
    let bf16 = [0x80u8, 0x3f]; // 1.0
    let fp16 = [0x00u8, 0xbc]; // -1.0
    let mut h = Table {
        words: tensor(DType::U32, 1, 4, &words),
        scales: tensor(DType::BF16, 1, 1, &bf16),
        biases: tensor(DType::F16, 1, 1, &fp16),
        bits: 4,
        group: 32,
    };
    {
        let converted = read(&h, "projection").unwrap();
        assert_eq!(converted.scales.dtype, DType::F32);
        assert_eq!(converted.biases.dtype, DType::F32);
        let mut values = [0f64; 32];
        reference(&converted.host(), &mut values).unwrap();
        for value in values {
            assert_eq!(value, -1.0);
        }
    }
    h.words.shape[1] = 3;
    let host = h.host();
    assert_eq!(
        geometry::shape(&host.words, &host.scales, &host.biases, 4, 32, false),
        Err(types::Error::UnexpectedTensor)
    );
}

/// Upstream: `mlx_geometry_test.zig:170  test "affine geometry refuses unsupported device widths and groups but keeps the scalar oracle's domain"`.
#[test]
fn affine_geometry_refuses_unsupported_device_widths_and_groups_but_keeps_the_scalar_oracles_domain()
 {
    let words = vec![0u8; 28];
    let table = [0x80u8, 0x3f];
    let mut h = Table {
        words: tensor(DType::U32, 1, 7, &words),
        scales: tensor(DType::BF16, 1, 1, &table),
        biases: tensor(DType::BF16, 1, 1, &table),
        bits: 7,
        group: 32,
    };
    {
        let host = h.host();
        geometry::scalar_shape(&host.words, &host.scales, &host.biases, 7, 32, false).unwrap();
        assert_eq!(view(&device(&host), false).err(), Some(UnsupportedTables));
        assert_eq!(halves(&host).unwrap_err().to_string(), "UnexpectedTensor");
        assert_eq!(
            slice_rows(&host, &[slice::Span { from: 0, to: 1 }]).err(),
            Some(slice::UnevenSplit)
        );
        assert_eq!(
            slice_cols(&host, slice::Rank { rank: 0, world: 1 }, "unsupported").err(),
            Some(slice::UnevenSplit)
        );
    }
    h.words = Owned {
        dtype: DType::U32,
        shape: vec![1, 2],
        data: words[0..8].to_vec(),
    };
    h.bits = 4;
    h.group = 16;
    let host = h.host();
    geometry::scalar_shape(&host.words, &host.scales, &host.biases, 4, 16, false).unwrap();
    assert_eq!(view(&device(&host), false).err(), Some(UnsupportedTables));
    let mut values = [0f64; 16];
    reference(&host, &mut values).unwrap();
    for value in values {
        assert_eq!(value, 1.0);
    }
}
