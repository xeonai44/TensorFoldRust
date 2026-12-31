//! fp8 block: the shared block-FP8 reader (fp8.read) and its exact scale
//! widening (fp8.widen), on the host.
//!
//! Port of `zig/src/core/quant/fp8_block_test.zig` (140 lines; 8 walks).
//! Labelled adaptations: the named store owns its tensors instead of
//! borrowing Zig slices; missing tensors return the port's one
//! `types::Error::UnexpectedTensor` (`Store::get` has no `MissingTensor`
//! variant); the random f32 payload uses a deterministic xorshift stream in
//! place of Zig's `std.Random.DefaultPrng` with the same seed.

use super::fp8;
use super::types::{self, DType, Tensor};
use crate::modelopt::Why;
use std::cell::Cell;

fn tensor<'a>(dtype: DType, shape: &'a [usize], bytes: &'a [u8]) -> Tensor<'a> {
    Tensor {
        dtype,
        shape,
        data: bytes,
    }
}

#[derive(Clone)]
struct Owned {
    dtype: DType,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Owned {
    fn new(dtype: DType, shape: &[usize], bytes: &[u8]) -> Owned {
        Owned {
            dtype,
            shape: shape.to_vec(),
            data: bytes.to_vec(),
        }
    }

    fn view(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }
}

/// A store of named tensors, as safetensors maps, Drama 3's shards and the
/// Flash-Next weight store answer `get` (`fp8_block_test.zig:16`).
struct Store {
    names: Vec<&'static str>,
    tensors: Vec<Owned>,
    gets: Cell<usize>,
}

impl Store {
    fn new(names: &[&'static str], tensors: Vec<Owned>) -> Store {
        Store {
            names: names.to_vec(),
            tensors,
            gets: Cell::new(0),
        }
    }
}

impl fp8::Store for Store {
    fn get(&self, name: &str) -> Result<Tensor<'_>, types::Error> {
        self.gets.set(self.gets.get() + 1);
        for (n, t) in self.names.iter().zip(&self.tensors) {
            if *n == name {
                return Ok(t.view());
            }
        }
        // the port's Store error set is the one quant refusal; upstream's
        // checkpoint adds MissingTensor here
        Err(types::Error::UnexpectedTensor)
    }
}

fn xorshift_words(seed: u64, words: &mut [u32]) {
    let mut x = seed;
    for w in words {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *w = (x >> 32) as u32;
    }
}

fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (bits >> 10) & 0x1f;
    let m = (bits & 0x3ff) as f32;
    if e == 0 {
        sign * m * 2f32.powi(-24)
    } else if e == 31 {
        if m == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15)
    }
}

/// Upstream: `fp8_block_test.zig:32  test "fp8 block: every bf16 bit pattern widens to its f32 value exactly, NaN and infinity kept without `finite`"`.
#[test]
fn every_bf16_bit_pattern_widens_to_its_f32_value_exactly_nan_and_infinity_kept_without_finite() {
    let mut bytes = Vec::with_capacity((1 << 16) * 2);
    for i in 0..1u32 << 16 {
        bytes.extend_from_slice(&(i as u16).to_le_bytes());
    }
    let mut out = [0f32; 1 << 16];
    fp8::widen(&tensor(DType::BF16, &[256, 256], &bytes), &mut out, false).unwrap();
    for (i, v) in out.iter().enumerate() {
        assert_eq!((i as u32) << 16, v.to_bits());
    }
}

/// Upstream: `fp8_block_test.zig:41  test "fp8 block: f32 scales copy bit for bit, NaN payloads included"`.
#[test]
fn f32_scales_copy_bit_for_bit_nan_payloads_included() {
    let mut words = [0u32; 4096];
    xorshift_words(0xf8b1, &mut words);
    words[0] = 0x7f800001; // a signalling NaN with a payload
    words[1] = 0xffc12345;
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut out = [0f32; 4096];
    fp8::widen(&tensor(DType::F32, &[64, 64], &bytes), &mut out, false).unwrap();
    for (w, v) in words.iter().zip(&out) {
        assert_eq!(*w, v.to_bits());
    }
}

/// Upstream: `fp8_block_test.zig:53  test "fp8 block: every finite f16 bit pattern widens to its value exactly"`.
#[test]
fn every_finite_f16_bit_pattern_widens_to_its_value_exactly() {
    let mut bytes = Vec::with_capacity((1 << 16) * 2);
    for i in 0..1u32 << 16 {
        bytes.extend_from_slice(&(i as u16).to_le_bytes());
    }
    let mut out = [0f32; 1 << 16];
    fp8::widen(&tensor(DType::F16, &[1 << 16], &bytes), &mut out, false).unwrap();
    for (i, v) in out.iter().enumerate() {
        let h = f16_value(i as u16);
        if h.is_finite() {
            assert_eq!(f64::from(h), f64::from(*v));
        }
    }
}

/// Upstream: `fp8_block_test.zig:63  test "fp8 block: `finite` refuses a NaN or infinite scale, and only then"`.
#[test]
fn finite_refuses_a_nan_or_infinite_scale_and_only_then() {
    for bad in [0x7fc0u16, 0x7f80, 0xff80, 0x7f81] {
        let bits = [0x3f80u16, bad, 0x4000];
        let mut bytes = Vec::new();
        for b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        let mut out = [0f32; 3];
        assert_eq!(
            fp8::widen(&tensor(DType::BF16, &[1, 3], &bytes), &mut out, true),
            Err(fp8::WidenError::UnsupportedQuantization)
        );
        fp8::widen(&tensor(DType::BF16, &[1, 3], &bytes), &mut out, false).unwrap();
    }
    let ok = [0.5f32, 1e-30, -2.0];
    let mut bytes = Vec::new();
    for v in ok {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = [0f32; 3];
    fp8::widen(&tensor(DType::F32, &[1, 3], &bytes), &mut out, true).unwrap();
    assert_eq!(ok, out);
}

/// Upstream: `fp8_block_test.zig:74  test "fp8 block: widen refuses a wrong output length and a dtype the kernels do not read"`.
#[test]
fn widen_refuses_a_wrong_output_length_and_a_dtype_the_kernels_do_not_read() {
    let two = [1f32, 2.0];
    let mut two_bytes = Vec::new();
    for v in two {
        two_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = [0f32; 3];
    assert_eq!(
        fp8::widen(&tensor(DType::F32, &[1, 2], &two_bytes), &mut out, false),
        Err(fp8::WidenError::UnexpectedTensor)
    );
    let wide_bytes = 1f64.to_le_bytes();
    assert_eq!(
        fp8::widen(
            &tensor(DType::F64, &[1, 1], &wide_bytes),
            &mut out[0..1],
            false
        ),
        Err(fp8::WidenError::UnexpectedTensor)
    );
    assert_eq!(
        fp8::widen(
            &tensor(DType::F32, &[1, 2], &two_bytes[0..4]),
            &mut out[0..2],
            false
        ),
        Err(fp8::WidenError::UnexpectedTensor)
    );
}

fn codes() -> Vec<u8> {
    vec![0x38u8; 130 * 260]
}

fn inv_bytes() -> Vec<u8> {
    [1f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn inv16_bytes() -> Vec<u8> {
    [1u16, 2, 3, 4, 5, 6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// Upstream: `fp8_block_test.zig:88  test "fp8 block: read returns the stored views of weight and weight_scale_inv, a partial last block counted"`.
#[test]
fn read_returns_the_stored_views_of_weight_and_weight_scale_inv_a_partial_last_block_counted() {
    let s = Store::new(
        &["m.q.weight", "m.q.weight_scale_inv"],
        vec![
            Owned::new(DType::F8E4M3, &[130, 260], &codes()),
            Owned::new(DType::F32, &[2, 3], &inv_bytes()),
        ],
    );
    let mut why = Why::default();
    let h = fp8::read(&s, "m.q", 130, 260, DType::F32, Some(&mut why)).unwrap();
    assert_eq!(h.weight.data.as_ptr(), s.tensors[0].data.as_ptr());
    assert_eq!(h.scale_inv.data.as_ptr(), s.tensors[1].data.as_ptr());
    assert_eq!(s.gets.get(), 2);
    assert_eq!(why.text().len(), 0);
    assert_eq!(fp8::blocks(130), 2);
    assert_eq!(fp8::blocks(128), 1);
}

/// Upstream: `fp8_block_test.zig:103  test "fp8 block: read refuses by name a wrong dtype, a wrong shape and short bytes; a missing tensor is the store's"`.
#[test]
fn read_refuses_by_name_a_wrong_dtype_a_wrong_shape_and_short_bytes_a_missing_tensor_is_the_stores()
{
    struct Case {
        w: Owned,
        s: Owned,
        n: usize,
        k: usize,
        dtype: DType,
        text: &'static str,
    }
    let base_w = Owned::new(DType::F8E4M3, &[130, 260], &codes());
    let base_s = Owned::new(DType::F32, &[2, 3], &inv_bytes());
    let cases = [
        Case {
            w: Owned::new(DType::U8, &[130, 260], &codes()),
            s: base_s.clone(),
            n: 130,
            k: 260,
            dtype: DType::F32,
            text: "m.q.weight: u8 { 130, 260 }, expected f8_e4m3 { 130, 260 }",
        },
        Case {
            w: base_w.clone(),
            s: base_s.clone(),
            n: 128,
            k: 260,
            dtype: DType::F32,
            text: "m.q.weight: f8_e4m3 { 130, 260 }, expected f8_e4m3 { 128, 260 }",
        },
        Case {
            w: base_w.clone(),
            s: base_s.clone(),
            n: 130,
            k: 260,
            dtype: DType::BF16,
            text: "m.q.weight_scale_inv: f32 { 2, 3 }, expected bf16 { 2, 3 }",
        },
        Case {
            w: base_w.clone(),
            s: Owned::new(DType::F32, &[3, 2], &inv_bytes()),
            n: 130,
            k: 260,
            dtype: DType::F32,
            text: "m.q.weight_scale_inv: f32 { 3, 2 }, expected f32 { 2, 3 }",
        },
        Case {
            w: base_w.clone(),
            s: Owned::new(DType::F32, &[2, 3], &inv_bytes()[0..20]),
            n: 130,
            k: 260,
            dtype: DType::F32,
            text: "m.q.weight_scale_inv: 20 bytes, f32 { 2, 3 } needs 24",
        },
        Case {
            w: Owned::new(DType::F8E4M3, &[130, 260], &codes()[1..]),
            s: base_s.clone(),
            n: 130,
            k: 260,
            dtype: DType::F32,
            text: "m.q.weight: 33799 bytes, f8_e4m3 { 130, 260 } needs 33800",
        },
    ];
    for c in cases {
        let store = Store::new(&["m.q.weight", "m.q.weight_scale_inv"], vec![c.w, c.s]);
        let mut why = Why::default();
        assert_eq!(
            fp8::read(&store, "m.q", c.n, c.k, c.dtype, Some(&mut why)).err(),
            Some(types::Error::UnexpectedTensor)
        );
        assert_eq!(c.text, why.text());
    }
    let none = Store::new(&["m.q.weight"], vec![base_w.clone()]);
    let mut why = Why::default();
    assert_eq!(
        fp8::read(&none, "m.q", 130, 260, DType::F32, Some(&mut why)).err(),
        Some(types::Error::UnexpectedTensor)
    );
    // bf16 scales of the same blocks read as stored
    let b = Store::new(
        &["m.q.weight", "m.q.weight_scale_inv"],
        vec![base_w, Owned::new(DType::BF16, &[2, 3], &inv16_bytes())],
    );
    let _ = fp8::read(&b, "m.q", 130, 260, DType::BF16, Some(&mut why)).unwrap();
}

/// Upstream: `fp8_block_test.zig:127  test "fp8 block: read then widen gives reference()'s scales, block by block"`.
#[test]
fn read_then_widen_gives_references_scales_block_by_block() {
    let mut cs = vec![0x38u8; 130 * 260];
    cs[129 * 260 + 259] = 0x40; // 2.0 in the last, partial block
    let s = Store::new(
        &["e.weight", "e.weight_scale_inv"],
        vec![
            Owned::new(DType::F8E4M3, &[130, 260], &cs),
            Owned::new(DType::F32, &[2, 3], &inv_bytes()),
        ],
    );
    let mut why = Why::default();
    let h = fp8::read(&s, "e", 130, 260, DType::F32, Some(&mut why)).unwrap();
    let mut widened = [0f32; 6];
    fp8::widen(&h.scale_inv, &mut widened, true).unwrap();
    let mut reference = vec![0f64; 130 * 260];
    fp8::reference(h, &mut reference).unwrap();
    for r in 0..130 {
        for c in 0..260 {
            let want = fp8::e4m3(cs[r * 260 + c])
                * f64::from(widened[(r / fp8::BLOCK) * 3 + c / fp8::BLOCK]);
            assert_eq!(want, reference[r * 260 + c]);
        }
    }
}
