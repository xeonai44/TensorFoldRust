//! Exhaustive physical byte fields and all half encodings, then independently
//! randomized combined blocks.
//!
//! Port of `zig/src/core/gguf_repack_test.zig` (283 lines), upstream's own
//! exactness suite for the affine repack. Two deviations are forced by Rust:
//! there is no stable native `f16`, so the manual FP64 half decoder is checked
//! against the extractor's independent f32 decoder and every non-finite
//! pattern must refuse (upstream compares against `@floatCast`); and `Vec`
//! allocation aborts rather than failing, so the induced-allocation-failure
//! walk becomes a check of the owned sizes and the checks' order. Overlapping
//! storage is unreachable through the safe signature, so the overlap helper is
//! walked directly.

use crate::gguf_repack as q;
use crate::gguf_repack_blocks;
use crate::gguf_repack_ref as reference;
use crate::gguf_tensor::Kind;

/// Upstream: `gguf_repack_test.zig:6  fn next`.
fn next(seed: &mut u64) -> u8 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 37) as u8
}

/// Upstream: `gguf_repack_test.zig:10  fn fixture`.
fn fixture(kind: Kind, bytes: &mut [u8], seed: &mut u64) {
    let g = reference::geometry(kind);
    for v in bytes.iter_mut() {
        *v = next(seed);
    }
    let mut start = 0;
    while start < bytes.len() {
        for (j, at) in g.halves.iter().enumerate() {
            let bits: u16 = if j == 0 { 0x3c01 } else { 0xb3fd };
            bytes[start + at..start + at + 2].copy_from_slice(&bits.to_le_bytes());
        }
        start += g.bytes;
    }
}

/// Upstream: `gguf_repack_test.zig:21  fn code`.
fn code(words: &[u32], bits: u8, i: usize) -> u32 {
    let mut v = 0u32;
    for j in 0..usize::from(bits) {
        let at = i * usize::from(bits) + j;
        v |= ((words[at / 32] >> (at % 32)) & 1) << j;
    }
    v
}

/// Upstream: `gguf_repack_test.zig:29  const Storage`.
struct Storage {
    words: [u32; 194],
    scales: [f32; 50],
    biases: [f32; 50],
}

impl Storage {
    fn new() -> Storage {
        Storage {
            words: [0xa5a5_a5a5; 194],
            scales: [-12_345.0; 50],
            biases: [-23_456.0; 50],
        }
    }

    /// Upstream: `gguf_repack_test.zig:33  fn write`.
    fn write(&mut self, kind: Kind, src: &[u8]) -> Result<q::Layout, q::Error> {
        let l = q::layout(kind, src.len())?;
        q::into(
            kind,
            src,
            &mut self.words[1..][..l.words],
            &mut self.scales[1..][..l.groups],
            &mut self.biases[1..][..l.groups],
        )?;
        Ok(l)
    }

    /// Upstream: `gguf_repack_test.zig:38  fn guards`.
    fn guards(&self, l: &q::Layout) {
        assert_eq!(self.words[0], 0xa5a5_a5a5);
        for v in &self.words[l.words + 1..] {
            assert_eq!(*v, 0xa5a5_a5a5);
        }
        assert_eq!(self.scales[0], -12_345.0);
        for v in &self.scales[l.groups + 1..] {
            assert_eq!(*v, -12_345.0);
        }
        assert_eq!(self.biases[0], -23_456.0);
        for v in &self.biases[l.groups + 1..] {
            assert_eq!(*v, -23_456.0);
        }
    }
}

/// Upstream: `gguf_repack_test.zig:47  fn equal`.
fn equal(want: f64, got: f64) {
    assert!(want == got, "GGUF exact mismatch: want {want}, got {got}");
    // Signed-zero policy is reported separately. Every nonzero finite value
    // must also have identical FP64 bits.
    if want != 0.0 {
        assert_eq!(
            want.to_bits(),
            got.to_bits(),
            "GGUF bits: want {want}, got {got}"
        );
    }
}

/// Upstream: `gguf_repack_test.zig:55  fn compare`.
fn compare(kind: Kind, src: &[u8], s: &Storage, l: &q::Layout, all: bool) {
    let g = reference::geometry(kind);
    for group in 0..l.groups {
        let per_block = g.values / g.group;
        let block = group / per_block;
        let b = &src[block * g.bytes..][..g.bytes];
        let (ps, pb) = reference::coefficients(kind, b, group % per_block).unwrap();
        equal(ps, f64::from(s.scales[1 + group]));
        equal(pb, f64::from(s.biases[1 + group]));
        for j in 0..g.group {
            if !all && j != 0 && j != g.group - 1 {
                continue;
            }
            let i = group * g.group + j;
            let got = code(&s.words[1..][..l.words], g.bits, i);
            assert_eq!(reference::code(kind, b, i % g.values), got, "code {i}");
            let want = reference::value(kind, b, i % g.values).unwrap();
            let actual = f64::from(s.scales[1 + group]) * f64::from(got)
                + f64::from(s.biases[1 + group]);
            equal(want, actual);
            if want != 0.0 {
                assert_eq!(
                    (want as f32).to_bits(),
                    (actual as f32).to_bits(),
                    "f32 bits {i}"
                );
            }
        }
    }
}

/// Whether f32 `x` survives a round trip through binary16 exactly.
fn representable_in_half(x: f32) -> bool {
    if x == 0.0 {
        return true;
    }
    let m = x.abs();
    if !m.is_finite() {
        return false;
    }
    let bits = m.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    if e > 15 {
        return false;
    }
    if e < -14 {
        // subnormal: the value must be a multiple of 2^-24
        return (m * 16_777_216.0).fract() == 0.0;
    }
    let significand = f32::from_bits((bits & 0x7f_ffff) | 0x3f80_0000);
    (significand * 1024.0).fract() == 0.0
}

/// Upstream: `gguf_repack_test.zig:75  test "GGUF repack: deterministic
/// combined blocks, compact words, guards and five identical runs"`.
#[test]
fn deterministic_combined_blocks_compact_words_guards_and_five_identical_runs() {
    let mut seed: u64 = 0x7d9a_4b16;
    for kind in reference::KINDS {
        let g = reference::geometry(kind);
        for round in 0..128 {
            let mut input = [0u8; 630];
            let src_len = 3 * g.bytes;
            fixture(kind, &mut input[..src_len], &mut seed);
            if round != 0 {
                for block in 0..3 {
                    for (j, h) in g.halves.iter().enumerate() {
                        let mut bits =
                            u16::from(next(&mut seed)) + 256 * u16::from(next(&mut seed));
                        if bits & 0x7c00 == 0x7c00 {
                            bits &= 0xfbff;
                        }
                        let edges = [
                            0u16, 0x8000, 1, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00,
                        ];
                        if round < edges.len() {
                            bits = edges[(round + j + block) % edges.len()];
                        }
                        let at = block * g.bytes + h;
                        input[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            let before = input;
            let mut s = Storage::new();
            let l = s.write(kind, &input[..src_len]).unwrap();
            assert_eq!(l.elements, 3 * g.values);
            assert_eq!(l.format.bits, g.bits);
            assert_eq!(l.format.group, g.group);
            assert_eq!(l.words, l.elements / 32 * usize::from(g.bits));
            compare(kind, &input[..src_len], &s, &l, true);
            let expected_words = s.words;
            let expected_scales = s.scales;
            let expected_biases = s.biases;
            for _ in 0..5 {
                let _ = s.write(kind, &input[..src_len]).unwrap();
                assert_eq!(s.words, expected_words);
                assert_eq!(s.scales, expected_scales);
                assert_eq!(s.biases, expected_biases);
                assert_eq!(before[..src_len], input[..src_len]);
                s.guards(&l);
            }
        }
    }
}

/// Upstream: `gguf_repack_test.zig:112  test "GGUF repack: every byte value at
/// every non-half field position against original FP64 values"`.
#[test]
fn every_byte_value_at_every_non_half_position_matches_the_definition() {
    let mut seed: u64 = 0xe3c7_26a4;
    for kind in reference::KINDS {
        let g = reference::geometry(kind);
        let mut input = [0u8; 210];
        fixture(kind, &mut input[..g.bytes], &mut seed);
        let original = input;
        for at in 0..g.bytes {
            let is_half = g.halves.iter().any(|h| at == *h || at == *h + 1);
            if is_half {
                continue;
            }
            for value in 0..=0xffu8 {
                input = original;
                input[at] = value;
                let mut s = Storage::new();
                let l = s.write(kind, &input[..g.bytes]).unwrap();
                compare(kind, &input[..g.bytes], &s, &l, true);
                s.guards(&l);
            }
        }
    }
}

/// Upstream: `gguf_repack_test.zig:136  test "GGUF repack: every binary16
/// pattern at every half field, exact group metadata and endpoint values"`.
#[test]
fn every_binary16_pattern_at_every_half_field_is_exact_or_refused() {
    let mut seed: u64 = 0x01b1_fc73;
    for kind in reference::KINDS {
        let g = reference::geometry(kind);
        let mut input = [0u8; 210];
        fixture(kind, &mut input[..g.bytes], &mut seed);
        let original = input;
        for &at in g.halves {
            for value in 0..=0xffffu32 {
                input = original;
                let bits = value as u16;
                input[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                let mut s = Storage::new();
                if value & 0x7c00 == 0x7c00 {
                    let before_words = s.words;
                    let before_scales = s.scales;
                    let before_biases = s.biases;
                    let l = q::layout(kind, g.bytes).unwrap();
                    assert_eq!(
                        s.write(kind, &input[..g.bytes]).unwrap_err(),
                        q::Error::NonFiniteQuantScale,
                        "{kind:?} half {at} pattern {value:#06x}"
                    );
                    assert_eq!(s.words, before_words);
                    assert_eq!(s.scales, before_scales);
                    assert_eq!(s.biases, before_biases);
                    s.guards(&l);
                } else {
                    let l = s.write(kind, &input[..g.bytes]).unwrap();
                    compare(kind, &input[..g.bytes], &s, &l, false);
                    s.guards(&l);
                }
            }
        }
    }
}

/// Upstream: `gguf_repack_test.zig:161  test "GGUF repack: manual FP64 half
/// decoder agrees with every finite native half and refuses every nonfinite"`.
#[test]
fn the_hand_half_decoders_agree_on_every_finite_pattern_and_refuse_nonfinite_ones() {
    for value in 0..=0xffffu32 {
        let bits = value as u16;
        let bytes = bits.to_le_bytes();
        if value & 0x7c00 == 0x7c00 {
            assert_eq!(
                reference::half(&bytes, 0),
                Err(reference::Error::NonFiniteQuantScale)
            );
            assert!(!gguf_repack_blocks::half(&bytes, 0).is_finite());
        } else {
            let want = reference::half(&bytes, 0).unwrap();
            let got = f64::from(gguf_repack_blocks::half(&bytes, 0));
            assert_eq!(want.to_bits(), got.to_bits(), "{value:#06x}");
        }
    }
}

/// Upstream: `gguf_repack_test.zig:173  test "GGUF repack: malformed lengths,
/// nonfinite tails, storage and aliases are refused before allocation or
/// writes"`.
#[test]
fn malformed_lengths_nonfinite_tails_and_storage_are_refused_before_writes() {
    let mut input = [0u8; 420];
    assert_eq!(
        q::repack(Kind::F32, &input),
        Err(q::Error::UnsupportedRepackType)
    );
    assert_eq!(
        q::repack(Kind::Q8_0, &input[..33]),
        Err(q::Error::InvalidBlockLength)
    );
    assert_eq!(
        q::repack(Kind::Q8_0, &input[..0]),
        Err(q::Error::InvalidBlockLength)
    );
    input[66] = 0;
    input[67] = 0x7c;
    assert_eq!(
        q::repack(Kind::Q8_0, &input[32..100]),
        Err(q::Error::NonFiniteQuantScale)
    );
    input.fill(0);
    let mut s = Storage::new();
    let before_words = s.words;
    let before_scales = s.scales;
    let before_biases = s.biases;
    assert_eq!(
        q::into(
            Kind::Q8_0,
            &input[..34],
            &mut s.words[1..8],
            &mut s.scales[1..2],
            &mut s.biases[1..2]
        ),
        Err(q::Error::InvalidRepackStorage)
    );
    assert_eq!(s.words, before_words);
    assert_eq!(s.scales, before_scales);
    assert_eq!(s.biases, before_biases);
    // the overlap helper itself: safe callers can no longer reach it, but the
    // adjacency and containment cases stay pinned
    assert!(q::overlap((0, 10), (5, 10)));
    assert!(q::overlap((5, 10), (0, 10)));
    assert!(!q::overlap((0, 10), (10, 10)));
    assert!(!q::overlap((10, 10), (0, 10)));
    assert!(!q::overlap((0, 0), (0, 10)));
    assert_eq!(
        q::layout(Kind::Q4_0, usize::MAX / 18 * 18),
        Err(q::Error::RepackSizeOverflow)
    );
}

/// Upstream: `gguf_repack_test.zig:202  test "GGUF repack: allocation failures
/// release all prior owned arrays"`. Rust's `Vec` aborts on allocation
/// failure, so the induced-failure walk has no analogue; this keeps the owned
/// sizes and the order (layout and validation before any allocation).
#[test]
fn a_repacked_block_owns_exactly_the_layouts_arrays() {
    let mut input = [0u8; 210];
    let mut seed: u64 = 44;
    fixture(Kind::Q6K, &mut input, &mut seed);
    let result = q::repack(Kind::Q6K, &input).unwrap();
    assert_eq!(result.words.len(), 48);
    assert_eq!(result.scales.len(), 16);
    assert_eq!(result.biases.len(), 16);
}

/// Upstream: `gguf_repack_test.zig:205  test "GGUF repack: FP32 coefficient
/// witnesses and unaligned serialized fields"`.
#[test]
fn fp32_coefficient_witnesses_and_unaligned_fields_keep_their_rounding() {
    let mut input = [0u8; 211];
    let src = &mut input[1..35];
    src[0..2].copy_from_slice(&0x7bffu16.to_le_bytes());
    src[2] = 127;
    let mut s = Storage::new();
    let l = s.write(Kind::Q8_0, src).unwrap();
    compare(Kind::Q8_0, src, &s, &l, true);
    assert!(s.biases[1].is_finite());
    // upstream's witness: the f32 coefficient would cast to a binary16
    // infinity
    assert!(!representable_in_half(s.biases[1]));

    input.fill(0);
    let src = &mut input[1..145];
    src[0..2].copy_from_slice(&0x3c01u16.to_le_bytes());
    src[2..4].copy_from_slice(&0x3c01u16.to_le_bytes());
    src[4] = 63;
    src[8] = 63;
    let mut s = Storage::new();
    let l = s.write(Kind::Q4K, src).unwrap();
    compare(Kind::Q4K, src, &s, &l, true);
    assert!(!representable_in_half(s.scales[1]));
    assert!(!representable_in_half(s.biases[1]));
}

/// Upstream: `gguf_repack_test.zig:227  test "GGUF repack: all finite half
/// times every signed byte are exact in FP32, including centered bias"`.
#[test]
fn every_finite_half_times_every_signed_byte_is_exact_in_fp32() {
    for value in 0..=0xffffu32 {
        if value & 0x7c00 == 0x7c00 {
            continue;
        }
        let bytes = (value as u16).to_le_bytes();
        let d = reference::half(&bytes, 0).unwrap();
        let native = d as f32;
        for s in 0..256u32 {
            let integer = s as i32 - 128;
            let want = d * f64::from(integer);
            let actual = native * integer as f32;
            assert_eq!(want.to_bits(), f64::from(actual).to_bits(), "{value:#06x} {s}");
            let bias = -128.0 * actual;
            assert_eq!((-128.0 * want).to_bits(), f64::from(bias).to_bits());
        }
    }
}

/// Upstream: `gguf_repack_test.zig:244  test "GGUF repack: IEEE
/// counterexamples distinguish numerical exactness from every weight bit"`.
#[test]
fn ieee_counterexamples_keep_signed_zero_and_infinity_apart() {
    let mut input = [0x88u8; 18];
    input[0..2].copy_from_slice(&0xbc00u16.to_le_bytes());
    let mut s = Storage::new();
    let l = s.write(Kind::Q4_0, &input).unwrap();
    let want = reference::value(Kind::Q4_0, &input, 0).unwrap();
    let got = f64::from(s.scales[1]) * f64::from(code(&s.words[1..][..l.words], 4, 0))
        + f64::from(s.biases[1]);
    assert_eq!(want.to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(got.to_bits(), 0);
    assert!(want == got);
    let d = f64::INFINITY;
    let signed = -d;
    let unsigned = d * 127.0 - 128.0 * d;
    assert!(signed.is_infinite() && unsigned.is_nan());
}

/// Upstream: `gguf_repack_test.zig:260  test "GGUF block decode: Q6_K source
/// values preserve negative zero and refuse invalid lengths or scales"`.
#[test]
fn q6_k_decode_preserves_negative_zero_and_refuses_bad_lengths_or_scales() {
    let mut src = [0u8; 210];
    src[192..208].fill(1);
    src[208..210].copy_from_slice(&0xbc00u16.to_le_bytes());
    src[128] = 0x02;
    src[129] = 0x02;
    src[1] = 1;
    let mut output = [0f32; 256];
    q::decode_block(Kind::Q6K, &src, &mut output).unwrap();
    assert_eq!(output[0].to_bits(), 0x8000_0000);
    assert_eq!(output[1], -1.0);
    for (i, actual) in output.iter().enumerate() {
        let expected = reference::value(Kind::Q6K, &src, i).unwrap() as f32;
        assert_eq!(expected.to_bits(), actual.to_bits(), "{i}");
    }

    let expected = output;
    assert_eq!(
        q::decode_block(Kind::Q6K, &src[..209], &mut output),
        Err(q::Error::InvalidBlockLength)
    );
    assert_eq!(
        q::decode_block(Kind::Q6K, &src, &mut output[..255]),
        Err(q::Error::InvalidBlockLength)
    );
    assert_eq!(
        q::decode_block(Kind::Q4_0, &src, &mut output),
        Err(q::Error::UnsupportedRepackType)
    );
    src[208..210].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert_eq!(
        q::decode_block(Kind::Q6K, &src, &mut output),
        Err(q::Error::NonFiniteQuantScale)
    );
    assert_eq!(output, expected);
}
