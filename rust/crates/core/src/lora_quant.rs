//! One MLX affine 4-bit projection on the host: its quantizer at the
//! engine's groups, comparison and f32 decoding.
//!
//! Port of `zig/src/core/lora_quant.zig` (112 lines). Upstream's allocator
//! arguments become owning vectors.

use crate::affine4_host;
use crate::day0_loader;
use tensorfold_safetensors::DType;

/// One projection as stored: packed words, then bf16 scales and biases a
/// group of `group` values.
///
/// Upstream: `lora_quant.zig:7  pub const Quant`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Quant {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

/// A borrowed quantization.
///
/// Upstream: `lora_quant.zig:9  pub const View`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View<'a> {
    pub words: &'a [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
}

/// The borrowed view of an owned quantization.
///
/// Upstream: `lora_quant.zig:11  pub fn viewOf`.
pub fn view_of(q: &Quant) -> View<'_> {
    View {
        words: &q.words,
        scales: &q.scales,
        biases: &q.biases,
    }
}

/// The port's explicit refusals (upstream's error sets at lora_quant.zig:32
/// and lora_quant.zig:90).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedDType,
    BadLength,
    BadGroup,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedDType => "UnsupportedDType",
            Error::BadLength => "BadLength",
            Error::BadGroup => "BadGroup",
        })
    }
}

impl std::error::Error for Error {}

/// Room for `n * k` values in groups of `group`; the owned vectors replace
/// upstream's `allocQuant`/`freeQuant` pair.
///
/// Upstream: `lora_quant.zig:16  pub fn allocQuant`.
///
/// # Errors
/// [`Error::BadLength`] if `n * k` overflows, [`Error::BadGroup`] if
/// `group` is zero.
pub fn alloc_quant(n: usize, k: usize, group: usize) -> Result<Quant, Error> {
    let count = n.checked_mul(k).ok_or(Error::BadLength)?;
    if group == 0 {
        return Err(Error::BadGroup);
    }
    let groups = count / group;
    Ok(Quant {
        words: vec![0; count / 8],
        scales: vec![0; groups],
        biases: vec![0; groups],
    })
}

/// MLX's quantizer on rows of k, groups of 32, 64 or 128 (others refused
/// before a write); the first bad group or `None`.
///
/// Upstream: `lora_quant.zig:32  pub fn quantize`.
///
/// # Errors
/// [`Error::BadGroup`] for any other group size.
pub fn quantize(group: usize, values: &[f32], out: &mut Quant) -> Result<Option<usize>, Error> {
    quantize_into(
        group,
        values,
        &mut out.words,
        &mut out.scales,
        &mut out.biases,
    )
}

/// The slice-level quantizer beneath [`quantize`] (upstream passes the
/// three slices of a `Quant` directly).
///
/// # Errors
/// [`Error::BadGroup`] for any group size other than 32, 64 or 128.
pub fn quantize_into(
    group: usize,
    values: &[f32],
    words: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
) -> Result<Option<usize>, Error> {
    match group {
        32 => Ok(affine4_host::quantize_mlx::<32>(
            values, words, scales, biases,
        )),
        64 => Ok(affine4_host::quantize_mlx::<64>(
            values, words, scales, biases,
        )),
        128 => Ok(affine4_host::quantize_mlx::<128>(
            values, words, scales, biases,
        )),
        _ => Err(Error::BadGroup),
    }
}

/// How alike two quantizations of one tensor are: the fraction of equal
/// scales, biases and codes, and of equal groups.
///
/// Upstream: `lora_quant.zig:42  pub const Agreement`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Agreement {
    pub scales: f64,
    pub biases: f64,
    pub codes: f64,
    pub groups: f64,
}

impl Agreement {
    /// Upstream: `lora_quant.zig:48  pub fn identical`.
    pub fn identical(self) -> bool {
        self.scales == 1.0 && self.biases == 1.0 && self.codes == 1.0 && self.groups == 1.0
    }
}

/// The number of groups whose scale, bias or codes differ between `a` and
/// `b`.
///
/// Upstream: `lora_quant.zig:54  pub fn differingGroups`.
pub fn differing_groups(group: usize, a: View<'_>, b: View<'_>) -> usize {
    let gw = group / 8;
    let mut n = 0;
    for g in 0..a.scales.len() {
        let same = a.scales[g] == b.scales[g]
            && a.biases[g] == b.biases[g]
            && a.words[g * gw..g * gw + gw] == b.words[g * gw..g * gw + gw];
        n += usize::from(!same);
    }
    n
}

/// Upstream: `lora_quant.zig:64  pub fn agreement`.
pub fn agreement(group: usize, a: View<'_>, b: View<'_>) -> Agreement {
    let gw = group / 8;
    let groups = a.scales.len();
    let mut s = 0usize;
    let mut bi = 0usize;
    let mut c = 0usize;
    let mut both = 0usize;
    for g in 0..groups {
        let se = a.scales[g] == b.scales[g];
        let be = a.biases[g] == b.biases[g];
        let mut ce = 0usize;
        for i in 0..group {
            let x = (a.words[g * gw + i / 8] >> (4 * (i % 8))) & 0xf;
            let y = (b.words[g * gw + i / 8] >> (4 * (i % 8))) & 0xf;
            if x == y {
                ce += 1;
            }
        }
        s += usize::from(se);
        bi += usize::from(be);
        c += ce;
        both += usize::from(se && be && ce == group);
    }
    let gf = groups as f64;
    Agreement {
        scales: s as f64 / gf,
        biases: bi as f64 / gf,
        codes: c as f64 / (gf * group as f64),
        groups: both as f64 / gf,
    }
}

/// A tensor's values as f32: f32, bf16 and f16 are the dtypes checkpoints
/// and PEFT adapters save.
///
/// Upstream: `lora_quant.zig:90  pub fn toF32`. Upstream converts f16 with
/// Zig's `@floatCast`; the port uses core's exact binary16 decoder
/// (`day0_loader::f16_to_f32`) and bf16 widening (`affine4_host::f32_of`).
///
/// # Errors
/// [`Error::UnsupportedDType`] for another dtype, [`Error::BadLength`] when
/// `bytes` does not hold exactly one element per output value.
pub fn to_f32(dtype: DType, bytes: &[u8], out: &mut [f32]) -> Result<(), Error> {
    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => {}
        _ => return Err(Error::UnsupportedDType),
    }
    let expected = out
        .len()
        .checked_mul(dtype.size())
        .ok_or(Error::BadLength)?;
    if bytes.len() != expected {
        return Err(Error::BadLength);
    }
    match dtype {
        DType::F32 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        DType::BF16 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *o = affine4_host::f32_of(bits);
            }
        }
        DType::F16 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *o = day0_loader::f16_to_f32(bits);
            }
        }
        // validate_factor has already refused every other dtype; the match
        // stays exhaustive without an unreachable branch.
        _ => return Err(Error::UnsupportedDType),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rng::Rng;

    fn alloc(n: usize, group: usize) -> Quant {
        Quant {
            words: vec![0; n / 8],
            scales: vec![0; n / group],
            biases: vec![0; n / group],
        }
    }

    /// A bf16 dense weight (as the public checkpoints ship) of pseudo-random
    /// values, as f32.
    fn dense(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut prng = Rng::new(seed);
        (0..n * k)
            .map(|_| {
                affine4_host::f32_of(affine4_host::bf16_of((prng.float32() - 0.5) * 0.2))
            })
            .collect()
    }

    fn codes(q: &Quant, i: usize) -> u32 {
        (q.words[i / 8] >> (4 * (i % 8))) & 0xf
    }

    /// Upstream: `lora_quant_test.zig:34  test "the quantizer's hand-checked
    /// groups: edge at the maximum, at the minimum, and a tie rounded away
    /// from zero"`.
    #[test]
    fn the_quantizers_hand_checked_groups_edge_at_the_maximum_at_the_minimum_and_a_tie_rounded_away_from_zero()
    {
        let mut v = [0.0f32; 32];
        let mut q = alloc(32, 32);
        // 0..15 twice over: the larger-magnitude edge is the maximum, so the
        // scale is -1 and the bias 15
        for i in 0..16 {
            v[i] = i as f32;
            v[16 + i] = i as f32;
        }
        assert_eq!(quantize(32, &v, &mut q), Ok(None));
        assert_eq!(q.scales[0], affine4_host::bf16_of(-1.0));
        assert_eq!(q.biases[0], affine4_host::bf16_of(15.0));
        for (i, x) in v.iter().enumerate() {
            assert_eq!(codes(&q, i), 15 - *x as u32);
        }
        // -15..0: the minimum is the larger edge, scale +1, bias -15, codes
        // count up
        for i in 0..16 {
            v[i] = i as f32 - 15.0;
            v[16 + i] = i as f32 - 15.0;
        }
        assert_eq!(quantize(32, &v, &mut q), Ok(None));
        assert_eq!(q.scales[0], affine4_host::bf16_of(1.0));
        assert_eq!(q.biases[0], affine4_host::bf16_of(-15.0));
        for i in 0..32 {
            assert_eq!(codes(&q, i), (i % 16) as u32);
        }
        // 2.5 sits halfway between two codes of the 0..15 group (scale -1,
        // bias 15): 12.5 rounds away to 13, not to even 12
        v.fill(0.0);
        v[0] = 15.0;
        v[1] = 2.5;
        assert_eq!(quantize(32, &v, &mut q), Ok(None));
        assert_eq!(codes(&q, 1), 13);
        // a flat group is its own bias, exactly, and every code is zero
        v.fill(0.5);
        assert_eq!(quantize(32, &v, &mut q), Ok(None));
        for i in 0..32 {
            assert_eq!(codes(&q, i), 0);
        }
        assert_eq!(q.biases[0], affine4_host::bf16_of(0.5));
        // a group of zeros keeps zero as an exact grid point
        v.fill(0.0);
        assert_eq!(quantize(32, &v, &mut q), Ok(None));
        assert_eq!(q.biases[0], 0u16);
    }

    /// Upstream: `lora_quant_test.zig:69  test "agreement counts what
    /// differs: one scale, one code"`.
    #[test]
    fn agreement_counts_what_differs_one_scale_one_code() {
        let w = dense(2, 64, 4);
        let mut q = alloc(w.len(), 64);
        assert_eq!(quantize(64, &w, &mut q), Ok(None));
        let mut other = alloc(w.len(), 64);
        other.words.copy_from_slice(&q.words);
        other.scales.copy_from_slice(&q.scales);
        other.biases.copy_from_slice(&q.biases);
        other.scales[0] ^= 1;
        other.words[8] ^= 1;
        let ag = agreement(64, view_of(&q), view_of(&other));
        assert_eq!(ag.scales, 0.5);
        assert_eq!(ag.biases, 1.0);
        assert_eq!(ag.groups, 0.0);
        assert!(ag.codes < 1.0 && !ag.identical());
    }

    /// Upstream: `lora_quant_test.zig:89  test "adapter factors read as f32
    /// from f32, bf16 and f16 bytes"`.
    #[test]
    fn adapter_factors_read_as_f32_from_f32_bf16_and_f16_bytes() {
        let mut out = [0.0f32; 2];
        to_f32(DType::BF16, &[0x80, 0x3f, 0x00, 0xc0], &mut out).unwrap(); // 1.0, -2.0
        assert_eq!(out, [1.0, -2.0]);
        to_f32(DType::F16, &[0x00, 0x3c, 0x00, 0xc0], &mut out).unwrap();
        assert_eq!(out, [1.0, -2.0]);
        to_f32(DType::F32, &[0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0], &mut out).unwrap();
        assert_eq!(out, [1.0, -2.0]);
        assert_eq!(
            to_f32(DType::U8, &[0, 0], &mut out),
            Err(Error::UnsupportedDType)
        );
        assert_eq!(
            to_f32(DType::F32, &[0, 0, 0x80, 0x3f], &mut out),
            Err(Error::BadLength)
        );
    }

    /// Upstream: `lora_quant_test.zig:100  test "the quantizer refuses a
    /// non-finite value, a range that overflows and a scale that collapses,
    /// naming the group"`.
    #[test]
    fn the_quantizer_refuses_a_non_finite_value_a_range_that_overflows_and_a_scale_that_collapses_naming_the_group()
    {
        let mut v = [0.25f32; 128];
        let mut q = alloc(128, 64);
        assert_eq!(quantize(64, &v, &mut q), Ok(None));
        v[70] = f32::NAN;
        assert_eq!(quantize(64, &v, &mut q), Ok(Some(1)));
        v[70] = f32::INFINITY;
        assert_eq!(quantize(64, &v, &mut q), Ok(Some(1)));
        v[70] = 0.25;
        v[3] = -3e38; // hi - lo overflows
        v[4] = 3e38;
        assert_eq!(quantize(64, &v, &mut q), Ok(Some(0)));
        v.fill(1e38); // edge / q0 overflows: a zero scale
        assert_eq!(quantize(64, &v, &mut q), Ok(Some(0)));
    }

    /// Upstream: `lora_quant_test.zig:117  test "a scale or bias that rounds
    /// to a bf16 infinity is refused, naming the group"`.
    #[test]
    fn a_scale_or_bias_that_rounds_to_a_bf16_infinity_is_refused_naming_the_group() {
        let mut v = [3.3e38f32; 128];
        v[..64].fill(0.25);
        v[64] = 3.4e38; // finite in f32, above the largest finite bf16: the
        // stored bias would be infinite
        let mut q = alloc(128, 64);
        assert_eq!(quantize(64, &v, &mut q), Ok(Some(1)));
        v[64] = affine4_host::f32_of(0x7f7f); // the largest finite bf16 is fine
        assert!(affine4_host::f32_of(0x7f7f).is_finite());
        assert_eq!(quantize(64, &v, &mut q), Ok(None));
    }

    /// Upstream: `lora_quant_test.zig:129  test "a group the engine does not
    /// serve is refused before anything is written, a table sized for it
    /// never overrun"`.
    #[test]
    fn a_group_the_engine_does_not_serve_is_refused_before_anything_is_written_a_table_sized_for_it_never_overrun()
    {
        // 256 is the case that wrote count / 128 scales into a table of
        // count / 256
        for group in [0usize, 16, 48, 96, 256] {
            let n = 512;
            let w = dense(1, n, 7);
            let mut q = alloc_quant(1, n, if group == 0 { 128 } else { group })
                .expect("quant table");
            q.words.fill(0xA5A5_A5A5);
            q.scales.fill(0x1234);
            q.biases.fill(0x5678);
            assert_eq!(quantize(group, &w, &mut q), Err(Error::BadGroup));
            assert!(q.words.iter().all(|&x| x == 0xA5A5_A5A5));
            assert!(q.scales.iter().all(|&x| x == 0x1234));
            assert!(q.biases.iter().all(|&x| x == 0x5678));
        }
        for group in [32usize, 64, 128] {
            let w = dense(1, 512, 9);
            let mut q = alloc_quant(1, 512, group).expect("quant table");
            assert_eq!(quantize(group, &w, &mut q), Ok(None));
        }
    }
}
