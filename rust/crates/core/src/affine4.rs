//! CPU affine q4/group64 preparation preserves BF16 metadata and
//! low-bit-first MLX words.
//!
//! Port of `zig/src/core/affine4.zig` (120 lines) — the prepared q4 words,
//! scales and biases the adapters pack. The workers take contiguous group
//! ranges like upstream's, so every byte matches one serial pass.

/// Why a preparation refused (upstream affine4.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadAffineShape,
    NonFiniteAffineInput,
    NonFiniteAffineRange,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadAffineShape => "the affine's shape is unsupported",
            Error::NonFiniteAffineInput => "the affine's input is nonfinite",
            Error::NonFiniteAffineRange => "the affine's group range is degenerate",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The prepared matrices (upstream affine4.zig:5  Prepared).
#[derive(Clone, Debug)]
pub struct Prepared {
    pub n: usize,
    pub k: usize,
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

/// bf16 bits as f32 (upstream affine4.zig:16  asFloat).
pub fn as_float(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32 to bf16 bits, round-to-nearest-even (upstream affine4.zig:19
/// asBf16).
pub fn as_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
}

const MAX_WORKERS: usize = 16;

/// The preparation over bf16 weights (upstream affine4.zig:22  prepare):
/// groups are independent, so the threaded decomposition over contiguous
/// ranges gives the serial pass's bytes.
pub fn prepare(weights: &[u16], n: usize, k: usize) -> Result<Prepared, Error> {
    if n == 0
        || k == 0
        || k % 64 != 0
        || weights.len() != n.checked_mul(k).ok_or(Error::BadAffineShape)?
    {
        return Err(Error::BadAffineShape);
    }
    let mut words = vec![0u32; weights.len() / 8];
    let mut scales = vec![0u16; weights.len() / 64];
    let mut biases = vec![0u16; scales.len()];
    let total_groups = scales.len();
    let workers = MAX_WORKERS
        .min(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .max(1)
        .min((total_groups / 4096).max(1));
    let per = total_groups.div_ceil(workers);
    if workers == 1 {
        groups(weights, &mut words, &mut scales, &mut biases, 0, total_groups)?;
        return Ok(Prepared { n, k, words, scales, biases });
    }
    // contiguous group ranges into disjoint slices (upstream's same
    // decomposition; the threads write, the caller's slices own)
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut words_rest: &mut [u32] = &mut words;
        let mut scales_rest: &mut [u16] = &mut scales;
        let mut biases_rest: &mut [u16] = &mut biases;
        let mut covered = 0usize;
        let total = total_groups;
        for w in 0..workers {
            let first = w * per;
            let last = total.min((w + 1) * per);
            if first >= last {
                break;
            }
            let count = last - first;
            let (w_head, w_tail) = words_rest.split_at_mut(count * 8);
            let (s_head, s_tail) = scales_rest.split_at_mut(count);
            let (b_head, b_tail) = biases_rest.split_at_mut(count);
            words_rest = w_tail;
            scales_rest = s_tail;
            biases_rest = b_tail;
            let weights = &weights[covered * 64..];
            covered += count;
            handles.push(scope.spawn(move || {
                groups(weights, w_head, s_head, b_head, 0, count)
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok::<(), Error>(())
    })?;
    Ok(Prepared { n, k, words, scales, biases })
}

/// Groups [first, last): each group's 64 inputs to one scale, one bias and
/// eight low-bit-first words (upstream affine4.zig:66  groups).
pub fn groups(
    weights: &[u16],
    words: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
    first: usize,
    last: usize,
) -> Result<(), Error> {
    for group in first..last {
        let values = &weights[group * 64..][..64];
        for &bits in values {
            if !as_float(bits).is_finite() {
                return Err(Error::NonFiniteAffineInput);
            }
        }
        let mut lower = f32::INFINITY;
        let mut upper = 0f32;
        for &bits in values {
            let v = as_float(bits);
            lower = lower.min(v);
            upper = upper.max(v);
        }
        let mut bias: f32 = if lower.abs() > upper.abs() { lower } else { upper };
        let mut scale: f32 = ((upper - lower) / 15.0).max(1e-7);
        if bias >= 0.0 {
            scale = -scale;
        }
        let zero = (bias / scale).round();
        if zero != 0.0 {
            scale = bias / zero;
        } else {
            bias = 0.0;
        }
        if !scale.is_finite() || scale == 0.0 {
            return Err(Error::NonFiniteAffineRange);
        }
        scales[group] = as_bf16(scale);
        biases[group] = as_bf16(bias);
        for word in &mut words[group * 8..][..8] {
            *word = 0;
        }
        for (index, &bits) in values.iter().enumerate() {
            let code = ((as_float(bits) - bias) / scale)
                .round()
                .clamp(0.0, 15.0) as u32;
            words[group * 8 + index / 8] |= code << (4 * (index % 8));
        }
    }
    Ok(())
}

/// The preparation source's hash (upstream affine4.zig:116  signature —
/// the port hashes its own file; upstream hashes affine4.zig).
pub fn signature() -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut result = [0u8; 32];
    result.copy_from_slice(&Sha256::digest(include_str!("affine4.rs")));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// q4 shape and finite input checks occur before preparation (upstream
    /// affine4.zig's first test).
    #[test]
    fn q4_shape_and_finite_input_checks_occur_before_preparation() {
        let w = [0u16; 64];
        assert_eq!(Err(Error::BadAffineShape), prepare(&w, 1, 63).map(|_| ()));
        let mut w = [0u16; 64];
        w[7] = 0x7fc0;
        assert_eq!(Err(Error::NonFiniteAffineInput), prepare(&w, 1, 64).map(|_| ()));
    }

    /// A threaded preparation gives the serial pass's bytes (upstream
    /// affine4.zig's second test; the fill rides the port's fixed stream —
    /// upstream feeds Zig's DefaultPrng, and the check compares one pass
    /// against another, so the stream's values are not a pinned contract).
    #[test]
    fn a_threaded_preparation_gives_the_serial_pass_bytes() {
        let n = 64;
        let k = 4096;
        let mut w = vec![0u16; n * k];
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // a normal-ish float in (-1, 1) from the top bits (upstream's
            // floatNorm's shape)
            let f = ((z >> 40) as f64) * (1.0 / (1u64 << 24) as f64) * 2.0 - 1.0;
            as_bf16(f as f32)
        };
        for x in w.iter_mut() {
            *x = next();
        }
        let p = prepare(&w, n, k).unwrap();
        let mut words = vec![0u32; w.len() / 8];
        let mut scales = vec![0u16; w.len() / 64];
        let mut biases = vec![0u16; scales.len()];
        let count = scales.len();
        groups(&w, &mut words, &mut scales, &mut biases, 0, count).unwrap();
        assert_eq!(words, p.words);
        assert_eq!(scales, p.scales);
        assert_eq!(biases, p.biases);
    }

    /// Constant positive, negative and tiny groups retain signed scales and
    /// exact zero codes (upstream affine4.zig's third test).
    #[test]
    fn constant_groups_retain_signed_scales_and_exact_zero_codes() {
        let mut w = [0u16; 3 * 64];
        w[..64].fill(0x3f80);
        w[64..128].fill(0xbf80);
        w[128..].fill(as_bf16(1e-20));
        let p = prepare(&w, 3, 64).unwrap();
        assert_eq!(0xb3d7, p.scales[0]);
        assert_eq!(0x3d89, p.scales[1]);
        assert_eq!(0, p.biases[2]);
        for word in &p.words {
            assert_eq!(0, *word);
        }
    }
}
