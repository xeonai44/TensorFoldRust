//! One layer in the device layouts, packed on the host: bf16 widening and
//! row-stacked block-FP8 projections.
//!
//! Port of the host packing helpers of `zig/src/families/kolibri1/pack.zig`
//! (`widen`, `linear`). Device arena uploads and full-layer packing need a
//! CUDA driver/checkpoint mapping and are not part of this slice.

use tensorfold_cuda::fp8;

/// `.float()` of bf16 bytes: exact.
///
/// Upstream: `pack.zig:69  pub fn widen`.
///
/// # Errors
/// [`PackError::UnexpectedTensor`] when the byte length is odd.
pub fn widen_bf16(bytes: &[u8]) -> Result<Vec<f32>, PackError> {
    if bytes.len() % 2 != 0 {
        return Err(PackError::UnexpectedTensor);
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        out.push(f32::from_bits(u32::from(bits) << 16));
    }
    Ok(out)
}

/// One block-FP8 projection as stored: e4m3 codes `[n, k]` and fp32 scale_inv
/// `[ceil(n/128), ceil(k/128)]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fp8Part {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// A block-FP8 projection in the lane's layout (`cuda/fp8.zig`): codes
/// `[npad/64][k/64][8][32][2][8]`, fp32 scale tiles.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub w8: Vec<u8>,
    pub bs: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackError {
    UnexpectedTensor,
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for PackError {}

/// Row-stacked block-FP8 parts as one projection: codes and scales
/// concatenated by rows, then packed.
///
/// Upstream: `pack.zig:100  fn linear`.
///
/// # Errors
/// [`PackError::UnexpectedTensor`] when the parts' widths disagree or a part's
/// rows are not whole 128 blocks.
pub fn linear(parts: &[Fp8Part]) -> Result<Linear, PackError> {
    let Some(first) = parts.first() else {
        return Err(PackError::UnexpectedTensor);
    };
    let k = first.k;
    let mut n = 0usize;
    let mut blocks = 0usize;
    for p in parts {
        if p.k != k || p.n % 128 != 0 {
            return Err(PackError::UnexpectedTensor);
        }
        if p.codes.len() != p.n * p.k
            || p.scales.len() != p.n.div_ceil(128) * p.k.div_ceil(128)
        {
            return Err(PackError::UnexpectedTensor);
        }
        n += p.n;
        blocks += p.scales.len();
    }
    let mut codes = Vec::with_capacity(n * k);
    let mut inv = Vec::with_capacity(blocks);
    for p in parts {
        codes.extend_from_slice(&p.codes);
        inv.extend_from_slice(&p.scales);
    }
    let npad = fp8::padded(n);
    let mut w8 = vec![0u8; npad * k];
    fp8::pack_codes(&mut w8, &codes, n, k);
    let mut bs = vec![0f32; npad * (k / fp8::GROUP)];
    fp8::pack_scales(&mut bs, &inv, n, k);
    Ok(Linear {
        w8,
        bs,
        n,
        k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pack.zig:169  test "q, k and v stack by rows into one projection, codes and scales alike"`.
    #[test]
    fn q_k_and_v_stack_by_rows_into_one_projection_codes_and_scales_alike() {
        let k = 128usize;
        let mut parts = Vec::new();
        for p in 0..3usize {
            let codes: Vec<u8> = (0..128 * k)
                .map(|i| ((i * 13 + p * 7 + 1) & 0xff) as u8)
                .collect();
            parts.push(Fp8Part {
                codes,
                scales: vec![[2.0f32, 3.0, 5.0][p]],
                n: 128,
                k,
            });
        }
        let l = linear(&parts).unwrap();
        assert_eq!(l.n, 384);
        let mut all = Vec::with_capacity(3 * 128 * k);
        for p in &parts {
            all.extend_from_slice(&p.codes);
        }
        let mut want = vec![0u8; 384 * k];
        fp8::pack_codes(&mut want, &all, 384, k);
        assert_eq!(l.w8, want);
        let mut ws = vec![0f32; 384 * 2];
        fp8::pack_scales(&mut ws, &[2.0, 3.0, 5.0], 384, k);
        assert_eq!(l.bs, ws);
    }

    /// Upstream: `pack.zig:195  test "bf16 widens to fp32 exactly, and other dtypes are refused"`.
    #[test]
    fn bf16_widens_to_fp32_exactly_and_other_dtypes_are_refused() {
        let bits = [0x3f80u16, 0xc000, 0x0001];
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let v = widen_bf16(&bytes).unwrap();
        assert_eq!(v[0], 1.0);
        assert_eq!(v[1], -2.0);
        assert_eq!(v[2].to_bits(), 0x00010000);
        assert_eq!(widen_bf16(&bytes[..3]), Err(PackError::UnexpectedTensor));
    }
}
