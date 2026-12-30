//! Group-32 lane matmul: MLX words packed as `qmm.pack`, then the shared CUDA
//! kernel's 16-row tile.
//!
//! Port of the host-pure surface of `zig/src/families/flashnext/cuda_qmm.zig`
//! (207 lines): `group`, the lane offsets, the launch shape constants, `Packed`,
//! `pack` (`:41`) and `dotRow` (`:94`), with both inline walks (`:179`, `:193`).
//! The device `matmul` and `partials` launches need the CUDA driver/kernels and
//! stay unported.

use tensorfold_core::bf16_round::bits as to_bf16;

/// Upstream: `cuda_qmm.zig:5  pub const group`.
pub const GROUP: usize = 32;

const OFFSETS: [usize; 8] = [0, 8, 16, 24, 1, 9, 17, 25];

/// `LaneTile<32, 16, 64, 1, 4, 4>::SMEM`. One by four warps, four stages.
///
/// Upstream: `cuda_qmm.zig:12  pub const smem`.
pub const SMEM: u32 = 9472;
/// Upstream: `cuda_qmm.zig:13  pub const threads`.
pub const THREADS: u32 = 128;

/// The qmm refusals (upstream's `error.UnexpectedTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QmmError {
    UnexpectedTensor,
}

impl std::fmt::Display for QmmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for QmmError {}

/// Upstream: `cuda_qmm.zig:16  pub const Packed`. `deinit` is `Drop` in Rust.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packed {
    pub weight: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
    pub n: usize,
    pub k: usize,
    pub npad: usize,
}

fn nibble(words: &[u8], k8: usize, col: usize, pos: usize) -> u32 {
    let word_i = pos / 8;
    let shift = ((pos % 8) * 4) as u32;
    let off = (col * k8 + word_i) * 4;
    let word = u32::from_le_bytes([words[off], words[off + 1], words[off + 2], words[off + 3]]);
    (word >> shift) & 0xF
}

/// MLX `(n, k/8)` words and `(n, k/32)` scales and biases -> the lane layout.
/// `n` is padded to 128.
///
/// Upstream: `cuda_qmm.zig:41  pub fn pack`.
///
/// # Errors
/// [`QmmError::UnexpectedTensor`] for a malformed `k8`, word count or
/// scale/bias extent.
pub fn pack(
    words: &[u8],
    scales: &[u8],
    biases: &[u8],
    n: usize,
    k8: usize,
) -> Result<Packed, QmmError> {
    let words_len = n
        .checked_mul(k8)
        .and_then(|v| v.checked_mul(4))
        .ok_or(QmmError::UnexpectedTensor)?;
    if k8 == 0 || k8 % 4 != 0 || words.len() != words_len {
        return Err(QmmError::UnexpectedTensor);
    }
    let k = k8 * 8;
    if k % GROUP != 0 {
        return Err(QmmError::UnexpectedTensor);
    }
    let kg = k / GROUP;
    let scales_len = n
        .checked_mul(kg)
        .and_then(|v| v.checked_mul(2))
        .ok_or(QmmError::UnexpectedTensor)?;
    if scales.len() != scales_len || biases.len() != scales_len {
        return Err(QmmError::UnexpectedTensor);
    }
    let npad = n.div_ceil(128) * 128;
    let tiles = npad / 64;
    let weight_len = tiles
        .checked_mul(kg)
        .and_then(|v| v.checked_mul(8 * 32 * 4))
        .ok_or(QmmError::UnexpectedTensor)?;
    let mut weight = vec![0u8; weight_len];
    for col in 0..n {
        let tile = col / 64;
        let inner = col % 64;
        let j = inner / 8;
        let r = inner % 8;
        for g in 0..kg {
            for c in 0..4usize {
                let mut bits: u32 = 0;
                for (p, off) in OFFSETS.iter().enumerate() {
                    let pos = g * GROUP + 2 * c + off;
                    bits |= nibble(words, k8, col, pos) << (p * 4);
                }
                let idx = r * 4 + c;
                let dst = (((tile * kg + g) * 8 + j) * 32 + idx) * 4;
                weight[dst..dst + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    let out_len = kg * npad * 2;
    let mut scales_out = vec![0u8; out_len];
    let mut biases_out = vec![0u8; out_len];
    for g in 0..kg {
        for col in 0..n {
            let src = (col * kg + g) * 2;
            let dst = (g * npad + col) * 2;
            scales_out[dst..dst + 2].copy_from_slice(&scales[src..src + 2]);
            biases_out[dst..dst + 2].copy_from_slice(&biases[src..src + 2]);
        }
    }
    Ok(Packed {
        weight,
        scales: scales_out,
        biases: biases_out,
        n,
        k,
        npad,
    })
}

/// bf16 bits as f32.
fn promote(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// One row: each group is `dot(x, q) * scale + xs * bias`, groups added in
/// order, then rounded to bf16.
///
/// Upstream: `cuda_qmm.zig:94  pub fn dotRow`.
///
/// # Errors
/// [`QmmError::UnexpectedTensor`] for a width not a whole number of groups or
/// mismatched `x`/`xs`/`words`/`scales`/`biases`/`out` extents.
#[allow(clippy::too_many_arguments)]
pub fn dot_row(
    x: &[u16],
    xs: &[f32],
    words: &[u8],
    scales: &[u8],
    biases: &[u8],
    n: usize,
    k: usize,
    out: &mut [u16],
) -> Result<(), QmmError> {
    if k == 0 || k % GROUP != 0 || x.len() < k || xs.len() < k / GROUP || out.len() < n {
        return Err(QmmError::UnexpectedTensor);
    }
    let kg = k / GROUP;
    let k8 = k / 8;
    let words_len = n
        .checked_mul(k8)
        .and_then(|v| v.checked_mul(4))
        .ok_or(QmmError::UnexpectedTensor)?;
    let rests_len = n
        .checked_mul(kg)
        .and_then(|v| v.checked_mul(2))
        .ok_or(QmmError::UnexpectedTensor)?;
    if words.len() != words_len || scales.len() != rests_len || biases.len() != rests_len {
        return Err(QmmError::UnexpectedTensor);
    }
    for col in 0..n {
        let mut acc: f32 = 0.0;
        let word_row = &words[col * k8 * 4..][..k8 * 4];
        let scale_row = &scales[col * kg * 2..][..kg * 2];
        let bias_row = &biases[col * kg * 2..][..kg * 2];
        for g in 0..kg {
            let mut p: f32 = 0.0;
            for i in 0..4 {
                let at = (g * 4 + i) * 4;
                let word = u32::from_le_bytes([
                    word_row[at],
                    word_row[at + 1],
                    word_row[at + 2],
                    word_row[at + 3],
                ]);
                for j in 0..8 {
                    let q = ((word >> (j * 4)) & 0xF) as f32;
                    p += promote(x[g * GROUP + i * 8 + j]) * q;
                }
            }
            let s = promote(u16::from_le_bytes([scale_row[g * 2], scale_row[g * 2 + 1]]));
            let b = promote(u16::from_le_bytes([bias_row[g * 2], bias_row[g * 2 + 1]]));
            acc = xs[g].mul_add(b, p.mul_add(s, acc));
        }
        out[col] = to_bf16(acc);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_qmm.zig:179  test "one group's first nibble pair lands in the lane word"`.
    #[test]
    fn one_groups_first_nibble_pair_lands_in_the_lane_word() {
        let mut words = [0u8; 16];
        words[..4].copy_from_slice(&0x21u32.to_le_bytes());
        let scale = 0x3f80u16.to_le_bytes();
        let bias = [0u8; 2];
        let got = pack(&words, &scale, &bias, 1, 4).unwrap();
        assert_eq!(128, got.npad);
        assert_eq!(
            0x20001u32,
            u32::from_le_bytes([got.weight[0], got.weight[1], got.weight[2], got.weight[3]])
        );
        assert_eq!(
            0u32,
            u32::from_le_bytes([got.weight[4], got.weight[5], got.weight[6], got.weight[7]])
        );
        assert_eq!(
            0x3f80u16,
            u16::from_le_bytes([got.scales[0], got.scales[1]])
        );
        assert_eq!(
            Err(QmmError::UnexpectedTensor),
            pack(&words, &scale[..1], &bias, 1, 4).map(|_| ())
        );
    }

    /// Upstream: `cuda_qmm.zig:193  test "scale times the nibble dot plus the group bias rounds to five"`.
    #[test]
    fn scale_times_the_nibble_dot_plus_the_group_bias_rounds_to_five() {
        let mut words = [0u8; 16];
        words[..4].copy_from_slice(&0x21u32.to_le_bytes());
        let scale = 0x3f80u16.to_le_bytes();
        let bias = 0x3f80u16.to_le_bytes();
        let mut x = [0u16; 32];
        x[0] = 0x3f80;
        x[1] = 0x3f80;
        let xs = [2.0f32];
        let mut out = [0u16; 1];
        dot_row(&x, &xs, &words, &scale, &bias, 1, 32, &mut out).unwrap();
        assert_eq!(0x40a0, out[0]);
        assert_eq!(
            Err(QmmError::UnexpectedTensor),
            dot_row(&x, &xs, &words, &scale, &bias, 1, 30, &mut out)
        );
    }
}
