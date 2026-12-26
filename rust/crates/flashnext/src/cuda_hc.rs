//! Layer-0 hyper-connection host checks: mode 0 writes each 256-wide
//! chunk's sum of squares.
//!
//! Port of `zig/src/families/flashnext/cuda_hc.zig` (301 lines). Every
//! kernel's host oracle is safe owned Rust over slices; the upstream inline
//! tests are mirrored after the functions.

use tensorfold_core::bf16_round;

/// Refusals shared by these host checks (upstream's `error.UnexpectedTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnexpectedTensor;

impl std::fmt::Display for UnexpectedTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for UnexpectedTensor {}

fn promote(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16(x: f32) -> u16 {
    bf16_round::bits(x)
}

/// glue._hc_writeback mode 0: pss[c, s] is a pairwise sum of squares of
/// stream s, chunk c.
///
/// Upstream: `cuda_hc.zig:4  pub fn partialSums`.
pub fn partial_sums(
    h: &[u16],
    dims: usize,
    streams: usize,
    out: &mut [f32],
) -> Result<(), UnexpectedTensor> {
    const BLOCK: usize = 256;
    if dims == 0 || dims % BLOCK != 0 || h.len() != streams * dims {
        return Err(UnexpectedTensor);
    }
    let nc = dims / BLOCK;
    if out.len() != nc * streams {
        return Err(UnexpectedTensor);
    }
    for c in 0..nc {
        for s in 0..streams {
            let mut buf = [0f32; BLOCK];
            for (i, slot) in buf.iter_mut().enumerate() {
                let bits = h[s * dims + c * BLOCK + i];
                let v = promote(bits);
                *slot = v * v;
            }
            let mut n = BLOCK;
            while n > 1 {
                n /= 2;
                for i in 0..n {
                    buf[i] = buf[2 * i] + buf[2 * i + 1];
                }
            }
            out[c * streams + s] = buf[0];
        }
    }
    Ok(())
}

/// Steps between two positive finite floats. Triton's block sum lands a
/// couple of steps from a pairwise sum.
///
/// Upstream: `cuda_hc.zig:36  pub fn ulps`.
pub fn ulps(a: f32, b: f32) -> u32 {
    let xa = a.to_bits() as i32;
    let xb = b.to_bits() as i32;
    let d = xa - xb;
    if d < 0 {
        (-d) as u32
    } else {
        d as u32
    }
}

/// Upstream `cuda_hc.zig:49  pub const tile_bn`.
pub const TILE_BN: usize = 64;

/// MLX (n, k8) words to [n/64][k/32][64][4], n padded up to 64. qmm.tile_words.
///
/// Upstream: `cuda_hc.zig:53  pub fn tileWords`.
pub fn tile_words(words: &[u8], n: usize, k8: usize) -> Result<Vec<u8>, UnexpectedTensor> {
    if k8 == 0 || k8 % 4 != 0 || words.len() != n * k8 * 4 {
        return Err(UnexpectedTensor);
    }
    let npad = n.div_ceil(TILE_BN) * TILE_BN;
    let kg = k8 / 4;
    let mut out = vec![0u8; (npad / TILE_BN) * kg * TILE_BN * 4 * 4];
    for r in 0..n {
        let tile = r / TILE_BN;
        let local = r % TILE_BN;
        for g in 0..kg {
            for w in 0..4 {
                let src = ((r * k8) + g * 4 + w) * 4;
                let dst = (((tile * kg + g) * TILE_BN + local) * 4 + w) * 4;
                out[dst..dst + 4].copy_from_slice(&words[src..src + 4]);
            }
        }
    }
    Ok(out)
}

/// (rows, cols) bf16 to (cols, rows), the tiled Q4 scale layout.
///
/// Upstream: `cuda_hc.zig:75  pub fn transposeBf16`.
pub fn transpose_bf16(src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, UnexpectedTensor> {
    if src.len() != rows * cols * 2 {
        return Err(UnexpectedTensor);
    }
    let mut out = vec![0u8; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            let from = (r * cols + c) * 2;
            let to = (c * rows + r) * 2;
            out[to..to + 2].copy_from_slice(&src[from..from + 2]);
        }
    }
    Ok(out)
}

/// The normed row _qmm_hcdown writes: bf16(h * rinv * scale), one rinv per
/// stream from that stream's partial sums.
///
/// Upstream: `cuda_hc.zig:90  pub fn normed`.
#[allow(clippy::too_many_arguments)]
pub fn normed(
    h: &[u16],
    pss: &[f32],
    scale: &[f32],
    dims: usize,
    streams: usize,
    eps: f32,
    out: &mut [u16],
) -> Result<(), UnexpectedTensor> {
    let nc = dims / 256;
    if dims == 0
        || dims % 256 != 0
        || h.len() != streams * dims
        || pss.len() != nc * streams
        || scale.len() != h.len()
        || out.len() != h.len()
    {
        return Err(UnexpectedTensor);
    }
    for s in 0..streams {
        let mut total: f32 = 0.0;
        for c in 0..nc {
            total += pss[c * streams + s];
        }
        let rinv = 1.0 / (total / dims as f32 + eps).sqrt();
        for i in 0..dims {
            let hv = promote(h[s * dims + i]);
            out[s * dims + i] = bf16(hv * rinv * scale[s * dims + i]);
        }
    }
    Ok(())
}

/// fp32 dot of the first K-slice against output column 0, groups of 32, from
/// the MLX row (not the tiled copy).
///
/// Upstream: `cuda_hc.zig:105  pub fn firstPartial`.
pub fn first_partial(
    row_normed: &[u16],
    row_words: &[u8],
    scale_row: &[u8],
    bias_row: &[u8],
    groups: usize,
) -> Result<f32, UnexpectedTensor> {
    if row_normed.len() < groups * 32
        || row_words.len() < groups * 16
        || scale_row.len() < groups * 2
        || bias_row.len() < groups * 2
    {
        return Err(UnexpectedTensor);
    }
    let mut acc: f32 = 0.0;
    for g in 0..groups {
        let mut buf = [0f32; 32];
        let mut p: f32 = 0.0;
        for i in 0..4 {
            let at = (g * 4 + i) * 4;
            let word = u32::from_le_bytes([
                row_words[at],
                row_words[at + 1],
                row_words[at + 2],
                row_words[at + 3],
            ]);
            for j in 0..8 {
                let q = ((word >> (j * 4)) & 0xF) as f32;
                let xv = promote(row_normed[g * 32 + i * 8 + j]);
                buf[i * 8 + j] = xv;
                p += xv * q;
            }
        }
        let mut n = 32;
        while n > 1 {
            n /= 2;
            for i in 0..n {
                buf[i] = buf[2 * i] + buf[2 * i + 1];
            }
        }
        let s = promote(u16::from_le_bytes([scale_row[g * 2], scale_row[g * 2 + 1]]));
        let b = promote(u16::from_le_bytes([bias_row[g * 2], bias_row[g * 2 + 1]]));
        acc += p * s + buf[0] * b;
    }
    Ok(acc)
}

/// glue._hc_reduce_act: sum the K slices in order, round, divide by the
/// stream count, SiLU, and the inject gates.
///
/// Upstream: `cuda_hc.zig:159  pub fn reduceAct`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_act(
    part: &[f32],
    sk: usize,
    ndn: usize,
    low: usize,
    streams: usize,
    act: &mut [u16],
    inj: &mut [u16],
    xs: &mut [f32],
) -> Result<(), UnexpectedTensor> {
    if low == 0
        || low % 32 != 0
        || ndn < low + streams
        || part.len() != sk * ndn
        || act.len() != low
        || inj.len() != streams
        || xs.len() != low / 32
    {
        return Err(UnexpectedTensor);
    }
    let round32 = bf16_round::round32;
    for i in 0..low {
        let mut sum: f32 = 0.0;
        for s in 0..sk {
            sum += part[s * ndn + i];
        }
        let y = round32(round32(sum) / streams as f32);
        act[i] = bf16(y / (1.0 + (-y).exp()));
    }
    let mut buf = [0f32; 32];
    for g in 0..low / 32 {
        for (j, slot) in buf.iter_mut().enumerate() {
            *slot = promote(act[g * 32 + j]);
        }
        let mut n = 32;
        while n > 1 {
            n /= 2;
            for i in 0..n {
                buf[i] = buf[2 * i] + buf[2 * i + 1];
            }
        }
        xs[g] = buf[0];
    }
    for s in 0..streams {
        let mut sum: f32 = 0.0;
        for k in 0..sk {
            sum += part[k * ndn + low + s];
        }
        let y = round32(round32(sum) / streams as f32);
        let sig = round32(1.0 / (1.0 + (-y).exp()));
        inj[s] = bf16(2.0 * sig);
    }
    Ok(())
}

/// One mixed hidden row: up-dot each stream, sigmoid-gate it by that
/// stream's normed value, then average.
///
/// Upstream: `cuda_hc.zig:197  pub fn mix`.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    act: &[u16],
    xs: &[f32],
    normed_row: &[u16],
    words: &[u8],
    scales: &[u8],
    biases: &[u8],
    n: usize,
    k8: usize,
    dims: usize,
    streams: usize,
    out: &mut [u16],
) -> Result<(), UnexpectedTensor> {
    let kg = k8 / 4;
    if dims == 0
        || k8 == 0
        || k8 % 4 != 0
        || act.len() < kg * 32
        || xs.len() < kg
        || normed_row.len() != streams * dims
        || out.len() != dims
    {
        return Err(UnexpectedTensor);
    }
    if words.len() != n * k8 * 4 || scales.len() != n * kg * 2 || biases.len() != scales.len() {
        return Err(UnexpectedTensor);
    }
    let round32 = bf16_round::round32;
    for (col, slot) in out.iter_mut().enumerate().take(dims) {
        let mut total: f32 = 0.0;
        for s in 0..streams {
            let row = s * dims + col;
            let mut acc: f32 = 0.0;
            let word_row = &words[row * k8 * 4..][..k8 * 4];
            let scale_row = &scales[row * kg * 2..][..kg * 2];
            let bias_row = &biases[row * kg * 2..][..kg * 2];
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
                        p += promote(act[g * 32 + i * 8 + j]) * q;
                    }
                }
                let at = g * 2;
                let sc = promote(u16::from_le_bytes([scale_row[at], scale_row[at + 1]]));
                let bias = promote(u16::from_le_bytes([bias_row[at], bias_row[at + 1]]));
                acc += p * sc + xs[g] * bias;
            }
            let up = round32(acc);
            let sig = round32(1.0 / (1.0 + (-up).exp()));
            total += round32(sig * promote(normed_row[row]));
        }
        *slot = bf16(total / streams as f32);
    }
    Ok(())
}

fn bf16_steps(a: u16, b: u16) -> u32 {
    let oa: i32 = if a >= 0x8000 {
        !(i32::from(a))
    } else {
        i32::from(a)
    };
    let ob: i32 = if b >= 0x8000 {
        !(i32::from(b))
    } else {
        i32::from(b)
    };
    let d = oa - ob;
    if d < 0 {
        (-d) as u32
    } else {
        d as u32
    }
}

/// Upstream: `cuda_hc.zig:243  pub fn mixedSteps`.
pub fn mixed_steps(gpu: u16, host: u16) -> u32 {
    bf16_steps(gpu, host)
}

/// Mode 4's branch: the K slices added in slice order, then one bf16 round.
///
/// Upstream: `cuda_hc.zig:248  pub fn sumSlices`.
pub fn sum_slices(
    part: &[f32],
    sk: usize,
    n: usize,
    out: &mut [u16],
) -> Result<(), UnexpectedTensor> {
    if sk == 0 || n == 0 || part.len() != sk * n || out.len() != n {
        return Err(UnexpectedTensor);
    }
    for i in 0..n {
        let mut acc = part[i];
        for k in 1..sk {
            acc += part[k * n + i];
        }
        out[i] = bf16(acc);
    }
    Ok(())
}

/// Mode 4's hidden update: one bf16 rounding of hidden + branch * inject,
/// the write-back's fused multiply-add.
///
/// Upstream: `cuda_hc.zig:260  pub fn applyBranch`.
pub fn apply_branch(
    h: &[u16],
    branch: &[u16],
    inj: &[u16],
    dims: usize,
    streams: usize,
    out: &mut [u16],
) -> Result<(), UnexpectedTensor> {
    if dims == 0
        || h.len() != streams * dims
        || branch.len() != dims
        || inj.len() != streams
        || out.len() != h.len()
    {
        return Err(UnexpectedTensor);
    }
    for s in 0..streams {
        let gate = promote(inj[s]);
        for i in 0..dims {
            out[s * dims + i] = bf16(promote(h[s * dims + i]) + promote(branch[i]) * gate);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_0_partial_sums_are_the_squares_of_one_256_wide_chunk() {
        let mut h = [0u16; 256];
        h[0] = 0x3f80;
        let mut out = [0f32; 1];
        partial_sums(&h, 256, 1, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
    }

    #[test]
    fn ulps_counts_steps_between_positive_floats() {
        let a: f32 = 1.0;
        let b = f32::from_bits(a.to_bits() + 2);
        assert_eq!(ulps(a, b), 2);
    }

    #[test]
    fn tiled_words_keep_row_0_in_the_first_tiles_local_row_0() {
        let mut words = [0u8; 16];
        words[0..4].copy_from_slice(&0x21u32.to_le_bytes());
        let out = tile_words(&words, 1, 4).unwrap();
        assert_eq!(u32::from_le_bytes([out[0], out[1], out[2], out[3]]), 0x21);
        assert_eq!(
            u32::from_le_bytes([out[16], out[17], out[18], out[19]]),
            0
        );
    }

    #[test]
    fn the_down_norm_writes_bf16_of_h_times_rinv_times_scale() {
        let mut h = [0u16; 256];
        h[0] = 0x3f80;
        let pss = [1f32];
        let scale = [1f32; 256];
        let mut out = [0u16; 256];
        normed(&h, &pss, &scale, 256, 1, 1e-6, &mut out).unwrap();
        let rinv = 1.0 / (1.0f32 / 256.0 + 1e-6).sqrt();
        assert_eq!(out[0], bf16_round::bits(rinv));
        assert_eq!(out[1], 0);
    }

    #[test]
    fn a_zero_down_projection_sum_is_silu_zero_and_an_inject_gate_of_one() {
        let part = [0f32; 33];
        let mut act = [0u16; 32];
        let mut inj = [0u16; 1];
        let mut xs = [0f32; 1];
        reduce_act(&part, 1, 33, 32, 1, &mut act, &mut inj, &mut xs).unwrap();
        assert_eq!(act[0], 0);
        assert_eq!(inj[0], 0x3f80);
        assert_eq!(xs[0], 0.0);
    }

    #[test]
    fn slices_add_in_order_and_round_once() {
        let part = [1f32, 0.0, 0.5, 0.0];
        let mut out = [0u16; 2];
        sum_slices(&part, 2, 2, &mut out).unwrap();
        assert_eq!(out[0], bf16_round::bits(1.5));
        assert_eq!(out[1], 0);
    }

    #[test]
    fn a_branch_of_one_times_an_inject_gate_of_one_adds_one() {
        let h = [0u16];
        let branch = [0x3f80u16];
        let inj = [0x3f80u16];
        let mut out = [0u16; 1];
        apply_branch(&h, &branch, &inj, 1, 1, &mut out).unwrap();
        assert_eq!(out[0], 0x3f80);
    }

    #[test]
    fn the_fused_product_is_rounded_once_with_the_hidden_value() {
        let h = [0x3b34u16];
        let branch = [0xbe16u16];
        let inj = [0x3c9au16];
        let mut out = [0u16; 1];
        apply_branch(&h, &branch, &inj, 1, 1, &mut out).unwrap();
        assert_eq!(out[0], 0xb6f0);
    }

    #[test]
    fn a_zero_activation_mixes_to_a_zero_hidden_value() {
        let act = [0u16; 32];
        let xs = [0f32];
        let row = [0u16; 1];
        let words = [0u8; 16];
        let scale = [0u8; 2];
        let bias = [0u8; 2];
        let mut mixed = [0u16; 1];
        mix(
            &act, &xs, &row, &words, &scale, &bias, 1, 4, 1, 1, &mut mixed,
        )
        .unwrap();
        assert_eq!(mixed[0], 0);
    }
}
