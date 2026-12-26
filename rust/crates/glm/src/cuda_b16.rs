//! GLM-5.3-Flash's BF16 matmuls on CUDA (attention, router, shared experts):
//! the Python family's B16 path.
//!
//! Port of the host launch surface of `zig/src/families/glm/cuda_b16.zig`
//! (145 lines): split-K, partial bytes, the decode tile table and `matmul`'s
//! launch selection over the safe host launch recorder.

use crate::cuda_capture::{Args, Function};
use crate::cuda_glue::{GlueError, Set};

/// qmm.SPLIT_TARGET, B16_SPLIT_COLS, B16_BK, geometry.MLA_B16_SLICES and
/// MLA_B16_ROWS_FROM.
pub const SPLIT_TARGET: usize = 192;
pub const SPLIT_COLS: usize = 64;
pub const BK: usize = 64;
pub const MAX_SLICES: usize = 8;
pub const ROWS_FROM: usize = 128;

/// qmm.b16_split_k: K slices doubled while the 64-column tiles stay under
/// 192 and each slice keeps 4 steps of 64.
///
/// Upstream: `cuda_b16.zig:15  pub fn splitK`.
#[must_use]
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(SPLIT_COLS);
    let steps = k / BK;
    let mut sk = 1usize;
    while sk < MAX_SLICES
        && tiles * sk < SPLIT_TARGET
        && steps % (sk * 2) == 0
        && steps / (sk * 2) >= 4
    {
        sk *= 2;
    }
    sk
}

/// The fp32 split-K partials a window of `m` rows needs (0 when it sums in
/// registers or takes one slice).
///
/// Upstream: `cuda_b16.zig:48  pub fn partBytes`.
#[must_use]
pub fn part_bytes(m: usize, n: usize, k: usize) -> usize {
    let sk = split_k(n, k);
    if m >= ROWS_FROM || sk == 1 {
        0
    } else {
        sk * m * n * 4
    }
}

/// Triton's one-row `_bmm` (aot.json M = 1, GB10): BLOCK_N, stages by (n, k).
struct DecodeTile {
    n: usize,
    k: usize,
    bn: u32,
    st: u32,
}

const DECODE_TILES: [DecodeTile; 24] = [
    DecodeTile { n: 4096, k: 4096, bn: 32, st: 2 },
    DecodeTile { n: 4096, k: 128, bn: 32, st: 2 },
    DecodeTile { n: 4096, k: 2816, bn: 32, st: 2 },
    DecodeTile { n: 4096, k: 5632, bn: 32, st: 2 },
    DecodeTile { n: 5376, k: 1536, bn: 32, st: 2 },
    DecodeTile { n: 8192, k: 1536, bn: 32, st: 2 },
    DecodeTile { n: 12576, k: 4096, bn: 32, st: 3 },
    DecodeTile { n: 4096, k: 1024, bn: 32, st: 3 },
    DecodeTile { n: 160, k: 4096, bn: 32, st: 3 },
    DecodeTile { n: 1280, k: 4096, bn: 32, st: 3 },
    DecodeTile { n: 2816, k: 128, bn: 32, st: 3 },
    DecodeTile { n: 2688, k: 128, bn: 32, st: 3 },
    DecodeTile { n: 4096, k: 8192, bn: 64, st: 2 },
    DecodeTile { n: 4096, k: 704, bn: 64, st: 2 },
    DecodeTile { n: 4096, k: 16384, bn: 64, st: 2 },
    DecodeTile { n: 4096, k: 1536, bn: 64, st: 2 },
    DecodeTile { n: 4096, k: 2048, bn: 64, st: 2 },
    DecodeTile { n: 16384, k: 1536, bn: 64, st: 2 },
    DecodeTile { n: 2048, k: 4096, bn: 64, st: 2 },
    DecodeTile { n: 1408, k: 4096, bn: 64, st: 2 },
    DecodeTile { n: 8192, k: 128, bn: 64, st: 2 },
    DecodeTile { n: 24896, k: 4096, bn: 64, st: 2 },
    DecodeTile { n: 77440, k: 4096, bn: 64, st: 2 },
    DecodeTile { n: 154880, k: 4096, bn: 64, st: 2 },
];

fn decode_tile(n: usize, k: usize) -> Option<&'static DecodeTile> {
    DECODE_TILES.iter().find(|t| t.n == n && t.k == k)
}

fn cdiv(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// qmm.matmul for a B16 weight: out [m][n] bf16 (fp32 with `wide`) = x . w;
/// 128+ rows sum in registers, else `part`.
///
/// Upstream: `cuda_b16.zig:53  pub fn matmul`.
///
/// # Errors
/// [`GlueError::KNotMultipleOf64`] or a wrapped mm/projection refusal.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    set: &Set<'_>,
    x: u64,
    x_stride: usize,
    w: u64,
    out: u64,
    part: u64,
    m: usize,
    n: usize,
    k: usize,
    wide: bool,
) -> Result<(), GlueError> {
    if k % BK != 0 {
        return Err(GlueError::KNotMultipleOf64);
    }
    if let Some(mk) = set.mm {
        // tiled weights, packed or bf16
        let t = if let Some(p) = set.packs {
            p.tiled(w, n, k)
        } else {
            crate::cuda_mm::Tiled::bf16(w, n, k)
        };
        return crate::cuda_mm::matmul(
            mk,
            &set.rec,
            x,
            x_stride,
            t,
            out,
            part,
            m,
            wide,
            set.prompt,
        );
    }
    let sk = split_k(n, k);
    let mut a = Args::new();
    a.add64(x).add64(w).add64(out);
    if m < ROWS_FROM {
        a.add64(if sk > 1 { part } else { out });
    }
    a.add_i64(m as i64)
        .add_i64(x_stride as i64)
        .add_i64(n as i64)
        .add_i64(k as i64)
        .add_i32(sk as i32)
        .add_i32(i32::from(wide));
    if m >= ROWS_FROM
        && x % 16 == 0
        && x_stride % 8 == 0
        && n % 8 == 0
        && out % 16 == 0
    {
        // the cp.async tiles
        let one = sk == 1 && n > 256;
        let f: Function = if one {
            set.glue.bmm_tile1
        } else {
            set.glue.bmm_tile
        };
        let bn: usize = if one { 128 } else { 64 };
        let shared: u32 = if one {
            crate::cuda_glue::BMM_TILE1_SMEM[usize::from(wide)]
        } else {
            crate::cuda_glue::BMM_TILE_SMEM
        };
        set.rec.borrow_mut().record(
            f.id,
            [cdiv(m, 128) as u32, cdiv(n, bn) as u32, 1],
            256,
            shared,
            a.values(),
        );
        return Ok(());
    }
    if m >= ROWS_FROM {
        set.rec.borrow_mut().record(
            set.glue.bmm_rows.id,
            [cdiv(m, 128) as u32, cdiv(n, 64) as u32, 1],
            128,
            0,
            a.values(),
        );
        return Ok(());
    }
    if let Some(t) = decode_tile(n, k) {
        if x % 16 == 0
            && x_stride % 8 == 0
            && n % 8 == 0
            && out % 16 == 0
            && part % 16 == 0
        {
            let f = match t.bn * 10 + t.st {
                321 => set.glue.bmm_d32s1,
                322 => set.glue.bmm_d32s2,
                323 => set.glue.bmm_d32s3,
                642 => set.glue.bmm_d64s2,
                _ => set.glue.bmm_decode,
            };
            let shared: u32 = t.st * (16 + t.bn) * BK as u32 * 2;
            set.rec.borrow_mut().record(
                f.id,
                [
                    cdiv(m, 16) as u32,
                    cdiv(n, t.bn as usize) as u32,
                    sk as u32,
                ],
                128,
                shared,
                a.values(),
            );
            if sk > 1 {
                crate::cuda_glue::slice_sum(set, part, out, m * n, sk, wide)?;
            }
            return Ok(());
        }
    }
    set.rec.borrow_mut().record(
        set.glue.bmm_decode.id,
        [cdiv(m, 16) as u32, cdiv(n, 64) as u32, sk as u32],
        128,
        0,
        a.values(),
    );
    if sk > 1 {
        crate::cuda_glue::slice_sum(set, part, out, m * n, sk, wide)?;
    }
    Ok(())
}

/// qmm.group_sums: (m, k) bf16 rows (stride `x_stride`) -> (m, k / 64) fp32
/// sums of each 64 inputs.
///
/// Upstream: `cuda_b16.zig:108  pub fn groupSums`.
///
/// # Errors
/// None for the host slice.
pub fn group_sums(
    set: &Set<'_>,
    x: u64,
    x_stride: usize,
    xs: u64,
    m: usize,
    k: usize,
) -> Result<(), GlueError> {
    let mut a = Args::new();
    a.add64(x)
        .add64(xs)
        .add_i64(x_stride as i64)
        .add_i64((k / 64) as i64);
    set.rec.borrow_mut().record(
        set.glue.group_sums.id,
        [m as u32, cdiv(k / 64, 16) as u32, 1],
        128,
        0,
        a.values(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_b16.zig:133  test "K slices as qmm.py picks them"`.
    #[test]
    fn k_slices_as_qmm_py_picks_them() {
        assert_eq!(1, split_k(12576, 4096));
        assert_eq!(4, split_k(4096, 4096));
        assert_eq!(8, split_k(160, 4096));
        assert_eq!(1, split_k(4096, 128));
        assert_eq!(0, part_bytes(200, 4096, 4096));
    }
}
