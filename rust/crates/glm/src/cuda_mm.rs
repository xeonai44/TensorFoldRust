//! GLM's bf16 linears on tensor cores (`glm_mm`): host sizing and the prompt
//! launch arithmetic.
//!
//! Port of `zig/src/families/glm/cuda_mm.zig` (176 lines) over the safe
//! launch recorder: `Tiled`/`Packed`, shared memory and split-K formulas, and
//! `matmul`'s prompt branch. Weight tiling and module loads stay device-bound.

use crate::cuda_capture::{Args, Function, SharedRecorder};
use crate::cuda_glue::GlueError;

/// A linear's tiles: bf16 pairs (`glm_mm_tile16`), or `bits`-bit codes with
/// fp16 scales at `s`.
///
/// Upstream: `cuda_mm.zig:7  pub const Tiled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiled {
    pub w: u64,
    pub n: usize,
    pub k: usize,
    pub s: u64,
    pub bits: u8,
}

impl Tiled {
    #[must_use]
    pub fn bf16(w: u64, n: usize, k: usize) -> Tiled {
        Tiled {
            w,
            n,
            k,
            s: 0,
            bits: 16,
        }
    }
}

/// The widths `glm_mm` packs to, by kernel set: bf16 first.
const WIDTHS: [u8; 4] = [16, 4, 6, 8];

fn width_index(bits: u8) -> Result<usize, GlueError> {
    WIDTHS
        .iter()
        .position(|&w| w == bits)
        .ok_or(GlueError::BadBits)
}

/// Bytes a packed linear's codes take (its scales follow, 256-aligned).
///
/// Upstream: `cuda_mm.zig:16  pub fn packedBytes`.
#[must_use]
pub fn packed_bytes(n: usize, k: usize, bits: u8) -> [usize; 2] {
    let codes = (n * k * bits as usize / 8).div_ceil(256) * 256;
    [codes, n * (k / 64) * 2]
}

/// The linears packed at load: each one's tiles pointer (sorted) and its
/// bits; a linear not here is bf16.
///
/// Upstream: `cuda_mm.zig:22  pub const Packed`.
#[derive(Clone, Debug, Default)]
pub struct Packed {
    pub ptrs: Vec<u64>,
    pub bits: Vec<u8>,
}

impl Packed {
    /// The tiled weight `w` [n][k] as the matmul reads it.
    ///
    /// Upstream: `cuda_mm.zig:27  pub fn tiled`.
    #[must_use]
    pub fn tiled(&self, w: u64, n: usize, k: usize) -> Tiled {
        let mut lo = 0usize;
        let mut hi = self.ptrs.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.ptrs[mid] < w {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == self.ptrs.len() || self.ptrs[lo] != w {
            return Tiled::bf16(w, n, k);
        }
        let b = self.bits[lo];
        Tiled {
            w,
            n,
            k,
            s: w + packed_bytes(n, k, b)[0] as u64,
            bits: b,
        }
    }
}

/// glm_mm's bf16 kernels by row bucket, the K-slice reduce and the tiling.
///
/// Upstream: `cuda_mm.zig:48  pub const Kernels` (host slice: `prompt`, the
/// fixed-K switch and PDL switch; the other handles are device-only).
#[derive(Clone, Debug)]
pub struct Kernels {
    pub prompt: Function,
    pub prompt_fixed_k: bool,
    pub pdl: bool,
}

impl Kernels {
    /// The fake kernels: `prompt` = mm_ids.prompt (401).
    ///
    /// Upstream: `cuda_latent_test.zig:86  Fakes.init` (`mk.prompt = handle 401`).
    #[must_use]
    pub fn fake() -> Kernels {
        Kernels {
            prompt: Function::new(401),
            prompt_fixed_k: false,
            pdl: false,
        }
    }
}

const SPLIT_TARGET: usize = 192;

fn bucket(i: usize) -> usize {
    16usize << i
}

fn smem(bm: usize) -> u32 {
    shared_bytes(16, bm)
}

/// A block's shared memory: three stages of `bm` rows of x and a 64-column
/// tile of weights (`bits / 2` words a lane).
///
/// Upstream: `cuda_mm.zig:86  pub fn sharedBytes`.
#[must_use]
pub fn shared_bytes(bits: u8, bm: usize) -> u32 {
    let wpc: usize = if bits == 16 { 8 } else { bits as usize / 2 };
    (3 * (bm * 128 + 8 * 32 * wpc * 4 + 128)) as u32
}

/// K slices fixed by the shape: column tiles times slices reach the target,
/// each slice at least 4 groups of 64.
///
/// Upstream: `cuda_mm.zig:93  pub fn splitK`.
#[must_use]
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(64);
    let steps = k / 64;
    let mut sk = 1usize;
    while sk < 8 && tiles * sk < SPLIT_TARGET && steps % (sk * 2) == 0 && steps / (sk * 2) >= 4 {
        sk *= 2;
    }
    sk
}

/// Bytes of fp32 partials a call of `m` rows needs (0: one slice; windows
/// past 64 rows go 64 at a time).
///
/// Upstream: `cuda_mm.zig:106  pub fn partBytes`.
#[must_use]
pub fn part_bytes(m: usize, w: Tiled) -> usize {
    let sk = split_k(w.n, w.k);
    if sk > 1 {
        sk * m.min(64) * w.n * 4
    } else {
        0
    }
}

/// x [m][k] (`ldx` apart) by `w` -> out [m][n] (`wide`: fp32); `one`: prompt
/// blocks at any rows, sums per row alike.
///
/// Upstream: `cuda_mm.zig:111  pub fn matmul` (the prompt branch used by the
/// host tests; packed/decode buckets remain device-bound).
///
/// # Errors
/// [`GlueError::BadShape`] for an unaligned shape, or `BadBits`.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    k: &Kernels,
    rec: &SharedRecorder,
    x: u64,
    ldx: usize,
    w: Tiled,
    out: u64,
    part: u64,
    m: usize,
    wide: bool,
    one: bool,
) -> Result<(), GlueError> {
    if w.k % 64 != 0 || w.n % 8 != 0 || x % 16 != 0 || ldx % 8 != 0 {
        return Err(GlueError::BadShape);
    }
    let wi = width_index(w.bits)?;
    let mut done = 0usize;
    while done < m {
        // windows to 64 rows a launch with K slices; prompts in one launch of
        // 128-row blocks, one slice
        let big = if one { !k.prompt_fixed_k } else { m - done >= 128 };
        let rows = if big { m - done } else { (m - done).min(64) };
        let i: usize = if big {
            3
        } else if rows <= 16 {
            0
        } else if rows <= 32 {
            1
        } else {
            2
        };
        let bm = bucket(i);
        let sk = if big { 1 } else { split_k(w.n, w.k) };
        let elem = if wide { 4 } else { 2 };
        let o = out + (done * w.n * elem) as u64;
        let mut a = Args::new();
        a.add64(x + (done * ldx * 2) as u64)
            .add_i64(ldx as i64)
            .add64(w.w)
            .add64(w.s)
            .add64(o)
            .add64(part)
            .add_i32(i32::from(wide))
            .add_i32(rows as i32)
            .add_i32(w.n as i32)
            .add_i32(w.k as i32)
            .add_i32(sk as i32);
        let cols = w.n.div_ceil(64) as u32;
        let row_blocks = rows.div_ceil(bm) as u32;
        if big && wi == 0 {
            rec.borrow_mut().record(
                k.prompt.id,
                [row_blocks, cols, 1],
                256,
                smem(128),
                a.values(),
            );
        } else {
            // packed prompts take the 128-row bucket's blocks, one slice: the
            // device handles stay device-bound (not reached by the host tests)
            return Err(GlueError::FormatNotLoaded);
        }
        done += rows;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_mm.zig:170  test "K slices as the shapes take them"`.
    #[test]
    fn k_slices_as_the_shapes_take_them() {
        assert_eq!(1, split_k(12288, 4096));
        assert_eq!(4, split_k(4096, 2048));
    }

    /// Port-added: shared memory and partial bytes follow the upstream
    /// formulas.
    #[test]
    fn port_added_shared_memory_and_partial_bytes() {
        assert_eq!(74_112, shared_bytes(16, 128));
        assert_eq!(
            3 * (16 * 128 + 8 * 32 * 2 * 4 + 128),
            shared_bytes(4, 16)
        );
        let w = Tiled {
            w: 0,
            n: 4096,
            k: 2048,
            s: 0,
            bits: 16,
        };
        assert_eq!(4 * 64 * 4096 * 4, part_bytes(100, w));
        assert_eq!(0, part_bytes(100, Tiled::bf16(0, 12288, 4096)));
        assert_eq!([256, 2], packed_bytes(1, 64, 4));
    }
}
