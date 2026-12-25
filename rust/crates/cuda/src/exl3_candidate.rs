//! exl3.cu's EXL3 projections: bf16 rows rotated into fp32, then 1-16 rows a
//! launch over the trellis tiles as stored.
//!
//! Port of `zig/src/cuda/exl3_candidate.zig` (140 lines): the matrix shape,
//! codebook numbering, split plan, ABI argument sizes and shared checks. The
//! loaded `Kernels` stay with the recorded device walks.

/// Upstream: `exl3_candidate.zig:14  pub const Codebook`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Codebook {
    Inst3 = 0,
    Mcg = 1,
    Mul1 = 2,
}

/// Why a matrix does not fit exl3.cu's whole-width whole-block contract.
///
/// Upstream: `exl3_candidate.zig:27`'s `error.InvalidExl3Matrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixError {
    InvalidExl3Matrix,
}

impl std::fmt::Display for MatrixError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid EXL3 matrix shape")
    }
}

impl std::error::Error for MatrixError {}

/// One matrix on the device as stored: trellis int16 [k/16, n/16, 16 bits],
/// suh fp16 [k], svh fp16 [n].
///
/// Upstream: `exl3_candidate.zig:17  pub const Matrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub trellis: u64,
    pub suh: u64,
    pub svh: u64,
    pub k: usize,
    pub n: usize,
    pub bits: u32,
    pub codebook: Codebook,
}

impl Matrix {
    /// Whole widths 1-8 over whole 128-blocks; exl3.cu takes no half widths
    /// and no partial blocks.
    ///
    /// Upstream: `exl3_candidate.zig:27  pub fn check`.
    pub fn check(&self) -> Result<(), MatrixError> {
        if self.k == 0
            || self.n == 0
            || self.k % 128 != 0
            || self.n % 128 != 0
            || self.bits < 1
            || self.bits > 8
        {
            return Err(MatrixError::InvalidExl3Matrix);
        }
        Ok(())
    }

    /// Upstream: `exl3_candidate.zig:31  pub fn trellisBytes`.
    pub fn trellis_bytes(k: usize, n: usize, bits: u32) -> usize {
        k / 16 * (n / 16) * 32 * bits as usize
    }
}

/// Upstream: `exl3_candidate.zig:41  pub const RowsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowsArgs {
    pub rows: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub y_f32: u32,
}

/// Upstream: `exl3_candidate.zig:42  pub const MatrixArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MatrixArgs {
    pub k: u32,
    pub n: u32,
    pub bits: u32,
    pub tiles_n: u32,
    pub split: u32,
}

/// Decode rows a launch; longer decode runs go window by window.
///
/// Upstream: `exl3_candidate.zig:45  pub const window`.
pub const WINDOW: usize = 16;
/// Prompt rows a chunk: rotated to fp16 together, then 64 rows a block on
/// the tensor units.
///
/// Upstream: `exl3_candidate.zig:47  pub const prompt_chunk`.
pub const PROMPT_CHUNK: usize = 256;
/// Blocks a launch aims for: a matrix with fewer 128-column blocks splits
/// its input blocks into parts.
const TARGET_BLOCKS: usize = 96;

/// Parts of the input blocks, from the shape alone: enough for
/// ~target_blocks blocks, at least 4 input blocks a part.
///
/// Upstream: `exl3_candidate.zig:52  pub fn split`.
pub fn split(k: usize, n: usize) -> usize {
    let cols = n / 128;
    let kb = k / 128;
    if cols == 0 || cols >= TARGET_BLOCKS {
        return 1;
    }
    let want = TARGET_BLOCKS.div_ceil(cols).min(kb / 4);
    if want <= 1 {
        return 1;
    }
    let per = kb.div_ceil(want);
    kb.div_ceil(per)
}

const _: () = assert!(std::mem::size_of::<RowsArgs>() == 16);
const _: () = assert!(std::mem::size_of::<MatrixArgs>() == 20);

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exl3_candidate.zig:173: a matrix exl3.cu cannot take is
    /// refused before any launch.
    #[test]
    fn a_matrix_exl3_cu_cannot_take_is_refused_before_any_launch() {
        let base = Matrix {
            trellis: 0,
            suh: 0,
            svh: 0,
            k: 4096,
            n: 2048,
            bits: 4,
            codebook: Codebook::Mul1,
        };
        assert!(base.check().is_ok());
        let mut m = base;
        m.n = 2000;
        assert_eq!(m.check(), Err(MatrixError::InvalidExl3Matrix));
        m = base;
        m.bits = 9;
        assert_eq!(m.check(), Err(MatrixError::InvalidExl3Matrix));
    }

    /// Mirrors exl3_candidate.zig:189: the trellis size is 16 bits a 16-value
    /// word row, 32 bytes a bit.
    #[test]
    fn the_trellis_size_is_16_bits_a_16_value_word_row_32_bytes_a_bit() {
        // GLM-5.3-Flash's routed gate_proj at K=4: trellis [256, 128, 64] int16
        assert_eq!(Matrix::trellis_bytes(4096, 2048, 4), 256 * 128 * 64 * 2);
    }

    /// Mirrors exl3_candidate.zig:194: the split comes from the shape alone
    /// and leaves no part empty.
    #[test]
    fn the_split_comes_from_the_shape_alone_and_leaves_no_part_empty() {
        assert_eq!(split(4096, 2048), 6); // a routed gate_proj: 16 column blocks, 32 input blocks
        assert_eq!(split(16384, 4096), 3); // o_proj
        assert_eq!(split(1536, 16384), 1); // q_b_proj: 128 column blocks already
        assert_eq!(split(512, 384), 1);
        let mut k: usize = 128;
        while k <= 16384 {
            let mut n: usize = 128;
            while n <= 16384 {
                let p = split(k, n);
                let per = (k / 128).div_ceil(p);
                assert!(p * (n / 128) <= 2 * TARGET_BLOCKS && (p - 1) * per < k / 128);
                n += 128;
            }
            k += 128;
        }
    }
}
