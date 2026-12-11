//! CUDA TFQ5: the dense weight view and the Split-K rule.
//!
//! Port of `zig/src/cuda/tfq5.zig` (554 lines), the host half so far: the
//! `DenseWeight` record with its Col-TP slice and `pickSplitK`. The compiled
//! kernels and the MoE launches follow.

use tensorfold_core::tfq_tp::{self, Range, TpError};
use tensorfold_core::tfq5_format::{LUT_E4M3_OFFSET, LUT_FP16_OFFSET};

/// A buffer with a device address.
pub trait Address {
    fn address(&self) -> u64;
}

impl Address for crate::memory::DeviceBuffer<'_> {
    fn address(&self) -> u64 {
        self.ptr
    }
}

/// The uploaded 16 KiB PWV5 table with its two LUT pointers (tfq5.zig:30
/// UploadedTables).
pub struct UploadedTables<B> {
    pub buf: B,
}

impl<B: Address> UploadedTables<B> {
    /// The FP16 LUT's device address (tfq5.zig:33 lutFp16Ptr).
    pub fn lut_fp16_ptr(&self) -> u64 {
        self.buf.address() + LUT_FP16_OFFSET as u64
    }

    /// The E4M3 LUT's device address (tfq5.zig:37 lutE4m3Ptr).
    pub fn lut_e4m3_ptr(&self) -> u64 {
        self.buf.address() + LUT_E4M3_OFFSET as u64
    }
}

/// One dense TFQ5 tensor's device addresses (tfq5.zig:52 DenseWeight).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseWeight {
    pub words: u64,
    pub scales: u64,
    pub lut_fp16: u64,
    pub lut_e4m3: u64,
    pub su: u64,
    pub sv: u64,
    pub rowblk_rates: u64,
    pub rowblk_word_offs: u64,
    pub n: u32,
    pub k: u32,
    pub rate_x2: u8,
}

impl DenseWeight {
    /// Whether the tensor carries per-row-block mixed rates
    /// (tfq5.zig:65 isMixed).
    pub fn is_mixed(&self) -> bool {
        self.rate_x2 == 0 && self.rowblk_rates != 0 && self.rowblk_word_offs != 0
    }

    /// A zero-copy Col-TP view of output rows `[from, from + count)`
    /// (128-aligned; uniform and mixed) (tfq5.zig:70 sliceRows).
    ///
    /// # Errors
    /// The slice's or the matrix geometry's refusal.
    pub fn slice_rows(&self, from: u32, count: u32) -> Result<DenseWeight, TpError> {
        if self.is_mixed() {
            let rr = tfq_tp::validate_aligned_slice(self.n, from, count)?;
            if self.k == 0 || self.k % 128 != 0 {
                return Err(TpError::InvalidMatrixGeometry);
            }
            let br0 = u64::from(rr.block_start());
            let nbc = u64::from(self.k >> 7);
            return Ok(DenseWeight {
                words: self.words,
                scales: self.scales + br0 * nbc * 2,
                lut_fp16: self.lut_fp16,
                lut_e4m3: self.lut_e4m3,
                su: self.su,
                sv: if self.sv != 0 {
                    self.sv + u64::from(rr.start) * 2
                } else {
                    0
                },
                rowblk_rates: self.rowblk_rates + br0,
                rowblk_word_offs: self.rowblk_word_offs + br0 * 8,
                n: rr.count,
                k: self.k,
                rate_x2: 0,
            });
        }
        let span = tfq_tp::col_span_tfq5(
            self.n,
            self.k,
            u32::from(self.rate_x2),
            Range { start: from, count },
        )?;
        Ok(DenseWeight {
            words: self.words + span.word_off as u64 * 4,
            scales: self.scales + span.sc_off as u64 * 2,
            lut_fp16: self.lut_fp16,
            lut_e4m3: self.lut_e4m3,
            su: self.su,
            sv: if self.sv != 0 {
                self.sv + u64::from(span.sv_off) * 2
            } else {
                0
            },
            rowblk_rates: self.rowblk_rates,
            rowblk_word_offs: self.rowblk_word_offs,
            n: span.r,
            k: span.c,
            rate_x2: self.rate_x2,
        })
    }
}

/// The Split-K factor in `1..=8` that saturates the SMs for small
/// output-block counts while bounding partials (tfq5.zig:108 pickSplitK).
pub fn pick_split_k(n: u32, k: u32, rows: usize) -> u32 {
    if rows == 0 || rows > 4 || n < 128 || k < 256 {
        return 1;
    }
    let nbr = n >> 7;
    let nbc = k >> 7;
    let target_blocks: u32 = 128;
    let active = nbr * rows as u32;
    if active >= target_blocks {
        return 1;
    }
    let want = target_blocks.div_ceil(active);
    want.min(8).min(nbc).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's own walk (tfq5.zig:509): the Col-TP offsets for a uniform
    /// and a mixed tensor, the alignment refusal, and the Split-K table.
    #[test]
    fn dense_slices_offset_col_tp_and_the_split_k_heuristic() {
        let w = DenseWeight {
            words: 0x100000,
            scales: 0x200000,
            lut_fp16: 0x300040,
            lut_e4m3: 0x301040,
            su: 0x400000,
            sv: 0x500000,
            n: 512,
            k: 256,
            rate_x2: 6,
            ..DenseWeight::default()
        };
        let s = w.slice_rows(256, 256).unwrap();
        let blk_words: u64 = 256 * 6;
        assert_eq!(s.words, 0x100000 + 2 * 2 * blk_words * 4);
        assert_eq!(s.scales, 0x200000 + 2 * 2 * 2);
        assert_eq!(s.su, 0x400000);
        assert_eq!(s.sv, 0x500000 + 256 * 2);
        assert_eq!(s.n, 256);
        assert_eq!(w.slice_rows(64, 128), Err(TpError::UnalignedTpShard));

        let wm = DenseWeight {
            words: 0x100000,
            scales: 0x200000,
            lut_fp16: 0x300040,
            lut_e4m3: 0x301040,
            su: 0x400000,
            sv: 0x500000,
            rowblk_rates: 0x600000,
            rowblk_word_offs: 0x601000,
            n: 512,
            k: 256,
            rate_x2: 0,
        };
        let sm = wm.slice_rows(256, 256).unwrap();
        assert!(sm.is_mixed());
        assert_eq!(sm.words, 0x100000);
        assert_eq!(sm.scales, 0x200000 + 2 * 2 * 2);
        assert_eq!(sm.sv, 0x500000 + 256 * 2);
        assert_eq!(sm.rowblk_rates, 0x600000 + 2);
        assert_eq!(sm.rowblk_word_offs, 0x601000 + 2 * 8);
        assert_eq!(sm.n, 256);
        assert_eq!(pick_split_k(4096, 14336, 1), 4);
        assert_eq!(pick_split_k(14336, 4096, 8), 1);
        // no rows means no work, not a divide by zero
        assert_eq!(pick_split_k(4096, 14336, 0), 1);
    }

    /// The table's LUT pointers are the buffer plus the wire offsets
    /// (tfq5.zig:30).
    #[test]
    fn the_uploaded_tables_point_at_both_luts() {
        struct Fake(u64);
        impl Address for Fake {
            fn address(&self) -> u64 {
                self.0
            }
        }
        let t = UploadedTables { buf: Fake(0x1000) };
        assert_eq!(t.lut_fp16_ptr(), 0x1000 + 64);
        assert_eq!(t.lut_e4m3_ptr(), 0x1000 + 64 + 4096);
    }
}
