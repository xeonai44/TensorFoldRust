//! CUDA TFQ5: the dense weight view and the Split-K rule.
//!
//! Port of `zig/src/cuda/tfq5.zig` (554 lines), the host half so far: the
//! `DenseWeight` record with its Col-TP slice and `pickSplitK`. The compiled
//! kernels and the MoE launches follow.

use tensorfold_core::tfq_tp::{self, Range, TpError};
use tensorfold_core::tfq5_format::{self, Error, LUT_E4M3_OFFSET, LUT_FP16_OFFSET};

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

/// The dense launch's constant buffer (tfq5.zig:6 Params).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Params {
    pub m: u32,
    pub n: u32,
    pub c: u32,
    pub ldx: u32,
    pub ldo: u32,
    pub rate_x2: u32,
    pub split_k: u32,
    pub flags: u32,
}

/// A dispatch's grid and threadgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub grid: (u64, u64, u64),
    pub group: (u64, u64, u64),
}

/// Why a launch plan fails: the format's refusal or no reserved scratch.
#[derive(Debug, PartialEq, Eq)]
pub enum PlanError {
    Tfq5(Error),
    Tfq5ScratchNotReserved,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Tfq5(e) => e.fmt(f),
            PlanError::Tfq5ScratchNotReserved => f.write_str("Tfq5ScratchNotReserved"),
        }
    }
}

impl std::error::Error for PlanError {}

impl From<Error> for PlanError {
    fn from(e: Error) -> Self {
        PlanError::Tfq5(e)
    }
}

/// The rate's pipeline index (tfq5.zig:119 rateIndex).
///
/// # Errors
/// [`Error::InvalidTfq5Rate`] outside 3..=10.
pub fn rate_index(rate_x2: u8) -> Result<usize, Error> {
    if !tfq5_format::valid_rate_x2(u32::from(rate_x2)) {
        return Err(Error::InvalidTfq5Rate);
    }
    Ok(usize::from(rate_x2) - 3)
}

/// The Split-K decode plan: the geometry gate, the factor, the partials need
/// and both dispatches (tfq5.zig:221-271 matvecDecode's host prelude).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub mixed: bool,
    pub rate_index: Option<usize>,
    pub split_k: u32,
    /// The `rows * n * split_k` floats a reduce needs; zero without a split.
    pub partials_floats: usize,
    pub main: Dispatch,
    pub reduce: Option<Dispatch>,
}

impl DecodePlan {
    /// Plan a decode over the reserved `partials_floats`.
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Geometry`] for an empty or unaligned tensor, the
    /// rate's refusal, an overflow, or
    /// [`PlanError::Tfq5ScratchNotReserved`] when the partials do not fit.
    pub fn new(
        w: &DenseWeight,
        rows: usize,
        ldx: usize,
        ldo: usize,
        split_k_req: u32,
        partials_floats: usize,
    ) -> Result<DecodePlan, PlanError> {
        let mixed = w.is_mixed();
        let idx = if mixed {
            None
        } else {
            Some(rate_index(w.rate_x2)?)
        };
        if rows == 0
            || w.n == 0
            || w.k == 0
            || w.n % 128 != 0
            || w.k % 128 != 0
            || ldx < w.k as usize
            || ldo < w.n as usize
        {
            return Err(Error::InvalidTfq5Geometry.into());
        }
        let nbc = w.k >> 7;
        let split_k = if split_k_req == 0 {
            pick_split_k(w.n, w.k, rows)
        } else {
            split_k_req.min(nbc)
        };
        let partials = if split_k > 1 {
            let need = rows
                .checked_mul(w.n as usize)
                .and_then(|v| v.checked_mul(split_k as usize))
                .ok_or(Error::Tfq5Overflow)?;
            if need > partials_floats {
                return Err(PlanError::Tfq5ScratchNotReserved);
            }
            need
        } else {
            0
        };
        Ok(DecodePlan {
            mixed,
            rate_index: idx,
            split_k,
            partials_floats: partials,
            main: Dispatch {
                grid: (u64::from(w.n >> 7), u64::from(split_k), rows as u64),
                group: (256, 1, 1),
            },
            reduce: (split_k > 1).then(|| Dispatch {
                grid: (u64::from(w.n >> 7), rows as u64, 1),
                group: (32, 1, 1),
            }),
        })
    }
}

/// One prefill chunk's rows and offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunk {
    pub done: usize,
    pub take: usize,
    pub x_off: u64,
    pub y_off: u64,
}

/// The prefill GEMM plan: the geometry gate, the staging capacity, the
/// element sizes, and each chunk's two dispatches (tfq5.zig:346-394
/// gemmPrefill's host prelude).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    pub mixed: bool,
    pub rate_index: Option<usize>,
    pub cap_rows: usize,
    pub in_elem: usize,
    pub out_elem: usize,
    pub nbc: u32,
    pub chunks: Vec<PrefillChunk>,
    /// The FWHT then the prefill dispatch, in launch order per chunk.
    pub launches: Vec<Dispatch>,
}

impl PrefillPlan {
    /// Plan the BM=64 prefill over the reserved `xrot_elems`.
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Geometry`] for an empty or unaligned tensor, the
    /// rate's refusal, an overflow, or
    /// [`PlanError::Tfq5ScratchNotReserved`] with no staging row.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        w: &DenseWeight,
        rows: usize,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        in_f32: bool,
        out_f32: bool,
        xrot_elems: usize,
    ) -> Result<PrefillPlan, PlanError> {
        let mixed = w.is_mixed();
        let idx = if mixed {
            None
        } else {
            Some(rate_index(w.rate_x2)?)
        };
        if rows == 0
            || w.n == 0
            || w.k == 0
            || w.n % 128 != 0
            || w.k % 128 != 0
            || ldx < w.k as usize
            || ldo < w.n as usize
        {
            return Err(Error::InvalidTfq5Geometry.into());
        }
        let cap_rows = 512.min(xrot_elems / w.k as usize);
        if cap_rows == 0 {
            return Err(PlanError::Tfq5ScratchNotReserved);
        }
        let in_elem = if in_f32 { 4 } else { 2 };
        let out_elem = if out_f32 { 4 } else { 2 };
        let nbc = w.k >> 7;
        let mut chunks = Vec::new();
        let mut launches = Vec::new();
        let mut done = 0usize;
        while done < rows {
            let take = (rows - done).min(cap_rows);
            let x_off = done
                .checked_mul(ldx)
                .and_then(|v| v.checked_mul(in_elem))
                .and_then(|v| x.checked_add(v as u64))
                .ok_or(Error::Tfq5Overflow)?;
            let y_off = done
                .checked_mul(ldo)
                .and_then(|v| v.checked_mul(out_elem))
                .and_then(|v| out.checked_add(v as u64))
                .ok_or(Error::Tfq5Overflow)?;
            chunks.push(PrefillChunk {
                done,
                take,
                x_off,
                y_off,
            });
            launches.push(Dispatch {
                grid: (u64::from(nbc), take as u64, 1),
                group: (32, 1, 1),
            });
            launches.push(Dispatch {
                grid: (u64::from(w.n >> 7), take.div_ceil(64) as u64, 1),
                group: (256, 1, 1),
            });
            done += take;
        }
        Ok(PrefillPlan {
            mixed,
            rate_index: idx,
            cap_rows,
            in_elem,
            out_elem,
            nbc,
            chunks,
            launches,
        })
    }
}

/// Which dense path `rows` takes: the Split-K decode up to eight rows, the
/// BM=64 prefill above (tfq5.zig:460 dense).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensePath {
    Decode,
    Prefill,
}

pub fn dense_path(rows: usize) -> DensePath {
    if rows <= 8 {
        DensePath::Decode
    } else {
        DensePath::Prefill
    }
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

    /// The dense plans carry the geometry, the Split-K factor, the partials
    /// need and both dispatch shapes (tfq5.zig:221,346).
    #[test]
    fn the_dense_plans_size_the_launches() {
        assert_eq!(std::mem::size_of::<Params>(), 32);
        assert_eq!(rate_index(3), Ok(0));
        assert_eq!(rate_index(10), Ok(7));
        assert_eq!(rate_index(2), Err(Error::InvalidTfq5Rate));
        assert_eq!(rate_index(11), Err(Error::InvalidTfq5Rate));
        assert_eq!(dense_path(8), DensePath::Decode);
        assert_eq!(dense_path(9), DensePath::Prefill);

        let w = DenseWeight {
            n: 512,
            k: 256,
            rate_x2: 6,
            ..DenseWeight::default()
        };
        let plan = DecodePlan::new(&w, 2, 256, 512, 0, 2048).unwrap();
        assert!(!plan.mixed);
        assert_eq!(plan.rate_index, Some(3));
        assert_eq!(plan.split_k, 2);
        assert_eq!(plan.partials_floats, 2 * 512 * 2);
        assert_eq!(plan.main.grid, (4, 2, 2));
        assert_eq!(plan.main.group, (256, 1, 1));
        assert_eq!(plan.reduce.unwrap().grid, (4, 2, 1));
        assert_eq!(
            DecodePlan::new(&w, 2, 256, 512, 0, 2047),
            Err(PlanError::Tfq5ScratchNotReserved)
        );
        assert_eq!(
            DecodePlan::new(&w, 0, 256, 512, 0, 0),
            Err(PlanError::Tfq5(Error::InvalidTfq5Geometry))
        );
        // a requested split past the column blocks clamps
        assert_eq!(
            DecodePlan::new(&w, 1, 256, 512, 8, 1024).unwrap().split_k,
            2
        );

        let pf =
            PrefillPlan::new(&w, 600, 0x1000, 256, 0x2000, 512, false, false, 512 * 256).unwrap();
        assert_eq!(pf.cap_rows, 512);
        assert_eq!((pf.in_elem, pf.out_elem, pf.nbc), (2, 2, 2));
        let takes: Vec<usize> = pf.chunks.iter().map(|c| c.take).collect();
        assert_eq!(takes, [512, 88]);
        assert_eq!(pf.chunks[0].x_off, 0x1000);
        assert_eq!(pf.chunks[1].x_off, 0x1000 + 512 * 256 * 2);
        assert_eq!(pf.chunks[1].y_off, 0x2000 + 512 * 512 * 2);
        assert_eq!(
            pf.launches[0],
            Dispatch {
                grid: (2, 512, 1),
                group: (32, 1, 1)
            }
        );
        assert_eq!(
            pf.launches[1],
            Dispatch {
                grid: (4, 8, 1),
                group: (256, 1, 1)
            }
        );
        assert_eq!(
            pf.launches[2],
            Dispatch {
                grid: (2, 88, 1),
                group: (32, 1, 1)
            }
        );
        assert_eq!(
            pf.launches[3],
            Dispatch {
                grid: (4, 2, 1),
                group: (256, 1, 1)
            }
        );
        assert_eq!(
            PrefillPlan::new(&w, 1, 0, 256, 0, 512, false, false, 255),
            Err(PlanError::Tfq5ScratchNotReserved)
        );
    }
}
