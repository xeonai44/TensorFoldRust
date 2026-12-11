//! CUDA TFQ5: the dense weight view and the Split-K rule.
//!
//! Port of `zig/src/cuda/tfq5.zig` (554 lines), the host half so far: the
//! `DenseWeight` record with its Col-TP slice and `pickSplitK`. The compiled
//! kernels and the MoE launches follow.

use crate::driver::Driver;
use crate::tfq5_moe::MoeLayer;
use crate::memory::DeviceBuffer;
use crate::module::{Function, Module};
use std::path::Path;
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
    Driver(String),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Tfq5(e) => e.fmt(f),
            PlanError::Tfq5ScratchNotReserved => f.write_str("Tfq5ScratchNotReserved"),
            PlanError::Driver(e) => f.write_str(e),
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

/// The decode kernel names by rate index (tfq5.zig:124).
const DECODE_NAMES: [&str; 8] = [
    "tf_tfq5_decode_r3",
    "tf_tfq5_decode_r4",
    "tf_tfq5_decode_r5",
    "tf_tfq5_decode_r6",
    "tf_tfq5_decode_r7",
    "tf_tfq5_decode_r8",
    "tf_tfq5_decode_r9",
    "tf_tfq5_decode_r10",
];

/// (tfq5.zig:128).
const PREFILL_F16_NAMES: [&str; 8] = [
    "tf_tfq5_prefill_f16_r3",
    "tf_tfq5_prefill_f16_r4",
    "tf_tfq5_prefill_f16_r5",
    "tf_tfq5_prefill_f16_r6",
    "tf_tfq5_prefill_f16_r7",
    "tf_tfq5_prefill_f16_r8",
    "tf_tfq5_prefill_f16_r9",
    "tf_tfq5_prefill_f16_r10",
];

/// (tfq5.zig:132).
const PREFILL_FP8_NAMES: [&str; 8] = [
    "tf_tfq5_prefill_fp8_r3",
    "tf_tfq5_prefill_fp8_r4",
    "tf_tfq5_prefill_fp8_r5",
    "tf_tfq5_prefill_fp8_r6",
    "tf_tfq5_prefill_fp8_r7",
    "tf_tfq5_prefill_fp8_r8",
    "tf_tfq5_prefill_fp8_r9",
    "tf_tfq5_prefill_fp8_r10",
];

/// Why the TFQ5 kernels do not load: a build without them, a driver
/// failure, or an unrepresentable reservation.
#[derive(Debug)]
pub enum KernelsError {
    BuiltWithoutKernels,
    Driver(crate::driver::Error),
    Overflow,
}

impl std::fmt::Display for KernelsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelsError::BuiltWithoutKernels => f.write_str("BuiltWithoutKernels"),
            KernelsError::Driver(e) => e.fmt(f),
            KernelsError::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for KernelsError {}

impl From<crate::driver::Error> for KernelsError {
    fn from(e: crate::driver::Error) -> Self {
        KernelsError::Driver(e)
    }
}

/// The compiled TFQ5 module, its functions and the reserved rotation,
/// partials and activation scratch (tfq5.zig:138 Kernels). Its `unload` is
/// its drop.
/// The decode launch's arguments in kernel order (tfq5.zig:248-263).
#[allow(clippy::too_many_arguments)]
pub fn decode_args(
    w: &DenseWeight,
    x: u64,
    out: u64,
    parts_ptr: u64,
    ldx: u32,
    ldo: u32,
    split_k: u32,
    in_f32: bool,
    out_f32: bool,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(w.words);
    a.add(w.scales);
    a.add(w.lut_fp16);
    a.add(w.su);
    a.add(w.sv);
    a.add(x);
    a.add(out);
    a.add(parts_ptr);
    a.add(w.n);
    a.add(w.k);
    a.add(ldx);
    a.add(ldo);
    a.add(split_k);
    a.add(u32::from(in_f32));
    a.add(u32::from(out_f32));
    a
}

/// The mixed decode launch's arguments: the dense ones then the row-block
/// tables (tfq5.zig:300-317).
#[allow(clippy::too_many_arguments)]
pub fn decode_mixed_args(
    w: &DenseWeight,
    x: u64,
    out: u64,
    parts_ptr: u64,
    ldx: u32,
    ldo: u32,
    split_k: u32,
    in_f32: bool,
    out_f32: bool,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(w.words);
    a.add(w.scales);
    a.add(w.lut_fp16);
    a.add(w.su);
    a.add(w.sv);
    a.add(x);
    a.add(out);
    a.add(parts_ptr);
    a.add(w.rowblk_rates);
    a.add(w.rowblk_word_offs);
    a.add(w.n);
    a.add(w.k);
    a.add(ldx);
    a.add(ldo);
    a.add(split_k);
    a.add(u32::from(in_f32));
    a.add(u32::from(out_f32));
    a
}

/// The Split-K reduction's arguments (tfq5.zig:329-336).
pub fn reduce_args(
    parts_ptr: u64,
    sv: u64,
    out: u64,
    n: u32,
    ldo: u32,
    split_k: u32,
    out_f32: bool,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(parts_ptr);
    a.add(sv);
    a.add(out);
    a.add(n);
    a.add(ldo);
    a.add(split_k);
    a.add(u32::from(out_f32));
    a
}

/// The prefill FWHT's arguments (tfq5.zig:448-456).
pub fn fwht_args(
    x_off: u64,
    su: u64,
    xrot: u64,
    c: u32,
    ldx: u32,
    in_f32: bool,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(x_off);
    a.add(su);
    a.add(xrot);
    a.add(c);
    a.add(ldx);
    a.add(u32::from(in_f32));
    a
}

/// The prefill GEMM's arguments (tfq5.zig:377-390).
pub fn prefill_args(
    w: &DenseWeight,
    xrot: u64,
    y_off: u64,
    take: u32,
    ldo: u32,
    out_f32: bool,
    fp8: bool,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(w.words);
    a.add(w.scales);
    a.add(w.lut_fp16);
    if fp8 {
        a.add(w.lut_e4m3);
    }
    a.add(w.sv);
    a.add(xrot);
    a.add(y_off);
    a.add(take);
    a.add(w.n);
    a.add(w.k);
    a.add(ldo);
    a.add(u32::from(out_f32));
    a
}

#[expect(dead_code, reason = "the decode and prefill launches bind these next")]
pub struct Kernels<'d> {
    pub d: &'d Driver,
    module: Module<'d>,
    fwht_x: Function<'d>,
    reduce_sv: Function<'d>,
    decode: Vec<Function<'d>>,
    prefill_f16: Vec<Function<'d>>,
    prefill_fp8: Vec<Function<'d>>,
    decode_mixed: Function<'d>,
    prefill_f16_mixed: Function<'d>,
    prefill_fp8_mixed: Function<'d>,
    moe_gu: Function<'d>,
    moe_down: Function<'d>,
    moe_own_picks: Function<'d>,
    pub xrot: Option<DeviceBuffer<'d>>,
    pub xrot_elems: usize,
    pub partials: Option<DeviceBuffer<'d>>,
    pub partials_floats: usize,
    pub moe_act: Option<DeviceBuffer<'d>>,
    pub moe_act_floats: usize,
}

impl<'d> Kernels<'d> {
    /// The TFQ5 module and every function (tfq5.zig:159 load).
    ///
    /// # Errors
    /// [`KernelsError::BuiltWithoutKernels`] in a host-only build, or the
    /// driver's load/symbol refusal.
    pub fn load(d: &'d Driver) -> Result<Kernels<'d>, KernelsError> {
        if !crate::kernels::available {
            return Err(KernelsError::BuiltWithoutKernels);
        }
        let module = Module::load(d, &crate::kernels::tfq5.bytes).map_err(KernelsError::Driver)?;
        let mut decode = Vec::with_capacity(8);
        let mut prefill_f16 = Vec::with_capacity(8);
        let mut prefill_fp8 = Vec::with_capacity(8);
        for i in 0..8 {
            decode.push(module.function(DECODE_NAMES[i])?);
            prefill_f16.push(module.function(PREFILL_F16_NAMES[i])?);
            prefill_fp8.push(module.function(PREFILL_FP8_NAMES[i])?);
        }
        let fwht_x = module.function("tf_tfq5_fwht_x")?;
        let reduce_sv = module.function("tf_tfq5_reduce_sv")?;
        let decode_mixed = module.function("tf_tfq5_decode_mixed")?;
        let prefill_f16_mixed = module.function("tf_tfq5_prefill_f16_mixed")?;
        let prefill_fp8_mixed = module.function("tf_tfq5_prefill_fp8_mixed")?;
        let moe_gu = module.function("tf_tfq5_moe_gu_swiglu")?;
        let moe_down = module.function("tf_tfq5_moe_down")?;
        let moe_own_picks = module.function("tf_tfq5_moe_own_picks")?;
        Ok(Kernels {
            d,
            module,
            fwht_x,
            reduce_sv,
            decode,
            prefill_f16,
            prefill_fp8,
            decode_mixed,
            prefill_f16_mixed,
            prefill_fp8_mixed,
            moe_gu,
            moe_down,
            moe_own_picks,
            xrot: None,
            xrot_elems: 0,
            partials: None,
            partials_floats: 0,
            moe_act: None,
            moe_act_floats: 0,
        })
    }

    /// Grow the rotation and partials reservations (tfq5.zig:188 reserve).
    ///
    /// # Errors
    /// An overflow or the driver's allocation refusal.
    pub fn reserve(
        &mut self,
        max_xrot_elems: usize,
        max_partials_floats: usize,
    ) -> Result<(), KernelsError> {
        if max_xrot_elems > self.xrot_elems {
            let bytes = max_xrot_elems
                .checked_mul(2)
                .ok_or(KernelsError::Overflow)?;
            self.xrot = Some(DeviceBuffer::alloc(self.d, bytes)?);
            self.xrot_elems = max_xrot_elems;
        }
        if max_partials_floats > self.partials_floats {
            let bytes = max_partials_floats
                .checked_mul(4)
                .ok_or(KernelsError::Overflow)?;
            self.partials = Some(DeviceBuffer::alloc(self.d, bytes)?);
            self.partials_floats = max_partials_floats;
        }
        Ok(())
    }

    /// Grow the MoE activation reservation (tfq5.zig:203 reserveMoe).
    ///
    /// # Errors
    /// An overflow or the driver's allocation refusal.
    pub fn reserve_moe(&mut self, max_act_floats: usize) -> Result<(), KernelsError> {
        if max_act_floats > self.moe_act_floats {
            let bytes = max_act_floats
                .checked_mul(4)
                .ok_or(KernelsError::Overflow)?;
            self.moe_act = Some(DeviceBuffer::alloc(self.d, bytes)?);
            self.moe_act_floats = max_act_floats;
        }
        Ok(())
    }
}

/// Why a table upload fails: the file's, the table's, or the driver's.
#[derive(Debug)]
pub enum UploadError {
    Io(std::io::Error),
    Tfq5(Error),
    Driver(crate::driver::Error),
}

impl std::fmt::Display for UploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UploadError::Io(e) => e.fmt(f),
            UploadError::Tfq5(e) => e.fmt(f),
            UploadError::Driver(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for UploadError {}

impl From<std::io::Error> for UploadError {
    fn from(e: std::io::Error) -> Self {
        UploadError::Io(e)
    }
}

impl From<Error> for UploadError {
    fn from(e: Error) -> Self {
        UploadError::Tfq5(e)
    }
}

impl From<crate::driver::Error> for UploadError {
    fn from(e: crate::driver::Error) -> Self {
        UploadError::Driver(e)
    }
}

/// The validated `dir/pw_v5_tables.bin` bytes (tfq5.zig:488 uploadTables'
/// read half).
///
/// # Errors
/// The file's or the table's refusal.
pub fn tables_bytes(dir: &Path) -> Result<Vec<u8>, UploadError> {
    let bytes = std::fs::read(dir.join("pw_v5_tables.bin"))?;
    tfq5_format::validate_pwv5_tables(&bytes)?;
    Ok(bytes)
}

/// The canonical table in device memory (tfq5.zig:482
/// uploadCanonicalTables).
///
/// # Errors
/// The driver's allocation refusal.
pub fn upload_canonical_tables<'d>(
    d: &'d Driver,
) -> Result<UploadedTables<DeviceBuffer<'d>>, UploadError> {
    let pw = tfq5_format::build_canonical_pwv5();
    Ok(UploadedTables {
        buf: DeviceBuffer::from_host(d, &pw)?,
    })
}

/// The validated tables file in device memory (tfq5.zig:488 uploadTables).
///
/// # Errors
/// The file's, the table's, or the driver's refusal.
pub fn upload_tables<'d>(
    d: &'d Driver,
    dir: &Path,
) -> Result<UploadedTables<DeviceBuffer<'d>>, UploadError> {
    let bytes = tables_bytes(dir)?;
    Ok(UploadedTables {
        buf: DeviceBuffer::from_host(d, &bytes)?,
    })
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

    /// A host-only build has no TFQ5 module, so the load refuses by name
    /// before touching the driver (the stub), and the tables file validates
    /// before any upload (tfq5.zig:159,488).
    #[test]
    fn the_kernels_refuse_without_images_and_the_tables_validate() {
        let d = crate::driver::stub::stub();
        assert!(matches!(
            Kernels::load(d),
            Err(KernelsError::BuiltWithoutKernels)
        ));

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-tfq5-tables-{}-{now}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("pw_v5_tables.bin"),
            tfq5_format::build_canonical_pwv5(),
        )
        .unwrap();
        let bytes = tables_bytes(&dir).unwrap();
        assert_eq!(bytes.len(), tfq5_format::ALIGN_16K);
        let mut bad = bytes;
        bad[0] ^= 1;
        std::fs::write(dir.join("pw_v5_tables.bin"), &bad).unwrap();
        assert!(matches!(tables_bytes(&dir), Err(UploadError::Tfq5(_))));
        std::fs::write(dir.join("pw_v5_tables.bin"), b"short").unwrap();
        assert!(matches!(tables_bytes(&dir), Err(UploadError::Tfq5(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The launch arguments pack in kernel order: the dense decode's fifteen
    /// words, the mixed table pair, the reduction's seven, the FWHT's six and
    /// the prefill GEMM's twelve with the fp8 LUT only for fp8
    /// (tfq5.zig:248,300,329,377,448).
    #[test]
    fn the_launch_arguments_pack_in_kernel_order() {
        let w = DenseWeight {
            words: 0x10,
            scales: 0x20,
            lut_fp16: 0x30,
            lut_e4m3: 0x40,
            su: 0x50,
            sv: 0x60,
            rowblk_rates: 0x70,
            rowblk_word_offs: 0x80,
            n: 128,
            k: 256,
            rate_x2: 6,
        };
        let a = decode_args(&w, 0x100, 0x200, 0x300, 256, 128, 2, true, false);
        let got: Vec<Option<u64>> = (0..15).map(|i| a.integer(i)).collect();
        assert_eq!(
            got,
            vec![
                Some(0x10),
                Some(0x20),
                Some(0x30),
                Some(0x50),
                Some(0x60),
                Some(0x100),
                Some(0x200),
                Some(0x300),
                Some(128),
                Some(256),
                Some(256),
                Some(128),
                Some(2),
                Some(1),
                Some(0),
            ]
        );
        let m = decode_mixed_args(&w, 0, 0, 0, 0, 0, 0, false, false);
        assert_eq!((m.integer(8), m.integer(9)), (Some(0x70), Some(0x80)));
        assert_eq!(m.integer(16), Some(0));
        let r = reduce_args(1, 2, 3, 4, 5, 6, true);
        let got: Vec<Option<u64>> = (0..7).map(|i| r.integer(i)).collect();
        assert_eq!(
            got,
            vec![
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(1)
            ]
        );
        let f = fwht_args(1, 2, 3, 4, 5, true);
        assert_eq!((f.integer(0), f.integer(5)), (Some(1), Some(1)));
        let p = prefill_args(&w, 0x100, 0x200, 4, 8, true, false);
        assert_eq!(
            (p.integer(3), p.integer(4), p.integer(5), p.integer(6)),
            (Some(0x60), Some(0x100), Some(0x200), Some(4))
        );
        let p8 = prefill_args(&w, 0x100, 0x200, 4, 8, true, true);
        assert_eq!((p8.integer(3), p8.integer(4)), (Some(0x40), Some(0x60)));
    }
}

/// The GU launch's arguments in kernel order (tfq5.zig:358-377).
#[allow(clippy::too_many_arguments)]
pub fn moe_gu_args(
    l: &MoeLayer,
    x: u64,
    picks: u64,
    act_scratch: u64,
    top_k: u32,
    pick_stride: u32,
    x_stride: u32,
    act_mode: u32,
    param0: f32,
    param1: f32,
    flags: u32,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(l.words);
    a.add(l.scales);
    a.add(l.su_sv);
    a.add(l.metas);
    a.add(l.lut_fp16);
    a.add(x);
    a.add(picks);
    a.add(act_scratch);
    a.add(l.dims);
    a.add(l.inter);
    a.add(l.experts);
    a.add(top_k);
    a.add(pick_stride);
    a.add(x_stride);
    a.add(act_mode);
    a.add(param0);
    a.add(param1);
    a.add(flags);
    a
}

/// The down launch's arguments in kernel order (tfq5.zig:380-397).
#[allow(clippy::too_many_arguments)]
pub fn moe_down_args(
    l: &MoeLayer,
    act_scratch: u64,
    picks: u64,
    ey: u64,
    top_k: u32,
    pick_stride: u32,
    out_slot_stride: u32,
    flags: u32,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(l.words);
    a.add(l.scales);
    a.add(l.su_sv);
    a.add(l.metas);
    a.add(l.lut_fp16);
    a.add(act_scratch);
    a.add(picks);
    a.add(ey);
    a.add(l.dims);
    a.add(l.inter);
    a.add(l.experts);
    a.add(top_k);
    a.add(pick_stride);
    a.add(out_slot_stride);
    a.add(flags);
    a
}

    #[test]
    fn the_moe_launch_arguments_pack_in_kernel_order() {
        let l = MoeLayer { words: 1, scales: 2, su_sv: 3, metas: 4, lut_fp16: 5, dims: 6, inter: 7, experts: 8, first_expert: 0, total_experts: 8 };
        let a = moe_gu_args(&l, 9, 10, 11, 12, 13, 14, 15, 1.5, 2.5, 16);
        assert_eq!(a.integer(0), Some(1));
        assert_eq!(a.integer(4), Some(5));
        assert_eq!(a.integer(5), Some(9));
        assert_eq!(a.integer(7), Some(11));
        assert_eq!(a.integer(8), Some(6));
        assert_eq!(a.integer(10), Some(8));
        assert_eq!(a.integer(13), Some(14));
        assert_eq!(a.integer(14), Some(15));
        assert_eq!(a.integer(15), Some(1.5f32.to_bits() as u64));
        assert_eq!(a.integer(17), Some(16));
        let d = moe_down_args(&l, 9, 10, 17, 12, 13, 18, 16);
        assert_eq!(d.integer(5), Some(9));
        assert_eq!(d.integer(7), Some(17));
        assert_eq!(d.integer(8), Some(6));
        assert_eq!(d.integer(12), Some(13));
        assert_eq!(d.integer(13), Some(18));
        assert_eq!(d.integer(14), Some(16));
    }

impl<'d> Kernels<'d> {
    /// The dense Split-K decode launch (tfq5.zig:221 matvecDecode).
    ///
    /// # Errors
    /// The plan's refusal, a missing partials buffer, or the launch's.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_decode(
        &self,
        stream: &crate::stream::Stream<'d>,
        w: &DenseWeight,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        rows: usize,
        split_k_req: u32,
        in_f32: bool,
        out_f32: bool,
    ) -> Result<(), PlanError> {
        let plan = DecodePlan::new(w, rows, ldx, ldo, split_k_req, self.partials_floats)?;
        let parts_ptr = if plan.split_k > 1 {
            self.partials
                .as_ref()
                .ok_or(PlanError::Tfq5ScratchNotReserved)?
                .ptr
        } else {
            0
        };
        let mut a = if plan.mixed {
            decode_mixed_args(
                w, x, out, parts_ptr, ldx as u32, ldo as u32, plan.split_k, in_f32, out_f32,
            )
        } else {
            decode_args(
                w, x, out, parts_ptr, ldx as u32, ldo as u32, plan.split_k, in_f32, out_f32,
            )
        };
        let cfg = crate::launch::Config {
            grid: crate::abi::Dim3 {
                x: plan.main.grid.0 as u32,
                y: plan.main.grid.1 as u32,
                z: plan.main.grid.2 as u32,
            },
            block: crate::abi::Dim3 {
                x: plan.main.group.0 as u32,
                y: 1,
                z: 1,
            },
            shared: 0,
            cluster: None,
            cluster_spread: false,
            pdl: false,
            cooperative: false,
        };
        let f = match plan.rate_index {
            Some(i) => &self.decode[i],
            None => &self.decode_mixed,
        };
        crate::launch::launch(f, cfg, stream, &mut a)
            .map_err(|e| PlanError::Driver(e.to_string()))?;
        if let Some(reduce) = plan.reduce {
            let mut a = reduce_args(parts_ptr, w.sv, out, w.n, ldo as u32, plan.split_k, out_f32);
            let cfg = crate::launch::Config {
                grid: crate::abi::Dim3 {
                    x: reduce.grid.0 as u32,
                    y: reduce.grid.1 as u32,
                    z: 1,
                },
                block: crate::abi::Dim3 { x: 32, y: 1, z: 1 },
                shared: 0,
                cluster: None,
                cluster_spread: false,
                pdl: false,
                cooperative: false,
            };
            crate::launch::launch(&self.reduce_sv, cfg, stream, &mut a)
                .map_err(|e| PlanError::Driver(e.to_string()))?;
        }
        Ok(())
    }
}

/// The prefill GEMM's operand width (tfq5.zig:105).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillKind {
    Fp16,
    Fp8,
}

/// A planned dispatch as the launch config (zero shared memory, no cluster).
fn dispatch_config(d: Dispatch) -> crate::launch::Config {
    crate::launch::Config {
        grid: crate::abi::Dim3 {
            x: d.grid.0 as u32,
            y: d.grid.1 as u32,
            z: d.grid.2 as u32,
        },
        block: crate::abi::Dim3 {
            x: d.group.0 as u32,
            y: d.group.1 as u32,
            z: d.group.2 as u32,
        },
        shared: 0,
        cluster: None,
        cluster_spread: false,
        pdl: false,
        cooperative: false,
    }
}

/// The mixed prefill GEMM's arguments (tfq5.zig:427-441).
#[allow(clippy::too_many_arguments)]
pub fn prefill_mixed_args(
    w: &DenseWeight,
    xrot: u64,
    y_off: u64,
    take: u32,
    ldo: u32,
    out_f32: bool,
    fp8: bool,
) -> crate::launch::Args {
    let mut a = crate::launch::Args::new();
    a.add(w.words);
    a.add(w.scales);
    a.add(w.lut_fp16);
    if fp8 {
        a.add(w.lut_e4m3);
    }
    a.add(w.sv);
    a.add(xrot);
    a.add(y_off);
    a.add(w.rowblk_rates);
    a.add(w.rowblk_word_offs);
    a.add(take);
    a.add(w.n);
    a.add(w.k);
    a.add(ldo);
    a.add(u32::from(out_f32));
    a
}

impl<'d> Kernels<'d> {
    /// The BM=64 Tensor Core prefill GEMM (tfq5.zig:346 gemmPrefill).
    ///
    /// # Errors
    /// The plan's refusal, a missing rotation scratch, or the launch's.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_prefill(
        &self,
        stream: &crate::stream::Stream<'d>,
        w: &DenseWeight,
        x: u64,
        ldx: usize,
        out: u64,
        ldo: usize,
        rows: usize,
        kind: PrefillKind,
        in_f32: bool,
        out_f32: bool,
    ) -> Result<(), PlanError> {
        let xrot = self
            .xrot
            .as_ref()
            .ok_or(PlanError::Tfq5ScratchNotReserved)?;
        let plan = PrefillPlan::new(w, rows, x, ldx, out, ldo, in_f32, out_f32, self.xrot_elems)?;
        for (chunk, pair) in plan.chunks.iter().zip(plan.launches.chunks_exact(2)) {
            let mut a = fwht_args(chunk.x_off, w.su, xrot.ptr, w.k, ldx as u32, in_f32);
            crate::launch::launch(&self.fwht_x, dispatch_config(pair[0]), stream, &mut a)
                .map_err(|e| PlanError::Driver(e.to_string()))?;
            let fp8 = kind == PrefillKind::Fp8;
            let mut a = if plan.mixed {
                prefill_mixed_args(
                    w, xrot.ptr, chunk.y_off, chunk.take as u32, ldo as u32, out_f32, fp8,
                )
            } else {
                prefill_args(
                    w, xrot.ptr, chunk.y_off, chunk.take as u32, ldo as u32, out_f32, fp8,
                )
            };
            let f = match (plan.rate_index, fp8) {
                (Some(i), true) => &self.prefill_fp8[i],
                (Some(i), false) => &self.prefill_f16[i],
                (None, true) => &self.prefill_fp8_mixed,
                (None, false) => &self.prefill_f16_mixed,
            };
            crate::launch::launch(f, dispatch_config(pair[1]), stream, &mut a)
                .map_err(|e| PlanError::Driver(e.to_string()))?;
        }
        Ok(())
    }
}

    #[test]
    fn the_mixed_prefill_arguments_pack_in_kernel_order() {
        let w = DenseWeight { words: 1, scales: 2, lut_fp16: 3, lut_e4m3: 4, su: 0, sv: 5, rowblk_rates: 6, rowblk_word_offs: 7, n: 128, k: 256, rate_x2: 0 };
        let a = prefill_mixed_args(&w, 8, 9, 10, 11, true, false);
        let got: Vec<Option<u64>> = (0..13).map(|i| a.integer(i)).collect();
        assert_eq!(got, vec![Some(1), Some(2), Some(3), Some(5), Some(8), Some(9), Some(6), Some(7), Some(10), Some(128), Some(256), Some(11), Some(1)]);
        let a = prefill_mixed_args(&w, 8, 9, 10, 11, false, true);
        assert_eq!(a.integer(3), Some(4));
    }

impl From<crate::tfq5_moe::ScratchError> for PlanError {
    fn from(e: crate::tfq5_moe::ScratchError) -> Self {
        match e {
            crate::tfq5_moe::ScratchError::Tfq5(e) => PlanError::Tfq5(e),
            crate::tfq5_moe::ScratchError::Tfq5ScratchNotReserved => {
                PlanError::Tfq5ScratchNotReserved
            }
        }
    }
}

impl<'d> Kernels<'d> {
    /// The fused MoE launch (tfq5.zig:466 moe).
    ///
    /// # Errors
    /// The MoE plan's refusal or the launch's.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(
        &self,
        stream: &crate::stream::Stream<'d>,
        l: &MoeLayer,
        x: u64,
        x_stride: usize,
        picks: u64,
        pick_stride: u32,
        ey: u64,
        out_slot_stride: u32,
        rows: usize,
        top_k: u32,
        lim: f32,
        mode: tensorfold_core::tfq5_mixed::MoeActMode,
        in_f32: bool,
        out_f32: bool,
    ) -> Result<(), PlanError> {
        let act = crate::tfq5_moe::ActScratch {
            ptr: self
                .moe_act
                .as_ref()
                .ok_or(PlanError::Tfq5ScratchNotReserved)?
                .ptr,
            elements: self.moe_act_floats,
            fp32: true,
        };
        let plan = crate::tfq5_moe::MoePlan::new(
            rows, top_k, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, in_f32, out_f32,
            act,
        )?;
        for chunk in &plan.chunks {
            let mut a = moe_gu_args(
                l,
                chunk.x_off,
                chunk.p_off,
                act.ptr,
                top_k,
                pick_stride,
                x_stride as u32,
                mode.backing(),
                lim,
                0.0,
                plan.flags,
            );
            let cfg = crate::launch::Config {
                grid: crate::abi::Dim3 {
                    x: l.inter >> 7,
                    y: chunk.slots,
                    z: 1,
                },
                block: crate::abi::Dim3 { x: 256, y: 1, z: 1 },
                shared: 0,
                cluster: None,
                cluster_spread: false,
                pdl: false,
                cooperative: false,
            };
            crate::launch::launch(&self.moe_gu, cfg, stream, &mut a)
                .map_err(|e| PlanError::Driver(e.to_string()))?;
            let mut a = moe_down_args(
                l, act.ptr, chunk.p_off, chunk.ey_off, top_k, pick_stride, out_slot_stride,
                plan.flags,
            );
            let cfg = crate::launch::Config {
                grid: crate::abi::Dim3 {
                    x: l.dims >> 7,
                    y: chunk.slots,
                    z: 1,
                },
                block: crate::abi::Dim3 { x: 256, y: 1, z: 1 },
                shared: 0,
                cluster: None,
                cluster_spread: false,
                pdl: false,
                cooperative: false,
            };
            crate::launch::launch(&self.moe_down, cfg, stream, &mut a)
                .map_err(|e| PlanError::Driver(e.to_string()))?;
        }
        Ok(())
    }
}
