//! qk (core/qk.metal): 4-bit g64 products on weight_layout as load leaves
//! it, tf_lane_reg's words on the same K split.
//!
//! Port of `zig/src/core/qk_projection.zig` (120 lines) — the schedule
//! table, the pipeline cache over the byte-identical kernel, and the
//! dispatch. macOS-gated (the Metal host).

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Device, Encoder, Pipeline};

use crate::lane_projection as lane;

/// tf_qk_args (upstream `qk_projection.zig:8  Args`; the C layout).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Args {
    pub rows: i32,
    pub k: i32,
    pub n: i32,
    pub groups: i32,
    pub stride: i32,
}

/// The largest K split a tile takes: its slices add up through threadgroup
/// memory (upstream `qk_projection.zig:11  max_split`).
pub const MAX_SPLIT: u32 = 8;

/// The byte-identical kernel (upstream `kernel_sources.core_qk`).
const CORE_QK: &str = include_str!("../../../kernels/metal/core/qk.metal");

/// Why a qk call refused (upstream qk_projection.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    SumsNeedReg,
    InvalidRows,
    InvalidSchedule,
    InvalidShape,
    TensorUnitsRequired,
    UnsupportedPipelineShape,
    MisalignedBuffer,
    BufferTooSmall,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::SumsNeedReg => "the sums need the reg kernel",
            Error::InvalidRows => "invalid rows",
            Error::InvalidSchedule => "invalid schedule",
            Error::InvalidShape => "invalid shape",
            Error::TensorUnitsRequired => "the tensor units are required",
            Error::UnsupportedPipelineShape => "the pipeline's SIMD shape is unsupported",
            Error::MisalignedBuffer => "a buffer is misaligned",
            Error::BufferTooSmall => "a buffer is too small",
            Error::Compile(m) => return write!(f, "compile: {m}"),
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// Rows a threadgroup takes: all of `rows`, rounded to 8, up to 48 while
/// slices fit threadgroup memory, else 32 (upstream `qk_projection.zig:14
/// blockRows`).
pub fn block_rows(rows: u32, sk: u32) -> u32 {
    let whole = rows.div_ceil(8) * 8;
    if whole <= 48 && threadgroup_bytes(whole, sk) <= 32768 {
        whole
    } else {
        32
    }
}

/// Threadgroup memory a tile's slices add up through: each slice past the
/// first keeps a lane's values for 32 lanes (upstream `qk_projection.zig:21
/// threadgroupBytes`).
pub fn threadgroup_bytes(block: u32, sk: u32) -> usize {
    (sk.saturating_sub(1) as usize) * block as usize * 32 * std::mem::size_of::<f32>()
}

/// Encode a lane projection's own group sums into its scratch (upstream
/// `qk_projection.zig:26  encodeOwnSums`).
pub fn encode_own_sums<'a>(
    p: &'a lane::Projection,
    e: &Encoder<'_>,
    x: lane::Ref<'_>,
    rows: u32,
) -> Result<lane::Sums<'a>, Error> {
    let pipe = p.sums_pipe().ok_or(Error::SumsNeedReg)?;
    if rows == 0 || rows as usize > p.max_rows() {
        return Err(Error::InvalidRows);
    }
    check_ref(&x, rows as usize * p.k * 2, 2)?;
    let stride: u32 = 16 * rows.div_ceil(16);
    e.set_pipeline(pipe);
    e.set_buffer(x.buf, x.off, 0);
    e.set_value(&(rows as i32), 1);
    let sums_buffer = p.sums_buffer().ok_or(Error::SumsNeedReg)?;
    e.set_buffer(sums_buffer, 0, 2);
    e.set_value(&(stride as i32), 3);
    e.dispatch(
        ((stride as usize * p.group_count) as u64, 1, 1),
        (256, 1, 1),
    );
    e.barrier();
    Ok(lane::Sums { r: lane::Ref { buf: sums_buffer, off: 0 }, stride })
}

/// The qk pipeline cache (upstream `qk_projection.zig:41  Pipelines`).
pub struct Pipelines {
    device: Device,
    cache: HashMap<(u32, u32), Pipeline>,
}

impl Pipelines {
    /// Upstream: `qk_projection.zig:46  init` — the port drops the
    /// allocator (the cache's map owns its allocation).
    pub fn init(device: &Device) -> Pipelines {
        Pipelines { device: device.clone(), cache: HashMap::new() }
    }

    /// The pipeline of a K split and a block of rows, compiled the first
    /// time it is asked for (upstream `qk_projection.zig:57  get`).
    pub fn get(&mut self, sk: u32, block: u32) -> Result<Pipeline, Error> {
        if sk == 0
            || sk > MAX_SPLIT
            || block == 0
            || block % 8 != 0
            || block > 48
            || threadgroup_bytes(block, sk) > 32768
        {
            return Err(Error::InvalidSchedule);
        }
        let key = (sk, block);
        if let Some(p) = self.cache.get(&key) {
            return Ok(p.clone());
        }
        if !self.device.tensor_units() {
            return Err(Error::TensorUnitsRequired);
        }
        let text = format!(
            "#define TF_SK {sk}\n#define TF_ROWS {block}\n{CORE_QK}"
        );
        let lib = Library::from_source(&self.device, &text, CompileOptions::mlx())
            .map_err(Error::Compile)?;
        let p = lib
            .pipeline(&self.device, "tf_qk", false)
            .map_err(Error::Compile)?;
        if p.simd_width() != 32 || p.max_threads() < 32 * sk as usize {
            return Err(Error::UnsupportedPipelineShape);
        }
        self.cache.insert(key, p.clone());
        Ok(p)
    }

    /// y = x W^T for `rows` rows: w in weight_layout, sb in metadata_layout,
    /// x's group sums; one dispatch, no barrier (upstream
    /// `qk_projection.zig:74  encode`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        e: &Encoder<'_>,
        n: usize,
        k: usize,
        sk: u32,
        x: lane::Ref<'_>,
        w: lane::Ref<'_>,
        sb: lane::Ref<'_>,
        sums: lane::Sums<'_>,
        y: lane::Ref<'_>,
        rows: u32,
    ) -> Result<(), Error> {
        if n == 0
            || n % 32 != 0
            || k == 0
            || k % 64 != 0
            || n > i32::MAX as usize / 16
            || k > i32::MAX as usize / 16
        {
            return Err(Error::InvalidShape);
        }
        if rows == 0 || sums.stride < rows {
            return Err(Error::InvalidRows);
        }
        let groups = k / 64;
        check_ref(&x, rows as usize * k * 2, 2)?;
        check_ref(&w, n * k / 2, 16)?;
        check_ref(&sb, n * groups * 4, 16)?;
        check_ref(
            &sums.r,
            ((groups - 1) * sums.stride as usize + rows as usize) * 4,
            4,
        )?;
        check_ref(&y, rows as usize * n * 2, 8)?;
        let block = block_rows(rows, sk);
        let pipeline = self.get(sk, block)?;
        e.set_pipeline(&pipeline);
        e.set_buffer(x.buf, x.off, 0);
        e.set_buffer(w.buf, w.off, 1);
        e.set_buffer(sb.buf, sb.off, 2);
        e.set_buffer(sums.r.buf, sums.r.off, 3);
        e.set_buffer(y.buf, y.off, 4);
        let args = Args {
            rows: rows as i32,
            k: k as i32,
            n: n as i32,
            groups: groups as i32,
            stride: sums.stride as i32,
        };
        e.set_value(&args, 5);
        let gy = (rows as u64).div_ceil(block as u64);
        e.dispatch_groups((n as u64 / 32, gy, 1), (32 * sk as u64, 1, 1));
        Ok(())
    }
}

/// Whether this GPU compiles qk: tensor units, and a runtime compiler that
/// takes uint4b_format (upstream `qk_projection.zig:96  available`).
pub fn available(device: &Device) -> bool {
    if !device.tensor_units() {
        return false;
    }
    let mut q = Pipelines::init(device);
    q.get(1, 16).is_ok()
}

fn check_ref(r: &lane::Ref<'_>, need: usize, alignment: usize) -> Result<(), Error> {
    if r.off % alignment != 0 {
        return Err(Error::MisalignedBuffer);
    }
    let len = r.buf.len();
    if r.off > len || need > len - r.off {
        return Err(Error::BufferTooSmall);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `qk_projection.zig:110  test "a block takes every row up to
    /// 48 while its slices fit threadgroup memory, else 32"`.
    #[test]
    fn a_block_takes_every_row_up_to_48_while_its_slices_fit_threadgroup_memory_else_32() {
        assert_eq!(8, block_rows(1, 2));
        assert_eq!(16, block_rows(13, 4));
        assert_eq!(48, block_rows(48, 4));
        assert_eq!(32, block_rows(48, 8)); // 7 slices of 48 rows: 43,008 bytes
        assert_eq!(32, block_rows(64, 1));
        assert_eq!(32, block_rows(2048, 2));
        for sk in [1u32, 2, 4, 8] {
            for rows in 1..=128u32 {
                assert!(threadgroup_bytes(block_rows(rows, sk), sk) <= 32768);
            }
        }
    }

    /// The port's own live gate: schedule refusals run on a GPU, and qk
    /// compiles where the tensor units exist (M4 has none, so it skips the
    /// compile half honestly).
    #[test]
    fn the_schedule_refusals_run_and_qk_compiles_on_tensor_units() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the qk test skips");
            return;
        };
        let device = gpu.device();
        let mut q = Pipelines::init(device);
        assert_eq!(q.get(0, 16).err(), Some(Error::InvalidSchedule));
        assert_eq!(q.get(9, 16).err(), Some(Error::InvalidSchedule));
        assert_eq!(q.get(1, 7).err(), Some(Error::InvalidSchedule));
        assert_eq!(q.get(1, 56).err(), Some(Error::InvalidSchedule));
        assert_eq!(q.get(8, 48).err(), Some(Error::InvalidSchedule));
        if device.tensor_units() {
            assert!(q.get(1, 16).is_ok());
        } else {
            assert_eq!(q.get(1, 16).err(), Some(Error::TensorUnitsRequired));
            assert!(!available(device));
        }
    }
}
