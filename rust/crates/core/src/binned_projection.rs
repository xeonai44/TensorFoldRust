//! Affine BF16 rows through exact exponent-bin/nibble group dots and
//! compensated FP32 affine accumulation.
//!
//! Port of `zig/src/core/binned_projection.zig` (120 lines) — the weight
//! support check, argument/scratch sizing, pipeline set and dispatches over
//! the byte-identical kernel with nax.h inlined for this GPU. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

use crate::frags;
use crate::row_projection as row;

/// The byte-identical kernel (upstream `kernel_sources.core_binned_projection`).
const CORE_BINNED_PROJECTION: &str =
    include_str!("../../../kernels/metal/core/binned_projection.metal");

/// The code widths the kernels unpack (upstream `binned_projection.zig:7
/// bit_widths`).
pub const BIT_WIDTHS: [u8; 3] = [4, 6, 8];

/// The group sizes the kernels serve (upstream `binned_projection.zig:8
/// groups`).
pub const GROUPS: [usize; 2] = [32, 64];

/// The dense entry points, by width then group (upstream
/// `binned_projection.zig:9  names`).
pub const NAMES: [&str; 6] = [
    "tf_binned_q4_g32",
    "tf_binned_q4_g64",
    "tf_binned_q6_g32",
    "tf_binned_q6_g64",
    "tf_binned_q8_g32",
    "tf_binned_q8_g64",
];

/// The twin entry points, by width then group (upstream
/// `binned_projection.zig:12  twin_names`).
pub const TWIN_NAMES: [&str; 6] = [
    "tf_binned_twin_q4_g32",
    "tf_binned_twin_q4_g64",
    "tf_binned_twin_q6_g32",
    "tf_binned_twin_q6_g64",
    "tf_binned_twin_q8_g32",
    "tf_binned_twin_q8_g64",
];

/// Why a binned projection or its scratch refused (upstream
/// binned_projection.zig's error set, plus the row-weight and compile
/// refusals it propagates).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedRowShape,
    UnsupportedRowBits,
    UnsupportedBinnedProjection,
    UnsupportedBinnedGroup,
    BinnedScratchExceeded,
    Overflow,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedRowShape => write!(f, "the row projection's shape is unsupported"),
            Error::UnsupportedRowBits => write!(f, "the row projection's code width is unsupported"),
            Error::UnsupportedBinnedProjection => {
                write!(f, "the binned projection's shape is unsupported")
            }
            Error::UnsupportedBinnedGroup => write!(f, "the binned projection's group is unsupported"),
            Error::BinnedScratchExceeded => {
                write!(f, "the binned projection's scratch exceeds its buffers")
            }
            Error::Overflow => write!(f, "the binned projection's scratch size overflows"),
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

fn row_error(e: row::Error) -> Error {
    match e {
        row::Error::UnsupportedRowShape => Error::UnsupportedRowShape,
        row::Error::UnsupportedRowBits => Error::UnsupportedRowBits,
        row::Error::Compile(m) => Error::Compile(m),
        row::Error::UnsupportedExpertShape | row::Error::NoRows => {
            Error::UnsupportedBinnedProjection
        }
    }
}

/// The kernels' argument block (upstream `binned_projection.zig:16  Args`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Args {
    pub k: i32,
    pub n: i32,
    pub rows: i32,
    pub group: i32,
}

/// A buffer and an offset into it (upstream `binned_projection.zig:17  Ref`;
/// its `off` defaults to zero).
#[derive(Clone)]
pub struct Ref {
    pub buf: Buffer,
    pub off: usize,
}

impl Ref {
    /// `.{ .buf = b, .off = 0 }` — the whole-buffer ref.
    pub fn whole(buf: Buffer) -> Ref {
        Ref { buf, off: 0 }
    }
}

/// The kernel source with nax.h inlined for this GPU.
///
/// Upstream: `binned_projection.zig:19  source` — the port's `String`
/// allocation cannot fail, so the allocator parameter is gone.
pub fn source(device: &Device) -> String {
    frags::source(device, CORE_BINNED_PROJECTION)
}

/// The pipelines (upstream `binned_projection.zig:23  Pipelines`).
pub struct Pipelines {
    pub sums: Pipeline,
    pub dense: [Pipeline; NAMES.len()],
    pub twin: [Pipeline; TWIN_NAMES.len()],
}

fn load_pipelines<const N: usize>(
    lib: &Library,
    device: &Device,
    names: &[&str; N],
) -> Result<[Pipeline; N], Error> {
    let mut out = Vec::with_capacity(N);
    for name in names {
        out.push(
            lib.pipeline(device, name, false)
                .map_err(Error::Compile)?,
        );
    }
    match out.try_into() {
        Ok(pipelines) => Ok(pipelines),
        Err(_) => Err(Error::Compile("pipeline array length".to_string())),
    }
}

impl Pipelines {
    /// Upstream: `binned_projection.zig:28  Pipelines.load`.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let text = source(device);
        Pipelines::load_source(device, &text)
    }

    /// Upstream: `binned_projection.zig:35  Pipelines.loadSource`.
    pub fn load_source(device: &Device, text: &str) -> Result<Pipelines, Error> {
        let lib =
            Library::from_source(device, text, CompileOptions::mlx()).map_err(Error::Compile)?;
        let sums = lib
            .pipeline(device, "tf_binned_sums", false)
            .map_err(Error::Compile)?;
        let dense = load_pipelines(&lib, device, &NAMES)?;
        let twin = load_pipelines(&lib, device, &TWIN_NAMES)?;
        Ok(Pipelines { sums, dense, twin })
    }
}

/// Upstream: `binned_projection.zig:63  supports`.
pub fn supports(w: &row::Weights) -> bool {
    w.sum == row::Sum::F32
        && w.n > 0
        && w.n % 32 == 0
        && w.k > 0
        && w.k % 64 == 0
        && BIT_WIDTHS.contains(&w.bits)
        && GROUPS.contains(&w.group)
}

/// Upstream: `binned_projection.zig:68  args`.
pub fn args(w: &row::Weights, rows: usize) -> Result<Args, Error> {
    w.validate().map_err(row_error)?;
    const I32_MAX: usize = i32::MAX as usize;
    if !supports(w)
        || rows == 0
        || rows > I32_MAX
        || w.k > I32_MAX / 8
        || w.n > I32_MAX
        || w.n > I32_MAX / (w.k / w.group)
    {
        return Err(Error::UnsupportedBinnedProjection);
    }
    Ok(Args {
        k: w.k as i32,
        n: w.n as i32,
        rows: rows as i32,
        group: w.group as i32,
    })
}

/// Both float-pair metadata streams' bytes for `rows` rows: sums and meta are
/// each `rows * (k / group)` float pairs.
///
/// Upstream: `binned_projection.zig:75  scratchBytes`.
pub fn scratch_bytes(k: usize, group: usize, rows: usize) -> Result<usize, Error> {
    if (group != 32 && group != 64) || k == 0 || k % group != 0 {
        return Err(Error::UnsupportedBinnedGroup);
    }
    let pairs = rows.checked_mul(k / group).ok_or(Error::Overflow)?;
    pairs.checked_mul(8).ok_or(Error::Overflow)
}

/// Upstream: `binned_projection.zig:80  prepare`.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    e: &Encoder<'_>,
    p: &Pipelines,
    w: &row::Weights,
    x: &Ref,
    sums: &Ref,
    meta: &Ref,
    rows: usize,
) -> Result<(), Error> {
    let a = args(w, rows)?;
    let bytes = scratch_bytes(w.k, w.group, rows)?;
    if sums.off > sums.buf.len()
        || bytes > sums.buf.len() - sums.off
        || meta.off > meta.buf.len()
        || bytes > meta.buf.len() - meta.off
    {
        return Err(Error::BinnedScratchExceeded);
    }
    e.set_pipeline(&p.sums);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_value(&a, 1);
    e.set_buffer(&sums.buf, sums.off, 2);
    e.set_buffer(&meta.buf, meta.off, 3);
    let groups = w.k / w.group;
    e.dispatch(
        (groups as u64, rows as u64, 1),
        (groups.min(64) as u64, 1, 1),
    );
    Ok(())
}

/// Upstream: `binned_projection.zig:93  dense`.
#[allow(clippy::too_many_arguments)]
pub fn dense(
    e: &Encoder<'_>,
    p: &Pipelines,
    w: &row::Weights,
    x: &Ref,
    sums: &Ref,
    meta: &Ref,
    y: &Ref,
    rows: usize,
) -> Result<(), Error> {
    let a = args(w, rows)?;
    let bits = BIT_WIDTHS
        .iter()
        .position(|&b| b == w.bits)
        .ok_or(Error::UnsupportedBinnedProjection)?;
    let group = GROUPS
        .iter()
        .position(|&g| g == w.group)
        .ok_or(Error::UnsupportedBinnedProjection)?;
    let twin = rows <= 32;
    let i = bits * GROUPS.len() + group;
    e.set_pipeline(if twin { &p.twin[i] } else { &p.dense[i] });
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&w.w, w.w_off, 1);
    e.set_buffer(&w.scales, w.s_off, 2);
    e.set_buffer(&w.biases, w.b_off, 3);
    e.set_value(&a, 4);
    e.set_buffer(&y.buf, y.off, 5);
    e.set_buffer(&sums.buf, sums.off, 6);
    e.set_buffer(&meta.buf, meta.off, 7);
    let grid = if twin {
        ((w.n / 8) as u64, rows.div_ceil(2) as u64, 1)
    } else {
        ((w.n / 32) as u64, rows.div_ceil(32) as u64, 1)
    };
    e.dispatch_groups(grid, (64, 1, 1));
    Ok(())
}

/// Upstream: `binned_projection.zig:110  encode`.
#[allow(clippy::too_many_arguments)]
pub fn encode(
    e: &Encoder<'_>,
    p: &Pipelines,
    w: &row::Weights,
    x: &Ref,
    sums: &Ref,
    meta: &Ref,
    y: &Ref,
    rows: usize,
) -> Result<(), Error> {
    prepare(e, p, w, x, sums, meta, rows)?;
    dense(e, p, w, x, sums, meta, y, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `binned_projection.zig:115  test "binned input preparation
    /// allocates both float-pair metadata streams without overflow"`.
    #[test]
    fn binned_input_preparation_allocates_both_float_pair_metadata_streams_without_overflow() {
        assert_eq!(64 * 2048 / 32 * 8, scratch_bytes(2048, 32, 64).unwrap());
        assert_eq!(64 * 2048 / 64 * 8, scratch_bytes(2048, 64, 64).unwrap());
        assert_eq!(
            Err(Error::UnsupportedBinnedGroup),
            scratch_bytes(2048, 128, 64)
        );
        assert_eq!(Err(Error::Overflow), scratch_bytes(2048, 32, usize::MAX));
    }

    /// The pipelines compile over the byte-identical kernel (live).
    #[test]
    fn the_pipelines_compile() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the pipelines test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).unwrap();
        assert_eq!(NAMES.len(), p.dense.len());
        assert_eq!(TWIN_NAMES.len(), p.twin.len());
        assert_eq!(32, p.sums.simd_width());
    }
}
