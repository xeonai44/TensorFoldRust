//! EXLR8 on Metal: activations rotated once a token, a fused trellis-decode
//! projection of 1-16 rows, a down fan-in.
//!
//! Port of `zig/src/core/exlr8_projection.zig` (194 lines) — the argument
//! and table records, the compiled pipelines, the view checks and the
//! dispatch helpers over the byte-identical `exlr8_projection.metal` (with
//! its `exlr8_codebooks.h` header). macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::CompileOptions;
use tensorfold_metal::{Buffer, Device, Encoder, Library, Pipeline};

use crate::exlr8_job;

pub use crate::exlr8_job::{
    CAPACITIES as capacities, Combine, Job, MAX_ROWS as max_rows, NONE as none, Rotate, Rows,
};

/// The combined kernel source: `exlr8_codebooks.h` then
/// `exlr8_projection.metal`.
///
/// Upstream: `kernel_sources.core_exlr8_projection`.
pub const SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exlr8_codebooks.h"),
    include_str!("../../../kernels/metal/core/exlr8_projection.metal"),
);

/// Why a projection pipeline, view or job list refused (upstream's error
/// names, plus the pipeline compile/load message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream `error.UnsupportedExlr8Pipeline`.
    UnsupportedExlr8Pipeline,
    /// Upstream `error.Exlr8ViewTooSmall`.
    Exlr8ViewTooSmall,
    /// Upstream `error.InvalidExlr8Rows`.
    InvalidExlr8Rows,
    /// Upstream `error.InvalidExlr8Jobs`.
    InvalidExlr8Jobs,
    /// The Metal library or a pipeline refused to compile/load.
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedExlr8Pipeline => f.write_str("UnsupportedExlr8Pipeline"),
            Error::Exlr8ViewTooSmall => f.write_str("Exlr8ViewTooSmall"),
            Error::InvalidExlr8Rows => f.write_str("InvalidExlr8Rows"),
            Error::InvalidExlr8Jobs => f.write_str("InvalidExlr8Jobs"),
            Error::Compile(e) => write!(f, "compile: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// A buffer and a byte offset into it (upstream `exlr8_projection.zig:16
/// Ref`; `off` defaults to zero).
#[derive(Clone)]
pub struct Ref {
    pub buf: Buffer,
    pub off: usize,
}

impl Ref {
    /// The whole buffer from offset zero.
    pub fn whole(buf: Buffer) -> Ref {
        Ref { buf, off: 0 }
    }

    /// A view at `off` into `buf`.
    pub fn at(buf: &Buffer, off: usize) -> Ref {
        Ref {
            buf: buf.clone(),
            off,
        }
    }
}

/// What the projection reads besides its rows: trellis bytes, tile-run
/// offsets, fp16 scales, i8 signs and jobs (upstream
/// `exlr8_projection.zig:19  Tables`).
#[derive(Clone)]
pub struct Tables {
    pub weights: Buffer,
    pub bases: Buffer,
    pub halves: Buffer,
    pub signs: Buffer,
    pub jobs: Buffer,
    /// Jobs in `jobs`; for an indirect dispatch, the most there can be (the
    /// split rule's guess).
    pub count: usize,
    /// The first job's byte offset in `jobs` (a run of a shared job list).
    pub jobs_off: usize,
    /// Every job's block count when they share one (0: unknown, one set a
    /// job).
    pub blocks: usize,
    /// Sets a job (1, 2 or 4) when the caller chooses; 0 lets `job.sets`
    /// choose.
    pub sets: usize,
}

impl Tables {
    /// The tables with upstream's defaults for the optional fields.
    pub fn new(
        weights: Buffer,
        bases: Buffer,
        halves: Buffer,
        signs: Buffer,
        jobs: Buffer,
        count: usize,
    ) -> Tables {
        Tables {
            weights,
            bases,
            halves,
            signs,
            jobs,
            count,
            jobs_off: 0,
            blocks: 0,
            sets: 0,
        }
    }
}

/// The compiled EXLR8 projection kernels (upstream
/// `exlr8_projection.zig:35  Pipelines`).
pub struct Pipelines {
    pub rotate: Pipeline,
    pub project: [Pipeline; capacities_len()],
    pub split: [Pipeline; splits_len()],
    /// Whether each split kernel fits its 256 S threads here (M1/M2 cap
    /// threads by registers): else one set runs.
    pub split_fits: [bool; splits_len()],
    pub combine: Pipeline,
    pub weights: Pipeline,
    pub tile_codes: Pipeline,
}

const fn capacities_len() -> usize {
    exlr8_job::CAPACITIES.len()
}

const fn splits_len() -> usize {
    exlr8_job::SPLITS.len()
}

impl Pipelines {
    /// Upstream: `exlr8_projection.zig:45  pub fn load`.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let rotate = lib
            .pipeline(device, "tf_exlr8_rotate", false)
            .map_err(Error::Compile)?;
        let mut project_vec = Vec::with_capacity(exlr8_job::CAPACITIES.len());
        for r in exlr8_job::CAPACITIES {
            let name = format!("tf_exlr8_project_{r}");
            let q = lib.pipeline(device, &name, false).map_err(Error::Compile)?;
            if q.simd_width() != 32 || q.max_threads() < 256 {
                return Err(Error::UnsupportedExlr8Pipeline);
            }
            project_vec.push(q);
        }
        let project: [Pipeline; capacities_len()] = match project_vec.try_into() {
            Ok(project) => project,
            Err(_) => return Err(Error::UnsupportedExlr8Pipeline),
        };
        let mut split_vec = Vec::with_capacity(exlr8_job::SPLITS.len());
        let mut split_fits_vec = Vec::with_capacity(exlr8_job::SPLITS.len());
        for k in exlr8_job::SPLITS {
            let name = format!("tf_exlr8_split_{}_{}", k[0], k[1]);
            let q = lib.pipeline(device, &name, false).map_err(Error::Compile)?;
            split_fits_vec.push(q.max_threads() >= 256 * k[1]);
            split_vec.push(q);
        }
        let split: [Pipeline; splits_len()] = match split_vec.try_into() {
            Ok(split) => split,
            Err(_) => return Err(Error::UnsupportedExlr8Pipeline),
        };
        let split_fits: [bool; splits_len()] = match split_fits_vec.try_into() {
            Ok(fits) => fits,
            Err(_) => return Err(Error::UnsupportedExlr8Pipeline),
        };
        let combine = lib
            .pipeline(device, "tf_exlr8_combine", false)
            .map_err(Error::Compile)?;
        let weights = lib
            .pipeline(device, "tf_exlr8_weights", false)
            .map_err(Error::Compile)?;
        let tile_codes = lib
            .pipeline(device, "tf_exlr8_tile_codes", false)
            .map_err(Error::Compile)?;
        Ok(Pipelines {
            rotate,
            project,
            split,
            split_fits,
            combine,
            weights,
            tile_codes,
        })
    }

    /// The split kernel for `rows` over `sets` sets when it exists and fits
    /// this GPU, else none (one set).
    ///
    /// Upstream: `exlr8_projection.zig:80  splitFor`.
    pub fn split_for(&self, rows: usize, sets: usize) -> Option<usize> {
        let i = exlr8_job::split(rows, sets)?;
        if self.split_fits[i] { Some(i) } else { None }
    }
}

fn fits(r: &Ref, bytes: usize) -> Result<(), Error> {
    let len = r.buf.len();
    if r.off > len || bytes > len - r.off {
        return Err(Error::Exlr8ViewTooSmall);
    }
    Ok(())
}

/// One simdgroup per (row, 128-block, slot); `slot_scales` holds each
/// slot's scale offset when `a.scales` is set.
///
/// Upstream: `exlr8_projection.zig:100  encodeRotate`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_rotate(
    p: &Pipelines,
    e: &Encoder<'_>,
    x: &Ref,
    signs: &Buffer,
    halves: &Buffer,
    r: &Ref,
    a: &Rotate,
    blocks: usize,
    slots: usize,
    slot_scales: Option<&Ref>,
) -> Result<(), Error> {
    if a.rows == 0 || blocks == 0 || slots == 0 || (a.scales != 0) != slot_scales.is_some() {
        return Err(Error::InvalidExlr8Rows);
    }
    let elem: usize = if a.x_f32 != 0 { 4 } else { 2 };
    let span = (slots - 1) * a.slot_cols as usize + blocks * 128;
    fits(
        x,
        ((a.rows - 1) as usize * a.x_stride as usize + a.x_col as usize + span) * elem,
    )?;
    fits(
        r,
        ((a.rows - 1) as usize * a.r_stride as usize + a.r_col as usize + span) * 4,
    )?;
    if let Some(s) = slot_scales {
        fits(s, slots * 4)?;
    }
    e.set_pipeline(&p.rotate);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(signs, 0, 1);
    e.set_buffer(halves, 0, 2);
    e.set_value(a, 3);
    e.set_buffer(&r.buf, r.off, 4);
    let s = slot_scales.unwrap_or(r);
    e.set_buffer(&s.buf, s.off, 5);
    e.dispatch_groups((blocks as u64, u64::from(a.rows), slots as u64), (32, 1, 1));
    Ok(())
}

/// One threadgroup per job over 1-16 rows (or 2D 16-row tiles past 16
/// without `members`); `members` maps rows.
///
/// Upstream: `exlr8_projection.zig:119  encodeProject`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_project(
    p: &Pipelines,
    e: &Encoder<'_>,
    x: &Ref,
    t: &Tables,
    y: &Ref,
    rows: usize,
    x_stride: usize,
    y_stride: usize,
    y_f32: bool,
    members: Option<&Ref>,
) -> Result<(), Error> {
    if rows == 0 || (members.is_some() && rows > exlr8_job::MAX_ROWS) {
        return Err(Error::InvalidExlr8Rows);
    }
    if t.count == 0 || t.jobs.len() < t.jobs_off + t.count * std::mem::size_of::<Job>() {
        return Err(Error::InvalidExlr8Jobs);
    }
    fits(x, ((rows - 1) * x_stride + 128) * 4)?;
    let y_elem: usize = if y_f32 { 4 } else { 2 };
    fits(y, ((rows - 1) * y_stride + 128) * y_elem)?;
    let batched = rows > exlr8_job::MAX_ROWS;
    let sets = if batched {
        1
    } else if t.sets != 0 {
        t.sets
    } else {
        exlr8_job::sets(t.count, t.blocks, rows)
    };
    let split = if batched {
        None
    } else {
        p.split_for(rows, sets)
    };
    let pipeline = if batched {
        &p.project[capacities_len() - 1]
    } else if let Some(i) = split {
        &p.split[i]
    } else {
        &p.project[exlr8_job::capacity(rows)]
    };
    e.set_pipeline(pipeline);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&t.weights, 0, 1);
    e.set_buffer(&t.bases, 0, 2);
    e.set_buffer(&t.halves, 0, 3);
    e.set_buffer(&t.signs, 0, 4);
    e.set_buffer(&t.jobs, t.jobs_off, 5);
    let a = Rows {
        rows: rows as u32,
        x_stride: x_stride as u32,
        y_stride: y_stride as u32,
        y_f32: u32::from(y_f32),
    };
    e.set_value(&a, 6);
    e.set_buffer(&y.buf, y.off, 7);
    let fallback = Ref {
        buf: t.jobs.clone(),
        off: 0,
    };
    let m = members.unwrap_or(&fallback);
    e.set_buffer(&m.buf, m.off, 8);
    let height = if batched {
        rows.div_ceil(exlr8_job::MAX_ROWS)
    } else {
        1
    };
    let group_width = if split.is_some() { 256 * sets } else { 256 };
    e.dispatch_groups(
        (t.count as u64, height as u64, 1),
        (group_width as u64, 1, 1),
    );
    Ok(())
}

/// `encode_project` with its threadgroup count read on the GPU (three u32
/// at `args`): jobs a kernel wrote.
///
/// Upstream: `exlr8_projection.zig:143  encodeProjectIndirect`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_project_indirect(
    p: &Pipelines,
    e: &Encoder<'_>,
    x: &Ref,
    t: &Tables,
    y: &Ref,
    rows: usize,
    x_stride: usize,
    y_stride: usize,
    y_f32: bool,
    members: &Ref,
    args: &Ref,
) -> Result<(), Error> {
    if rows == 0 || rows > exlr8_job::MAX_ROWS {
        return Err(Error::InvalidExlr8Rows);
    }
    fits(args, 12)?;
    let sets = if t.sets != 0 {
        t.sets
    } else {
        exlr8_job::sets(t.count, t.blocks, rows)
    };
    let split = p.split_for(rows, sets);
    let pipeline = if let Some(i) = split {
        &p.split[i]
    } else {
        &p.project[exlr8_job::capacity(rows)]
    };
    e.set_pipeline(pipeline);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&t.weights, 0, 1);
    e.set_buffer(&t.bases, 0, 2);
    e.set_buffer(&t.halves, 0, 3);
    e.set_buffer(&t.signs, 0, 4);
    e.set_buffer(&t.jobs, t.jobs_off, 5);
    let a = Rows {
        rows: rows as u32,
        x_stride: x_stride as u32,
        y_stride: y_stride as u32,
        y_f32: u32::from(y_f32),
    };
    e.set_value(&a, 6);
    e.set_buffer(&y.buf, y.off, 7);
    e.set_buffer(&members.buf, members.off, 8);
    let group_width = if split.is_some() { 256 * sets } else { 256 };
    e.dispatch_indirect(&args.buf, args.off, [group_width, 1, 1]);
    Ok(())
}

/// One simdgroup per (row, 128-block) over `blocks` output blocks; `sv[e]`
/// indexes slot e's block scales.
///
/// Upstream: `exlr8_projection.zig:162  encodeCombine`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_combine(
    p: &Pipelines,
    e: &Encoder<'_>,
    z: &Ref,
    weights: &Ref,
    sv: &Ref,
    halves: &Buffer,
    signs: &Buffer,
    y: &Ref,
    a: &Combine,
    blocks: usize,
) -> Result<(), Error> {
    if a.rows == 0 || a.slots == 0 || blocks == 0 {
        return Err(Error::InvalidExlr8Rows);
    }
    fits(
        z,
        ((a.rows - 1) as usize * a.z_stride as usize
            + (a.slots - 1) as usize * a.z_slot as usize
            + blocks * 128)
            * 4,
    )?;
    fits(weights, a.rows as usize * a.slots as usize * 4)?;
    fits(sv, a.slots as usize * 4)?;
    let y_elem: usize = if a.y_f32 != 0 { 4 } else { 2 };
    fits(
        y,
        ((a.rows - 1) as usize * a.y_stride as usize + blocks * 128) * y_elem,
    )?;
    e.set_pipeline(&p.combine);
    e.set_buffer(&z.buf, z.off, 0);
    e.set_buffer(&weights.buf, weights.off, 1);
    e.set_buffer(&sv.buf, sv.off, 2);
    e.set_buffer(halves, 0, 3);
    e.set_buffer(signs, 0, 4);
    e.set_value(a, 5);
    e.set_buffer(&y.buf, y.off, 6);
    e.dispatch_groups((blocks as u64, u64::from(a.rows), 1), (32, 1, 1));
    Ok(())
}

/// Each run's 64 tiles as E4M3 codes (a 128 x 128 row-major block a run),
/// for checks against a reference decode.
///
/// Upstream: `exlr8_projection.zig:180  encodeTileCodes`.
pub fn encode_tile_codes(
    p: &Pipelines,
    e: &Encoder<'_>,
    weights: &Buffer,
    bases: &Ref,
    k: u32,
    runs: usize,
    out: &Ref,
) -> Result<(), Error> {
    if runs == 0 || !(2..=4).contains(&k) {
        return Err(Error::InvalidExlr8Jobs);
    }
    fits(bases, runs * 8)?;
    fits(out, runs * 16384)?;
    e.set_pipeline(&p.tile_codes);
    e.set_buffer(weights, 0, 0);
    e.set_buffer(&bases.buf, bases.off, 1);
    e.set_value(&k, 2);
    e.set_buffer(&out.buf, out.off, 3);
    e.dispatch_groups((64, runs as u64, 1), (32, 1, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's inline test only keeps the job module referenced; the
    /// port pins the same re-exports and struct layouts.
    #[test]
    fn the_projection_reuses_the_job_module() {
        assert_eq!(max_rows, 16);
        assert_eq!(none, 0xFFFF_FFFF);
        assert_eq!(capacities, [1, 2, 4, 8, 16]);
        assert_eq!(std::mem::size_of::<Job>(), 48);
        assert_eq!(std::mem::size_of::<Rows>(), 16);
        assert_eq!(std::mem::size_of::<Rotate>(), 48);
        assert_eq!(std::mem::size_of::<Combine>(), 32);
        assert_eq!(exlr8_job::capacity(1), 0);
        assert_eq!(exlr8_job::capacity(3), 2);
        assert_eq!(exlr8_job::split(3, 2), Some(4));
    }

    /// The combined source carries the codebook header and every pipeline
    /// name (no GPU needed).
    #[test]
    fn the_source_carries_the_codebook_header_and_every_kernel_name() {
        assert!(SOURCE.contains("tf_exlr8_rotate"));
        assert!(SOURCE.contains("TF_EXLR8_PROJECT(1, kernel)"));
        assert!(SOURCE.contains("tf_exlr8_project_16"));
        assert!(SOURCE.contains("TF_EXLR8_SPLIT(1, 2)"));
        assert!(SOURCE.contains("TF_EXLR8_SPLIT(4, 2)"));
        assert!(SOURCE.contains("tf_exlr8_combine"));
        assert!(SOURCE.contains("tf_exlr8_weights"));
        assert!(SOURCE.contains("tf_exlr8_tile_codes"));
    }

    /// The projection pipelines compile and fit their thread bounds on a
    /// Metal device (skips where none serves).
    #[test]
    fn metal_projection_pipelines_load_on_the_device() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the EXLR8 projection pipeline load test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).expect("the EXLR8 projection pipelines load");
        assert_eq!(p.project.len(), exlr8_job::CAPACITIES.len());
        assert_eq!(p.split.len(), exlr8_job::SPLITS.len());
        assert_eq!(p.rotate.simd_width(), 32);
        for q in &p.project {
            assert_eq!(q.simd_width(), 32);
            assert!(q.max_threads() >= 256);
        }
        for i in 0..exlr8_job::SPLITS.len() {
            if let Some(s) = exlr8_job::split(1, exlr8_job::SPLITS[i][1]) {
                if s == i {
                    assert_eq!(
                        p.split_for(1, exlr8_job::SPLITS[i][1]),
                        if p.split_fits[i] { Some(i) } else { None }
                    );
                }
            }
        }
        assert!(p.combine.max_threads() > 0);
        assert!(p.weights.max_threads() > 0);
        assert!(p.tile_codes.max_threads() > 0);
    }
}
