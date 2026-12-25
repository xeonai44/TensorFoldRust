//! EXLR8 dense matrices stored by row on Metal: 1-16 rows a weight read, each
//! row's sums in one fixed order.
//!
//! Port of `zig/src/core/exlr8_dense_gpu.zig` (100 lines) — macOS-gated. The
//! embedded source is the byte-identical `exlr8_codebooks.h`,
//! `exlr8_dense_v4.h` and `exlr8_dense.metal` (upstream's
//! `kernel_sources.core_exlr8_dense`), and [`Ref`] is shared with
//! [`crate::exlr8_projection`].

#![cfg(target_os = "macos")]

use tensorfold_metal::library::CompileOptions;
use tensorfold_metal::{Buffer, Device, Encoder, Library, Pipeline};

use crate::exlr8_job::{self, DenseJob, Rows};
use crate::exlr8_projection::Error;

pub use crate::exlr8_job::CAPACITIES as capacities;
pub use crate::exlr8_job::MAX_ROWS as max_rows;
pub use crate::exlr8_projection::Ref;

/// The dense kernel source: `exlr8_codebooks.h`, `exlr8_dense_v4.h`, then
/// `exlr8_dense.metal` (`kernel_sources.core_exlr8_dense`).
pub const SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exlr8_codebooks.h"),
    include_str!("../../../kernels/metal/core/exlr8_dense_v4.h"),
    include_str!("../../../kernels/metal/core/exlr8_dense.metal"),
);

/// One dispatch's matrices: the weight buffer the jobs' offsets index, the
/// jobs, and their (job, block) groups (`exlr8_dense_gpu.zig:17  Tables`).
#[derive(Clone)]
pub struct Tables {
    pub weights: Buffer,
    pub jobs: Buffer,
    pub groups: Buffer,
    pub count: usize,
    /// The first group's byte offset in `groups` (groups index jobs from the
    /// start of `jobs`).
    pub groups_off: usize,
    /// Groups of 8 rows a threadgroup (a row a simdgroup) for 1-4 rows: four
    /// times the simdgroups, the same sums.
    pub narrow: bool,
}

impl Tables {
    /// Tables with upstream's default optional fields (`groups_off = 0`,
    /// `narrow = false`).
    pub fn new(weights: Buffer, jobs: Buffer, groups: Buffer, count: usize) -> Tables {
        Tables {
            weights,
            jobs,
            groups,
            count,
            groups_off: 0,
            narrow: false,
        }
    }
}

/// The rows a narrow dispatch takes at most
/// (`exlr8_dense_gpu.zig:34  narrow_rows`).
#[allow(non_upper_case_globals)]
pub const narrow_rows: usize = 4;

/// The compiled dense kernels (`exlr8_dense_gpu.zig:36  Pipelines`).
pub struct Pipelines {
    pub project: [Pipeline; capacities.len()],
    pub narrow: [Pipeline; 3],
    pub decode: Pipeline,
}

const fn capacity_len() -> usize {
    exlr8_job::CAPACITIES.len()
}

impl Pipelines {
    /// Loads the dense projection, narrow and decode pipelines
    /// (`exlr8_dense_gpu.zig:42  load`).
    ///
    /// # Errors
    /// A Metal compile/load failure or [`Error::UnsupportedExlr8Pipeline`]
    /// when a projection kernel's SIMD width or thread bound disagrees.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let library = tensorfold_metal::pool(|| {
            Library::from_source(device, SOURCE, CompileOptions::mlx())
        })
        .map_err(Error::Compile)?;
        let mut project_vec = Vec::with_capacity(capacity_len());
        for r in exlr8_job::CAPACITIES {
            let name = format!("tf_exlr8_dense_{r}");
            let q = library
                .pipeline(device, &name, false)
                .map_err(Error::Compile)?;
            if q.simd_width() != 32 || q.max_threads() < 256 {
                return Err(Error::UnsupportedExlr8Pipeline);
            }
            project_vec.push(q);
        }
        let project: [Pipeline; capacity_len()] = project_vec
            .try_into()
            .map_err(|_| Error::UnsupportedExlr8Pipeline)?;
        let mut narrow_vec = Vec::with_capacity(3);
        for r in exlr8_job::CAPACITIES[..3].iter() {
            let name = format!("tf_exlr8_dense_narrow_{r}");
            narrow_vec.push(
                library
                    .pipeline(device, &name, false)
                    .map_err(Error::Compile)?,
            );
        }
        let narrow: [Pipeline; 3] = narrow_vec
            .try_into()
            .map_err(|_| Error::UnsupportedExlr8Pipeline)?;
        let decode = library
            .pipeline(device, "tf_exlr8_dense_decode", false)
            .map_err(Error::Compile)?;
        Ok(Pipelines {
            project,
            narrow,
            decode,
        })
    }
}

fn fits(r: &Ref, bytes: usize) -> Result<(), Error> {
    let len = r.buf.len();
    if r.off > len || bytes > len - r.off {
        return Err(Error::Exlr8ViewTooSmall);
    }
    Ok(())
}

fn span(rows: usize, stride: usize, tail: usize, elem: usize) -> Result<usize, Error> {
    rows.checked_sub(1)
        .and_then(|r| r.checked_mul(stride))
        .and_then(|v| v.checked_add(tail))
        .and_then(|v| v.checked_mul(elem))
        .ok_or(Error::Exlr8ViewTooSmall)
}

/// Every job's rows of x (fp32, `x_stride` apart) through its matrix into y
/// (`y_stride` apart, f32 or bf16)
/// (`exlr8_dense_gpu.zig:70  encodeProject`).
///
/// # Errors
/// [`Error::InvalidExlr8Rows`], [`Error::InvalidExlr8Jobs`] or
/// [`Error::Exlr8ViewTooSmall`].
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
) -> Result<(), Error> {
    if rows == 0 || rows > exlr8_job::MAX_ROWS {
        return Err(Error::InvalidExlr8Rows);
    }
    let groups_end = t
        .count
        .checked_mul(8)
        .and_then(|n| n.checked_add(t.groups_off));
    if t.count == 0 || groups_end.is_none_or(|end| t.groups.len() < end) {
        return Err(Error::InvalidExlr8Jobs);
    }
    fits(x, span(rows, x_stride, 128, 4)?)?;
    fits(y, span(rows, y_stride, 32, if y_f32 { 4 } else { 2 })?)?;
    if t.narrow && rows > narrow_rows {
        return Err(Error::InvalidExlr8Rows);
    }
    let cap = exlr8_job::capacity(rows);
    let pipeline = if t.narrow { &p.narrow[cap] } else { &p.project[cap] };
    e.set_pipeline(pipeline);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&t.weights, 0, 1);
    e.set_buffer(&t.jobs, 0, 2);
    e.set_buffer(&t.groups, t.groups_off, 3);
    let args = Rows {
        rows: rows as u32,
        x_stride: x_stride as u32,
        y_stride: y_stride as u32,
        y_f32: u32::from(y_f32),
    };
    e.set_value(&args, 4);
    e.set_buffer(&y.buf, y.off, 5);
    e.dispatch_groups((t.count as u64, 1, 1), (256, 1, 1));
    Ok(())
}

/// The first job's weights as fp32 rows (outs x ins), as the kernels decode
/// them, for checks against a reference
/// (`exlr8_dense_gpu.zig:85  encodeDecode`).
///
/// # Errors
/// [`Error::InvalidExlr8Jobs`] for zero dimensions or
/// [`Error::Exlr8ViewTooSmall`].
pub fn encode_decode(
    p: &Pipelines,
    e: &Encoder<'_>,
    weights: &Buffer,
    jobs: &Ref,
    j: &DenseJob,
    out: &Ref,
) -> Result<(), Error> {
    if j.ins == 0 || j.outs == 0 {
        return Err(Error::InvalidExlr8Jobs);
    }
    let bytes = (j.outs as usize)
        .checked_mul(j.ins as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(Error::Exlr8ViewTooSmall)?;
    fits(out, bytes)?;
    e.set_pipeline(&p.decode);
    e.set_buffer(weights, 0, 0);
    e.set_buffer(&jobs.buf, jobs.off, 1);
    e.set_buffer(&out.buf, out.off, 2);
    let blocks = (j.ins as usize).div_ceil(128);
    e.dispatch_groups((blocks as u64, j.outs as u64, 1), (32, 1, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the dense source embeds the codebook header, v4
    /// specification and every dense pipeline name (no GPU needed).
    #[test]
    fn the_source_carries_the_headers_and_every_dense_pipeline_name() {
        assert!(SOURCE.contains("tf_exlr8_dense_1"));
        assert!(SOURCE.contains("tf_exlr8_dense_16"));
        assert!(SOURCE.contains("tf_exlr8_dense_narrow_4"));
        assert!(SOURCE.contains("tf_exlr8_dense_decode"));
        assert!(SOURCE.contains("tf_e8_dense_v4"));
        assert!(SOURCE.contains("TF_EXLR8_DENSE(1, 4, tf_exlr8_dense_1)"));
        assert_eq!(narrow_rows, 4);
        assert_eq!(max_rows, 16);
        assert_eq!(capacities, [1, 2, 4, 8, 16]);
    }

    /// Port-added: the dense pipelines compile and fit their thread bounds on
    /// a Metal device (skips where none serves).
    #[test]
    fn metal_dense_pipelines_load_on_the_device() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the EXLR8 dense pipeline load test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).expect("the EXLR8 dense pipelines load");
        for q in &p.project {
            assert_eq!(q.simd_width(), 32);
            assert!(q.max_threads() >= 256);
        }
        assert!(p.narrow.iter().all(|q| q.max_threads() > 0));
        assert!(p.decode.max_threads() > 0);
    }
}
