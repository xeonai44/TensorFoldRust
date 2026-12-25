//! EXLR8 prompt rows on the tensor units: trellis jobs (tiles decoded once for
//! 32 rows) and dense matrices, bf16 rows.
//!
//! Port of `zig/src/core/exlr8_prompt.zig` (87 lines) — macOS-gated. The two
//! libraries are built from the byte-identical `exlr8_*.metal` sources with
//! `nax.h` inlined by [`crate::frags::source`], as upstream's
//! `frags.source` does.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::CompileOptions;
use tensorfold_metal::{Device, Encoder, Library, Pipeline};

use crate::exlr8_dense_gpu as dg;
use crate::exlr8_job::{Job, Rows};
use crate::exlr8_projection::{Error, Ref, Tables};
use crate::frags;

/// The rows one job takes at most (its member list's length)
/// (`exlr8_prompt.zig:9  job_rows`).
pub const JOB_ROWS: usize = 32;

/// Upstream's lowercase spelling of [`JOB_ROWS`].
#[allow(non_upper_case_globals)]
pub const job_rows: usize = JOB_ROWS;

/// The trellis prompt library source: `exlr8_codebooks.h`,
/// `exlr8_projection.metal` and `exlr8_prompt.metal` (before `nax.h` is
/// inlined).
pub const PROMPT_SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exlr8_codebooks.h"),
    include_str!("../../../kernels/metal/core/exlr8_projection.metal"),
    include_str!("../../../kernels/metal/core/exlr8_prompt.metal"),
);

/// The dense prompt library source: `exlr8_codebooks.h`,
/// `exlr8_dense_v4.h`, `exlr8_dense.metal` and `exlr8_dense_prompt.metal`
/// (before `nax.h` is inlined).
pub const DENSE_PROMPT_SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exlr8_codebooks.h"),
    include_str!("../../../kernels/metal/core/exlr8_dense_v4.h"),
    include_str!("../../../kernels/metal/core/exlr8_dense.metal"),
    include_str!("../../../kernels/metal/core/exlr8_dense_prompt.metal"),
);

/// The compiled prompt kernels (`exlr8_prompt.zig:12  Pipelines`).
pub struct Pipelines {
    pub prompt: Pipeline,
    pub dense: Pipeline,
}

fn library(device: &Device, source: &str) -> Result<Library, Error> {
    let text = frags::source(device, source);
    Library::from_source(device, &text, CompileOptions::mlx()).map_err(Error::Compile)
}

impl Pipelines {
    /// Loads the trellis and dense prompt pipelines
    /// (`exlr8_prompt.zig:23  load`).
    ///
    /// # Errors
    /// A Metal compile/load failure or [`Error::UnsupportedExlr8Pipeline`]
    /// when the trellis prompt kernel's SIMD width or either thread bound
    /// disagrees.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        tensorfold_metal::pool(|| {
            let lt = library(device, PROMPT_SOURCE)?;
            let ld = library(device, DENSE_PROMPT_SOURCE)?;
            let p = lt
                .pipeline(device, "tf_exlr8_prompt", false)
                .map_err(Error::Compile)?;
            let d = ld
                .pipeline(device, "tf_exlr8_dense_prompt", false)
                .map_err(Error::Compile)?;
            if p.simd_width() != 32 || p.max_threads() < 256 || d.max_threads() < 64 {
                return Err(Error::UnsupportedExlr8Pipeline);
            }
            Ok(Pipelines { prompt: p, dense: d })
        })
    }
}

/// Row tiles a window of `rows` takes (`exlr8_prompt.zig:43  tiles`).
pub fn tiles(rows: usize) -> usize {
    rows.div_ceil(JOB_ROWS)
}

#[allow(clippy::too_many_arguments)] // upstream's shape
fn bind(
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
) {
    e.set_pipeline(&p.prompt);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&t.weights, 0, 1);
    e.set_buffer(&t.bases, 0, 2);
    e.set_buffer(&t.halves, 0, 3);
    e.set_buffer(&t.signs, 0, 4);
    e.set_buffer(&t.jobs, t.jobs_off, 5);
    let args = Rows {
        rows: rows as u32,
        x_stride: x_stride as u32,
        y_stride: y_stride as u32,
        y_f32: u32::from(y_f32),
    };
    e.set_value(&args, 6);
    e.set_buffer(&y.buf, y.off, 7);
    let fallback = Ref {
        buf: t.jobs.clone(),
        off: 0,
    };
    let m = members.unwrap_or(&fallback);
    e.set_buffer(&m.buf, m.off, 8);
}

/// `t.count` jobs over member rows (32 a job), or over the window's `rows` 32
/// at a time without members, x into y (`exlr8_prompt.zig:55  encode`).
///
/// # Errors
/// [`Error::InvalidExlr8Jobs`] for no jobs, no rows or a short job buffer.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode(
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
    let jobs_end = t
        .count
        .checked_mul(std::mem::size_of::<Job>())
        .and_then(|n| n.checked_add(t.jobs_off));
    if t.count == 0 || rows == 0 || jobs_end.is_none_or(|end| t.jobs.len() < end) {
        return Err(Error::InvalidExlr8Jobs);
    }
    bind(p, e, x, t, y, rows, x_stride, y_stride, y_f32, members);
    let height = if members.is_none() {
        tiles(rows) as u64
    } else {
        1
    };
    e.dispatch_groups((t.count as u64, height, 1), (256, 1, 1));
    Ok(())
}

/// `encode` over member jobs with the job count read on the GPU (three u32 at
/// `args`) (`exlr8_prompt.zig:65  encodeIndirect`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_indirect(
    p: &Pipelines,
    e: &Encoder<'_>,
    x: &Ref,
    t: &Tables,
    y: &Ref,
    x_stride: usize,
    y_stride: usize,
    y_f32: bool,
    members: &Ref,
    args: &Ref,
) {
    bind(
        p,
        e,
        x,
        t,
        y,
        JOB_ROWS,
        x_stride,
        y_stride,
        y_f32,
        Some(members),
    );
    e.dispatch_indirect(&args.buf, args.off, [256, 1, 1]);
}

/// Row-stored matrices (any format but fp32) over the window's `rows`, 32
/// outputs and 32 rows a threadgroup
/// (`exlr8_prompt.zig:72  encodeDense`).
///
/// # Errors
/// [`Error::InvalidExlr8Rows`] for no rows or no dense jobs.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_dense(
    p: &Pipelines,
    e: &Encoder<'_>,
    x: &Ref,
    t: &dg::Tables,
    y: &Ref,
    rows: usize,
    x_stride: usize,
    y_stride: usize,
    y_f32: bool,
) -> Result<(), Error> {
    if rows == 0 || t.count == 0 {
        return Err(Error::InvalidExlr8Rows);
    }
    e.set_pipeline(&p.dense);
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
    e.dispatch_groups((t.count as u64, tiles(rows) as u64, 1), (64, 1, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: job rows, tile rounding, and both embedded library sources
    /// carry their expected kernel names and headers (no GPU needed).
    #[test]
    fn tiles_and_sources_are_embedded() {
        assert_eq!(job_rows, 32);
        assert_eq!(tiles(0), 0);
        assert_eq!(tiles(1), 1);
        assert_eq!(tiles(32), 1);
        assert_eq!(tiles(33), 2);
        assert_eq!(tiles(96), 3);
        assert!(PROMPT_SOURCE.contains("tf_exlr8_prompt"));
        assert!(PROMPT_SOURCE.contains("tf_exlr8_rotate"));
        assert!(DENSE_PROMPT_SOURCE.contains("tf_exlr8_dense_prompt"));
        assert!(DENSE_PROMPT_SOURCE.contains("tf_exlr8_dense_1"));
        assert!(DENSE_PROMPT_SOURCE.contains("tf_e8_dense_v4"));
    }

    /// Port-added: the prompt pipelines compile on a Metal device and satisfy
    /// their thread bounds (skips where none serves).
    #[test]
    fn metal_prompt_pipelines_load_on_the_device() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the EXLR8 prompt pipeline load test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).expect("the EXLR8 prompt pipelines load");
        assert_eq!(p.prompt.simd_width(), 32);
        assert!(p.prompt.max_threads() >= 256);
        assert!(p.dense.max_threads() >= 64);
    }
}
