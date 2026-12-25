//! A lane projection's compile: Metal source to its pipelines, sized by
//! `capacity`; a Myelin compile captures errors.
//!
//! Port of `zig/src/core/lane_compile.zig` (34 lines). The allocator and the
//! Zig `Capture` out-pointers become an owned-borrow `Capture<'a>`; a compile
//! failure carries no Metal text unless captured, as upstream's quiet branch.

#![cfg(target_os = "macos")]

use tensorfold_metal::{
    Buffer, CompileOptions, Device, Library, MTLResourceOptions, Pipeline,
};

use crate::lane_projection as lane;

/// A Myelin schedule (`lane_projection_myelin.zig`); main's kernels compile at
/// the default.
///
/// Upstream: `lane_compile.zig:6  pub const Schedule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub row_mult: u8,
    pub tile_mult: u8,
    pub sg_m: u8,
}

impl Default for Schedule {
    fn default() -> Schedule {
        Schedule {
            row_mult: 1,
            tile_mult: 1,
            sg_m: 1,
        }
    }
}

/// Where a failed compile's Metal error text goes; None logs it as main does.
///
/// Upstream: `lane_compile.zig:8  pub const Capture`.
pub struct Capture<'a> {
    pub buf: &'a mut [u8],
    pub len: &'a mut usize,
}

fn capture_text(log: &mut Option<Capture<'_>>, text: &str) {
    if let Some(c) = log.as_mut() {
        let n = text.len().min(c.buf.len());
        c.buf[..n].copy_from_slice(&text.as_bytes()[..n]);
        *c.len = n;
    }
}

fn make_library(
    device: &Device,
    text: &str,
    log: &mut Option<Capture<'_>>,
) -> Result<Library, lane::Error> {
    match log.as_mut() {
        Some(c) => Library::from_source_with_log(
            device,
            text,
            CompileOptions::mlx(),
            c.buf,
            c.len,
        )
        .map_err(|_| lane::Error::GpuFailed),
        None => Library::from_source(device, text, CompileOptions::mlx())
            .map_err(|_| lane::Error::GpuFailed),
    }
}

fn make_pipeline(
    device: &Device,
    lib: &Library,
    name: &str,
    log: &mut Option<Capture<'_>>,
) -> Result<Pipeline, lane::Error> {
    match log.as_mut() {
        Some(c) => Pipeline::init_with_log(device, lib, name, false, c.buf, c.len)
            .map_err(|_| lane::Error::GpuFailed),
        None => lib
            .pipeline(device, name, false)
            .map_err(|_| lane::Error::GpuFailed),
    }
}

/// Upstream: `lane_compile.zig:11  pub fn projection`.
pub fn projection(
    device: &Device,
    l: &lane::Layout<'_>,
    text: &str,
    capacity: usize,
    sched: Schedule,
    mut log: Option<Capture<'_>>,
) -> Result<lane::Projection, lane::Error> {
    let adapted = crate::frags::source(device, text);
    let lib = make_library(device, &adapted, &mut log)?;
    let p = make_pipeline(
        device,
        &lib,
        if l.reg {
            "tf_lane_reg"
        } else if l.cooperative {
            "tf_lane_pair"
        } else {
            "tf_lane"
        },
        &mut log,
    )?;
    let need = l.sk
        * sched.sg_m as usize
        * if l.cooperative { 64 } else { 32 };
    if p.simd_width() != 32 || p.max_threads() < need {
        capture_text(
            &mut log,
            &format!(
                "pipeline maxThreads ({}) below the threadgroup's {need}",
                p.max_threads()
            ),
        );
        return Err(lane::Error::UnsupportedPipelineShape);
    }
    let mut sums_pipe: Option<Pipeline> = None;
    let mut sums_buffer: Option<Buffer> = None;
    if l.precompute_sums {
        sums_pipe = Some(make_pipeline(device, &lib, "tf_lane_sums", &mut log)?);
        sums_buffer = Some(device.buffer_with_options(
            capacity * (l.k / l.format.group) * 4,
            MTLResourceOptions::StorageModeShared
                | MTLResourceOptions::HazardTrackingModeUntracked,
        ));
    }
    Ok(lane::Projection {
        pipe: p,
        external_sums: l.precompute_sums
            && l.format.bits == 8
            && l.format.group == 64
            && !l.cooperative,
        n: l.n,
        k: l.k,
        group_count: l.k / l.format.group,
        weight_bytes: l.weight_words() * 4,
        metadata_bytes: l.metadata_elements() * 2,
        output_bytes: if l.output == lane::Output::F32 { 4 } else { 2 },
        y_stride: l.y_stride.unwrap_or(l.n),
        tile_count: l.tiles(),
        sk: l.sk,
        sums_pipe,
        sums_buffer,
        threads_per_slice: if l.cooperative { 64 } else { 32 },
        reg: l.reg,
        cooperative: l.cooperative,
        inline_sums: l.reg && l.inline_sums,
        max_rows: capacity as u32,
        row_mult: sched.row_mult,
        tile_mult: sched.tile_mult,
        sg_m: sched.sg_m,
    })
}
