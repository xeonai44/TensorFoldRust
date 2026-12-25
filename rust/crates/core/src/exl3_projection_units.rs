//! EXL3 Metal rotation, indexed units and staged pipeline encoding helpers.
//!
//! Port of `zig/src/core/exl3_projection_units.zig` (244 lines). The views are
//! the root module's owning [`View`]s; `anytype` encoders in upstream's
//! `stagesOn` become the safe [`Encoder`] wrapper.

use crate::exl3_projection::{
    Args, Error, Experts, Matrix, Middle, Output, Pipelines, ROW_GROUPS, Rows, ScaleFormat,
    UNITS_ACTIVE_WORD, UnitsArgs, View, bind, check, descriptors_aligned4, readonly, rotated_bytes,
    rows_args, rows_group, scratch_bytes, shape, sums_view as root_sums_view,
};
use tensorfold_metal::{Buffer, Encoder, Pipeline};

fn as_u32(v: usize) -> Result<u32, Error> {
    u32::try_from(v).map_err(|_| Error::Overflow)
}

fn as_u64(v: usize) -> Result<u64, Error> {
    u64::try_from(v).map_err(|_| Error::Overflow)
}

fn scale_bytes(len: usize, format: ScaleFormat) -> Result<usize, Error> {
    let bytes = len.checked_mul(2).ok_or(Error::Overflow)?;
    Ok(bytes
        / if format == ScaleFormat::PackedSigns {
            16
        } else {
            1
        })
}

fn ybytes_for(rows: usize, stride: usize, n: usize, output: Output) -> Result<usize, Error> {
    let count = rows.checked_sub(1).ok_or(Error::Overflow)?;
    let end = count
        .checked_mul(stride)
        .and_then(|v| v.checked_add(n))
        .ok_or(Error::Overflow)?;
    end.checked_mul(if output == Output::F32 { 4 } else { 2 })
        .ok_or(Error::Overflow)
}

fn descriptor_bytes(count: usize) -> Result<usize, Error> {
    count
        .checked_mul(std::mem::size_of::<crate::exl3_projection::ExpertDescriptor>())
        .ok_or(Error::Overflow)
}

/// The rotate-in stage alone for experts that all share one input scale.
///
/// Upstream: `exl3_projection_units.zig:37  pub fn encodeRotateShared`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_rotate_shared(
    p: &Pipelines,
    e: &Encoder<'_>,
    su: &View,
    su_signs: bool,
    x: &View,
    rotated: &View,
    k: usize,
    pairs: usize,
    repeat: usize,
    x_stride: usize,
) -> Result<(), Error> {
    if k == 0 || k % 128 != 0 || pairs == 0 || repeat == 0 || pairs % repeat != 0 || x_stride < k {
        return Err(Error::InvalidExl3Rows);
    }
    check(rotated, rotated_bytes(k, pairs)?, 2)?;
    let xrows = pairs / repeat;
    let xend = xrows
        .checked_sub(1)
        .ok_or(Error::Overflow)?
        .checked_mul(x_stride)
        .and_then(|v| v.checked_add(k))
        .ok_or(Error::Overflow)?;
    let xbytes = xend.checked_mul(2).ok_or(Error::Overflow)?;
    check(x, xbytes, 2)?;
    check(
        su,
        scale_bytes(
            k,
            if su_signs {
                ScaleFormat::PackedSigns
            } else {
                ScaleFormat::F16
            },
        )?,
        2,
    )?;
    let args = Args {
        k: as_u32(k)?,
        n: as_u32(k)?,
        rows: as_u32(pairs)?,
        halves: 0,
        codebook: 0,
        su_signs: u32::from(su_signs),
        sv_signs: 0,
        has_bias: 0,
        output_f32: 0,
        input_ids: 0,
        output_ids: 0,
        routed: 0,
        expert_id: 0,
        repeat: as_u32(repeat)?,
        indexed: 0,
        experts: 0,
        x_stride: as_u64(x_stride)?,
        y_stride: as_u64(k)?,
        tile_k_stride: 0,
        tile_n_stride: 0,
    };
    e.set_pipeline(&p.rotate_in);
    bind(e, x, 0);
    bind(e, su, 1);
    bind(e, rotated, 2);
    e.set_value(&args, 3);
    bind(e, rotated, 4);
    bind(e, rotated, 5);
    bind(e, rotated, 6);
    e.dispatch_groups(((k / 128) as u64, pairs as u64, 1), (32, 1, 1));
    Ok(())
}

/// Indexed per-expert input rotation into `rotated` without a trailing
/// barrier, for concurrent overlap (upstream `exl3_projection_units.zig:74
/// encodeRotateIndexed`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_rotate_indexed(
    p: &Pipelines,
    e: &Encoder<'_>,
    experts: &Experts,
    x: &View,
    ids: &View,
    rotated: &View,
    rows: usize,
    repeat: usize,
    x_stride: usize,
) -> Result<(), Error> {
    if rows == 0 || repeat == 0 || experts.count == 0 || experts.count > u32::MAX as usize {
        return Err(Error::InvalidExl3Experts);
    }
    if experts.k == 0 || experts.k % 128 != 0 || x_stride < experts.k {
        return Err(Error::InvalidExl3Shape);
    }
    let xrows = (rows - 1) / repeat;
    let xend = xrows
        .checked_mul(x_stride)
        .and_then(|v| v.checked_add(experts.k))
        .ok_or(Error::Overflow)?;
    let xbytes = xend.checked_mul(2).ok_or(Error::Overflow)?;
    check(x, xbytes, 2)?;
    let id_bytes = rows.checked_mul(4).ok_or(Error::Overflow)?;
    check(ids, id_bytes, 4)?;
    let rotated_bytes_need = rows
        .checked_mul(experts.k)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::Overflow)?;
    check(rotated, rotated_bytes_need, 16)?;
    check(&experts.descriptors, descriptor_bytes(experts.count)?, 8)?;
    let args = Args {
        k: as_u32(experts.k)?,
        n: as_u32(experts.n)?,
        rows: as_u32(rows)?,
        halves: 0,
        codebook: 0,
        su_signs: 0,
        sv_signs: 0,
        has_bias: 0,
        output_f32: 0,
        x_stride: as_u64(x_stride)?,
        y_stride: as_u64(experts.n)?,
        input_ids: 0,
        output_ids: 0,
        routed: 1,
        repeat: as_u32(repeat)?,
        expert_id: 0,
        indexed: 1,
        experts: as_u32(experts.count)?,
        tile_k_stride: 0,
        tile_n_stride: 0,
    };
    e.set_pipeline(&p.rotate_in);
    bind(e, x, 0);
    bind(e, rotated, 1);
    bind(e, rotated, 2);
    e.set_value(&args, 3);
    bind(e, rotated, 4);
    bind(e, ids, 5);
    bind(e, &experts.descriptors, 6);
    e.dispatch_groups(((args.k / 128) as u64, args.rows as u64, 1), (32, 1, 1));
    Ok(())
}

/// One tensor-unit grouped projection (upstream
/// `exl3_projection.zig:429 UnitsLaunch`).
#[derive(Clone)]
pub struct UnitsLaunch {
    pub pipeline: Pipeline,
    pub counts: View,
    pub members: View,
    pub meta: Buffer,
    pub arg_word: u32,
    pub cap: u32,
    pub experts: u32,
    /// Byte offset added to the sums plane's base.
    pub sums_shift: usize,
    /// false skips the rotate-out stage: the caller's fused epilogue consumes the fp32 sums.
    pub rotate_out: bool,
    /// false skips the rotate-in stage: the caller already wrote the rotated rows (encodeRotateShared).
    pub rotate_in: bool,
    /// false leaves the launch without trailing barriers.
    pub barriers: bool,
    /// Byte offset of the rotated-input plane past the scratch base (a second plane for a projection whose rotation is split).
    pub x_shift: usize,
    /// Active/work word offset inside `meta` (defaults to units_active_word; W3 uses units_w3_work_word).
    pub active_word: u32,
    /// Pair-to-X-row divisor (1 = pair-indexed; topk = row-indexed hoisted X).
    pub x_row_div: u32,
    /// Threads per threadgroup for indirect dispatch (256 default; 128 for V3 4KB, 32 for V3 0-TG).
    pub threads: usize,
}

impl UnitsLaunch {
    /// The seven required fields, with upstream's defaults for the rest.
    #[allow(clippy::too_many_arguments)] // upstream's seven required fields
    pub fn new(
        pipeline: Pipeline,
        counts: View,
        members: View,
        meta: Buffer,
        arg_word: u32,
        cap: u32,
        experts: u32,
    ) -> UnitsLaunch {
        UnitsLaunch {
            pipeline,
            counts,
            members,
            meta,
            arg_word,
            cap,
            experts,
            sums_shift: 0,
            rotate_out: true,
            rotate_in: true,
            barriers: true,
            x_shift: 0,
            active_word: UNITS_ACTIVE_WORD,
            x_row_div: 1,
            threads: 256,
        }
    }
}

/// The tensor-unit grouped matmul for decode-routed rows (upstream
/// `exl3_projection_units.zig:90 encodeUnitsIndexed`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode_units_indexed(
    p: &Pipelines,
    e: &Encoder<'_>,
    experts: &Experts,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
    units: &UnitsLaunch,
) -> Result<(), Error> {
    if r.routes.is_none() || experts.count == 0 || experts.count > u32::MAX as usize {
        return Err(Error::InvalidExl3Experts);
    }
    if r.grouped && (r.input_ids.is_none() || r.output_ids.is_none() || r.count % 8 != 0) {
        return Err(Error::InvalidExl3GroupedRows);
    }
    if units.cap == 0 || units.experts as usize != experts.count {
        return Err(Error::InvalidExl3Experts);
    }
    shape(experts.k, experts.n)?;
    check(&experts.descriptors, descriptor_bytes(experts.count)?, 8)?;
    check(
        &units.counts,
        experts
            .count
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(Error::Overflow)?,
        std::mem::size_of::<u32>(),
    )?;
    let members_bytes = experts
        .count
        .checked_mul(units.cap as usize)
        .and_then(|v| v.checked_mul(std::mem::size_of::<u32>()))
        .ok_or(Error::Overflow)?;
    check(&units.members, members_bytes, std::mem::size_of::<u32>())?;
    if (units.arg_word as usize)
        .checked_mul(4)
        .and_then(|v| v.checked_add(12))
        .ok_or(Error::Overflow)?
        > units.meta.len()
    {
        return Err(Error::InvalidExl3View);
    }
    if !descriptors_aligned4(experts) {
        return Err(Error::Exl3UnitsUnaligned);
    }
    let mut a = rows_args(experts.k, experts.n, r, x, y, scratch)?;
    let yrows = if r.output_ids.is_some() {
        r.output_rows
    } else {
        r.count
    };
    let ybytes = ybytes_for(yrows, r.y_stride, experts.n, r.output)?;
    let min_scratch = scratch_bytes(experts.k, experts.n, r.count)?;
    readonly(
        &experts.descriptors,
        descriptor_bytes(experts.count)?,
        y,
        ybytes,
        scratch,
        min_scratch,
    )?;
    // The shifted second sums plane extends past the per-projection minimum.
    let shifted = min_scratch
        .checked_add(units.sums_shift)
        .ok_or(Error::Overflow)?;
    check(scratch, shifted, 16)?;
    a.indexed = if r.grouped { 2 } else { 1 };
    a.experts = as_u32(experts.count)?;
    stages(
        p,
        e,
        &a,
        scratch,
        scratch,
        scratch,
        scratch,
        &experts.descriptors,
        x,
        y,
        scratch,
        r,
        &Middle::Units(units.clone()),
    );
    Ok(())
}

/// Upstream: `exl3_projection_units.zig:112  pub fn matrixWrites`.
pub fn matrix_writes(
    m: &Matrix,
    storage_bytes: usize,
    y: &View,
    scratch: &View,
    r: &Rows,
) -> Result<(), Error> {
    let yrows = if r.output_ids.is_some() {
        r.output_rows
    } else {
        r.count
    };
    let ybytes = ybytes_for(yrows, r.y_stride, m.n, r.output)?;
    let scratch_bytes = scratch_bytes(m.k, m.n, r.count)?;
    readonly(&m.trellis, storage_bytes, y, ybytes, scratch, scratch_bytes)?;
    readonly(
        &m.suh,
        scale_bytes(m.k, m.suh_format)?,
        y,
        ybytes,
        scratch,
        scratch_bytes,
    )?;
    readonly(
        &m.svh,
        scale_bytes(m.n, m.svh_format)?,
        y,
        ybytes,
        scratch,
        scratch_bytes,
    )?;
    if let Some(b) = &m.bias {
        let bias_bytes = m.n.checked_mul(2).ok_or(Error::Overflow)?;
        readonly(b, bias_bytes, y, ybytes, scratch, scratch_bytes)?;
    }
    Ok(())
}

/// The fp32 sums' place in a call's scratch, after its rotated rows
/// (upstream `exl3_projection_units.zig:123 sumsView`).
pub fn sums_view(scratch: &View, a: &Args) -> View {
    let rotated = a.rows as usize * a.k as usize * 2;
    View {
        buffer: scratch.buffer.clone(),
        offset: scratch.offset + rotated.next_multiple_of(16),
    }
}

/// The rows of x times su through the normalized Hadamard into the scratch's
/// fp16 rotated rows (upstream `exl3_projection_units.zig:128 rotateIn`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn rotate_in(
    p: &Pipelines,
    e: &Encoder<'_>,
    a: &Args,
    x: &View,
    su: &View,
    scratch: &View,
    r: &Rows,
    descriptors: &View,
) {
    e.set_pipeline(&p.rotate_in);
    bind(e, x, 0);
    bind(e, su, 1);
    bind(e, scratch, 2);
    e.set_value(a, 3);
    bind(e, r.input_ids.as_ref().unwrap_or(scratch), 4);
    let routes = r.routes.as_ref().map(|v| &v.ids).unwrap_or(scratch);
    bind(e, routes, 5);
    bind(e, descriptors, 6);
    e.dispatch_groups(((a.k / 128) as u64, a.rows as u64, 1), (32, 1, 1));
}

/// The fp32 sums of a call's rotated rows times its trellis: one row, `rows`,
/// the prefill kernel or `matmul` (upstream `exl3_projection_units.zig:141
/// sums`).
pub fn sums(
    p: &Pipelines,
    e: &Encoder<'_>,
    a: &Args,
    trellis: &View,
    scratch: &View,
    routes: &View,
    descriptors: &View,
) {
    let shared = p.prefill.is_some() && a.rows >= 32 && a.indexed == 0 && a.routed == 0;
    let one = p.row.is_some() && a.rows == 1 && a.indexed == 0 && a.routed == 0;
    let many = a.indexed == 0 && a.routed == 0 && p.takes_rows(a.n as usize, a.rows as usize);
    let pipeline = if one {
        p.row.as_ref().unwrap()
    } else if many {
        &p.rows.as_ref().unwrap()[rows_group(a.rows as usize)]
    } else if shared {
        p.prefill.as_ref().unwrap()
    } else {
        &p.matmul
    };
    e.set_pipeline(pipeline);
    bind(e, scratch, 0);
    bind(e, trellis, 1);
    let sums = root_sums_view(scratch, a);
    bind(e, &sums, 2);
    e.set_value(a, 3);
    bind(e, routes, 4);
    bind(e, descriptors, 5);
    let group_rows: usize = if shared { 32 } else { 8 };
    if one {
        e.dispatch_groups(((a.n / 32) as u64, 1, 1), (32, 1, 1));
    } else if many {
        let (width, height) =
            ROW_GROUPS[rows_group(a.rows as usize)].groups(a.n as usize, a.rows as usize);
        e.dispatch_groups((width as u64, height as u64, 1), (32, 1, 1));
    } else {
        let height = if a.indexed == 1 {
            a.rows as usize
        } else {
            (a.rows as usize).div_ceil(group_rows)
        };
        e.dispatch_groups(
            ((a.n / 16) as u64, height as u64, 1),
            (if shared { 128 } else { 32 }, 1, 1),
        );
    }
}

/// Upstream: `exl3_projection_units.zig:163  pub fn stages`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn stages(
    p: &Pipelines,
    e: &Encoder<'_>,
    a: &Args,
    trellis: &View,
    su: &View,
    sv: &View,
    bias: &View,
    descriptors: &View,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
    middle: &Middle,
) {
    stages_on(
        p,
        e,
        a,
        trellis,
        su,
        sv,
        bias,
        descriptors,
        x,
        y,
        scratch,
        r,
        middle,
    );
}

/// Upstream: `exl3_projection_units.zig:167  pub fn stagesOn`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn stages_on(
    p: &Pipelines,
    e: &Encoder<'_>,
    a: &Args,
    trellis: &View,
    su: &View,
    sv: &View,
    bias: &View,
    descriptors: &View,
    x: &View,
    y: &View,
    scratch: &View,
    r: &Rows,
    middle: &Middle,
) {
    let mut sums_view = root_sums_view(scratch, a);
    if let Middle::Units(u) = middle {
        sums_view.offset = sums_view.offset.saturating_add(u.sums_shift);
    }
    let routes = r.routes.as_ref().map(|v| &v.ids).unwrap_or(scratch);
    let do_rotate_in = match middle {
        Middle::Units(u) => u.rotate_in,
        Middle::Indexed(_) => true,
    };
    if do_rotate_in {
        e.set_pipeline(&p.rotate_in);
        bind(e, x, 0);
        bind(e, su, 1);
        bind(e, scratch, 2);
        e.set_value(a, 3);
        bind(e, r.input_ids.as_ref().unwrap_or(scratch), 4);
        bind(e, routes, 5);
        bind(e, descriptors, 6);
        e.dispatch_groups(((a.k / 128) as u64, a.rows as u64, 1), (32, 1, 1));
        e.barrier();
    }
    match middle {
        Middle::Indexed(aligned4) => {
            let shared = p.prefill.is_some() && a.rows >= 32 && a.indexed == 0 && a.routed == 0;
            let one = p.row.is_some() && a.rows == 1 && a.indexed == 0 && a.routed == 0;
            let many =
                a.indexed == 0 && a.routed == 0 && p.takes_rows(a.n as usize, a.rows as usize);
            let wide =
                !shared && !one && !many && a.indexed == 1 && p.route32.is_some() && *aligned4;
            let pipeline = if one {
                p.row.as_ref().unwrap()
            } else if many {
                &p.rows.as_ref().unwrap()[rows_group(a.rows as usize)]
            } else if shared {
                p.prefill.as_ref().unwrap()
            } else if wide {
                p.route32.as_ref().unwrap()
            } else {
                &p.matmul
            };
            e.set_pipeline(pipeline);
            bind(e, scratch, 0);
            bind(e, trellis, 1);
            bind(e, &sums_view, 2);
            e.set_value(a, 3);
            bind(e, routes, 4);
            bind(e, descriptors, 5);
            if wide {
                let lut = View::whole(&p.lut);
                bind(e, &lut, 6);
            }
            let group_rows: usize = if shared { 32 } else { 8 };
            if one {
                e.dispatch_groups(((a.n / 32) as u64, 1, 1), (32, 1, 1));
            } else if many {
                let (width, height) =
                    ROW_GROUPS[rows_group(a.rows as usize)].groups(a.n as usize, a.rows as usize);
                e.dispatch_groups((width as u64, height as u64, 1), (32, 1, 1));
            } else {
                let width = if wide { a.n / 32 } else { a.n / 16 };
                let height = if a.indexed == 1 {
                    a.rows as usize
                } else {
                    (a.rows as usize).div_ceil(group_rows)
                };
                e.dispatch_groups(
                    (width as u64, height as u64, 1),
                    (if shared { 128 } else { 32 }, 1, 1),
                );
            }
        }
        Middle::Units(u) => {
            e.set_pipeline(&u.pipeline);
            let shifted_x = View {
                buffer: scratch.buffer.clone(),
                offset: scratch.offset.saturating_add(u.x_shift),
            };
            bind(e, &shifted_x, 0);
            let lut = View::whole(&p.lut);
            bind(e, &lut, 1);
            bind(e, descriptors, 2);
            bind(e, &u.counts, 3);
            bind(e, &u.members, 4);
            e.set_buffer(
                &u.meta,
                (u.active_word as usize) * std::mem::size_of::<u32>(),
                5,
            );
            bind(e, &sums_view, 6);
            let experts_word = u.experts
                | if u.x_row_div > 1 {
                    u.x_row_div << 16
                } else {
                    0
                };
            e.set_value(
                &UnitsArgs {
                    k: a.k,
                    n: a.n,
                    cap: u.cap,
                    experts: experts_word,
                },
                7,
            );
            e.dispatch_indirect(
                &u.meta,
                (u.arg_word as usize) * std::mem::size_of::<u32>(),
                [u.threads, 1, 1],
            );
        }
    }
    let trail = match middle {
        Middle::Units(u) => u.barriers,
        Middle::Indexed(_) => true,
    };
    let emit_out = match middle {
        Middle::Units(u) => u.rotate_out,
        Middle::Indexed(_) => true,
    };
    if emit_out {
        e.barrier();
        e.set_pipeline(&p.rotate_out);
        bind(e, &sums_view, 0);
        bind(e, sv, 1);
        bind(e, bias, 2);
        bind(e, y, 3);
        e.set_value(a, 4);
        bind(e, r.output_ids.as_ref().unwrap_or(scratch), 5);
        bind(e, routes, 6);
        bind(e, descriptors, 7);
        e.dispatch_groups(((a.n / 128) as u64, a.rows as u64, 1), (32, 1, 1));
    }
    if trail {
        e.barrier();
    }
}
