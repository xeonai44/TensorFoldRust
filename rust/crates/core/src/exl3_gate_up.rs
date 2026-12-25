//! An expert's gate (w1) and up (w3) EXL3 projections of the same rows, then
//! DeepSeek V4.1's clamped SwiGLU.
//!
//! Port of `zig/src/core/exl3_gate_up.zig` (68 lines). The epilogue kernel is
//! part of the same combined `core_exl3_rows` source the projection loads.

use crate::exl3_projection as ex;
use tensorfold_metal::{CompileOptions, Device, Encoder, Library, Pipeline};

pub use crate::exl3_projection::Error;

/// The epilogue: both matrices' rotate_out, the clamped SwiGLU and its
/// act_quant round trip in one launch (upstream `exl3_gate_up.zig:9
/// Pipelines`).
pub struct Pipelines {
    pub swiglu: Pipeline,
}

impl Pipelines {
    /// Upstream: `exl3_gate_up.zig:12  pub fn load`.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let lib = Library::from_source(device, ex::SOURCE, CompileOptions::mlx())
            .map_err(Error::Compile)?;
        let swiglu = lib
            .pipeline(device, "tf_exl3_swiglu", false)
            .map_err(Error::Compile)?;
        if swiglu.simd_width() != 32 || swiglu.max_threads() < 32 {
            return Err(Error::UnsupportedExl3Simd);
        }
        Ok(Pipelines { swiglu })
    }
}

/// Scratch for one call: each matrix's rotated rows and fp32 sums (upstream
/// `exl3_gate_up.zig:25 scratchBytes`).
pub fn scratch_bytes(k: usize, n: usize, rows: usize) -> Result<usize, Error> {
    ex::scratch_bytes(k, n, rows)?
        .checked_mul(2)
        .ok_or(Error::Overflow)
}

/// y = bf16 SwiGLU of 1-16 contiguous rows' gate and up clamped as
/// `tf_dsv41_f_swiglu`, yq its act_quant; no alloc (upstream
/// `exl3_gate_up.zig:37 encode`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn encode(
    p: &ex::Pipelines,
    q: &Pipelines,
    e: &Encoder<'_>,
    gate: &ex::Matrix,
    up: &ex::Matrix,
    x: &ex::View,
    y: &ex::View,
    yq: &ex::View,
    scratch: &ex::View,
    r: &ex::Rows,
    limit: f32,
) -> Result<(), Error> {
    if gate.k != up.k || gate.n != up.n {
        return Err(Error::Exl3GateUpShape);
    }
    if r.count == 0
        || r.count > 16
        || r.routes.is_some()
        || r.input_ids.is_some()
        || r.output_ids.is_some()
        || r.output != ex::Output::Bf16
    {
        return Err(Error::InvalidExl3GateUpRows);
    }
    let half = scratch_bytes(gate.k, gate.n, r.count)?;
    let sg = scratch;
    let su_offset = scratch.offset.checked_add(half).ok_or(Error::Overflow)?;
    let su = ex::View {
        buffer: scratch.buffer.clone(),
        offset: su_offset,
    };
    let ag = ex::matrix_args(gate, x, y, sg, r)?;
    let au = ex::matrix_args(up, x, yq, &su, r)?;
    // each matrix's reads against the other's writes as well
    let _ = ex::matrix_args(gate, x, yq, &su, r)?;
    let _ = ex::matrix_args(up, x, y, sg, r)?;
    let yend = r
        .count
        .checked_sub(1)
        .ok_or(Error::Overflow)?
        .checked_mul(r.y_stride)
        .and_then(|v| v.checked_add(gate.n))
        .ok_or(Error::Overflow)?;
    let ybytes = yend.checked_mul(2).ok_or(Error::Overflow)?;
    ex::disjoint(y, ybytes, yq, ybytes)?;
    // the epilogue reads both sums while it writes y and yq, so neither output
    // may lie on the other matrix's scratch
    ex::disjoint(y, ybytes, &su, half)?;
    ex::disjoint(yq, ybytes, sg, half)?;
    ex::rotate_in(p, e, &ag, x, &gate.suh, sg, r, sg);
    ex::rotate_in(p, e, &au, x, &up.suh, &su, r, &su);
    e.barrier();
    ex::sums(p, e, &ag, &gate.trellis, sg, sg, sg);
    ex::sums(p, e, &au, &up.trellis, &su, &su, &su);
    e.barrier();
    e.set_pipeline(&q.swiglu);
    let g_sums = ex::sums_view(sg, &ag);
    let u_sums = ex::sums_view(&su, &au);
    let g_bias = gate.bias.as_ref().unwrap_or(&gate.svh);
    let u_bias = up.bias.as_ref().unwrap_or(&up.svh);
    ex::bind(e, &g_sums, 0);
    ex::bind(e, &u_sums, 1);
    ex::bind(e, &gate.svh, 2);
    ex::bind(e, &up.svh, 3);
    ex::bind(e, g_bias, 4);
    ex::bind(e, u_bias, 5);
    ex::bind(e, y, 6);
    ex::bind(e, yq, 7);
    e.set_value(&ag, 8);
    e.set_value(&au, 9);
    e.set_value(&limit, 10);
    e.dispatch_groups(((gate.n / 128) as u64, r.count as u64, 1), (32, 1, 1));
    e.barrier();
    Ok(())
}
