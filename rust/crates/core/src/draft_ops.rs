//! Borrowed BF16 draft primitives encode into caller-owned command
//! buffers with explicit rounding boundaries.
//!
//! Port of `zig/src/core/draft_ops.zig` (139 lines) — the DFlash2 drafter's
//! five primitives over the byte-identical kernels. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

/// Why a draft primitive's shape, buffer or alias refused (upstream
/// draft_ops.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadDraftShape,
    BadDraftBuffer,
    DraftAlias,
    DraftOpsGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadDraftShape => "the draft primitive's shape is unsupported",
            Error::BadDraftBuffer => "a draft buffer view is short or misaligned",
            Error::DraftAlias => "the primitive's input and output overlap",
            Error::DraftOpsGpu => "the draft primitives' pipelines refused to compile",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The byte-identical kernels (upstream draft_ops_sources.zig's embed).
const SOURCE: &str = include_str!("../../../kernels/metal/core/draft_ops.metal");

/// A borrowed buffer reference (upstream draft_ops.zig:5  Ref).
#[derive(Clone, Copy)]
pub struct Ref<'a> {
    pub buf: &'a Buffer,
    pub off: usize,
}

/// The row-parallel linear (upstream draft_ops.zig:7  Linear; the C
/// layout).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Linear {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub x_stride: u32,
    pub w_stride: u32,
    pub y_stride: u32,
}

/// The head-grouped rms norm (upstream draft_ops.zig:8  Norm).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Norm {
    pub rows: u32,
    pub heads: u32,
    pub dim: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub round_normalized: u32,
    pub eps: f32,
}

impl Norm {
    /// The defaults upstream's record carries (round_normalized 1, eps
    /// 1e-6).
    pub fn new(
        rows: u32,
        heads: u32,
        dim: u32,
        x_stride: u32,
        y_stride: u32,
    ) -> Norm {
        Norm { rows, heads, dim, x_stride, y_stride, round_normalized: 1, eps: 1e-6 }
    }
}

/// The dynamic depthwise conv (upstream draft_ops.zig:9  Conv).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Conv {
    pub rows: u32,
    pub width: u32,
    pub group: u32,
    pub block: u32,
    pub branch: u32,
    pub residual: u32,
    pub x_stride: u32,
    pub dynamic_stride: u32,
    pub y_stride: u32,
    pub rounding: u32,
}

impl Conv {
    /// The defaults upstream's record carries (group 16, block 8).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rows: u32,
        width: u32,
        branch: u32,
        residual: u32,
        x_stride: u32,
        dynamic_stride: u32,
        y_stride: u32,
    ) -> Conv {
        Conv {
            rows,
            width,
            group: 16,
            block: 8,
            branch,
            residual,
            x_stride,
            dynamic_stride,
            y_stride,
            rounding: 0,
        }
    }
}

/// The rotary embed (upstream draft_ops.zig:10  Rope).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Rope {
    pub rows: u32,
    pub heads: u32,
    pub dim: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub theta: f32,
}

impl Rope {
    /// The defaults upstream's record carries (theta 1e7).
    pub fn new(rows: u32, heads: u32, dim: u32, x_stride: u32, y_stride: u32) -> Rope {
        Rope { rows, heads, dim, x_stride, y_stride, theta: 10000000.0 }
    }
}

/// The swiglu activation (upstream draft_ops.zig:11  Activation).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Activation {
    pub rows: u32,
    pub width: u32,
    pub gate_stride: u32,
    pub up_stride: u32,
    pub y_stride: u32,
    pub rounding: u32,
}

impl Activation {
    /// The defaults upstream's record carries (rounding 0).
    pub fn new(rows: u32, width: u32, gate_stride: u32, up_stride: u32, y_stride: u32) -> Activation {
        Activation { rows, width, gate_stride, up_stride, y_stride, rounding: 0 }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Linear = 0,
    Norm = 1,
    Conv = 2,
    Rope = 3,
    Swiglu = 4,
}

/// The five pipelines (upstream draft_ops.zig:13  Ops).
pub struct Ops {
    pipes: [Pipeline; 5],
}

impl Ops {
    pub fn init(device: &Device) -> Result<Ops, Error> {
        let lib = Library::from_source(device, SOURCE, CompileOptions::mlx())
            .map_err(|_| Error::DraftOpsGpu)?;
        let names = [
            "tf_bf16_linear",
            "tf_draft_rms",
            "tf_dynamic_conv2",
            "tf_full_rope",
            "tf_draft_swiglu",
        ];
        let mut pipes: Vec<Pipeline> = Vec::with_capacity(5);
        for name in names {
            pipes.push(lib.pipeline(device, name, false).map_err(|_| Error::DraftOpsGpu)?);
        }
        Ok(Ops { pipes: pipes.try_into().unwrap_or_else(|_| unreachable!("five names")) })
    }

    /// The row-parallel linear (upstream draft_ops.zig:22  linear).
    pub fn linear(
        &self,
        e: &Encoder<'_>,
        x: &Ref<'_>,
        weight: &Ref<'_>,
        out: &Ref<'_>,
        p: &Linear,
    ) -> Result<(), Error> {
        check_linear(p)?;
        let xb = span(p.rows, p.x_stride, p.k)?;
        let wb = span(p.n, p.w_stride, p.k)?;
        let yb = span(p.rows, p.y_stride, p.n)?;
        refs(out, yb, &[(x, xb), (weight, wb)])?;
        e.set_pipeline(&self.pipes[Kind::Linear as usize]);
        e.set_buffer(x.buf, x.off, 0);
        e.set_buffer(weight.buf, weight.off, 1);
        e.set_value(p, 2);
        e.set_buffer(out.buf, out.off, 3);
        e.dispatch_groups((p.n.div_ceil(8) as u64, p.rows as u64, 1), (256, 1, 1));
        Ok(())
    }

    /// The head-grouped norm (upstream draft_ops.zig:33  norm).
    pub fn norm(
        &self,
        e: &Encoder<'_>,
        x: &Ref<'_>,
        gain: &Ref<'_>,
        out: &Ref<'_>,
        p: &Norm,
    ) -> Result<(), Error> {
        let threads = norm_threads(p)?;
        let width = p.heads * p.dim;
        refs(
            out,
            span(p.rows, p.y_stride, width)?,
            &[(x, span(p.rows, p.x_stride, width)?), (gain, p.dim as usize * 2)],
        )?;
        e.set_pipeline(&self.pipes[Kind::Norm as usize]);
        e.set_buffer(x.buf, x.off, 0);
        e.set_buffer(gain.buf, gain.off, 1);
        e.set_value(p, 2);
        e.set_buffer(out.buf, out.off, 3);
        e.dispatch_groups((p.heads as u64, p.rows as u64, 1), (threads as u64, 1, 1));
        Ok(())
    }

    /// The dynamic conv (upstream draft_ops.zig:45  conv).
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        e: &Encoder<'_>,
        x: &Ref<'_>,
        dynamic: &Ref<'_>,
        base: &Ref<'_>,
        residual: Option<&Ref<'_>>,
        out: &Ref<'_>,
        p: &Conv,
    ) -> Result<(), Error> {
        check_conv(p)?;
        if residual.is_some() != (p.residual == 1) {
            return Err(Error::BadDraftShape);
        }
        let xb = span(p.rows, p.x_stride, p.width)?;
        let yb = span(p.rows, p.y_stride, p.width)?;
        let db = span(p.rows, p.dynamic_stride, 4 * (p.width / p.group))?;
        let bb = p.width as usize * 4 * 2;
        refs(out, yb, &[(x, xb), (dynamic, db), (base, bb)])?;
        if let Some(r) = residual {
            refs(out, yb, &[(r, xb)])?;
        }
        e.set_pipeline(&self.pipes[Kind::Conv as usize]);
        e.set_buffer(x.buf, x.off, 0);
        e.set_buffer(dynamic.buf, dynamic.off, 1);
        e.set_buffer(base.buf, base.off, 2);
        let passthrough = residual.unwrap_or(x);
        e.set_buffer(passthrough.buf, passthrough.off, 3);
        e.set_value(p, 4);
        e.set_buffer(out.buf, out.off, 5);
        e.dispatch((p.width as u64, p.rows as u64, 1), (256, 1, 1));
        Ok(())
    }

    /// The rotary embed (upstream draft_ops.zig:61  rope).
    pub fn rope(
        &self,
        e: &Encoder<'_>,
        x: &Ref<'_>,
        positions: &Ref<'_>,
        out: &Ref<'_>,
        p: &Rope,
    ) -> Result<(), Error> {
        check_rope(p)?;
        let width = p.heads * p.dim;
        refs(
            out,
            span(p.rows, p.y_stride, width)?,
            &[(x, span(p.rows, p.x_stride, width)?), (positions, p.rows as usize * 8)],
        )?;
        if positions.off % 8 != 0 {
            return Err(Error::BadDraftBuffer);
        }
        e.set_pipeline(&self.pipes[Kind::Rope as usize]);
        e.set_buffer(x.buf, x.off, 0);
        e.set_buffer(positions.buf, positions.off, 1);
        e.set_value(p, 2);
        e.set_buffer(out.buf, out.off, 3);
        e.dispatch(((p.dim / 2) as u64, p.heads as u64, p.rows as u64), (32, 1, 1));
        Ok(())
    }

    /// The swiglu activation (upstream draft_ops.zig:73  swiglu).
    pub fn swiglu(
        &self,
        e: &Encoder<'_>,
        gate: &Ref<'_>,
        up: &Ref<'_>,
        out: &Ref<'_>,
        p: &Activation,
    ) -> Result<(), Error> {
        check_activation(p)?;
        refs(
            out,
            span(p.rows, p.y_stride, p.width)?,
            &[
                (gate, span(p.rows, p.gate_stride, p.width)?),
                (up, span(p.rows, p.up_stride, p.width)?),
            ],
        )?;
        e.set_pipeline(&self.pipes[Kind::Swiglu as usize]);
        e.set_buffer(gate.buf, gate.off, 0);
        e.set_buffer(up.buf, up.off, 1);
        e.set_value(p, 2);
        e.set_buffer(out.buf, out.off, 3);
        e.dispatch((p.width as u64, p.rows as u64, 1), (256, 1, 1));
        Ok(())
    }
}

fn span(rows: u32, stride: u32, width: u32) -> Result<usize, Error> {
    if rows == 0 || width == 0 || stride < width {
        return Err(Error::BadDraftShape);
    }
    Ok(((rows as usize - 1) * stride as usize + width as usize) * 2)
}

fn refs(out: &Ref<'_>, bytes: usize, inputs: &[(&Ref<'_>, usize)]) -> Result<(), Error> {
    check_ref(out, bytes)?;
    for (r, n) in inputs {
        check_ref(r, *n)?;
        if std::ptr::eq(r.buf, out.buf) && r.off < out.off + bytes && out.off < r.off + *n {
            return Err(Error::DraftAlias);
        }
    }
    Ok(())
}

fn check_ref(r: &Ref<'_>, bytes: usize) -> Result<(), Error> {
    if r.off % 2 != 0 || r.off > r.buf.len() || bytes > r.buf.len() - r.off {
        return Err(Error::BadDraftBuffer);
    }
    Ok(())
}

/// The linear's shape (upstream draft_ops.zig:86  checkLinear).
pub fn check_linear(p: &Linear) -> Result<(), Error> {
    span(p.rows, p.x_stride, p.k)?;
    span(p.n, p.w_stride, p.k)?;
    span(p.rows, p.y_stride, p.n)?;
    Ok(())
}

/// The norm's threadgroup (upstream draft_ops.zig:90  normThreads).
pub fn norm_threads(p: &Norm) -> Result<u32, Error> {
    if p.heads == 0
        || p.dim == 0
        || p.dim > 65536
        || p.round_normalized != 1
        || !p.eps.is_finite()
        || p.eps <= 0.0
    {
        return Err(Error::BadDraftShape);
    }
    let width = p.heads.checked_mul(p.dim).ok_or(Error::BadDraftShape)?;
    span(p.rows, p.x_stride, width)?;
    span(p.rows, p.y_stride, width)?;
    Ok(1024.min(p.dim.div_ceil(128) * 32))
}

/// The conv's shape (upstream draft_ops.zig:99  checkConv).
pub fn check_conv(p: &Conv) -> Result<(), Error> {
    if p.group == 0
        || p.width % p.group != 0
        || p.block == 0
        || p.branch > 1
        || p.residual > 1
        || p.rounding != 0
    {
        return Err(Error::BadDraftShape);
    }
    span(p.rows, p.x_stride, p.width)?;
    span(p.rows, p.y_stride, p.width)?;
    span(p.rows, p.dynamic_stride, 4 * (p.width / p.group))?;
    Ok(())
}

/// The rope's shape (upstream draft_ops.zig:108  checkRope).
pub fn check_rope(p: &Rope) -> Result<(), Error> {
    if p.heads == 0
        || p.dim == 0
        || p.dim % 2 != 0
        || !p.theta.is_finite()
        || p.theta <= 0.0
    {
        return Err(Error::BadDraftShape);
    }
    let width = p.heads.checked_mul(p.dim).ok_or(Error::BadDraftShape)?;
    span(p.rows, p.x_stride, width)?;
    span(p.rows, p.y_stride, width)?;
    Ok(())
}

/// The activation's shape (upstream draft_ops.zig:117  checkActivation).
pub fn check_activation(p: &Activation) -> Result<(), Error> {
    if p.rounding != 0 {
        return Err(Error::BadDraftShape);
    }
    span(p.rows, p.gate_stride, p.width)?;
    span(p.rows, p.up_stride, p.width)?;
    span(p.rows, p.y_stride, p.width)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Operator guards reject invalid width, stride and rounding before
    /// encoding (upstream draft_ops.zig's test).
    #[test]
    fn operator_guards_reject_invalid_width_stride_and_rounding() {
        assert_eq!(
            Err(Error::BadDraftShape),
            check_linear(&Linear {
                rows: 0,
                n: 64,
                k: 128,
                x_stride: 128,
                w_stride: 128,
                y_stride: 64,
            })
        );
        let mut c = Conv::new(8, 64, 0, 0, 64, 16, 64);
        c.group = 3;
        assert_eq!(Err(Error::BadDraftShape), check_conv(&c));
        assert_eq!(
            Err(Error::BadDraftShape),
            check_rope(&Rope { dim: 127, ..Rope::new(8, 4, 127, 508, 508) })
        );
        assert_eq!(
            Err(Error::BadDraftShape),
            norm_threads(&Norm { round_normalized: 2, ..Norm::new(8, 4, 128, 512, 512) })
        );
    }
}
