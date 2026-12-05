//! Encode exact BF16 per-row top-k into caller-owned output buffers.
//!
//! Port of `zig/src/core/bf16_topk_gpu.zig` (38 lines) — the two pipelines
//! over the byte-identical kernel and the aliased encode. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

use crate::bf16_topk::{self as contract, Params};

/// The byte-identical kernel (upstream bf16_topk_sources.zig's embed).
const SOURCE: &str = include_str!("../../../kernels/metal/core/bf16_topk.metal");

/// A borrowed buffer reference (upstream bf16_topk_gpu.zig:5  Ref).
#[derive(Clone, Copy)]
pub struct Ref<'a> {
    pub buf: &'a Buffer,
    pub off: usize,
}

/// Why a top-k buffer or alias refused (upstream bf16_topk_gpu.zig's error
/// set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadTopKBuffer,
    TopKAlias,
    TopKGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadTopKBuffer => "a top-k buffer view is short or misaligned",
            Error::TopKAlias => "the top-k's input and output overlap",
            Error::TopKGpu => "the top-k's pipelines refused to compile",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The pipelines (upstream bf16_topk_gpu.zig:7  Ops).
pub struct Ops {
    pub pipeline: Pipeline,
    /// the k == 1 kernel (a scan max), when this device compiled it
    pub max_pipeline: Option<Pipeline>,
}

impl Ops {
    pub fn init(device: &Device) -> Result<Ops, Error> {
        let lib = Library::from_source(device, SOURCE, CompileOptions::mlx())
            .map_err(|_| Error::TopKGpu)?;
        let pipeline = lib
            .pipeline(device, "tf_bf16_topk", false)
            .map_err(|_| Error::TopKGpu)?;
        let max_pipeline = lib
            .pipeline(device, "tf_bf16_topk_max", false)
            .map_err(|_| Error::TopKGpu)?;
        Ok(Ops { pipeline, max_pipeline: Some(max_pipeline) })
    }

    /// The dispatch (upstream bf16_topk_gpu.zig:21  encode).
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        logits: &Ref<'_>,
        output: &Ref<'_>,
        p: Params,
    ) -> Result<(), Error> {
        contract::check(p).map_err(|_| Error::BadTopKBuffer)?;
        let cells = (p.rows as usize - 1) * p.stride as usize + p.vocab as usize;
        let input_bytes = cells * 2;
        let output_bytes = p.rows as usize * std::mem::size_of::<contract::Row>();
        check_ref(logits, input_bytes, 2)?;
        check_ref(output, output_bytes, 4)?;
        if std::ptr::eq(logits.buf, output.buf)
            && logits.off < output.off + output_bytes
            && output.off < logits.off + input_bytes
        {
            return Err(Error::TopKAlias);
        }
        let pipeline = if p.k == 1 {
            self.max_pipeline.as_ref().unwrap_or(&self.pipeline)
        } else {
            &self.pipeline
        };
        e.set_pipeline(pipeline);
        e.set_buffer(logits.buf, logits.off, 0);
        e.set_buffer(output.buf, output.off, 1);
        e.set_value(&p, 2);
        e.dispatch_groups((p.rows as u64, 1, 1), (256, 1, 1));
        Ok(())
    }
}

fn check_ref(r: &Ref<'_>, bytes: usize, alignment: usize) -> Result<(), Error> {
    if r.off % alignment != 0 || r.off > r.buf.len() || bytes > r.buf.len() - r.off {
        return Err(Error::BadTopKBuffer);
    }
    Ok(())
}
