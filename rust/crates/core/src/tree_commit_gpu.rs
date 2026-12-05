//! Verified GPU results drive accepted-path metadata, tap gathering and
//! final-logit restoration.
//!
//! Port of `zig/src/core/tree_commit_gpu.zig` (81 lines) — the three
//! pipelines over the byte-identical kernel. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

use crate::tree_round as contract;

/// The byte-identical kernel (upstream tree_commit_sources.zig's embed).
const SOURCE: &str = include_str!("../../../kernels/metal/core/tree_commit.metal");

/// A borrowed buffer reference (upstream tree_commit_gpu.zig:5  Ref).
#[derive(Clone, Copy)]
pub struct Ref<'a> {
    pub buf: &'a Buffer,
    pub off: usize,
}

/// Why a commit's shape, buffer or alias refused (upstream
/// tree_commit_gpu.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadCommitShape,
    BadCommitBuffer,
    CommitAlias,
    CommitGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadCommitShape => "the commit's shape is unsupported",
            Error::BadCommitBuffer => "a commit buffer view is short or misaligned",
            Error::CommitAlias => "the commit's input and output overlap",
            Error::CommitGpu => "the commit's pipelines refused to compile",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The kept rows' metadata record (upstream tree_commit_gpu.zig:6  Meta).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Meta {
    pub rows: u32,
    pub slot: u32,
}

/// The tap gather's record (upstream tree_commit_gpu.zig:7  Taps).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Taps {
    pub rows: u32,
    pub width: u32,
    pub capacity: u32,
    pub planes: u32,
}

/// The head restoration's record (upstream tree_commit_gpu.zig:8  Head).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Head {
    pub rows: u32,
    pub width: u32,
    pub stride: u32,
}

/// The pipelines (upstream tree_commit_gpu.zig:9  Ops).
pub struct Ops {
    metadata_pipe: Pipeline,
    taps_pipe: Pipeline,
    head_pipe: Pipeline,
}

impl Ops {
    pub fn init(device: &Device) -> Result<Ops, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx())
                .map_err(|_| Error::CommitGpu)?;
        let metadata_pipe = lib
            .pipeline(device, "tf_round_keep_metadata", false)
            .map_err(|_| Error::CommitGpu)?;
        let taps_pipe = lib
            .pipeline(device, "tf_round_keep_taps", false)
            .map_err(|_| Error::CommitGpu)?;
        let head_pipe = lib
            .pipeline(device, "tf_round_keep_head", false)
            .map_err(|_| Error::CommitGpu)?;
        Ok(Ops { metadata_pipe, taps_pipe, head_pipe })
    }

    /// The accepted rows' keep metadata (upstream tree_commit_gpu.zig:18
    /// metadata); `map`: the keep-map's base for device keeps.
    #[allow(clippy::too_many_arguments)]
    pub fn metadata(
        &self,
        e: &Encoder<'_>,
        result: &Ref<'_>,
        keep: &Ref<'_>,
        rows: &Ref<'_>,
        map: Option<&Ref<'_>>,
        p: Meta,
    ) -> Result<(), Error> {
        if p.rows == 0 || p.rows as usize > contract::MAX_ROWS || p.slot >= 64 {
            return Err(Error::BadCommitShape);
        }
        check(result, std::mem::size_of::<contract::RoundResult>(), 4)?;
        let outputs = [keep, rows, map.unwrap_or(rows)];
        let sizes: [usize; 3] = [
            16,
            p.rows as usize * 4,
            p.rows as usize * 16,
        ];
        let count: usize = if map.is_some() { 3 } else { 2 };
        for (i, (out, bytes)) in outputs[..count].iter().zip(sizes[..count].iter()).enumerate() {
            check(out, *bytes, 4)?;
            distinct(out, *bytes, result, std::mem::size_of::<contract::RoundResult>())?;
            for (prior, prior_bytes) in outputs[..i].iter().zip(sizes[..i].iter()) {
                distinct(out, *bytes, prior, *prior_bytes)?;
            }
        }
        e.set_pipeline(&self.metadata_pipe);
        e.set_buffer(result.buf, result.off, 0);
        e.set_buffer(keep.buf, keep.off, 1);
        e.set_buffer(rows.buf, rows.off, 2);
        e.set_buffer(map.unwrap_or(rows).buf, map.unwrap_or(rows).off, 3);
        e.set_value(&p, 4);
        e.set_value(&(map.is_some() as u32), 5);
        e.dispatch((p.rows as u64, 1, 1), (32, 1, 1));
        Ok(())
    }

    /// The accepted rows' tap gather (upstream tree_commit_gpu.zig:38
    /// taps).
    pub fn taps(
        &self,
        e: &Encoder<'_>,
        result: &Ref<'_>,
        input: &Ref<'_>,
        out: &Ref<'_>,
        p: Taps,
    ) -> Result<(), Error> {
        if p.rows == 0
            || p.rows as usize > contract::MAX_ROWS
            || p.rows > p.capacity
            || p.width == 0
            || p.planes == 0
            || p.planes > 8
        {
            return Err(Error::BadCommitShape);
        }
        let width = p.width as usize * p.planes as usize;
        let in_bytes = p.capacity as usize * width * 2;
        let out_bytes = p.rows as usize * width * 2;
        check(result, std::mem::size_of::<contract::RoundResult>(), 4)?;
        check(input, in_bytes, 2)?;
        check(out, out_bytes, 2)?;
        distinct(out, out_bytes, input, in_bytes)?;
        distinct(out, out_bytes, result, std::mem::size_of::<contract::RoundResult>())?;
        e.set_pipeline(&self.taps_pipe);
        e.set_buffer(result.buf, result.off, 0);
        e.set_buffer(input.buf, input.off, 1);
        e.set_buffer(out.buf, out.off, 2);
        e.set_value(&p, 3);
        e.dispatch((width as u64, p.rows as u64, 1), (256, 1, 1));
        Ok(())
    }

    /// The final rows' logits over the accepted path (upstream
    /// tree_commit_gpu.zig:55  head).
    pub fn head(
        &self,
        e: &Encoder<'_>,
        result: &Ref<'_>,
        logits: &Ref<'_>,
        p: Head,
    ) -> Result<(), Error> {
        if p.rows == 0
            || p.rows as usize > contract::MAX_ROWS
            || p.width == 0
            || p.stride < p.width
        {
            return Err(Error::BadCommitShape);
        }
        let cells = (p.rows as usize - 1) * p.stride as usize + p.width as usize;
        let bytes = cells * 2;
        check(result, std::mem::size_of::<contract::RoundResult>(), 4)?;
        check(logits, bytes, 2)?;
        distinct(logits, bytes, result, std::mem::size_of::<contract::RoundResult>())?;
        e.set_pipeline(&self.head_pipe);
        e.set_buffer(result.buf, result.off, 0);
        e.set_buffer(logits.buf, logits.off, 1);
        e.set_value(&p, 2);
        e.dispatch((p.width as u64, 1, 1), (256, 1, 1));
        Ok(())
    }
}

fn check(r: &Ref<'_>, bytes: usize, alignment: usize) -> Result<(), Error> {
    if r.off % alignment != 0 || r.off > r.buf.len() || bytes > r.buf.len() - r.off {
        return Err(Error::BadCommitBuffer);
    }
    Ok(())
}

fn distinct(out: &Ref<'_>, bytes: usize, input: &Ref<'_>, input_bytes: usize) -> Result<(), Error> {
    if std::ptr::eq(out.buf, input.buf)
        && out.off < input.off + input_bytes
        && input.off < out.off + bytes
    {
        return Err(Error::CommitAlias);
    }
    Ok(())
}
