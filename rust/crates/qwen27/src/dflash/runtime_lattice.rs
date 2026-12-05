//! A completed draft head yields bounded candidate rows and retains all
//! selector inputs beyond workspace reuse.
//!
//! Port of `zig/src/families/qwen27/dflash/runtime_lattice.zig` (35 lines)
//! — the readback over the frame's completed buffers. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_core::bf16_topk;

use crate::dflash::config::Config;
use crate::dflash::operators::{Error, Head, Lattice, View};
use crate::dflash::runtime_frame::{Frame, FrameError};

/// A bf16 value's read (upstream runtime_lattice.zig:7  value).
fn value(buf: &tensorfold_metal::Buffer, off: usize, at: usize) -> f32 {
    let bytes = buf.bytes();
    let raw = u16::from_le_bytes([bytes[off + at * 2], bytes[off + at * 2 + 1]]);
    f32::from_bits((raw as u32) << 16)
}

/// The readback (upstream runtime_lattice.zig:10  read).
pub fn read(
    frame: &Frame,
    topk: &View,
    hidden: &View,
    c: &Config,
    head: &Head,
) -> Result<Lattice, Error> {
    if !frame.completed() {
        return Err(Error::DraftLatticeShape);
    }
    topk.check(head.logits.rows, std::mem::size_of::<bf16_topk::Row>() as u32, tensorfold_safetensors::DType::U8)
        .map_err(|_| Error::DraftOperatorShape)?;
    hidden
        .check(head.logits.rows, c.rank, tensorfold_safetensors::DType::BF16)
        .map_err(|_| Error::DraftOperatorShape)?;
    let picked = frame.ref_(topk).map_err(map)?;
    let projected = frame.ref_(hidden).map_err(map)?;
    let mapping = match &head.token_ids {
        Some(ids) => Some(frame.ref_(ids).map_err(map)?),
        None => None,
    };
    let count = head.logits.rows as usize * c.topk as usize;
    let mut out = Lattice {
        depth: head.logits.rows,
        topk: c.topk,
        rank: c.rank,
        candidates: Vec::with_capacity(count),
        unary: Vec::with_capacity(count),
        projected: Vec::with_capacity(head.logits.rows as usize * c.rank as usize),
    };
    for row in 0..head.logits.rows as usize {
        let bytes = &picked.buf.bytes()[picked.off + row * topk.stride as usize..];
        let raw: bf16_topk::Row = unsafe { std::ptr::read(bytes.as_ptr() as *const bf16_topk::Row) };
        let entries = bf16_topk::decode(
            &raw,
            bf16_topk::Params {
                rows: head.logits.rows,
                vocab: head.logits.width,
                k: c.topk,
                stride: head.logits.stride,
            },
        )
        .map_err(|_| Error::DraftLatticeShape)?;
        for entry in entries.iter() {
            out.candidates.push(match &mapping {
                Some(ids) => {
                    let bytes = &ids.buf.bytes()[ids.off + entry.token as usize * 4..];
                    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                }
                None => entry.token,
            });
            out.unary.push(entry.score);
        }
        for r in 0..c.rank as usize {
            out.projected.push(value(&projected.buf, projected.off, row * hidden.stride as usize + r));
        }
    }
    out.check(c)?;
    Ok(out)
}

fn map(e: FrameError) -> Error {
    match e {
        FrameError::StaleDraftView => Error::StaleDraftView,
        _ => Error::BadFrame,
    }
}
