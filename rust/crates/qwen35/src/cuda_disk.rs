//! Qwen3.5 CUDA kept states on disk (`--learn-conversations`): the host
//! copy's image, a blank copy and the words.
//!
//! Port of the host image surface of
//! `zig/src/families/qwen3_5/cuda_disk.zig` (lines 1-110): `words`' 16-byte
//! header, `partsOf`, `gather`, `blank`, `scatter`, and `whole`.

use tensorfold_core::rows_image::{self as rows, Part, Range};

use crate::cuda_host::ReuseError;
use crate::cuda_reuse::{self as reuse, Copy, Engine, Format, Seen, Target};

const WORDS: usize = 16;

/// The store's view of a kept state: its words, then the host copy as
/// `cuda_reuse.zig` lays it out.
///
/// Upstream: `cuda_disk.zig:16  pub const image` (the function set).
pub const IMAGE_PARTS: [usize; 1] = [WORDS];

/// One packed header: position, rotary shift and cache format.
///
/// Upstream: `cuda_disk.zig:19  const Words`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Words {
    pub at: u32,
    pub delta: i32,
    pub format: u32,
    pub pad: u32,
}

impl Words {
    #[must_use]
    pub fn to_bytes(self) -> [u8; WORDS] {
        let mut out = [0u8; WORDS];
        out[0..4].copy_from_slice(&self.at.to_le_bytes());
        out[4..8].copy_from_slice(&self.delta.to_le_bytes());
        out[8..12].copy_from_slice(&self.format.to_le_bytes());
        out[12..16].copy_from_slice(&self.pad.to_le_bytes());
        out
    }

    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Words {
        Words {
            at: u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes")),
            delta: i32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes")),
            format: u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")),
            pad: u32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes")),
        }
    }
}

fn words_of(c: &Copy) -> Words {
    Words {
        at: c.at as u32,
        delta: c.delta,
        format: match c.format {
            Format::Bf16 => 0,
            Format::Fp8 => 1,
        },
        pad: 0,
    }
}

/// The image's parts: words, recurrences and tails whole, then each (layer,
/// key/value, head) piece's rows.
///
/// Upstream: `cuda_disk.zig:29  pub fn partsOf`.
#[must_use]
pub fn parts_of(e: &Engine, at: u32) -> Vec<Part> {
    let l = reuse::layout_of(e, at as usize);
    let one = reuse::layout_of(e, 1);
    let mut out = Vec::with_capacity(l.count() + 1);
    out.push(Part {
        bytes: WORDS as u64,
        ..Part::default()
    });
    for i in 0..l.count() {
        out.push(Part {
            bytes: l.piece(i).len as u64,
            row: if i == 0 { 0 } else { one.piece(i).len as u32 },
            ..Part::default()
        });
    }
    out
}

/// The image's bytes (`api.prompt_cache.rows.image.imageBytes`).
#[must_use]
pub fn image_bytes(parts: &[Part]) -> usize {
    rows::image_bytes(parts) as usize
}

/// Gather `ranges` from the kept copy's host bytes into `out`.
///
/// Upstream: `cuda_disk.zig:48  fn gather`.
///
/// # Errors
/// `KeptOnDevice` or `BadKeptRange`.
pub fn gather(
    target: &Target,
    copy: &Copy,
    ranges: &[Range],
    out: &mut [u8],
) -> Result<(), ReuseError> {
    let e = &target.engine;
    if copy.dev.is_some() {
        return Err(ReuseError::KeptOnDevice);
    }
    let w = words_of(copy).to_bytes();
    let mut o = 0usize;
    for g in ranges {
        let mut off = g.off as usize;
        let mut len = g.len as usize;
        if off + len > WORDS + copy.len as usize {
            return Err(ReuseError::BadKeptRange);
        }
        if off < WORDS {
            let n = len.min(WORDS - off);
            out[o..o + n].copy_from_slice(&w[off..off + n]);
            o += n;
            off += n;
            len -= n;
        }
        if len == 0 {
            continue;
        }
        read_kept(e, copy, off - WORDS, &mut out[o..o + len])?;
        o += len;
    }
    Ok(())
}

fn read_kept(
    e: &Engine,
    copy: &Copy,
    off: usize,
    out: &mut [u8],
) -> Result<(), ReuseError> {
    if copy.host.ptr == 0 {
        return Err(ReuseError::Invalid);
    }
    let addr = copy.host.ptr + off as u64;
    if off + out.len() > copy.host.len {
        return Err(ReuseError::BadKeptRange);
    }
    e.device
        .read_mem(addr, out)
        .map_err(|_| ReuseError::Invalid)
}

/// A blank of `at` positions in the cache format on pinned memory: a spare
/// of its size from `kept` when given, else newly pinned.
///
/// Upstream: `cuda_disk.zig:75  pub fn blankCopy`.
///
/// # Errors
/// The driver's pinned-allocation refusal.
pub fn blank_copy(
    e: &Engine,
    at: u32,
    kept: Option<&mut crate::cuda_spares::Spares>,
) -> Result<Copy, ReuseError> {
    let n = reuse::layout_of(e, at as usize).total() as usize;
    let host = crate::cuda_spares::pin(kept, e.device.as_ref(), n)?;
    Ok(Copy {
        host,
        dev: None,
        len: n as u64,
        at: at as usize,
        delta: 0,
        format: reuse::format_of(e),
        images: Vec::<Seen>::new(),
        reading: false,
        pooled: true,
    })
}

/// A blank copy of `at` positions using the target's spares.
///
/// Upstream: `cuda_disk.zig:64  fn blank`.
///
/// # Errors
/// The driver's pinned-allocation refusal.
pub fn blank(target: &mut Target, at: u32) -> Result<Copy, ReuseError> {
    let engine = target.engine.clone();
    blank_copy(&engine, at, Some(&mut target.spares))
}

/// Scatter `input` into the kept copy's host bytes, reading back the words.
///
/// Upstream: `cuda_disk.zig:85  fn scatter`.
///
/// # Errors
/// `BadKeptRange` or `KeptWordsDiffer`.
pub fn scatter(
    target: &Target,
    copy: &mut Copy,
    ranges: &[Range],
    input: &[u8],
) -> Result<(), ReuseError> {
    let e = &target.engine;
    let mut wraw = [0u8; WORDS];
    let mut o = 0usize;
    for g in ranges {
        let mut off = g.off as usize;
        let mut len = g.len as usize;
        if off + len > WORDS + copy.len as usize {
            return Err(ReuseError::BadKeptRange);
        }
        if off < WORDS {
            let n = len.min(WORDS - off);
            wraw[off..off + n].copy_from_slice(&input[o..o + n]);
            o += n;
            off += n;
            len -= n;
        }
        if len == 0 {
            continue;
        }
        if off - WORDS + len > copy.host.len {
            return Err(ReuseError::BadKeptRange);
        }
        e.device
            .write_mem(
                copy.host.ptr + (off - WORDS) as u64,
                &input[o..o + len],
            )
            .map_err(|_| ReuseError::Invalid)?;
        o += len;
    }
    let w = Words::from_bytes(&wraw);
    if w.at != copy.at as u32 || w.format != words_of(copy).format {
        return Err(ReuseError::KeptWordsDiffer);
    }
    copy.delta = w.delta;
    Ok(())
}

/// A state whose prompt holds images names them in RAM only: on disk it
/// would lose them, so it stays off disk.
///
/// Upstream: `cuda_disk.zig:111  fn whole`.
#[must_use]
pub fn whole(copy: &Copy) -> bool {
    copy.images.is_empty()
}

