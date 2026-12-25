//! Three-coordinate image RoPE indices; adjacent-pair rotary is applied by
//! the device graph.
//!
//! Port of `zig/src/families/glm_ocr/positions.zig` (43 lines).

use crate::config as c;
use crate::processor::Geometry;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadImageSpan,
    ContextExceeded,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadImageSpan => "BadImageSpan",
            Error::ContextExceeded => "ContextExceeded",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillResult {
    pub delta: i32,
    pub next: i32,
}

fn same(v: i32) -> [i32; 3] {
    [v, v, v]
}

/// Coordinates are token-major. Every image must have exactly one delimited run of merged rows.
///
/// Upstream: `positions.zig  pub fn fill`.
pub fn fill(ids: &[u32], images: &[Geometry], out: &mut [[i32; 3]]) -> Result<FillResult, Error> {
    if ids.len() != out.len() || ids.len() > c::CONTEXT {
        return Err(Error::ContextExceeded);
    }
    let mut pos = 0usize;
    let mut at = 0usize;
    let mut image = 0usize;
    while at < ids.len() {
        if ids[at] == c::IMAGE_TOKEN || ids[at] == c::IMAGE_END {
            return Err(Error::BadImageSpan);
        }
        out[at] = same(pos as i32);
        let start_image = ids[at] == c::IMAGE_START;
        at += 1;
        pos += 1;
        if !start_image {
            continue;
        }
        if image == images.len() {
            return Err(Error::BadImageSpan);
        }
        let g = images[image];
        if g.h == 0 || g.w == 0 || g.h % 28 != 0 || g.w % 28 != 0 || g.h > 16384 || g.w > 16384 {
            return Err(Error::BadImageSpan);
        }
        let gh = g.h / 28;
        let gw = g.w / 28;
        let count = gh * gw;
        if count >= ids.len() - at {
            return Err(Error::BadImageSpan);
        }
        for i in 0..count {
            if ids[at + i] != c::IMAGE_TOKEN {
                return Err(Error::BadImageSpan);
            }
            out[at + i] = [pos as i32, (pos + i / gw) as i32, (pos + i % gw) as i32];
        }
        at += count;
        pos += gh.max(gw);
        if ids[at] != c::IMAGE_END {
            return Err(Error::BadImageSpan);
        }
        out[at] = same(pos as i32);
        pos += 1;
        at += 1;
        image += 1;
    }
    if image != images.len() || pos > c::CONTEXT {
        return Err(Error::BadImageSpan);
    }
    Ok(FillResult {
        delta: pos as i32 - ids.len() as i32,
        next: pos as i32,
    })
}
