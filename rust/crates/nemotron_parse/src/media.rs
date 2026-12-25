//! Validate a server image's content geometry before allocating or launching
//! the Parse tower.
//!
//! Port of `zig/src/families/nemotron_parse/media.zig` (16 lines).

use crate::config as c;
use crate::processor::{Geometry, Size};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ParseImageMustBePrefix,
    ParseContentSizeRequired,
    BadParseImage,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::ParseImageMustBePrefix => "ParseImageMustBePrefix",
            Error::ParseContentSizeRequired => "ParseContentSizeRequired",
            Error::BadParseImage => "BadParseImage",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub at: u32,
    pub tokens: u32,
    pub content_size: Option<[u32; 2]>,
}

/// Upstream: `media.zig  pub fn geometry`.
pub fn geometry(image: Image<'_>) -> Result<Geometry, Error> {
    if image.at != 0 {
        return Err(Error::ParseImageMustBePrefix);
    }
    let content = image.content_size.ok_or(Error::ParseContentSizeRequired)?;
    if image.gh == 0
        || image.gh as usize > c::MAX_HEIGHT / c::PATCH
        || image.gw == 0
        || image.gw as usize > c::MAX_WIDTH / c::PATCH
        || image.gw % 4 != 0
    {
        return Err(Error::BadParseImage);
    }
    if content[0] == 0
        || content[1] == 0
        || content[0] > image.gh * 16
        || content[1] > image.gw * 16
    {
        return Err(Error::BadParseImage);
    }
    let g = Geometry {
        content: Size {
            h: content[0] as usize,
            w: content[1] as usize,
        },
        padded: Size {
            h: image.gh as usize * 16,
            w: image.gw as usize * 16,
        },
    };
    if g.content.h.div_ceil(16) != image.gh as usize
        || g.content.w.div_ceil(64) * 4 != image.gw as usize
        || g.tokens() != image.tokens as usize
        || g.patches() * 768 != image.pixels.len()
    {
        return Err(Error::BadParseImage);
    }
    Ok(g)
}

