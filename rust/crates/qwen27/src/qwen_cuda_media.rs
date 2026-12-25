//! A Qwen-VL prompt's image rows on the device for a family that runs the
//! shared tower: its plan, features and splice.
//!
//! Port of the host planner of `zig/src/vision/qwen_cuda_media.zig` (205
//! lines). The CUDA Media/Encoder buffers are the device gap.

use crate::qwen_cuda_vision as vision;
use crate::qwen_vl::Config as VlConfig;
use tensorfold_lanes::stream::Image;
use std::fmt;

/// Upstream: `qwen_cuda_media.zig:7  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            image_tokens: 4096,
            max_images: 4,
        }
    }
}

/// The plan's refusals (the Zig error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadImageLimits,
    BadImageCount,
    BadImageGrid,
    BadImagePlaceholders,
    QwenVideoUnsupported,
    BadImagePatches,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::BadImageLimits => "BadImageLimits",
            Error::BadImageCount => "BadImageCount",
            Error::BadImageGrid => "BadImageGrid",
            Error::BadImagePlaceholders => "BadImagePlaceholders",
            Error::QwenVideoUnsupported => "QwenVideoUnsupported",
            Error::BadImagePatches => "BadImagePatches",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `qwen_cuda_media.zig:8  pub fn checkLimits`.
pub fn check_limits(l: Limits) -> Result<(), Error> {
    if l.image_tokens == 0 || l.image_tokens > 4096 || l.max_images == 0 || l.max_images > 64 {
        return Err(Error::BadImageLimits);
    }
    Ok(())
}

/// Upstream: `qwen_cuda_media.zig:12  pub const Run`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub at: u32,
    pub gh: u32,
    pub gw: u32,
}

impl Run {
    pub fn tokens(&self) -> usize {
        (self.gh / 2) as usize * (self.gw / 2) as usize
    }

    pub fn patches(&self) -> usize {
        self.gh as usize * self.gw as usize
    }
}

/// Upstream: `qwen_cuda_media.zig:21  pub const Plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub runs: Vec<Run>,
    pub src: Vec<i32>,
    pub pos: Vec<i32>,
    pub delta: i32,
    pub rows: usize,
}

impl Plan {
    /// Upstream: `qwen_cuda_media.zig:28  pub fn init`.
    pub fn init(n: usize, runs: &[Run], limits: Limits) -> Result<Plan, Error> {
        check_limits(limits)?;
        if n == 0 || n > i32::MAX as usize / 3 || runs.is_empty() || runs.len() > limits.max_images as usize
        {
            return Err(Error::BadImageCount);
        }
        let mut end: usize = 0;
        let mut rows: usize = 0;
        for r in runs {
            if r.gh == 0
                || r.gw == 0
                || r.gh > 4096
                || r.gw > 4096
                || r.gh % 2 != 0
                || r.gw % 2 != 0
                || r.patches() > vision::MAX_PATCHES
                || r.tokens() > limits.image_tokens as usize
            {
                return Err(Error::BadImageGrid);
            }
            if r.at == 0
                || r.at as usize <= end
                || r.at as usize >= n
                || r.tokens() >= n - r.at as usize
            {
                return Err(Error::BadImagePlaceholders);
            }
            end = r.at as usize + r.tokens();
            rows += r.tokens();
            if rows > limits.image_tokens as usize {
                return Err(Error::BadImageGrid);
            }
        }
        let rr = runs.to_vec();
        let mut src = vec![0i32; n];
        let mut pos = vec![0i32; 3 * n];
        // SAFETY: src and pos were sized n and 3n.
        let delta = layout(n, &rr, &mut src, &mut pos);
        Ok(Plan {
            runs: rr,
            src,
            pos,
            delta,
            rows,
        })
    }

    pub fn deinit(&mut self) {
        self.runs.clear();
        self.src.clear();
        self.pos.clear();
    }
}

/// Upstream: `qwen_cuda_media.zig:57  pub fn placeholders`.
pub fn placeholders(
    config: &VlConfig,
    ids: &[u32],
    images: &[Image<'_>],
    l: Limits,
) -> Result<Plan, Error> {
    check_limits(l)?;
    if images.is_empty() || images.len() > l.max_images as usize {
        return Err(Error::BadImageCount);
    }
    let mut runs = [Run::default(); 64];
    for (i, im) in images.iter().enumerate() {
        runs[i] = Run {
            at: im.at,
            gh: im.gh,
            gw: im.gw,
        };
    }
    let p = Plan::init(ids.len(), &runs[..images.len()], l)?;
    let mut j = 0usize;
    for (at, &id) in ids.iter().enumerate() {
        if let Some(video) = config.video_token {
            if id == video {
                return Err(Error::QwenVideoUnsupported);
            }
        }
        if j < p.runs.len() && at == p.runs[j].at as usize {
            let r = p.runs[j];
            let im = &images[j];
            if im.tokens as usize != r.tokens()
                || im.pixels.len() != r.patches() * vision::PATCH_WIDTH_VAL
            {
                return Err(Error::BadImagePatches);
            }
            if ids[at - 1] != config.vision_start
                || ids[at + r.tokens()] != config.vision_end
            {
                return Err(Error::BadImagePlaceholders);
            }
            if ids[at..at + r.tokens()].iter().any(|&x| x != config.image_token) {
                return Err(Error::BadImagePlaceholders);
            }
            j += 1;
        }
        if id == config.image_token && p.src[at] < 0 {
            return Err(Error::BadImagePlaceholders);
        }
    }
    Ok(p)
}

/// Upstream: `qwen_cuda_media.zig:85  pub fn layout`.
pub fn layout(n: usize, runs: &[Run], src: &mut [i32], pos: &mut [i32]) -> i32 {
    src.fill(-1);
    let mut next: i32 = 0;
    let mut cursor: usize = 0;
    let mut row: i32 = 0;
    for img in runs {
        let begin = img.at as usize;
        let h = img.gh as usize / 2;
        let w = img.gw as usize / 2;
        for r in cursor..begin {
            let v = next + (r - cursor) as i32;
            for a in 0..3 {
                pos[a * n + r] = v;
            }
        }
        let base = next + (begin - cursor) as i32;
        for k in 0..h * w {
            let r = begin + k;
            pos[r] = base;
            pos[n + r] = base + (k / w) as i32;
            pos[2 * n + r] = base + (k % w) as i32;
            src[r] = row;
            row += 1;
        }
        next = base + h.max(w) as i32;
        cursor = begin + h * w;
    }
    for r in cursor..n {
        let v = next + (r - cursor) as i32;
        for a in 0..3 {
            pos[a * n + r] = v;
        }
    }
    next - cursor as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `qwen_cuda_media.zig:190  test "an image plan bounds its grids, counts and limits, and lays out interleaved M-RoPE positions"`.
    #[test]
    fn image_plan_bounds_grids_counts_and_lays_out_interleaved_m_rope() {
        let mut p = Plan::init(12, &[Run { at: 2, gh: 4, gw: 6 }], Limits::default()).expect("plan");
        assert_eq!(&[-1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, -1], &p.src[..]);
        assert_eq!(-3, p.delta);
        assert_eq!(2, p.pos[2]);
        assert_eq!(3, p.pos[12 + 5]);
        assert_eq!(4, p.pos[24 + 4]);
        assert_eq!(
            Err(Error::BadImageGrid),
            Plan::init(12, &[Run { at: 2, gh: 3, gw: 4 }], Limits::default()).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadImageGrid),
            Plan::init(12, &[Run { at: 2, gh: 4096, gw: 4096 }], Limits::default()).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadImagePlaceholders),
            Plan::init(5, &[Run { at: 2, gh: 4, gw: 4 }], Limits::default()).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadImageCount),
            Plan::init(
                20,
                &[Run { at: 2, gh: 2, gw: 2 }, Run { at: 8, gh: 2, gw: 2 }],
                Limits {
                    max_images: 1,
                    ..Limits::default()
                }
            )
            .map(|_| ())
        );
        assert_eq!(
            Err(Error::BadImageLimits),
            check_limits(Limits {
                max_images: 65,
                ..Limits::default()
            })
        );
        assert_eq!(
            Err(Error::BadImageLimits),
            check_limits(Limits {
                image_tokens: 4097,
                ..Limits::default()
            })
        );
        p.deinit();
    }
}
