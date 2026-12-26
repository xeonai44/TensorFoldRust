//! MOSS-Image's transformer host plan: scratch parts and load validation.
//! The Metal `Model`, prompt refiner and blocks stay device-bound gaps.
//!
//! Port of the host-testable slice of `zig/src/families/moss_image/model.zig`
//! (348 lines).

use crate::config as cfg;
use crate::host;

const H: usize = cfg::HIDDEN;
const F: usize = cfg::FFN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchError {
    ScratchOverflow,
    EmptyPrompt,
    PromptTooLong,
    BadImageSize,
    ImageTooLarge,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScratchError::ScratchOverflow => "ScratchOverflow",
            ScratchError::EmptyPrompt => "EmptyPrompt",
            ScratchError::PromptTooLong => "PromptTooLong",
            ScratchError::BadImageSize => "BadImageSize",
            ScratchError::ImageTooLarge => "ImageTooLarge",
        })
    }
}

impl std::error::Error for ScratchError {}

pub type Result<T> = std::result::Result<T, ScratchError>;

/// A pass's timings (model.zig:62 `Timing`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    pub gpu: f64,
    pub host: f64,
}

/// One buffer's parts for a `text`-row prompt at most and `image` rows, each
/// 256-aligned (model.zig:16 `Scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scratch {
    pub parts: [usize; 17],
}

impl Scratch {
    fn mul(a: usize, b: usize) -> Result<usize> {
        a.checked_mul(b).ok_or(ScratchError::ScratchOverflow)
    }

    fn add(a: usize, b: usize) -> Result<usize> {
        a.checked_add(b).ok_or(ScratchError::ScratchOverflow)
    }

    /// Upstream: `model.zig:25  pub fn of`.
    ///
    /// # Errors
    /// [`ScratchError`] on empty or too-long prompts, bad image rows,
    /// overflow or a grid past the device's row bound.
    pub fn of(text: usize, image: usize) -> Result<Scratch> {
        if text == 0 {
            return Err(ScratchError::EmptyPrompt);
        }
        if text > cfg::MAX_TEXT {
            return Err(ScratchError::PromptTooLong);
        }
        if image == 0 {
            return Err(ScratchError::BadImageSize);
        }
        let rows = Scratch::add(text, image)?;
        let wide = Scratch::mul(rows, H * 2)?;
        let sums = Scratch::mul(
            Scratch::mul(image, H)?.max(Scratch::mul(text, 3 * H)?),
            4,
        )?;
        let lat = Scratch::mul(image, cfg::CHANNELS * 2)?;
        if rows > (u32::MAX as usize) / (2 * F) {
            return Err(ScratchError::ImageTooLarge);
        }
        Ok(Scratch {
            parts: [
                wide,
                wide,
                wide,
                wide,
                wide,
                wide,
                wide,
                Scratch::mul(rows, 2 * F * 2)?,
                Scratch::mul(rows, F * 2)?,
                wide,
                wide,
                wide,
                sums,
                lat,
                lat,
                Scratch::mul(text, cfg::CONTEXT * 2)?,
                host::Vector::COUNT * H * 2,
            ],
        })
    }

    /// Upstream: `model.zig:48  pub fn bytes`.
    ///
    /// # Errors
    /// [`ScratchError::ScratchOverflow`] on alignment or total overflow.
    pub fn bytes(&self) -> Result<usize> {
        let mut total = 0usize;
        for &n in &self.parts {
            total = Scratch::add(total, Scratch::add(n, 255)? & !255usize)?;
        }
        Ok(total)
    }
}

/// The host-side bounds check `Model.load` performs before touching a Metal
/// device or checkpoint (model.zig:95-103).
///
/// # Errors
/// The grid, scratch or store-size refusal.
pub fn validate_load(text: usize, width: usize, height: usize) -> Result<usize> {
    let g = cfg::grid(width, height).map_err(|e| match e {
        cfg::Error::BadImageSize => ScratchError::BadImageSize,
        _ => ScratchError::ImageTooLarge,
    })?;
    let image = Scratch::mul(g.rows, g.columns)?;
    let plan = Scratch::of(text, image)?;
    let bytes = plan.bytes()?;
    let _store = Scratch::mul(text, 2 * cfg::LAYERS * H * 2)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `model.zig:326`: scratch for a 1024 x 1024 image after
    /// prompts of up to 4,096 rows.
    #[test]
    fn scratch_for_a_1024_x_1024_image_after_prompts_of_up_to_4096_rows() {
        let s = Scratch::of(4096, 4096).unwrap();
        assert_eq!(1_092_671_488, s.bytes().unwrap());
    }

    /// Mirrors `model.zig:331`: scratch rejects row products, alignment and
    /// total overflow without allocating.
    #[test]
    fn scratch_rejects_row_products_alignment_and_total_overflow_without_allocating() {
        let huge = usize::MAX;
        assert_eq!(Err(ScratchError::ScratchOverflow), Scratch::of(1, huge));
        assert_eq!(
            Err(ScratchError::ScratchOverflow),
            Scratch::of(1, huge / 2)
        );
        let alignment = Scratch { parts: [huge; 17] };
        assert_eq!(Err(ScratchError::ScratchOverflow), alignment.bytes());
        let total = Scratch {
            parts: [huge / 4 + 1; 17],
        };
        assert_eq!(Err(ScratchError::ScratchOverflow), total.bytes());
        assert_eq!(Err(ScratchError::EmptyPrompt), Scratch::of(0, 1));
        assert_eq!(
            Err(ScratchError::PromptTooLong),
            Scratch::of(cfg::MAX_TEXT + 1, 1)
        );
        assert_eq!(Err(ScratchError::BadImageSize), Scratch::of(1, 0));
    }

    /// Mirrors `model.zig:344`: model load validates huge dimensions before
    /// touching a Metal device or checkpoint (host bounds check only; the
    /// Metal open is not ported).
    #[test]
    fn model_load_validates_huge_dimensions_before_touching_a_metal_device_or_checkpoint() {
        let huge = usize::MAX - (cfg::PIXELS_PER_ROW - 1);
        assert_eq!(
            Err(ScratchError::ImageTooLarge),
            validate_load(1, huge, huge)
        );
        assert_eq!(
            Err(ScratchError::PromptTooLong),
            validate_load(cfg::MAX_TEXT + 1, 16, 16)
        );
    }
}
