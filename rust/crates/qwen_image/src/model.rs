//! Qwen-Image-2.1's transformer host plan: scratch parts and load validation.
//! The Metal model/kernels/weights live behind the device boundary and are
//! not ported here.
//!
//! Port of the host-testable slice of `zig/src/families/qwen_image/model.zig`
//! (277 lines).

use crate::config as cfg;

const H: usize = cfg::HIDDEN;
const D: usize = cfg::HEAD_DIM;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchError {
    ScratchOverflow,
    EmptyPrompt,
    BadImageSize,
    ImageTooLarge,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScratchError::ScratchOverflow => "ScratchOverflow",
            ScratchError::EmptyPrompt => "EmptyPrompt",
            ScratchError::BadImageSize => "BadImageSize",
            ScratchError::ImageTooLarge => "ImageTooLarge",
        })
    }
}

impl std::error::Error for ScratchError {}

pub type Result<T> = std::result::Result<T, ScratchError>;

/// One buffer's parts for `text` prompt rows and `image` rows, each
/// 256-aligned.
///
/// Upstream: `model.zig:14  pub const Scratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scratch {
    pub parts: [usize; 18],
}

impl Scratch {
    fn mul(a: usize, b: usize) -> Result<usize> {
        a.checked_mul(b).ok_or(ScratchError::ScratchOverflow)
    }

    fn add(a: usize, b: usize) -> Result<usize> {
        a.checked_add(b).ok_or(ScratchError::ScratchOverflow)
    }

    /// Upstream: `model.zig:29  pub fn of`.
    ///
    /// # Errors
    /// [`ScratchError`] on empty rows, bad image rows or overflow.
    pub fn of(text: usize, image: usize) -> Result<Scratch> {
        if text == 0 {
            return Err(ScratchError::EmptyPrompt);
        }
        if image == 0 {
            return Err(ScratchError::BadImageSize);
        }
        let rows = text.max(image);
        let keys = Scratch::add(text, image)?;
        let wide = Scratch::mul(rows, H * 2)?;
        let mlp = Scratch::mul(rows, cfg::MLP_WIDTH * 2)?;
        let lat = Scratch::mul(image, cfg::CHANNELS * 2)?;
        let rope = Scratch::mul(keys, D / 2 * 4)?;
        let kv = Scratch::mul(keys, H * 2)?;
        let txt = Scratch::mul(text, cfg::CONTEXT * 2)?;
        if rows > (u32::MAX as usize) / cfg::MLP_WIDTH
            || keys > (u32::MAX as usize) / H
        {
            return Err(ScratchError::ImageTooLarge);
        }
        Ok(Scratch {
            parts: [
                wide, wide, wide, wide, wide, wide, wide, mlp, mlp, wide, kv, kv, lat, lat, txt,
                rope, rope, 5 * H * 2,
            ],
        })
    }

    /// Upstream: `model.zig:48  pub fn bytes`.
    ///
    /// # Errors
    /// [`ScratchError::ScratchOverflow`] on alignment or total overflow.
    pub fn bytes(&self) -> Result<usize> {
        let mut total: usize = 0;
        for &n in &self.parts {
            total = Scratch::add(total, Scratch::add(n, 255)? & !255usize)?;
        }
        Ok(total)
    }
}

/// The host-side bounds check `Model.load` performs before touching a Metal
/// device or checkpoint (model.zig:96-102).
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
    let _scratch_bytes = plan.bytes()?;
    let _store_bytes = Scratch::mul(text, 2 * cfg::LAYERS * H * 2)?;
    Ok(_scratch_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors model.zig:249: scratch for a 1344 x 768 image after a 94-row
    /// prompt.
    #[test]
    fn scratch_for_a_1344_768_image_after_a_94_row_prompt() {
        let s = Scratch::of(94, 4032).unwrap();
        assert_eq!(533_978_112, s.bytes().unwrap());
    }

    /// Mirrors model.zig:254: scratch rejects row products, alignment and total
    /// overflow without allocating.
    #[test]
    fn scratch_rejects_row_products_alignment_and_total_overflow_without_allocating() {
        let huge = usize::MAX;
        assert_eq!(
            Err(ScratchError::ScratchOverflow),
            Scratch::of(huge, 1)
        );
        assert_eq!(
            Err(ScratchError::ScratchOverflow),
            Scratch::of(huge / 2, 1)
        );
        let alignment = Scratch { parts: [huge; 18] };
        assert_eq!(
            Err(ScratchError::ScratchOverflow),
            alignment.bytes()
        );
        let total = Scratch {
            parts: [huge / 4 + 1; 18],
        };
        assert_eq!(Err(ScratchError::ScratchOverflow), total.bytes());
        assert_eq!(Err(ScratchError::EmptyPrompt), Scratch::of(0, 1));
        assert_eq!(Err(ScratchError::BadImageSize), Scratch::of(1, 0));
    }

    /// Mirrors model.zig:266: model load validates huge dimensions before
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
            Err(ScratchError::ScratchOverflow),
            validate_load(usize::MAX, 16, 16)
        );
    }
}
