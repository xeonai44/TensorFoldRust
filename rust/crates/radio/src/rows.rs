//! Image rows for the prompt: which images a pass needs, one device buffer of their rows,
//! the splice into embeddings.
//!
//! Port of `zig/src/families/radio/rows.zig` (83 lines; the row spans and cuts are
//! `tensorfold_core::image_rows`, the device buffer and splice need CUDA and are not
//! ported).

pub use tensorfold_core::image_rows::{cut, total, Cut, Span};

/// The prompt facts of an image the planning pass reads (lanes' `stream.Image`
/// `at` and `tokens` fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptImage {
    pub at: u32,
    pub tokens: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImageSpans,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ImageSpans => "ImageSpans",
        })
    }
}

impl std::error::Error for Error {}

/// The images a prompt pass from `from` reads, in prompt order, their rows back to back
/// from row 0.
///
/// Upstream: `rows.zig:12  pub fn plan`.
pub fn plan(images: &[PromptImage], from: u32) -> Result<Vec<Span>, Error> {
    let mut out = Vec::new();
    let mut row: u32 = 0;
    let mut end: u32 = 0;
    for (i, img) in images.iter().enumerate() {
        if img.at < end || img.tokens == 0 {
            return Err(Error::ImageSpans);
        }
        end = img.at.checked_add(img.tokens).ok_or(Error::ImageSpans)?;
        if end <= from {
            continue; // a restored prefix holds these rows' states already
        }
        out.push(Span {
            at: img.at,
            n: img.tokens,
            row,
            image: i as u32,
        });
        row = row.checked_add(img.tokens).ok_or(Error::ImageSpans)?;
    }
    Ok(out)
}

/// Why a row buffer cannot be sized.
/// Upstream: `rows.zig:42  error.ImageRows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsError {
    ImageRows,
}

impl std::fmt::Display for RowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ImageRows")
    }
}

impl std::error::Error for RowsError {}

/// Bytes a bf16 `[limit, hidden]` row buffer takes; zero or overflowing geometry refuses.
/// Upstream: `rows.zig:42  Rows.init` (limit == 0 or hidden == 0, checked `limit * hidden * 2`).
pub fn buffer_bytes(limit: u32, hidden: usize) -> Result<usize, RowsError> {
    if limit == 0 || hidden == 0 {
        return Err(RowsError::ImageRows);
    }
    let elements = (limit as usize)
        .checked_mul(hidden)
        .ok_or(RowsError::ImageRows)?;
    elements.checked_mul(2).ok_or(RowsError::ImageRows)
}

/// Bytes a pass's rows of `n` take in a bf16 buffer `hidden` wide.
/// Upstream: `rows.zig:34  Rows.bytes`.
#[must_use]
pub fn row_bytes(n: u32, hidden: usize) -> usize {
    n as usize * hidden * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors rows.zig:67 "a pass from a restored point plans only the images that end
    /// past it, rows back to back".
    #[test]
    fn a_pass_from_a_restored_point_plans_only_later_images() {
        let imgs = [
            PromptImage { at: 5, tokens: 256 },
            PromptImage { at: 300, tokens: 300 },
            PromptImage { at: 700, tokens: 256 },
        ];
        let all = plan(&imgs, 0).unwrap();
        assert_eq!(
            all,
            vec![
                Span { at: 5, n: 256, row: 0, image: 0 },
                Span { at: 300, n: 300, row: 256, image: 1 },
                Span { at: 700, n: 256, row: 556, image: 2 },
            ]
        );
        let later = plan(&imgs, 400).unwrap();
        assert_eq!(
            later,
            vec![
                Span { at: 300, n: 300, row: 0, image: 1 },
                Span { at: 700, n: 256, row: 300, image: 2 },
            ]
        );
        assert_eq!(total(&later), 556);
        let overlapping = [imgs[1], imgs[0]];
        assert_eq!(plan(&overlapping, 0), Err(Error::ImageSpans));
        assert_eq!(row_bytes(3, 1280), 3 * 1280 * 2);
    }
}
