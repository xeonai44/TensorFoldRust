//! The prompt stage's host case file: the command-line request and the
//! picture case's tensors, tf-h3-image's layout.
//!
//! Port of `zig/src/families/h3/prompt_case.zig` (41 lines).

use tensorfold_core::checkpoint_fixture::{self, Entry};

use crate::picture::{self, Size};
use crate::picture_prompt::Presentation;

/// A text-to-image request: the size asked for, the seed and the smallest
/// area drawn (prompt_case.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub size: Size,
    pub seed: u64,
    pub min_area: u64,
}

/// The case writer's refusals: its own and the picture's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSize,
    InvalidCharacter,
    H3BadPictureSize,
    H3BadPictureGrid,
    H3BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSize => "BadSize",
            Error::InvalidCharacter => "InvalidCharacter",
            Error::H3BadPictureSize => "H3BadPictureSize",
            Error::H3BadPictureGrid => "H3BadPictureGrid",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Self {
        match e {
            picture::Error::H3BadPictureSize => Error::H3BadPictureSize,
            picture::Error::H3BadPictureGrid => Error::H3BadPictureGrid,
            picture::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadPictureSize,
        }
    }
}

/// `WIDTHxHEIGHT` on the command line (prompt_case.zig:8).
///
/// # Errors
/// [`Error::BadSize`] without an `x`, [`Error::InvalidCharacter`] for a
/// side that is not a number.
pub fn size(text: &str) -> Result<Size, Error> {
    let (w, h) = text.split_once('x').ok_or(Error::BadSize)?;
    Ok(Size {
        width: w.parse().map_err(|_| Error::InvalidCharacter)?,
        height: h.parse().map_err(|_| Error::InvalidCharacter)?,
    })
}

/// A presentation as a case file: the request, size and seed rows, `extra`
/// tensors, ids, text rows; data at 16 bytes (prompt_case.zig:16).
///
/// # Errors
/// A canvas, grid or start-rows refusal.
pub fn write(
    hidden: usize,
    p: &Presentation,
    text: &[u16],
    request: Option<Request>,
    draw: &mut dyn FnMut(u64, &mut [f32]),
    extra: &[Entry<'_>],
) -> Result<Vec<u8>, Error> {
    let t = p.ids.len();
    let ids: Vec<i32> = p.ids.iter().map(|id| *id as i32).collect();
    let ids_bytes = i32_bytes(&ids);
    let tags_bytes = i32_bytes(&p.tags);
    let text_bytes: Vec<u8> = text.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut entries: Vec<Entry<'_>> = Vec::new();
    let pair = [2usize];
    let noise_shape;
    let dims_bytes;
    let start_bytes;
    if let Some(r) = request {
        // the canvas and the seed's starting rows, ahead of the two-byte text
        // so every tensor stays aligned
        let canvas = picture::canvas(r.size.width, r.size.height, r.min_area)?;
        let grid = picture::grid_of(canvas)?;
        let start = picture::start_rows(grid, r.seed, draw)?;
        let dims: [i32; 4] = [
            canvas.width as i32,
            canvas.height as i32,
            r.size.width as i32,
            r.size.height as i32,
        ];
        dims_bytes = i32_bytes(&dims);
        start_bytes = f32_bytes(&start);
        noise_shape = [start.len() / picture::ROW_WIDTH, picture::ROW_WIDTH];
        entries.push(Entry {
            name: "canvas",
            dtype: "I32",
            shape: &pair,
            bytes: &dims_bytes[..8],
        });
        entries.push(Entry {
            name: "requested",
            dtype: "I32",
            shape: &pair,
            bytes: &dims_bytes[8..],
        });
        entries.push(Entry {
            name: "noise",
            dtype: "F32",
            shape: &noise_shape,
            bytes: &start_bytes,
        });
    }
    entries.extend_from_slice(extra);
    let row_shape = [t];
    let text_shape = [t, hidden];
    entries.push(Entry {
        name: "text_tags",
        dtype: "I32",
        shape: &row_shape,
        bytes: &tags_bytes,
    });
    entries.push(Entry {
        name: "ids",
        dtype: "I32",
        shape: &row_shape,
        bytes: &ids_bytes,
    });
    entries.push(Entry {
        name: "text",
        dtype: "BF16",
        shape: &text_shape,
        bytes: &text_bytes,
    });
    Ok(checkpoint_fixture::aligned(&entries))
}

/// The little-endian bytes of i32 words.
fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The little-endian bytes of f32 values.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
