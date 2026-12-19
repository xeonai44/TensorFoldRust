//! H3 modulation dimensions checked on the host before division, indexing or
//! GPU allocation.
//!
//! Port of `zig/src/families/h3/modulation_shape.zig` (48 lines).

use tensorfold_safetensors::{DType, Entry};

use crate::geometry;

/// The modulation shape's refusals: its own and the geometry's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BadEmbeddingShape,
    H3BadDimension,
    H3BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BadEmbeddingShape => "H3BadEmbeddingShape",
            Error::H3BadDimension => "H3BadDimension",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<geometry::Error> for Error {
    fn from(e: geometry::Error) -> Self {
        match e {
            geometry::Error::H3BadDimension => Error::H3BadDimension,
            geometry::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadEmbeddingShape,
        }
    }
}

/// A linear's element count, its input and weight shapes checked first
/// (modulation_shape.zig:6).
///
/// # Errors
/// [`Error::H3BadDimension`] or [`Error::H3BadEmbeddingShape`].
pub fn linear(x: usize, w: usize, n: usize, rows: usize, k: usize) -> Result<usize, Error> {
    geometry::dimension(n)?;
    geometry::dimension(k)?;
    if x != geometry::product(&[rows, k])? || w != geometry::product(&[n, k])? {
        return Err(Error::H3BadEmbeddingShape);
    }
    let count = geometry::product(&[rows, n])?;
    let _ = geometry::product(&[count, 4])?;
    Ok(count)
}

/// An embedding's width, its four tensors' ranks, dtypes and widths checked
/// (modulation_shape.zig:16).
///
/// # Errors
/// [`Error::H3BadEmbeddingShape`] or [`Error::H3BadDimension`].
pub fn embedding(
    w: &Entry,
    b: &Entry,
    out: &Entry,
    bias: &Entry,
    times: usize,
) -> Result<usize, Error> {
    if w.shape.len() != 2
        || out.shape.len() != 2
        || b.shape.len() != 1
        || bias.shape.len() != 1
        || w.shape[0] != b.shape[0]
        || out.shape[1] != b.shape[0]
        || out.shape[0] != bias.shape[0]
    {
        return Err(Error::H3BadEmbeddingShape);
    }
    for e in [w, b, out, bias] {
        if e.dtype != DType::BF16 && e.dtype != DType::F32 {
            return Err(Error::H3BadEmbeddingShape);
        }
        for n in &e.shape {
            geometry::dimension(*n)?;
        }
    }
    let dim = w.shape[1];
    if dim % 2 != 0 {
        return Err(Error::H3BadEmbeddingShape);
    }
    let _ = geometry::product(&[times, dim, 4])?;
    let _ = geometry::product(&[times, b.shape[0], 4])?;
    let _ = geometry::product(&[times, bias.shape[0], 4])?;
    Ok(dim)
}

/// A projection's output width, every factor a shader dimension
/// (modulation_shape.zig:32).
///
/// # Errors
/// [`Error::H3BadDimension`] or an overflow.
pub fn projection(
    t: usize,
    k: usize,
    groups: usize,
    parts: usize,
    width: usize,
) -> Result<usize, Error> {
    for n in [t, k, groups, parts, width] {
        geometry::dimension(n)?;
    }
    let n = geometry::product(&[groups, parts, width])?;
    geometry::dimension(n)?;
    let _ = geometry::product(&[n, k, 2])?;
    let _ = geometry::product(&[t, n, 2])?;
    Ok(n)
}

/// The modulation lines of `t` timesteps (modulation_shape.zig:41).
///
/// # Errors
/// [`Error::H3BadDimension`] or an overflow.
pub fn tables(t: usize, hidden: usize) -> Result<usize, Error> {
    geometry::dimension(t)?;
    let lines = geometry::product(&[t, 3])?;
    geometry::dimension(lines)?;
    let _ = geometry::product(&[6, lines, hidden, 2])?;
    let _ = geometry::product(&[t, 2, hidden, 2])?;
    Ok(lines)
}
