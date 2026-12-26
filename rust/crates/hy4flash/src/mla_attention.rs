//! Launch shape for absorbed attention over retained physical KV slots.
//!
//! Port of `zig/src/families/hy4_flash/mla_attention.zig` (57 lines).

/// Upstream: `mla_attention.zig:5  pub const chunk_keys`.
pub const CHUNK_KEYS: u32 = 512;
/// `1 / sqrt(192 + 64)`, before absorbing the key projection
/// (`mla_attention.zig:6`).
pub const SCORE_SCALE: f32 = 0.0625;

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4CacheWrite,
    EmptyHy4AttentionShape,
    UnsupportedHy4AttentionShape,
    WrongHy4AttentionChunks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadHy4CacheWrite => "BadHy4CacheWrite",
            Error::EmptyHy4AttentionShape => "EmptyHy4AttentionShape",
            Error::UnsupportedHy4AttentionShape => "UnsupportedHy4AttentionShape",
            Error::WrongHy4AttentionChunks => "WrongHy4AttentionChunks",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `mla_attention.zig:8  pub const CacheWrite`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct CacheWrite {
    pub rows: u32,
    pub capacity: u32,
    pub epsilon: f32,
}

impl CacheWrite {
    /// Upstream: `mla_attention.zig:13  CacheWrite.check`.
    ///
    /// # Errors
    /// [`Error::BadHy4CacheWrite`] outside the kernel's bounds.
    pub fn check(self) -> Result<(), Error> {
        if self.rows == 0
            || self.rows > u32::from(u16::MAX)
            || self.capacity == 0
            || self.capacity > i32::MAX as u32
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(Error::BadHy4CacheWrite);
        }
        Ok(())
    }
}

/// Upstream: `mla_attention.zig:22  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Shape {
    pub rows: u32,
    pub heads: u32,
    pub key_stride: u32,
    pub chunks: u32,
}

impl Shape {
    /// Upstream: `mla_attention.zig:28  Shape.init`.
    ///
    /// # Errors
    /// [`Error::EmptyHy4AttentionShape`] for a zero dimension, or
    /// [`Error::UnsupportedHy4AttentionShape`] beyond the launch bounds.
    pub fn init(rows: u32, heads: u32, key_stride: u32) -> Result<Shape, Error> {
        if rows == 0 || heads == 0 || key_stride == 0 {
            return Err(Error::EmptyHy4AttentionShape);
        }
        let chunks = (key_stride - 1) / CHUNK_KEYS + 1;
        if chunks > u32::from(u16::MAX) || rows > u32::from(u16::MAX) || heads > 64 {
            return Err(Error::UnsupportedHy4AttentionShape);
        }
        Ok(Shape {
            rows,
            heads,
            key_stride,
            chunks,
        })
    }

    /// Upstream: `mla_attention.zig:38  Shape.partialHeads`.
    #[must_use]
    pub fn partial_heads(self) -> usize {
        self.rows as usize * self.heads as usize * self.chunks as usize
    }

    /// Upstream: `mla_attention.zig:42  Shape.scratchBytes`.
    #[must_use]
    pub fn scratch_bytes(self) -> usize {
        self.partial_heads() * (crate::mla_weights::LATENT + 2) * std::mem::size_of::<f32>()
    }

    /// Upstream: `mla_attention.zig:46  Shape.check`.
    ///
    /// # Errors
    /// The derived shape refusal or [`Error::WrongHy4AttentionChunks`].
    pub fn check(self) -> Result<(), Error> {
        let derived = Shape::init(self.rows, self.heads, self.key_stride)?;
        if self.chunks != derived.chunks {
            return Err(Error::WrongHy4AttentionChunks);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: mla_attention.zig:48 "dispatch geometry covers sliding and
    /// sparse tails".
    #[test]
    fn dispatch_geometry_covers_sliding_and_sparse_tails() {
        for (len, chunks) in [
            (511u32, 1u32),
            (512, 1),
            (513, 2),
            (2047, 4),
            (2048, 4),
            (2049, 5),
        ] {
            let shape = Shape::init(8, 32, len).unwrap();
            shape.check().unwrap();
            assert_eq!(shape.chunks, chunks);
            assert_eq!(
                shape.scratch_bytes(),
                (8 * 32 * (512 + 2) * 4) as usize * chunks as usize
            );
        }
        assert_eq!(
            Shape::init(1, 64, 0),
            Err(Error::EmptyHy4AttentionShape)
        );
        assert_eq!(
            Shape::init(1, 65, 512),
            Err(Error::UnsupportedHy4AttentionShape)
        );
    }

    /// Port-added: a stale chunk count and a non-positive epsilon are refused.
    #[test]
    fn port_added_attention_shape_refuses_stale_chunks_and_bad_epsilon() {
        let stale = Shape {
            rows: 8,
            heads: 32,
            key_stride: 513,
            chunks: 1,
        };
        assert_eq!(stale.check(), Err(Error::WrongHy4AttentionChunks));
        let write = CacheWrite {
            rows: 1,
            capacity: 4,
            epsilon: 0.0,
        };
        assert_eq!(write.check(), Err(Error::BadHy4CacheWrite));
    }
}
