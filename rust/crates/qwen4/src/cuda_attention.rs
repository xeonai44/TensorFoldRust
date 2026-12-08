//! Geometry-aware launches reuse Flash Next's maintained QSA kernels,
//! without changing their arithmetic or images.
//!
//! Port of `zig/src/families/qwen4/cuda_attention.zig` (156 lines) — the
//! host half: the geometry, the call, and the 23 bound buffers' sizes. The
//! `Kernels` loads/launches (cuda_attention.zig:63-156) ride the CUDA device
//! tranche.

use crate::config::Config;
use crate::fields::{Problem, UnsupportedQwen4};

/// The attention geometry (upstream cuda_attention.zig:5 Geometry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub heads: usize,
    pub kv: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub rotary: usize,
    pub ratio: usize,
    pub top: usize,
}

/// The attention refusals (upstream's `error.Qwen4Attention*` set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionError {
    Qwen4AttentionShape,
    Qwen4AttentionBuffer,
    Qwen4AttentionAlignment,
    Qwen4AttentionAlias,
    Qwen4AttentionContext,
    Qwen4AttentionThreads,
}

impl std::fmt::Display for AttentionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AttentionError::Qwen4AttentionShape => "Qwen4AttentionShape",
            AttentionError::Qwen4AttentionBuffer => "Qwen4AttentionBuffer",
            AttentionError::Qwen4AttentionAlignment => "Qwen4AttentionAlignment",
            AttentionError::Qwen4AttentionAlias => "Qwen4AttentionAlias",
            AttentionError::Qwen4AttentionContext => "Qwen4AttentionContext",
            AttentionError::Qwen4AttentionThreads => "Qwen4AttentionThreads",
        })
    }
}

impl std::error::Error for AttentionError {}

impl Geometry {
    /// The admitted config's geometry, refused by name (upstream
    /// cuda_attention.zig:13 of).
    pub fn of(c: &Config, p: &mut Problem) -> Result<Geometry, UnsupportedQwen4> {
        if c.head_dim != 256 {
            return Err(p.reject("head_dim"));
        }
        if c.heads / c.kv_heads > 16 {
            return Err(p.reject("num_key_value_heads"));
        }
        if c.index_dim != 128 {
            return Err(p.reject("indexer_head_dim"));
        }
        if c.index_heads > 8 {
            return Err(p.reject("indexer_n_heads"));
        }
        if c.index_ratio > 1024 {
            return Err(p.reject("indexer_compress_ratio"));
        }
        let out = Geometry {
            heads: c.heads,
            kv: c.kv_heads,
            index_heads: c.index_heads,
            index_dim: c.index_dim,
            rotary: c.rotary,
            ratio: c.index_ratio,
            top: c.index_budget / c.index_ratio,
        };
        // the geometry's own gate is a shape refusal, not a named field
        out.validate()
            .map_err(|_| p.reject("indexer_budget"))?;
        Ok(out)
    }

    /// The geometry's bounds (upstream cuda_attention.zig:23 validate).
    pub fn validate(&self) -> Result<(), AttentionError> {
        let g = self;
        if g.heads == 0
            || g.kv == 0
            || g.heads % g.kv != 0
            || g.heads / g.kv > 16
            || g.index_heads == 0
            || g.index_heads > 8
            || g.index_dim != 128
            || g.rotary > 128
            || g.rotary % 2 != 0
            || g.ratio == 0
            || g.ratio > 1024
            || g.top == 0
        {
            return Err(AttentionError::Qwen4AttentionShape);
        }
        if g.heads > i32::MAX as usize / 512 || g.kv > i32::MAX as usize / 256 {
            return Err(AttentionError::Qwen4AttentionShape);
        }
        g.top
            .checked_mul(g.ratio)
            .and_then(|v| v.checked_add(g.ratio))
            .ok_or(AttentionError::Qwen4AttentionShape)?;
        Ok(())
    }

    /// The projection's u16 width (upstream cuda_attention.zig:28
    /// projectionWidth).
    pub fn projection_width(&self) -> usize {
        2 * (self.heads + self.kv) * 256 + (self.index_heads + 1) * self.index_dim
    }

    /// The selector ids' width (upstream cuda_attention.zig:31 ids).
    pub fn ids(&self) -> Result<usize, AttentionError> {
        self.top
            .checked_mul(self.ratio)
            .and_then(|v| v.checked_add(self.ratio))
            .ok_or(AttentionError::Qwen4AttentionShape)
    }
}

/// One call's shape (upstream cuda_attention.zig:35 Call).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Call {
    pub rows: usize,
    pub start: usize,
    pub capacity: usize,
    pub eps: f32,
    pub gate: bool,
}

impl Default for Call {
    fn default() -> Call {
        Call {
            rows: 0,
            start: 0,
            capacity: 0,
            eps: 0.0,
            gate: true,
        }
    }
}

/// The dynamic shared bytes the chunks' kernel asks for (upstream
/// cuda_attention.zig:36 shared).
pub const SHARED: u32 = (16 + 32) * (256 + 8) * 2 + 16 * (32 + 8) * 2;

/// The 23 bound buffers' sizes (upstream cuda_attention.zig:37 Sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub bytes: [usize; 23],
    pub score_stride: usize,
    pub chunks: usize,
}

fn mul(values: &[usize]) -> Result<usize, AttentionError> {
    let mut n: usize = 1;
    for v in values {
        n = n.checked_mul(*v).ok_or(AttentionError::Qwen4AttentionShape)?;
    }
    Ok(n)
}

/// Every binding's bytes, the score stride and the chunks (upstream
/// cuda_attention.zig:43 sizes).
pub fn sizes(g: Geometry, p: Call) -> Result<Sizes, AttentionError> {
    g.validate()?;
    if p.rows == 0
        || p.rows > 128
        || p.capacity == 0
        || p.start > p.capacity
        || p.rows > p.capacity - p.start
        || p.capacity > i32::MAX as usize
        || !p.eps.is_finite()
        || p.eps <= 0.0
    {
        return Err(AttentionError::Qwen4AttentionShape);
    }
    let stride = (p.capacity / g.ratio).max(1);
    if mul(&[p.rows, g.projection_width()])? > i32::MAX as usize {
        return Err(AttentionError::Qwen4AttentionShape);
    }
    if mul(&[p.rows, g.heads, 256])? > i32::MAX as usize {
        return Err(AttentionError::Qwen4AttentionShape);
    }
    let limit = g
        .top
        .checked_mul(g.ratio)
        .and_then(|v| v.checked_add(g.ratio - 1))
        .ok_or(AttentionError::Qwen4AttentionShape)?;
    let chunks = p.capacity.min(limit).div_ceil(512);
    let idw = g.ids()?;
    if idw > i32::MAX as usize
        || g.projection_width() > i32::MAX as usize
        || g.top > i32::MAX as usize
    {
        return Err(AttentionError::Qwen4AttentionShape);
    }
    let query = mul(&[p.rows, g.heads, 256, 2])?;
    let key = mul(&[p.capacity, g.kv, 256, 2])?;
    let part = mul(&[p.rows, g.heads, chunks, 4])?;
    Ok(Sizes {
        score_stride: stride,
        chunks,
        bytes: [
            mul(&[p.rows, g.projection_width(), 2])?,
            4,
            1024,
            1024,
            g.index_dim * 4,
            g.index_dim * 4,
            (g.rotary * 2).max(4),
            query,
            key,
            key,
            mul(&[p.rows, g.index_heads, g.index_dim, 2])?,
            mul(&[p.capacity, g.index_dim, 2])?,
            mul(&[p.capacity / g.ratio, g.index_dim, 2])?.max(2),
            mul(&[p.rows, stride, 4])?,
            mul(&[p.rows, idw, 4])?,
            p.rows * 4,
            p.rows * 4,
            part.checked_mul(256).ok_or(AttentionError::Qwen4AttentionShape)?,
            part,
            part,
            query,
            query,
            mul(&[p.rows, g.heads, 8, 4])?,
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_geometry_admits_and_refuses_its_bounds() {
        // upstream carries no test in the file; the walk pins validate
        let g = Geometry {
            heads: 24,
            kv: 4,
            index_heads: 4,
            index_dim: 128,
            rotary: 64,
            ratio: 4,
            top: 2,
        };
        assert_eq!(g.validate(), Ok(()));
        assert_eq!(g.projection_width(), 2 * (24 + 4) * 256 + 5 * 128);
        assert_eq!(g.ids(), Ok(12)); // top * ratio + ratio
        assert_eq!(
            Geometry { heads: 0, ..g }.validate(),
            Err(AttentionError::Qwen4AttentionShape)
        );
        assert_eq!(
            Geometry { heads: 68, kv: 4, ..g }.validate(),
            Err(AttentionError::Qwen4AttentionShape)
        );
        assert_eq!(
            Geometry { index_dim: 64, ..g }.validate(),
            Err(AttentionError::Qwen4AttentionShape)
        );
        assert_eq!(
            Geometry { top: 0, ..g }.validate(),
            Err(AttentionError::Qwen4AttentionShape)
        );
    }

    #[test]
    fn the_sizes_bound_the_window_and_the_rows() {
        let g = Geometry {
            heads: 24,
            kv: 4,
            index_heads: 4,
            index_dim: 128,
            rotary: 64,
            ratio: 4,
            top: 2,
        };
        let p = Call {
            rows: 8,
            start: 0,
            capacity: 64,
            eps: 1e-6,
            gate: true,
        };
        let z = sizes(g, p).unwrap();
        assert_eq!(z.score_stride, 16);
        assert_eq!(z.bytes[0], 8 * g.projection_width() * 2);
        assert_eq!(z.bytes[7], 8 * 24 * 256 * 2);
        assert_eq!(z.bytes[8], 64 * 4 * 256 * 2);
        // a start past the capacity, or rows past its rest, refuses
        assert_eq!(
            sizes(g, Call { start: 65, ..p }),
            Err(AttentionError::Qwen4AttentionShape)
        );
        assert_eq!(
            sizes(g, Call { rows: 129, ..p }),
            Err(AttentionError::Qwen4AttentionShape)
        );
        assert_eq!(
            sizes(g, Call { eps: f32::NAN, ..p }),
            Err(AttentionError::Qwen4AttentionShape)
        );
    }
}
