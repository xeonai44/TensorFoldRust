//! Gemma 4's image tower host planning: the pinned shape, projection
//! admission and the rotary table's host math.
//!
//! Port of `zig/src/families/gemma4/vision.zig` (351 lines) — the host side.
//! The Metal pipelines, buffers and encoder stay device-bound gaps.

use crate::config::DENSE31B;
use crate::image;
use crate::widths::Width;

pub const WIDTH: usize = 1152;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
pub const DEPTH: usize = 27;
pub const MLP_INTER: usize = 4304;
pub const MAX_PATCHES: usize = image::MAX_BUDGET as usize * image::POOL as usize * image::POOL as usize;
pub const TABLE_ROWS: usize = 10240;
pub const CHUNK: usize = 256;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 100.0;

/// The tensor metadata `projectionFits` reads (ck.Tensor's host fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub rank: usize,
    pub shape: [usize; 8],
    pub bytes: usize,
}

impl TensorInfo {
    #[must_use]
    pub fn new(dtype: DType, rank: usize, shape: &[usize], bytes: usize) -> TensorInfo {
        let mut s = [0usize; 8];
        for (d, v) in shape.iter().enumerate() {
            s[d] = *v;
        }
        TensorInfo {
            dtype,
            rank,
            shape: s,
            bytes,
        }
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.shape[..self.rank].iter().product()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U32,
    Bf16,
    F32,
}

/// The projection as affine_mm reads it at its config width: words
/// [out_hidden, 1152 * bits / 32], bf16 tables (vision.zig:27
/// `projectionFits`).
#[must_use]
pub fn projection_fits(w: &TensorInfo, s: &TensorInfo, b: &TensorInfo, q: Width, out_hidden: usize) -> bool {
    let words = WIDTH * q.bits as usize / 32;
    if w.dtype != DType::U32
        || w.rank != 2
        || w.shape[0] != out_hidden
        || w.shape[1] != words
        || w.count() != out_hidden * words
        || w.bytes != w.count() * 4
    {
        return false;
    }
    for t in [s, b] {
        if t.dtype != DType::Bf16
            || t.rank != 2
            || t.shape[0] != out_hidden
            || t.shape[1] != WIDTH / q.group as usize
            || t.count() != out_hidden * WIDTH / q.group as usize
            || t.bytes != t.count() * 2
        {
            return false;
        }
    }
    true
}

/// fp32 to bf16 as core's bf16_round.bits rounds; NaN stays NaN
/// (vision.zig:298 `bf16`).
#[must_use]
pub fn bf16(x: f32) -> u16 {
    tensorfold_core::bf16_round::bits(x)
}

/// Gemma4VisionRotaryEmbedding, `gw` wide: dims 0-35 by x and 36-71 by y,
/// 18 frequencies twice each, bf16 cos and sin (vision.zig:305 `rope`).
pub fn rope(cs: &mut [u16], sn: &mut [u16], gw: u32, p_count: u32) {
    let half = HEAD_DIM / 2;
    let mut inv = [0f32; HEAD_DIM / 4];
    for (i, f) in inv.iter_mut().enumerate() {
        *f = 1.0 / ROPE_THETA.powf((2 * i) as f32 / half as f32);
    }
    for p in 0..p_count as usize {
        for d in 0..HEAD_DIM {
            let axis = if d < half {
                (p % gw as usize) as f32
            } else {
                (p / gw as usize) as f32
            };
            let angle = axis * inv[(d % half) % (half / 2)];
            cs[p * HEAD_DIM + d] = bf16(angle.cos());
            sn[p * HEAD_DIM + d] = bf16(angle.sin());
        }
    }
}

/// The out_hidden the tower projects into (the dense 31B's hidden).
#[must_use]
pub fn default_out_hidden() -> usize {
    DENSE31B.hidden
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(dtype: DType, rows: usize, cols: usize) -> TensorInfo {
        let bytes = rows * cols * dtype_size(dtype);
        TensorInfo::new(dtype, 2, &[rows, cols], bytes)
    }

    fn dtype_size(d: DType) -> usize {
        match d {
            DType::U32 | DType::F32 => 4,
            DType::Bf16 => 2,
        }
    }

    /// Mirrors vision.zig:334: the projection is admitted only as packed u32
    /// words at its width with bf16 scales and biases per group.
    #[test]
    fn the_projection_is_admitted_only_as_packed_u32_words_at_its_width_with_bf16_scales_and_biases_per_group() {
        let out_hidden = DENSE31B.hidden;
        let four = Width { bits: 4, group: 64 };
        let words = of(DType::U32, out_hidden, WIDTH / 8);
        let scales = of(DType::Bf16, out_hidden, WIDTH / 64);
        assert!(projection_fits(&words, &scales, &scales, four, out_hidden));
        let f32s = of(DType::F32, out_hidden, WIDTH / 64);
        assert!(!projection_fits(&words, &f32s, &scales, four, out_hidden));
        assert!(!projection_fits(&words, &scales, &f32s, four, out_hidden));
        let group32 = of(DType::Bf16, out_hidden, WIDTH / 32);
        assert!(!projection_fits(&words, &group32, &group32, four, out_hidden));
        let mut short = scales;
        short.bytes -= 2;
        assert!(!projection_fits(&words, &scales, &short, four, out_hidden));
        let mut flat = scales;
        flat.rank = 1;
        assert!(!projection_fits(&words, &flat, &scales, four, out_hidden));
        assert!(!projection_fits(
            &of(DType::U32, out_hidden + 1, WIDTH / 8),
            &scales,
            &scales,
            four,
            out_hidden
        ));
        assert!(!projection_fits(
            &of(DType::Bf16, out_hidden, WIDTH / 8),
            &scales,
            &scales,
            four,
            out_hidden
        ));
        let eight = Width { bits: 8, group: 64 };
        assert!(projection_fits(
            &of(DType::U32, out_hidden, WIDTH / 4),
            &scales,
            &scales,
            eight,
            out_hidden
        ));
        assert!(!projection_fits(&words, &scales, &scales, eight, out_hidden));
    }

    /// Port-added: the rotary table's two axes and bf16 values land in their
    /// planned slots.
    #[test]
    fn port_added_rope_writes_bf16_cos_and_sin_for_both_axes() {
        let p = 4u32;
        let gw = 2u32;
        let mut cs = vec![0u16; p as usize * HEAD_DIM];
        let mut sn = vec![0u16; p as usize * HEAD_DIM];
        rope(&mut cs, &mut sn, gw, p);
        // position 0 has axis 0 on both axes: cos 1, sin 0
        for d in 0..HEAD_DIM {
            assert_eq!(bf16(1.0), cs[d]);
            assert_eq!(0u16, sn[d]);
        }
        // dims 36..71 read y = p / gw: row 3 has y = 1
        let mut diffs = 0;
        for d in 0..HEAD_DIM {
            if cs[3 * HEAD_DIM + d] != cs[0] {
                diffs += 1;
            }
        }
        assert!(diffs > 0);
    }
}
