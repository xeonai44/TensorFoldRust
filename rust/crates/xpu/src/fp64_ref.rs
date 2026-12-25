//! int4 GEMMs against FP64 references (XPU_FP64_REF) and teacher-forced top
//! tokens (XPU_FIDELITY), runner only.
//!
//! Port of `zig/src/xpu/fp64_ref.zig` (506 lines). The GPU probe/checkpoint
//! extract walks need the XPU runtime; the fp16 ordering, error statistics
//! and stored-part column layout are ported.

use crate::qwen27_config;

/// fp16 values in their order on the line: the distance between two of them
/// counts the fp16 steps between them.
///
/// Upstream: `fp64_ref.zig:83  fn ordered`.
pub fn ordered(h: u16) -> i32 {
    if h & 0x8000 != 0 {
        -i32::from(h & 0x7fff)
    } else {
        i32::from(h)
    }
}

/// Upstream: `fp64_ref.zig:88  fn ulps`.
pub fn ulps(a: u16, b: u16) -> u32 {
    ordered(a).abs_diff(ordered(b))
}

/// One stored part of a projection: MLX affine (words [N, K/8]), GPTQ sym
/// (qweight [K/8, N]) or the device layout.
///
/// Upstream: `fp64_ref.zig:93  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartFormat {
    Mlx,
    Gptq,
    Dev,
}

#[derive(Clone, Copy)]
pub struct Part<'a> {
    pub fmt: PartFormat,
    pub w: &'a [u8],
    pub s: &'a [u8],
    pub b: &'a [u8],
    pub n: usize,
    pub k: usize,
    pub gs: usize,
    pub col0: usize,
    pub base: usize,
    pub ilv: usize,
    pub nt: usize,
}

impl Part<'_> {
    /// Upstream: `fp64_ref.zig:102  pub fn col`.
    pub fn col(&self, n: usize) -> usize {
        if self.ilv != 0 {
            (n / 16) * 32 + (self.ilv - 1) * 16 + n % 16
        } else {
            self.col0 + n
        }
    }
}

/// The FP64 reference's per-column widths of one layer.
///
/// Upstream: `fp64_ref.zig`'s layer geometry (`q.D`, `q.FF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerWidths {
    pub hidden: usize,
    pub intermediate: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub gdn_heads: usize,
    pub gdn_key_heads: usize,
}

impl LayerWidths {
    pub const fn default_27b() -> LayerWidths {
        LayerWidths {
            hidden: qwen27_config::HIDDEN,
            intermediate: qwen27_config::INTERMEDIATE,
            q_heads: 24,
            kv_heads: 4,
            gdn_heads: 48,
            gdn_key_heads: 16,
        }
    }
}

/// Upstream: `fp64_ref.zig:175  pub const ColBuf`.
pub struct ColBuf {
    pub words: Vec<u32>,
    pub s: Vec<f32>,
    pub b: Vec<f32>,
    pub scratch: Vec<u8>,
}

impl ColBuf {
    pub fn new(k: usize, gs: usize, scratch: usize) -> ColBuf {
        let kw = k / 8;
        let groups = k / gs;
        ColBuf {
            words: vec![0; kw],
            s: vec![0.0; groups],
            b: vec![0.0; groups],
            scratch: vec![0; scratch],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: fp16 ordering and ulp distance follow upstream's sign
    /// mapping, and stacked gate|up parts interleave by 16 columns.
    #[test]
    fn fp16_ordering_ulp_distance_and_interleaved_part_columns() {
        assert_eq!(ordered(0x3c00), 0x3c00);
        assert_eq!(ordered(0xbc00), -0x3c00);
        assert_eq!(ulps(0x3c00, 0x3c01), 1);
        assert_eq!(ulps(0x3c00, 0xbc00), 0x7800);
        let p = Part {
            fmt: PartFormat::Mlx,
            w: &[],
            s: &[],
            b: &[],
            n: 128,
            k: 5120,
            gs: 64,
            col0: 0,
            base: 0,
            ilv: 1,
            nt: 0,
        };
        assert_eq!(p.col(0), 0);
        assert_eq!(p.col(16), 32);
        assert_eq!(p.col(17), 33);
        let up = Part { ilv: 2, ..p };
        assert_eq!(up.col(0), 16);
        let dense = Part { col0: 7, ilv: 0, ..p };
        assert_eq!(dense.col(3), 10);
    }
}
