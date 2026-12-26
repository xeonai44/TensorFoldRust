//! Qwen4 graph HC and dense activation over queue-ordered Vulkan storage.
//!
//! Port of `zig/src/families/qwen4/vulkan_hc.zig` (192 lines) — the op table,
//! push-constant layout, workgroup groups and the host shape/alias gates.
//! Vulkan pipeline creation and dispatch stay with the Vulkan device tranche.

use crate::arena::Kind;
use crate::hc_layout::{Geometry, HcError};

/// The six HC/dense bodies (upstream vulkan_hc.zig:11 Op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Sum,
    Norm,
    Mix,
    Activation,
    Writeback,
    Swiglu,
}

impl Op {
    pub const ALL: [Op; 6] = [
        Op::Sum,
        Op::Norm,
        Op::Mix,
        Op::Activation,
        Op::Writeback,
        Op::Swiglu,
    ];

    pub fn index(self) -> usize {
        match self {
            Op::Sum => 0,
            Op::Norm => 1,
            Op::Mix => 2,
            Op::Activation => 3,
            Op::Writeback => 4,
            Op::Swiglu => 5,
        }
    }
}

/// The write masks (upstream vulkan_hc.zig:14 masks).
pub const MASKS: [u32; 6] = [0b10, 0b1000, 0b1100, 0b10, 0b001, 0b100];
/// The binding counts (upstream vulkan_hc.zig:22 counts).
pub const COUNTS: [u32; 6] = [2, 4, 4, 2, 3, 3];

/// The six compiled shader images (upstream vulkan_hc.zig:12 Shaders).
pub struct Shaders<'a> {
    pub sum: &'a [u8],
    pub norm: &'a [u8],
    pub mix: &'a [u8],
    pub activation: &'a [u8],
    pub writeback: &'a [u8],
    pub swiglu: &'a [u8],
}

/// The HC push constants (upstream vulkan_hc.zig:31 Push).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub rows: u32,
    pub width: u32,
    pub streams: u32,
    pub mode: u32,
    pub eps: f32,
    pub at: [u32; 4],
}

impl Default for Push {
    fn default() -> Push {
        Push {
            rows: 0,
            width: 0,
            streams: 0,
            mode: 0,
            eps: 1e-6,
            at: [0; 4],
        }
    }
}

impl Push {
    /// upstream vulkan_hc.zig:39 init.
    pub fn init(g: Geometry, rows: usize, width: usize) -> Result<Push, HcError> {
        if rows == 0 || rows > 128 || width == 0 || width > 65535 * 256 {
            return Err(HcError::Qwen4HcShape);
        }
        Ok(Push {
            rows: rows as u32,
            width: width as u32,
            streams: g.streams as u32,
            ..Push::default()
        })
    }

    /// upstream vulkan_hc.zig:44 groups.
    pub fn groups(self, op: Op) -> [u32; 3] {
        let streams = match op {
            Op::Sum | Op::Norm | Op::Writeback => self.streams,
            Op::Mix | Op::Activation | Op::Swiglu => 1,
        };
        [self.width.div_ceil(256), self.rows, streams]
    }
}

const _: () = {
    assert!(std::mem::size_of::<Push>() == 36);
    assert!(std::mem::offset_of!(Push, at) == 20);
};

/// A host tensor's shape/layout (upstream arena.Tensor's checked fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorShape {
    pub rows: usize,
    pub width: usize,
    pub kind: Kind,
}

/// The host-visible half of the HC kernels (upstream vulkan_hc.zig:68
/// Kernels): geometry, rounding flag, shape and alias gates.
pub struct Kernels {
    pub geometry: Geometry,
    pub round_product: bool,
}

impl Kernels {
    pub fn new(geometry: Geometry, round_product: bool) -> Result<Kernels, HcError> {
        geometry.validate()?;
        Ok(Kernels {
            geometry,
            round_product,
        })
    }

    /// The `writeback` host gate (upstream vulkan_hc.zig:149): the residual
    /// is the exact in-place wide tensor, the branch is hidden-wide and the
    /// injection is stream-wide.
    pub fn writeback(&self, x: &TensorShape, branch: &TensorShape, injection: &TensorShape, y: &TensorShape) -> Result<Push, HcError> {
        let g = self.geometry;
        let wide = g.hidden * g.streams;
        if x.kind != Kind::Bf16 || x.width != wide {
            return Err(HcError::Qwen4HcShape);
        }
        // The graph uses the exact in-place residual. A second storage
        // binding may not alias it; the port's caller passes y's shape here.
        if y.rows != x.rows || y.width != wide || y.kind != Kind::Bf16 {
            return Err(HcError::Qwen4HcShape);
        }
        if branch.rows != x.rows || branch.width != g.hidden || branch.kind != Kind::Bf16 {
            return Err(HcError::Qwen4HcShape);
        }
        if injection.rows != x.rows
            || injection.width != g.streams
            || injection.kind != Kind::Bf16
        {
            return Err(HcError::Qwen4HcShape);
        }
        let mut p = Push::init(g, x.rows, g.hidden)?;
        p.mode = u32::from(self.round_product);
        Ok(p)
    }

    /// The `hcActivation` host gate (upstream vulkan_hc.zig:128).
    pub fn hc_activation(
        &self,
        x: &TensorShape,
        y: &TensorShape,
        streams: usize,
        injection: bool,
    ) -> Result<Push, HcError> {
        if streams != self.geometry.streams {
            return Err(HcError::Qwen4HcGeometry);
        }
        if x.kind != Kind::Bf16 || y.kind != Kind::Bf16 || x.rows != y.rows || x.width != y.width {
            return Err(HcError::Qwen4HcShape);
        }
        let mut p = Push::init(self.geometry, x.rows, x.width)?;
        p.mode = u32::from(injection);
        Ok(p)
    }

    /// The `hcMix` host gate (upstream vulkan_hc.zig:138).
    pub fn hc_mix(&self, x: &TensorShape) -> Result<Push, HcError> {
        let g = self.geometry;
        let wide = g.hidden * g.streams;
        if x.kind != Kind::Bf16 || x.width != wide {
            return Err(HcError::Qwen4HcShape);
        }
        Push::init(g, x.rows, g.hidden)
    }

    /// The `swiglu` host gate (upstream vulkan_hc.zig:166).
    pub fn swiglu(&self, gate: &TensorShape, up: &TensorShape, y: &TensorShape) -> Result<Push, HcError> {
        if gate.kind != Kind::Bf16
            || up.kind != Kind::Bf16
            || y.kind != Kind::Bf16
            || gate.rows != up.rows
            || gate.rows != y.rows
            || gate.width != up.width
            || gate.width != y.width
        {
            return Err(HcError::Qwen4HcShape);
        }
        Push::init(self.geometry, gate.rows, gate.width)
    }
}

/// The HC kernel error alias.
pub type VulkanHcError = HcError;

#[cfg(test)]
mod tests {
    use super::*;

    /// upstream vulkan_hc.zig:175's test.
    #[test]
    fn vulkan_hc_derives_subgroup_independent_work_and_rejects_non_graph_residuals() {
        let g = Geometry {
            hidden: 2048,
            streams: 4,
        };
        let p = Push::init(g, 13, g.hidden).unwrap();
        assert_eq!(std::mem::size_of::<Push>(), 36);
        assert_eq!(std::mem::offset_of!(Push, at), 20);
        assert_eq!(p.groups(Op::Sum), [8, 13, 4]);
        assert_eq!(p.groups(Op::Mix), [8, 13, 1]);
        assert_eq!(Push::init(g, 1, 4).unwrap().groups(Op::Activation), [1, 1, 1]);
        assert_eq!(Push::init(g, 129, g.hidden).err(), Some(HcError::Qwen4HcShape));

        let x = TensorShape {
            rows: 1,
            width: 8192,
            kind: Kind::Bf16,
        };
        let mut y = x;
        y.width = 8191;
        let k = Kernels {
            geometry: g,
            round_product: true,
        };
        let branch = TensorShape {
            rows: 1,
            width: 2048,
            kind: Kind::Bf16,
        };
        let injection = TensorShape {
            rows: 1,
            width: 4,
            kind: Kind::Bf16,
        };
        assert_eq!(
            k.writeback(&x, &branch, &injection, &y),
            Err(HcError::Qwen4HcShape)
        );
        assert_eq!(
            k.hc_activation(&x, &y, 3, false).err(),
            Some(HcError::Qwen4HcGeometry)
        );
    }

    /// Port-added: the op table stays aligned with the shader descriptors.
    #[test]
    fn op_masks_and_counts_cover_every_body() {
        for op in Op::ALL {
            assert!(MASKS[op.index()] != 0);
            assert!(COUNTS[op.index()] >= 2);
        }
        assert_eq!(Op::ALL[5], Op::Swiglu);
    }
}
