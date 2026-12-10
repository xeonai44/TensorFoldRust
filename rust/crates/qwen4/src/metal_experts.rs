//! The routed-expert constant records and the routed tensor check.
//!
//! Port of `families/qwen4/metal_experts.zig` (103 lines): the [`Route`] and
//! [`Mix`] records `moe_route.metal` reads and `checked`. The `Experts`
//! device struct (its load over the tfq5 tables and layer store, and its
//! forward's route/encode/mix) rides the tfq5 device tranche.

use crate::arena::{Kind, Tensor};
use crate::moe_quant::{self, MoeError};

/// These scalar fields mirror the constant buffers in moe_route.metal
/// (metal_experts.zig:5 Route).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Route {
    pub width: u32,
    pub top: u32,
    pub rows: u32,
    pub logits: u32,
    pub picks: u32,
    pub weights: u32,
}

/// (metal_experts.zig:6 Mix).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mix {
    pub width: u32,
    pub rows: u32,
    pub experts: u32,
    pub weights: u32,
    pub shared: u32,
    pub gate: u32,
    pub out: u32,
}

/// A device buffer's byte length (upstream's `t.buffer.length()`).
pub(crate) trait BufferLen {
    fn len(&self) -> usize;

    #[expect(
        dead_code,
        reason = "paired with len for clippy; the routed check reads only len"
    )]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl BufferLen for tensorfold_metal::Buffer {
    fn len(&self) -> usize {
        self.len
    }
}

/// A routed tensor's shape checked, then its allocated element count
/// (metal_experts.zig:9 checked).
///
/// # Errors
/// [`MoeError::Qwen4RouterShape`] for a mismatched row/width/kind, or the
/// arena's extent refusal when the allocation cannot hold the view.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the Metal EXL8 kernel half binds it next")
)]
pub(crate) fn checked<Buf: Copy + BufferLen>(
    t: &Tensor<Buf>,
    rows: usize,
    width: usize,
    kind: Kind,
) -> Result<u32, MoeError> {
    moe_quant::shape(t, rows, width, kind)?;
    t.allocated_elements(t.buffer.len())
        .map_err(MoeError::Arena)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream fixture's buffer: a byte length.
    #[derive(Clone, Copy)]
    struct Mock {
        len: usize,
    }

    impl BufferLen for Mock {
        fn len(&self) -> usize {
            self.len
        }
    }

    /// The records keep moe_route.metal's constant-buffer layouts, and a
    /// routed tensor is checked before it can reach a kernel.
    /// (metal_experts.zig carries no test; this walk pins the ABI and the
    /// check.)
    #[test]
    fn the_route_records_keep_the_kernels_layout_and_the_tensor_check() {
        assert_eq!(std::mem::size_of::<Route>(), 24);
        assert_eq!(std::mem::size_of::<Mix>(), 28);
        let good = Tensor {
            buffer: Mock { len: 256 },
            offset: 16,
            rows: 2,
            width: 8,
            kind: Kind::I32,
            allocation_bytes: 64,
        };
        assert_eq!(checked(&good, 2, 8, Kind::I32), Ok(16));
        assert_eq!(
            checked(&good, 3, 8, Kind::I32),
            Err(MoeError::Qwen4RouterShape)
        );
        assert_eq!(
            checked(&good, 2, 8, Kind::Bf16),
            Err(MoeError::Qwen4RouterShape)
        );
        let mut short = good.clone();
        short.allocation_bytes -= 4;
        assert_eq!(
            checked(&short, 2, 8, Kind::I32),
            Err(MoeError::Arena(crate::arena::ArenaError::Qwen4RouterExtent))
        );
        let mut truncated = good;
        truncated.buffer.len = 79;
        assert_eq!(
            checked(&truncated, 2, 8, Kind::I32),
            Err(MoeError::Arena(crate::arena::ArenaError::Qwen4RouterExtent))
        );
    }
}
