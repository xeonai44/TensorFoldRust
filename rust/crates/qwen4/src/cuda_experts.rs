//! Qwen4's CUDA routed experts: the binding's typed validation (the host
//! half) over the arena's tensor.
//!
//! Port of `zig/src/families/qwen4/cuda_experts.zig` (107 lines) — the
//! `Binding`/`bind` head and the dispatch argument walks once their CUDA
//! types land. The `Experts` device struct (load, forward, buffers) rides
//! the CUDA device tranche.

use crate::arena::{Tensor, Kind};
use crate::moe_quant::{self, MoeError};

/// A routed binding: the device address and the element count
/// (upstream cuda_experts.zig:5 Binding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub addr: u64,
    pub elements: u32,
}

/// The buffer a routed tensor rides: its byte length and the device
/// address of an offset (upstream's `t.buffer.len` / `t.buffer.at`).
pub trait ExpertBuffer {
    fn len(&self) -> usize;

    /// Empty when `len` is zero (the lint's pairing with `len`).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn at(&self, offset: usize) -> Result<u64, MoeError>;
}

/// The binding of a routed tensor: its shape, its allocated element count
/// and its addressed offset (upstream cuda_experts.zig:7 bind).
pub fn bind<B: ExpertBuffer + Copy>(
    t: &Tensor<B>,
    rows: usize,
    width: usize,
    kind: Kind,
) -> Result<Binding, MoeError> {
    moe_quant::shape(t, rows, width, kind)?;
    let elements = t.allocated_elements(t.buffer.len()).map_err(MoeError::Arena)?;
    Ok(Binding {
        addr: t.buffer.at(t.offset)?,
        elements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream fixture's buffer: a length and a fixed base address.
    #[derive(Clone, Copy)]
    struct Mock {
        len: usize,
    }

    impl ExpertBuffer for Mock {
        fn len(&self) -> usize {
            self.len
        }
        fn at(&self, offset: usize) -> Result<u64, MoeError> {
            Ok(1024 + offset as u64)
        }
    }

    #[test]
    fn cuda_routed_bindings_validate_the_suballocation_row_layout_and_type_before_launch() {
        // upstream cuda_experts.zig:85's test
        let good = Tensor {
            buffer: Mock { len: 256 },
            offset: 16,
            rows: 2,
            width: 8,
            kind: Kind::I32,
            allocation_bytes: 64,
        };
        let b = bind(&good, 2, 8, Kind::I32).unwrap();
        assert_eq!(b.addr, 1040);
        assert_eq!(b.elements, 16);
        assert_eq!(
            bind(&good, 3, 8, Kind::I32),
            Err(MoeError::Qwen4RouterShape)
        );
        assert_eq!(
            bind(&good, 2, 8, Kind::Bf16),
            Err(MoeError::Qwen4RouterShape)
        );
        let mut short = good.clone();
        short.allocation_bytes -= 4;
        assert_eq!(
            bind(&short, 2, 8, Kind::I32),
            Err(MoeError::Arena(crate::arena::ArenaError::Qwen4RouterExtent))
        );
        let mut truncated = good.clone();
        truncated.buffer.len = 79;
        assert_eq!(
            bind(&truncated, 2, 8, Kind::I32),
            Err(MoeError::Arena(crate::arena::ArenaError::Qwen4RouterExtent))
        );
    }
}
