//! Qwen4's CUDA routed experts: the binding's typed validation (the host
//! half) over the arena's tensor.
//!
//! Port of `zig/src/families/qwen4/cuda_experts.zig` (107 lines) — the
//! `Binding`/`bind` head and the dispatch argument walks once their CUDA
//! types land. The `Experts` device struct (load, forward, buffers) rides
//! the CUDA device tranche.

use crate::arena::{Kind, Tensor};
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
    let elements = t
        .allocated_elements(t.buffer.len())
        .map_err(MoeError::Arena)?;
    Ok(Binding {
        addr: t.buffer.at(t.offset)?,
        elements,
    })
}

/// The CUDA declarations the routed launches use (upstream's comptime `C`).
///
/// The port passes a value (`&C`) where Zig passes a type, so the fake can
/// record what a launch packed.
pub trait Launcher {
    type Function;
    type Stream;
    type Args: Default;

    fn add_addr(&self, args: &mut Self::Args, addr: u64);
    fn add_u32(&self, args: &mut Self::Args, value: u32);
    fn launch(
        &self,
        f: &Self::Function,
        grid: (u32, u32),
        block: u32,
        stream: &Self::Stream,
        args: &mut Self::Args,
    ) -> Result<(), MoeError>;
}

/// The router's one-thread-a-row launch (cuda_experts.zig:13 dispatchRoute).
///
/// # Errors
/// The launch's refusal.
pub fn dispatch_route<C: Launcher>(
    c: &C,
    f: &C::Function,
    stream: &C::Stream,
    scores: Binding,
    ids: Binding,
    weights: Binding,
    rows: usize,
) -> Result<(), MoeError> {
    let mut args = C::Args::default();
    for t in [scores, ids, weights] {
        c.add_addr(&mut args, t.addr);
    }
    c.launch(f, (rows as u32, 1), 1, stream, &mut args)
}

/// The mixture's 128-thread-a-row launch (cuda_experts.zig:19 dispatchMix).
///
/// # Errors
/// The launch's refusal.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_mix<C: Launcher>(
    c: &C,
    f: &C::Function,
    stream: &C::Stream,
    experts: Binding,
    weights: Binding,
    shared: Binding,
    gate: Binding,
    out: Binding,
    rows: usize,
    width: usize,
) -> Result<(), MoeError> {
    let mut args = C::Args::default();
    for t in [experts, weights, shared, gate, out] {
        c.add_addr(&mut args, t.addr);
    }
    c.add_u32(&mut args, width as u32);
    c.launch(
        f,
        (width.div_ceil(128) as u32, rows as u32),
        128,
        stream,
        &mut args,
    )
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

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct Launch {
        f: u32,
        grid: (u32, u32),
        block: u32,
        stream: u32,
        args: Vec<u64>,
    }

    #[derive(Default)]
    struct Fake {
        launches: std::cell::RefCell<Vec<Launch>>,
    }

    impl Launcher for Fake {
        type Function = u32;
        type Stream = u32;
        type Args = Vec<u64>;

        fn add_addr(&self, args: &mut Vec<u64>, addr: u64) {
            args.push(addr);
        }

        fn add_u32(&self, args: &mut Vec<u64>, value: u32) {
            args.push(u64::from(value));
        }

        fn launch(
            &self,
            f: &u32,
            grid: (u32, u32),
            block: u32,
            stream: &u32,
            args: &mut Vec<u64>,
        ) -> Result<(), MoeError> {
            self.launches.borrow_mut().push(Launch {
                f: *f,
                grid,
                block,
                stream: *stream,
                args: std::mem::take(args),
            });
            Ok(())
        }
    }

    fn binding(addr: u64) -> Binding {
        Binding { addr, elements: 1 }
    }

    /// The routed launches pack the addresses in the kernels' order and size
    /// their grids (cuda_experts.zig:13,19).
    #[test]
    fn the_routed_launches_pack_their_arguments() {
        let c = Fake::default();
        dispatch_route(&c, &7, &0, binding(0x10), binding(0x20), binding(0x30), 3).unwrap();
        dispatch_mix(
            &c,
            &9,
            &1,
            binding(1),
            binding(2),
            binding(3),
            binding(4),
            binding(5),
            2,
            300,
        )
        .unwrap();
        let launches = c.launches.borrow();
        assert_eq!(
            launches[0],
            Launch {
                f: 7,
                grid: (3, 1),
                block: 1,
                stream: 0,
                args: vec![0x10, 0x20, 0x30],
            }
        );
        assert_eq!(
            launches[1],
            Launch {
                f: 9,
                grid: (3, 2),
                block: 128,
                stream: 1,
                args: vec![1, 2, 3, 4, 5, 300],
            }
        );
    }
}
