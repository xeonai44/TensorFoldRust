//! A MoE layer's router rows and its affine experts stacked with the shared
//! expert last, any table with has/get/width.
//!
//! Port of `zig/src/core/quant/experts.zig`'s types and `sliceRank` (the host
//! half). The registry reads (`experts`, `routed`) wait on the checkpoint
//! surface they walk.

use crate::quant::aggregate;
use crate::quant::mlx_dequant;
use crate::quant::slice;
use tensorfold_safetensors::Tensor;

/// The shared expert's own projections, at its own (bits, group): gate and up
/// joined along N, then its down (experts.zig:17 Separate).
#[derive(Clone, Debug)]
pub struct Separate<'a> {
    pub gate_up: mlx_dequant::Packed<'a>,
    pub down: mlx_dequant::Packed<'a>,
}

/// A layer's experts, shared last in `fused`/`down`, or beside them in
/// `separate` at another width (then E, not E+1) (experts.zig:20 Experts).
#[derive(Clone, Debug)]
pub struct Experts<'a> {
    pub fused: aggregate::Host<'a>,
    pub gated: bool,
    pub down: aggregate::Host<'a>,
    /// The expert MLP's inner width (rows of the gate, and of the up).
    pub width: usize,
    /// The model width (rows of the down).
    pub dims: usize,
    /// E + 1 when the shared expert is in the stack, E when it runs beside it.
    pub count: usize,
    /// The shared expert at its own width; none when it stacks.
    pub separate: Option<Separate<'a>>,
}

/// The router rows [E + 1, D] with the shared gate last, in bf16 and widened
/// to `rows32`; `remap` is a rank's own ids (experts.zig:35 Routed; upstream
/// stores the remap as a tensor, the port owns its words).
#[derive(Clone, Debug)]
pub struct Routed<'a> {
    pub router: Tensor<'a>,
    pub rows32: Tensor<'a>,
    pub experts: Experts<'a>,
    pub top_k: usize,
    pub remap: Option<Vec<i32>>,
}

/// What the router's rows are checked against: the routed experts, the model
/// width, the experts a token takes (experts.zig:38 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub experts: usize,
    pub hidden: usize,
    pub top_k: usize,
}

/// A rank's contiguous routed experts, the shared one on rank 0, and the
/// remap to its own ids (-1: another rank's) (experts.zig:321 sliceRank).
///
/// # Errors
/// [`aggregate::SliceError::UnevenSplit`] when the experts do not split
/// evenly, or [`aggregate::SliceError::Unsupported`] for a format whose stack
/// cut is not ported.
pub fn slice_rank(x: &mut Routed<'_>, r: slice::Rank) -> Result<(), aggregate::SliceError> {
    // a shared expert beside the stack is not part of the stack's count, so
    // the stack holds E routed experts there
    let total = x.experts.count - usize::from(x.experts.separate.is_none());
    let part_n = slice::even(total, r.world, "experts")?;
    x.experts.fused = aggregate::slice_stack(x.experts.fused.clone(), r, part_n)?;
    x.experts.down = aggregate::slice_stack(x.experts.down.clone(), r, part_n)?;
    x.experts.count = part_n + usize::from(r.rank == 0 && x.experts.separate.is_none());
    // the shared expert beside the stack belongs to rank 0 alone
    if x.experts.separate.is_some() {
        x.experts.separate = if r.rank == 0 {
            x.experts.separate.clone()
        } else {
            None
        };
    }
    let mut remap = vec![-1i32; total + 1];
    for i in 0..part_n {
        remap[r.rank * part_n + i] = i as i32;
    }
    // the shared expert is this rank's last stacked expert only when it
    // stacks; beside the stack it is -1 (no item)
    if r.rank == 0 && x.experts.separate.is_none() {
        remap[total] = part_n as i32;
    }
    x.remap = Some(remap);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::DType;

    static WORDS: [u8; 3 * 2 * 4 * 4] = [0; 96];
    static TABLES: [u8; 3 * 2 * 2 * 2] = [0; 24];
    static W_SHAPE: [usize; 3] = [3, 2, 4];
    static T_SHAPE: [usize; 3] = [3, 2, 2];
    static ROUTER_SHAPE: [usize; 2] = [3, 4];
    static ROWS32_SHAPE: [usize; 2] = [3, 4];
    static ROUTER: [u8; 24] = [0; 24];
    static ROWS32: [u8; 48] = [0; 48];

    /// A three-expert MLX stack (two routed, the shared last) of 2-bit words.
    fn host() -> mlx_dequant::Host<'static> {
        mlx_dequant::Host {
            words: Tensor {
                dtype: DType::U32,
                shape: &W_SHAPE,
                data: &WORDS,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: &T_SHAPE,
                data: &TABLES,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: &T_SHAPE,
                data: &TABLES,
            },
            bits: 2,
            group: 32,
        }
    }

    fn routed() -> Routed<'static> {
        Routed {
            router: Tensor {
                dtype: DType::BF16,
                shape: &ROUTER_SHAPE,
                data: &ROUTER,
            },
            rows32: Tensor {
                dtype: DType::F32,
                shape: &ROWS32_SHAPE,
                data: &ROWS32,
            },
            experts: Experts {
                fused: aggregate::Host::Mlx(mlx_dequant::Packed::from_host(host())),
                gated: false,
                down: aggregate::Host::Mlx(mlx_dequant::Packed::from_host(host())),
                width: 4,
                dims: 4,
                count: 3,
                separate: None,
            },
            top_k: 2,
            remap: None,
        }
    }

    /// Two ranks share the routed stack; rank 0 keeps the shared expert and
    /// each rank's remap names its own ids (experts.zig:321).
    #[test]
    fn a_rank_slices_its_experts_and_keeps_the_shared_one_on_rank_zero() {
        let mut rank0 = routed();
        slice_rank(&mut rank0, slice::Rank { rank: 0, world: 2 }).unwrap();
        assert_eq!(rank0.experts.count, 2);
        assert_eq!(rank0.remap, Some(vec![0, -1, 1]));
        match &rank0.experts.fused {
            aggregate::Host::Mlx(p) => assert_eq!(p.words.shape[0], 2),
            other => panic!("unexpected {other:?}"),
        }

        let mut rank1 = routed();
        slice_rank(&mut rank1, slice::Rank { rank: 1, world: 2 }).unwrap();
        assert_eq!(rank1.experts.count, 1);
        assert_eq!(rank1.remap, Some(vec![-1, 0, -1]));
        match &rank1.experts.fused {
            aggregate::Host::Mlx(p) => assert_eq!(p.words.shape[0], 1),
            other => panic!("unexpected {other:?}"),
        }

        // an uneven stack refuses
        let mut odd = routed();
        odd.experts.count = 4;
        assert_eq!(
            slice_rank(&mut odd, slice::Rank { rank: 0, world: 2 }).err(),
            Some(aggregate::SliceError::UnevenSplit)
        );
    }
}
