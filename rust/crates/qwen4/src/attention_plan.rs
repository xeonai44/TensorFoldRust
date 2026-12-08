//! Shared host metadata describes causal rows and completed index blocks;
//! it never reads inference tensors.
//!
//! Port of `zig/src/families/qwen4/attention_plan.zig` (44 lines).

use crate::cuda_attention::{self, AttentionError, Call, Geometry};

/// The planned rows: each row's position, its completed pooled blocks,
/// its causal end, its key count and whether the index blocks exceed the
/// selected top (upstream attention_plan.zig:4 Plan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub rows: usize,
    pub start: usize,
    pub first_pool: usize,
    pub pool_count: usize,
    pub positions: [i32; 128],
    pub complete: [i32; 128],
    pub ends: [i32; 128],
    pub keys: [i32; 128],
    pub sparse: [i32; 128],
}

impl Plan {
    /// The plan for a call, its sizes validated first (upstream
    /// attention_plan.zig:12 init).
    pub fn init(g: Geometry, p: Call) -> Result<Plan, AttentionError> {
        cuda_attention::sizes(g, p)?;
        let mut out = Plan {
            rows: p.rows,
            start: p.start,
            first_pool: p.start / g.ratio,
            pool_count: (p.start + p.rows) / g.ratio - p.start / g.ratio,
            positions: [0; 128],
            complete: [0; 128],
            ends: [0; 128],
            keys: [0; 128],
            sparse: [0; 128],
        };
        for r in 0..p.rows {
            let end = p.start + r + 1;
            let blocks = end / g.ratio;
            out.positions[r] = (end - 1) as i32;
            out.complete[r] = blocks as i32;
            out.ends[r] = end as i32;
            out.sparse[r] = i32::from(blocks > g.top);
            out.keys[r] = if blocks > g.top {
                g.top * g.ratio + end % g.ratio
            } else {
                end
            } as i32;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_prompt_cut_retains_only_complete_pooled_blocks_and_its_own_causal_tail() {
        // upstream attention_plan.zig:25's test, exhaustive over the cut
        let g = Geometry {
            heads: 24,
            kv: 4,
            index_heads: 4,
            index_dim: 128,
            rotary: 64,
            ratio: 4,
            top: 2,
        };
        for start in 0..20 {
            for rows in 1..17 {
                let p = Call {
                    rows,
                    start,
                    capacity: 64,
                    eps: 1e-6,
                    gate: true,
                };
                let plan = Plan::init(g, p).unwrap();
                assert_eq!((start + rows) / 4 - start / 4, plan.pool_count);
                for r in 0..rows {
                    let one = Plan::init(
                        g,
                        Call {
                            rows: 1,
                            start: start + r,
                            ..p
                        },
                    )
                    .unwrap();
                    assert_eq!(one.positions[0], plan.positions[r]);
                    assert_eq!(one.complete[0], plan.complete[r]);
                    assert_eq!(one.keys[0], plan.keys[r]);
                    assert_eq!(one.sparse[0], plan.sparse[r]);
                }
            }
        }
    }
}
