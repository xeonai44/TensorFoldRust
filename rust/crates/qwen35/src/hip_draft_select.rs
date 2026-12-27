//! A hold's chain from the frame's downloads: lanes' shared walker
//! (`core/lanes/draft_tree.zig`) on the rows apart.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/draft/select.zig` (142
//! lines) and its five tests.

use tensorfold_lanes::draft_tree::{LP_TOP};

use crate::hip_draft_config::MAX_TOP;

/// Upstream: `draft/select.zig:6  pub const Candidates`.
pub use tensorfold_lanes::draft_tree::Candidates;
/// Upstream: `draft/select.zig:7  pub const chain`.
pub use tensorfold_lanes::draft_tree::chain;

// a row's candidates fit the walker's arrays
const _: () = assert!(MAX_TOP <= LP_TOP);

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::draft_tree::Apart;
    use tensorfold_engine::Sampling;

    fn test_bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn test_fill(s: &mut u32, scale: f32) -> f32 {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let v = ((*s >> 16) as i32 - 32768) as f32;
        v / 32768.0 * scale
    }

    /// Mirrors `draft/select.zig:18  test "a chain takes each row's best logit when the selector is silent, ties to the earlier candidate"`.
    #[test]
    fn silent_selector_ties_to_earlier_candidate() {
        let ids = [3u32, 1, 2, 0, 1, 2];
        let logits = [1f32, 5.0, 5.0, 2.0, 0.0, -1.0];
        let zero = [0u16; 8];
        let c = Candidates {
            apart: Some(Apart {
                ids: &ids,
                logits: &logits,
                projected: &[0.0; 4],
            }),
            topk: 3,
            rank: 2,
            predecessor: &zero,
            successor: &zero,
            ..Candidates::default()
        };
        let mut out = [0u32; 2];
        chain(&c, 0, &mut out);
        assert_eq!(out, [1, 0]);
    }

    /// Mirrors `draft/select.zig:34  test "the selector's edge after the previous draft can overturn a row's unary order"`.
    #[test]
    fn selector_edge_overturns_unary_order() {
        // vocab 4, rank 1: predecessor 3 pulls candidate 2 up by 1 * 2 * 4 = 8 over candidate 1's lead of 1
        let pred = [
            test_bf16(0.0),
            test_bf16(0.0),
            test_bf16(0.0),
            test_bf16(1.0),
        ];
        let succ = [
            test_bf16(0.0),
            test_bf16(0.0),
            test_bf16(4.0),
            test_bf16(0.0),
        ];
        let ids = [1u32, 2];
        let logits = [3f32, 2.0];
        let c = Candidates {
            apart: Some(Apart {
                ids: &ids,
                logits: &logits,
                projected: &[2.0],
            }),
            topk: 2,
            rank: 1,
            predecessor: &pred,
            successor: &succ,
            ..Candidates::default()
        };
        let mut out = [0u32; 1];
        chain(&c, 3, &mut out);
        assert_eq!(out[0], 2);
        chain(&c, 0, &mut out);
        assert_eq!(out[0], 1);
    }

    /// Mirrors `draft/select.zig:54  test "temperature 0 keeps the logits' order over the noise; a sampled rule is a fixed draw of its seed"`.
    #[test]
    fn temperature_zero_keeps_order_and_sampled_is_fixed() {
        let ids = [7u32, 8, 9];
        let logits = [0.3f32, 0.2, 0.1];
        let zero = [0u16; 10];
        let mut c = Candidates {
            apart: Some(Apart {
                ids: &ids,
                logits: &logits,
                projected: &[0.0],
            }),
            topk: 3,
            rank: 1,
            predecessor: &zero,
            successor: &zero,
            sampling: Some(Sampling {
                seed: 5,
                temperature: 0.0,
                ..Sampling::default()
            }),
            ..Candidates::default()
        };
        let mut out = [0u32; 1];
        chain(&c, 0, &mut out);
        assert_eq!(out[0], 7);
        c.sampling = Some(Sampling {
            seed: 5,
            temperature: 1.0,
            ..Sampling::default()
        });
        c.position = 40;
        chain(&c, 0, &mut out);
        let first = out[0];
        chain(&c, 0, &mut out);
        assert_eq!(first, out[0]);
        let mut seen = false;
        for p in 0..64 {
            c.position = p;
            chain(&c, 0, &mut out);
            seen = seen || out[0] != 7;
        }
        assert!(seen);
    }

    /// Mirrors `draft/select.zig:90  test "fixed rows pick a fixed chain, greedy and sampled"`.
    #[test]
    fn fixed_rows_pick_fixed_chain() {
        let rows = 7usize;
        let topk = 20usize;
        let rank = 8usize;
        let vocab = 64usize;
        let mut s: u32 = 1;
        let mut ids = vec![0u32; rows * topk];
        let mut logits = vec![0f32; rows * topk];
        let mut projected = vec![0f32; rows * rank];
        let mut pred = vec![0u16; vocab * rank];
        let mut succ = vec![0u16; vocab * rank];
        for (id, l) in ids.iter_mut().zip(logits.iter_mut()) {
            *id = test_fill(&mut s, vocab as f32).abs() as u32;
            *l = test_fill(&mut s, 2.0);
        }
        for p in &mut projected {
            *p = test_fill(&mut s, 1.0);
        }
        for (p, q) in pred.iter_mut().zip(succ.iter_mut()) {
            *p = test_bf16(test_fill(&mut s, 0.5));
            *q = test_bf16(test_fill(&mut s, 0.5));
        }
        let mut c = Candidates {
            apart: Some(Apart {
                ids: &ids,
                logits: &logits,
                projected: &projected,
            }),
            topk,
            rank,
            predecessor: &pred,
            successor: &succ,
            ..Candidates::default()
        };
        let mut out = [0u32; 7];
        chain(&c, 5, &mut out);
        assert_eq!(out, [4, 58, 9, 58, 24, 46, 15]);
        c.sampling = Some(Sampling {
            seed: 11,
            temperature: 0.7,
            ..Sampling::default()
        });
        c.position = 100;
        chain(&c, 5, &mut out);
        assert_eq!(out, [4, 37, 52, 58, 46, 54, 61]);
    }

    /// Mirrors `draft/select.zig:126  test "a selector projection between bf16 steps keeps its f32 value (an f16 target's)"`.
    #[test]
    fn selector_projection_keeps_f32_value() {
        // vocab 2, rank 1: hp 1 + 2^-10 lifts candidate 0 over candidate 1's unary 1 + 2^-11; hp at bf16 (1.0) would not
        let pred = [test_bf16(1.0), test_bf16(1.0)];
        let succ = [test_bf16(1.0), test_bf16(0.0)];
        let ids = [0u32, 1];
        let logits = [0f32, 1.0 + 1.0 / 2048.0];
        let c = Candidates {
            apart: Some(Apart {
                ids: &ids,
                logits: &logits,
                projected: &[1.0 + 1.0 / 1024.0],
            }),
            topk: 2,
            rank: 1,
            predecessor: &pred,
            successor: &succ,
            ..Candidates::default()
        };
        let mut out = [0u32; 1];
        chain(&c, 0, &mut out);
        assert_eq!(out[0], 0);
    }
}
