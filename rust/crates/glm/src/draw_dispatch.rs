//! The sampler's production binding path (shared tf_sample_full, rules through gpu_rule).
//!
//! Port of `zig/src/families/glm/draw_dispatch.zig` (115 lines): the pure
//! binding layout (`Bindings`) and kernel-name selector. The Metal encoder
//! calls (`encodeSampled`, `encodeGreedy`, `mask`, `encode`, `maskAndDraw`)
//! ride the Metal `ComputeEncoder` and are not part of this host slice.

use crate::draw_rule as draw;

/// Upstream's `rules` alias.
pub use crate::draw_rule as rules;

/// The shared kernel's per-row binding arrays (its buffer ABI), one row a rule, in row order.
///
/// Upstream: `draw_dispatch.zig:7  pub const Bindings`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bindings {
    pub seeds: [u32; 2 * draw::MAX_ROWS],
    pub positions: [u32; draw::MAX_ROWS],
    pub cfgs: [f32; 4 * draw::MAX_ROWS],
    pub caps: [u32; draw::MAX_ROWS],
}

impl Default for Bindings {
    fn default() -> Bindings {
        Bindings {
            seeds: [0; 2 * draw::MAX_ROWS],
            positions: [0; draw::MAX_ROWS],
            cfgs: [0.0; 4 * draw::MAX_ROWS],
            caps: [0; draw::MAX_ROWS],
        }
    }
}

impl Bindings {
    /// Pack the already canonical gpu_rule.rule values without recomputing temperature or min-p.
    ///
    /// Upstream: `draw_dispatch.zig:14  pub fn init`.
    pub fn init(payload: &draw::Payload) -> Bindings {
        let mut b = Bindings::default();
        for (r, rule) in payload.rules[..payload.header.n as usize].iter().enumerate() {
            b.seeds[2 * r] = rule.seed_lo;
            b.seeds[2 * r + 1] = rule.seed_hi;
            b.positions[r] = rule.position;
            b.cfgs[4 * r] = rule.inv_t;
            b.cfgs[4 * r + 1] = rule.top_p;
            b.cfgs[4 * r + 2] = rule.near;
            b.cfgs[4 * r + 3] = rule.min_log;
            b.caps[r] = rule.top_k;
        }
        b
    }
}

/// The shared kernel's function name for a payload: tf_sample_full, `_ids` when rows map ids.
///
/// Upstream: `draw_dispatch.zig:28  pub fn kernelName`.
pub fn kernel_name(mapped: bool) -> &'static str {
    if mapped {
        "tf_sample_full_ids"
    } else {
        "tf_sample_full"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::Sampling;

    #[test]
    fn dispatch_bindings_preserve_canonical_shared_rules_bit_for_bit() {
        // upstream draw_test.zig:244
        let configs = [
            Sampling {
                seed: 0xFFFF_FFFF_1234_5678,
                temperature: 0.7,
                top_k: 3000,
                top_p: 0.5,
                min_p: 0.8,
            },
            Sampling {
                seed: 2,
                temperature: 1e-9,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
            Sampling {
                seed: 3,
                temperature: 1.3,
                top_k: 0,
                top_p: 0.9,
                min_p: 1e-30,
            },
        ];
        for s in configs {
            let draws = draw::prompt_draws(Some(s), 8192, 154880);
            let payload = draw::Payload::init(Some(&draws), 1, 154880);
            let bindings = Bindings::init(&payload);
            let shared = draw::rule_of(s, 0, 154880);
            assert_eq!([shared.seed_lo, shared.seed_hi], bindings.seeds[0..2]);
            assert_eq!(
                [shared.inv_t, shared.top_p, shared.near, shared.min_log],
                bindings.cfgs[0..4]
            );
            assert_eq!(8192, bindings.positions[0]);
            assert_eq!(shared.top_k, bindings.caps[0]);
        }
        assert_eq!("tf_sample_full", kernel_name(false));
        assert_eq!("tf_sample_full_ids", kernel_name(true));
    }

    #[test]
    fn the_host_references_plan_keeps_its_contract_the_glm_fixtures_hold_against_gpu_full() {
        // upstream draw_test.zig:126
        use tensorfold_lanes::gpu_full;
        let equal_logits = vec![0.0f32; 2048];
        let s = Sampling {
            seed: 1,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.75,
            min_p: 0.0,
        };
        let p = gpu_full::plan(&equal_logits, s);
        assert_eq!(1535, p.cut.id);
        let big = vec![0.0f32; 4096];
        let p2 = gpu_full::plan(
            &big,
            Sampling {
                seed: 5,
                temperature: 1.0,
                top_k: 0,
                top_p: 0.5,
                min_p: 0.0,
            },
        );
        assert!(p2.cut.id >= 2047);
    }

    #[test]
    fn host_reference_top_k_1_with_min_p_keeps_only_argmax() {
        // upstream draw_test.zig:138
        use tensorfold_lanes::gpu_full;
        let mut logits = vec![-0.1f32; 2048];
        logits[0] = 0.0;
        let s = Sampling {
            seed: 1,
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.99,
        };
        let p = gpu_full::plan(&logits, s);
        for pos in 0..16u32 {
            let id = gpu_full::race(&logits, &p, s.seed, pos, None);
            assert_eq!(0, id);
        }
    }

    #[test]
    fn the_reviews_equal_logit_fixture_draws_across_the_whole_vocabulary_not_its_first_1024() {
        // upstream draw_test.zig:150
        use tensorfold_lanes::gpu_full;
        let logits = vec![0.0f32; 2048];
        let s = Sampling {
            seed: 1,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let p = gpu_full::plan(&logits, s);
        let mut tail = 0u32;
        for pos in 0..200u32 {
            let id = gpu_full::race(&logits, &p, s.seed, pos, None);
            assert!(id < 2048);
            tail += u32::from(id >= 1024);
        }
        assert!((50..=150).contains(&tail));
    }

    #[test]
    fn host_reference_large_top_k_boundary_is_not_truncated() {
        // upstream draw_test.zig:164
        use tensorfold_lanes::gpu_full;
        let logits = vec![0.0f32; 4096];
        let s = Sampling {
            seed: 9,
            temperature: 1.0,
            top_k: 3000,
            top_p: 1.0,
            min_p: 0.0,
        };
        let p = gpu_full::plan(&logits, s);
        assert_eq!(2999, p.top.id);
        for pos in 0..64u32 {
            let id = gpu_full::race(&logits, &p, s.seed, pos, None);
            assert!(id < 3000);
        }
    }

    #[test]
    fn a_queued_rounds_single_row_rule_keys_at_the_position_the_core_queued_the_draw_at() {
        // upstream draw_test.zig:217
        use tensorfold_lanes::gpu_full;
        let vocab: u32 = 154_880;
        let s = Sampling {
            seed: 0x9ABC_DEF0_1234_5678,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        let cache_len: u32 = 4224;
        let mut d = draw::Draws::default();
        d.rules[0] = draw::rule_of(s, cache_len, vocab);
        d.n = 1;
        let rule = d.at(0).unwrap();
        assert!(!draw::Rule::is_greedy(rule));
        assert_eq!(cache_len, rule.position);
        let reference = [0.75f32];
        let p = gpu_full::plan(&reference, s);
        assert_eq!(
            gpu_full::sample(&reference, s, cache_len, None),
            gpu_full::race(&reference, &p, s.seed, cache_len, None)
        );
        let cold = Sampling {
            seed: 1,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let mut none = draw::Draws::default();
        if cold.temperature > 0.0 {
            none.rules[0] = draw::rule_of(cold, cache_len, vocab);
            none.n = 1;
        }
        assert_eq!(0, none.n);
    }
}
