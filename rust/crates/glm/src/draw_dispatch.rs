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
}
