//! Sampled draws on gathered GLM logits: the host rule/gate and staging
//! arithmetic of `zig/src/families/glm/cuda_sampler.zig` (265 lines).
//!
//! The device `Sampler` (CUDA draws/logprob/grammar kernels, gather and
//! broadcast) stays a device gap, as does the "PROB output is absent from
//! storage and launch" walk over its fields. `RowRules`/`append` and the
//! rule/gate walks are ported; `rule` delegates to `lanes.gpu_rule::rule` as
//! upstream's `cuda.sample.rule` does.

use tensorfold_lanes::Sampling;
use tensorfold_lanes::gpu_rule::{self, Rule};

/// The request's rule as the engine runs it: `None` (or temperature 0)
/// decodes greedily.
///
/// Upstream: `cuda_sampler.zig:12  pub fn check`.
#[must_use]
pub fn check(s: Option<Sampling>) -> Option<Sampling> {
    let x = s?;
    if x.temperature > 0.0 { Some(x) } else { None }
}

/// A decode window's rows (`cuda_state.window_rows`).
pub const WINDOW_ROWS: usize = 32;

/// Each verification row draws under its own sequence's seed and position.
///
/// Upstream: `cuda_sampler.zig:19  pub const RowRules`.
#[derive(Clone, Copy, Debug)]
pub struct RowRules {
    pub rules: [Rule; WINDOW_ROWS],
    pub meta: [i32; WINDOW_ROWS],
    pub len: usize,
}

impl Default for RowRules {
    fn default() -> Self {
        let rule = Rule {
            seed: 0,
            inv_t: 0.0,
            top_p: 0.0,
            near: 0.0,
            min_log: 0.0,
            top_k: 0,
        };
        RowRules {
            rules: [rule; WINDOW_ROWS],
            meta: [0; WINDOW_ROWS],
            len: 0,
        }
    }
}

impl RowRules {
    /// Append `rows` verification rows starting at `first` with rule `r`.
    ///
    /// Upstream: `cuda_sampler.zig:26  pub fn append`.
    ///
    /// # Panics
    /// Where upstream's `std.debug.assert` traps: `first == 0` or the window
    /// would exceed [`WINDOW_ROWS`].
    pub fn append(&mut self, rows: usize, first: u64, r: Rule) {
        assert!(first >= 1 && self.len + rows <= WINDOW_ROWS);
        for i in 0..rows {
            self.rules[self.len] = r;
            self.meta[self.len] = (first - 1 + i as u64) as i32;
            self.len += 1;
        }
    }
}

/// The rule `sample.cu` reads for `s` (`cuda.sample.rule` over
/// `lanes.gpu_rule`).
///
/// Upstream: `cuda_sampler.zig:37  pub fn rule`.
#[must_use]
pub fn rule(s: Sampling) -> Rule {
    gpu_rule::rule(s)
}

/// The gather's BF16 rank blocks occupy the same extent as the whole
/// vocabulary rows.
///
/// Upstream: `cuda_sampler.zig:45  pub fn stagingBytes`.
#[must_use]
pub fn staging_bytes(vocab: usize, rows: usize) -> usize {
    rows * vocab * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_sampler.zig:191` test "rules as nemotron/cuda_sampler
    /// fills them; temperature 0 is greedy".
    #[test]
    fn rules_as_the_sampler_fills_them_and_temperature_zero_is_greedy() {
        let s = Sampling {
            seed: 1234,
            temperature: 0.5,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        };
        let r = rule(check(Some(s)).unwrap());
        assert_eq!(2.0, r.inv_t);
        assert_eq!(20, r.top_k);
        assert!(r.min_log.is_infinite());
        assert_eq!(32, std::mem::size_of::<Rule>());
        assert_eq!(
            None,
            check(Some(Sampling {
                seed: 0,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            }))
        );
    }

    /// Mirrors `cuda_sampler.zig:201` test "GLM sampler rule: the hand-built
    /// rule it replaced, byte for byte; check is ruleFor's gate" (fields
    /// compared directly: Rust's `Rule` is a plain struct, not the Metal ABI
    /// byte payload).
    #[test]
    fn glm_sampler_rule_matches_the_hand_built_rule_and_check_is_the_gate() {
        let seeds = [0u64, 1234, (1u64 << 63) | 5, u64::MAX];
        let temps = [-1.0f64, 0.0, 1e-9, 1e-6, 0.5, 0.7, 1.0, 2.0, f64::INFINITY];
        let ks = [0u32, 1, 20, 1024, 1025];
        let ps = [0.0f64, 0.5, 0.95, 1.0, 1.5];
        let mins = [-1.0f64, 0.0, 1e-12, 0.05, 1.0];
        let mut sampled = 0usize;
        for &seed in &seeds {
            for &t in &temps {
                for &k in &ks {
                    for &p in &ps {
                        for &m in &mins {
                            let s = Sampling {
                                seed,
                                temperature: t,
                                top_k: k,
                                top_p: p,
                                min_p: m,
                            };
                            let want_inv_t = (1.0 / t.max(1e-6)) as f32;
                            let want_min_log = s.min_log() as f32;
                            let r = rule(s);
                            assert_eq!(seed, r.seed);
                            assert_eq!(want_inv_t, r.inv_t);
                            assert_eq!(p as f32, r.top_p);
                            assert_eq!(20.0, r.near);
                            assert_eq!(want_min_log, r.min_log);
                            assert_eq!(k, r.top_k);
                            let via = check(Some(s));
                            assert_eq!(via.is_none(), s.temperature <= 0.0);
                            if let Some(v) = via {
                                let v = rule(v);
                                assert_eq!(r.seed, v.seed);
                                assert_eq!(r.inv_t, v.inv_t);
                                assert_eq!(r.top_p, v.top_p);
                                assert_eq!(r.min_log, v.min_log);
                                assert_eq!(r.top_k, v.top_k);
                                sampled += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(4 * 7 * 5 * 5 * 5, sampled);
        assert_eq!(None, check(None));
    }

    /// Port-added: staging bytes and `RowRules::append` fill only the window's
    /// rows with `first - 1 + i` positions.
    #[test]
    fn staging_bytes_and_row_rules_append_window_rows() {
        assert_eq!(17 * 4096 * 2, staging_bytes(17, 4096));
        let s = Sampling {
            seed: 9,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let r = rule(s);
        let mut d = RowRules::default();
        d.append(3, 5, r);
        assert_eq!(3, d.len);
        assert_eq!([4, 5, 6], &d.meta[..3]);
        assert_eq!(r.seed, d.rules[0].seed);
        d.append(2, 10, r);
        assert_eq!(5, d.len);
        assert_eq!(10, d.meta[4]);
    }
}
