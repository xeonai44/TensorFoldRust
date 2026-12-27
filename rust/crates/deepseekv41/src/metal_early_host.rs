//! Host rule of the DeepSeek V4.1 Metal keyed early pick: whether the host
//! races a sampled row.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/early_picks.zig`
//! (`raced`) and its test. Key-base derivation (`bases`) depends on the
//! lanes sampling keyBase helper, which this port does not carry; Metal
//! pipelines/encoders stay device-bound.

use tensorfold_lanes::sampling::Sampling;

/// Whether the host races a sampled row (sampling.zig's `race`): no top-k
/// under the vocabulary, nucleus or min_p (`early_picks.zig:59  pub fn raced`).
#[must_use]
pub fn raced(s: &Sampling, vocab: u32) -> bool {
    s.temperature > 0.0
        && s.min_p <= 0.0
        && (s.top_k == 0 || s.top_k >= vocab)
        && !(s.top_p > 0.0 && s.top_p < 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smp(temperature: f64, top_k: u32, top_p: f64, min_p: f64) -> Sampling {
        Sampling {
            seed: 1,
            temperature,
            top_k,
            top_p,
            min_p,
        }
    }

    /// Mirrors `early_picks.zig:60` test "the keyed pick races only rows the host races".
    #[test]
    fn metal_early_raced_only_rows_the_host_races() {
        assert!(raced(&smp(1.0, 0, 1.0, 0.0), 1000));
        assert!(raced(&smp(0.7, 1000, 0.0, 0.0), 1000));
        assert!(!raced(&smp(1.0, 20, 1.0, 0.0), 1000));
        assert!(!raced(&smp(1.0, 0, 0.95, 0.0), 1000));
        assert!(!raced(&smp(1.0, 0, 1.0, 0.05), 1000));
        assert!(!raced(&smp(0.0, 0, 1.0, 0.0), 1000));
    }
}
