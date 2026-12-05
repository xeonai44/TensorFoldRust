//! Host reference of tf_sample_full, the Metal engine's draw for rows
//! tf_gpu_sample would cut to 1,024 candidates.
//!
//! Port of `zig/src/core/lanes/gpu_full.zig` (147 lines), begun with the
//! predicate the Nemotron forward's sampler asks (T145); the rest — the
//! plan, the race and the mass over the kept tokens — lands with the
//! lanes' sampling-reference tranche.

use tensorfold_engine::Sampling;

/// Tokens this far (in logits / T) below the row's max never win the
/// race: its noise spans under 19.5 (upstream gpu_full.zig:8).
#[allow(unused)]
pub const NEVER: f32 = 24.0;

/// Candidates tf_gpu_sample keeps (upstream gpu_rule.zig:7 — the rule
/// module's host reference ports with gpu_full's).
pub const CANDIDATES: u32 = 1024;

/// Whether the Metal engine draws with tf_sample_full: top_k off, or
/// above the candidates tf_gpu_sample keeps (upstream gpu_full.zig:25-27
/// fullVocabulary).
pub fn full_vocabulary(s: Sampling) -> bool {
    s.top_k == 0 || s.top_k > CANDIDATES
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sampler's gate: top_k off, or past the 1,024 candidates
    /// (upstream gpu_full.zig:25-27's two arms).
    #[test]
    fn full_vocabulary_gates_by_top_k() {
        let mut s = Sampling::default();
        assert!(!full_vocabulary(s)); // the default's top_k 20
        s.top_k = 0;
        assert!(full_vocabulary(s)); // off: the whole vocabulary
        s.top_k = CANDIDATES;
        assert!(!full_vocabulary(s)); // exactly the kept candidates
        s.top_k = CANDIDATES + 1;
        assert!(full_vocabulary(s));
    }
}
