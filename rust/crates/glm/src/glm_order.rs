//! GLM's default prompt order on the lane host: shortest-remaining-first on
//! one Mac, as Qwen3.8-27B does.
//!
//! Port of `zig/src/native/glm_order.zig` (6 lines).

/// Whether the host starts with shortest-remaining-first: one Mac, no decode
/// share, no prompt share below 1.
///
/// Upstream: `glm_order.zig:4  pub fn srptByDefault`.
pub fn srpt_by_default(pair: bool, decode_share: Option<f64>, prompt_share: f64) -> bool {
    !pair && decode_share.is_none() && prompt_share >= 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins each conjunct and their
    /// combination.
    #[test]
    fn srpt_is_the_single_mac_with_full_shares() {
        assert!(srpt_by_default(false, None, 1.0));
        assert!(srpt_by_default(false, None, 2.0));
        assert!(!srpt_by_default(true, None, 1.0));
        assert!(!srpt_by_default(false, Some(0.5), 1.0));
        assert!(!srpt_by_default(false, None, 0.999));
    }
}
