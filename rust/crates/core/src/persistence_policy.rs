//! Resolved runtime facts and opened weight files extend a probe key without changing a state's image.
//!
//! Port of `zig/src/native/persistence_policy.zig` (lines 1-36): the pure
//! `extend` over Wyhash. The verified descriptor/content folds read the
//! digest cache and stay with the native runtime layer.

use crate::wyhash::Wyhash;

/// Fold a domain word and a list of u64 words into a legacy key.
///
/// Upstream: `persistence_policy.zig:5  pub fn extend`.
#[must_use]
pub fn extend(legacy: u64, domain: &str, words: &[u64]) -> u64 {
    let mut h = Wyhash::init(legacy);
    h.update(domain.as_bytes());
    let mut bytes = Vec::with_capacity(words.len() * 8);
    for w in words {
        bytes.extend_from_slice(&w.to_ne_bytes());
    }
    h.update(&bytes);
    h.final_()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the extension moves with the domain and words, and the empty
    /// extension matches main's hash over the domain alone.
    #[test]
    fn extend_folds_domain_and_words_into_the_legacy_key() {
        let base = extend(7, "domain-v1", &[1, 2]);
        assert_eq!(base, extend(7, "domain-v1", &[1, 2]));
        assert_ne!(base, extend(8, "domain-v1", &[1, 2]));
        assert_ne!(base, extend(7, "domain-v2", &[1, 2]));
        assert_ne!(base, extend(7, "domain-v1", &[1, 3]));
        let domain_only = extend(7, "domain-v1", &[]);
        let mut h = Wyhash::init(7);
        h.update(b"domain-v1");
        assert_eq!(domain_only, h.final_());
    }
}
