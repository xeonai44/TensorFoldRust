//! Read-only SHA-256 fingerprints of full logits in little-endian F32
//! representation.
//!
//! Port of `families/ling/cpu_step_hash.zig` (42 lines).

use sha2::{Digest, Sha256};

/// The digest of `values` as little-endian f32 bits; nothing is modified.
///
/// Upstream: `cpu_step_hash.zig:6  pub fn logits`.
pub fn logits(values: &[f32]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().into()
}

/// The digest of `digests` chained in order.
///
/// Upstream: `cpu_step_hash.zig:17  pub fn sequence`.
pub fn sequence(digests: &[[u8; 32]]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for digest in digests {
        hash.update(digest);
    }
    hash.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cpu_step_hash.zig:24  test "logits hash little-endian raw
    /// F32 bits, including signed zero, without modifying them"`.
    #[test]
    fn logits_hash_little_endian_bits_without_modifying_them() {
        let mut values = [1f32, -0.0, -2.5];
        let before = values;
        let bytes = [0u8, 0, 128, 63, 0, 0, 0, 128, 0, 0, 32, 192];
        let expected: [u8; 32] = Sha256::digest(bytes).into();
        assert_eq!(logits(&values), expected);
        assert_eq!(values.map(f32::to_bits), before.map(f32::to_bits));
        let original = logits(&values);
        values[1] = f32::from_bits(values[1].to_bits() ^ 1);
        assert_ne!(original, logits(&values));
        let steps = [original, logits(&values)];
        let mut joined = [0u8; 64];
        joined[..32].copy_from_slice(&steps[0]);
        joined[32..].copy_from_slice(&steps[1]);
        let expected: [u8; 32] = Sha256::digest(joined).into();
        assert_eq!(sequence(&steps), expected);
    }
}
