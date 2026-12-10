//! Identity of the exact row plan held between verify and keep.
//!
//! Port of `zig/src/families/qwen27/round_fingerprint.zig` (21 lines).

use crate::round_plan::Round;
use sha2::{Digest, Sha256};

/// The plan's fingerprint: every row field and each window's start, taps,
/// parents and conv lookups, all in their native bytes
/// (round_fingerprint.zig:6).
pub fn fingerprint(round: &Round) -> [u8; 32] {
    let mut hash = Sha256::new();
    for v in &round.ids {
        hash.update(v.to_ne_bytes());
    }
    for v in &round.slots {
        hash.update(v.to_ne_bytes());
    }
    for v in &round.feed_positions {
        hash.update(v.to_ne_bytes());
    }
    for v in &round.draw_positions {
        hash.update(v.to_ne_bytes());
    }
    for v in &round.firsts {
        hash.update(v.to_ne_bytes());
    }
    for window in &round.windows {
        hash.update(window.start.to_ne_bytes());
        hash.update(window.taps.to_ne_bytes());
        for p in &window.parents {
            hash.update(p.to_ne_bytes());
        }
        for c in &window.conv {
            hash.update(c.to_ne_bytes());
        }
    }
    let out = hash.finalize();
    let mut result = [0u8; 32];
    result.copy_from_slice(&out);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_plan::Input;

    /// The fingerprint is deterministic and reads every row field: a changed
    /// id changes it (round_fingerprint.zig:6).
    #[test]
    fn the_fingerprint_is_deterministic_and_sensitive() {
        let input = Input {
            slot: 0,
            start: 0,
            capacity: 16,
            ids: &[1, 2, 3],
            parents: None,
        };
        let mut r = Round::init(&[input], 2, 4, 100).unwrap();
        let a = fingerprint(&r);
        assert_eq!(fingerprint(&r), a);
        r.ids[0] = 9;
        assert_ne!(fingerprint(&r), a);
    }
}
