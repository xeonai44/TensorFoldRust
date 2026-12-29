//! The leader names a restored entry by logical identity before any rank
//! mutates its slot.
//!
//! Port of `zig/src/sessions/restore.zig` (39 lines).

/// A restored entry's identity (upstream restore.zig:5 Want).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Want {
    pub pos: u64,
    pub key: [u8; 16],
}

/// The restore refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreError {
    BadPlan,
    NotTheEntry,
}

impl std::fmt::Display for RestoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RestoreError::BadPlan => "BadPlan",
            RestoreError::NotTheEntry => "NotTheEntry",
        })
    }
}

impl std::error::Error for RestoreError {}

/// The slot index a want is checked against (upstream's `index`).
pub trait Holds {
    fn holds(&self, id: u32, pos: u64, key: &[u8; 16]) -> bool;
}

impl<X> Holds for crate::session_prefix::Index<X> {
    fn holds(&self, id: u32, pos: u64, key: &[u8; 16]) -> bool {
        crate::session_prefix::Index::holds(self, id, pos, key)
    }
}

impl Want {
    /// The three wire words, the key split little-endian into signed halves
    /// (upstream restore.zig:9 encode).
    pub fn encode(&self, words: &mut [i64]) {
        words[0] = self.pos as i64;
        words[1] = i64::from_le_bytes(self.key[0..8].try_into().expect("8 bytes"));
        words[2] = i64::from_le_bytes(self.key[8..16].try_into().expect("8 bytes"));
    }

    /// The want from three words, refusing a short or negative position
    /// (upstream restore.zig:15 decode).
    pub fn decode(words: &[i64]) -> Result<Want, RestoreError> {
        if words.len() != 3 || words[0] < 0 {
            return Err(RestoreError::BadPlan);
        }
        let mut key = [0u8; 16];
        key[0..8].copy_from_slice(&words[1].to_le_bytes());
        key[8..16].copy_from_slice(&words[2].to_le_bytes());
        Ok(Want {
            pos: words[0] as u64,
            key,
        })
    }

    /// Refuse an index that does not hold this identity (upstream
    /// restore.zig:23 check).
    pub fn check(&self, index: &impl Holds, id: u32) -> Result<(), RestoreError> {
        if !index.holds(id, self.pos, &self.key) {
            return Err(RestoreError::NotTheEntry);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ix(u32);

    impl Holds for Ix {
        fn holds(&self, id: u32, pos: u64, key: &[u8; 16]) -> bool {
            id == self.0 && pos == 80160 && key == &[255; 16]
        }
    }

    #[test]
    fn the_wire_preserves_high_key_bits_and_refuses_old_or_negative_positions() {
        let w = Want {
            pos: 80160,
            key: [255; 16],
        };
        let mut words = [0i64; 3];
        w.encode(&mut words);
        let got = Want::decode(&words).unwrap();
        assert_eq!(got.pos, w.pos);
        assert_eq!(got.key, w.key);
        assert_eq!(Want::decode(&words[..2]), Err(RestoreError::BadPlan));
        words[0] = -1;
        assert_eq!(Want::decode(&words), Err(RestoreError::BadPlan));
        let w = Want {
            pos: 80160,
            key: [255; 16],
        };
        assert_eq!(w.check(&Ix(7), 7), Ok(()));
        assert_eq!(w.check(&Ix(8), 7), Err(RestoreError::NotTheEntry));
    }
}
