//! A salted prompt-cache key: its first words masked by the salt, so only the
//! same salt's requests share states.
//!
//! Port of `zig/src/core/cache_salt_key.zig` (68 lines). The disk walk
//! (`cache_salt_disk_test.zig`) lives beside the rows store in
//! `tensorfold_lanes::cache_salt_disk_walks`.

use crate::wyhash::Wyhash;

/// Key words a salt masks: the first carries a disk-exclusion marker, the other
/// three retain all 32 input bits.
pub const WORDS: usize = 4;

/// Why a key was not salted.
///
/// Upstream: `cache_salt_key.zig:5  pub const Error` (the allocator's failure
/// is not representable in Rust).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The first word already carries the high-bit marker.
    UnsupportedCacheSaltPrefix,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedCacheSaltPrefix => "UnsupportedCacheSaltPrefix",
        })
    }
}

impl std::error::Error for Error {}

/// Refuse a high-bit first word; later words use full-width XOR, preserving
/// image words and the key's length.
///
/// Upstream: `cache_salt_key.zig:9  pub fn salted`.
///
/// # Errors
/// [`Error::UnsupportedCacheSaltPrefix`] when the first word already has the
/// high bit.
pub fn salted(base: &[u32], salt: u64) -> Result<Vec<u32>, Error> {
    if base.first().is_some_and(|w| w & 0x8000_0000 != 0) {
        return Err(Error::UnsupportedCacheSaltPrefix);
    }
    let mut out = base.to_vec();
    let masked = WORDS.min(out.len());
    for (i, w) in out[..masked].iter_mut().enumerate() {
        *w = if i == 0 {
            0x8000_0000 | ((*w ^ mask(salt, i)) & 0x7fff_ffff)
        } else {
            *w ^ mask(salt, i)
        };
    }
    Ok(out)
}

/// The salt's mask for word `i`: a mask, not a hash, so one salt never maps two
/// text tokens to the same word.
///
/// Upstream: `cache_salt_key.zig:23  fn mask`.
fn mask(salt: u64, i: usize) -> u32 {
    // asBytes of the word index: native byte order, as upstream hashes it.
    Wyhash::hash(salt, &(i as u64).to_ne_bytes()) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Mirrors `cache_salt_key.zig:29`: one salt keeps every text token apart,
    /// as an unsalted key does; two salts differ in every masked word.
    #[test]
    fn one_salt_keeps_every_text_token_apart_and_two_salts_differ() {
        let mut seen: HashSet<u32> = HashSet::new();
        // the same token at every position, under one salt: a different word for
        // each token
        for token in 0..1u32 << 16 {
            let base = [token; WORDS];
            let k = salted(&base, 0x5a17).unwrap();
            assert_ne!(k[0] & 0x8000_0000, 0);
            assert!(seen.insert(k[0]), "token {token} collided");
        }
        let base = [1u32, 2, 3, 4];
        let one = salted(&base, 1).unwrap();
        let two = salted(&base, 2).unwrap();
        for (p, q) in one.iter().zip(two.iter()) {
            assert_ne!(p, q);
        }
    }

    /// Mirrors `cache_salt_key.zig:50`: one salt keeps bit 31 meaningful or
    /// refuses a masked image prefix.
    #[test]
    fn one_salt_keeps_bit_31_meaningful_or_refuses_a_masked_image_prefix() {
        let text = [5u32, 5, 5, 5, 5];
        let key = salted(&text, 0x5a17).unwrap();
        for i in 0..WORDS {
            let mut image = text;
            image[i] |= 0x8000_0000;
            match salted(&image, 0x5a17) {
                Ok(other) => assert_ne!(key, other, "bit-31 collision at masked word {i}"),
                Err(e) => assert_eq!(e, Error::UnsupportedCacheSaltPrefix),
            }
        }
        let mut later = text;
        later[WORDS] |= 0x8000_0000;
        let tail = salted(&later, 0x5a17).unwrap();
        assert_eq!(later[WORDS], tail[WORDS]);
        assert_ne!(key, tail);
    }
}
