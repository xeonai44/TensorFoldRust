//! Exact unmasked BF16 greedy selection: finite checks and maxima retain the lowest
//! token on ties.
//!
//! Port of `zig/src/families/lfm3/greedy.zig` (107 lines). Upstream's 16-wide vector
//! loop is unrolled over lanes here; the comparison order is the same (lowest index
//! wins ties across block and remainder boundaries).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonfiniteLfmLogits,
    NoAllowedLfmToken,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NonfiniteLfmLogits => "NonfiniteLfmLogits",
            Error::NoAllowedLfmToken => "NoAllowedLfmToken",
        })
    }
}

impl std::error::Error for Error {}

fn value(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}

/// Upstream: `greedy.zig:4  pub fn select`.
pub fn select(words: &[u16]) -> Result<u32, Error> {
    let mut best: Option<usize> = None;
    let mut maximum = f32::NEG_INFINITY;
    let mut i = 0usize;
    while i + 16 <= words.len() {
        let mut block_max = f32::NEG_INFINITY;
        for &word in &words[i..i + 16] {
            if word & 0x7f80 == 0x7f80 {
                return Err(Error::NonfiniteLfmLogits);
            }
            block_max = block_max.max(value(word));
        }
        if block_max > maximum {
            for (j, &word) in words[i..i + 16].iter().enumerate() {
                if value(word) == block_max {
                    maximum = block_max;
                    best = Some(i + j);
                    break;
                }
            }
        }
        i += 16;
    }
    for (j, &word) in words[i..].iter().enumerate() {
        let v = value(word);
        if !v.is_finite() {
            return Err(Error::NonfiniteLfmLogits);
        }
        if v > maximum {
            maximum = v;
            best = Some(i + j);
        }
    }
    best.map(|b| b as u32).ok_or(Error::NoAllowedLfmToken)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(words: &[u16]) -> Result<u32, Error> {
        let mut best: Option<usize> = None;
        for (i, &word) in words.iter().enumerate() {
            let v = value(word);
            if !v.is_finite() {
                return Err(Error::NonfiniteLfmLogits);
            }
            if best.is_none() || v > value(words[best.unwrap()]) {
                best = Some(i);
            }
        }
        best.map(|b| b as u32).ok_or(Error::NoAllowedLfmToken)
    }

    /// Mirrors greedy.zig:41 "SIMD greedy keeps the first finite maximum across vector
    /// and remainder boundaries".
    #[test]
    fn greedy_keeps_first_finite_maximum_across_boundaries() {
        let mut words = [0u16; 97];
        for len in 1..=words.len() {
            words.fill(0xbf80);
            for at in 0..len {
                words[at] = 0x3f80;
                assert_eq!(scalar(&words[..len]), select(&words[..len]));
                words[at] = 0xbf80;
            }
        }
        for word in [0u16, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f] {
            words.fill(word);
            assert_eq!(select(&words), Ok(0));
        }
        words.fill(0x8000);
        words[7] = 0;
        assert_eq!(select(&words), Ok(0));
        assert_eq!(select(&[]), Err(Error::NoAllowedLfmToken));
    }

    /// Mirrors greedy.zig:62 "SIMD greedy rejects every nonfinite BF16 encoding even
    /// after an earlier maximum".
    #[test]
    fn greedy_rejects_every_nonfinite_encoding_after_an_earlier_maximum() {
        let mut words = [0x7f7fu16; 49];
        for bits in 0..=65535u32 {
            let word = bits as u16;
            if word & 0x7f80 != 0x7f80 {
                continue;
            }
            for at in [0usize, 15, 16, 31, 32, 48] {
                words[at] = word;
                assert_eq!(select(&words), Err(Error::NonfiniteLfmLogits));
                words[at] = 0x7f7f;
            }
        }
    }

    /// Mirrors greedy.zig:77 "SIMD greedy matches scalar ordering over every finite BF16
    /// code and randomized vocabularies".
    #[test]
    fn greedy_matches_scalar_over_all_finite_codes_and_random_vocabularies() {
        let mut words = Vec::with_capacity(128000);
        for bits in 0..=65535u32 {
            let word = bits as u16;
            if word & 0x7f80 == 0x7f80 {
                continue;
            }
            words.push(word);
        }
        assert_eq!(scalar(&words), select(&words));
        let mut pair = [0xff7fu16; 33];
        for bits in 0..=65535u32 {
            let word = bits as u16;
            if word & 0x7f80 == 0x7f80 {
                continue;
            }
            pair[3] = word;
            pair[17] = word ^ 1;
            assert_eq!(scalar(&pair), select(&pair));
            pair.swap(3, 17);
            assert_eq!(scalar(&pair), select(&pair));
        }
        words.reverse();
        assert_eq!(scalar(&words), select(&words));
        let mut state = 8719u64;
        for _ in 0..32 {
            for word in &mut words {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / 16_777_216.0;
                *word = ((unit * 32.0 - 16.0).to_bits() >> 16) as u16;
            }
            assert_eq!(scalar(&words), select(&words));
        }
    }
}
