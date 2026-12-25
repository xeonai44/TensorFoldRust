//! ``n`` above 1 on chat and completions: n engine requests on one prompt, merged into one reply or one stream.
//!
//! Port of `zig/src/server/choices.zig` (61 lines): `seedOf` and the shared
//! `most` choice bound. The fan-out runner (`run`) needs the port's
//! `openai.Run`/`prompt_list.Fan` seam and is reported as a gap.

/// The most `n` a request may ask for.
///
/// Upstream: `fields.most_choices` (fields.zig:304), read at choices.zig:9.
pub const MOST: usize = 16;

/// Choice `i`'s seed: choice 0 keeps the request's (so n = 1 is unchanged); the rest are mix(seed ^ i) in 63 bits.
///
/// Upstream: `seedOf` (choices.zig:12).
pub fn seed_of(seed: u64, i: u32) -> u64 {
    if i == 0 {
        seed
    } else {
        tensorfold_engine::sampling::mix(seed ^ i as u64) & ((1u64 << 63) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: choices_test.zig:119 "n choices: choice 0 keeps the seed,
    /// the rest mix it with their index in 63 bits".
    #[test]
    fn choice_0_keeps_the_seed_the_rest_mix_it_with_their_index_in_63_bits() {
        assert_eq!(seed_of(7, 0), 7);
        for i in 1..16u32 {
            let s = seed_of(7, i);
            assert_eq!(s >> 63, 0);
            assert_ne!(s, 7);
            assert_eq!(
                s,
                tensorfold_engine::sampling::mix(7 ^ i as u64) & ((1u64 << 63) - 1)
            );
        }
    }

    /// Port-added: n = 1 is unchanged for every server seed, including 0.
    #[test]
    fn n_of_one_keeps_every_seed_unchanged() {
        for seed in [0u64, 1, 7, u64::MAX] {
            assert_eq!(seed_of(seed, 0), seed);
        }
        assert_eq!(MOST, 16);
    }
}
