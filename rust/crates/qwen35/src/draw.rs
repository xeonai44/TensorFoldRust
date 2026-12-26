//! The host draw over a row of bf16 logits, shared by the Metal and CUDA
//! backends: greedy, keyed sampling or a mask.
//!
//! Port of `zig/src/families/qwen3_5/draw.zig` (166 lines). The heavy lifting
//! lives in `tensorfold_lanes::sampling_row`; this module keeps Qwen's error
//! names and the mirrored tests.

use tensorfold_engine::Sampling;
use tensorfold_lanes::sampling_row;

use crate::config;

/// A row's allowed-token bits (structured output): one bit a logit.
/// Upstream: `draw.zig:6  pub const mask_words`.
pub const MASK_WORDS: usize = config::VOCAB.div_ceil(32);

/// A bf16 word as the f64 the keyed sampler reads.
/// Upstream: `draw.zig:8  pub const value`.
#[must_use]
pub fn value(word: u16) -> f64 {
    sampling_row::value(word)
}

/// Draw refusals under Qwen's names (upstream maps lanes' error names).
/// Upstream: `draw.zig:11  pub fn draw` error mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonfiniteQwenLogits,
    NoAllowedQwenToken,
    BadSampling,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NonfiniteQwenLogits => "NonfiniteQwenLogits",
            Error::NoAllowedQwenToken => "NoAllowedQwenToken",
            Error::BadSampling => "BadSampling",
        })
    }
}
impl std::error::Error for Error {}

/// Core's row draw (`lanes.sampling_row`, bounded top-k included) under the
/// Qwen error names.
/// Upstream: `draw.zig:11  pub fn draw`.
///
/// # Errors
/// [`Error::NonfiniteQwenLogits`], [`Error::NoAllowedQwenToken`], or
/// [`Error::BadSampling`] for the keyed sampler's refusal.
pub fn draw(
    logits: &[u16],
    settings: Option<Sampling>,
    position: u64,
    mask: &[u32],
) -> Result<u32, Error> {
    let sampled = settings.map(|s| tensorfold_lanes::sampling::Sampling {
        seed: s.seed,
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        min_p: s.min_p,
    });
    sampling_row::draw(logits, sampled, position, mask).map_err(|e| match e {
        sampling_row::Error::NonfiniteLogits => Error::NonfiniteQwenLogits,
        sampling_row::Error::NoAllowedToken => Error::NoAllowedQwenToken,
        sampling_row::Error::Sampling(_) => Error::BadSampling,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::choose;
    use tensorfold_lanes::grammar;

    fn test_row(words: &mut [u16], values: &mut [f64], ids: &mut [u64]) {
        for (i, ((w, v), id)) in words
            .iter_mut()
            .zip(values.iter_mut())
            .zip(ids.iter_mut())
            .enumerate()
        {
            let x: f32 = ((i * 37) % 257) as f32 / 8.0 - 16.0;
            *w = (x.to_bits() >> 16) as u16;
            *v = value(*w);
            *id = i as u64;
        }
    }

    /// Mirrors `draw.zig:20` — candidate selection preserves full-vocabulary
    /// keyed draws and tie order.
    #[test]
    fn candidate_selection_preserves_full_vocabulary_keyed_draws_and_tie_order() {
        let mut words = vec![0u16; config::VOCAB];
        let mut values = vec![0f64; config::VOCAB];
        let mut ids = vec![0u64; config::VOCAB];
        test_row(&mut words, &mut values, &mut ids);
        for k in [0u32, 1, 20, 257, config::VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 1234,
                    top_k: k,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.1,
                };
                let want = choose(&values, &ids, position, s).unwrap();
                assert_eq!(want as u32, draw(&words, Some(s), position, &[]).unwrap());
            }
        }
        assert_eq!(
            draw(&words, None, 0, &[]).unwrap(),
            draw(
                &words,
                Some(Sampling {
                    seed: 7,
                    temperature: 0.0,
                    ..Sampling::default()
                }),
                99,
                &[]
            )
            .unwrap()
        );
        words[0] = 0x7fc0;
        assert_eq!(
            draw(&words, None, 0, &[]).unwrap_err(),
            Error::NonfiniteQwenLogits
        );
    }

    /// Mirrors `draw.zig:46` — a masked draw is the full-vocabulary draw with
    /// the other tokens at -inf.
    #[test]
    fn a_masked_draw_is_the_full_vocabulary_draw_with_the_other_tokens_at_neg_inf() {
        let mut words = vec![0u16; config::VOCAB];
        let mut values = vec![0f64; config::VOCAB];
        let mut ids = vec![0u64; config::VOCAB];
        test_row(&mut words, &mut values, &mut ids);
        let mut mask = vec![0u32; MASK_WORDS];
        for (i, v) in values.iter_mut().enumerate() {
            let on = i % 7 == 3 || i % 1000 == 1;
            if on {
                mask[i / 32] |= 1u32 << (i % 32);
            } else {
                *v = f64::NEG_INFINITY;
            }
        }
        for k in [0u32, 1, 20, 257, config::VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 99,
                    top_k: k,
                    temperature: 0.8,
                    top_p: 0.9,
                    min_p: 0.05,
                };
                let want = choose(&values, &ids, position, s).unwrap();
                assert_eq!(
                    want as u32,
                    draw(&words, Some(s), position, &mask).unwrap()
                );
            }
        }
        let greedy = choose(
            &values,
            &ids,
            0,
            Sampling {
                seed: 1,
                temperature: 0.0,
                ..Sampling::default()
            },
        )
        .unwrap();
        assert_eq!(greedy as u32, draw(&words, None, 0, &mask).unwrap());
        mask.fill(0);
        assert_eq!(
            draw(&words, None, 0, &mask).unwrap_err(),
            Error::NoAllowedQwenToken
        );
    }

    /// Mirrors `draw.zig:75` (`port-added`: owning Vecs replace the allocator
    /// and failing allocator; the zero-allocation property of the bounded
    /// path is checked by `tests/draw_alloc.rs`).
    #[test]
    fn bounded_keyed_draws_need_no_heap_allocation_for_the_served_top_k() {
        let mut words = [0u16; 257];
        for (id, word) in words.iter_mut().enumerate() {
            let x: f32 = ((id * 37) % 127) as f32 / 8.0 - 8.0;
            *word = (x.to_bits() >> 16) as u16;
        }
        let settings = Sampling {
            seed: 1234,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            ..Sampling::default()
        };
        let expected = draw(&words, Some(settings), 191, &[]).unwrap();
        assert_eq!(expected, draw(&words, Some(settings), 191, &[]).unwrap());
    }

    fn reference_draw(
        words: &[u16],
        s: Sampling,
        position: u64,
        mask: &[u32],
    ) -> u32 {
        let values: Vec<f64> = words
            .iter()
            .enumerate()
            .map(|(i, &word)| {
                if mask.is_empty() || grammar::allows(mask, i) {
                    value(word)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let ids: Vec<u64> = (0..words.len() as u64).collect();
        choose(&values, &ids, position, s).unwrap() as u32
    }

    /// Mirrors `draw.zig:101`.
    #[test]
    fn bounded_keyed_draws_preserve_fp64_rank_cuts_masks_signed_zero_and_keyed_positions() {
        let mut words = [0u16; 293];
        let mut mask = [0u32; 293usize.div_ceil(32)];
        for (i, word) in words.iter_mut().enumerate() {
            let x: f32 = ((i * 41) % 47) as f32 / 8.0 - 3.0;
            *word = (x.to_bits() >> 16) as u16;
            if i % 7 == 3 {
                mask[i / 32] |= 1u32 << (i % 32);
            }
        }
        words[0] = 0x8000;
        words[1] = 0;
        words[2] = 1;
        words[3] = 0x8001;
        for allowed in [&[][..], &mask[..]] {
            for k in [1u32, 2, 20, 128, 129, 0] {
                for p in [0.0f64, 0.95, 1.0] {
                    for position in [0u64, 1, 191, 65536] {
                        let s = Sampling {
                            seed: 1234,
                            top_k: k,
                            temperature: 1.0,
                            top_p: p,
                            ..Sampling::default()
                        };
                        let want = reference_draw(&words, s, position, allowed);
                        assert_eq!(want, draw(&words, Some(s), position, allowed).unwrap());
                    }
                }
            }
        }
        words.fill(0x8000);
        words[20] = 0;
        let tied = Sampling {
            seed: 7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.1,
            temperature: 0.7,
        };
        for position in 0..128u64 {
            assert_eq!(
                reference_draw(&words, tied, position, &[]),
                draw(&words, Some(tied), position, &[]).unwrap()
            );
        }
    }

    /// Mirrors `draw.zig:129`.
    #[test]
    fn bounded_keyed_draws_cover_every_finite_bf16_word_without_changing_the_sorted_reference() {
        let mut words = Vec::with_capacity(65280);
        for bits in 0..=65535u32 {
            if bits & 0x7f80 == 0x7f80 {
                continue;
            }
            words.push(bits as u16);
        }
        assert_eq!(words.len(), 65280);
        for k in [1u32, 20, 128] {
            let s = Sampling {
                seed: 1971,
                temperature: 0.7,
                top_k: k,
                top_p: 0.95,
                min_p: 0.05,
            };
            assert_eq!(
                reference_draw(&words, s, 8193, &[]),
                draw(&words, Some(s), 8193, &[]).unwrap()
            );
        }
    }

    /// Mirrors `draw.zig:146`.
    #[test]
    fn bounded_keyed_draws_refuse_every_nonfinite_bf16_encoding_even_behind_a_mask() {
        let s = Sampling {
            seed: 1234,
            top_k: 20,
            ..Sampling::default()
        };
        let mut words = [0x3f80u16; 32];
        let mask = [1u32];
        for base in [0x7f80u16, 0xff80] {
            for fraction in 0..128u16 {
                words[31] = base | fraction;
                assert_eq!(
                    draw(&words, Some(s), 0, &mask).unwrap_err(),
                    Error::NonfiniteQwenLogits
                );
            }
        }
        words[31] = 0x3f80;
        assert_eq!(
            draw(&words, Some(s), 0, &[0]).unwrap_err(),
            Error::NoAllowedQwenToken
        );
        assert_eq!(
            draw(&[], Some(s), 0, &[]).unwrap_err(),
            Error::NoAllowedQwenToken
        );
    }
}
