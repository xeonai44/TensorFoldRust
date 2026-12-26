//! LFM3's lane backend host pieces: the shared lane facts after qualification
//! and the row draw (greedy, keyed, or masked) under the LFM error names.
//!
//! Port of the host-testable parts of `zig/src/families/lfm3/backend.zig`
//! (`factsFor`, `draw`, and their tests at lines 343-426). The Metal backend,
//! convolution/attention forward, snapshot streams and `Snaps` need a device and
//! are not part of this slice.

use tensorfold_lanes::sampling_row::{self, Error as RowError};
use tensorfold_lanes::sampling::Sampling;
use tensorfold_lanes::{Cost, Model};

use crate::config::VOCAB;
use crate::greedy;

/// Greedy unmasked rows take `greedy::select`; the rest core's row draw
/// (`lanes::sampling_row`) under the LFM error names.
/// Upstream: `backend.zig:343  pub fn draw`.
///
/// # Errors
/// [`greedy::Error::NonfiniteLfmLogits`], [`greedy::Error::NoAllowedLfmToken`].
pub fn draw(
    logits: &[u16],
    settings: Option<Sampling>,
    position: u64,
    mask: &[u32],
) -> Result<u32, greedy::Error> {
    if mask.is_empty() && settings.is_none_or(|s| s.temperature <= 0.0) {
        return greedy::select(logits);
    }
    sampling_row::draw(logits, settings, position, mask).map_err(|e| match e {
        RowError::NonfiniteLogits => greedy::Error::NonfiniteLfmLogits,
        RowError::NoAllowedToken | RowError::Sampling(_) => greedy::Error::NoAllowedLfmToken,
    })
}

/// The shared lane facts after the load-time exactness gate succeeds.
/// Upstream: `backend.zig:353  fn factsFor`.
#[must_use]
pub fn facts_for<'a>(width: u32, streams: u32, costs: &'a [Cost]) -> Model<'a> {
    Model {
        exact_width: width,
        hidden_rows: width > 1,
        batch_rows: crate::state_host::BATCH_ROWS as u32,
        max_streams: streams,
        streams_exact: true,
        window_costs: costs,
        plain_guard: true,
        ..Model::default()
    }
}

/// The vocabulary width the backend draws over.
pub const DRAW_VOCAB: usize = VOCAB;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state_host::WINDOW_ROWS;
    use tensorfold_lanes::{sampling, Config};

    const fn mask_words() -> usize {
        VOCAB.div_ceil(32)
    }

    /// Mirrors backend.zig:365 "qualified LFM3 windows share rounds across streams with drafts enabled".
    #[test]
    fn qualified_lfm3_windows_share_rounds_across_streams_with_drafts_enabled() {
        let facts = facts_for(WINDOW_ROWS as u32, 8, &[]);
        let wide = Config::new(&facts, WINDOW_ROWS as u32, (WINDOW_ROWS - 1) as u32).unwrap();
        assert!(wide.family_streams && wide.batch_streams == 8 && wide.most_drafts > 0);
    }

    fn words_values_ids() -> (Vec<u16>, Vec<f64>, Vec<u64>) {
        let words: Vec<u16> = (0..VOCAB)
            .map(|i| {
                let x = ((i * 37) % 257) as f32 / 8.0 - 16.0;
                (x.to_bits() >> 16) as u16
            })
            .collect();
        let values: Vec<f64> = words.iter().map(|&w| sampling_row::value(w)).collect();
        let ids: Vec<u64> = (0..VOCAB).map(|i| i as u64).collect();
        (words, values, ids)
    }

    /// Mirrors backend.366 variant: backend.zig:372 "candidate selection preserves full-vocabulary keyed draws and tie order".
    #[test]
    fn candidate_selection_preserves_full_vocabulary_keyed_draws_and_tie_order() {
        let (words, values, ids) = words_values_ids();
        for k in [0u32, 1, 20, 257, VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 1234,
                    top_k: k,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.1,
                };
                let want = sampling::choose(&values, &ids, position, s).unwrap();
                assert_eq!(want, u64::from(draw(&words, Some(s), position, &[]).unwrap()));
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
        let mut nan_words = words.clone();
        nan_words[0] = 0x7fc0;
        assert_eq!(
            draw(&nan_words, None, 0, &[]),
            Err(greedy::Error::NonfiniteLfmLogits)
        );
        assert_eq!(
            draw(
                &nan_words,
                Some(Sampling {
                    seed: 7,
                    temperature: 0.7,
                    ..Sampling::default()
                }),
                0,
                &[]
            ),
            Err(greedy::Error::NonfiniteLfmLogits)
        );
    }

    /// Mirrors backend.zig:399 "a masked draw is the full-vocabulary draw with the other tokens at -inf".
    #[test]
    fn a_masked_draw_equals_the_full_vocabulary_draw_with_other_tokens_at_minus_inf() {
        let (words, _, ids) = words_values_ids();
        let mut mask = vec![0u32; mask_words()];
        let mut values = vec![0f64; VOCAB];
        for (i, &w) in words.iter().enumerate() {
            let on = i % 7 == 3 || i % 1000 == 1;
            if on {
                mask[i / 32] |= 1u32 << (i % 32);
            }
            values[i] = if on {
                sampling_row::value(w)
            } else {
                f64::NEG_INFINITY
            };
        }
        for k in [0u32, 1, 20, 257, VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 99,
                    top_k: k,
                    temperature: 0.8,
                    top_p: 0.9,
                    min_p: 0.05,
                };
                let want = sampling::choose(&values, &ids, position, s).unwrap();
                assert_eq!(want, u64::from(draw(&words, Some(s), position, &mask).unwrap()));
            }
        }
        assert_eq!(
            sampling::choose(
                &values,
                &ids,
                0,
                Sampling {
                    seed: 1,
                    temperature: 0.0,
                    ..Sampling::default()
                }
            )
            .unwrap(),
            u64::from(draw(&words, None, 0, &mask).unwrap())
        );
        mask.fill(0);
        assert_eq!(
            draw(&words, None, 0, &mask),
            Err(greedy::Error::NoAllowedLfmToken)
        );
    }
}
