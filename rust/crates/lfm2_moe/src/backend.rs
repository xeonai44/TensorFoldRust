//! LFM2-MoE's host backend record: its lane facts, the shared fp64 keyed draw
//! with structured-output masks, and the vtable capability record.
//!
//! Port of the host half of `zig/src/families/lfm2_moe/backend.zig`
//! (`Options`, `backend` capability flags, `mask_words`, `value`, `draw`,
//! `factsFor`). Metal buffers, cache allocation, prompt stepping, verify/draft
//! forwards and residency callbacks need a device and are not part of this
//! slice.

use tensorfold_lanes::config::{Cost, Model};
use tensorfold_lanes::grammar;
use tensorfold_lanes::sampling::{self, Sampling, SamplingError};

use crate::config;
use crate::state;

/// Backend options (`backend.zig:14  pub const Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub capacity: usize,
    pub chunk: usize,
    pub streams: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            capacity: 0,
            chunk: 128,
            streams: 8,
        }
    }
}

/// The vtable flags the Metal backend sets (`backend.zig:96  pub fn backend`).
/// The port models them as a record; the trait methods read these constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub prefill_step: bool,
    pub report_fill: bool,
    pub cancel_prefill: bool,
    pub prepare_features: bool,
    pub features: bool,
    pub first_masked: bool,
    pub queue: bool,
    pub verify: bool,
    pub keep: bool,
    pub draft: bool,
}

/// The Metal vtable steps its prompt passes, reports fill, keeps a cancelled
/// pass's chunks and serves taps; it never caps its chunks
/// (`backend.zig:97,252`).
pub const CAPABILITIES: Capabilities = Capabilities {
    prefill_step: true,
    report_fill: true,
    cancel_prefill: true,
    prepare_features: true,
    features: true,
    first_masked: true,
    queue: true,
    verify: true,
    keep: true,
    draft: true,
};

/// A row's allowed-token bits (structured output): one bit a logit
/// (`backend.zig:386  const mask_words`).
pub const MASK_WORDS: usize = config::VOCAB.div_ceil(32);

/// The bf16 word widened to fp64 (`backend.zig:388  pub fn value`).
#[must_use]
pub fn value(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// Why the LFM2 keyed draw refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DrawError {
    NonfiniteLfmLogits,
    NoAllowedLfmToken,
    Sampling(SamplingError),
}

impl std::fmt::Display for DrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DrawError::NonfiniteLfmLogits => f.write_str("NonfiniteLfmLogits"),
            DrawError::NoAllowedLfmToken => f.write_str("NoAllowedLfmToken"),
            DrawError::Sampling(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DrawError {}

/// The unchanged top-k candidates for the shared fp64 keyed sampler; a `mask`
/// keeps its allowed ones (-inf's draw).
///
/// Upstream: `backend.zig:393  pub fn draw`.
///
/// # Errors
/// [`DrawError::NonfiniteLfmLogits`] on a nonfinite logit,
/// [`DrawError::NoAllowedLfmToken`] when the mask allows none,
/// [`DrawError::Sampling`] from the shared sampler.
pub fn draw(
    logits: &[u16],
    settings: Option<Sampling>,
    position: u64,
    mask: &[u32],
) -> Result<u32, DrawError> {
    let mut best: Option<usize> = None;
    let mut allowed: usize = 0;
    for (id, &word) in logits.iter().enumerate() {
        let x = value(word);
        if !x.is_finite() {
            return Err(DrawError::NonfiniteLfmLogits);
        }
        if !mask.is_empty() && !grammar::allows(mask, id) {
            continue;
        }
        allowed += 1;
        if best.is_none() || x > value(logits[best.unwrap()]) {
            best = Some(id);
        }
    }
    let Some(best) = best else {
        return Err(DrawError::NoAllowedLfmToken);
    };
    let Some(sampling) = settings else {
        return Ok(best as u32);
    };
    if sampling.temperature <= 0.0 {
        return Ok(best as u32);
    }
    let k = if sampling.top_k == 0 {
        allowed
    } else {
        allowed.min(sampling.top_k as usize)
    };
    let mut values = vec![0.0f64; k];
    let mut ids = vec![0u64; k];
    let mut filled = 0usize;
    for (id, &word) in logits.iter().enumerate() {
        if !mask.is_empty() && !grammar::allows(mask, id) {
            continue;
        }
        let x = value(word);
        if k == allowed {
            values[filled] = x;
            ids[filled] = id as u64;
            filled += 1;
            continue;
        }
        if filled == k && x <= values[k - 1] {
            continue;
        }
        let mut at = filled.min(k - 1);
        while at > 0 && x > values[at - 1] {
            values[at] = values[at - 1];
            ids[at] = ids[at - 1];
            at -= 1;
        }
        values[at] = x;
        ids[at] = id as u64;
        filled = (filled + 1).min(k);
    }
    sampling::choose(&values, &ids, position, sampling)
        .map(|id| id as u32)
        .map_err(DrawError::Sampling)
}

/// The lane facts at `width` exact rows: at one row (the wider check failed)
/// no forward is shared between streams.
///
/// Upstream: `backend.zig:435  fn factsFor`.
#[must_use]
pub fn facts_for<'a>(width: u32, streams: u32, costs: &'a [Cost]) -> Model<'a> {
    Model {
        limit_shared_drafts: true,
        exact_width: width,
        hidden_rows: width > 1,
        batch_rows: state::BATCH_ROWS as u32,
        max_streams: streams,
        streams_exact: true,
        window_costs: costs,
        plain_guard: true,
        ..Model::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::drafted::Drafted;
    use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::Stream;

    struct Head {
        guard: bool,
        batched: bool,
    }

    impl Drafter for Head {
        fn taps(&self) -> &[u32] {
            &[3, 7]
        }
        fn facts(&self) -> Facts<'_> {
            Facts {
                depth: 6,
                step_ms: 2.0,
                plain_guard: self.guard,
                batched: self.batched,
                ..Facts::default()
            }
        }
        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn absorb(
            &mut self,
            _items: &[Absorb<'_, '_>],
        ) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// Upstream: `backend.zig:448` (segment module import) and `backend.zig:452`
    /// test "after a failed wider-lanes check every forward is one stream's one
    /// row, so no window or by-expert twin runs".
    #[test]
    fn after_a_failed_wider_lanes_check_every_forward_is_one_streams_one_row_so_no_window_or_by_expert_twin_runs()
    {
        let cap = CAPABILITIES;
        assert!(cap.prefill_step && cap.report_fill && cap.cancel_prefill);
        assert!(cap.prepare_features && cap.features && cap.first_masked);
        assert!(cap.queue && cap.verify && cap.keep && cap.draft);
        assert_eq!(MASK_WORDS, 4000);
        let one = facts_for(1, 8, &[]);
        let one = tensorfold_lanes::config::Config::new(
            &one,
            state::WINDOW_ROWS as u32,
            state::WINDOW_ROWS as u32 - 1,
        )
        .unwrap();
        assert!(!one.family_streams && one.batch_streams == 1 && one.most_drafts == 0);
        let wide = facts_for(state::WINDOW_ROWS as u32, 8, &[]);
        let wide = tensorfold_lanes::config::Config::new(
            &wide,
            state::WINDOW_ROWS as u32,
            state::WINDOW_ROWS as u32 - 1,
        )
        .unwrap();
        assert!(wide.family_streams && wide.batch_streams == 8);
    }

    /// Upstream: `backend.zig:462  test "candidate selection preserves full-vocabulary keyed draws and tie order"`.
    #[test]
    fn candidate_selection_preserves_full_vocabulary_keyed_draws_and_tie_order() {
        let words: Vec<u16> = (0..config::VOCAB)
            .map(|i| {
                let x = ((i * 37) % 257) as f32 / 8.0 - 16.0;
                (x.to_bits() >> 16) as u16
            })
            .collect();
        let values: Vec<f64> = words.iter().map(|&w| value(w)).collect();
        let ids: Vec<u64> = (0..config::VOCAB as u64).collect();
        for k in [0u32, 1, 20, 257, config::VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 1234,
                    top_k: k,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.1,
                };
                let want = sampling::choose(&values, &ids, position, s).unwrap();
                assert_eq!(
                    want,
                    u64::from(draw(&words, Some(s), position, &[]).unwrap())
                );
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
        let mut bad = words;
        bad[0] = 0x7fc0;
        assert_eq!(
            draw(&bad, None, 0, &[]),
            Err(DrawError::NonfiniteLfmLogits)
        );
    }

    /// Upstream: `backend.zig:488  test "a masked draw is the full-vocabulary draw with the other tokens at -inf"`.
    #[test]
    fn a_masked_draw_is_the_full_vocabulary_draw_with_the_other_tokens_at_neg_inf() {
        let mut words = vec![0u16; config::VOCAB];
        let mut values = vec![0.0f64; config::VOCAB];
        let mut ids = vec![0u64; config::VOCAB];
        let mut mask = vec![0u32; MASK_WORDS];
        for i in 0..config::VOCAB {
            let x = ((i * 37) % 257) as f32 / 8.0 - 16.0;
            words[i] = (x.to_bits() >> 16) as u16;
            let on = i % 7 == 3 || i % 1000 == 1;
            if on {
                mask[i / 32] |= 1u32 << (i % 32);
            }
            values[i] = if on { value(words[i]) } else { f64::NEG_INFINITY };
            ids[i] = i as u64;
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
                let want = sampling::choose(&values, &ids, position, s).unwrap();
                assert_eq!(
                    want,
                    u64::from(draw(&words, Some(s), position, &mask).unwrap())
                );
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
            Err(DrawError::NoAllowedLfmToken)
        );
    }

    /// Upstream: `backend.zig:517  test "zero grant: an attached LFM2 drafter retains committed taps and resumes after a long shared skip"`.
    /// Adaptation: the lane host's `shared_draft_check` replay is not ported;
    /// the drafted wrapper's facts on the family's host facts are checked.
    #[test]
    fn zero_grant_an_attached_lfm2_drafter_retains_committed_taps_and_resumes_after_a_long_shared_skip()
    {
        let target = facts_for(state::WINDOW_ROWS as u32, 16, &[]);
        assert!(target.limit_shared_drafts && target.plain_guard);
        let fake = Fake::new();
        let head = Head {
            guard: true,
            batched: true,
        };
        let wrapped = Drafted::init(Box::new(fake), Box::new(head)).unwrap();
        let facts = wrapped.facts(target);
        assert!(facts.allocate_shared_drafts);
        assert!(facts.mtp && facts.speculate && !facts.speculate_early);
        assert!(facts.draft_streams);
        assert!(facts.limit_shared_drafts);
        assert_eq!(facts.exact_width, state::WINDOW_ROWS as u32);
        assert_eq!(facts.batch_rows, state::BATCH_ROWS as u32);
        assert_eq!(facts.max_streams, 16);
        assert_eq!(facts.drafts, 6);
    }

    /// Upstream: `backend.zig:521  test "shared head costs: an attached LFM2 drafter retains costed copy grants"`.
    /// Adaptation: the lane host's `shared_head_cost_check` replay is not
    /// ported; each attached (plain_guard, batched) record is carried through
    /// the drafted wrapper.
    #[test]
    fn shared_head_costs_an_attached_lfm2_drafter_retains_costed_copy_grants() {
        for guard in [false, true] {
            for batched in [false, true] {
                let target = facts_for(state::WINDOW_ROWS as u32, 16, &[]);
                let fake = Fake::new();
                let head = Head { guard, batched };
                let wrapped = Drafted::init(Box::new(fake), Box::new(head)).unwrap();
                let facts = wrapped.facts(target);
                assert!(facts.allocate_shared_drafts);
                assert_eq!(facts.plain_guard, guard);
                assert_eq!(facts.draft_streams, batched);
                assert!(facts.limit_shared_drafts);
                assert_eq!(facts.drafts, 6);
                assert_eq!(facts.mtp_step_ms, 2.0);
            }
        }
    }

    /// Port-added: bf16 widening and the host options record follow backend.zig.
    #[test]
    fn port_added_value_widening_and_options() {
        assert_eq!(value(0x3f80), 1.0);
        assert_eq!(value(0x4040), 3.0);
        let o = Options::default();
        assert_eq!(o.chunk, 128);
        assert_eq!(o.streams, 8);
        assert_eq!(o.capacity, 0);
    }
}
