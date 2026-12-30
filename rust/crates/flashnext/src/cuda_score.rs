//! Decisions' label scores on CUDA: the prompt through a fresh cache, then its
//! last row's label logits and logsumexp.
//!
//! Port of the host-pure surface of `zig/src/families/flashnext/cuda_score.zig`
//! (101 lines): `labels` (`:7`), `logsumexp` (`:32`) with its inline walk
//! (`:36`), and the host seams behind `CapabilityCases`, `Hook` and
//! `withoutScore` (`:45`, `:85`, `:97`).
//!
//! Labelled adaptations:
//! - `cuda_prompt.Engine.newSeq`/`forward` are device-bound and unported, so
//!   [`LabelSource::forward_row`] supplies the forwarded vocabulary row; every
//!   refusal still runs before that call, matching upstream's "every refusal
//!   before a cache is made".
//! - `lanes.backend.Backend` is a Rust trait, not a data `VTable`: the
//!   optional `score` slot becomes the `has_score` capability. [`Table`] /
//!   [`without_score`] mirror the table capability for host callers, and
//!   [`hook`] mirrors the one-rank `Hook.call` seam.

use crate::cuda_mtp::promote;
use crate::cuda_prompt_wt::{VOCAB, WINDOW};

/// Upstream: `cuda_prompt.zig:53  pub const vocabulary`.
pub const VOCABULARY: usize = VOCAB;
/// Upstream: `cuda_prompt.zig:55  pub const max_tokens` (`weights.window`).
pub const MAX_TOKENS: usize = WINDOW;

/// The score refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreError {
    PromptOutsideContext,
    UnexpectedTensor,
    LabelOutsideVocabulary,
    NonFiniteScore,
    UnsupportedRankOperation,
}

impl std::fmt::Display for ScoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScoreError::PromptOutsideContext => "PromptOutsideContext",
            ScoreError::UnexpectedTensor => "UnexpectedTensor",
            ScoreError::LabelOutsideVocabulary => "LabelOutsideVocabulary",
            ScoreError::NonFiniteScore => "NonFiniteScore",
            ScoreError::UnsupportedRankOperation => "UnsupportedRankOperation",
        })
    }
}

impl std::error::Error for ScoreError {}

/// The forwarded vocabulary row (bf16 bits) a scoring call reads.
pub trait LabelSource {
    /// Run `ids` through a fresh cache and return the last row of at least
    /// [`VOCABULARY`] bf16 entries.
    ///
    /// # Errors
    /// The source's own refusal.
    fn forward_row(&mut self, ids: &[u32]) -> Result<Vec<u16>, ScoreError>;
}

/// One logit per label at the row after `ids` (bf16 widened), and the row's
/// logsumexp in f64 when `mass` (else 0).
///
/// Upstream: `cuda_score.zig:7  pub fn labels`.
///
/// # Errors
/// [`ScoreError::PromptOutsideContext`] for an empty or too-long prompt,
/// [`ScoreError::UnexpectedTensor`] for a bad label/logit request or short
/// row, [`ScoreError::LabelOutsideVocabulary`] for a label past the
/// vocabulary, [`ScoreError::NonFiniteScore`] for a non-finite label or mass
/// row, or the source's error.
pub fn labels<S: LabelSource + ?Sized>(
    source: &mut S,
    context: usize,
    ids: &[u32],
    wanted: &[u32],
    logits: &mut [f64],
    mass: bool,
) -> Result<f64, ScoreError> {
    // every refusal before a cache is made
    if ids.is_empty() || ids.len() > context || ids.len() > MAX_TOKENS {
        return Err(ScoreError::PromptOutsideContext);
    }
    if wanted.is_empty() || wanted.len() != logits.len() {
        return Err(ScoreError::UnexpectedTensor);
    }
    for &t in wanted {
        if t as usize >= VOCABULARY {
            return Err(ScoreError::LabelOutsideVocabulary);
        }
    }
    let row = source.forward_row(ids)?;
    if row.len() < VOCABULARY {
        return Err(ScoreError::UnexpectedTensor);
    }
    let row = &row[..VOCABULARY];
    for (&t, v) in wanted.iter().zip(logits.iter_mut()) {
        *v = f64::from(promote(u16::from_le(row[t as usize])));
        if !v.is_finite() {
            return Err(ScoreError::NonFiniteScore);
        }
    }
    if mass { logsumexp(row) } else { Ok(0.0) }
}

/// The bf16 row's logsumexp in f64; a non-finite row is refused.
///
/// Upstream: `cuda_score.zig:32  fn logsumexp`.
///
/// # Errors
/// [`ScoreError::NonFiniteScore`] when any entry is non-finite.
pub fn logsumexp(row: &[u16]) -> Result<f64, ScoreError> {
    let mut top: f64 = f64::NEG_INFINITY;
    for &b in row {
        let v = f64::from(promote(u16::from_le(b)));
        if !v.is_finite() {
            return Err(ScoreError::NonFiniteScore);
        }
        top = top.max(v);
    }
    let mut sum: f64 = 0.0;
    for &b in row {
        sum += (f64::from(promote(u16::from_le(b))) - top).exp();
    }
    Ok(top + sum.ln())
}

/// The host-side scoring capability table: upstream's vtable slots the score
/// walks read (`prefill_step` presence and the optional `score` entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub prefill_step: bool,
    pub score: bool,
}

/// The capability table for a backend with `ranks` (None: one rank).
///
/// Upstream: `cuda_score.zig:45  CapabilityCases` (`.vtable.score != null`
/// only while `self.ranks == null`).
#[must_use]
pub fn table_for(ranks: Option<usize>) -> Table {
    Table {
        prefill_step: true,
        score: ranks.is_none(),
    }
}

/// A ranked backend keeps its existing callbacks and deliberately advertises
/// no scoring capability.
///
/// Upstream: `cuda_score.zig:97  pub fn withoutScore`.
#[must_use]
pub fn without_score(scored: Table) -> Table {
    Table {
        prefill_step: scored.prefill_step,
        score: false,
    }
}

/// The native adapter's one-rank score hook: a ranked backend refuses before
/// any score runs.
///
/// Upstream: `cuda_score.zig:85  pub fn Hook`.
///
/// # Errors
/// [`ScoreError::UnsupportedRankOperation`] when `ranks` is set, plus
/// [`labels`]'s errors.
pub fn hook<S: LabelSource + ?Sized>(
    ranks: Option<usize>,
    source: &mut S,
    context: usize,
    ids: &[u32],
    wanted: &[u32],
    logits: &mut [f64],
    mass: bool,
) -> Result<f64, ScoreError> {
    if ranks.is_some() {
        return Err(ScoreError::UnsupportedRankOperation);
    }
    labels(source, context, ids, wanted, logits, mass)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_score.zig:36  test "the logsumexp of a bf16 row in f64, and a non-finite row refused"`.
    #[test]
    fn the_logsumexp_of_a_bf16_row_in_f64_and_a_non_finite_row_refused() {
        let one: u16 = 0x3f80; // 1.0
        let two: u16 = 0x4000; // 2.0
        let row = [one, two, one];
        let want = 2.0 + (1.0f64 + 2.0 * (-1.0f64).exp()).ln();
        let got = logsumexp(&row).unwrap();
        assert!(
            ((want - got) / want).abs() < 1e-15,
            "got {got}, want {want}"
        );
        assert_eq!(Err(ScoreError::NonFiniteScore), logsumexp(&[one, 0x7f80]));
    }

    struct FakeSource {
        row: Vec<u16>,
        calls: usize,
    }

    impl LabelSource for FakeSource {
        fn forward_row(&mut self, _ids: &[u32]) -> Result<Vec<u16>, ScoreError> {
            self.calls += 1;
            Ok(self.row.clone())
        }
    }

    /// Port-added: validates `labels`' refusal order and finite-logit/mass
    /// filling over the host seam, without a device cache.
    #[test]
    fn labels_refuses_requests_before_forward_and_fills_finite_logits_and_mass() {
        let mut source = FakeSource {
            row: vec![0u16; VOCABULARY],
            calls: 0,
        };
        source.row[3] = 0x3f80;
        source.row[7] = 0x4000;
        let mut logits = [0.0f64; 2];
        assert_eq!(
            Err(ScoreError::PromptOutsideContext),
            labels(&mut source, 4, &[], &[3], &mut logits[..1], true)
        );
        assert_eq!(
            Err(ScoreError::PromptOutsideContext),
            labels(&mut source, 1, &[1, 2], &[3], &mut logits[..1], true)
        );
        assert_eq!(
            Err(ScoreError::UnexpectedTensor),
            labels(&mut source, 4, &[1], &[], &mut logits[..0], true)
        );
        assert_eq!(
            Err(ScoreError::UnexpectedTensor),
            labels(&mut source, 4, &[1], &[3, 7], &mut logits[..1], true)
        );
        assert_eq!(
            Err(ScoreError::LabelOutsideVocabulary),
            labels(
                &mut source,
                4,
                &[1],
                &[VOCABULARY as u32],
                &mut logits[..1],
                true
            )
        );
        assert_eq!(0, source.calls);
        let mass = labels(&mut source, 4, &[1], &[3, 7], &mut logits, true).unwrap();
        assert_eq!(1, source.calls);
        assert_eq!(1.0, logits[0]);
        assert_eq!(2.0, logits[1]);
        let want = logsumexp(&source.row).unwrap();
        assert!(
            ((want - mass) / want).abs() < 1e-12,
            "mass {mass} want {want}"
        );
        assert_eq!(
            0.0,
            labels(&mut source, 4, &[1], &[3], &mut logits[..1], false).unwrap()
        );
        source.row[7] = 0x7f80;
        assert_eq!(
            Err(ScoreError::NonFiniteScore),
            labels(&mut source, 4, &[1], &[7], &mut logits[..1], true)
        );
        source.row[7] = 0x4000;
        let mut short = FakeSource {
            row: vec![0u16; VOCABULARY - 1],
            calls: 0,
        };
        assert_eq!(
            Err(ScoreError::UnexpectedTensor),
            labels(&mut short, 4, &[1], &[3], &mut logits[..1], true)
        );
    }

    /// Port-added: the capability table, `without_score` and `hook` rank
    /// refusal mirror the upstream vtable seams.
    #[test]
    fn capability_table_without_score_and_hook_rank_refusal() {
        let one = table_for(None);
        assert!(one.prefill_step && one.score);
        let two = table_for(Some(16));
        assert!(two.prefill_step && !two.score);
        let ranked = without_score(one);
        assert!(ranked.prefill_step && !ranked.score);
        let mut source = FakeSource {
            row: vec![0u16; VOCABULARY],
            calls: 0,
        };
        let mut logits = [0.0f64; 1];
        assert_eq!(
            Err(ScoreError::UnsupportedRankOperation),
            hook(Some(2), &mut source, 4, &[1], &[3], &mut logits, true)
        );
        assert_eq!(0, source.calls);
        assert_eq!(
            0.0,
            hook(None, &mut source, 4, &[1], &[3], &mut logits, false).unwrap()
        );
        assert_eq!(1, source.calls);
    }
}
