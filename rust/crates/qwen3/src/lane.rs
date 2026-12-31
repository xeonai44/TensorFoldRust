//! A prompt-only Qwen3 engine's lane backend: a stream's whole prompt in one
//! step, each input's pooled last row kept for its unit-normed embedding, and
//! the reranker's score/decide hooks over the same engine.
//!
//! Port of `zig/src/families/qwen3/lane.zig` (151 lines). The Zig generic
//! `Prompt(Engine, engine_max_inputs)` becomes [`Prompt<E, ENGINE_MAX_INPUTS>`]
//! over the safe [`Engine`] seam; the lanes `Stream`/`Backend.VTable` pointer
//! surface becomes [`Stream`]/[`EmbeddingBatch`] plus the same slot methods
//! (`prefill_step`, `prefill`, `embedding`, `release`, and the prompt-only
//! refusals `first`/`queue`/`read`/`verify`/`keep`/`draft`).
//!
//! Documented blocker (why this is a qwen3-side seam rather than an
//! implementation of `tensorfold_lanes::backend::Backend`): `lanes::stream::Stream`
//! has no `embedding: Option<embedding::Batch>` or `readout` field (and
//! `Spec` is built with exhaustive struct literals in hundreds of call sites,
//! so adding fields there would break the lanes API), while
//! `tensorfold_engine::Request.embedding`/`readout` are opaque `Feature`
//! handles with no `Batch`/`Spec` output slice or logit storage to attach.
//! `tensorfold-lanes` also does not depend on this crate and the lanes
//! `Backend` trait takes `*mut lanes::Stream`; this crate stays dependency-light.
//! The safe seam below carries the metadata the Qwen3 lane reads
//! (`Stream.prompt`, `Stream.embedding`) and validates through the engine's
//! `run` gate, matching `lane.zig` line for line.

use std::collections::HashMap;
use std::fmt;

use tensorfold_core::embedding_vector::{self, EmbeddingError};

use crate::score::{self, Heads, Runner};

/// What a prompt-only engine refuses: drawing, verifying or drafting tokens.
///
/// Upstream: `lane.zig:12  pub const Refusal = error{PromptOnly}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaneError {
    /// Upstream `error.PromptOnly`.
    PromptOnly,
    /// Upstream `error.EmbeddingNotFilled`.
    EmbeddingNotFilled,
    /// Upstream `error.EmbeddingShape`.
    EmbeddingShape,
    /// Upstream `error.NoScoreHead`.
    NoScoreHead,
    /// Upstream `error.Refused` (the refusal reason is written into `problem`).
    Refused,
    /// A refusal from `score::check` / `score::pack`.
    ScoreRefusal(score::Refusal),
    /// A failure from `score::label_logits` / `score::decide_packed`.
    Score(score::Error),
    /// `engine_api.embedding_vector.normalize`.
    Normalize(EmbeddingError),
    /// The engine seam's own failure (upstream `anyerror`).
    Engine(String),
}

impl fmt::Display for LaneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LaneError::PromptOnly => f.write_str("PromptOnly"),
            LaneError::EmbeddingNotFilled => f.write_str("EmbeddingNotFilled"),
            LaneError::EmbeddingShape => f.write_str("EmbeddingShape"),
            LaneError::NoScoreHead => f.write_str("NoScoreHead"),
            LaneError::Refused => f.write_str("Refused"),
            LaneError::ScoreRefusal(r) => r.fmt(f),
            LaneError::Score(e) => e.fmt(f),
            LaneError::Normalize(e) => e.fmt(f),
            LaneError::Engine(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for LaneError {}

impl From<score::Error> for LaneError {
    fn from(e: score::Error) -> Self {
        match e {
            score::Error::Refusal(r) => LaneError::ScoreRefusal(r),
            score::Error::Engine(msg) => LaneError::Engine(msg),
            other => LaneError::Score(other),
        }
    }
}

/// The engine surface `lane.zig` reads from `Engine` (`run`, `window`,
/// `m.spec`): the host seam.
pub trait Engine {
    /// Tokens a pass takes at most (window position bound and `score` limit).
    fn window(&self) -> usize;
    /// A row's width (`m.spec.hidden`).
    fn hidden(&self) -> usize;
    /// The vocabulary bound (`m.spec.vocab`).
    fn vocab(&self) -> usize;
    /// Each input's final-normed last row after `trunk` at `ends` (the
    /// engine's `run`; the GPU `Engine.run` stays a device follow-up).
    ///
    /// # Errors
    /// The engine seam's refusal.
    fn run(
        &mut self,
        tokens: &[u32],
        trunk: u32,
        ends: &[u32],
        rows: &mut [f32],
    ) -> Result<(), LaneError>;
}

/// A stream's embedding batch metadata: each independent input's token end.
///
/// Labelled adaptation: upstream `lanes.embedding.Batch` also borrows the
/// output slice (`output: []f32`); here the output slice is the `out`
/// parameter of [`Prompt::embedding`], as in `lanes::Backend::embedding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingBatch<'a> {
    pub ends: &'a [u32],
    pub dimensions: u32,
}

/// The stream fields the prompt lane reads: its prompt tokens and optional
/// embedding batch.
///
/// Labelled adaptation of `lanes.Stream`'s prompt-only metadata (blocker in
/// the module docs); stream identity is its address, as upstream keys `slots`
/// by `*Stream`.
pub struct Stream<'a> {
    pub prompt: &'a [u32],
    pub embedding: Option<EmbeddingBatch<'a>>,
}

impl<'a> Stream<'a> {
    /// A generation stream (no embedding batch): the lane refuses it as PromptOnly.
    #[must_use]
    pub fn new(prompt: &'a [u32]) -> Stream<'a> {
        Stream {
            prompt,
            embedding: None,
        }
    }

    /// An embedding stream carrying its batch ends.
    #[must_use]
    pub fn embedding(prompt: &'a [u32], batch: EmbeddingBatch<'a>) -> Stream<'a> {
        Stream {
            prompt,
            embedding: Some(batch),
        }
    }
}

/// The reranker runner passed to `score::decide_packed`.
struct PromptRunner<'a, E: Engine> {
    engine: &'a mut E,
    hidden: usize,
}

impl<E: Engine> Runner for PromptRunner<'_, E> {
    fn hidden(&self) -> usize {
        self.hidden
    }

    fn run(
        &mut self,
        tokens: &[u32],
        trunk: u32,
        ends: &[u32],
        rows: &mut [f32],
    ) -> Result<(), score::Error> {
        self.engine
            .run(tokens, trunk, ends, rows)
            .map_err(|e| score::Error::Engine(e.to_string()))
    }
}

/// The backend over `Engine` (`run`, `window`, `m.spec`), packing at most
/// `ENGINE_MAX_INPUTS` inputs a run.
///
/// Upstream: `lane.zig:15-20  pub fn Prompt(Engine, engine_max_inputs)`.
pub struct Prompt<E: Engine, const ENGINE_MAX_INPUTS: usize> {
    engine: E,
    /// The checkpoint's Normalize module: unit L2 rows.
    normalize: bool,
    /// Each stream's pooled fp32 rows, from its prompt pass to its release.
    slots: HashMap<usize, Vec<f32>>,
    /// The reranker's head rows, when the checkpoint scores labels.
    pub heads: Option<Heads>,
}

impl<E: Engine, const ENGINE_MAX_INPUTS: usize> Prompt<E, ENGINE_MAX_INPUTS> {
    /// Upstream: `lane.zig:45  pub fn init`.
    #[must_use]
    pub fn new(engine: E, normalize: bool) -> Self {
        Prompt {
            engine,
            normalize,
            slots: HashMap::new(),
            heads: None,
        }
    }

    fn slot_key(stream: &Stream<'_>) -> usize {
        std::ptr::from_ref(stream) as usize
    }

    /// The score hook: one prompt's last row through the engine, its label
    /// logits in f64; no mass.
    ///
    /// Upstream: `lane.zig:57  pub fn scoreLabels`.
    ///
    /// # Errors
    /// `NoScoreHead`, a score refusal, or the engine/head read failure.
    pub fn score_labels(
        &mut self,
        ids: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, LaneError> {
        let Some(heads) = self.heads.as_mut() else {
            return Err(LaneError::NoScoreHead);
        };
        let window = self.engine.window();
        let vocab = self.engine.vocab();
        score::check(ids, labels, logits, mass, window, vocab, heads.count)
            .map_err(LaneError::ScoreRefusal)?;
        let hidden = self.engine.hidden();
        let mut row = vec![0.0f32; hidden];
        let end = u32::try_from(ids.len())
            .map_err(|_| LaneError::Engine("prompt length exceeds u32".to_string()))?;
        self.engine.run(ids, 0, &[end], &mut row)?;
        score::label_logits(heads, &row, labels, logits)?;
        Ok(0.0)
    }

    /// The decide hook: the trunk once a run, branches packed after it; a last
    /// row keeps `score_labels`'s bits.
    ///
    /// Upstream: `lane.zig:70  pub fn decideLabels`.
    ///
    /// # Errors
    /// `NoScoreHead`, `Refused` with `problem` set, or the engine failure.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_labels(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
        problem: &mut &'static str,
    ) -> Result<(), LaneError> {
        let Some(heads) = self.heads.as_mut() else {
            return Err(LaneError::NoScoreHead);
        };
        let window = self.engine.window();
        let vocab = self.engine.vocab();
        if let Err(err) = score::check_decision(
            trunk,
            branches,
            counts,
            labels,
            logits,
            window,
            vocab,
            heads.count,
        ) {
            *problem = score::problem_of(err);
            return Err(LaneError::Refused);
        }
        let hidden = self.engine.hidden();
        let mut runner = PromptRunner {
            engine: &mut self.engine,
            hidden,
        };
        score::decide_packed(
            &mut runner,
            heads,
            trunk,
            branches,
            counts,
            labels,
            logits,
            window,
            ENGINE_MAX_INPUTS,
        )?;
        Ok(())
    }

    /// The whole prompt in one step: every input's last row, kept for `embedding`.
    ///
    /// Upstream: `lane.zig:98  fn prefillStep`.
    ///
    /// # Errors
    /// `PromptOnly` for a stream without an embedding batch; the engine failure.
    pub fn prefill_step(&mut self, stream: &Stream<'_>, _max_rows: u32) -> Result<bool, LaneError> {
        let Some(batch) = stream.embedding else {
            return Err(LaneError::PromptOnly);
        };
        let hidden = self.engine.hidden();
        let len = batch
            .ends
            .len()
            .checked_mul(hidden)
            .ok_or_else(|| LaneError::Engine("embedding rows overflow".to_string()))?;
        let mut rows = vec![0.0f32; len];
        self.engine.run(stream.prompt, 0, batch.ends, &mut rows)?;
        self.slots.insert(Self::slot_key(stream), rows);
        Ok(true)
    }

    /// Upstream: `lane.zig:111  fn prefill`.
    ///
    /// # Errors
    /// `PromptOnly` or the engine failure.
    pub fn prefill(&mut self, stream: &Stream<'_>) -> Result<(), LaneError> {
        let _ = self.prefill_step(stream, 0)?;
        Ok(())
    }

    /// The stream's pooled rows into `out`, each unit-normed when the
    /// checkpoint normalizes.
    ///
    /// Upstream: `lane.zig:116  fn embedding`.
    ///
    /// # Errors
    /// `EmbeddingNotFilled`, `EmbeddingShape`, or `Normalize` for a zero/non-finite row.
    pub fn embedding(&mut self, stream: &Stream<'_>, out: &mut [f32]) -> Result<(), LaneError> {
        let rows = self
            .slots
            .get(&Self::slot_key(stream))
            .ok_or(LaneError::EmbeddingNotFilled)?;
        if rows.len() != out.len() {
            return Err(LaneError::EmbeddingShape);
        }
        out.copy_from_slice(rows);
        if !self.normalize {
            return Ok(());
        }
        let hidden = self.engine.hidden();
        if hidden == 0 {
            return Ok(());
        }
        for row in out.chunks_exact_mut(hidden) {
            embedding_vector::normalize(row).map_err(LaneError::Normalize)?;
        }
        Ok(())
    }

    /// Free the stream's kept rows.
    ///
    /// Upstream: `lane.zig:127  fn release`.
    pub fn release(&mut self, stream: &Stream<'_>) {
        self.slots.remove(&Self::slot_key(stream));
    }

    /// Upstream: `lane.zig:132  fn first` (refuses).
    ///
    /// # Errors
    /// Always `PromptOnly`.
    pub fn first(&mut self, _stream: &Stream<'_>, _position: u64) -> Result<u64, LaneError> {
        Err(LaneError::PromptOnly)
    }

    /// Upstream: `lane.zig:135  fn queue` (refuses; `feed` is generic as the
    /// crate does not depend on `lanes::backend::Feed`).
    ///
    /// # Errors
    /// Always `PromptOnly`.
    pub fn queue<F>(
        &mut self,
        _stream: &Stream<'_>,
        _feed: F,
        _position: u64,
    ) -> Result<u64, LaneError> {
        Err(LaneError::PromptOnly)
    }

    /// Upstream: `lane.zig:138  fn read` (refuses).
    ///
    /// # Errors
    /// Always `PromptOnly`.
    pub fn read(&mut self, _handle: u64) -> Result<u32, LaneError> {
        Err(LaneError::PromptOnly)
    }

    /// Upstream: `lane.zig:141  fn verify` (refuses).
    ///
    /// # Errors
    /// Always `PromptOnly`.
    pub fn verify<W, V>(&mut self, _windows: &[W], _out: &mut [V]) -> Result<(), LaneError> {
        Err(LaneError::PromptOnly)
    }

    /// Upstream: `lane.zig:144  fn keep` (refuses).
    ///
    /// # Errors
    /// Always `PromptOnly`.
    pub fn keep<W>(&mut self, _windows: &[W], _paths: &[&[u32]]) -> Result<(), LaneError> {
        Err(LaneError::PromptOnly)
    }

    /// Upstream: `lane.zig:147  fn draft` (refuses).
    ///
    /// # Errors
    /// Always `PromptOnly`.
    pub fn draft<D>(&mut self, _requests: &[D]) -> Result<(), LaneError> {
        Err(LaneError::PromptOnly)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host engine recording each pass's arguments and filling every row
    /// with a deterministic function of the last token of its input.
    struct FakeEngine {
        window: usize,
        hidden: usize,
        vocab: usize,
        runs: Vec<(Vec<u32>, u32, Vec<u32>)>,
        fail_at: Option<usize>,
        row_value: f32,
    }

    impl FakeEngine {
        fn new(window: usize, hidden: usize, vocab: usize) -> Self {
            FakeEngine {
                window,
                hidden,
                vocab,
                runs: Vec::new(),
                fail_at: None,
                row_value: 1.0,
            }
        }
    }

    impl Engine for FakeEngine {
        fn window(&self) -> usize {
            self.window
        }
        fn hidden(&self) -> usize {
            self.hidden
        }
        fn vocab(&self) -> usize {
            self.vocab
        }
        fn run(
            &mut self,
            tokens: &[u32],
            trunk: u32,
            ends: &[u32],
            rows: &mut [f32],
        ) -> Result<(), LaneError> {
            if self.fail_at == Some(self.runs.len()) {
                return Err(LaneError::Engine("planted engine failure".to_string()));
            }
            self.runs.push((tokens.to_vec(), trunk, ends.to_vec()));
            assert_eq!(rows.len(), ends.len() * self.hidden);
            for (i, row) in rows.chunks_exact_mut(self.hidden).enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    // a zero row_value plants an all-zero row; otherwise the
                    // last token of the input plus the column
                    if self.row_value == 0.0 {
                        *x = 0.0;
                        continue;
                    }
                    let end = ends[i] as usize;
                    *x = tokens[end - 1] as f32 + j as f32;
                }
            }
            Ok(())
        }
    }

    fn heads(hidden: usize, count: usize, rows: &[(u32, [f32; 2])]) -> Heads {
        let mut h = Heads::of(hidden, count, "lm_head.weight", std::path::Path::new("."));
        for (id, row) in rows {
            h.rows.insert(*id, row.to_vec());
        }
        h
    }

    /// Port-added walk of `lane.zig:98-130`: a batch's prompt pass in one
    /// step, its rows kept, normalized only when the checkpoint normalizes,
    /// shape/absent refusals, overwrite on re-prefill and release.
    #[test]
    fn prompt_prefill_keeps_each_inputs_last_row_normalizes_and_releases() {
        let prompt = [1u32, 2, 3, 4, 5];
        let batch = EmbeddingBatch {
            ends: &[2, 5],
            dimensions: 4,
        };
        let mut raw: Prompt<_, 4> = Prompt::new(FakeEngine::new(8, 4, 10), false);
        assert!(raw.heads.is_none());
        let s = Stream::embedding(&prompt, batch);
        assert_eq!(raw.prefill_step(&s, 0), Ok(true));
        assert_eq!(raw.engine.runs.len(), 1);
        assert_eq!(raw.engine.runs[0], (prompt.to_vec(), 0, vec![2, 5]));
        // row i holds the input's last token (2 and 5) plus the column
        let mut out = [0.0f32; 8];
        raw.embedding(&s, &mut out).unwrap();
        assert_eq!(out, [2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0]);
        // wrong output shape refuses without touching out
        let mut short = [9.0f32; 4];
        assert_eq!(
            raw.embedding(&s, &mut short),
            Err(LaneError::EmbeddingShape)
        );
        assert_eq!(short, [9.0; 4]);
        // re-prefill overwrites the kept rows
        let s2 = Stream::embedding(
            &[9, 1],
            EmbeddingBatch {
                ends: &[2],
                dimensions: 4,
            },
        );
        raw.prefill(&s2).unwrap();
        let mut out2 = [0.0f32; 4];
        raw.embedding(&s2, &mut out2).unwrap();
        assert_eq!(out2, [1.0, 2.0, 3.0, 4.0]);
        // each stream keeps its own slot; release frees only its own
        raw.release(&s2);
        assert_eq!(
            raw.embedding(&s2, &mut out2),
            Err(LaneError::EmbeddingNotFilled)
        );
        raw.embedding(&s, &mut out).unwrap();
        assert_eq!(out, [2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0]);
        // normalize unit-norms each pooled row
        let mut unit: Prompt<_, 4> = Prompt::new(FakeEngine::new(8, 4, 10), true);
        let u = Stream::embedding(
            &[1, 3, 4],
            EmbeddingBatch {
                ends: &[3],
                dimensions: 4,
            },
        );
        unit.prefill(&u).unwrap();
        let mut uout = [0.0f32; 4];
        unit.embedding(&u, &mut uout).unwrap();
        // row is [4, 5, 6, 7]; unit length
        let norm = (16.0f64 + 25.0 + 36.0 + 49.0).sqrt();
        for (got, want) in uout.iter().zip([4.0f64, 5.0, 6.0, 7.0]) {
            assert_eq!(*got, (want / norm) as f32);
        }
        // a zero row is the normalizer's ZeroEmbeddingNorm refusal
        let mut zero: Prompt<_, 4> = Prompt::new(FakeEngine::new(8, 4, 10), true);
        zero.engine.row_value = 0.0;
        let z = Stream::embedding(
            &[0],
            EmbeddingBatch {
                ends: &[1],
                dimensions: 4,
            },
        );
        zero.prefill(&z).unwrap();
        assert_eq!(
            zero.embedding(&z, &mut uout),
            Err(LaneError::Normalize(EmbeddingError::ZeroEmbeddingNorm))
        );
    }

    /// Port-added walk of `lane.zig:132-149`: every non-embedding slot
    /// refuses as PromptOnly, and a stream without a batch cannot prefill; a
    /// prefill before any pass is EmbeddingNotFilled.
    #[test]
    fn prompt_only_slots_refuse_and_an_unbatched_stream_refuses_prefill() {
        let mut p: Prompt<_, 1> = Prompt::new(FakeEngine::new(8, 4, 10), false);
        let plain = [7u32, 8];
        let s = Stream::new(&plain);
        assert_eq!(p.prefill_step(&s, 0), Err(LaneError::PromptOnly));
        assert_eq!(p.prefill(&s), Err(LaneError::PromptOnly));
        assert!(p.engine.runs.is_empty());
        let mut out = [0.0f32; 4];
        assert_eq!(
            p.embedding(&s, &mut out),
            Err(LaneError::EmbeddingNotFilled)
        );
        assert_eq!(p.first(&s, 0), Err(LaneError::PromptOnly));
        assert_eq!(p.queue(&s, (), 0), Err(LaneError::PromptOnly));
        assert_eq!(p.read(0), Err(LaneError::PromptOnly));
        assert_eq!(
            p.verify::<(), f32>(&[], &mut []),
            Err(LaneError::PromptOnly)
        );
        assert_eq!(p.keep::<()>(&[], &[]), Err(LaneError::PromptOnly));
        assert_eq!(p.draft::<()>(&[]), Err(LaneError::PromptOnly));
        p.release(&s);
    }

    /// Port-added walk of `lane.zig:57-67`: no head refuses, a bad call
    /// refuses before any run, and a prompt's last row dots the cached head
    /// rows in f64 exactly like `score::label_logits` (the `decide_test`
    /// comparison, host half).
    #[test]
    fn score_labels_needs_a_head_checks_first_and_dots_the_last_row() {
        let mut p: Prompt<_, 4> = Prompt::new(FakeEngine::new(8, 2, 10), false);
        let mut logits = [0.0f64; 2];
        assert_eq!(
            p.score_labels(&[1, 2], &[2, 0], &mut logits, false),
            Err(LaneError::NoScoreHead)
        );
        assert!(p.engine.runs.is_empty());
        p.heads = Some(heads(2, 3, &[(2, [3.0, -3.0]), (0, [1.0, -1.0])]));
        // FakeEngine returns the last token (2) plus the column: [2, 3]
        assert_eq!(
            p.score_labels(&[1, 2], &[2, 0], &mut logits, false),
            Ok(0.0)
        );
        assert_eq!(logits, [2.0 * 3.0 - 3.0 * 3.0, 2.0 * 1.0 - 3.0]);
        assert_eq!(p.engine.runs.len(), 1);
        assert_eq!(p.engine.runs[0], (vec![1, 2], 0, vec![2]));
        // a bad call refuses before any work
        let runs = p.engine.runs.len();
        let mut out2 = [0.0f64; 2];
        assert_eq!(
            p.score_labels(&[1, 2], &[2, 0], &mut out2, true),
            Err(LaneError::ScoreRefusal(score::Refusal::MassUnsupported))
        );
        assert_eq!(
            p.score_labels(&[], &[2, 0], &mut out2, false),
            Err(LaneError::ScoreRefusal(score::Refusal::BadPrompt))
        );
        assert_eq!(
            p.score_labels(&[10], &[2, 0], &mut out2, false),
            Err(LaneError::ScoreRefusal(score::Refusal::BadPrompt))
        );
        assert_eq!(
            p.score_labels(&[1], &[3], &mut out2[..1], false),
            Err(LaneError::ScoreRefusal(score::Refusal::BadLabels))
        );
        assert_eq!(p.engine.runs.len(), runs);
    }

    /// Port-added walk of `lane.zig:70-86`: packed branches give each
    /// branch's labels the logits of its own whole prompt across several
    /// runs (packs at `ENGINE_MAX_INPUTS`), an empty branch is `Refused` with
    /// the score reason, and runner failures keep their engine message.
    #[test]
    fn decide_labels_packs_branches_equals_score_labels_and_refuses_bad_calls() {
        // hidden 2, head rows: label id 1 -> [1, 1], id 0 -> [2, 0]
        let mk_heads = || heads(2, 3, &[(1, [1.0, 1.0]), (0, [2.0, 0.0])]);
        let mut p: Prompt<_, 2> = Prompt::new(FakeEngine::new(16, 2, 20), false);
        let mut logits = [0.0f64; 3];
        let mut problem = "";
        assert_eq!(
            p.decide_labels(&[1], &[&[2]], &[1], &[1], &mut logits[..1], &mut problem),
            Err(LaneError::NoScoreHead)
        );
        p.heads = Some(mk_heads());
        let trunk = [1u32, 2];
        let branches: [&[u32]; 3] = [&[3], &[4, 5], &[6]];
        let counts = [2usize, 0, 1];
        // counts has a zero -> BadLabels check refused with its problem, before any run
        assert_eq!(
            p.decide_labels(
                &trunk,
                &branches,
                &counts,
                &[1, 0, 1],
                &mut logits,
                &mut problem
            ),
            Err(LaneError::Refused)
        );
        assert_eq!(problem, score::problem_of(score::Refusal::BadLabels));
        assert!(p.engine.runs.is_empty());
        // valid: 3 branches, packing at most 2 per run -> two runs
        let counts = [2usize, 1, 1];
        let labels = [1u32, 0, 1, 0];
        let mut packed = [0.0f64; 4];
        p.decide_labels(
            &trunk,
            &branches,
            &counts,
            &labels,
            &mut packed,
            &mut problem,
        )
        .unwrap();
        assert_eq!(p.engine.runs.len(), 2);
        assert_eq!(p.engine.runs[0], (vec![1, 2, 3, 4, 5], 2, vec![3, 5]));
        assert_eq!(p.engine.runs[1], (vec![1, 2, 6], 2, vec![3]));
        // each branch's labels equal scoreLabels alone, bit for bit
        let mut at = 0usize;
        for (branch, &n) in branches.iter().zip(&counts) {
            let mut full = trunk.to_vec();
            full.extend_from_slice(branch);
            let mut alone = vec![0.0f64; n];
            p.score_labels(&full, &labels[at..][..n], &mut alone, false)
                .unwrap();
            for (x, y) in packed[at..][..n].iter().zip(&alone) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            at += n;
        }
        // an empty branch is the client's error: refused with BadPrompt's reason
        let empty: [&[u32]; 1] = [&[]];
        problem = "";
        assert_eq!(
            p.decide_labels(
                &trunk,
                &empty,
                &[2],
                &labels[..2],
                &mut packed[..2],
                &mut problem
            ),
            Err(LaneError::Refused)
        );
        assert_eq!(problem, score::problem_of(score::Refusal::BadPrompt));
        // a failure from the engine's decide run surfaces with its message
        let mut failing: Prompt<_, 2> = Prompt::new(FakeEngine::new(16, 2, 20), false);
        failing.heads = Some(mk_heads());
        failing.engine.fail_at = Some(0);
        let mut out = [0.0f64; 2];
        cause_err(&mut failing, &mut out, &mut problem);
    }

    fn cause_err(p: &mut Prompt<FakeEngine, 2>, out: &mut [f64], problem: &mut &'static str) {
        let err = p
            .decide_labels(&[1], &[&[2]], &[2], &[1, 0], out, problem)
            .unwrap_err();
        assert_eq!(err, LaneError::Engine("planted engine failure".to_string()));
        // score_labels also forwards the engine failure
        let mut loader: Prompt<FakeEngine, 2> = Prompt::new(FakeEngine::new(16, 2, 20), false);
        loader.heads = Some(heads(2, 3, &[(1, [1.0, 1.0]), (0, [2.0, 0.0])]));
        loader.engine.fail_at = Some(0);
        let mut one = [0.0f64; 1];
        assert_eq!(
            loader.score_labels(&[1], &[1], &mut one, false),
            Err(LaneError::Engine("planted engine failure".to_string()))
        );
    }
}
