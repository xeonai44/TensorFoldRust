//! Host-safe prompt-only completion for embedding and readout jobs.
//!
//! Port of `zig/src/core/lane_embeddings.zig` and
//! `zig/src/core/lane_readouts.zig` (completion ordering, output preset,
//! finiteness checks, cancellation timing, one release and trace outcome), plus
//! `readout.zig:62 widen`. The opaque `tensorfold_engine::Feature` request
//! payloads carry host-owned shared outputs here (labelled adaptation: Zig
//! borrows request storage for the stream's lifetime; Rust's boxed `'static`
//! request cannot hold a borrowed slice, so the shared `Arc<Mutex<_>>` is the
//! host-safe stand-in). The live lane-host wiring stays in `lane_host_fill.rs`
//! / `lane_host.rs`, untouched by this tranche.

use crate::embedding::{Batch, EmbeddingError, Info as EmbeddingInfo};
use crate::readout::{Info as ReadoutInfo, Kind, ReadoutError, Spec};
use std::sync::{Arc, Mutex};
use tensorfold_engine::Feature;

/// The BF16 quiet NaN the logits hold until the backend writes them: an
/// unwritten logit fails the finite check.
///
/// Upstream: `lane_readouts.zig:6  pub const unwritten`.
pub const READOUT_UNWRITTEN: u16 = 0x7fc0;

/// A BF16 value's bits as the FP32 it widens to exactly.
///
/// Upstream: `lane_readouts.zig:42  pub fn widen`.
#[must_use]
pub fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Whether a BF16 bit pattern widens to a finite FP32 value.
///
/// Upstream: `lane_readouts.zig:31` (`std.math.isFinite(widen(bits))`).
#[must_use]
pub fn finite_logit(bits: u16) -> bool {
    widen(bits).is_finite()
}

/// A host-owned embedding batch payload stored in `Request.embedding`.
///
/// Labelled adaptation of `lanes.embedding.Batch` for the opaque `Feature`
/// request seam: the token ends and dimensions are owned, and the output is
/// shared with the caller through an `Arc<Mutex<Vec<f32>>>`.
#[derive(Clone, Debug)]
pub struct EmbeddingJob {
    pub ends: Vec<u32>,
    pub dimensions: u32,
    pub output: Arc<Mutex<Vec<f32>>>,
}

impl EmbeddingJob {
    /// Builds an embedding payload with a zeroed output of `len` floats (the
    /// batch's `inputs * dimensions`).
    #[must_use]
    pub fn new(ends: Vec<u32>, dimensions: u32, len: usize) -> EmbeddingJob {
        EmbeddingJob {
            ends,
            dimensions,
            output: Arc::new(Mutex::new(vec![0.0; len])),
        }
    }

    /// Validates the batch against the embedding surface, topology and output.
    /// Owned storage cannot alias the request slices, so the alias check is
    /// structurally satisfied.
    ///
    /// Upstream: `embedding.zig:33  validate`.
    ///
    /// # Errors
    /// The embedding refusal matching `embedding::Batch::validate`.
    pub fn validate(
        &self,
        info: EmbeddingInfo<'_>,
        tokens: &[u32],
        context: u32,
    ) -> Result<(), EmbeddingError> {
        let mut output = self.output.lock().unwrap_or_else(|e| e.into_inner());
        let batch = Batch {
            ends: &self.ends,
            dimensions: self.dimensions,
            output: &mut output,
        };
        batch.validate(info, tokens, context)
    }

    /// Wraps the payload for `Request.embedding`.
    #[must_use]
    pub fn into_feature(self) -> Feature {
        Feature::new(self)
    }
}

/// A host-owned readout spec payload stored in `Request.readout`.
///
/// Labelled adaptation of `lanes.readout.Spec` for the opaque `Feature`
/// request seam: spans and types are owned, logits are shared through an
/// `Arc<Mutex<Vec<u16>>>`.
#[derive(Clone, Debug)]
pub struct ReadoutJob {
    pub kind: Kind,
    pub question_spans: Vec<[u32; 2]>,
    pub question_types: Vec<u8>,
    pub option_spans: Vec<[u32; 2]>,
    pub option_question: Vec<u16>,
    pub logits: Arc<Mutex<Vec<u16>>>,
}

impl ReadoutJob {
    /// Builds a readout payload with `options` unwritten logits.
    #[must_use]
    pub fn new(
        question_spans: Vec<[u32; 2]>,
        question_types: Vec<u8>,
        option_spans: Vec<[u32; 2]>,
        option_question: Vec<u16>,
    ) -> ReadoutJob {
        let options = option_spans.len();
        ReadoutJob {
            kind: Kind::JointSchema,
            question_spans,
            question_types,
            option_spans,
            option_question,
            logits: Arc::new(Mutex::new(vec![0; options])),
        }
    }

    /// Validates the readout against the surface, prompt/context bounds and
    /// the spec's own rules. Owned logits cannot alias the request slices.
    ///
    /// Upstream: `readout.zig:26  validate`.
    ///
    /// # Errors
    /// The readout refusal matching `readout::Spec::validate`.
    pub fn validate(
        &self,
        info: ReadoutInfo<'_>,
        prompt: &[u32],
        context: u32,
    ) -> Result<(), ReadoutError> {
        let mut logits = self.logits.lock().unwrap_or_else(|e| e.into_inner());
        let spec = Spec {
            kind: self.kind,
            question_spans: &self.question_spans,
            question_types: &self.question_types,
            option_spans: &self.option_spans,
            option_question: &self.option_question,
            logits: &mut logits,
        };
        spec.validate(info, prompt, context)
    }

    /// Wraps the payload for `Request.readout`.
    #[must_use]
    pub fn into_feature(self) -> Feature {
        Feature::new(self)
    }
}

/// The backend hooks completion drives (upstream `vtable.embedding`,
/// `vtable.readout_finish`, `release`).
///
/// Port-added safe seam replacing the raw backend pointer and stream in the
/// host-safe completion harness.
pub trait CompleteBackend {
    fn embedding(&mut self, out: &mut [f32]) -> Result<(), String>;
    fn readout_finish(&mut self, out: &mut [u16]) -> Result<(), String>;
    fn has_embedding(&self) -> bool {
        true
    }
    fn has_readout_finish(&self) -> bool {
        true
    }
    fn release(&mut self);
}

/// The stream's terminal reason after completion.
///
/// Upstream: `lane_embeddings.zig:19` / `lane_readouts.zig:26`
/// (`.length`, `.cancelled`, `.error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Terminal {
    Length,
    Cancelled,
    Error,
}

/// A completion refusal surfaced to the failed job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompleteError {
    Cancelled,
    Backend(String),
    NoEmbeddingBackend,
    NoReadoutBackend,
    NonFiniteEmbedding,
    NonFiniteReadout,
}

impl CompleteError {
    /// The upstream error name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            CompleteError::Cancelled => "Cancelled",
            CompleteError::Backend(message) => message,
            CompleteError::NoEmbeddingBackend => "NoEmbeddingBackend",
            CompleteError::NoReadoutBackend => "NoReadoutBackend",
            CompleteError::NonFiniteEmbedding => "NonFiniteEmbedding",
            CompleteError::NonFiniteReadout => "NonFiniteReadout",
        }
    }
}

/// What one completion did: terminal reason, failure and the trace outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub terminal: Terminal,
    pub failure: Option<CompleteError>,
    pub released: bool,
}

impl Completion {
    /// The trace's `complete` line outcome (upstream `ok`).
    #[must_use]
    pub fn trace_ok(&self) -> bool {
        self.failure.is_none()
    }
}

fn finish(failure: Option<CompleteError>, released: bool) -> Completion {
    let terminal = match &failure {
        None => Terminal::Length,
        Some(CompleteError::Cancelled) => Terminal::Cancelled,
        Some(_) => Terminal::Error,
    };
    Completion {
        terminal,
        failure,
        released,
    }
}

/// Completes a stepped embedding prompt before releasing its backend state:
/// cancelled requests skip the hook, the output is preset NaN, the hook runs,
/// every value must be finite, a cancel during transfer wins, then exactly one
/// release.
///
/// Upstream: `lane_embeddings.zig:6  pub fn complete`.
pub fn complete_embedding(
    backend: &mut dyn CompleteBackend,
    cancelled: &mut dyn FnMut() -> bool,
    job: &EmbeddingJob,
) -> Completion {
    let mut failure: Option<CompleteError> = None;
    if cancelled() {
        failure = Some(CompleteError::Cancelled);
    } else {
        let mut output = job.output.lock().unwrap_or_else(|e| e.into_inner());
        output.fill(f32::NAN);
        if backend.has_embedding() {
            match backend.embedding(&mut output) {
                Ok(()) => {}
                Err(message) => failure = Some(CompleteError::Backend(message)),
            }
        } else {
            failure = Some(CompleteError::NoEmbeddingBackend);
        }
        if failure.is_none() && output.iter().any(|value| !value.is_finite()) {
            failure = Some(CompleteError::NonFiniteEmbedding);
        }
        if failure.is_none() && cancelled() {
            failure = Some(CompleteError::Cancelled);
        }
    }
    backend.release();
    finish(failure, true)
}

/// Completes a filled readout prompt: cancelled requests skip the hook, the
/// logits are preset to the quiet NaN, the hook writes them, every logit must
/// be finite, a cancel during transfer wins, then exactly one release.
///
/// Upstream: `lane_readouts.zig:10  pub fn complete`.
pub fn complete_readout(
    backend: &mut dyn CompleteBackend,
    cancelled: &mut dyn FnMut() -> bool,
    job: &ReadoutJob,
) -> Completion {
    let mut failure: Option<CompleteError> = None;
    if cancelled() {
        failure = Some(CompleteError::Cancelled);
    } else {
        let mut logits = job.logits.lock().unwrap_or_else(|e| e.into_inner());
        logits.fill(READOUT_UNWRITTEN);
        if backend.has_readout_finish() {
            match backend.readout_finish(&mut logits) {
                Ok(()) => {}
                Err(message) => failure = Some(CompleteError::Backend(message)),
            }
        } else {
            failure = Some(CompleteError::NoReadoutBackend);
        }
        if failure.is_none() && logits.iter().any(|bits| !finite_logit(*bits)) {
            failure = Some(CompleteError::NonFiniteReadout);
        }
        if failure.is_none() && cancelled() {
            failure = Some(CompleteError::Cancelled);
        }
    }
    backend.release();
    finish(failure, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::readout::ReadoutError;

    fn bf16(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    const PROMPT: [u32; 8] = [2, 7, 1, 8, 3, 5, 9, 4];

    fn spec_job(logits: usize) -> ReadoutJob {
        ReadoutJob {
            kind: Kind::JointSchema,
            question_spans: vec![[0, 2], [5, 6]],
            question_types: vec![1, 0],
            option_spans: vec![[2, 4], [4, 5], [6, 8]],
            option_question: vec![0, 0, 1],
            logits: Arc::new(Mutex::new(vec![0; logits])),
        }
    }

    fn readout_cap() -> ReadoutInfo<'static> {
        ReadoutInfo {
            kinds: &[Kind::JointSchema],
            max_rows: 64,
            max_questions: 4,
            max_options: 8,
        }
    }

    /// The fake encoder writes each input's token sum and length as f32;
    /// mirrors `lane_embedding_test.zig:39 embedding`.
    struct Encoder {
        mode: Mode,
        embeds: usize,
        finishes: usize,
        releases: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        Normal,
        Fail,
        Partial,
        Infinite,
        PartialReadout,
        NoEmbeddingHook,
        NoReadoutHook,
    }

    impl Encoder {
        fn new(mode: Mode) -> Encoder {
            Encoder {
                mode,
                embeds: 0,
                finishes: 0,
                releases: 0,
            }
        }
    }

    impl CompleteBackend for Encoder {
        fn has_embedding(&self) -> bool {
            self.mode != Mode::NoEmbeddingHook
        }

        fn has_readout_finish(&self) -> bool {
            self.mode != Mode::NoReadoutHook
        }

        fn embedding(&mut self, out: &mut [f32]) -> Result<(), String> {
            self.embeds += 1;
            match self.mode {
                Mode::Fail => return Err("InjectedEmbeddingFailure".into()),
                Mode::Partial | Mode::PartialReadout => {
                    out[0] = 0.0;
                    return Ok(());
                }
                _ => {}
            }
            let mut at = 0usize;
            for (i, end) in [2usize, 6].iter().enumerate() {
                let sum: u32 = PROMPT[at..*end].iter().sum();
                out[i * 2] = sum as f32;
                out[i * 2 + 1] = (*end - at) as f32;
                at = *end;
            }
            Ok(())
        }

        fn readout_finish(&mut self, out: &mut [u16]) -> Result<(), String> {
            self.finishes += 1;
            match self.mode {
                Mode::Fail => return Err("InjectedReadoutFailure".into()),
                Mode::PartialReadout => {
                    // leave the last logit as the host preset it
                    let last = out.len().saturating_sub(1);
                    for (j, slot) in out.iter_mut().enumerate().take(last) {
                        *slot = bf16(100.0 * j as f32 + PROMPT[j] as f32);
                    }
                }
                _ => {
                    let sums = [PROMPT[2] + PROMPT[3], PROMPT[4], PROMPT[6] + PROMPT[7]];
                    let question = [0usize, 0, 1];
                    for (j, slot) in out.iter_mut().enumerate().take(sums.len()) {
                        *slot = bf16((sums[j] as usize + 100 * question[j]) as f32);
                    }
                }
            }
            if self.mode == Mode::Infinite && !out.is_empty() {
                out[0] = 0x7f80;
            }
            Ok(())
        }

        fn release(&mut self) {
            self.releases += 1;
        }
    }

    /// Upstream: `lane_embedding_test.zig:126  test "embedding lane: stepped prompt batches return vectors with no generation and exactly one release"`.
    #[test]
    fn embedding_lane_step_completion_returns_vectors_with_exactly_one_release() {
        let job = EmbeddingJob::new(vec![2, 6], 2, 4);
        let output = Arc::clone(&job.output);
        let mut encoder = Encoder::new(Mode::Normal);
        let mut cancelled = || false;
        let done = complete_embedding(&mut encoder, &mut cancelled, &job);
        assert_eq!(
            done,
            Completion {
                terminal: Terminal::Length,
                failure: None,
                released: true
            }
        );
        assert!(done.trace_ok());
        assert_eq!(encoder.embeds, 1);
        assert_eq!(encoder.releases, 1);
        assert_eq!(*output.lock().unwrap(), vec![9.0, 2.0, 17.0, 4.0]);
    }

    /// Upstream: `lane_embedding_test.zig:171  test "embedding lane: failed or incomplete output ends failed and releases exactly once"`.
    #[test]
    fn embedding_lane_failed_or_incomplete_output_ends_failed_and_releases_once() {
        for mode in [Mode::Fail, Mode::Partial] {
            let job = EmbeddingJob::new(vec![2], 2, 2);
            let mut encoder = Encoder::new(mode);
            let mut cancelled = || false;
            let done = complete_embedding(&mut encoder, &mut cancelled, &job);
            assert_eq!(done.terminal, Terminal::Error);
            assert_eq!(encoder.embeds, 1);
            assert_eq!(encoder.releases, 1);
            assert!(!done.trace_ok());
            let expected = if mode == Mode::Fail {
                CompleteError::Backend("InjectedEmbeddingFailure".into())
            } else {
                CompleteError::NonFiniteEmbedding
            };
            assert_eq!(done.failure, Some(expected));
        }
    }

    /// Upstream: `lane_embedding_test.zig:194  test "embedding lane: cancellation during vector transfer waits for completion before release"`.
    #[test]
    fn embedding_lane_cancellation_before_and_during_transfer_releases_once() {
        // cancelled before the hook: the output keeps its sentinel and the hook never runs
        let job = EmbeddingJob::new(vec![2], 2, 2);
        let output = Arc::clone(&job.output);
        output.lock().unwrap().fill(7.0);
        let mut encoder = Encoder::new(Mode::Normal);
        let mut cancelled = || true;
        let done = complete_embedding(&mut encoder, &mut cancelled, &job);
        assert_eq!(done.terminal, Terminal::Cancelled);
        assert_eq!(done.failure, Some(CompleteError::Cancelled));
        assert_eq!(encoder.embeds, 0);
        assert_eq!(encoder.releases, 1);
        assert_eq!(*output.lock().unwrap(), vec![7.0, 7.0]);

        // cancelled during the hook: the hook still completes, then cancellation wins
        let job = EmbeddingJob::new(vec![2, 6], 2, 4);
        let mut encoder = Encoder::new(Mode::Normal);
        let mut calls = 0;
        let mut cancelled = || {
            calls += 1;
            calls > 1
        };
        let done = complete_embedding(&mut encoder, &mut cancelled, &job);
        assert_eq!(done.terminal, Terminal::Cancelled);
        assert_eq!(encoder.embeds, 1);
        assert_eq!(encoder.releases, 1);
        assert_eq!(*job.output.lock().unwrap(), vec![9.0, 2.0, 17.0, 4.0]);
    }

    /// Port-added: a backend that advertises no embedding or readout hook is
    /// a missing-backend refusal while still releasing once.
    #[test]
    fn embedding_and_readout_missing_hooks_refuse_with_one_release() {
        let job = EmbeddingJob::new(vec![2], 2, 2);
        let mut encoder = Encoder::new(Mode::NoEmbeddingHook);
        let mut cancelled = || false;
        let done = complete_embedding(&mut encoder, &mut cancelled, &job);
        assert_eq!(done.terminal, Terminal::Error);
        assert_eq!(done.failure, Some(CompleteError::NoEmbeddingBackend));
        assert_eq!(encoder.embeds, 0);
        assert_eq!(encoder.releases, 1);

        let job = spec_job(3);
        let mut reader = Encoder::new(Mode::NoReadoutHook);
        let done = complete_readout(&mut reader, &mut cancelled, &job);
        assert_eq!(done.terminal, Terminal::Error);
        assert_eq!(done.failure, Some(CompleteError::NoReadoutBackend));
        assert_eq!(reader.finishes, 0);
        assert_eq!(reader.releases, 1);
        assert_eq!(*job.logits.lock().unwrap(), vec![READOUT_UNWRITTEN; 3]);
        assert_eq!(
            CompleteError::NoEmbeddingBackend.name(),
            "NoEmbeddingBackend"
        );
        assert_eq!(CompleteError::NoReadoutBackend.name(), "NoReadoutBackend");
    }

    /// Upstream: `lane_readout_test.zig:158  test "readout lane: a filled prompt gives its logits with no first draw and exactly one release"`.
    #[test]
    fn readout_lane_filled_prompt_gives_logits_with_exactly_one_release() {
        let job = spec_job(3);
        let logits = Arc::clone(&job.logits);
        let mut reader = Encoder::new(Mode::Normal);
        let mut cancelled = || false;
        let done = complete_readout(&mut reader, &mut cancelled, &job);
        assert_eq!(
            done,
            Completion {
                terminal: Terminal::Length,
                failure: None,
                released: true
            }
        );
        assert!(done.trace_ok());
        assert_eq!(reader.finishes, 1);
        assert_eq!(reader.releases, 1);
        // option spans [2,4)=1+8=9, [4,5)=3, [6,8)=9+4=13 plus 100 * question
        assert_eq!(
            *logits.lock().unwrap(),
            vec![bf16(9.0), bf16(3.0), bf16(113.0)]
        );
    }

    /// Upstream: `lane_readout_test.zig:215  test "readout lane: a failing, non-finite or unwritten finish ends failed with one release"`.
    #[test]
    fn readout_lane_fail_infinite_or_unwritten_finish_ends_failed_with_one_release() {
        for (mode, expected) in [
            (
                Mode::Fail,
                CompleteError::Backend("InjectedReadoutFailure".into()),
            ),
            (Mode::Infinite, CompleteError::NonFiniteReadout),
            (Mode::PartialReadout, CompleteError::NonFiniteReadout),
        ] {
            let job = spec_job(3);
            let logits = Arc::clone(&job.logits);
            logits.lock().unwrap().fill(bf16(1.0)); // finite: only the host preset makes an unwritten logit fail
            let mut reader = Encoder::new(mode);
            let mut cancelled = || false;
            let done = complete_readout(&mut reader, &mut cancelled, &job);
            assert_eq!(done.terminal, Terminal::Error, "{mode:?}");
            assert_eq!(done.failure, Some(expected), "{mode:?}");
            assert_eq!(reader.finishes, 1);
            assert_eq!(reader.releases, 1);
            assert!(!done.trace_ok());
        }
    }

    /// Upstream: `lane_readout_test.zig:241  test "readout lane: a cancel inside the finish, between pieces or inside a piece ends cancelled with one release"` (finish half).
    #[test]
    fn readout_lane_cancel_before_and_inside_finish_ends_cancelled_with_one_release() {
        let job = spec_job(3);
        let logits = Arc::clone(&job.logits);
        logits.lock().unwrap().fill(bf16(1.0));
        let mut reader = Encoder::new(Mode::Normal);
        let mut cancelled = || true;
        let done = complete_readout(&mut reader, &mut cancelled, &job);
        assert_eq!(done.terminal, Terminal::Cancelled);
        assert_eq!(done.failure, Some(CompleteError::Cancelled));
        assert_eq!(reader.finishes, 0);
        assert_eq!(reader.releases, 1);
        assert_eq!(*logits.lock().unwrap(), vec![bf16(1.0); 3]);

        let job = spec_job(3);
        let mut reader = Encoder::new(Mode::Normal);
        let mut calls = 0;
        let mut cancelled = || {
            calls += 1;
            calls > 1
        };
        let done = complete_readout(&mut reader, &mut cancelled, &job);
        assert_eq!(done.terminal, Terminal::Cancelled);
        assert_eq!(reader.finishes, 1);
        assert_eq!(reader.releases, 1);
        assert!(!done.trace_ok());
        assert_eq!(
            *job.logits.lock().unwrap(),
            vec![bf16(9.0), bf16(3.0), bf16(113.0)]
        );
    }

    /// Upstream: `lane_readout_test.zig:323  test "readout lane: every spec rule refuses before admission"`.
    ///
    /// Labelled adaptation: the owned `ReadoutJob` cannot alias inputs, so
    /// the three pointer-alias cases use the existing `readout::Spec` walk
    /// instead; all semantic validation rules are mirrored here.
    #[test]
    fn readout_lane_every_spec_rule_refuses_before_admission() {
        fn base<'a>(
            logits: &'a mut [u16],
            qs: &'a [[u32; 2]],
            qt: &'a [u8],
            os: &'a [[u32; 2]],
            oq: &'a [u16],
        ) -> Spec<'a> {
            Spec {
                kind: Kind::JointSchema,
                question_spans: qs,
                question_types: qt,
                option_spans: os,
                option_question: oq,
                logits,
            }
        }
        let good = spec_job(3);
        let cap = readout_cap();
        assert_eq!(good.validate(cap, &PROMPT, 64), Ok(()));
        let qs = [[0u32, 2], [5, 6]];
        let qt = [1u8, 0];
        let os = [[2u32, 4], [4, 5], [6, 8]];
        let oq = [0u16, 0, 1];
        let mut logits = [0u16; 3];
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(cap, &PROMPT, 64),
            Ok(())
        );
        let no_kinds = ReadoutInfo { kinds: &[], ..cap };
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(no_kinds, &PROMPT, 64),
            Err(ReadoutError::UnsupportedReadoutKind)
        );
        let short_rows = ReadoutInfo { max_rows: 7, ..cap };
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(short_rows, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutPrompt)
        );
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(cap, &PROMPT, 7),
            Err(ReadoutError::InvalidReadoutPrompt)
        );
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(cap, &[], 64),
            Err(ReadoutError::InvalidReadoutPrompt)
        );
        let fewer_questions = ReadoutInfo {
            max_questions: 1,
            ..cap
        };
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(fewer_questions, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutQuestions)
        );
        assert_eq!(
            base(&mut logits, &qs, &[1u8], &os, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutQuestions)
        );
        assert_eq!(
            base(&mut logits, &[], &[], &os, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutQuestions)
        );
        let fewer_options = ReadoutInfo {
            max_options: 2,
            ..cap
        };
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &oq).validate(fewer_options, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutOptions)
        );
        assert_eq!(
            base(&mut logits, &qs, &qt, &os, &[0u16, 0]).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutOptions)
        );
        assert_eq!(
            base(&mut logits[0..2], &qs, &qt, &os, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutLogits)
        );
        let empty_span = [[0u32, 2], [6, 6]];
        assert_eq!(
            base(&mut logits, &empty_span, &qt, &os, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutSpan)
        );
        let past_span = [[2u32, 4], [4, 5], [6, 9]];
        assert_eq!(
            base(&mut logits, &qs, &qt, &past_span, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutSpan)
        );
        let backwards_span = [[2u32, 4], [5, 4], [6, 8]];
        assert_eq!(
            base(&mut logits, &qs, &qt, &backwards_span, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutSpan)
        );
        assert_eq!(
            base(&mut logits, &qs, &[1u8, 3], &os, &oq).validate(cap, &PROMPT, 64),
            Err(ReadoutError::UnknownReadoutType)
        );
        for bad_groups in [
            [0u16, 1, 0].as_slice(), // goes back
            &[0, 0, 2],              // names no question
            &[1, 1, 1],              // question 0 owns none
            &[0, 0, 0],              // question 1 owns none
        ] {
            assert_eq!(
                base(&mut logits, &qs, &qt, &os, bad_groups).validate(cap, &PROMPT, 64),
                Err(ReadoutError::InvalidReadoutGroups),
                "{bad_groups:?}"
            );
        }
        // the owned-job path agrees on a representative semantic refusal
        let mut bad_job = spec_job(3);
        bad_job.option_question = vec![0, 1, 0];
        assert_eq!(
            bad_job.validate(cap, &PROMPT, 64),
            Err(ReadoutError::InvalidReadoutGroups)
        );
    }

    /// Upstream: `lane_embedding_test.zig:265  test "embedding lane: invalid boundaries vocabulary and output aliases refuse before execution"` (validation half).
    #[test]
    fn embedding_lane_invalid_boundaries_and_vocabulary_refuse_before_execution() {
        let cap = EmbeddingInfo {
            dimensions: 2,
            vocabulary: 10,
            max_batch_tokens: 8,
            max_inputs: 2,
            ..EmbeddingInfo::default()
        };
        let job = EmbeddingJob::new(vec![1, 3], 2, 4);
        assert_eq!(job.validate(cap, &[1, 2, 3], 2), Ok(()));
        assert_eq!(
            EmbeddingJob::new(vec![1, 3], 2, 4).validate(cap, &[1, 2], 2),
            Err(EmbeddingError::InvalidEmbeddingBatch)
        );
        assert_eq!(
            EmbeddingJob::new(vec![1, 3], 2, 4).validate(cap, &[1, 10, 3], 2),
            Err(EmbeddingError::InvalidEmbeddingToken)
        );
        assert_eq!(
            EmbeddingJob::new(vec![1, 1], 2, 4).validate(cap, &[1, 2, 3], 2),
            Err(EmbeddingError::InvalidEmbeddingBatch)
        );
    }

    /// Upstream: request payloads are opaque `Feature` handles; the typed
    /// host payloads round-trip through `Feature::downcast_ref` and keep
    /// their shared output binding.
    #[test]
    fn host_payloads_round_trip_through_the_opaque_feature_handle() {
        let job = EmbeddingJob::new(vec![2, 6], 2, 4);
        let out = Arc::clone(&job.output);
        let feature = job.into_feature();
        let stored = feature
            .downcast_ref::<EmbeddingJob>()
            .expect("embedding payload");
        let mut encoder = Encoder::new(Mode::Normal);
        let mut cancelled = || false;
        let done = complete_embedding(&mut encoder, &mut cancelled, stored);
        assert_eq!(done.terminal, Terminal::Length);
        assert_eq!(*out.lock().unwrap(), vec![9.0, 2.0, 17.0, 4.0]);

        let spec = spec_job(3);
        let logits = Arc::clone(&spec.logits);
        let feature = spec.into_feature();
        let stored = feature
            .downcast_ref::<ReadoutJob>()
            .expect("readout payload");
        let mut reader = Encoder::new(Mode::Normal);
        let done = complete_readout(&mut reader, &mut cancelled, stored);
        assert_eq!(done.terminal, Terminal::Length);
        assert_eq!(
            &*logits.lock().unwrap(),
            &[bf16(9.0), bf16(3.0), bf16(113.0)]
        );
    }

    #[test]
    fn widen_and_finite_logit_match_bf16_bits() {
        assert_eq!(widen(0x3f80), 1.0);
        assert_eq!(widen(0x7fc0).to_bits(), 0x7fc0_0000);
        assert!(widen(0x7fc0).is_nan());
        assert!(!finite_logit(READOUT_UNWRITTEN));
        assert!(!finite_logit(0x7f80));
        assert!(!finite_logit(0xff80));
        assert!(finite_logit(0x0000));
        assert!(finite_logit(0x7f7f));
    }
}
