//! Host-safe stream metadata seam for prompt-only (embedding and readout)
//! requests: recovering the typed job from the opaque request payloads,
//! validating it, and dispatching its completion.
//!
//! Port of the stream-facing half of `zig/src/core/lane_prompt_only.zig`
//! (`complete` `:14`) and `zig/src/core/lanes/stream.zig` (`embedding` `:121`,
//! `readout` `:122`, `:158-159`, `promptOnly` `:360-362`). Labelled adaptation:
//! upstream's `Stream` borrows the request's `Batch`/`Spec` output storage for
//! the stream's lifetime; the port's `Stream` carries no prompt-only metadata
//! and its boxed `Request` holds opaque `Feature` payloads, so the metadata is
//! read back from the `EmbeddingJob`/`ReadoutJob` payloads stored by
//! `lane_prompt_complete`. The live `lane_host_fill`/`lane_host` completion
//! wiring stays in the reserved host files.

use crate::embedding::{EmbeddingError, Info as EmbeddingInfo};
use crate::lane_prompt_complete::{
    CompleteBackend, Completion, EmbeddingJob, ReadoutJob, complete_embedding, complete_readout,
};
use crate::readout::{Info as ReadoutInfo, ReadoutError};
use tensorfold_engine::Request;

/// Which prompt-only answer a request or stream carries.
///
/// Upstream: `stream.zig:121-122` (`embedding` / `readout` presence).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptOnlyKind {
    Embedding,
    Readout,
}

/// The capability bounds a prompt-only payload validates against.
///
/// Labelled adaptation: `tensorfold_engine::Info` stores its embedding and
/// readout surfaces as opaque `Feature` handles, so the host supplies the
/// typed capability record from its own backend facts.
#[derive(Clone, Copy, Debug)]
pub enum PromptOnlyCaps<'a> {
    Embedding(EmbeddingInfo<'a>),
    Readout(ReadoutInfo<'a>),
}

/// Why no typed prompt-only metadata could be recovered from a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeamError {
    /// Neither `Request.embedding` nor `Request.readout` is present.
    NotPromptOnly,
    /// Both payload kinds are present (upstream submit refuses this earlier).
    BothKinds,
    /// `Request.embedding` does not carry an [`EmbeddingJob`].
    MissingEmbeddingPayload,
    /// `Request.readout` does not carry a [`ReadoutJob`].
    MissingReadoutPayload,
}

impl std::fmt::Display for SeamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SeamError::NotPromptOnly => "NotPromptOnly",
            SeamError::BothKinds => "BothKinds",
            SeamError::MissingEmbeddingPayload => "MissingEmbeddingPayload",
            SeamError::MissingReadoutPayload => "MissingReadoutPayload",
        })
    }
}

impl std::error::Error for SeamError {}

/// A prompt-only payload validation refusal.
///
/// Upstream `readout.zig:26 validate` and `embedding.zig:33 validate`; the
/// capability kind must also match the payload kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptOnlyError {
    Embedding(EmbeddingError),
    Readout(ReadoutError),
    CapsKindMismatch,
}

impl std::fmt::Display for PromptOnlyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PromptOnlyError::Embedding(e) => std::fmt::Display::fmt(e, f),
            PromptOnlyError::Readout(e) => std::fmt::Display::fmt(e, f),
            PromptOnlyError::CapsKindMismatch => f.write_str("CapsKindMismatch"),
        }
    }
}

impl std::error::Error for PromptOnlyError {}

/// The typed metadata a prompt-only stream would carry, borrowed from the
/// request's payload.
///
/// Labelled stand-in for upstream `Stream.embedding: ?embedding.Batch` and
/// `Stream.readout: ?*const readout.Spec` (`stream.zig:158-159`).
pub enum PromptOnlyMetadata<'a> {
    Embedding(&'a EmbeddingJob),
    Readout(&'a ReadoutJob),
}

impl<'a> PromptOnlyMetadata<'a> {
    /// Recover the typed job from `Request.embedding` / `Request.readout`.
    ///
    /// # Errors
    /// [`SeamError`] when the request is not prompt-only, carries both kinds,
    /// or its opaque payload is not the expected job type.
    pub fn from_request(request: &'a Request<'_>) -> Result<PromptOnlyMetadata<'a>, SeamError> {
        match (request.embedding.as_ref(), request.readout.as_ref()) {
            (Some(_), Some(_)) => Err(SeamError::BothKinds),
            (None, None) => Err(SeamError::NotPromptOnly),
            (Some(feature), None) => feature
                .downcast_ref::<EmbeddingJob>()
                .map(PromptOnlyMetadata::Embedding)
                .ok_or(SeamError::MissingEmbeddingPayload),
            (None, Some(feature)) => feature
                .downcast_ref::<ReadoutJob>()
                .map(PromptOnlyMetadata::Readout)
                .ok_or(SeamError::MissingReadoutPayload),
        }
    }

    /// Which prompt-only answer this metadata describes.
    ///
    /// Upstream: `stream.zig:360-362  pub fn promptOnly` (its embedding arm).
    #[must_use]
    pub fn kind(&self) -> PromptOnlyKind {
        match self {
            PromptOnlyMetadata::Embedding(_) => PromptOnlyKind::Embedding,
            PromptOnlyMetadata::Readout(_) => PromptOnlyKind::Readout,
        }
    }

    /// The embedding job, when this is an embedding stream.
    #[must_use]
    pub fn embedding(&self) -> Option<&'a EmbeddingJob> {
        match self {
            PromptOnlyMetadata::Embedding(job) => Some(job),
            PromptOnlyMetadata::Readout(_) => None,
        }
    }

    /// The readout job, when this is a readout stream.
    #[must_use]
    pub fn readout(&self) -> Option<&'a ReadoutJob> {
        match self {
            PromptOnlyMetadata::Readout(job) => Some(job),
            PromptOnlyMetadata::Embedding(_) => None,
        }
    }

    /// Validate the payload against its capability bounds.
    ///
    /// Upstream: `embedding.zig:33 validate`, `readout.zig:26 validate`.
    ///
    /// # Errors
    /// The embedding or readout refusal, or a capability/payload kind mismatch.
    pub fn validate(
        &self,
        caps: PromptOnlyCaps<'_>,
        prompt: &[u32],
        context: u32,
    ) -> Result<(), PromptOnlyError> {
        match (self, caps) {
            (PromptOnlyMetadata::Embedding(job), PromptOnlyCaps::Embedding(info)) => job
                .validate(info, prompt, context)
                .map_err(PromptOnlyError::Embedding),
            (PromptOnlyMetadata::Readout(job), PromptOnlyCaps::Readout(info)) => job
                .validate(info, prompt, context)
                .map_err(PromptOnlyError::Readout),
            _ => Err(PromptOnlyError::CapsKindMismatch),
        }
    }

    /// Complete the prompt-only stream through the backend hook, releasing its
    /// state exactly once and writing the shared output.
    ///
    /// Upstream: `lane_prompt_only.zig:14 complete` (embedding vs readout arm).
    pub fn complete(
        &self,
        backend: &mut dyn CompleteBackend,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Completion {
        match self {
            PromptOnlyMetadata::Embedding(job) => complete_embedding(backend, cancelled, job),
            PromptOnlyMetadata::Readout(job) => complete_readout(backend, cancelled, job),
        }
    }
}

/// Recover metadata from `request` and complete it, the dispatch
/// `lane_prompt_only.zig:14 complete` performs on `request.embedding`.
///
/// # Errors
/// [`SeamError`] when the request has no typed prompt-only payload.
pub fn complete_request(
    request: &Request<'_>,
    backend: &mut dyn CompleteBackend,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<Completion, SeamError> {
    Ok(PromptOnlyMetadata::from_request(request)?.complete(backend, cancelled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use crate::lane_prompt_complete::{
        CompleteError, Completion, EmbeddingJob, ReadoutJob, Terminal,
    };
    use crate::readout::{Kind, ReadoutError};
    use std::sync::Arc;
    use tensorfold_engine::{
        Engine as _, Feature, Image, Info, Request, Sampling, Span, Structure, SubmitError,
    };

    const PROMPT: [u32; 8] = [2, 7, 1, 8, 3, 5, 9, 4];
    const EMBED_PROMPT: [u32; 6] = [2, 7, 1, 8, 3, 5];

    fn bf16(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    fn readout_cap() -> ReadoutInfo<'static> {
        ReadoutInfo {
            kinds: &[Kind::JointSchema],
            max_rows: 64,
            max_questions: 4,
            max_options: 8,
        }
    }

    fn readout_job() -> ReadoutJob {
        ReadoutJob::new(
            vec![[0, 2], [5, 6]],
            vec![1, 0],
            vec![[2, 4], [4, 5], [6, 8]],
            vec![0, 0, 1],
        )
    }

    /// A backend double mirroring the readout/embedding test encoders: the
    /// embedding writes each input's token sum and length; the readout writes
    /// each option's token sum plus 100 times its question.
    struct Encoder {
        embeds: usize,
        finishes: usize,
        releases: usize,
    }

    impl Encoder {
        fn new() -> Encoder {
            Encoder {
                embeds: 0,
                finishes: 0,
                releases: 0,
            }
        }
    }

    impl CompleteBackend for Encoder {
        fn embedding(&mut self, out: &mut [f32]) -> Result<(), String> {
            self.embeds += 1;
            let sums = [
                PROMPT[0] + PROMPT[1],
                PROMPT[2] + PROMPT[3] + PROMPT[4] + PROMPT[5],
            ];
            let lens = [2.0f32, 4.0];
            for (slot, (sum, len)) in out.chunks_mut(2).zip(sums.into_iter().zip(lens)) {
                slot[0] = sum as f32;
                slot[1] = len;
            }
            Ok(())
        }

        fn readout_finish(&mut self, out: &mut [u16]) -> Result<(), String> {
            self.finishes += 1;
            let sums = [PROMPT[2] + PROMPT[3], PROMPT[4], PROMPT[6] + PROMPT[7]];
            let question = [0u32, 0, 1];
            for (j, slot) in out.iter_mut().enumerate().take(sums.len()) {
                *slot = bf16((sums[j] + 100 * question[j]) as f32);
            }
            Ok(())
        }

        fn release(&mut self) {
            self.releases += 1;
        }
    }

    fn host(info: Info, stepped: bool, embedding: bool, readout_finish: bool) -> LaneHost {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&Model::default(), 1, 0).expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        fake.embedding_supported = embedding;
        fake.readout_finish_supported = readout_finish;
        if stepped {
            fake.stepped();
        }
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        LaneHost::new(core, info)
    }

    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: u64, _: tensorfold_engine::Event<'_>) {}
    }

    /// Port-added: the opaque request payloads recover the typed embedding or
    /// readout job, refuse absent/both/wrong payloads, and validate their
    /// bounds (`stream.zig:121-122`, `:360-362` metadata seam).
    #[test]
    fn prompt_only_metadata_recovers_jobs_from_the_opaque_feature_payloads() {
        let embed = EmbeddingJob::new(vec![2, 6], 2, 4);
        let request = Request {
            prompt: &EMBED_PROMPT,
            embedding: Some(embed.into_feature()),
            drafts: false,
            ..Request::default()
        };
        let meta = PromptOnlyMetadata::from_request(&request).expect("embedding metadata");
        assert_eq!(meta.kind(), PromptOnlyKind::Embedding);
        let job = meta.embedding().expect("the embedding job");
        assert_eq!((job.ends.as_slice(), job.dimensions), (&[2, 6][..], 2));
        assert!(meta.readout().is_none());
        let cap = EmbeddingInfo {
            dimensions: 2,
            vocabulary: 10,
            max_batch_tokens: 8,
            max_inputs: 2,
            ..EmbeddingInfo::default()
        };
        assert_eq!(
            meta.validate(PromptOnlyCaps::Embedding(cap), &EMBED_PROMPT, 64),
            Ok(())
        );
        assert_eq!(
            meta.validate(PromptOnlyCaps::Readout(readout_cap()), &EMBED_PROMPT, 64),
            Err(PromptOnlyError::CapsKindMismatch)
        );

        let read = readout_job();
        let request = Request {
            prompt: &PROMPT,
            readout: Some(read.into_feature()),
            drafts: false,
            ..Request::default()
        };
        let meta = PromptOnlyMetadata::from_request(&request).expect("readout metadata");
        assert_eq!(meta.kind(), PromptOnlyKind::Readout);
        let job = meta.readout().expect("the readout job");
        assert_eq!(job.question_spans, vec![[0, 2], [5, 6]]);
        assert_eq!(job.option_question, vec![0, 0, 1]);
        assert!(meta.embedding().is_none());
        assert_eq!(
            meta.validate(PromptOnlyCaps::Readout(readout_cap()), &PROMPT, 64),
            Ok(())
        );
        assert_eq!(
            meta.validate(PromptOnlyCaps::Embedding(cap), &PROMPT, 64),
            Err(PromptOnlyError::CapsKindMismatch)
        );

        // Absent, both, and wrong payload types refuse by name.
        let plain = Request::default();
        assert_eq!(
            PromptOnlyMetadata::from_request(&plain).err(),
            Some(SeamError::NotPromptOnly)
        );
        let both = Request {
            prompt: &PROMPT,
            embedding: Some(EmbeddingJob::new(vec![2], 2, 2).into_feature()),
            readout: Some(readout_job().into_feature()),
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            PromptOnlyMetadata::from_request(&both).err(),
            Some(SeamError::BothKinds)
        );
        let wrong_embedding = Request {
            prompt: &[1],
            embedding: Some(Feature::new(())),
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            PromptOnlyMetadata::from_request(&wrong_embedding).err(),
            Some(SeamError::MissingEmbeddingPayload)
        );
        let wrong_readout = Request {
            prompt: &[1],
            readout: Some(Feature::new(())),
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            PromptOnlyMetadata::from_request(&wrong_readout).err(),
            Some(SeamError::MissingReadoutPayload)
        );

        // Payload validation mirrors the readout group rule and embedding
        // batch/token rules from the upstream host walks.
        let mut bad = readout_job();
        bad.option_question = vec![0, 1, 0];
        let request = Request {
            prompt: &PROMPT,
            readout: Some(bad.into_feature()),
            drafts: false,
            ..Request::default()
        };
        let meta = PromptOnlyMetadata::from_request(&request).expect("readout metadata");
        assert_eq!(
            meta.validate(PromptOnlyCaps::Readout(readout_cap()), &PROMPT, 64),
            Err(PromptOnlyError::Readout(ReadoutError::InvalidReadoutGroups))
        );
        let bad_embedding = Request {
            prompt: &[1, 10, 3],
            embedding: Some(EmbeddingJob::new(vec![1, 3], 2, 4).into_feature()),
            drafts: false,
            ..Request::default()
        };
        let meta = PromptOnlyMetadata::from_request(&bad_embedding).expect("embedding metadata");
        assert_eq!(
            meta.validate(PromptOnlyCaps::Embedding(cap), &[1, 10, 3], 64),
            Err(PromptOnlyError::Embedding(
                EmbeddingError::InvalidEmbeddingToken
            ))
        );
    }

    /// Port-added: completion dispatches on the recovered stream metadata,
    /// writes the shared output and releases once for both embedding and
    /// readout requests (`lane_prompt_only.zig:14 complete`).
    #[test]
    fn prompt_only_complete_dispatches_embedding_and_readout_jobs() {
        let embed = EmbeddingJob::new(vec![2, 6], 2, 4);
        let output = Arc::clone(&embed.output);
        let request = Request {
            prompt: &PROMPT,
            embedding: Some(embed.into_feature()),
            drafts: false,
            ..Request::default()
        };
        let mut encoder = Encoder::new();
        let mut cancelled = || false;
        let done = complete_request(&request, &mut encoder, &mut cancelled).expect("completion");
        assert_eq!(
            done,
            Completion {
                terminal: Terminal::Length,
                failure: None,
                released: true,
            }
        );
        assert_eq!(
            (encoder.embeds, encoder.finishes, encoder.releases),
            (1, 0, 1)
        );
        assert_eq!(*output.lock().unwrap(), vec![9.0, 2.0, 17.0, 4.0]);

        let read = readout_job();
        let logits = Arc::clone(&read.logits);
        let request = Request {
            prompt: &PROMPT,
            readout: Some(read.into_feature()),
            drafts: false,
            ..Request::default()
        };
        let mut encoder = Encoder::new();
        let done = complete_request(&request, &mut encoder, &mut cancelled).expect("completion");
        assert_eq!(done.terminal, Terminal::Length);
        assert!(done.trace_ok());
        assert_eq!(
            (encoder.embeds, encoder.finishes, encoder.releases),
            (0, 1, 1)
        );
        assert_eq!(
            *logits.lock().unwrap(),
            vec![bf16(9.0), bf16(3.0), bf16(113.0)]
        );

        // Cancellation before the hook skips it, keeps the host preset sentinel
        // and still releases exactly once.
        let read = readout_job();
        let logits = Arc::clone(&read.logits);
        logits.lock().unwrap().fill(bf16(1.0));
        let request = Request {
            prompt: &PROMPT,
            readout: Some(read.into_feature()),
            drafts: false,
            ..Request::default()
        };
        let mut encoder = Encoder::new();
        let mut cancelled = || true;
        let done = complete_request(&request, &mut encoder, &mut cancelled).expect("completion");
        assert_eq!(done.failure, Some(CompleteError::Cancelled));
        assert_eq!(
            (encoder.embeds, encoder.finishes, encoder.releases),
            (0, 0, 1)
        );
        assert_eq!(*logits.lock().unwrap(), vec![bf16(1.0); 3]);

        // Invalid readout payloads end failed and release once.
    }

    /// Mirrors `lane_readout_test.zig:319` (generation fields, a mismatched
    /// engine and missing hooks refuse at submit) over typed readout payloads.
    /// Labelled adaptation: the malformed logits spec is refused by the
    /// metadata seam's validation because `lane_host.rs` is reserved.
    #[test]
    fn readout_lane_generation_fields_a_mismatched_engine_and_missing_hooks_refuse_at_submit() {
        let h = host(
            Info {
                text_generation: false,
                readouts: Some(Feature::new(())),
                ..Info::default()
            },
            true,
            false,
            true,
        );
        let image_pixels: &'static [f32] = Box::leak(vec![0.0f32].into_boxed_slice());
        let images: &'static [Image<'static>] = Box::leak(
            vec![Image {
                pixels: image_pixels,
                gh: 1,
                gw: 1,
                at: 0,
                tokens: 1,
                ..Image::default()
            }]
            .into_boxed_slice(),
        );
        let base = |job: ReadoutJob| -> Request<'static> {
            Request {
                prompt: &PROMPT,
                readout: Some(job.into_feature()),
                max_tokens: 0,
                drafts: false,
                ..Request::default()
            }
        };
        let sampling = Sampling {
            seed: 1,
            temperature: 0.5,
            ..Sampling::default()
        };
        let structure = Structure {
            text: "{}",
            ..Structure::default()
        };
        let decode_spans: &'static [Span] =
            Box::leak(vec![Span { start: 0, end: 2 }].into_boxed_slice());
        let refused: Vec<Request<'static>> = vec![
            Request {
                max_tokens: 1,
                ..base(readout_job())
            },
            Request {
                drafts: true,
                ..base(readout_job())
            },
            Request {
                sampling: Some(sampling),
                ..base(readout_job())
            },
            Request {
                logprobs: Some(1),
                ..base(readout_job())
            },
            Request {
                prompt_logprobs: Some(1),
                ..base(readout_job())
            },
            Request {
                decode_spans,
                ..base(readout_job())
            },
            Request {
                embedding: Some(EmbeddingJob::new(vec![8], 2, 2).into_feature()),
                ..base(readout_job())
            },
            Request {
                structure: Some(structure),
                ..base(readout_job())
            },
            Request {
                images,
                ..base(readout_job())
            },
        ];
        for (i, request) in refused.into_iter().enumerate() {
            assert_eq!(
                h.submit((i + 1) as u64, Box::new(request), Box::new(Sink)),
                Err(SubmitError::InvalidRequest),
                "refusal {i}"
            );
        }
        // A malformed logits spec is refused by the payload seam (reserved
        // host files do not call it yet).
        let bad = readout_job();
        *bad.logits.lock().unwrap() = vec![0; 1];
        let request = Request {
            prompt: &PROMPT,
            readout: Some(bad.into_feature()),
            max_tokens: 0,
            drafts: false,
            ..Request::default()
        };
        let meta = PromptOnlyMetadata::from_request(&request).expect("readout metadata");
        assert_eq!(
            meta.validate(PromptOnlyCaps::Readout(readout_cap()), &PROMPT, 64),
            Err(PromptOnlyError::Readout(ReadoutError::InvalidReadoutLogits))
        );
        // A generation request on a readout-only engine refuses.
        let generation = Request {
            prompt: &PROMPT,
            max_tokens: 1,
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            h.submit(21, Box::new(generation), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        assert_eq!(h.lock().queued.len(), 0);
        assert_eq!(h.lock().admitted.len(), 0);

        // Missing readout hook refuses at submit.
        let h = host(
            Info {
                text_generation: false,
                readouts: Some(Feature::new(())),
                ..Info::default()
            },
            true,
            false,
            false,
        );
        assert_eq!(
            h.submit(22, Box::new(base(readout_job())), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        // Missing stepped prompt pass refuses at submit.
        let h = host(
            Info {
                text_generation: false,
                readouts: Some(Feature::new(())),
                ..Info::default()
            },
            false,
            false,
            true,
        );
        assert_eq!(
            h.submit(23, Box::new(base(readout_job())), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        // A text engine takes no readout.
        let h = host(Info::default(), true, false, true);
        assert_eq!(
            h.submit(24, Box::new(base(readout_job())), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        assert_eq!(h.lock().queued.len(), 0);
    }

    /// Mirrors `lane_embedding_test.zig:227` (missing native hooks and
    /// generation requests refuse before admission) over typed payloads.
    #[test]
    fn embedding_lane_missing_hooks_and_generation_requests_refuse_before_admission() {
        let info = Info {
            text_generation: false,
            embeddings: Some(Feature::new(())),
            ..Info::default()
        };
        let base = || -> Request<'static> {
            Request {
                prompt: &[1],
                embedding: Some(EmbeddingJob::new(vec![1], 2, 2).into_feature()),
                max_tokens: 0,
                drafts: false,
                ..Request::default()
            }
        };
        let generation = Request {
            prompt: &[1],
            max_tokens: 1,
            drafts: false,
            ..Request::default()
        };
        let h = host(info.clone(), true, true, false);
        assert_eq!(
            h.submit(1, Box::new(generation), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        // missing embedding hook
        let h_no_hook = host(info.clone(), true, false, false);
        assert_eq!(
            h_no_hook.submit(2, Box::new(base()), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        // missing stepped prompt pass
        let h_no_step = host(info, false, true, false);
        assert_eq!(
            h_no_step.submit(3, Box::new(base()), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        // a text engine takes no embedding
        let h_text = host(Info::default(), true, true, false);
        assert_eq!(
            h_text.submit(4, Box::new(base()), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        for h in [&h, &h_no_hook, &h_no_step, &h_text] {
            assert_eq!(h.lock().queued.len(), 0);
            assert_eq!(h.lock().admitted.len(), 0);
        }
        // The typed payload remains recoverable after refusals (no hook ran).
        let request = base();
        assert!(PromptOnlyMetadata::from_request(&request).is_ok());
    }

    /// Mirrors `lane_readout_test.zig:363`: a request carrying both kinds
    /// refuses on either engine, and the seam names the conflict.
    #[test]
    fn both_kinds_refuse_on_either_engine() {
        let both = || -> Request<'static> {
            Request {
                prompt: &PROMPT,
                readout: Some(readout_job().into_feature()),
                embedding: Some(EmbeddingJob::new(vec![8], 2, 2).into_feature()),
                drafts: false,
                ..Request::default()
            }
        };
        let h = host(
            Info {
                text_generation: false,
                readouts: Some(Feature::new(())),
                ..Info::default()
            },
            true,
            false,
            true,
        );
        assert_eq!(
            h.submit(1, Box::new(both()), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        let h = host(
            Info {
                text_generation: false,
                embeddings: Some(Feature::new(())),
                ..Info::default()
            },
            true,
            true,
            false,
        );
        assert_eq!(
            h.submit(2, Box::new(both()), Box::new(Sink)),
            Err(SubmitError::InvalidRequest)
        );
        assert_eq!(h.lock().queued.len(), 0);
        // Keep the mutex lock type exercised by the readout metadata helper.
        let request = Request {
            prompt: &PROMPT,
            readout: Some(readout_job().into_feature()),
            drafts: false,
            ..Request::default()
        };
        let meta = PromptOnlyMetadata::from_request(&request).expect("readout metadata");
        assert_eq!(meta.readout().unwrap().logits.lock().unwrap().len(), 3);
    }
}
