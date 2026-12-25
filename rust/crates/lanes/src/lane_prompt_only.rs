//! Prompt-only jobs (an embedding or a readout): what a lane host refuses
//! before queueing.
//!
//! Port of `zig/src/core/lane_prompt_only.zig`'s `refuses`. The `complete` half
//! (the backend hook writing the request's answer, the stream's reason and
//! release) waits on the typed prompt-only request payloads: this port's
//! `Request.embedding` and `Request.readout` are opaque `engine::Feature`
//! handles with no `Batch`/`Spec` output slice or logit storage to write, and
//! `Stream` carries no embedding/readout metadata. `lane_readouts.zig` and
//! `lane_embeddings.zig` are reported skipped for that same reason.

use tensorfold_engine::Request;

use crate::lane_host::LaneHost;

/// A request this host cannot serve: its kind against the engine's, or a
/// prompt-only kind without its hooks.
///
/// Upstream: `lane_prompt_only.zig:6  pub fn refuses`.
pub(crate) fn refuses(h: &LaneHost, request: &Request<'_>) -> bool {
    if request.embedding.is_some() != h.info.embeddings.is_some() {
        return true;
    }
    if request.readout.is_some() != h.info.readouts.is_some() {
        return true;
    }
    if !request.prompt_only() {
        return false;
    }
    let core = h.core.lock().unwrap_or_else(|e| e.into_inner());
    let v = &core.backend;
    // A family round planner has no completion for it; the port has no rounds
    // seam, and a backend without a stepped prompt pass has none either.
    if !v.has_fill_step() {
        return true;
    }
    if request.embedding.is_some() {
        !v.has_embedding()
    } else {
        !v.has_readout_finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use tensorfold_engine::{Feature, Info};

    fn host(
        info: Info,
        stepped: bool,
        embedding: bool,
        readout_finish: bool,
    ) -> LaneHost {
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

    /// Port-added walk of `lane_prompt_only.zig:6 refuses`: the engine's
    /// advertised kind must match the request's, and a prompt-only request
    /// needs the stepped prompt pass and its own answer hook.
    #[test]
    fn prompt_only_refusals_match_the_engines_kind_and_hooks() {
        let req = |embedding: bool, readout: bool| Request {
            prompt: &[1, 2],
            embedding: embedding.then(|| Feature::new(())),
            readout: readout.then(|| Feature::new(())),
            ..Request::default()
        };
        let plain_info = Info::default();
        let embed_info = Info {
            embeddings: Some(Feature::new(())),
            ..Info::default()
        };
        let readout_info = Info {
            readouts: Some(Feature::new(())),
            ..Info::default()
        };
        // a plain request needs neither kind advertised
        assert!(!refuses(&host(plain_info.clone(), false, false, false), &req(false, false)));
        assert!(refuses(&host(embed_info.clone(), false, false, false), &req(false, false)));
        assert!(refuses(&host(readout_info.clone(), false, false, false), &req(false, false)));
        // missing hook or stepped prompt pass refuses
        assert!(refuses(&host(embed_info.clone(), true, false, false), &req(true, false)));
        assert!(refuses(&host(embed_info.clone(), false, true, false), &req(true, false)));
        assert!(!refuses(&host(embed_info.clone(), true, true, false), &req(true, false)));
        assert!(refuses(&host(readout_info.clone(), true, false, false), &req(false, true)));
        assert!(refuses(&host(readout_info.clone(), false, false, true), &req(false, true)));
        assert!(!refuses(&host(readout_info, true, false, true), &req(false, true)));
        // a mismatched kind refuses before hooks
        assert!(refuses(&host(embed_info, true, true, false), &req(false, true)));
    }

    /// Port-added walk of `lane_host.zig:211` / `engine_api.zig:355`: submit
    /// refuses a mismatched prompt-only request and a request carrying both
    /// kinds before admission.
    #[test]
    fn submit_refuses_prompt_only_mismatches_and_a_both_kinds_request() {
        use tensorfold_engine::Engine as _;
        struct Sink;
        impl tensorfold_engine::EventSink for Sink {
            fn event(&mut self, _: u64, _: tensorfold_engine::Event<'_>) {}
        }
        let h = host(Info::default(), true, true, true);
        let embedding = Request {
            prompt: &[1, 2],
            embedding: Some(Feature::new(())),
            max_tokens: 0,
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            h.submit(1, Box::new(embedding), Box::new(Sink)),
            Err(tensorfold_engine::SubmitError::InvalidRequest)
        );
        let both_info = Info {
            embeddings: Some(Feature::new(())),
            readouts: Some(Feature::new(())),
            ..Info::default()
        };
        let h = host(both_info, true, true, true);
        let both = Request {
            prompt: &[1, 2],
            embedding: Some(Feature::new(())),
            readout: Some(Feature::new(())),
            max_tokens: 0,
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            h.submit(2, Box::new(both), Box::new(Sink)),
            Err(tensorfold_engine::SubmitError::InvalidRequest)
        );
        assert!(h.lock().queued.is_empty());
    }
}
