//! Explicit read-only graph audit options (upstream `slide_audit.zig:12
//! Options` / `:15 options`), split from the server-driven run.
//!
//! Port of `zig/src/server/slide_audit.zig` (92 lines) for option parsing
//! and its test; `run`/`serve` ride the engine's `audit` learn request in
//! the route tranche.

use crate::slide_audit_report::{DEFAULT_THRESHOLD, Error as ReportError};
#[cfg(target_os = "macos")]
use axum::response::IntoResponse;

/// Upstream `slide_audit.zig:12 Options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub threshold: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            threshold: DEFAULT_THRESHOLD,
        }
    }
}

/// Upstream `error.BadAuditOptions`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditError {
    BadAuditOptions,
    BadAudit,
    AuditTooLarge,
    AuditUnsupported,
    AuditUnavailable,
    AuditNonfinite,
    BadGraph,
    AuditPromptTooLong,
    AuditMissingNeuron,
    AuditUnresolved,
    Refused(String),
}

impl AuditError {
    pub fn name(&self) -> &'static str {
        match self {
            AuditError::BadAuditOptions => "BadAuditOptions",
            AuditError::BadAudit => "BadAudit",
            AuditError::AuditTooLarge => "AuditTooLarge",
            AuditError::AuditUnsupported => "AuditUnsupported",
            AuditError::AuditUnavailable => "AuditUnavailable",
            AuditError::AuditNonfinite => "AuditNonfinite",
            AuditError::BadGraph => "BadGraph",
            AuditError::AuditPromptTooLong => "AuditPromptTooLong",
            AuditError::AuditMissingNeuron => "AuditMissingNeuron",
            AuditError::AuditUnresolved => "AuditUnresolved",
            AuditError::Refused(_) => "Refused",
        }
    }
}

impl From<ReportError> for AuditError {
    fn from(e: ReportError) -> AuditError {
        match e {
            ReportError::BadAudit => AuditError::BadAudit,
            ReportError::AuditNonfinite => AuditError::AuditNonfinite,
        }
    }
}

/// Only `audit=1` requests work; malformed values and duplicate audit
/// options are refused (upstream `slide_audit.zig:15 options`).
pub fn options(path: &str) -> Result<Option<Options>, AuditError> {
    let Some(q) = path.find('?') else {
        return Ok(None);
    };
    let mut audit = false;
    let mut out = Options::default();
    let mut threshold = false;
    for part in path[q + 1..].split('&') {
        if let Some(_rest) = part.strip_prefix("audit=") {
            if audit || part != "audit=1" {
                return Err(AuditError::BadAuditOptions);
            }
            audit = true;
        } else if let Some(rest) = part.strip_prefix("threshold=") {
            if threshold {
                return Err(AuditError::BadAuditOptions);
            }
            threshold = true;
            let Ok(v) = rest.parse::<f64>() else {
                return Err(AuditError::BadAuditOptions);
            };
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(AuditError::BadAuditOptions);
            }
            out.threshold = v;
        }
    }
    if threshold && !audit {
        return Err(AuditError::BadAuditOptions);
    }
    Ok(if audit { Some(out) } else { None })
}


// ---------------------------------------------------------------------------
// Read-only graph audit (upstream slide_audit.zig:28 run / :25 serve). The
// teacher lock serializes it beside lessons; the engine learn call carries
// the audit request (servers with an engine whose learner supports audits).
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
pub fn run(
    state: &crate::state::AppState,
    opts: Options,
) -> Result<String, AuditError> {
    use crate::slide_audit_probes as planning;
    use crate::slide_audit_report as report;
    let _teacher = state.teacher.lock().unwrap();
    // Probe support before touching the graph, rendering a prompt or
    // creating the trainer.
    let (probe_outcome, _) = crate::slide::run_audit(state, true, &[], &[], &mut []);
    if !matches!(probe_outcome, crate::slide::Outcome::None) {
        return Err(AuditError::AuditUnsupported);
    }
    let dir = crate::slide::folder(state);
    let (document, facts) = state.slide.audit_view_at(dir.as_deref());
    let plan = planning::plan(&facts).map_err(|_| AuditError::AuditTooLarge)?;
    let mut ns: Vec<tensorfold_engine::learn::Neuron> = Vec::new();
    for f in &plan.facts {
        ns.extend(f.source.neurons.iter().copied());
    }
    if ns.len() > 1024 {
        return Err(AuditError::AuditTooLarge);
    }
    let mut probe_ids: Vec<Vec<u32>> = Vec::with_capacity(plan.probes.len());
    for p in &plan.probes {
        let ex = crate::slide_ask::prompt_only(state, None, &p.text)
            .map_err(|_| AuditError::AuditUnavailable)?;
        probe_ids.push(ex.ids);
    }
    let mut peaks = vec![
        tensorfold_engine::pocket_audit::Peak::default();
        ns.len() * probe_ids.len()
    ];
    if !ns.is_empty() {
        let (outcome, completed) =
            crate::slide::run_audit(state, false, &ns, &probe_ids, &mut peaks);
        match outcome {
            crate::slide::Outcome::None => {}
            crate::slide::Outcome::Failed(message) => return Err(error_for(&message)),
            _ => return Err(AuditError::AuditUnavailable),
        }
        if !completed {
            return Err(AuditError::AuditUnavailable);
        }
    }
    let mut root: serde_json::Value =
        serde_json::from_str(&document).map_err(|_| AuditError::BadGraph)?;
    let audit = report::value(&plan, &ns, &peaks, opts.threshold)?;
    if let Some(o) = root.as_object_mut() {
        o.insert("audit".to_string(), audit);
    } else {
        return Err(AuditError::BadGraph);
    }
    serde_json::to_string(&root).map_err(|_| AuditError::BadGraph)
}

fn error_for(message: &str) -> AuditError {
    for (name, e) in [
        ("AuditPromptTooLong", AuditError::AuditPromptTooLong),
        ("AuditMissingNeuron", AuditError::AuditMissingNeuron),
        ("AuditNonfinite", AuditError::AuditNonfinite),
        ("AuditUnresolved", AuditError::AuditUnresolved),
    ] {
        if message == name {
            return e;
        }
    }
    AuditError::AuditUnavailable
}

impl AuditError {
    /// The error name as the refusal body prints it (upstream
    /// `@errorName`).
    pub fn message(&self) -> String {
        match self {
            AuditError::Refused(m) => m.clone(),
            other => other.name().to_string(),
        }
    }
}

#[cfg(target_os = "macos")]
pub fn serve(
    state: &crate::state::AppState,
    opts: Options,
) -> axum::response::Response {
    match run(state, opts) {
        Ok(body) => (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            body,
        )
            .into_response(),
        Err(e) => {
            let msg = match &e {
                AuditError::Refused(m) => m.clone(),
                other => other.name().to_string(),
            };
            crate::slide::refuse(400, &msg)
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod live_tests {
    use super::*;
    use axum::http::StatusCode;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use tensorfold_engine::learn::{LearnEvent, LearnRequest, LearnSink};
    use tensorfold_engine::{Engine, EventSink, Id, Request as EngineRequest, Status};

    struct AuditEngine {
        probe_only: AtomicUsize,
        measured: AtomicUsize,
        incomplete: AtomicBool,
    }

    impl Engine for AuditEngine {
        fn info(&self) -> tensorfold_engine::Info {
            tensorfold_engine::Info {
                name: "fixture-audit".into(),
                context_window: 4096,
                ..tensorfold_engine::Info::default()
            }
        }

        fn submit(
            &self,
            _id: Id,
            _request: Box<EngineRequest<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), tensorfold_engine::SubmitError> {
            Err(tensorfold_engine::SubmitError::Busy)
        }

        fn cancel(&self, _id: Id) {}

        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }

        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::Memory> {
            None
        }

        fn learn(
            &self,
            request: &LearnRequest,
            sink: &mut dyn LearnSink,
        ) -> Result<(), tensorfold_engine::LearnError> {
            let r = request
                .audit
                .ok_or(tensorfold_engine::LearnError::Unsupported)?;
            if r.probe_only {
                self.probe_only.fetch_add(1, Ordering::AcqRel);
            } else {
                self.measured.fetch_add(1, Ordering::AcqRel);
                let pens = r.peaks.len();
                r.peaks.write(&vec![
                    tensorfold_engine::pocket_audit::Peak {
                        activation: 1.0,
                        row: 0,
                    };
                    pens
                ]);
            }
            if !self.incomplete.load(Ordering::Acquire) {
                if let Some(done) = r.completed {
                    done.store(true, Ordering::Release);
                }
            }
            sink.event(LearnEvent::Done {
                message: "",
                before_begin: false,
            });
            Ok(())
        }
    }

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("the byte vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn fixture_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-audit-live-{}-{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}\n{% endfor %}",
        )
        .unwrap();
        dir
    }

    fn state_with(engine: Arc<dyn Engine>, tag: &str) -> crate::state::AppState {
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let config = crate::Config::new("m".into());
        let state = crate::state::AppState::new(config).with_engine(engine, text);
        let id = state.slide.add("My dog is called Ginger.", "chat", 1);
        state.slide.mark(id, crate::slide_graph::State::Learned);
        state.slide.placed(
            id,
            &[tensorfold_engine::learn::Neuron {
                layer: 1,
                neuron: 0,
                key: tensorfold_engine::learn::NeuronKey::Reply,
            }],
        );
        state.slide.asked(
            id,
            &[crate::slide_answers::Answer {
                question: "What is my dog called?".into(),
                ..crate::slide_answers::Answer::default()
            }],
        );
        state
    }

    /// Port-added: a live audit through the engine's learn hook fills the
    /// caller's peaks through the shared buffer, returns the graph with
    /// its audit field, and reports an incomplete audit as unavailable
    /// (upstream `slide_audit_endpoint_test.zig`).
    #[test]
    fn live_audit_runs_probe_and_measured_requests_and_refuses_incomplete() {
        let engine = Arc::new(AuditEngine {
            probe_only: AtomicUsize::new(0),
            measured: AtomicUsize::new(0),
            incomplete: AtomicBool::new(false),
        });
        let state = state_with(engine.clone(), "ok");
        let before = state.slide.render();
        let parsed: serde_json::Value = serde_json::from_str(&run(&state, Options::default()).unwrap()).unwrap();
        assert!(parsed.get("audit").is_some());
        assert_eq!(parsed["facts"].as_array().unwrap().len(), 1);
        let original: serde_json::Value = serde_json::from_str(&before).unwrap();
        for (key, value) in original.as_object().unwrap() {
            assert_eq!(&parsed[key], value, "field {key} unchanged");
        }
        assert_eq!(engine.probe_only.load(Ordering::Acquire), 1);
        assert_eq!(engine.measured.load(Ordering::Acquire), 1);
        assert_eq!(state.slide.render(), before);

        engine.incomplete.store(true, Ordering::Release);
        assert_eq!(
            run(&state, Options::default()).unwrap_err(),
            AuditError::AuditUnavailable
        );
    }

    /// Port-added: the graph route serves the live audit body and refuses a
    /// malformed option before touching the engine.
    #[tokio::test]
    async fn graph_route_serves_live_audit_and_refuses_bad_options() {
        let engine = Arc::new(AuditEngine {
            probe_only: AtomicUsize::new(0),
            measured: AtomicUsize::new(0),
            incomplete: AtomicBool::new(false),
        });
        let state = Arc::new(state_with(engine.clone(), "route"));
        let app = crate::routes::router(state.clone());
        use tower::util::ServiceExt;
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/v1/slide/graph?audit=1")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(parsed.get("audit").is_some());
        let response = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/v1/slide/graph?audit=0")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_audit.zig` "audit request: explicit activation, finite
    /// threshold and duplicate rejection".
    #[test]
    fn audit_request_explicit_activation_finite_threshold_and_duplicate_rejection() {
        assert_eq!(options("/v1/slide/graph"), Ok(None));
        assert_eq!(
            options("/v1/slide/graph?audit=1").unwrap().unwrap().threshold,
            0.01
        );
        assert_eq!(
            options("/v1/slide/graph?audit=1&threshold=0.2")
                .unwrap()
                .unwrap()
                .threshold,
            0.2
        );
        for q in [
            "/?audit=0",
            "/?audit=1&audit=1",
            "/?threshold=0.1",
            "/?audit=1&threshold=nan",
            "/?audit=1&threshold=2",
        ] {
            assert_eq!(options(q), Err(AuditError::BadAuditOptions), "{q}");
        }
    }
}
