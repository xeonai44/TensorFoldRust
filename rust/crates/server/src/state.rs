//! The server's shared state: its config, what its engine reported, and its auth.
//!
//! Phase 0 runs engine-less, the shape upstream's `zig/tests/server/build.sh` parity
//! suite uses: routes answer from the config alone and inference routes refuse with
//! the engine-less message. When an engine opens (Phase 1) its `Info` moves here and
//! the translation layers grow against it, exactly like the Zig server's
//! `serve.zig:124  Server.init` path.

use crate::auth::Auth;
use crate::Config;
use std::sync::Arc;
use tensorfold_engine::{Engine, Info};

/// The outbound HTTP fetcher seam: url to bytes; the error text is the
/// refusal shown to the client.
pub type Fetcher = Arc<dyn Fn(&str) -> Result<Vec<u8>, String> + Send + Sync>;

/// The model text a request's messages pass through: the tokenizer, the chat
/// template and the stop tokens (upstream's `model_text.zig` Text).
pub struct Text {
    pub tokenizer: tensorfold_core::Tokenizer,
    pub template: tensorfold_core::ChatTemplate,
    /// Generation-prompt sequences for thinking off/on, computed once at model open.
    /// `reply_spans` borrows these instead of rerunning template/tokenizer probes per request.
    pub generation_prompts: [Vec<u32>; 2],
    /// The eos token ids the engine ends replies on (the checkpoint's
    /// generation_config.json / config.json eos_token_id).
    pub eos: Vec<u32>,
    /// The think markers this template's replies use (server.zig:89: the
    /// tokenizer knows the channel close, else the think markers).
    pub markers: crate::reply_text::Markers,
    /// The think block's close token id, for the reasoning count.
    pub think_end: Option<u32>,
    /// Whether the template refuses a conversation with no user query
    /// (server.zig:318 needsUserAfterTool: "No user query found").
    pub needs_user_after_tool: bool,
    /// The efforts this chat template names in quotes (server.zig:102's
    /// effortLevels): the levels a request's effort coerces against.
    pub effort_levels: Vec<String>,
    /// The tokens that close a think block — the newline, the end token,
    /// the two that follow it (server.zig:105-110) — what a thinking budget
    /// forces and the loop guard watches; empty without the end token.
    pub think_close: Vec<u32>,
    /// The think close's own end token.
    pub think_close_end: Option<u32>,
    /// ``template_late_system`` (server.zig:305): "system" when the
    /// template keeps a later system message in place, else "user" — the
    /// role the compaction note assembles under.
    pub late_system: &'static str,
}

impl Text {
    /// Upstream server.zig:89-104's one-time reads: the markers by the
    /// tokenizer's knowledge of the channel close, and the template's user-query
    /// demand from its source.
    pub fn read(
        tokenizer: tensorfold_core::Tokenizer,
        template: tensorfold_core::ChatTemplate,
        eos: Vec<u32>,
    ) -> Text {
        let markers = if tokenizer.special_token_id(crate::reply_text::CHANNEL_MARKERS.close).is_some() {
            crate::reply_text::CHANNEL_MARKERS
        } else {
            crate::reply_text::THINK_MARKERS
        };
        let think_end = tokenizer.special_token_id(markers.close);
        let mut text = Text {
            generation_prompts: [Vec::new(), Vec::new()],
            needs_user_after_tool: template
                .source()
                .contains("No user query found"),
            effort_levels: crate::fields::effort_levels(template.source())
                .into_iter()
                .map(str::to_string)
                .collect(),
            // The think close the plain marker closes (server.zig:104-110):
            // the newline before, the end token, the two after
            think_close: match tokenizer
                .special_token_id(crate::reply_text::THINK_MARKERS.close)
            {
                Some(end) => {
                    let mut close = tokenizer.encode("\n");
                    close.push(end);
                    close.extend(tokenizer.encode("\n\n"));
                    close
                }
                None => Vec::new(),
            },
            think_close_end: tokenizer
                .special_token_id(crate::reply_text::THINK_MARKERS.close),
            late_system: late_system(&tokenizer, &template),
            markers,
            think_end,
            tokenizer,
            template,
            eos,
        };
        text.generation_prompts = [
            crate::chat::generation_prompt(&text, false),
            crate::chat::generation_prompt(&text, true),
        ];
        text
    }
}

/// The startup refusal ordering upstream's `speech_voices.zig:10-13` uses:
/// voice flags need a speech engine, and a ZONOS3 release refuses Drama
/// voice flags.
fn speech_flags_refusal(
    speech: bool,
    voice_flags: bool,
    zonos: bool,
) -> Option<SpeechStartupError> {
    if !speech && voice_flags {
        return Some(SpeechStartupError::VoicesRequireSpeech);
    }
    if zonos && voice_flags {
        return Some(SpeechStartupError::VoiceFlagsNeedDrama);
    }
    None
}

/// ``template_late_system`` (server.zig:305-310): a probe conversation with
/// a system message after the first exchange renders its text — the
/// template keeps late systems in place; one that drops them has the note
/// go as a user message.
fn late_system(
    tokenizer: &tensorfold_core::Tokenizer,
    template: &tensorfold_core::ChatTemplate,
) -> &'static str {
    let probe_text = "tensorfold-late-system-probe";
    let probe: Vec<serde_json::Value> = vec![
        serde_json::json!({"role": "system", "content": "s"}),
        serde_json::json!({"role": "user", "content": "u"}),
        serde_json::json!({"role": "assistant", "content": "a"}),
        serde_json::json!({"role": "system", "content": probe_text}),
        serde_json::json!({"role": "user", "content": "v"}),
    ];
    let ids = tensorfold_core::render_ids(
        template,
        tokenizer,
        &probe,
        tensorfold_core::RenderOptions {
            add_generation_prompt: false,
            enable_thinking: false,
            reasoning_effort: None,
            tools: None,
        },
    )
    .unwrap_or_default();
    if tokenizer.decode(&ids).contains(probe_text) {
        "system"
    } else {
        "user"
    }
}

/// The speech voice catalog's startup refusals (upstream
/// `speech_voices.zig:7 start`'s error set and `zonos_speech.zig:35 load`).
/// The names mirror the Zig errors; a load failure keeps its source text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeechStartupError {
    VoicesRequireSpeech,
    VoiceFlagsNeedDrama,
    UnknownDefaultVoice,
    UnknownVoice,
    VoiceLoad(String),
    ZonosLoad(String),
}

impl SpeechStartupError {
    /// The Zig error tag's name.
    pub fn name(&self) -> &'static str {
        match self {
            SpeechStartupError::VoicesRequireSpeech => "VoicesRequireSpeech",
            SpeechStartupError::VoiceFlagsNeedDrama => "VoiceFlagsNeedDrama",
            SpeechStartupError::UnknownDefaultVoice => "UnknownDefaultVoice",
            SpeechStartupError::UnknownVoice => "UnknownVoice",
            SpeechStartupError::VoiceLoad(_) => "VoiceLoad",
            SpeechStartupError::ZonosLoad(_) => "ZonosLoad",
        }
    }
}

impl std::fmt::Display for SpeechStartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpeechStartupError::VoiceLoad(e) | SpeechStartupError::ZonosLoad(e) => f.write_str(e),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for SpeechStartupError {}

pub struct AppState {
    pub config: Config,
    /// What the engine reported at open; None while engine-less.
    pub engine_info: Option<Info>,
    pub auth: Auth,
    /// The message the engine-less build refuses inference with (none.zig's words).
    pub engineless_problem: String,
    /// The engine the chat route drives (the LaneHost behind the contract).
    pub engine: Option<Arc<dyn Engine>>,
    /// The idle-unload manager when --idle-unload started one; request_gate
    /// holds its active count and cache_flush checks its parked state.
    pub idle_unload: Option<Arc<crate::idle_unload::Manager>>,
    /// How the idle-unload startup ended (test/request-gate observability).
    pub idle_startup: crate::idle_unload::Startup,
    /// The model's text (tokenizer, template, eos); None while engine-less.
    pub text: Option<Arc<Text>>,
    /// The request counters and histograms the /metrics scrape reads.
    pub metrics: crate::metrics::Metrics,
    /// Scheduler load published by an attached host, and this server's own
    /// identity/activity (upstream server.zig:85's `load`). Read it through
    /// [`crate::load_ledger::Ledger::read`] for /metrics and /v1/load.
    pub load: crate::load_ledger::Ledger,
    /// Where a prompt's prefill chunks start (server.zig:113's srv.chunks):
    /// the message markers read once at open when the engine prefill-steps.
    pub chunk_plan: crate::chunk_plan::Plan,
    /// The newest stored responses, for GET, DELETE and
    /// ``previous_response_id`` (responses.zig:44's srv.store).
    pub responses: crate::responses::Store,
    /// The background Responses jobs queued or running (upstream
    /// `server.zig:89 srv.background_jobs`).
    pub background_jobs: crate::responses_background::Manager,
    /// The bounded async /v1/videos job store (video_jobs.zig's Manager).
    pub video_jobs: crate::video_jobs::Manager,
    /// The speech voice catalog (upstream `srv.voices`).
    pub voices: crate::drama_voice_store::Store,
    /// A ZONOS3 Mini release's voices, when the checkpoint is one
    /// (upstream `srv.zonos`).
    pub zonos: Option<crate::zonos_speech::State>,
    /// The speech voices startup's refusal, when the engine's speech
    /// status and `--voices`/`--default-voice` disagree (upstream
    /// `speech_voices.zig:7 start`).
    pub speech_startup: Option<SpeechStartupError>,
    /// The opt-in request admission controller (upstream
    /// `server.zig:102 srv.admission`), shared with background jobs that
    /// hold their lease until the response ends.
    pub admission: Arc<crate::request_admission::Controller>,
    /// Model requests in progress (upstream `srv.generating`).
    pub generating: std::sync::atomic::AtomicU64,
    /// A stop drains: new requests refuse with 503 (upstream
    /// `srv.draining`).
    pub draining: std::sync::atomic::AtomicBool,
    /// The engine's request ids, one a request (the cancel queue keys
    /// them; upstream's ``input.id`` carries the reply's own).
    next_request_id: std::sync::atomic::AtomicU64,
    /// The tool-id and cache-salt key (upstream `server.zig:63 srv.tool_ids`).
    pub tool_ids: crate::ids::Key,
    /// Responses socket cache bytes across every open socket
    /// (server.zig:90 srv.ws_cache_bytes).
    pub ws_cache_bytes: Arc<std::sync::atomic::AtomicUsize>,
    /// The Sliding Weights fact graph (server.zig:86's srv.slide), from
    /// the config's slide-graph file or memory.
    pub slide: crate::slide_graph::Graph,
    /// Folded Memory Weights engine-thread operations (upstream
    /// `engine.memoryOp`), when the host attached one.
    pub memory: Option<Arc<dyn crate::slide_memory::MemoryOps>>,
    /// The idle keepalive on the engine's queue, armed by --keep-warm
    /// when the engine has a target; None when off or not Metal
    /// (server.zig:82's `keepalive: ?*api.keepalive.Keepalive`).
    pub keepalive: std::sync::Mutex<Option<tensorfold_core::keepalive::Keepalive>>,
    /// What every Sliding Weights lesson shares (server.zig:87's
    /// srv.teacher): the keep examples, the turn's end, the other
    /// languages, the lesson count. The Mutex spans the upstream
    /// struct's own `mutex` and the /learn stream's `teacher.learning`
    /// lock — one /learn at a time, the teacher's sections under it.
    #[cfg(target_os = "macos")]
    pub teacher: std::sync::Mutex<crate::slide_lesson::Teacher>,
    /// Non-blocking in-flight chat learner for Folded Memory Weights
    /// (upstream `server.zig:120 srv.inflight`).
    #[cfg(target_os = "macos")]
    pub inflight: crate::slide_inflight::Worker,
    /// The folder's snapshot made or hashed whole by this process
    /// (upstream `server.zig:123 snapshot_checked`).
    #[cfg(target_os = "macos")]
    pub snapshot_checked: std::sync::atomic::AtomicBool,
    /// The server's outbound fetcher seam for --vision-urls / Cortheon's web
    /// tools. None: no network stack attached (the port's axum server has no
    /// TLS client dependency; tests inject a stand-in closure).
    pub fetcher: Option<Fetcher>,
    /// Cortheon's web reader state when --cortheon is on (upstream
    /// server.zig:124 `srv.cortheon`).
    pub cortheon: Option<Arc<crate::cortheon::cortheon::State>>,
    /// Prompt-cache handover scopes (upstream `server.zig:135 srv.handovers`).
    pub handovers: Arc<crate::handover::Registry>,
}

impl AppState {
    /// One request's engine id (the ids start past 0: the engine's own
    /// streams number from there).
    pub fn next_request_id(&self) -> u64 {
        self.next_request_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 2
    }

    /// Counts one finished request for /metrics.
    ///
    /// Upstream: `Server.noteRequest` (server.zig:406).
    #[allow(clippy::too_many_arguments)]
    pub fn note_request(
        &self,
        prompt_len: usize,
        cached: usize,
        generated: usize,
        drafted: u64,
        accepted: u64,
        rounds: u64,
        received: i128,
        first: Option<i128>,
        last: Option<i128>,
        prefill: Option<f64>,
        queued: Option<f64>,
    ) {
        let now = crate::clock::now_ns();
        let tpot = crate::metrics::Metrics::tpot_value(first, last, generated);
        self.metrics.note(
            prompt_len,
            cached,
            generated,
            drafted,
            accepted,
            rounds,
            crate::clock::seconds(now - received).max(0.0),
            first.map(|f| crate::clock::seconds(f - received)),
            first.map(|f| crate::clock::seconds(now - f).max(0.0)),
            prefill,
            tpot,
        );
        if let Some(q) = queued {
            self.metrics.note_queue(q);
        }
    }

    pub fn new(config: Config) -> AppState {
        // The none-backend message, the engine-less build's refusal (none.zig:14).
        let engineless_problem = "the native engine has no backend for this checkpoint yet; the Python engine 0.6.6 may serve them: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6".to_string();
        let video_jobs = crate::video_jobs::Manager::new(config.video_jobs_limits);
        let voices = crate::drama_voice_store::Store::new(config.voice.dir.clone());
        // The catalog and a ZONOS3 release's voices load once the engine's
        // speech capability is known: `start_speech_voices` runs from
        // `with_engine` (upstream `speech_voices.start`).
        let zonos = None;
        let slide_graph = crate::slide_graph::Graph::init(config.slide_graph.clone());
        // upstream server.zig:156: --cortheon builds its State over the live web
        let cortheon = if config.cortheon {
            Some(Arc::new(crate::cortheon::cortheon::State::live(
                "TensorFold-Cortheon (+https://github.com/ashhart/TensorFold)",
                config.cortheon_search_key.clone(),
            )))
        } else {
            None
        };
        // A crash's temporaries beside the note and the graph (server.zig:143).
        crate::stale_temps::discard(&config);
        let metrics = crate::metrics::Metrics::with_phases(config.phase_metrics);
        AppState {
            config,
            engine_info: None,
            auth: Auth::open(),
            engineless_problem,
            engine: None,
            idle_unload: None,
            idle_startup: crate::idle_unload::Startup::Disabled,
            text: None,
            metrics,
            load: crate::load_ledger::Ledger::new(),
            chunk_plan: crate::chunk_plan::Plan::default(),
            responses: crate::responses::Store::default(),
            background_jobs: crate::responses_background::Manager::new(),
            video_jobs,
            voices,
            zonos,
            speech_startup: None,
            admission: Arc::new(crate::request_admission::Controller::default()),
            generating: std::sync::atomic::AtomicU64::new(0),
            draining: std::sync::atomic::AtomicBool::new(false),
            next_request_id: std::sync::atomic::AtomicU64::new(0),
            tool_ids: crate::ids::Key::random()
                .unwrap_or_else(|_| crate::ids::Key::of(b"tensorfold cache salt")),
            slide: slide_graph,
            ws_cache_bytes: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            memory: None,
            keepalive: std::sync::Mutex::new(None),
            #[cfg(target_os = "macos")]
            teacher: std::sync::Mutex::new(crate::slide_lesson::Teacher::default()),
            #[cfg(target_os = "macos")]
            inflight: crate::slide_inflight::Worker::default(),
            #[cfg(target_os = "macos")]
            snapshot_checked: std::sync::atomic::AtomicBool::new(false),
            fetcher: None,
            cortheon,
            handovers: Arc::new(crate::handover::Registry::default()),
        }
    }

    /// Start the in-flight chat learner when Folded Memory is served and
    /// `TF_SLIDE_AUTO` did not turn it off (upstream `server.zig:209`).
    #[cfg(target_os = "macos")]
    pub fn ensure_inflight(self: &Arc<Self>) {
        let folded = self
            .engine_info
            .as_ref()
            .is_some_and(|i| i.folded_memory);
        if !folded {
            return;
        }
        let on = tensorfold_core::environment_read::read("TF_SLIDE_AUTO", true)
            .unwrap_or(true);
        if !on || self.inflight.enabled() {
            return;
        }
        self.inflight.start(Arc::downgrade(self));
    }

    /// Attach the outbound HTTP fetcher seam.
    pub fn with_fetcher(
        mut self,
        fetcher: Fetcher,
    ) -> AppState {
        self.fetcher = Some(fetcher);
        self
    }

    /// Attach Cortheon's state (--cortheon).
    pub fn with_cortheon(
        mut self,
        cortheon: Arc<crate::cortheon::cortheon::State>,
    ) -> AppState {
        self.cortheon = Some(cortheon);
        self
    }

    /// The media parts this server's engine accepts (messages.zig `Media.of`).
    pub fn media(&self) -> crate::messages::Media<'static> {
        match self.engine_info.as_ref().and_then(|i| i.vision.as_ref()) {
            Some(v) => crate::messages::Media {
                images: true,
                image_type: if v.part_type() == "image_url" {
                    "image_url"
                } else {
                    "image"
                },
                max_images: v.max_images(),
            },
            None => crate::messages::Media::default(),
        }
    }

    /// Fetch one URL through the attached fetcher seam; a configured server
    /// without one reports the network request failed (the port has no TLS
    /// client stack), and an off server reports the --vision-urls refusal.
    pub fn fetch_url(&self, url: &str) -> Result<Vec<u8>, String> {
        match &self.fetcher {
            Some(f) => f(url),
            None => Err(format!("the network request failed for {url}")),
        }
    }

    /// Whether the server offers the URL fetch seam at all.
    pub fn fetches_urls(&self) -> bool {
        self.config.vision_urls
    }

    /// Attach the Folded Memory engine-thread operations.
    pub fn with_memory(
        mut self,
        memory: Arc<dyn crate::slide_memory::MemoryOps>,
    ) -> AppState {
        self.memory = Some(memory);
        self
    }

    pub fn with_auth(mut self, auth: Auth) -> AppState {
        self.auth = auth;
        self
    }

    pub fn with_engine_info(mut self, info: Info) -> AppState {
        self.engine_info = Some(info);
        self
    }
    /// Set the server's tool-id/cache-salt key (tests pin a stable key).
    pub fn with_tool_ids(mut self, key: crate::ids::Key) -> AppState {
        self.tool_ids = key;
        self
    }


    /// Wire the engine and its model text (the serve path's open): the
    /// prompt-cache plan read here too, when the engine prefill-steps
    /// (server.zig:113).
    pub fn with_engine(mut self, engine: Arc<dyn Engine>, text: Arc<Text>) -> AppState {
        let info = engine.info();
        self.chunk_plan = if info.prefill_step > 0 {
            crate::chunk_plan::markers(&text, info.prefill_step)
        } else {
            crate::chunk_plan::Plan::default()
        };
        self.engine_info = Some(info);
        self.engine = Some(engine);
        self.text = Some(text);
        self.speech_startup = self.start_speech_voices().err();
        self
    }

    /// Fills the voice catalog from `--voices`, or loads a ZONOS3 release's
    /// voices and refuses Drama 3's voice flags on it (upstream
    /// `speech_voices.zig:7 start`). Called once the engine's `Info` is
    /// known; the result also stays in [`AppState::speech_startup`].
    ///
    /// # Errors
    /// `VoicesRequireSpeech` when voice flags need a speech engine,
    /// `VoiceFlagsNeedDrama` when a ZONOS3 release is served beside Drama
    /// voice flags, `UnknownDefaultVoice` when `--default-voice` names no
    /// ZONOS voice, and the catalog load/selection refusals.
    pub fn start_speech_voices(&mut self) -> Result<(), SpeechStartupError> {
        let voice = self.config.voice.clone();
        let speech = self
            .engine_info
            .as_ref()
            .is_some_and(|i| i.speech.is_some());
        let flags = voice.dir.is_some() || voice.inline_voices || voice.manage;
        if let Some(why) = speech_flags_refusal(speech, flags, self.zonos.is_some()) {
            return Err(why);
        }
        if !speech {
            return Ok(());
        }
        self.zonos = match self.config.model_dir.as_deref() {
            Some(dir) => match crate::zonos_speech::load(
                &dir.to_string_lossy(),
                &voice.default,
            ) {
                Ok(state) => state,
                Err(crate::zonos_speech::LoadError::UnknownDefaultVoice) => {
                    return Err(SpeechStartupError::UnknownDefaultVoice);
                }
                Err(e) => return Err(SpeechStartupError::ZonosLoad(e.to_string())),
            },
            None => None,
        };
        if let Some(why) = speech_flags_refusal(speech, flags, self.zonos.is_some()) {
            return Err(why);
        }
        if self.zonos.is_some() {
            return Ok(());
        }
        if let Some(dir) = voice.dir.as_deref() {
            self.voices
                .load(dir)
                .map_err(|e| SpeechStartupError::VoiceLoad(e.to_string()))?;
        }
        self.voices
            .select(&voice.default, "default")
            .map(|_| ())
            .map_err(|e| match e {
                crate::drama_voice::VoiceError::UnknownVoice => {
                    SpeechStartupError::UnknownVoice
                }
                other => SpeechStartupError::VoiceLoad(other.to_string()),
            })
    }

    /// The startup refusal the speech voices check recorded, if any.
    pub fn speech_startup_error(&self) -> Option<&SpeechStartupError> {
        self.speech_startup.as_ref()
    }

    /// Acquire this server's opt-in admission place for `owner`, or None
    /// when admission is off.
    ///
    /// # Errors
    /// The refusal naming why the request cannot be admitted now.
    pub fn acquire_admission(
        &self,
        owner: Option<[u8; 32]>,
    ) -> std::result::Result<Option<crate::request_admission::Held>, crate::request_admission::Refusal> {
        if !self.config.admission.enabled() {
            return Ok(None);
        }
        crate::request_admission::Held::acquire(&self.admission, self.config.admission, owner)
            .map(Some)
    }

    /// Attach a voice catalog (tests load a temporary directory's).
    pub fn with_voices(mut self, voices: crate::drama_voice_store::Store) -> AppState {
        self.voices = voices;
        self
    }

    /// Attach a ZONOS3 release's voices (tests use a fixture state).
    pub fn with_zonos(mut self, zonos: crate::zonos_speech::State) -> AppState {
        self.zonos = Some(zonos);
        self
    }

    /// The model ids a client may name: the served name first, then aliases
    /// (server.zig's `model_ids`).
    pub fn model_ids(&self) -> &[String] {
        &self.config.model_ids
    }
}

impl Drop for AppState {
    /// Background responses stop and end before the state they use goes
    /// (upstream `server.zig:220 srv.background_jobs.shutdown`); `serve`
    /// also calls shutdown after its graceful wait, and this makes an
    /// early drop clean too.
    fn drop(&mut self) {
        self.background_jobs.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: mirrors `speech_voices.zig:7 start`'s refusal codes and
    /// ordering in `AppState::start_speech_voices`.
    #[test]
    fn speech_startup_refuses_voice_flags_without_speech_and_drama_flags_on_zonos() {
        assert_eq!(
            speech_flags_refusal(false, true, false).map(|e| e.name()),
            Some("VoicesRequireSpeech")
        );
        assert_eq!(speech_flags_refusal(false, false, false), None);
        assert_eq!(
            speech_flags_refusal(true, true, true).map(|e| e.name()),
            Some("VoiceFlagsNeedDrama")
        );
        assert_eq!(speech_flags_refusal(true, false, true), None);
        assert_eq!(
            SpeechStartupError::UnknownDefaultVoice.name(),
            "UnknownDefaultVoice"
        );
        assert_eq!(
            SpeechStartupError::UnknownVoice.name(),
            "UnknownVoice"
        );

        let mut config = Config::new("m".into());
        config.voice.inline_voices = true;
        let mut state = AppState::new(config);
        assert_eq!(
            state.start_speech_voices(),
            Err(SpeechStartupError::VoicesRequireSpeech)
        );
        assert!(state.speech_startup_error().is_none());

        // a speech engine with no voice flags starts cleanly with an empty
        // in-memory catalog and default voice
        let mut config = Config::new("m".into());
        config.voice.inline_voices = false;
        let mut state = AppState::new(config);
        state.engine_info = Some(tensorfold_engine::Info {
            speech: Some(tensorfold_engine::SpeechInfo {
                sample_rate: 44100,
                frame_length: 2048,
                max_frames: 4,
                max_prompt_tokens: 4096,
            }),
            ..tensorfold_engine::Info::default()
        });
        assert_eq!(state.start_speech_voices(), Ok(()));
        assert!(state.zonos.is_none());
        assert_eq!(state.voices.count(), 0);
    }

    /// Upstream: `server_queue_phase_test.zig:5  test "queue phase: server notes measured waits only when explicitly enabled"`.
    #[test]
    fn queue_phase_server_notes_measured_waits_only_when_explicitly_enabled() {
        assert!(!Config::new("test".into()).phase_metrics);
        for enabled in [false, true] {
            let mut config = Config::new("test".into());
            config.phase_metrics = enabled;
            let state = AppState::new(config);
            state.note_request(
                10,
                0,
                3,
                0,
                0,
                2,
                crate::clock::now_ns(),
                None,
                None,
                Some(0.25),
                Some(0.3),
            );
            assert_eq!(state.metrics.queue_count(), u64::from(enabled));
            state.note_request(
                10,
                0,
                3,
                0,
                0,
                2,
                crate::clock::now_ns(),
                None,
                None,
                None,
                None,
            );
            assert_eq!(state.metrics.queue_count(), u64::from(enabled));
            assert_eq!(state.metrics.totals().1, 6);
        }
        // the rendered families appear only when phase metrics are on
        let off = crate::metrics::Metrics::new();
        off.note_queue(0.3);
        assert!(!off.render_parked(Default::default()).contains("request_queue"));
        let on = crate::metrics::Metrics::with_phases(true);
        on.note_queue(0.3);
        assert!(on.render_parked(Default::default()).contains("request_queue_seconds_count 1"));
    }
}
