//! tensorfold-server: the HTTP surface over the engine contract.
//!
//! Port of `zig/src/server/`'s skeleton. Upstream is a hand-rolled HTTP server on raw
//! POSIX sockets with one thread a connection (`server.zig:217  fn serve`); this port
//! uses axum/tokio for the same routes (decision record: docs/DECISIONS.md, ADR-004).
//! The engine itself stays synchronous — engines run their own thread like upstream's
//! `lane_host.zig`, and the async layer bridges to it; that bridge lands with the first
//! engine (Phase 1, tracked in docs/PORTING-PLAN.md).
//!
//! Ported here: the server `Config` (server.zig:47), bearer auth (auth.zig), model
//! discovery (`/v1/models`, the README's "Model discovery" section) and the
//! engine-less refusals (none.zig's message). Not yet ported: the chat/completions
//! translation layers (chat.zig, anthropic_translate.zig), compaction (compact*.zig),
//! Sliding Weights (slide*.zig), the dashboard and metrics — Phase 2 and Phase 3, each
//! mapped in docs/ZIG-TO-RUST-MAP.md.

pub mod eos_phase;
pub mod ocr_draw;
pub mod ocr;
pub mod pdf;
pub mod pdf_worker;
pub mod ocr_reader;
pub mod qwen4_release_assets;
pub mod public_address;
pub mod phrase;
pub mod anthropic;
pub mod anthropic_translate;
pub mod auth;
pub mod auth_scope;
pub mod confidential;
pub mod confidential_output;
pub mod chat;
pub mod decisions;
pub mod chunk_plan;
pub mod compact;
pub mod seen;
#[cfg(unix)]
pub mod stop;
pub mod cortheon;
pub mod device;
pub mod device_cli;
pub mod speech_tempo;
pub mod drama_admission;
pub mod drama_allow;
pub mod drama_cfg;
pub mod drama_prompt;
pub mod drama_voice;
pub mod drama_voice_tool;
pub mod drama_voice_routes;
pub mod drama_voice_store;
pub mod zonos_speech;
pub mod speech_plain;
pub mod speech_metadata;
pub mod speech_redraw;
pub mod speech_cli;
pub mod rerank;
pub mod rerank_route;
pub mod score_routes;
pub mod status_routes;
pub mod speech;
pub mod speech_sampling;
pub mod speech_stream;
pub mod speech_route;
pub mod responses_background;
pub mod cancel_ids;
pub mod keyless_local;
pub mod image_key;
pub mod image_pieces;
pub mod images;
pub mod images_generations;
pub mod media_fetch;
pub mod media_fetch_tls;
pub mod media_fetch_net;
pub mod images_route;
pub mod video_jobs_types;
pub mod video_jobs;
pub mod videos;
pub mod videos_generations;
pub mod videos_route;
pub mod audio_out;
pub mod audio;
pub mod flac;
pub mod video_library;
pub mod slide_input;
pub mod slide_key;
pub mod slide_model;
pub mod slide_pin;
pub mod slide_stream;
pub mod slide_usage_stream;
#[cfg(target_os = "macos")]
pub mod slide_capacity;
#[cfg(target_os = "macos")]
pub mod slide_fact;
#[cfg(target_os = "macos")]
pub mod slide_memory;
#[cfg(target_os = "macos")]
pub mod slide_take;
#[cfg(target_os = "macos")]
pub mod slide_think;
#[cfg(target_os = "macos")]
pub mod slide_pick;
pub mod slide_span;
pub mod slide_units;
pub mod slide_untold;
pub mod slide_whom;
pub mod slide_words;
pub mod slide;
pub mod slide_graph;
pub mod slide_answers;
pub mod slide_ask;
pub mod slide_audit;
pub mod slide_audit_cli;
pub mod slide_audit_probes;
pub mod slide_audit_report;
pub mod slide_context;
pub mod slide_correction;
pub mod slide_correction_ask;
pub mod slide_correction_source;
pub mod slide_forget;
pub mod slide_forget_many;
pub mod slide_graph_delete;
pub mod slide_inflight;
pub mod slide_graph_values;
pub mod slide_language;
pub mod slide_lesson_parts;
pub mod slide_memory_cues;
pub mod slide_shrink;
pub mod slide_metrics_decode;
pub mod slide_metrics;
pub mod slide_metrics_route;
pub mod slide_metrics_store;
pub mod slide_recall_input;
pub mod slide_found;
pub mod slide_replace;
pub mod slide_reserved;
pub mod slide_recheck;
pub mod slide_teacher;
pub mod slide_route;
pub mod slide_side;
pub mod slide_subject;
pub mod slide_supplied;
pub mod slide_talks;
pub mod slide_usage;
pub mod slide_verify;
pub mod slide_lesson;
pub mod stale_temps;
pub mod slide_panel;
pub mod slide_prompts;
pub mod completions;
pub mod compact_mem;
pub mod deepseek_schema;
pub mod errors;
pub mod fields;
pub mod glp_startup;
pub mod grammar;
pub mod grammar_budget;
pub mod grammar_real_budget_host;
pub mod stream_scan_text;
pub mod stream_scan_stages;
pub mod stream_scan_bench;
pub mod handover;
pub mod handover_routes;
pub mod hub;
pub mod vision_inputs;
pub mod hf_text;
pub mod hf_text_files;
pub mod hf_text_parse;
pub mod launch_cli;
pub mod live;
pub mod process_memory;
pub mod request_log;
pub mod request_trace;
pub mod prefill;
pub mod completion_fim;
pub mod completion_echo;
#[cfg(unix)]
pub mod gpu_turn;
#[cfg(unix)]
pub mod listener;
pub mod load_metrics;
pub mod cache_why;
pub mod cache_flush;
pub mod guard_mw;
pub mod stats_snapshot;
pub mod spill_default;
pub mod thinking_reserve;
pub mod engine_refusal;
pub mod deferred_tools;
pub mod token_stream;
pub mod ws_frame;
pub mod request_journal;
pub mod memory_routes;
pub mod ids;
pub mod cache_salt;
pub mod json;
pub mod json_parse;
pub mod log;
pub mod json_write;
pub mod loop_stop;
pub mod native_reply;
pub mod inkling2_reply;
pub mod clef_encode;
pub mod clef_answer;
pub mod logprobs;
pub mod kept_probs;
pub mod logprob_parts;
pub mod image_progress;
pub mod image_progress_queue;
pub mod image_progress_wire;
pub mod prompt_list;
pub mod openai_plan;
pub mod openai_calls;
pub mod choices;
pub mod witness;
pub mod witness_parts;
pub mod witness_reply;
pub mod pyrepr;
pub mod responses;
pub mod responses_store;
pub mod responses_ws;
pub mod responses_translate;
pub mod tool_json_close;
pub mod tool_parse;
pub mod tokens;
pub mod speech_register;
pub mod toml_flat;
pub mod tool_params;
pub mod tool_kinds;
pub mod tool_schema;
pub mod tool_dsml;
pub mod tool_dsml_stream;
pub mod tool_lfm2;
pub mod tool_stream;
pub mod tool_policy;
pub mod tool_glm_stream;
pub mod tool_glm_cut;
pub mod tool_required_witness;
pub mod sse;
pub mod stream_live;
pub mod vision_markers;
pub mod tool_specs;
pub mod messages;
pub mod metrics;
pub mod reply_code;
pub mod multipart;
pub mod reply_text;
pub mod recipient_reply;
pub mod request_admission;
pub mod request_gate;
pub mod request_guard;
pub mod idle_unload;
pub mod idle_unload_closer;
pub mod idle_state;
pub mod idle_unload_policy;
pub mod serve_setup;
pub mod root;
pub mod cors;
pub mod profile_line;
pub mod routes;
pub mod warm;
pub mod startup;
pub mod load_ledger;
pub mod state;
pub mod embedding_service;
pub mod openai_fields;
pub mod kimi_stream_adapter;

pub use auth::Auth;
pub use metrics::Metrics;
pub use state::{AppState, Text};

use std::net::SocketAddr;

/// auto compacts near the window. fraction compacts past that share of it.
///
/// Upstream: `server.zig:46  pub const CompactAt = union(enum) { auto, fraction: f64 }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CompactAt {
    Auto,
    Fraction(f64),
}

/// The served speech voice catalog's settings: --voices DIR,
/// --default-voice NAME and the --request-voices / --manage-voices flags.
///
/// Upstream: `voice_cli.Config` (voice_cli.zig:11).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceConfig {
    /// --voices DIR; None keeps voice changes in memory.
    pub dir: Option<std::path::PathBuf>,
    /// --default-voice, else "default".
    pub default: String,
    /// --request-voices: a speech request's `voice` may be an attested object.
    pub inline_voices: bool,
    /// --manage-voices: admin keys add and delete catalog voices.
    pub manage: bool,
}

impl Default for VoiceConfig {
    fn default() -> VoiceConfig {
        VoiceConfig {
            dir: None,
            default: "default".to_string(),
            inline_voices: false,
            manage: false,
        }
    }
}

/// The server's fixed configuration, built from the serve flags once at startup.
///
/// Upstream: `server.zig:47  pub const Config = struct { ... }` — every field maps,
/// with the Zig default where the table names one.
#[derive(Clone, Debug)]
pub struct Config {
    pub served_name: String,
    /// The served name first, then aliases, without repeats.
    pub model_ids: Vec<String>,
    pub default_max_tokens: i64,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: i64,
    pub loop_guard: bool,
    /// --loop-guard-stop: a guarded reply ends where the guard fires, with the
    /// loop error and no answer (`server_config.zig:34`).
    pub loop_stop: bool,
    /// Seconds the idle keepalive runs after the last request ends (0: off).
    pub keep_warm_s: i64,
    /// --idle-unload: seconds of idle before the engine closes (0: off).
    pub idle_unload_s: i64,
    pub dashboard: bool,
    /// Sampling when a request names none (generation_config.json and the serve
    /// flags), or None for greedy. Kept as JSON, the way upstream keeps its `Value`.
    pub default_sampling: Option<serde_json::Value>,
    /// --instruct-sampling's set for sampled chats with thinking off.
    pub instruct_sampling: Option<serde_json::Value>,
    pub use_drafts: bool,
    pub seed_salt: i64,
    /// Where chat and completion bodies are appended; None: nowhere.
    pub request_log: Option<std::path::PathBuf>,
    /// TENSORFOLD_REQUEST_LOG_REPLIES: append one typed reply record instead
    /// of the plain request body line.
    pub request_log_replies: bool,
    /// TENSORFOLD_REQUEST_JOURNAL: the shared request journal, when serve
    /// opened it; None keeps every request as without one.
    #[cfg(unix)]
    pub journal: Option<crate::request_trace::SharedJournal>,
    /// None keeps every reply identical to a server that has no compaction.
    pub compact_at: Option<CompactAt>,
    /// Tokens of the recent tail kept whole. None uses min(20000, a quarter of the
    /// window).
    pub compact_keep: Option<u32>,
    /// Directory of the stored note, or None when notes are not stored.
    pub compact_memory: Option<std::path::PathBuf>,
    /// The Sliding Weights fact-graph file; None keeps the graph in memory.
    pub slide_graph: Option<std::path::PathBuf>,
    /// The served model folder (upstream slide_model's folder), when known.
    pub model_dir: Option<std::path::PathBuf>,
    /// The server identity hashed into the drift profile (upstream config.identity).
    pub identity: String,
    /// Release, engine backend and device name /stats and /health report
    /// (upstream config.identity's version/backend/device).
    pub identity_version: String,
    pub identity_backend: String,
    pub identity_device: String,
    /// Whether extra lesson wordings use the prompt seed policy (upstream --prompt-seed).
    pub prompt_seed: bool,
    /// --cache-salt-per-key: the matched API key salts each request's prompt cache
    /// (upstream `server_config.zig:58`).
    pub cache_salt_per_key: bool,
    /// --handover: chat requests may name a handover scope (`openai.zig:173`).
    pub handover: bool,
    /// Seconds of silence before an SSE stream sends a keepalive (upstream
    /// `server_config.zig:15`, default 15).
    pub sse_keepalive_s: f64,
    /// Enables the fixed-panel drift gate and supplied recall sets.
    pub slide_drift_gate: bool,
    /// Enables Folded Memory / pocket usage features (upstream slide_forget).
    pub slide_forget: bool,
    /// A test build's failing recheck fact id (upstream slide_forget_fail).
    pub slide_forget_fail: u32,
    /// Diagnostic take-out check (upstream TF_SLIDE_TAKE_OUT_CHECK).
    pub slide_take_out_check: bool,
    /// Allow /metrics without a key when API authentication is enabled.
    pub metrics_open: bool,
    /// Delivery allowlist applied to speech input before validation
    /// (upstream `allowed_controls`).
    pub allowed_controls: Option<drama_allow::Policy>,
    /// Whether a speech request may ask for speed other than 1
    /// (upstream `--speech-speed`).
    pub speech_speed: bool,
    /// Whether a whole speech reply reports a mid-utterance silence trip
    /// with `X-Silence-Mid-Trips` (upstream `silence_mid`).
    pub silence_mid: bool,
    /// Whether a redraw take that was not measured by the register guard may
    /// still replace a held take (upstream `silence_guard`).
    pub silence_guard: bool,
    /// Speech redraw policy (upstream `--silence-redraws`, register flags,
    /// deadline budget and delivery controls).
    pub redraw: speech_redraw::Policy,
    /// The video job store's limits (upstream `video_jobs.setLimits`).
    pub video_jobs_limits: video_jobs_types::Limits,
    /// With --vision, inline PDF document parts too (upstream `vision_pdf`).
    pub vision_pdf: bool,
    /// With --vision, public HTTPS image URLs too (upstream `vision_urls`).
    pub vision_urls: bool,
    /// --cortheon: Cortheon's reasoning program and server-run web tools for
    /// chat requests (upstream server_config.zig:82).
    pub cortheon: bool,
    /// BRAVE_SEARCH_API_KEY: Cortheon searches through Brave instead of
    /// DuckDuckGo (upstream server_config.zig:84).
    pub cortheon_search_key: Option<String>,
    /// The served voice catalog's settings (upstream `config.voice`).
    pub voice: VoiceConfig,
    /// Reference-conditioned semantic CFG options (upstream `config.cfg`);
    /// None: guidance off, the X-Cfg-Gamma header ignored.
    pub cfg: Option<drama_cfg::Options>,
    /// --confidential: keeps no request content on disk and refuses stored
    /// or external-media features.
    pub confidential: bool,
    /// --thinking-reserve: extra reply tokens the engine may spend thinking
    /// while the answer keeps max_tokens (upstream config.thinking_reserve).
    pub thinking_reserve: i64,
    /// TF_CACHE_WHY: report each reply's prompt-cache reason in runtime.
    pub cache_why: bool,
    /// TENSORFOLD_PHASE_METRICS: observe and render the request queue wait
    /// histogram (upstream `config.phase_metrics`).
    pub phase_metrics: bool,
    /// --allowed-host entries (request_guard host admission).
    pub allowed_hosts: Vec<String>,
    /// --allowed-origin entries (browser origin admission).
    pub allowed_origins: Vec<String>,
    /// --cors-origin entries (exact CORS echoes and preflights).
    pub cors_origins: Vec<String>,
    /// Whether the server binds loopback only (request_guard's host rule).
    pub bind_loopback: bool,
    /// Opt-in request admission (in-flight caps and per-key rates; upstream
    /// `config.admission`). All zero: admission off.
    pub admission: request_admission::Limits,
}

impl Config {
    /// The defaults upstream's flag table applies (4096 reply tokens, thinking on,
    /// 900s keep-warm, drafts on).
    pub fn new(served_name: String) -> Config {
        Config {
            served_name: served_name.clone(),
            model_ids: vec![served_name],
            default_max_tokens: 4096,
            enable_thinking: true,
            reasoning_effort: None,
            thinking_budget: 0,
            loop_guard: false,
            loop_stop: false,
            keep_warm_s: 900,
            idle_unload_s: 0,
            dashboard: false,
            default_sampling: None,
            instruct_sampling: None,
            use_drafts: true,
            seed_salt: 0,
            request_log: None,
            request_log_replies: false,
            #[cfg(unix)]
            journal: None,
            compact_at: None,
            compact_keep: None,
            compact_memory: None,
            slide_graph: None,
            model_dir: None,
            identity: String::new(),
            identity_version: String::new(),
            identity_backend: String::new(),
            identity_device: String::new(),
            prompt_seed: false,
            cache_salt_per_key: false,
            handover: false,
            sse_keepalive_s: 15.0,
            slide_drift_gate: false,
            slide_forget: false,
            slide_forget_fail: 0,
            slide_take_out_check: false,
            metrics_open: false,
            allowed_controls: None,
            speech_speed: false,
            silence_mid: false,
            silence_guard: false,
            redraw: speech_redraw::Policy::default(),
            video_jobs_limits: video_jobs_types::Limits::default(),
            vision_pdf: false,
            vision_urls: false,
            cortheon: false,
            cortheon_search_key: None,
            voice: VoiceConfig::default(),
            cfg: None,
            confidential: false,
            thinking_reserve: 0,
            cache_why: false,
            phase_metrics: false,
            allowed_hosts: Vec::new(),
            allowed_origins: Vec::new(),
            cors_origins: Vec::new(),
            bind_loopback: true,
            admission: request_admission::Limits::default(),
        }
    }
}

/// Serve until shutdown. The listener binds `addr`; `on_listen` hears the port the
/// way upstream's `serve.zig:73  on_listen` does (tests read it).
pub async fn serve(
    state: std::sync::Arc<AppState>,
    addr: SocketAddr,
    on_listen: Option<Box<dyn FnOnce(u16) + Send>>,
) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    if let Some(on_listen) = on_listen {
        on_listen(listener.local_addr()?.port());
    }
    #[cfg(target_os = "macos")]
    state.ensure_inflight();
    let app = routes::router(state.clone());
    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await;
    // background jobs stop and end before the server state goes (upstream
    // server.zig:219 srv.background_jobs.shutdown)
    state.background_jobs.shutdown();
    result
}
pub mod cached_tokens;
pub mod gguf_refusal;
pub mod clock;
pub mod wait_reason;
pub mod cli_flag;
pub mod cli_parallel;
pub mod tool_string_marks;
pub mod http_deadline;
pub mod http_admission;
pub mod http_conn;
pub mod http_body;
pub mod tool_closers;
pub mod tool_minimax;
pub mod tool_union_witness;
pub mod tool_args_close;
pub mod tool_think;
pub mod tool_id_key;
pub mod keepalive_delta;
pub mod query;
pub mod video_budget;
pub mod slide_metrics_types;
pub mod benchmark_form_factor;
pub mod benchmark_log;
pub mod benchmark_server;
pub mod web_cli;
pub mod chat_cli_history;
pub mod chat_cli_args;
pub mod chat_cli_reply;
pub mod chat_cli_turn;
pub mod chat_cli;
pub mod start_cli;
pub mod chat_cli_child;
pub mod slide_pin_cli;
pub mod slide_cli;
pub mod cli_gpu_flags;
pub mod connection_cli;
pub mod admission_cli;
pub mod cli_recall;
pub mod cli_late;
pub mod cli_args;
pub mod voice_cli;
pub mod listen_fd;
pub mod cli;
pub mod cli_capabilities;
pub mod cli_config;
#[cfg(test)]
pub mod benchmark_fake;
#[cfg(test)]
mod benchmark_group_test;
pub mod benchmark_suite;
pub mod benchmark_check;
pub mod benchmark_receipt;
pub mod benchmark_sse;
pub mod benchmark_stop;
pub mod benchmark_stream;
pub mod benchmark_args;
pub mod benchmark_drafts;
pub mod benchmark_model;
pub mod benchmark_host;
pub mod benchmark_manifest;
pub mod benchmark_upload;
pub mod hf_hy4;
pub mod tool_grammar_deepseek;
pub mod linear_time;
pub mod responses_background_request;
pub mod cli_fsr;
pub mod identity;
pub mod hf_eos_fixture;
pub mod chat_delta;
pub mod ws_cache;
pub mod ws_upgrade;
pub mod family_sampling;
pub mod structural_tag;
pub mod tool_json_cut;
pub mod tool_grammar_lfm2;
pub mod tool_grammar;
pub mod tool_grammar_inkling;
pub mod drafter;
pub mod ollama;
pub mod message_starts;
pub mod prompt;
pub mod prompt_progress;
pub mod myelin;
pub mod clef_systemone;
pub mod systemone;
pub mod completion_prompt;
pub mod reply_stops;
pub mod draft_line;
pub mod request_limits;
pub mod recall_routes;
pub mod prompt_cache_line {
    //! The prompt-cache startup line lives in `prompt.rs` beside the other
    //! prompt helpers (`prompt_cache_line` upstream, `prompt.zig`'s pure
    //! port). This alias keeps the upstream module name reachable.
    pub use crate::prompt::prompt_cache_line as line;
}
pub mod copy_codec;
pub mod jpeg_out;
pub mod spark_wire;
pub mod startup_receipt;
pub mod speech_register_log;
pub mod std_options;
pub mod process_resident;
pub mod rank_secret_config_probe;
pub mod deepseek_request;
pub mod imprint_routes;
pub mod kimi_prompt;
pub mod kimi_reply;
pub mod kimi_text;
pub mod kimi_values;
pub mod openai_prepare;
pub mod peer_metrics;
pub mod peer_stop;
pub mod prompt_only_wait;
pub mod reply_tool_tail;
pub mod request_check;
#[cfg(test)]
mod late_system_test;
#[cfg(test)]
mod harmony_host_test;
#[cfg(test)]
mod benchmark_group_extra;
#[cfg(test)]
mod benchmark_publication_host;
pub mod embedding_request;
pub mod embedding_response;
pub mod response_logprobs;
#[cfg(test)]
mod multipart_walks;
#[cfg(test)]
mod query_walks;
#[cfg(test)]
mod tool_parse_walks;
#[cfg(test)]
mod toml_flat_walks;
#[cfg(test)]
mod auth_scope_walks;
#[cfg(test)]
mod cache_salt_walks;
#[cfg(test)]
mod handover_walks;
#[cfg(test)]
mod fan_walks;
#[cfg(test)]
mod call_ids_walks;
#[cfg(test)]
mod cache_flush_walks;
#[cfg(test)]
mod logprob_parts_walks;
#[cfg(test)]
mod auth_routes_test;
#[cfg(test)]
mod flag_deps_test;
#[cfg(test)]
mod limit_pins_test;
#[cfg(test)]
mod hf_text_walks;
#[cfg(test)]
mod models_id_walks;
#[cfg(test)]
mod keyless_destructive_walks;
#[cfg(test)]
mod cli_flag_walks;
#[cfg(test)]
mod compact_auto_walks;
#[cfg(test)]
mod tool_parse_bounds_walks;
#[cfg(test)]
mod tool_parse_visibility_walks;
#[cfg(test)]
mod tool_protocol_security_walks;
#[cfg(test)]
mod private_files_walks;
