//! `tensorfold-native serve MODEL [flags]`: the Phase 0 path.
//!
//! Port of `zig/src/server/serve.zig`'s front half: the key store, the model ids, the
//! config the server runs with, and the engine open that decides whether serving starts
//! at all. The engine-less build refuses at `open` with the none-backend message, the
//! way the Zig binary does; the HTTP loop itself is exercised by the server crate's
//! tests until a real engine lands in Phase 1.

use crate::hub;
use clap::Args;
use tensorfold_core::{ModelConfig, Tokenizer};
use tensorfold_server::{AppState, Auth, Config};
use serde_json::Value;
use std::path::PathBuf;

/// The serve flags Phase 0 honours, one table entry a flag, the same spellings the Zig
/// `server/cli.zig` table carries. The rest are refused as unsupported, upstream's rule
/// for a flag a build does not take (`cli.zig:18`).
#[derive(Args, Debug)]
pub struct ServeFlags {
    /// Listen address, default 127.0.0.1.
    #[arg(long, default_value = "127.0.0.1", overrides_with = "host")]
    pub host: String,
    /// Listen port, default 8080.
    #[arg(long, default_value_t = 8080, overrides_with = "port")]
    pub port: u16,
    /// A TOML config file whose flags come before the command line's;
    /// expanded before clap parses these flags.
    #[arg(long, hide = true)]
    pub config: Option<PathBuf>,
    /// Model ID advertised to clients.
    #[arg(long, overrides_with = "name")]
    pub name: Option<String>,
    /// Another accepted model ID; repeat for multiple aliases.
    #[arg(long = "alias")]
    pub aliases: Vec<String>,
    /// Require a bearer key; repeat for multiple keys.
    #[arg(long = "api-key")]
    pub api_keys: Vec<String>,
    /// Read keys from a restricted-permission file.
    #[arg(long, overrides_with = "api_key_file")]
    pub api_key_file: Option<PathBuf>,
    /// Allow /metrics without a key when API authentication is enabled.
    #[arg(long)]
    pub metrics_open: bool,
    /// Bound prompt plus reply tokens; the model's window and memory checks still
    /// apply.
    #[arg(long, overrides_with = "context")]
    pub context: Option<i64>,
    /// The GPU ordinal to serve from (the CUDA build's own).
    #[cfg(target_os = "linux")]
    #[arg(long)]
    pub device: Option<u32>,
    /// Whole prompt chunks a call runs as staggered segments.
    #[cfg(target_os = "linux")]
    #[arg(long)]
    pub segments: Option<u32>,
    /// Default reply limit; requests can override it.
    #[arg(long, default_value_t = 4096, overrides_with = "max_tokens")]
    pub max_tokens: i64,
    /// Sampling temperature; zero requests greedy decoding.
    #[arg(long, overrides_with = "temperature")]
    pub temperature: Option<f64>,
    #[arg(long, overrides_with = "top_p")]
    pub top_p: Option<f64>,
    #[arg(long, overrides_with = "top_k")]
    pub top_k: Option<u32>,
    #[arg(long, overrides_with = "min_p")]
    pub min_p: Option<f64>,
    /// Thinking-off chats' sampling set: none, card, or name=value pairs.
    #[arg(long = "instruct-sampling", overrides_with = "instruct_sampling")]
    pub instruct_sampling: Option<String>,
    /// Choose whether the chat template opens a reasoning block (the default on).
    #[arg(long, conflicts_with = "no_thinking")]
    pub thinking: bool,
    #[arg(long = "no-thinking")]
    pub no_thinking: bool,
    /// Default template effort: low, medium, high or xhigh.
    #[arg(long, value_parser = ["low", "medium", "high", "xhigh"], overrides_with = "reasoning_effort")]
    pub reasoning_effort: Option<String>,
    /// Limit reasoning tokens where the engine supports closing the reasoning block.
    #[arg(long, default_value_t = 0, overrides_with = "thinking_budget")]
    pub thinking_budget: i64,
    /// Close a short repeated reasoning cycle where the engine supports it.
    #[arg(long)]
    pub loop_guard: bool,
    /// End a guarded reply where the loop guard fires, with a loop error and no answer.
    #[arg(long = "loop-guard-stop")]
    pub loop_guard_stop: bool,
    /// Mix the matched API key's digest into each request's prompt cache salt.
    #[arg(long = "cache-salt-per-key")]
    pub cache_salt_per_key: bool,
    /// Report whether FILE's request body would be refused, unsent, and exit.
    #[arg(long = "check-request", value_name = "FILE")]
    pub check_request: Option<PathBuf>,
    /// Produce the plain reference through the same engine.
    #[arg(long = "no-drafts")]
    pub no_drafts: bool,
    /// Admit up to N requests where the engine shares lanes; `auto` is the default.
    #[arg(long, overrides_with = "parallel")]
    pub parallel: Option<String>,
    /// Enable the local /dashboard page and /stats endpoint.
    #[arg(long)]
    pub dashboard: bool,
    /// Keep the GPU active while idle for this long after a request (seconds).
    #[arg(long, overrides_with = "keep_warm")]
    pub keep_warm: Option<i64>,
    /// Close the engine after this many seconds idle; the next request reloads it.
    #[arg(long = "idle-unload", default_value_t = 0, overrides_with = "idle_unload")]
    pub idle_unload: i64,
    /// Auto-compact near the context window, or past this fraction of it in
    /// (0, 1].
    #[arg(long = "compact-at", overrides_with = "compact_at")]
    pub compact_at: Option<String>,
    /// The recent tail compaction keeps whole (tokens).
    #[arg(long = "compact-keep", overrides_with = "compact_keep")]
    pub compact_keep: Option<u32>,
    /// The directory the compaction note is stored under.
    #[arg(long = "compact-memory", overrides_with = "compact_memory")]
    pub compact_memory: Option<std::path::PathBuf>,
    /// Kept prompt states' budget (0: none; unset: what 70% of RAM leaves
    /// past the loaded server).
    #[arg(long = "prompt-cache-gib", overrides_with = "prompt_cache_gib")]
    pub prompt_cache_gib: Option<f64>,
    /// A --prompt-cache-gib past the 70% cap is kept, not refused.
    #[arg(long = "prompt-cache-over-cap")]
    pub prompt_cache_over_cap: bool,
    /// Plan the Qwen3.5 host paged KV flow from host readings (host-only;
    /// the live Metal backend still executes contiguous caches).
    #[arg(long = "host-kv-pages")]
    pub host_kv_pages: bool,
    /// Sliding Weights: /v1/slide/learn writes what it is told into the
    /// served weights, live (the nemotron Metal host alone).
    #[arg(long)]
    pub slide: bool,
    /// The Sliding Weights fact graph's file (None: memory only).
    #[arg(long = "slide-graph", overrides_with = "slide_graph")]
    pub slide_graph: Option<std::path::PathBuf>,
    /// A DFlash2 drafter checkpoint for the Qwen3.8-27B-class host.
    #[arg(long, overrides_with = "drafter")]
    pub drafter: Option<std::path::PathBuf>,
    /// The drafter's weights: 0 (bf16 reference) or 4 (the prepared q4).
    #[arg(long = "drafter-bits", default_value_t = 0, overrides_with = "drafter_bits")]
    pub drafter_bits: u8,
    /// Keep shared prompt states on disk under --learn-dir (upstream's
    /// learned imprint; the nemotron Metal host alone).
    #[arg(long)]
    pub learn: bool,
    #[arg(long = "learn-dir", overrides_with = "learn_dir")]
    pub learn_dir: Option<std::path::PathBuf>,
    #[arg(long = "learn-gib", default_value_t = 1.0, overrides_with = "learn_gib")]
    pub learn_gib: f64,
    #[arg(long = "learn-min-free-gib", default_value_t = 2.0, overrides_with = "learn_min_free_gib")]
    pub learn_min_free_gib: f64,
    /// Admitted Host names beside loopback (request_guard).
    #[arg(long = "allowed-host")]
    pub allowed_host: Vec<String>,
    /// Admitted browser origins (request_guard).
    #[arg(long = "allowed-origin")]
    pub allowed_origin: Vec<String>,
    /// Exact CORS origins echoed and preflighted.
    #[arg(long = "cors-origin")]
    pub cors_origin: Vec<String>,
    /// Extra reply tokens the engine may spend thinking while the answer keeps max_tokens.
    #[arg(long = "thinking-reserve", default_value_t = 0, overrides_with = "thinking_reserve")]
    pub thinking_reserve: i64,
    /// Admit at most N model requests in flight (0: off).
    #[arg(long = "max-inflight", default_value_t = 0, overrides_with = "max_inflight")]
    pub max_inflight: u32,
    /// Admit at most N model requests in flight per API key (0: off).
    #[arg(long = "max-inflight-per-key", default_value_t = 0, overrides_with = "max_inflight_per_key")]
    pub max_inflight_per_key: u32,
    /// Refill each API key's admission burst at N requests per second (0: off).
    #[arg(long = "requests-per-second", default_value_t = 0, overrides_with = "requests_per_second")]
    pub requests_per_second: u32,
    /// An API key's admission burst credit (0: the rate; standalone: off).
    #[arg(long = "request-burst", default_value_t = 0, overrides_with = "request_burst")]
    pub request_burst: u32,
    /// Keep no request content on disk and refuse stored or external-media features.
    #[arg(long)]
    pub confidential: bool,
}

/// Map `--cache-salt-per-key` onto the server config (upstream `serve.zig:247`
/// fills `server_config.zig:58` from `args.cache_salt_per_key`).
fn apply_cache_salt(flags: &ServeFlags, config: &mut Config) {
    config.cache_salt_per_key = flags.cache_salt_per_key;
}

/// The `--loop-guard`/`--loop-guard-stop` capability refusal after the
/// engine opens (upstream `serve.zig:297`, exit 2). A pure host check.
pub(crate) fn loop_guard_startup(state: &AppState, loop_guard_stop: bool) -> Result<(), i32> {
    let info = state.engine_info.as_ref();
    let supported = info.is_some_and(|i| i.capability(tensorfold_engine::Capability::LoopGuard));
    if let Some(line) = tensorfold_server::serve_setup::loop_guard_refusal(
        state.config.loop_guard,
        supported,
        loop_guard_stop,
    ) {
        eprintln!("{line}");
        return Err(2);
    }
    Ok(())
}

/// The `--cache-salt-per-key` capability refusal (upstream `serve.zig:301`,
/// exit 2). A pure host check over the built server state.
pub(crate) fn cache_salt_capability_startup(state: &AppState) -> Result<(), i32> {
    let info = state.engine_info.as_ref();
    let supported = info.is_some_and(|i| i.capability(tensorfold_engine::Capability::CacheSalt));
    let backend = tensorfold_server::serve_setup::backend_name(
        info.map_or("", |i| i.name.as_str()),
        &state.config.identity_backend,
    );
    if let Some(line) = tensorfold_server::serve_setup::cache_salt_refusal(
        state.config.cache_salt_per_key,
        supported,
        backend,
    ) {
        eprintln!("{line}");
        return Err(2);
    }
    Ok(())
}

/// The no-API-keys notice (upstream `serve.zig:306`). A pure host check over
/// the built server state.
pub(crate) fn cache_salt_keyless_startup(state: &AppState) {
    if let Some(line) = tensorfold_server::serve_setup::cache_salt_keyless_notice(
        state.config.cache_salt_per_key,
        state.auth.enabled(),
    ) {
        println!("[tensorfold] {line}");
    }
}

/// The `--cache-salt-per-key` checks after the engine opens: the capability
/// refusal (upstream `serve.zig:301`, exit 2) and the no-API-keys notice
/// (`serve.zig:306`). A pure host check over the built server state, kept for
/// the focused startup tests; production paths use [`serve_startup_gate`].
#[cfg(test)]
pub(crate) fn cache_salt_startup(state: &AppState) -> Result<(), i32> {
    cache_salt_capability_startup(state)?;
    cache_salt_keyless_startup(state);
    Ok(())
}

/// The serve startup gate after the engine and text are attached: the
/// loop-guard refusal (`serve.zig:297`), the cache-salt capability refusal
/// (`serve.zig:301`), the `--check-request` dry run with no listener
/// (`serve.zig:305`), then the keyless notice (`serve.zig:306`). Some(code):
/// exit at once with that status; None: open the listener.
pub(crate) fn serve_startup_gate(state: &AppState, flags: &ServeFlags) -> Option<i32> {
    if let Err(code) = loop_guard_startup(state, flags.loop_guard_stop) {
        return Some(code);
    }
    if let Err(code) = cache_salt_capability_startup(state) {
        return Some(code);
    }
    if let Some(path) = &flags.check_request {
        return Some(i32::from(tensorfold_server::request_check::run(
            state,
            &path.to_string_lossy(),
        )));
    }
    cache_salt_keyless_startup(state);
    None
}

/// The admission limits from the serve flags, validated with the ported
/// `admission_cli::apply` bounds (0..=128 caps, 0..=100000 rates).
fn admission_limits(flags: &ServeFlags) -> Result<tensorfold_server::request_admission::Limits, String> {
    let mut limits = tensorfold_server::request_admission::Limits::default();
    let mut usage = tensorfold_server::cli_args::Usage::default();
    for (name, value) in [
        ("--max-inflight", flags.max_inflight),
        ("--max-inflight-per-key", flags.max_inflight_per_key),
        ("--requests-per-second", flags.requests_per_second),
        ("--request-burst", flags.request_burst),
    ] {
        if tensorfold_server::admission_cli::apply(
            &mut limits,
            name,
            &value.to_string(),
            &mut usage,
        )
        .is_err()
        {
            return Err(usage.message);
        }
    }
    Ok(limits)
}

/// The `--confidential` decision's inputs from the serve flags and the
/// process environment.
fn confidential_args(flags: &ServeFlags) -> tensorfold_server::confidential::Args {
    tensorfold_server::confidential::Args {
        prompt_cache_gib: flags.prompt_cache_gib,
        learn_conversations: flags.learn_dir.is_some(),
        learn: flags.learn,
        slide: flags.slide,
        slide_graph: flags
            .slide_graph
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        compact_memory: flags
            .compact_memory
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        confidential: flags.confidential,
        ..tensorfold_server::confidential::Args::default()
    }
}

impl ServeFlags {
    /// Upstream cli.zig's parallel rule: `auto` gives the engine its default lanes and
    /// a number fixes them (`lanes_fixed`).
    pub(crate) fn lanes(&self) -> (u32, bool) {
        match self.parallel.as_deref() {
            None | Some("auto") => (8, false),
            Some(text) => match text.parse::<u32>() {
                Ok(n) => (n, true),
                Err(_) => (8, false),
            },
        }
    }

    fn enable_thinking(&self) -> bool {
        !self.no_thinking
    }
}

/// ``serve``'s arguments with ``--config FILE.toml`` replaced by the file's
/// flags, ahead of the command line's; the usage error's message on refusal.
///
/// Upstream: `cli_config.zig:34  pub fn expand` (through `cli.parse`).
///
/// # Errors
/// The usage message for an unreadable, unsafe or invalid config file.
pub fn expand_config_args(args: &[String]) -> Result<Vec<String>, String> {
    let mut usage = tensorfold_server::cli_args::Usage::default();
    match tensorfold_server::cli_config::expand(args, &mut usage) {
        Ok(expanded) => Ok(expanded.argv),
        Err(_) => Err(if usage.message.is_empty() {
            "argument --config: usage error".into()
        } else {
            usage.message.clone()
        }),
    }
}

/// The `--host-kv-pages` line: the host paged plan's geometry and the
/// refusal to start live paged Metal serving (`native/qwen35.zig:118-135`;
/// the live Metal backend still executes contiguous caches).
#[cfg(target_os = "macos")]
fn host_kv_pages_line(config: &tensorfold_qwen35::paged::HostPagedConfig) -> String {
    let page_bytes = config.plan.page_bytes;
    format!(
        "tensorfold: --host-kv-pages: host page plan ready: {} streams over {} pages of 256 rows ({:.2} GiB, {:.2} MiB a page); the live Metal backend still executes contiguous caches, so paged serving is not wired",
        config.plan.lanes,
        config.plan.pages,
        page_bytes as f64 / (1u64 << 30) as f64,
        page_bytes as f64 / (1u64 << 20) as f64,
    )
}

/// The `--host-kv-pages` host-serve setup: plan pages from host readings and
/// the device working set, pair them with the paged cache arm, then refuse
/// the live Metal execution path.
#[cfg(target_os = "macos")]
fn host_kv_pages_plan(
    flags: &ServeFlags,
    window: u64,
    chunk: usize,
    model: &tensorfold_qwen35::model::Model,
) -> Result<tensorfold_qwen35::paged::HostPagedConfig, String> {
    let total_ram = tensorfold_qwen27::cache_fit::ram().unwrap_or(0);
    let loaded = tensorfold_qwen27::cache_fit::footprint().unwrap_or(0);
    let room = host_kv_pages_room(
        total_ram,
        loaded,
        model.gpu.device().max_working_set(),
        model.gpu.device().allocated(),
    );
    let (lanes, lanes_fixed) = flags.lanes();
    tensorfold_qwen35::paged::host_paged_config(
        room,
        lanes,
        lanes_fixed,
        window,
        chunk,
        total_ram,
        loaded,
        flags.prompt_cache_gib,
        flags.prompt_cache_over_cap,
    )
    .map_err(|why| format!("tensorfold: {why}"))
}

/// The `--host-kv-pages` room from host RAM, loaded footprint, the device
/// working set and the device's allocated bytes (`native/qwen35.zig:120-123`
/// `max(footprint, device.allocated)`).
#[cfg(target_os = "macos")]
fn host_kv_pages_room(
    total_ram: u64,
    loaded: u64,
    max_working_set: u64,
    device_allocated: u64,
) -> u64 {
    tensorfold_qwen35::paged::host_plan_room(
        Some(total_ram),
        Some(loaded),
        Some(device_allocated),
        max_working_set,
    )
}

/// The Phase 0 serve path: everything up to the engine open, then the open's refusal.
pub fn run(model: &str, flags: &ServeFlags) -> i32 {
    // serve.zig:307: raise the soft open-file limit when it is low.
    if let Some([from, to]) = tensorfold_server::serve_setup::raise_open_file_limit() {
        println!("[tensorfold] open-file limit raised: soft {from} -> {to}");
    }
    // --confidential checks and hardens before anything loads.
    if flags.confidential {
        let env: std::collections::BTreeMap<String, String> = std::env::vars().collect();
        let args = confidential_args(flags);
        if let Some(why) = tensorfold_server::confidential::enforce(&args, Some(&env)) {
            eprintln!("tensorfold: {why}");
            return 2;
        }
    }
    // MODEL resolves to a local directory, else a Hugging Face cache entry
    // by repo id (hub.zig:23 resolve — the same resolution pull fills).
    let dir = match hub::resolve(model) {
        Ok(dir) => dir,
        Err(problem) => {
            eprintln!("tensorfold: {}", problem);
            return 1;
        }
    };

    // The checkpoint's config gates the family (engines.zig reads model_type).
    let config = match ModelConfig::open(&dir) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("tensorfold: {}", err);
            return 1;
        }
    };
    // main.zig:192's device check: a current saved profile's certain facts
    // refuse a model this machine cannot run before it loads.
    {
        let version = env!("CARGO_PKG_VERSION");
        let offer = tensorfold_server::device::support::Offer {
            version,
            ..Default::default()
        };
        let quick = tensorfold_server::device::read::quick();
        if let Some(why) = tensorfold_server::device_cli::serve_refusal(
            Some(&quick),
            version,
            Some(&offer),
            config.model_type.as_str(),
        ) {
            eprintln!("tensorfold: {why}");
            return 1;
        }
    }
    // serve.zig:187-198: the late environment checks.
    let take_out_check = match tensorfold_server::serve_setup::take_out_check(
        flags.slide,
        std::env::var("TF_SLIDE_TAKE_OUT_CHECK").ok().as_deref(),
    ) {
        Ok(v) => v,
        Err(_) => {
            eprintln!("tensorfold: TF_SLIDE_TAKE_OUT_CHECK: expects 0 or 1");
            return 1;
        }
    };
    for (name, default) in [("TF_DRAIN_S", 20.0), ("TF_SSE_KEEPALIVE_S", 15.0)] {
        let raw = std::env::var(name).ok();
        if tensorfold_server::serve_setup::seconds(raw.as_deref(), default).is_none() {
            eprintln!("tensorfold: {name}: seconds, a number >= 0");
            return 1;
        }
    }

    // The keys (auth.Store in serve.zig:85): the flags, the
    // environment, and the file — the file live in the store, reread on
    // its change or SIGHUP.
    let environment = std::env::var("TENSORFOLD_API_KEY").unwrap_or_default();
    // The --slide key gate (slide_key.zig): a server that rewrites its
    // weights starts only with a key its own key store accepts.
    if flags.slide {
        match tensorfold_server::slide_key::slide_keyless(
            flags.slide,
            &flags.api_keys,
            flags.api_key_file.as_deref(),
            &environment,
            model,
        ) {
            Ok(Some(why)) => {
                eprintln!("tensorfold: {why}");
                return 2;
            }
            Err(e) => {
                eprintln!("tensorfold: {e}");
                return 2;
            }
            Ok(None) => {}
        }
    }
    let auth = match Auth::init(
        &flags.api_keys,
        &environment,
        flags.api_key_file.as_deref(),
        flags.metrics_open,
    ) {
        Ok(auth) => auth,
        Err(problem) => {
            eprintln!("tensorfold: {problem}");
            return 1;
        }
    };
    if !auth.enabled() && !is_loopback(&flags.host) {
        eprintln!("warning: non-loopback server has no API key; requests are open");
    }
    // SIGHUP rereads the key file (auth.zig:16's installHangup)
    install_hangup();

    // The ids: the served name first, then aliases, trimmed, without repeats
    // (serve.zig:94).
    let served = hub::served_name(flags.name.as_deref().unwrap_or(""), model, &dir.to_string_lossy());
    let mut model_ids = vec![served.trim().to_string()];
    for alias in &flags.aliases {
        let id = alias.trim();
        if id.is_empty() || model_ids.iter().any(|seen| seen == id) {
            continue;
        }
        model_ids.push(id.to_string());
    }

    let seed_salt = match std::env::var("TENSORFOLD_SEED_SALT") {
        Ok(text) => match text.trim().parse::<i64>() {
            Ok(salt) => salt,
            Err(_) => {
                eprintln!("tensorfold: TENSORFOLD_SEED_SALT={}: an integer", text);
                return 1;
            }
        },
        Err(_) => 0,
    };

    // The server config (serve.zig:111's fields, the ones Phase 0 keeps).
    let mut server_config = Config::new(model_ids[0].clone());
    server_config.model_ids = model_ids;
    server_config.admission = match admission_limits(flags) {
        Ok(limits) => limits,
        Err(message) => {
            eprintln!("tensorfold-native: {message}");
            std::process::exit(2);
        }
    };
    server_config.default_max_tokens = flags.max_tokens;
    server_config.enable_thinking = flags.enable_thinking();
    server_config.reasoning_effort = flags.reasoning_effort.clone();
    server_config.thinking_budget = flags.thinking_budget;
    server_config.loop_guard = flags.loop_guard || flags.loop_guard_stop;
    server_config.loop_stop = flags.loop_guard_stop;
    apply_cache_salt(flags, &mut server_config);
    server_config.keep_warm_s = flags.keep_warm.unwrap_or(900);
    let idle_max = i64::MAX / 1_000_000_000;
    if flags.idle_unload < 0 || flags.idle_unload > idle_max {
        eprintln!(
            "tensorfold: argument --idle-unload: expected a seconds count from 0 (off) under {idle_max}: '{}'",
            flags.idle_unload
        );
        std::process::exit(2);
    }
    server_config.idle_unload_s = flags.idle_unload;
    if flags.idle_unload > 0 {
        eprintln!("tensorfold: idle unload off: this server has no reopen path");
    }
    server_config.use_drafts = !flags.no_drafts;
    server_config.seed_salt = seed_salt;
    server_config.dashboard = flags.dashboard;
    // The compaction flags (serve.zig:119-121): the fraction in (0, 1]
    if let Some(at) = &flags.compact_at {
        if at == "auto" {
            server_config.compact_at = Some(tensorfold_server::CompactAt::Auto);
        } else {
            match at.parse::<f64>() {
                Ok(f) if f > 0.0 && f <= 1.0 => {
                    server_config.compact_at = Some(tensorfold_server::CompactAt::Fraction(f));
                }
                _ => {
                    eprintln!("argument --compact-at: expected auto or a fraction in (0, 1]: '{at}'");
                    std::process::exit(2);
                }
            }
        }
    }
    server_config.compact_keep = flags.compact_keep;
    server_config.compact_memory = flags.compact_memory.clone();
    server_config.metrics_open = flags.metrics_open;
    server_config.thinking_reserve = flags.thinking_reserve;
    server_config.confidential = flags.confidential;
    server_config.slide_take_out_check = take_out_check;
    server_config.allowed_hosts = flags.allowed_host.clone();
    server_config.allowed_origins = flags.allowed_origin.clone();
    server_config.cors_origins = flags.cors_origin.clone();
    server_config.bind_loopback = is_loopback(&flags.host);
    server_config.cache_why = std::env::var("TF_CACHE_WHY")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let generation_config = std::fs::read_to_string(dir.join("generation_config.json")).ok();
    server_config.default_sampling = default_sampling(flags, config.model_type.as_str(), generation_config.as_deref());
    if let Some(text) = &flags.instruct_sampling {
        let got = tensorfold_server::family_sampling::startup(
            config.model_type.as_str(),
            generation_config.as_deref(),
            sampling_flags(flags),
            false,
            text,
        );
        if let Some(note) = got.note {
            eprintln!("tensorfold: {note}");
        }
        if let Some(problem) = got.problem {
            eprintln!("tensorfold: {problem}");
            return 2;
        }
        server_config.instruct_sampling = got.set;
    }
    if let Ok(log_path) = std::env::var("TENSORFOLD_REQUEST_LOG") {
        server_config.request_log = Some(PathBuf::from(log_path));
    }
    server_config.request_log_replies =
        std::env::var("TENSORFOLD_REQUEST_LOG_REPLIES").is_ok_and(|v| v == "1");
    #[cfg(unix)]
    if let Ok(path) = std::env::var("TENSORFOLD_REQUEST_JOURNAL") {
        match tensorfold_server::request_journal::Journal::open(&path) {
            Ok(j) => {
                server_config.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(j)));
            }
            Err(e) => {
                eprintln!(
                    "tensorfold: TENSORFOLD_REQUEST_JOURNAL {path}: {}",
                    tensorfold_server::request_journal::why(e)
                );
                return 1;
            }
        }
    }

    // The engine open (serve.zig's engines.open): the family the config
    // names. The port's families: Qwen3.5-2B on Metal (macOS) and
    // Nemotron-H on CUDA (Linux) — other model types refuse with the
    // none-backend message, upstream's rule for a model no build
    // serves. Upstream's native registry is target-selected.
    #[cfg(target_os = "macos")]
    let metal_family = matches!(
        config.model_type.as_str(),
        "qwen3_5" | "nemotron_h" | "glm5_next" | "qwen4_exp"
    );
    #[cfg(not(target_os = "macos"))]
    let metal_family = false;
    #[cfg(target_os = "linux")]
    let cuda_family = config.model_type == "nemotron_h";
    #[cfg(not(target_os = "linux"))]
    let cuda_family = false;
    if !metal_family && !cuda_family {
        eprintln!(
            "tensorfold: the native engine has no backend for {} checkpoints yet; the Python engine 0.6.6 may serve them: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6",
            config.model_type
        );
        return 1;
    }
    // The CUDA family path — Linux alone (native.backends is
    // target-selected), the nemotron_h host (native/cuda.zig's
    // openWith): the memory plan, the family open, the lane host.
    #[cfg(target_os = "linux")]
    if cuda_family {
        return serve_linux_cuda(
            flags,
            &dir,
            &config,
            server_config,
            auth,
        );
    }

    // The Metal family path — macOS alone (native.backends is
    // target_selected); other Linux builds refused at the gate above
    #[cfg(target_os = "macos")]
    {
        // The nemotron_h host on Metal (native/metal.zig's open): the
        // lane core over the Metal backend, the lone GPU-round driver,
        // the prompt cache, the Sliding Weights learner with --slide.
        if config.model_type == "nemotron_h" {
            return serve_metal_nemotron(flags, &dir, server_config, auth);
        }
        // The GLM-5.3-Flash host on the lane core (native/glm_host.zig's
        // open): concurrent requests share rounds; the speed-up pair's
        // rank 1 defers with the fabric tranche.
        if config.model_type == "glm5_next" {
            return serve_metal_glm(flags, &dir, server_config, auth);
        }
        // A qwen3_5 checkpoint with its own output head (no tied
        // embeddings, a hidden size beyond the 2B's) serves as
        // Qwen3.8-27B on the serial host (metal.zig:119-124's dense
        // check, its qwen27Engine at :251).
        if config.model_type == "qwen3_5" && qwen27_engine(&dir) {
            return serve_metal_qwen27(flags, &dir, server_config, auth);
        }
        // The Flash Next host (metal.zig:296's openFlashNext): one reply
        // at a time on the replay engine, greedy only.
        if config.model_type == "qwen4_exp" {
            return crate::serve_flashnext::serve_metal_flashnext(
                flags, &dir, server_config, auth,
            );
        }

        // The text (serve.zig's `text`) loads on another thread while the
        // engine opens: both come up, or neither is left open — the text's
        // error wins, a text failure after the engine opened closes it, an
        // engine failure after the text loaded frees it (upstream
        // server/startup.zig's both). The flags' reads ran above; the
        // closures own their error prints, every refusal upstream's words.
        let lanes = flags.lanes().0.max(1);
        // the load time rides the serving line (the stamp starts before
        // the text and the engine race)
        let load_started = std::time::Instant::now();
        let text_dir = dir.clone();
        let text_config = config.json.clone();
        /// The text's bundle (the port's TextDrop wrapper — the tuple's
        /// pieces are plain drops, upstream's `text.deinit` likewise).
        struct ServeText(
            Tokenizer,
            tensorfold_core::ChatTemplate,
            Vec<u32>,
        );
        impl tensorfold_server::startup::TextDrop for ServeText {
            fn release(self) {
                // the pieces drop here (upstream's Text.deinit's free)
            }
        }

        /// The engine's bundle (the port's EngineClose wrapper — the
        /// Arc's drop stops the lane host's thread, upstream's
        /// `engine.close(engine.ctx)`).
        struct ServeEngine(
            std::sync::Arc<dyn tensorfold_engine::Engine>,
            u32,
            u32,
        );
        impl tensorfold_server::startup::EngineClose for ServeEngine {
            fn close(self) {
                drop(self.0);
            }
        }

        let load_text = move || -> Result<
            ServeText,
            tensorfold_server::startup::StartupError,
        > {
            let tokenizer = match Tokenizer::open(&text_dir) {
                Ok(t) => t,
                Err(err) => {
                    eprintln!("tensorfold: {}", err);
                    return Err(tensorfold_server::startup::StartupError::TextFailed);
                }
            };
            let template = match tensorfold_core::ChatTemplate::open(&text_dir) {
                Ok(t) => t,
                Err(err) => {
                    eprintln!("tensorfold: {}", err);
                    return Err(tensorfold_server::startup::StartupError::TextFailed);
                }
            };
            // The eos token ids, upstream's exact rule (hf_text.zig:126 eosIds): the
            // model config's eos_token_id — the root's, else text_config's — plus the
            // tokenizer config's eos_token resolved through the special tokens.
            let eos = eos_ids(&text_config, &text_dir);
            Ok(ServeText(tokenizer, template, eos))
        };
        let open_engine = move || -> Result<
            Option<ServeEngine>,
            tensorfold_server::startup::StartupError,
        > {
            // The family's model, backend and lane host (native/qwen35.zig's open
            // path: model load, the Metal backend with its scratch and qualify
            // check, then the lane core served by one thread). Upstream prints
            // nothing while loading — the load time rides the serving line.
            let model = match tensorfold_qwen35::model::Model::load(&dir) {
                Ok(m) => std::sync::Arc::new(m),
                Err(err) => {
                    eprintln!("tensorfold: {}", err);
                    return Err(tensorfold_server::startup::StartupError::EngineFailed);
                }
            };
            // The window upstream serves under (native/qwen35.zig:38-42): the
            // flag or the checkpoint's native one, refused outside its range —
            // the capacity the backend allocates and the window the Info reports
            // are the same one
            let native_window: i64 = model.config.context as i64;
            let window: i64 = flags.context.unwrap_or(native_window);
            if window < 1 || window > native_window {
                eprintln!("tensorfold: --context must fit the Qwen checkpoint's positive context window");
                return Err(tensorfold_server::startup::StartupError::EngineFailed);
            }
            // --host-kv-pages: the host paged page plan and cache arm
            // (native/qwen35.zig:118-135, :184-196) are host-only; the live
            // Metal backend below still serves contiguous caches, so the
            // host plan refuses before the backend opens.
            if flags.host_kv_pages {
                let step = tensorfold_qwen35::backend::Options::DEFAULT_CHUNK;
                match host_kv_pages_plan(flags, window as u64, step, &model) {
                    Ok(config) => {
                        eprintln!("{}", host_kv_pages_line(&config));
                        return Err(tensorfold_server::startup::StartupError::EngineFailed);
                    }
                    Err(why) => {
                        eprintln!("{why}");
                        return Err(tensorfold_server::startup::StartupError::EngineFailed);
                    }
                }
            }
            let options =
                tensorfold_qwen35::backend::Options::new(window as usize).with_streams(lanes);
            let metal = match tensorfold_qwen35::backend::Metal::new(
                std::sync::Arc::clone(&model),
                options,
            ) {
                Ok(m) => m,
                Err(err) => {
                    eprintln!("tensorfold: {}", err);
                    return Err(tensorfold_server::startup::StartupError::EngineFailed);
                }
            };
            // The lane config from the backend's facts (Python's _family_setup) and the
            // engine thread (LaneHost) behind the contract. The config, backend and
            // clock live for the process: the serving loop holds them until it exits, so
            // the core's 'static borrow is the host's own lifetime.
            let facts = metal.facts();
            let core_config = match tensorfold_lanes::config::Config::new(&facts, 32, 31) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("tensorfold: {}", err);
                    return Err(tensorfold_server::startup::StartupError::EngineFailed);
                }
            };
            let context_window = window as u32;
            let core_config: &'static tensorfold_lanes::config::Config = Box::leak(Box::new(core_config));
            let metal: &'static mut tensorfold_qwen35::backend::Metal =
                Box::leak(Box::new(metal));
            // The leaked backend's address for the snapshots bridge (the
            // same disjoint-times alias the lane core holds; carried as a
            // usize so the open closure stays Send like the nemotron path's).
            let metal_addr = metal as *mut tensorfold_qwen35::backend::Metal as usize;
            let clock: &'static mut tensorfold_lanes::WallClock = Box::leak(Box::new(
                tensorfold_lanes::WallClock::default(),
            ));
            // The prefill step this family serves under (qwen35.zig:52): the
            // backend's own 128-row chunk, the step the chunk plan floors to —
            // the device-based rule belongs to the nemotron path, not this one
            let step = tensorfold_qwen35::backend::Options::DEFAULT_CHUNK;
            // The prompt-cache arm (native/qwen35.zig:184-204): only
            // --prompt-cache-gib arms a store, planned beside the streams'
            // caches; a refusal prints and fails the open.
            let cache_arm = match tensorfold_qwen35::cache_arm::arm_plan(
                flags.prompt_cache_gib,
                flags.prompt_cache_over_cap,
                lanes,
                window as usize,
                false,
                step as u32,
            ) {
                Ok(arm) => arm,
                Err(why) => {
                    eprintln!("tensorfold: {why}");
                    return Err(tensorfold_server::startup::StartupError::EngineFailed);
                }
            };
            let cache_armed = tensorfold_qwen35::cache_arm::store_armed(cache_arm.as_ref());
            // the model's queue as a handle, before the backend's borrow
            // moves into the core (upstream qwen35.zig:57's warm target)
            let warm_queue = metal.model.gpu.queue();
            let core = tensorfold_lanes::engine::Engine::init(core_config, metal, clock);
            let mut info = tensorfold_engine::Info {
                // The Info the server reads: the window under the flag, the lane
                // bound from --parallel, the prefill step.
                context_window,
                lanes,
                prefill_step: step as u32,
                ..tensorfold_engine::Info::default()
            };
            // The plan rides the Info whenever --prompt-cache-gib was given
            // (qwen35.zig:194); prompt_cache/warm_turns follow the store and
            // cache_salt is dynamic in LaneHost (lane_host.zig:204-205).
            tensorfold_qwen35::cache_arm::apply_plan(&mut info, cache_arm.as_ref());
            // The idle keepalive's tick closure: one tiny commit on the
            // model's queue (upstream qwen35.zig:57-58's warm target — the
            // queue only, this family holds no residency sets).
            let warm = tensorfold_metal::keepalive::Target {
                queue: warm_queue,
                sets: Vec::new(),
            };
            let warm: std::sync::Arc<dyn Fn() + Send + Sync> = std::sync::Arc::new(move || {
                warm.tick();
            });
            let mut host = tensorfold_lanes::LaneHost::new(core, info)
                .with_keepalive(warm);
            if cache_armed {
                let arm = cache_arm.expect("armed plan");
                let snaps = tensorfold_qwen35::snapshot::Cached {
                    backend: metal_addr as *mut tensorfold_qwen35::backend::Metal,
                };
                let store = tensorfold_lanes::prompt_cache::Store::new(
                    snaps,
                    arm.rules,
                    arm.plan.budget_bytes,
                );
                host = host.with_cache(Box::new(store));
            }
            host.advertise_cache(cache_armed);
            let host = host.start();
            let engine: std::sync::Arc<dyn tensorfold_engine::Engine> = host.clone();
            Ok(Some(ServeEngine(engine, context_window, step as u32)))
        };
        let both = match tensorfold_server::startup::both(load_text, open_engine) {
            Ok(b) => b,
            Err(_) => return 1, // the closures printed their refusals
        };
        let Some(opened) = both else {
            return 1; // the open's refusal printed its problem
        };
        let ServeText(tokenizer, template, eos) = opened.text;
        let ServeEngine(engine, context_window, step) = opened.engine;

        // The server state with the engine and its text wired (serve.zig:124's
        // Server.init).
        let text = std::sync::Arc::new(tensorfold_server::Text::read(
            tokenizer, template, eos,
        ));
        let shown_sampling = shown_sampling(server_config.default_sampling.as_ref());
        let keep_warm_s = server_config.keep_warm_s;
        let mut state = AppState::new(server_config);
        state = state.with_engine(engine, text);
        if let Some(e) = state.speech_startup_error() {
            eprintln!("tensorfold: {}", e);
            return 1;
        }
        state = state.with_auth(auth);
        if let Some(code) = serve_startup_gate(&state, flags) {
            return code;
        }
        // The idle keepalive on the engine's queue, armed by --keep-warm
        // (server.zig:93 — the ticker commits while idle and stops once
        // the window has passed; 0 never starts).
        if keep_warm_s > 0 {
            if let Some(tick) = state.engine.as_ref().and_then(|e| e.keepalive()) {
                *state.keepalive.lock().unwrap() = Some(tensorfold_core::keepalive::Keepalive::start(
                    tick,
                    std::time::Duration::from_secs(keep_warm_s.max(0) as u64),
                ));
            }
        }
        let state = std::sync::Arc::new(state);
        // The chunk-plan line (server.zig:114), upstream's own ``[tensorfold]``
        // log on stdout: the step the plan cut at and the least it cuts.
        if step > 0 {
            println!(
                "[tensorfold] prompt chunks of up to {} tokens, cut at replies {}+ tokens apart",
                commas(step as u64),
                state.chunk_plan.min_chunk,
            );
        }

        // The HTTP server: tokio's runtime, the listener, the routes (ADR-004).
        let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("tensorfold: {}", err);
                return 1;
            }
        };
        runtime.block_on(async move {
            let addr: std::net::SocketAddr = match format!("{}:{}", flags.host, flags.port).parse() {
                Ok(a) => a,
                Err(_) => {
                    eprintln!("tensorfold: cannot listen on {}:{}", flags.host, flags.port);
                    return 1;
                }
            };
            let shown_name = state.config.model_ids[0].clone();
            let shown_host = flags.host.clone();
            let shown_drafts = if flags.no_drafts { "off" } else { "on" };
            let loaded = load_started.elapsed().as_secs_f64();
            let on_listen = Some(Box::new(move |port: u16| {
                // serve.zig:150's serving line, upstream's format once the
                // listener is up
                println!(
                    "[tensorfold] serving {} at http://{}:{}/v1 (sampling: {}; drafts: {}; context: {}; loaded in {:.1}s)",
                    shown_name,
                    shown_host,
                    port,
                    shown_sampling,
                    shown_drafts,
                    context_window,
                    loaded,
                );
            }) as Box<dyn FnOnce(u16) + Send>);
            let state_for_stop = std::sync::Arc::clone(&state);
            match tensorfold_server::serve(state, addr, on_listen).await {
                Ok(()) => {
                    // the keepalive stops before the engine's queue goes
                    // away (server.zig:120)
                    if let Some(k) = state_for_stop.keepalive.lock().unwrap().as_mut() {
                        k.stop();
                    }
                    0
                }
                Err(err) => {
                    eprintln!("tensorfold: {}", err);
                    1
                }
            }
        })
    }
    // A Linux build never reaches here — the family gate refused above —
    // but the function must close without the macOS block's value
    #[cfg(not(target_os = "macos"))]
    {
        return 1;
    }
}



/// The GLM-5.3-Flash host on macOS: the engine loaded with the window's
/// caches, warmed first, the slots and backend behind the lane core,
/// the prompt cache over the backend's own snapshots, the idle
/// keepalive on the engine's queue. The speed-up pair's rank 1 defers
/// with the fabric tranche (the engine refuses an ep path).
///
/// Port of `zig/src/native/glm_host.zig`'s open (through
/// metal.zig:142's openGlm).
#[cfg(target_os = "macos")]
fn serve_metal_glm(
    flags: &ServeFlags,
    dir: &std::path::Path,
    server_config: Config,
    auth: Auth,
) -> i32 {
    use tensorfold_glm::backend::{GlmBackend, GlmSnaps};
    use tensorfold_glm::slots::Slots;

    let lanes_want = flags.lanes().0.max(1);
    let lanes_fixed = flags.lanes().1;
    let window: u32 = flags.context.unwrap_or(8192).max(1) as u32;
    let load_started = std::time::Instant::now();

    // The engine (glm_host.zig:71 open — cap = window + 64, the load
    // limit read inside; a speed-up path refuses until the fabric).
    let engine = match tensorfold_glm::engine::Engine::load_with(
        &dir.to_string_lossy(),
        window + 64,
        None,
        flags.learn,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let engine: &'static mut tensorfold_glm::engine::Engine =
        Box::leak(Box::new(*engine));

    // The warm-up reply nobody reads: every rank pays a process's
    // first-round costs at the same step (glm_host.zig:72-76, DEPTH 2).
    {
        let warm_prompt: Vec<u32> = (0..96).map(|i| 1000 + i as u32).collect();
        let mut quiet = tensorfold_glm::engine::Quiet;
        if let Err(err) = engine.generate(&warm_prompt, 16, &[], 2, &mut quiet) {
            eprintln!("tensorfold: the warm-up reply failed ({err})");
            return 1;
        }
    }

    // Streams whose caches fit beside the weights under the load limit
    // (glm_host.zig:37 fit; `fixed`: all of them or none).
    let streams = {
        let per = (tensorfold_glm::state::state_bytes(&engine.c, engine.s().cap, true)
            + 64 * 1024) as u64;
        let used = (engine.w().bytes + engine.arena().bytes()) as u64;
        let limit = engine.limit.bytes as u64;
        let room: u64 = if limit > used {
            (limit - used) / per
        } else {
            0
        };
        let n = (lanes_want.max(1) as u64).min(1 + room) as u32;
        if n < lanes_want && lanes_fixed {
            eprintln!(
                "glm: {lanes_want} streams of {}-token caches pass this Mac's {:.1} GB load limit ({}); {n} fit (lower --parallel or --context)",
                engine.s().cap,
                limit as f64 / 1e9,
                engine.limit.source(),
            );
            return 1;
        }
        n
    };

    // The slots and the backend (glm_host.zig:82-89), then the lane core
    // over glm::state's MAX_ROWS window.
    let slots = Slots::init(engine, streams);
    let n = slots.n();
    let backend: &'static mut GlmBackend<'static> =
        Box::leak(Box::new(GlmBackend::new(slots)));
    let backend_ptr = backend as *mut GlmBackend<'static>;
    let facts = backend.facts();
    let core_config = match tensorfold_lanes::config::Config::new(
        &facts,
        tensorfold_glm::state::MAX_ROWS as u32,
        tensorfold_glm::state::MAX_ROWS as u32 - 1,
    ) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let core_config: &'static tensorfold_lanes::config::Config =
        Box::leak(Box::new(core_config));
    let wall: &'static mut tensorfold_lanes::WallClock =
        Box::leak(Box::new(tensorfold_lanes::WallClock::default()));
    let backend_dyn: &'static mut dyn tensorfold_lanes::backend::Backend = backend;
    let clock: &'static mut dyn tensorfold_lanes::backend::Clock = wall;
    let core = tensorfold_lanes::engine::Engine::init(core_config, backend_dyn, clock);

    // The idle keepalive's tick closure on the engine's queue
    // (glm_host.zig:125's warm target).
    let warm_queue = engine.keepalive_queue();
    let warm = tensorfold_metal::keepalive::Target {
        queue: warm_queue,
        sets: Vec::new(),
    };
    let warm: std::sync::Arc<dyn Fn() + Send + Sync> = std::sync::Arc::new(move || {
        warm.tick();
    });

    // The prompt cache over the backend's own snapshots
    // (glm_host.zig:100-112 — the budget inside what the load limit read
    // at load leaves; rank 0's states only, a pair's rank 1 holds
    // copies by id). `cache_salt` is advertised exactly when that store is
    // attached, mirroring upstream `lane_host.zig:204-205`.
    let budget = {
        let want: u64 = (flags.prompt_cache_gib.unwrap_or(16.0) * (1u64 << 30) as f64) as u64;
        let used = (engine.w().bytes + engine.arena().bytes()) as u64;
        let limit = engine.limit.bytes as u64;
        if limit > used {
            want.min(limit - used)
        } else {
            0
        }
    };
    let mut host = tensorfold_lanes::LaneHost::new(core, tensorfold_engine::Info {
        lanes: n,
        context_window: window,
        prefill_step: engine.chunk_rows,
        greedy_only: true,
        cache_salt: budget > 0,
        ..tensorfold_engine::Info::default()
    })
    .with_keepalive(warm);
    if budget > 0 {
        let snaps = GlmSnaps { b: backend_ptr };
        let store = tensorfold_lanes::prompt_cache::Store::new(
            snaps,
            // glm_host.zig:66's cache_rules
            tensorfold_lanes::prompt_cache::Rules {
                lookahead: 1,
                planned: true,
                min_prompt: 0,
                ..tensorfold_lanes::prompt_cache::Rules::default()
            },
            budget,
        );
        host = host.with_cache(Box::new(store));
    }

    // The Sliding Weights learner with --slide: the GLM host's learner
    // lands with its own tranche (upstream arms none here — glm_host
    // sets no learner; the engine's `_learn` flag rides the load).
    let host = host.start();
    let engine_arc: std::sync::Arc<dyn tensorfold_engine::Engine> = host.clone();

    // The text and the server state (serve.zig:124's Server.init).
    let tokenizer = match Tokenizer::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let template = match tensorfold_core::ChatTemplate::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let config_json: serde_json::Value = match std::fs::read_to_string(dir.join("config.json")) {
        Ok(text) => serde_json::from_str(&text).unwrap_or(serde_json::Value::Null),
        Err(_) => serde_json::Value::Null,
    };
    let eos: Vec<u32> = eos_ids(&config_json, dir);
    let shown_sampling = shown_sampling(server_config.default_sampling.as_ref());
    let keep_warm_s = server_config.keep_warm_s;
    let mut state = tensorfold_server::AppState::new(server_config);
    state = state.with_engine(
        engine_arc,
        std::sync::Arc::new(tensorfold_server::Text::read(tokenizer, template, eos)),
    );
    if let Some(e) = state.speech_startup_error() {
        eprintln!("tensorfold: {}", e);
        return 1;
    }
    state = state.with_auth(auth);
    if let Some(code) = serve_startup_gate(&state, flags) {
        return code;
    }
    if let Some(graph) = &flags.slide_graph {
        state.config.slide_graph = Some(graph.clone());
        state.slide = tensorfold_server::slide_graph::Graph::init(Some(graph.clone()));
    }
    if keep_warm_s > 0 {
        if let Some(tick) = state.engine.as_ref().and_then(|e| e.keepalive()) {
            *state.keepalive.lock().unwrap() = Some(tensorfold_core::keepalive::Keepalive::start(
                tick,
                std::time::Duration::from_secs(keep_warm_s.max(0) as u64),
            ));
        }
    }
    let state = std::sync::Arc::new(state);
    if engine.chunk_rows > 0 {
        println!(
            "[tensorfold] prompt chunks of up to {} tokens, cut at replies {}+ tokens apart",
            commas(engine.chunk_rows as u64),
            state.chunk_plan.min_chunk,
        );
    }
    println!(
        "[tensorfold] GLM-5.3-Flash loaded in {:.1} s, context {window} tokens, {n} streams",
        load_started.elapsed().as_secs_f64(),
    );

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    runtime.block_on(async move {
        let addr: std::net::SocketAddr = match format!("{}:{}", flags.host, flags.port).parse() {
            Ok(a) => a,
            Err(_) => {
                eprintln!("tensorfold: cannot listen on {}:{}", flags.host, flags.port);
                return 1;
            }
        };
        let shown_name = state.config.model_ids[0].clone();
        let shown_host = flags.host.clone();
        let shown_drafts = if flags.no_drafts { "off" } else { "on" };
        let on_listen = Some(Box::new(move |port: u16| {
            println!(
                "[tensorfold] serving {} at http://{}:{}/v1 (sampling: {}; drafts: {}; context: {})",
                shown_name, shown_host, port, shown_sampling, shown_drafts, window,
            );
        }) as Box<dyn FnOnce(u16) + Send>);
        let state_for_stop = std::sync::Arc::clone(&state);
        match tensorfold_server::serve(state, addr, on_listen).await {
            Ok(()) => {
                if let Some(k) = state_for_stop.keepalive.lock().unwrap().as_mut() {
                    k.stop();
                }
                0
            }
            Err(err) => {
                eprintln!("tensorfold: {err}");
                1
            }
        }
    })
}


/// Whether the qwen3_5 checkpoint carries its own output head: no tied
/// embeddings and a hidden size beyond the 2B's (upstream metal.zig:251
/// qwen27Engine — the checks read the root and text_config objects, and
/// an unreadable config reads true).
#[cfg(target_os = "macos")]
fn qwen27_engine(dir: &std::path::Path) -> bool {
    const QWEN35_HIDDEN: i64 = 2048;
    let Ok(bytes) = std::fs::read_to_string(dir.join("config.json")) else {
        return true;
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&bytes) else {
        return true;
    };
    if !doc.is_object() {
        return true;
    }
    for o in [doc.clone(), doc.get("text_config").cloned().unwrap_or(serde_json::Value::Null)] {
        if !o.is_object() {
            continue;
        }
        if let Some(v) = o.get("tie_word_embeddings") {
            if v.as_bool() == Some(true) {
                return false;
            }
        }
        if let Some(v) = o.get("hidden_size") {
            if v.as_i64() == Some(QWEN35_HIDDEN) {
                return false;
            }
        }
    }
    true
}

/// Qwen3.8-27B on the serial host: DFlash2 drafts from --drafter, prompt
/// reuse, a resident weight set (upstream metal.zig:264 openQwen27).
#[cfg(target_os = "macos")]
fn serve_metal_qwen27(
    flags: &ServeFlags,
    dir: &std::path::Path,
    server_config: Config,
    auth: Auth,
) -> i32 {
    use tensorfold_qwen27::host::Qwen27Host;

    // The context: 32,768 by default, 1..=262,144 (metal.zig:270-274).
    let context: u32 = match flags.context {
        None => 32768,
        Some(c) if c > 0 && c <= 262144 => c as u32,
        Some(c) => {
            eprintln!(
                "tensorfold: --context {c} is outside Qwen3.8-27B's 1 to 262,144 tokens"
            );
            return 1;
        }
    };
    let load_started = std::time::Instant::now();

    // The host's open (qwen27_host.zig:178 open): the model's load, the
    // runner over one stream, the worker's start.
    let model = match tensorfold_qwen27::model::Model::load(&dir.to_string_lossy(), 128) {
        Ok(m) => m,
        Err(err) => {
            eprintln!(
                "tensorfold: the native Qwen3.8-27B engine cannot load {} ({err})",
                dir.display()
            );
            return 1;
        }
    };
    // The prompt-cache arm (qwen27_served.zig:517 enableCache) under
    // --prompt-cache-gib / --prompt-cache-over-cap; the host advertises the
    // capability fields once its store is attached.
    let cache = tensorfold_qwen27::host::CacheOptions {
        gib: flags.prompt_cache_gib,
        over_cap: flags.prompt_cache_over_cap,
        ..tensorfold_qwen27::host::CacheOptions::default()
    };
    let host = match Qwen27Host::open_with_cache(model, context, cache) {
        Ok(h) => h,
        Err(err) => {
            eprintln!(
                "tensorfold: the native Qwen3.8-27B engine cannot load {} ({err:?})",
                dir.display()
            );
            return 1;
        }
    };
    // The drafter with --drafter, when drafts are on (metal.zig:279-283).
    if !flags.no_drafts {
        if let Some(drafter) = &flags.drafter {
            let mode = match flags.drafter_bits {
                0 => tensorfold_qwen27::dflash::selector::Mode::Bf16Reference,
                4 => tensorfold_qwen27::dflash::selector::Mode::PreparedQ4Reference,
                other => {
                    eprintln!("tensorfold: --drafter-bits {other} is not 0 or 4");
                    return 1;
                }
            };
            if let Err(err) = host.enable_draft(&drafter.to_string_lossy(), mode) {
                eprintln!(
                    "tensorfold: the native Qwen3.8-27B drafter cannot load {} ({err:?})",
                    drafter.display()
                );
                return 1;
            }
        }
    }

    // The text and the server state (serve.zig:124's Server.init).
    let tokenizer = match Tokenizer::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let template = match tensorfold_core::ChatTemplate::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let config_json: serde_json::Value = match std::fs::read_to_string(dir.join("config.json")) {
        Ok(text) => serde_json::from_str(&text).unwrap_or(serde_json::Value::Null),
        Err(_) => serde_json::Value::Null,
    };
    let eos: Vec<u32> = eos_ids(&config_json, dir);
    let shown_sampling = shown_sampling(server_config.default_sampling.as_ref());
    let keep_warm_s = server_config.keep_warm_s;
    let mut state = tensorfold_server::AppState::new(server_config);
    state = state.with_engine(
        host.clone(),
        std::sync::Arc::new(tensorfold_server::Text::read(tokenizer, template, eos)),
    );
    if let Some(e) = state.speech_startup_error() {
        eprintln!("tensorfold: {}", e);
        return 1;
    }
    state = state.with_auth(auth);
    if let Some(code) = serve_startup_gate(&state, flags) {
        return code;
    }
    if keep_warm_s > 0 {
        if let Some(tick) = state.engine.as_ref().and_then(|e| e.keepalive()) {
            *state.keepalive.lock().unwrap() = Some(tensorfold_core::keepalive::Keepalive::start(
                tick,
                std::time::Duration::from_secs(keep_warm_s.max(0) as u64),
            ));
        }
    }
    let state = std::sync::Arc::new(state);
    println!(
        "[tensorfold] Qwen3.8-27B loaded in {:.1} s, context {context} tokens",
        load_started.elapsed().as_secs_f64(),
    );

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    runtime.block_on(async move {
        let addr: std::net::SocketAddr = match format!("{}:{}", flags.host, flags.port).parse() {
            Ok(a) => a,
            Err(_) => {
                eprintln!("tensorfold: cannot listen on {}:{}", flags.host, flags.port);
                return 1;
            }
        };
        let shown_name = state.config.model_ids[0].clone();
        let shown_host = flags.host.clone();
        let shown_drafts = if flags.no_drafts { "off" } else { "on" };
        let on_listen = Some(Box::new(move |port: u16| {
            println!(
                "[tensorfold] serving {} at http://{}:{}/v1 (sampling: {}; drafts: {}; context: {})",
                shown_name, shown_host, port, shown_sampling, shown_drafts, context,
            );
        }) as Box<dyn FnOnce(u16) + Send>);
        let state_for_stop = std::sync::Arc::clone(&state);
        match tensorfold_server::serve(state, addr, on_listen).await {
            Ok(()) => {
                if let Some(k) = state_for_stop.keepalive.lock().unwrap().as_mut() {
                    k.stop();
                }
                0
            }
            Err(err) => {
                eprintln!("tensorfold: {err}");
                1
            }
        }
    })
}

/// The nemotron_h host on macOS: the lane core over the Metal backend,
/// the lone GPU-round driver (the MTP head's confidence rounds), the
/// prompt cache under --prompt-cache-gib, the Sliding Weights learner
/// with --slide, and the idle keepalive on the model's queue.
///
/// Port of `zig/src/native/metal.zig:119-194`'s open path (the family
/// gate and the qwen35 dispatch live in run()).
#[cfg(target_os = "macos")]
fn serve_metal_nemotron(
    flags: &ServeFlags,
    dir: &std::path::Path,
    server_config: Config,
    auth: Auth,
) -> i32 {
    use tensorfold_lanes::lane_host::{LoneDriver, LoneFailure};
    use tensorfold_nemotron::backend::{Metal, MAX_LANES, MAX_WINDOW};
    use tensorfold_nemotron::backend::Options as BackendOptions;

    // --slide rewrites the model's own shards: a linked shard refuses,
    // upstream's words (metal.zig:136-142)
    if flags.slide {
        match tensorfold_core::shard_edit::linked(dir) {
            Ok(Some(name)) => {
                eprintln!(
                    "tensorfold: --slide rewrites the model's own files, and {name} in {} is a link to data another file shares (a Hugging Face cache's blob, or a hard link), so learning would change that file too: serve a copy made with `cp -cRL` (an APFS clone that follows links)",
                    dir.display()
                );
                return 1;
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("tensorfold: {err}");
                return 1;
            }
        }
    }

    // The window: the flag or the checkpoint's own max_position_embeddings
    // (metal.zig:118-124, modelContext's text_config-first rule).
    let native = model_context(dir);
    let window: i64 = flags.context.unwrap_or(native);
    if window < 0 || (native > 0 && window > native) {
        eprintln!(
            "tensorfold: --context {window} exceeds this model's {native}-token window"
        );
        return 1;
    }

    let lanes = flags.lanes().0.max(1);
    let drafts = !flags.no_drafts;
    let load_started = std::time::Instant::now();

    // The model (metal.zig:147): the config gate, the device, the shards.
    let model = match tensorfold_nemotron::model::Model::load(dir, drafts) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("tensorfold: the native engine cannot load {} ({err})", dir.display());
            return 1;
        }
    };
    let model: &'static mut tensorfold_nemotron::model::Model = Box::leak(Box::new(model));
    let gpu_name = model.gpu.device().name();
    let step = prefill_step(&gpu_name, model.gpu.device().max_working_set());
    let capacity: usize = if window > 0 { window as usize } else { 1 << 18 };
    let metal = match Metal::init(
        model,
        BackendOptions {
            capacity: capacity + MAX_LANES + 1,
            chunk: step,
            drafts,
            streams: lanes.max(2) as usize,
            // four rows a lane, so 32 and 64 sessions keep their drafts
            // (metal.zig:161)
            batch_rows: ((4 * lanes as usize).clamp(64, 128)),
            ..BackendOptions::default()
        },
    ) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    // The backend leaked: the core, the round clock and the lone driver
    // alias it (upstream metal.zig:154-176's same aliases), at disjoint
    // times — the core's step owns the backend, the clock reads its gpu
    // ms between rounds, the lone driver runs only when the core holds
    // no live stream (loneFits).
    let metal: &'static mut Metal<'static> = Box::leak(Box::new(metal));
    let metal_ptr = metal as *mut Metal<'static>;
    if metal.head.is_some() {
        if let Err(err) = tensorfold_nemotron::timing::measure(metal, dir) {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    }
    let rows: u32 = if metal.head.is_some() { MAX_WINDOW as u32 } else { 1 };
    let facts = metal.facts();
    let core_config = match tensorfold_lanes::config::Config::new(&facts, rows, rows - 1) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let core_config: &'static tensorfold_lanes::config::Config =
        Box::leak(Box::new(core_config));
    let context_window = window.unsigned_abs().min(u32::MAX as u64) as u32;
    // The round clock over the same backend (upstream metal.zig:167's
    // `.{ .b = h.metal }`); the Clock and Backend borrows meet at
    // disjoint times within the core's step.
    let clock_metal: &'static mut Metal<'static> = unsafe { &mut *metal_ptr };
    let round_clock: &'static mut tensorfold_nemotron::timing::RoundClock<'static, 'static> =
        Box::leak(Box::new(tensorfold_nemotron::timing::RoundClock::new(clock_metal)));
    let backend: &'static mut dyn tensorfold_lanes::backend::Backend = metal;
    let clock: &'static mut dyn tensorfold_lanes::backend::Clock = round_clock;
    let core = tensorfold_lanes::engine::Engine::init(core_config, backend, clock);

    // The idle keepalive's tick closure: one tiny commit on the model's
    // queue (metal.zig:179's warm target).
    let warm = tensorfold_metal::keepalive::Target {
        queue: model.queue.clone(),
        sets: Vec::new(),
    };
    let warm: std::sync::Arc<dyn Fn() + Send + Sync> = std::sync::Arc::new(move || {
        warm.tick();
    });

    // The lone GPU-round driver: a lone greedy drafted stream's rounds
    // until it finishes or hands over (metal.zig:68-79's Host.lone).
    let lone_metal: usize = metal_ptr as usize;
    let lone = LoneDriver {
        sampled: false,
        plain: false,
        logprobs: false,
        structures: false,
        images: true,
        min_budget: 0,
        resumes: false,
        run: Box::new(move |s, hooks| {
            // Safety: the leaked backend; the driver runs only when the
            // core holds no live stream (loneFits' gate). The pointer
            // rides a usize: the raw Metal pointer is not Send, the
            // serve path's leaked backend outlives the host.
            let metal: &'static mut Metal<'static> =
                unsafe { &mut *(lone_metal as *mut Metal<'static>) };
            let mut committed = |_: *mut core::ffi::c_void| (hooks.committed)();
            let mut yield_now = |_: *mut core::ffi::c_void| (hooks.yield_now)();
            match tensorfold_nemotron::gpu_round::run(
                metal,
                s,
                tensorfold_nemotron::gpu_round_api::Options {
                    depth: 8,
                    ..tensorfold_nemotron::gpu_round_api::Options::default()
                },
                tensorfold_nemotron::gpu_round_api::Hooks {
                    ctx: std::ptr::null_mut(),
                    committed: &mut committed,
                    yield_now: &mut yield_now,
                },
            ) {
                Ok(r) => Ok(r.paused),
                Err(err) => {
                    if matches!(err, tensorfold_nemotron::error::Error::Cancelled) {
                        Err(LoneFailure::Cancelled)
                    } else {
                        Err(LoneFailure::Failed(err.to_string()))
                    }
                }
            }
        }),
    };

    // The prompt cache under --prompt-cache-gib: the budget, then the
    // store over the Metal snapshots bridge (metal.zig:163-176), and the
    // learned states under --learn (metal.zig:178-188): the identity's
    // open, the admission floor, the store's observation. The cache arms
    // first — the imprint rides it.
    let spare = model
        .gpu
        .device()
        .max_working_set()
        .saturating_sub(crate::cache_fit::footprint().unwrap_or(0))
        .saturating_sub(8 << 30)
        .min(16 << 30);
    let budget = match crate::cache_fit::budget(
        flags.prompt_cache_gib,
        flags.prompt_cache_over_cap,
        spare,
    ) {
        Ok(plan) => plan.budget_bytes,
        Err(why) => {
            eprintln!("tensorfold: {why}");
            return 1;
        }
    };
    // the learned identity and its imprint, under --learn
    let imprint = if flags.learn {
        let root = flags
            .learn_dir
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from("learned-prompts"));
        // Safety: the leaked backend aliased through the raw pointer for
        // the probe's prompt passes (the same disjoint-times discipline
        // the clock and lone driver ride; this runs before the worker
        // starts).
        let probe_metal: &'static mut tensorfold_nemotron::backend::Metal<'static> =
            unsafe { &mut *metal_ptr };
        let identity = tensorfold_nemotron::metal_host::learned_identity(dir, probe_metal);
        match identity {
            Some(identity) => {
                let cap = (flags.learn_gib.max(0.0) * (1u64 << 30) as f64) as u64;
                match tensorfold_lanes::prompt_imprint::Imprint::open(
                    &root.to_string_lossy(),
                    identity,
                    cap,
                ) {
                    Ok(mut imprint) => {
                        imprint.admission.floor =
                            (flags.learn_min_free_gib.max(0.0) * (1u64 << 30) as f64) as u64;
                        eprintln!(
                            "[tensorfold] nemotron: learned prompt states in {} ({} known, {} of {} MiB)",
                            imprint.dir,
                            imprint.metas.len(),
                            imprint.total() >> 20,
                            cap >> 20
                        );
                        Some(imprint)
                    }
                    Err(err) => {
                        eprintln!("tensorfold: the learned directory cannot be made ({err:?})");
                        return 1;
                    }
                }
            }
            None => {
                eprintln!("tensorfold: the learned identity cannot be read");
                return 1;
            }
        }
    } else {
        None
    };
    let cache_armed = budget > 0 || imprint.is_some();
    let mut host = tensorfold_lanes::LaneHost::new(core, tensorfold_engine::Info {
        lanes,
        context_window,
        prefill_step: step as u32,
        cache_salt: cache_armed,
        ..tensorfold_engine::Info::default()
    })
    .with_lone(lone)
    .with_keepalive(warm);
    if budget > 0 {
        let snaps = tensorfold_nemotron::metal_host::MetalSnaps { b: metal_ptr };
        let mut store = tensorfold_lanes::prompt_cache::Store::new(
            snaps,
            tensorfold_lanes::prompt_cache::Rules {
                lookahead: 1,
                planned: true,
                ..tensorfold_lanes::prompt_cache::Rules::default()
            },
            budget,
        );
        if let Some(imprint) = imprint {
            store = store.with_imprint(imprint);
        }
        host = host.with_cache(Box::new(store));
        println!(
            "[tensorfold] prompt cache: {} of {} MiB planned",
            budget >> 20,
            spare >> 20
        );
    } else if let Some(imprint) = imprint {
        // upstream arms the store before the imprint; a zero-budget store
        // carries the imprint's reads alone (metal.zig:175's order holds:
        // the store's `imprint` observation is the wiring)
        let snaps = tensorfold_nemotron::metal_host::MetalSnaps { b: metal_ptr };
        let store = tensorfold_lanes::prompt_cache::Store::new(
            snaps,
            tensorfold_lanes::prompt_cache::Rules {
                lookahead: 1,
                planned: true,
                ..tensorfold_lanes::prompt_cache::Rules::default()
            },
            0,
        )
        .with_imprint(imprint);
        host = host.with_cache(Box::new(store));
    }

    // The Sliding Weights learner with --slide (metal.zig:182-190).
    if flags.slide {
        // Safety: the same leaked backend, aliased through the raw
        // pointer like the clock and the lone driver (the learner runs
        // on the engine thread, at disjoint times from the core's step).
        let adapter = unsafe {
            tensorfold_nemotron::slide_engine::SlideAdapter::new(&mut *metal_ptr)
        };
        host = host.with_learner(Box::new(adapter));
    }

    let host = host.start();
    let engine: std::sync::Arc<dyn tensorfold_engine::Engine> = host.clone();

    // The text and the server state (serve.zig:124's Server.init).
    let tokenizer = match Tokenizer::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let template = match tensorfold_core::ChatTemplate::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let config_json: serde_json::Value = match std::fs::read_to_string(dir.join("config.json")) {
        Ok(text) => serde_json::from_str(&text).unwrap_or(serde_json::Value::Null),
        Err(_) => serde_json::Value::Null,
    };
    let eos: Vec<u32> = eos_ids(&config_json, dir);
    let shown_sampling = shown_sampling(server_config.default_sampling.as_ref());
    let keep_warm_s = server_config.keep_warm_s;
    let mut state = tensorfold_server::AppState::new(server_config);
    state = state.with_engine(engine, std::sync::Arc::new(tensorfold_server::Text::read(
        tokenizer, template, eos,
    )));
    if let Some(e) = state.speech_startup_error() {
        eprintln!("tensorfold: {}", e);
        return 1;
    }
    state = state.with_auth(auth);
    if let Some(code) = serve_startup_gate(&state, flags) {
        return code;
    }
    // The Folded Memory engine-thread operations (engine.memoryOp).
    state = state.with_memory(std::sync::Arc::new(HostMemory(host.clone())));
    // The slide graph's file (server.zig:55's slide_graph config).
    if let Some(graph) = &flags.slide_graph {
        state.config.slide_graph = Some(graph.clone());
        state.slide = tensorfold_server::slide_graph::Graph::init(Some(graph.clone()));
    }
    // The idle keepalive, armed by --keep-warm when the engine has a
    // queue target (server.zig:93).
    if keep_warm_s > 0 {
        if let Some(tick) = state.engine.as_ref().and_then(|e| e.keepalive()) {
            *state.keepalive.lock().unwrap() = Some(tensorfold_core::keepalive::Keepalive::start(
                tick,
                std::time::Duration::from_secs(keep_warm_s.max(0) as u64),
            ));
        }
    }
    let state = std::sync::Arc::new(state);
    if step > 0 {
        println!(
            "[tensorfold] prompt chunks of up to {} tokens, cut at replies {}+ tokens apart",
            commas(step as u64),
            state.chunk_plan.min_chunk,
        );
    }
    // The loaded line (upstream metal.zig prints nothing at load; the
    // serving line carries the load time).
    let _ = load_started;

    // The HTTP server: tokio's runtime, the listener, the routes (ADR-004).
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    runtime.block_on(async move {
        let addr: std::net::SocketAddr = match format!("{}:{}", flags.host, flags.port).parse() {
            Ok(a) => a,
            Err(_) => {
                eprintln!("tensorfold: cannot listen on {}:{}", flags.host, flags.port);
                return 1;
            }
        };
        let shown_name = state.config.model_ids[0].clone();
        let shown_host = flags.host.clone();
        let shown_drafts = if flags.no_drafts { "off" } else { "on" };
        let on_listen = Some(Box::new(move |port: u16| {
            println!(
                "[tensorfold] serving {} at http://{}:{}/v1 (sampling: {}; drafts: {}; context: {})",
                shown_name, shown_host, port, shown_sampling, shown_drafts, context_window,
            );
        }) as Box<dyn FnOnce(u16) + Send>);
        let state_for_stop = std::sync::Arc::clone(&state);
        match tensorfold_server::serve(state, addr, on_listen).await {
            Ok(()) => {
                // the keepalive stops before the engine's queue goes
                // away (server.zig:120)
                if let Some(k) = state_for_stop.keepalive.lock().unwrap().as_mut() {
                    k.stop();
                }
                // a stop, not a crash: requests still open are not quarantined
                #[cfg(unix)]
                if let Some(j) = &state_for_stop.config.journal {
                    j.lock().unwrap().stopped();
                }
                0
            }
            Err(err) => {
                eprintln!("tensorfold: {err}");
                1
            }
        }
    })
}

/// Python's prompt chunk: 8,192 rows with tensor units (an M5 or newer)
/// where memory allows, else its 2,048 (upstream metal.zig:63
/// prefillStep).
#[cfg(target_os = "macos")]
fn prefill_step(device_name: &str, working_set: u64) -> usize {
    let m_gen = device_generation(device_name).unwrap_or(0);
    if m_gen >= 5 && working_set >= 48 << 30 {
        8192
    } else {
        2048
    }
}

/// The M generation in a Metal device name ("Apple M5 Max": 5) (upstream
/// metal.zig:54 generation).
#[cfg(target_os = "macos")]
fn device_generation(name: &str) -> Option<u32> {
    let mut words = name.split(' ');
    let first = words.next()?;
    if !first.eq_ignore_ascii_case("apple") {
        return None;
    }
    let word = words.next()?;
    if word.len() < 2 || !word.as_bytes()[0].eq_ignore_ascii_case(&b'm') {
        return None;
    }
    let m_gen: u32 = word[1..].parse().ok()?;
    if m_gen >= 1 {
        Some(m_gen)
    } else {
        None
    }
}

/// The model's window (config.json's max_position_embeddings,
/// text_config's first), 0 when it names none (upstream metal.zig:48
/// modelContext).
#[cfg(target_os = "macos")]
pub(crate) fn model_context_public(dir: &std::path::Path) -> i64 {
    model_context(dir)
}

#[cfg(target_os = "macos")]
fn model_context(dir: &std::path::Path) -> i64 {
    let Ok(bytes) = std::fs::read_to_string(dir.join("config.json")) else {
        return 0;
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&bytes) else {
        return 0;
    };
    if !doc.is_object() {
        return 0;
    }
    let text = match doc.get("text_config") {
        Some(t) if t.is_object() => t,
        _ => &doc,
    };
    for key in ["max_position_embeddings"] {
        let Some(limit) = text.get(key).or_else(|| doc.get(key)) else {
            continue;
        };
        if let Some(n) = limit.as_i64() {
            if n > 0 {
                return n;
            }
        }
    }
    0
}

/// The model's end ids plus the tokenizer's chat end, when both are declared.
///
/// Port of `hf_text.zig:126  fn eosIds` — the first holder of the model config's
/// eos_token_id that yields ids (the root's, else text_config's), then the
/// tokenizer config's eos_token through the special tokens, deduplicated.
pub(crate) fn eos_ids_public(model_config: &serde_json::Value, dir: &std::path::Path) -> Vec<u32> {
    eos_ids(model_config, dir)
}

fn eos_ids(model_config: &serde_json::Value, dir: &std::path::Path) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let holders = [
        model_config.get("eos_token_id"),
        model_config
            .get("text_config")
            .and_then(|tc| tc.get("eos_token_id")),
    ];
    for holder in holders {
        let Some(v) = holder else { continue };
        match v {
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_u64() {
                    out.push(i as u32);
                }
            }
            serde_json::Value::Array(list) => {
                for x in list {
                    if let Some(i) = x.as_u64() {
                        out.push(i as u32);
                    }
                }
            }
            _ => {}
        }
        if !out.is_empty() {
            break;
        }
    }
    // The tokenizer config's eos_token (a string, or an object with `content`),
    // resolved through the special tokens.
    if let Ok(text) = std::fs::read_to_string(dir.join("tokenizer_config.json")) {
        if let Ok(tc) = serde_json::from_str::<serde_json::Value>(&text) {
            let piece = match tc.get("eos_token") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(serde_json::Value::Object(o)) => o
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string(),
                _ => String::new(),
            };
            if !piece.is_empty() {
                if let Ok(tokenizer) = Tokenizer::open(dir) {
                    if let Some(id) = tokenizer.special_token_id(&piece) {
                        if !out.contains(&id) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }
    out
}

/// The family's defaults, generation_config.json's sampling, then the serve
/// flags (family_sampling.resolve; main.zig:323-326).
fn sampling_flags(flags: &ServeFlags) -> tensorfold_server::family_sampling::Flags {
    tensorfold_server::family_sampling::Flags {
        temperature: flags.temperature,
        top_p: flags.top_p,
        top_k: flags.top_k.map(i64::from),
        min_p: flags.min_p,
    }
}

fn default_sampling(
    flags: &ServeFlags,
    model_type: &str,
    generation_config: Option<&str>,
) -> Option<serde_json::Value> {
    tensorfold_server::family_sampling::resolve(
        model_type,
        generation_config,
        sampling_flags(flags),
    )
}

/// The serving line's sampling (serve.zig:178-196): greedy, or each
/// default as ``name value``.
fn shown_sampling(sampling: Option<&serde_json::Value>) -> String {
    let Some(Value::Object(obj)) = sampling else {
        return "greedy".into();
    };
    let temp = obj
        .get("temperature")
        .and_then(|t| t.as_f64())
        .unwrap_or(0.0);
    if temp <= 0.0 {
        return "greedy".into();
    }
    let parts: Vec<String> = obj
        .iter()
        .map(|(k, v)| match v {
            Value::Number(n) => format!(
                "{k} {}",
                n.as_f64()
                    .map(tensorfold_server::pyrepr::float_repr)
                    .unwrap_or_else(|| n.to_string())
            ),
            _ => format!("{k} ?"),
        })
        .collect();
    parts.join(", ")
}

/// Thousands commas (live.zig:46's `commas`).
fn commas(n: u64) -> String {
    let text = n.to_string();
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(bytes.len() + bytes.len() / 3);
    for (i, ch) in text.char_indices() {
        if i > 0 && (text.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// SIGHUP's request flag (auth.zig:9's `reload_requested`), set from the
/// signal handler — the store rereads the key file on its next check.
extern "C" fn on_hangup(_sig: i32) {
    tensorfold_server::auth::RELOAD_REQUESTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Upstream: `installHangup` (auth.zig:16).
fn install_hangup() {
    const SIGHUP: i32 = 1;
    // SAFETY: the handler only sets an atomic flag — async-signal-safe.
    unsafe {
        let handler = on_hangup as extern "C" fn(i32);
        signal(SIGHUP, handler as usize);
    }
}

unsafe extern "C" {
    fn signal(signum: i32, handler: usize) -> usize;
}

/// Upstream `auth.loopback`: whether the host is a loopback address, the check behind
/// the open-server warning at serve.zig:91.
fn is_loopback(host: &str) -> bool {
    host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]"
}

/// The nemotron_h host on Linux (native/cuda.zig's openWith + Host's
/// serve): the memory plan, the family open, the lane host — then the
/// same server wiring the Metal family's path runs.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn serve_linux_cuda(
    flags: &ServeFlags,
    dir: &std::path::Path,
    config: &ModelConfig,
    server_config: Config,
    auth: Auth,
) -> i32 {
    let load_started = std::time::Instant::now();

    // The text (the same rule as the Metal path): the tokenizer, the
    // chat template and the eos ids from the checkpoint's configs.
    let tokenizer = match Tokenizer::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {}", err);
            return 1;
        }
    };
    let template = match tensorfold_core::ChatTemplate::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {}", err);
            return 1;
        }
    };
    let eos: Vec<u32> = eos_ids(&config.json, dir);

    // The memory plan and the family open (native/cuda.zig:306's
    // openWith), every refusal in upstream's words.
    let mut problem = String::new();
    let opened = match crate::serve_cuda::open(
        flags,
        dir,
        !flags.no_drafts,
        &mut problem,
    ) {
        Some(o) => o,
        None => {
            eprintln!("tensorfold: {}", problem);
            return 1;
        }
    };
    // The startup line (h.startup, cuda.zig:378): upstream's own
    // memory plan the server logs at load.
    eprintln!("[tensorfold] {}", opened.startup);

    let context_window = opened.context_window;
    let engine = opened.engine;
    let step = opened.prefill_step;

    // The server state with the engine and its text wired.
    let text = std::sync::Arc::new(tensorfold_server::Text::read(
        tokenizer, template, eos,
    ));
    let shown_sampling = shown_sampling(server_config.default_sampling.as_ref());
    let keep_warm_s = server_config.keep_warm_s;
    let mut state = AppState::new(server_config);
    state = state.with_engine(engine, text);
    if let Some(e) = state.speech_startup_error() {
        eprintln!("tensorfold: {}", e);
        return 1;
    }
    state = state.with_auth(auth);
    if let Some(code) = serve_startup_gate(&state, flags) {
        return code;
    }
    // The idle keepalive, armed by --keep-warm when the engine has a
    // queue target (server.zig:93).
    if keep_warm_s > 0 {
        if let Some(tick) = state.engine.as_ref().and_then(|e| e.keepalive()) {
            *state.keepalive.lock().unwrap() = Some(tensorfold_core::keepalive::Keepalive::start(
                tick,
                std::time::Duration::from_secs(keep_warm_s.max(0) as u64),
            ));
        }
    }
    let state = std::sync::Arc::new(state);
    // The chunk-plan line (server.zig:114).
    if step > 0 {
        println!(
            "[tensorfold] prompt chunks of up to {} tokens, cut at replies {}+ tokens apart",
            commas(step as u64),
            state.chunk_plan.min_chunk,
        );
    }

    // The HTTP server: the same wiring as the Metal path.
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("tensorfold: {}", err);
            return 1;
        }
    };
    let host_addr = flags.host.clone();
    let port = flags.port;
    runtime.block_on(async move {
        let addr: std::net::SocketAddr = match format!("{}:{}", host_addr, port).parse() {
            Ok(a) => a,
            Err(_) => {
                eprintln!("tensorfold: cannot listen on {}:{}", host_addr, port);
                return 1;
            }
        };
        let shown_name = state.config.model_ids[0].clone();
        let shown_host = host_addr.clone();
        let shown_drafts = if flags.no_drafts { "off" } else { "on" };
        let loaded = load_started.elapsed().as_secs_f64();
        let on_listen = Some(Box::new(move |listen_port: u16| {
            println!(
                "[tensorfold] serving {} at http://{}:{}/v1 (sampling: {}; drafts: {}; context: {}; loaded in {:.1}s)",
                shown_name,
                shown_host,
                listen_port,
                shown_sampling,
                shown_drafts,
                context_window,
                loaded,
            );
        }) as Box<dyn FnOnce(u16) + Send>);
        let state_for_stop = std::sync::Arc::clone(&state);
        match tensorfold_server::serve(state, addr, on_listen).await {
            Ok(()) => {
                // the keepalive stops before the engine's queue goes
                // away (server.zig:120)
                if let Some(k) = state_for_stop.keepalive.lock().unwrap().as_mut() {
                    k.stop();
                }
                // a stop, not a crash: requests still open are not quarantined
                #[cfg(unix)]
                if let Some(j) = &state_for_stop.config.journal {
                    j.lock().unwrap().stopped();
                }
                0
            }
            Err(err) => {
                eprintln!("tensorfold: {}", err);
                1
            }
        }
    })
}

/// The server's Folded Memory seam over the lane host's engine-thread
/// `memory_op` (upstream `engine.memoryOp`).
struct HostMemory(std::sync::Arc<tensorfold_lanes::LaneHost>);

impl tensorfold_server::slide_memory::MemoryOps for HostMemory {
    fn memory_op(
        &self,
        op: &tensorfold_core::memory_api::MemoryOp<'_>,
    ) -> tensorfold_core::memory_api::MemoryResult {
        self.0.memory_op(op)
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    fn temp_file(name: &str, text: &str, mode: u32) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-serve-config-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let path = dir.join("serve.toml");
        std::fs::write(&path, text).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        }
        #[cfg(not(unix))]
        let _ = mode;
        path
    }

    /// Upstream: `cli_config_test.zig:153  test "serve --config: the file's model yields to the command line's, and its flags come first"` (through the serve entry's expansion).
    #[test]
    fn serve_config_file_flags_come_first_and_the_command_line_wins() {
        let path = temp_file(
            "precedence",
            "port = 9000\nmax_tokens = 123\nmodel = \"file/model\"\nalias = [\"a\"]\nallowed-host = [\"file.test\"]\n",
            0o600,
        );
        let path_text = path.to_string_lossy().into_owned();
        let argv: Vec<String> = ["--config", &path_text, "cli/model", "--port", "8081"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let expanded = expand_config_args(&argv).unwrap();
        let at_model = expanded.iter().position(|s| s == "cli/model").unwrap();
        let at_port_file = expanded.iter().position(|s| s == "--port=9000").unwrap();
        let at_port_cli = expanded.iter().position(|s| s == "--port").unwrap();
        let at_alias = expanded.iter().position(|s| s == "--alias=a").unwrap();
        let at_host = expanded
            .iter()
            .position(|s| s == "--allowed-host=file.test")
            .unwrap();
        assert!(at_port_file < at_model);
        assert!(at_alias < at_port_cli);
        assert!(at_host < at_model || at_host < at_port_cli);
        assert!(at_port_cli > at_port_file);
        assert_eq!(expanded[at_port_cli + 1], "8081");
        assert!(!expanded.iter().any(|s| s == "file/model"));
        assert!(!expanded.iter().any(|s| s == "--config" || s == &path_text));
        // clap itself reads the expanded argv with the command line winning.
        #[derive(clap::Parser)]
        struct Wrap {
            #[arg(hide = true)]
            model: Option<String>,
            #[command(flatten)]
            flags: ServeFlags,
        }
        let flags = Wrap::parse_from(
            std::iter::once("serve".to_string()).chain(expanded.clone()),
        )
        .flags;
        assert_eq!(flags.port, 8081);
        assert_eq!(flags.max_tokens, 123);
        assert_eq!(flags.allowed_host, vec!["file.test".to_string()]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Upstream: `cli_config_test.zig:82  test "serve --config: each kind of flag takes its values and refuses the rest by line"` (the refusal and the note).
    #[test]
    fn serve_config_bad_or_unsafe_file_is_refused_with_its_message() {
        let path = temp_file("bad", "port = \"not a number\"\n", 0o600);
        let path_text = path.to_string_lossy().into_owned();
        let argv: Vec<String> = ["m", "--config", &path_text]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let err = expand_config_args(&argv).unwrap_err();
        assert!(err.contains("line 1"), "{err}");
        assert!(err.contains("--port"), "{err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());

        let shared = temp_file("shared", "port = 1\n", 0o666);
        let shared_text = shared.to_string_lossy().into_owned();
        let argv: Vec<String> = ["m", "--config", &shared_text]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let err = expand_config_args(&argv).unwrap_err();
        assert!(err.contains("can be written by other users"), "{err}");
        let _ = std::fs::remove_dir_all(shared.parent().unwrap());
    }

    /// Port-added: with no `--config` the arguments pass through unchanged.
    #[test]
    fn serve_args_without_config_pass_through_unchanged() {
        let argv: Vec<String> = ["m", "--port", "1234", "--dashboard"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(expand_config_args(&argv).unwrap(), argv);
    }

    /// Port-added: `--cache-salt-per-key` parses onto `ServeFlags`, maps into
    /// `Config::cache_salt_per_key` (upstream `serve.zig:247` /
    /// `server_config.zig:58`), and the config file spelling
    /// `cache_salt_per_key` expands to the same switch (`cli.zig:71/425`).
    #[test]
    fn serve_cache_salt_per_key_flag_maps_to_config_and_toml() {
        #[derive(clap::Parser)]
        struct Wrap {
            #[arg(hide = true)]
            model: Option<String>,
            #[command(flatten)]
            flags: ServeFlags,
        }
        let plain = Wrap::parse_from(["serve", "m"]).flags;
        assert!(!plain.cache_salt_per_key);
        let mut config = Config::new("m".into());
        apply_cache_salt(&plain, &mut config);
        assert!(!config.cache_salt_per_key);
        let on = Wrap::parse_from(["serve", "--cache-salt-per-key", "m"]).flags;
        assert!(on.cache_salt_per_key);
        apply_cache_salt(&on, &mut config);
        assert!(config.cache_salt_per_key);

        let path = temp_file("cache-salt", "cache_salt_per_key = true\n", 0o600);
        let path_text = path.to_string_lossy().into_owned();
        let argv: Vec<String> = ["m", "--config", &path_text]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let expanded = expand_config_args(&argv).unwrap();
        assert!(expanded.iter().any(|s| s == "--cache-salt-per-key"));
        let parsed = Wrap::parse_from(std::iter::once("serve".to_string()).chain(expanded)).flags;
        assert!(parsed.cache_salt_per_key);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Port-added: the startup checks (`serve.zig:301` capability refusal,
    /// `serve.zig:306` no-API-keys notice) over the built server state.
    #[test]
    fn serve_cache_salt_startup_checks_capability_and_keyless_state() {
        let mut config = Config::new("m".into());
        config.cache_salt_per_key = true;
        let unsupported = AppState::new(config.clone()).with_engine_info(tensorfold_engine::Info {
            name: "qwen27".into(),
            ..tensorfold_engine::Info::default()
        });
        assert_eq!(cache_salt_startup(&unsupported), Err(2));
        let capable = AppState::new(config.clone()).with_engine_info(tensorfold_engine::Info {
            name: "lanes".into(),
            cache_salt: true,
            ..tensorfold_engine::Info::default()
        });
        assert_eq!(cache_salt_startup(&capable), Ok(()));
        let keyed = AppState::new(config)
            .with_auth(Auth::init(&["sk-one".to_string()], "", None, false).expect("auth"));
        let keyed = keyed.with_engine_info(tensorfold_engine::Info {
            name: "lanes".into(),
            cache_salt: true,
            ..tensorfold_engine::Info::default()
        });
        assert_eq!(cache_salt_startup(&keyed), Ok(()));
        // Flag off: neither refusal nor notice, even on an unsupported engine.
        let off =
            AppState::new(Config::new("m".into())).with_engine_info(tensorfold_engine::Info {
                name: "qwen27".into(),
                ..tensorfold_engine::Info::default()
            });
        assert_eq!(cache_salt_startup(&off), Ok(()));
    }

    /// Port-added: `--loop-guard-stop` and `--check-request FILE` parse onto
    /// `ServeFlags`, `--loop-guard-stop` implies `Config::loop_guard` and sets
    /// `Config::loop_stop` (upstream `serve.zig:224-225`), and the startup
    /// gate refuses loop guard before cache salt and before `--check-request`.
    #[test]
    fn serve_loop_guard_stop_and_check_request_flags_and_startup_gate_order() {
        #[derive(clap::Parser)]
        struct Wrap {
            #[arg(hide = true)]
            model: Option<String>,
            #[command(flatten)]
            flags: ServeFlags,
        }
        let plain = Wrap::parse_from(["serve", "m"]).flags;
        assert!(!plain.loop_guard_stop);
        assert!(plain.check_request.is_none());
        let stop = Wrap::parse_from(["serve", "--loop-guard-stop", "m"]).flags;
        assert!(stop.loop_guard_stop && !stop.loop_guard);
        let checked =
            Wrap::parse_from(["serve", "--check-request", "body.json", "m"]).flags;
        assert_eq!(checked.check_request.as_deref(), Some(std::path::Path::new("body.json")));
        let mut config = Config::new("m".into());
        config.loop_guard = stop.loop_guard || stop.loop_guard_stop;
        config.loop_stop = stop.loop_guard_stop;
        assert!(config.loop_guard && config.loop_stop);
        let plain_config = Config::new("m".into());
        assert!(!plain_config.loop_guard && !plain_config.loop_stop);

        // Loop-guard refusal first (serve.zig:297), then cache-salt (301),
        // then the check-request host dry run (305) and never a listener.
        let mut config = Config::new("m".into());
        config.loop_guard = true;
        config.cache_salt_per_key = true;
        let unsupported = AppState::new(config.clone()).with_engine_info(
            tensorfold_engine::Info {
                name: "qwen27".into(),
                ..tensorfold_engine::Info::default()
            },
        );
        let mut flags = Wrap::parse_from(["serve", "--loop-guard-stop", "m"]).flags;
        flags.check_request = Some(PathBuf::from("/nonexistent/check-json-body"));
        assert_eq!(loop_guard_startup(&unsupported, flags.loop_guard_stop), Err(2));
        assert_eq!(serve_startup_gate(&unsupported, &flags), Some(2));

        // Loop guard supported, cache salt unsupported: the cache-salt refusal
        // still precedes check-request (which would otherwise exit 1).
        let lane_guard = AppState::new(config.clone()).with_engine_info(
            tensorfold_engine::Info {
                name: "lanes".into(),
                loop_guard: true,
                ..tensorfold_engine::Info::default()
            },
        );
        assert_eq!(loop_guard_startup(&lane_guard, true), Ok(()));
        assert_eq!(serve_startup_gate(&lane_guard, &flags), Some(2));

        // Both capabilities supported: the check-request host path runs the
        // missing file and returns its 1 without opening a listener.
        let capable = AppState::new(config).with_engine_info(tensorfold_engine::Info {
            name: "lanes".into(),
            loop_guard: true,
            cache_salt: true,
            ..tensorfold_engine::Info::default()
        });
        assert_eq!(serve_startup_gate(&capable, &flags), Some(1));
        flags.check_request = None;
        assert_eq!(serve_startup_gate(&capable, &flags), None);
    }
}

/// Port-added: --confidential parses onto ServeFlags and maps the kept-content
/// flags the process refusal reads.
#[test]
fn serve_confidential_flag_parses_and_maps_to_the_refusal_inputs() {
    use clap::Parser as _;
    #[derive(clap::Parser)]
    struct Wrap {
        #[arg(hide = true)]
        model: Option<String>,
        #[command(flatten)]
        flags: ServeFlags,
    }
    let flags = Wrap::parse_from(["serve", "--confidential", "m"]).flags;
    assert!(flags.confidential);
    let args = confidential_args(&flags);
    assert!(args.confidential);
    assert_eq!(
        tensorfold_server::confidential::kept(&args),
        None
    );
    let mut kept = Wrap::parse_from(["serve", "--confidential", "--slide", "m"]).flags;
    kept.confidential = true;
    assert_eq!(
        tensorfold_server::confidential::refusal(
            &confidential_args(&kept),
            &std::collections::BTreeMap::new()
        )
        .as_deref(),
        Some("--confidential refuses --slide: it keeps, sends or fetches request content")
    );
    let mut learning = flags;
    learning.learn_dir = Some(PathBuf::from("/tmp/learn"));
    assert_eq!(
        tensorfold_server::confidential::kept(&confidential_args(&learning)),
        Some("--prompt-cache-disk or --learn-conversations")
    );
}

/// Port-added: --instruct-sampling parses onto ServeFlags, and default_sampling
/// layers the family's defaults under generation_config.json and the flags.
#[test]
fn serve_instruct_sampling_flag_and_default_sampling_use_family_sampling() {
    use clap::Parser as _;
    #[derive(clap::Parser)]
    struct Wrap {
        #[arg(hide = true)]
        model: Option<String>,
        #[command(flatten)]
        flags: ServeFlags,
    }
    let flags = Wrap::parse_from(["serve", "--instruct-sampling", "card", "m"]).flags;
    assert_eq!(flags.instruct_sampling.as_deref(), Some("card"));
    let flags = Wrap::parse_from([
        "serve",
        "--temperature",
        "0.3",
        "--top-k",
        "20",
        "m",
    ])
    .flags;
    let sampling =
        default_sampling(&flags, "deepseek_v41", Some(r#"{"temperature":0.6}"#)).unwrap();
    assert_eq!(sampling["temperature"], serde_json::json!(0.3));
    assert_eq!(sampling["top_p"], serde_json::json!(1.0));
    assert_eq!(sampling["top_k"], serde_json::json!(20));
    let plain = Wrap::parse_from(["serve", "m"]).flags;
    assert!(default_sampling(&plain, "glm5_next", None).is_none());
}

/// Port-added: `--host-kv-pages` parses onto `ServeFlags`, and the host paged
/// serve configuration (`native/qwen35.zig:118-135`, `:184-196`) plans its
/// page geometry and paged cache arm while refusing live paged serving.
#[cfg(target_os = "macos")]
#[test]
fn serve_host_kv_pages_flag_plans_the_qwen35_host_paged_flow() {
    use clap::Parser as _;
    #[derive(clap::Parser)]
    struct Wrap {
        #[arg(hide = true)]
        model: Option<String>,
        #[command(flatten)]
        flags: ServeFlags,
    }
    let plain = Wrap::parse_from(["serve", "m"]).flags;
    assert!(!plain.host_kv_pages);
    let flags = Wrap::parse_from(["serve", "--host-kv-pages", "m"]).flags;
    assert!(flags.host_kv_pages);

    let gib = 1u64 << 30;
    let total = 64 * gib;
    let loaded = 4 * gib;
    let room = tensorfold_qwen35::paged::host_plan_room(Some(total), Some(loaded), None, 48 * gib);
    let config = tensorfold_qwen35::paged::host_paged_config(
        room,
        2,
        false,
        512,
        tensorfold_qwen35::backend::Options::DEFAULT_CHUNK,
        total,
        loaded,
        Some(4.0),
        false,
    )
    .expect("roomy host paged plan");
    assert!(config.plan.lanes >= 2);
    assert!(config.plan.pages > 0);
    assert_eq!(
        config.later,
        u64::from(config.plan.lanes) * tensorfold_qwen35::state::paged_fixed_bytes()
    );
    assert!(config.cache_arm.is_some());
    let line = host_kv_pages_line(&config);
    assert!(line.contains("--host-kv-pages: host page plan ready"));
    assert!(line.contains("the live Metal backend still executes contiguous caches"));
    assert!(line.contains(&format!(
        "{} streams over {} pages",
        config.plan.lanes, config.plan.pages
    )));
    // The live device allocation reading feeds the room: a loaded device
    // report larger than the loaded footprint shrinks it, matching
    // `native/qwen35.zig:120-123` max(footprint, device.allocated).
    let room_with_allocated = host_kv_pages_room(total, loaded, 48 * gib, 12 * gib);
    assert_eq!(
        room_with_allocated,
        tensorfold_qwen35::paged::host_plan_room(
            Some(total),
            Some(loaded),
            Some(12 * gib),
            48 * gib
        )
    );
    assert!(room_with_allocated < room);
}
