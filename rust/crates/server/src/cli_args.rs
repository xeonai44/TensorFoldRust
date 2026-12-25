//! Parsed ``tensorfold serve`` arguments, kept beside flag parsing and validation.
//!
//! Port of `zig/src/server/cli_args.zig` (196 lines): the full serve-argument
//! record with upstream's names and defaults.

use crate::connection_cli;
use crate::drama_allow;
use crate::drama_cfg;
use crate::glp_startup;
use crate::request_admission;
use crate::speech_cli;
use crate::speech_redraw;
use crate::voice_cli;
use tensorfold_core::profile::Profile;
use tensorfold_core::speech_guard;
use tensorfold_engine::open::{EmbeddingResidency, Precision};
use tensorfold_engine::vision::ImageShare;

/// A usage error's message (argparse's ``error:`` line); the caller exits 2.
///
/// Upstream: `cli.zig:265  pub const Usage`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub message: String,
}

/// The flag parsers' error set, `Usage` or allocation failure (none here).
///
/// Upstream: `cli.zig:190  error{ Usage, OutOfMemory }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageError {
    Usage,
}

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Usage")
    }
}

impl std::error::Error for UsageError {}

/// Sets `u.message` and returns `error.Usage`.
///
/// Upstream: `cli.zig:269  pub fn fail`.
///
/// # Errors
/// Always [`UsageError::Usage`].
pub fn fail<T>(u: &mut Usage, message: String) -> Result<T, UsageError> {
    u.message = message;
    Err(UsageError::Usage)
}

/// A finite GiB count from 0 (off) to below 2^34, whose bytes fit a u64.
///
/// Upstream: `cli.zig:320  pub fn gib`.
///
/// # Errors
/// [`UsageError::Usage`] for a non-float, negative, non-finite or too-large value.
pub fn gib(u: &mut Usage, name: &str, v: &str) -> Result<f64, UsageError> {
    let Some(g) = float(v) else {
        return fail(u, format!("argument {name}: invalid float value: '{v}'"));
    };
    if !g.is_finite() || g < 0.0 || g >= (1u64 << 34) as f64 {
        return fail(
            u,
            format!("argument {name}: expected GiB from 0 (off) to below 2^34: '{v}'"),
        );
    }
    Ok(g)
}

/// Upstream: `cli.zig:315  pub fn float` (Python's float syntax).
#[must_use]
pub fn float(v: &str) -> Option<f64> {
    crate::tool_params::py_float(v)
}

/// Upstream: `cli.zig:309  pub fn int`.
///
/// # Errors
/// [`UsageError::Usage`] for a non-integer value.
pub fn int(u: &mut Usage, name: &str, v: &str) -> Result<i64, UsageError> {
    v.trim_matches(' ').parse::<i64>().map_err(|_| {
        u.message = format!("argument {name}: invalid int value: '{v}'");
        UsageError::Usage
    })
}

/// The repeatable serve flags' collected values.
///
/// Upstream: `cli.zig:326  pub const Repeated`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Repeated {
    pub alias: Vec<String>,
    pub priorities: Vec<String>,
    pub keys: Vec<String>,
    pub hosts: Vec<String>,
    pub origins: Vec<String>,
    pub cors: Vec<String>,
}

/// The serve arguments; defaults follow `cli_args.zig:5  pub const Args`.
#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    pub admission: request_admission::Limits,
    pub connections: connection_cli::Args,
    pub model: String,
    pub host: String,
    pub port: u16,
    pub unix_socket: Option<String>,
    pub check_request: Option<String>,
    pub listen_fd: Option<i64>,
    pub name: String,
    pub chat_template: Option<String>,
    pub voices: Option<String>,
    pub default_voice: String,
    pub alias: Vec<String>,
    pub name_priority: Vec<String>,
    pub api_key: Vec<String>,
    pub allowed_host: Vec<String>,
    pub allowed_origin: Vec<String>,
    pub cors_origin: Vec<String>,
    pub allowed_controls: Option<drama_allow::Policy>,
    pub api_key_file: Option<String>,
    pub metrics_open: bool,
    pub dashboard: bool,
    pub log_json: bool,
    pub context: Option<i64>,
    pub profile: Profile,
    pub max_frames: Option<u32>,
    pub silence: speech_guard::Config,
    pub cfg: drama_cfg::Flags,
    pub voice: voice_cli::Flags,
    pub speech: speech_cli::Flags,
    pub redraw: speech_redraw::Policy,
    pub speed_up: Option<String>,
    pub prompt_cache_gib: Option<f64>,
    pub ssd_experts_gib: Option<f64>,
    pub ple_on_ssd: bool,
    pub fsr_trace: Option<String>,
    pub decode_share: Option<f64>,
    pub prompt_cache_over_cap: bool,
    pub learn: bool,
    pub learn_dir: Option<String>,
    pub learn_min_free_gib: f64,
    pub learn_gib: f64,
    pub learn_reclaim_others: bool,
    pub learn_conversations: bool,
    pub handover: bool,
    pub learn_daily_gib: f64,
    pub spill_max_age_days: f64,
    pub recall: bool,
    pub recall_dir: Option<String>,
    pub recall_gib: f64,
    pub recall_read_only: bool,
    pub max_tokens: i64,
    pub temperature: Option<f64>,
    pub prompt_seed: bool,
    pub cache_salt_per_key: bool,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub variant: Option<String>,
    pub instruct_sampling: Option<String>,
    pub thinking: bool,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: i64,
    pub thinking_reserve: i64,
    pub loop_guard: bool,
    pub loop_guard_stop: bool,
    pub tool_think_close: bool,
    pub no_drafts: bool,
    pub keep_warm: i64,
    pub idle_unload: i64,
    pub compact_auto: bool,
    pub compact_fraction: Option<f64>,
    pub compact_keep: Option<u32>,
    pub compact_memory: Option<String>,
    pub drafter: Option<String>,
    pub drafter_name: Option<String>,
    pub drafter_bits: u8,
    pub rope_yarn: Option<f64>,
    pub record: Option<String>,
    pub kv_cache: String,
    pub prompt_precision: String,
    pub slide_forget: bool,
    pub slide: bool,
    pub slide_drift_gate: bool,
    pub slide_graph: Option<String>,
    pub parallel: String,
    pub parallel_named: bool,
    pub backend: String,
    pub device: Option<u32>,
    pub segments: Option<u32>,
    pub loops: Option<u32>,
    pub precision: Option<Precision>,
    pub embedding_residency: Option<EmbeddingResidency>,
    pub mtp_drafts: Option<u32>,
    pub mtp_confidence: Option<f64>,
    pub checkpoint_slots: Option<i64>,
    pub spill_gib: Option<f64>,
    pub tp: u32,
    pub rank: u32,
    pub tp_given: bool,
    pub rank_given: bool,
    pub master: String,
    pub master_port: u16,
    pub policy: String,
    pub execution_witness: bool,
    pub confidential: bool,
    pub cortheon: bool,
    pub vision: bool,
    pub vision_urls: bool,
    pub vision_pdf: bool,
    pub vision_max_images: u32,
    pub vision_max_videos: u32,
    pub vision_image_tokens: u32,
    pub vision_image_tokens_set: bool,
    pub vision_image_share: ImageShare,
    pub vision_video_tokens: u32,
    pub vision_video_tokens_set: bool,
    pub video_store_mib: u64,
    pub video_ttl_seconds: u64,
    pub video_max_jobs: u32,
    pub video_queue_depth: u32,
    pub glp: Option<glp_startup::Vec>,
    pub myelin: bool,
    pub myelin_cache_dir: Option<String>,
    pub myelin_no_cache: bool,
    pub myelin_day0: bool,
}

impl Default for Args {
    fn default() -> Args {
        Args {
            admission: request_admission::Limits::default(),
            connections: connection_cli::Args::default(),
            model: String::new(),
            host: "127.0.0.1".into(),
            port: 8080,
            unix_socket: None,
            check_request: None,
            listen_fd: None,
            name: String::new(),
            chat_template: None,
            voices: None,
            default_voice: "default".into(),
            alias: Vec::new(),
            name_priority: Vec::new(),
            api_key: Vec::new(),
            allowed_host: Vec::new(),
            allowed_origin: Vec::new(),
            cors_origin: Vec::new(),
            allowed_controls: None,
            api_key_file: None,
            metrics_open: false,
            dashboard: false,
            log_json: false,
            context: None,
            profile: Profile::Stable,
            max_frames: None,
            silence: speech_guard::Config::default(),
            cfg: drama_cfg::Flags::default(),
            voice: voice_cli::Flags::default(),
            speech: speech_cli::Flags::default(),
            redraw: speech_redraw::Policy::default(),
            speed_up: None,
            prompt_cache_gib: None,
            ssd_experts_gib: None,
            ple_on_ssd: false,
            fsr_trace: None,
            decode_share: None,
            prompt_cache_over_cap: false,
            learn: false,
            learn_dir: None,
            learn_min_free_gib: 4.0,
            learn_gib: 32.0,
            learn_reclaim_others: false,
            learn_conversations: false,
            handover: false,
            learn_daily_gib: 32.0,
            spill_max_age_days: 7.0,
            recall: false,
            recall_dir: None,
            recall_gib: 1.0 / 16.0,
            recall_read_only: false,
            max_tokens: 4096,
            temperature: None,
            prompt_seed: false,
            cache_salt_per_key: false,
            top_p: None,
            top_k: None,
            min_p: None,
            variant: None,
            instruct_sampling: None,
            thinking: true,
            reasoning_effort: None,
            thinking_budget: 0,
            thinking_reserve: 0,
            loop_guard: false,
            loop_guard_stop: false,
            tool_think_close: false,
            no_drafts: false,
            keep_warm: 900,
            idle_unload: 0,
            compact_auto: false,
            compact_fraction: None,
            compact_keep: None,
            compact_memory: None,
            drafter: None,
            drafter_name: None,
            drafter_bits: 4,
            rope_yarn: None,
            record: None,
            kv_cache: "bf16".into(),
            prompt_precision: "bf16".into(),
            slide_forget: false,
            slide: false,
            slide_drift_gate: false,
            slide_graph: None,
            parallel: "auto".into(),
            parallel_named: false,
            backend: "auto".into(),
            device: None,
            segments: None,
            loops: None,
            precision: None,
            embedding_residency: None,
            mtp_drafts: None,
            mtp_confidence: None,
            checkpoint_slots: None,
            spill_gib: None,
            tp: 1,
            rank: 0,
            tp_given: false,
            rank_given: false,
            master: String::new(),
            master_port: 29551,
            policy: String::new(),
            execution_witness: false,
            confidential: false,
            cortheon: false,
            vision: false,
            vision_urls: false,
            vision_pdf: false,
            vision_max_images: 4,
            vision_max_videos: 2,
            vision_image_tokens: 4096,
            vision_image_tokens_set: false,
            vision_image_share: ImageShare::Request,
            vision_video_tokens: 16384,
            vision_video_tokens_set: false,
            video_store_mib: 512,
            video_ttl_seconds: 3600,
            video_max_jobs: 32,
            video_queue_depth: 4,
            glp: None,
            myelin: false,
            myelin_cache_dir: None,
            myelin_no_cache: false,
            myelin_day0: false,
        }
    }
}
