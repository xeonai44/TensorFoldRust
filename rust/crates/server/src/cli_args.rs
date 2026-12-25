//! Parsed ``tensorfold serve`` arguments, kept beside flag parsing and validation.
//!
//! Port of the flag-module-facing portion of `zig/src/server/cli_args.zig`
//! (239 lines). The full struct's voice/drama/glp fields await their flag
//! parsers; the fields the ported flag modules read and write carry
//! upstream's names and defaults.

use crate::connection_cli;
use crate::request_admission;
use tensorfold_engine::open::{EmbeddingResidency, Precision};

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
    v.trim_matches(' ')
        .parse::<i64>()
        .map_err(|_| {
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

/// The serve arguments the ported flag modules touch; defaults follow
/// `cli_args.zig:5  pub const Args`.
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
    pub alias: Vec<String>,
    pub name_priority: Vec<String>,
    pub api_key: Vec<String>,
    pub allowed_host: Vec<String>,
    pub allowed_origin: Vec<String>,
    pub cors_origin: Vec<String>,
    pub api_key_file: Option<String>,
    pub metrics_open: bool,
    pub dashboard: bool,
    pub log_json: bool,
    pub context: Option<i64>,
    pub max_frames: Option<u32>,
    pub recall: bool,
    pub recall_dir: Option<String>,
    pub recall_gib: f64,
    pub recall_read_only: bool,
    pub max_tokens: i64,
    pub temperature: Option<f64>,
    pub thinking: bool,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: i64,
    pub loop_guard: bool,
    pub no_drafts: bool,
    pub keep_warm: i64,
    pub idle_unload: i64,
    pub compact_auto: bool,
    pub compact_fraction: Option<f64>,
    pub compact_keep: Option<u32>,
    pub compact_memory: Option<String>,
    pub slide: bool,
    pub slide_drift_gate: bool,
    pub slide_graph: Option<String>,
    pub slide_forget: bool,
    pub parallel: String,
    pub parallel_named: bool,
    pub backend: String,
    pub device: Option<u32>,
    pub segments: Option<u32>,
    pub loops: Option<u32>,
    pub rope_yarn: Option<f64>,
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
            alias: Vec::new(),
            name_priority: Vec::new(),
            api_key: Vec::new(),
            allowed_host: Vec::new(),
            allowed_origin: Vec::new(),
            cors_origin: Vec::new(),
            api_key_file: None,
            metrics_open: false,
            dashboard: false,
            log_json: false,
            context: None,
            max_frames: None,
            recall: false,
            recall_dir: None,
            recall_gib: 1.0 / 16.0,
            recall_read_only: false,
            max_tokens: 4096,
            temperature: None,
            thinking: true,
            reasoning_effort: None,
            thinking_budget: 0,
            loop_guard: false,
            no_drafts: false,
            keep_warm: 900,
            idle_unload: 0,
            compact_auto: false,
            compact_fraction: None,
            compact_keep: None,
            compact_memory: None,
            slide: false,
            slide_drift_gate: false,
            slide_graph: None,
            slide_forget: false,
            parallel: "auto".into(),
            parallel_named: false,
            backend: "auto".into(),
            device: None,
            segments: None,
            loops: None,
            rope_yarn: None,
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
        }
    }
}
