//! ``tensorfold serve`` flags: one table for parsing them and for
//! ``capabilities --json``.
//!
//! Port of `zig/src/server/cli.zig` (558 lines) with its 23 `cli_test.zig`
//! walks. The flag table is the same single source `parse` and
//! `capabilities` read.

use crate::cli_args::{Args, Repeated, Usage, UsageError, fail, float as py_float, gib, int};
use crate::cli_flag::{Flag, Kind};
use crate::{cli_fsr, cli_late, cli_parallel, cli_recall, drama_allow, drama_cfg, fields, glp_startup, listen_fd};

fn float_arg(u: &mut Usage, name: &str, v: &str) -> Result<f64, UsageError> {
    py_float(v).ok_or_else(|| {
        u.message = format!("argument {name}: invalid float value: '{v}'");
        UsageError::Usage
    })
}

use std::path::Path;
use tensorfold_core::profile::Profile;
use tensorfold_engine::vision::{ImageShare, VisionOpen};
use tensorfold_engine::{Feature, Given, Open, Spill};

pub type Kind_ = Kind;

/// The CUDA build's own flags and variables (the Metal build refuses them).
///
/// Upstream: `cli.zig:30  const cuda_build`.
pub const CUDA_BUILD: bool = cfg!(target_os = "linux");
/// Upstream: `cli.zig:27  const native_serves`.
pub const NATIVE_SERVES: &[&str] = &[];

const BACKEND_MLX: [&str; 2] = ["auto", "mlx"];
const BACKEND_CUDA: [&str; 2] = ["auto", "cuda"];

/// Upstream: `cli.zig:19  fn served`.
#[must_use]
pub fn served(name: &str) -> bool {
    served_by(NATIVE_SERVES, name)
}

/// Upstream: `cli.zig:22  fn servedBy`.
#[must_use]
pub fn served_by(list: &[&str], name: &str) -> bool {
    list.contains(&name)
}

fn f(name: &'static str) -> Flag<'static> {
    Flag {
        name,
        kind: Kind::Value,
        choices: &[],
        native: true,
        advertised: true,
        native_values: None,
        path: false,
    }
}

fn k(name: &'static str, kind: Kind) -> Flag<'static> {
    Flag {
        kind,
        ..f(name)
    }
}

fn n(name: &'static str) -> Flag<'static> {
    Flag {
        native: false,
        ..f(name)
    }
}

fn p(name: &'static str) -> Flag<'static> {
    Flag {
        path: true,
        ..f(name)
    }
}

fn c(name: &'static str, choices: &'static [&'static str]) -> Flag<'static> {
    Flag {
        choices,
        ..f(name)
    }
}

/// Python serve flags plus this binary's native-only flags; supported flags
/// are marked native.
///
/// Upstream: `cli.zig:33  pub const flags`.
#[must_use]
pub fn flags() -> Vec<Flag<'static>> {
    let native_serves = NATIVE_SERVES;
    let served = |name: &str| served_by(native_serves, name);
    let backend_values: &'static [&'static str] = if cfg!(target_os = "macos") {
        &BACKEND_MLX
    } else if served("--backend=vulkan") {
        &["auto", "vulkan"]
    } else if served("--backend=rocm") {
        &["auto", "rocm"]
    } else {
        &BACKEND_CUDA
    };
    let mut v: Vec<Flag<'static>> = vec![
        f("--host"),
        k("--allowed-host", Kind::Append),
        k("--allowed-origin", Kind::Append),
        k("--cors-origin", Kind::Append),
        f("--allowed-controls"),
        f("--port"),
        f("--config"),
        p("--unix-socket"),
        p("--check-request"),
        f("--listen-fd"),
        f("--name"),
        p("--chat-template"),
        p("--voices"),
        f("--default-voice"),
    ];
    v.extend_from_slice(&drama_cfg::FLAGS);
    v.extend_from_slice(&crate::admission_cli::FLAGS);
    v.extend_from_slice(&crate::connection_cli::FLAGS);
    v.extend_from_slice(&crate::voice_cli::FLAGS);
    v.push(k("--speech-speed", Kind::StoreTrue));
    v.extend_from_slice(&glp_startup::FLAGS);
    v.extend([
        k("--alias", Kind::Append),
        k("--name-priority", Kind::Append),
        k("--api-key", Kind::Append),
        p("--api-key-file"),
        k("--metrics-open", Kind::StoreTrue),
        k("--dashboard", Kind::StoreTrue),
        k("--log-json", Kind::StoreTrue),
        k("--vision", Kind::StoreTrue),
        k("--vision-urls", Kind::StoreTrue),
        k("--vision-pdf", Kind::StoreTrue),
        k("--vision-offload", Kind::StoreTrue).not_native(),
        f("--vision-max-images"),
        f("--vision-max-videos"),
        f("--vision-image-tokens"),
        c("--vision-image-share", &["request", "fixed"]),
        f("--vision-video-tokens"),
        f("--video-store-mib"),
        f("--video-ttl-seconds"),
        f("--video-max-jobs"),
        f("--video-queue-depth"),
        f("--context"),
        f("--variant"),
        c("--profile", &["stable"]),
        f("--max-frames"),
        p("--speed-up").with_native(!CUDA_BUILD),
        f("--max-tokens"),
        f("--temperature"),
        k("--prompt-seed", Kind::StoreTrue),
        k("--cache-salt-per-key", Kind::StoreTrue),
        f("--top-p"),
        f("--top-k"),
        f("--min-p"),
        f("--instruct-sampling"),
        k("--thinking", Kind::StoreTrue),
        k("--no-thinking", Kind::StoreTrue),
        c("--reasoning-effort", &fields::EFFORTS[1..]),
        f("--thinking-budget"),
        f("--thinking-reserve"),
        k("--loop-guard", Kind::StoreTrue),
        k("--loop-guard-stop", Kind::StoreTrue),
        k("--tool-think-close", Kind::StoreTrue),
        k("--no-drafts", Kind::StoreTrue),
        f("--keep-warm"),
        f("--silence-floor-dbfs"),
        f("--silence-seconds"),
        f("--silence-onset-s"),
        f("--silence-onset-voiced-s"),
        f("--silence-mid-s"),
        f("--silence-mid-min-voiced-s"),
        f("--silence-redraws"),
        f("--silence-redraw-budget-s"),
        f("--silence-redraw-controls"),
        f("--short-reply-ratio"),
        f("--short-reply-chars-per-s"),
        f("--register-redraw-st"),
        f("--register-redraw-high"),
        f("--register-high-hz"),
        f("--idle-unload"),
        f("--compact-at"),
        f("--compact-keep"),
        p("--compact-memory"),
        k("--slide", Kind::StoreTrue),
        k("--slide-drift-gate", Kind::StoreTrue),
        p("--slide-graph"),
        k("--slide-forget", Kind::StoreTrue),
        f("--drafter"),
        c("--drafter-bits", &["0", "4"]),
        f("--rope-yarn").with_native(CUDA_BUILD),
        p("--record"),
        c("--kv-cache", &["bf16", "fp8"]),
        c("--prompt-precision", &["bf16", "int8"]),
        f("--mtp-drafts").with_native(served("--mtp-drafts")),
        f("--mtp-confidence").with_native(served("--mtp-confidence")),
        c("--lane-kernels", &["auto", "on", "off"]).not_native(),
        f("--prompt-cache-gib"),
        p("--prompt-cache-disk"),
        k("--prompt-cache-over-cap", Kind::StoreTrue),
        f("--checkpoint-slots").with_native(served("--checkpoint-slots")),
        f("--spill-gib").with_native(served("--spill-gib")),
        Flag {
            native_values: Some(&["none"]),
            ..f("--snapshot-dir")
        },
        Flag {
            native_values: Some(&["0"]),
            ..f("--max-snapshots")
        },
        f("--parallel"),
        f("--decode-share"),
        n("--prefill-pass"),
        n("--pass-cache-gib"),
        n("--mlx-cache-gib"),
        f("--ssd-experts").with_native(cfg!(target_os = "macos")),
        k("--ple-on-ssd", Kind::StoreTrue).with_native(cfg!(target_os = "macos")),
        p("--fsr-route-trace").with_native(cfg!(target_os = "macos")),
        k("--no-update-check", Kind::StoreTrue),
        Flag {
            choices: &["auto", "mlx", "cuda", "rocm", "vulkan"],
            native_values: Some(backend_values),
            ..f("--backend")
        },
        f("--tp").with_native(served("--tp")),
        f("--pp").with_native(served("--tp")),
        f("--rank").with_native(served("--tp")),
        f("--master").with_native(served("--tp")),
        f("--master-port").with_native(served("--tp")),
        p("--rank-secret").with_native(served("--tp")),
        k("--policy", Kind::Append).with_native(served("--policy")),
        n("--kv-dtype").with_choices(&["bf16", "int8", "int4"]),
        n("--prefill-fp8").with_store_true(),
        n("--no-prefill-fp8").with_store_true(),
        c("--precision", &["checkpoint", "full"]).with_native(CUDA_BUILD),
        c("--embedding-residency", &["auto", "device", "host"])
            .with_native(served("--embedding-residency")),
        f("--device").with_native(CUDA_BUILD),
        f("--segments").with_native(CUDA_BUILD),
        f("--loops").with_native(CUDA_BUILD),
        k("--learn", Kind::StoreTrue),
        p("--learn-dir"),
        f("--learn-gib"),
        f("--learn-min-free-gib"),
        k("--learn-conversations", Kind::StoreTrue),
        k("--handover", Kind::StoreTrue),
        f("--learn-daily-gib"),
        k("--learn-reclaim-others", Kind::StoreTrue),
        f("--spill-max-age"),
        k("--recall", Kind::StoreTrue),
        p("--recall-dir"),
        f("--recall-gib"),
        k("--recall-read-only", Kind::StoreTrue),
        k("--cortheon", Kind::StoreTrue),
        k("--execution-witness", Kind::StoreTrue),
        k("--confidential", Kind::StoreTrue),
        k("--myelin", Kind::StoreTrue).with_native(cfg!(target_os = "macos")),
        p("--myelin-cache-dir").with_native(cfg!(target_os = "macos")),
        k("--myelin-no-cache", Kind::StoreTrue).with_native(cfg!(target_os = "macos")),
        k("--myelin-day0", Kind::StoreTrue).with_native(cfg!(target_os = "macos")),
    ]);
    v
}

trait FlagBuild {
    fn not_native(self) -> Flag<'static>;
    fn with_native(self, native: bool) -> Flag<'static>;
    fn with_choices(self, choices: &'static [&'static str]) -> Flag<'static>;
    fn with_store_true(self) -> Flag<'static>;
}

impl FlagBuild for Flag<'static> {
    fn not_native(mut self) -> Flag<'static> {
        self.native = false;
        self
    }
    fn with_native(mut self, native: bool) -> Flag<'static> {
        self.native = native;
        self
    }
    fn with_choices(mut self, choices: &'static [&'static str]) -> Flag<'static> {
        self.choices = choices;
        self
    }
    fn with_store_true(mut self) -> Flag<'static> {
        self.kind = Kind::StoreTrue;
        self
    }
}

/// The variables this binary honours as the Python engine does, then the
/// CUDA build's or the Metal build's.
///
/// Upstream: `cli.zig:188  pub const env`.
#[must_use]
pub fn env() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = vec![
        "TENSORFOLD_API_KEY",
        "TENSORFOLD_NO_LIVE",
        "TENSORFOLD_SEED_SALT",
        "TENSORFOLD_REQUEST_LOG",
        "TENSORFOLD_REQUEST_LOG_REPLIES",
        "TENSORFOLD_REQUEST_JOURNAL",
        "TENSORFOLD_TOOL_ID_KEY_FILE",
        "TENSORFOLD_PHASE_METRICS",
        "TENSORFOLD_LIBPDFIUM",
        "TENSORFOLD_MAX_PDF_PAGES",
        "TENSORFOLD_DEVICE_CHECK",
        "HF_HOME",
        "HF_HUB_CACHE",
        "BRAVE_SEARCH_API_KEY",
        "TENSORFOLD_PARALLEL",
        "TENSORFOLD_VIDEO_TOKENS",
        "TF_QWEN_PROMPT_SPLITK",
        "TF_QWEN_MERGE_WIDE",
        "TF_QWEN_PROMPT_SPLITK_VERIFY",
        "TF_QWEN_PROMPT_COOP",
        "TF_QWEN_INT8_TILES",
        "TF_QWEN_LAZY_SAVE",
        "TF_QWEN_LAZY_SAVE_VERIFY",
        "TF_LOAD_PREFETCH",
        "TENSORFOLD_PREFILL_SHARE",
        "TENSORFOLD_PREFILL_BUDGET",
        "TENSORFOLD_PREFILL_POLICY",
        "TENSORFOLD_PREFILL_TOKENS",
        "TENSORFOLD_PREFIX_WAIT_MS",
        "TENSORFOLD_PRIORITY_AGE_MS",
        "TENSORFOLD_PRESSURE_CACHE_PERCENT",
        "TENSORFOLD_RESTORE_PREFETCH",
        "TENSORFOLD_RESTORE_PREFETCH_GIB",
        "TENSORFOLD_RESTORE_PREFETCH_MS",
        "TENSORFOLD_PULL_CONNECT_SECONDS",
        "TENSORFOLD_PULL_STALL_SECONDS",
        "TENSORFOLD_ROWS_SECOND_SIGHT",
        "TENSORFOLD_LEARN_RECLAIM_OTHERS",
        "TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB",
        "TF_IMPRINT_MIN_TOKENS",
        "TF_IMPRINT_MIN_NEW_TOKENS",
        "TF_IMPRINT_MIN_TURNS",
        "TF_CACHE_EVICT",
        "TF_CACHE_WHY",
        "TF_SHARED_PRICE_LOG",
        "TF_STARTUP_RECEIPT",
        "TF_QWEN_PDL",
        "TF_QWEN_DECODE_W2",
        "TENSORFOLD_LOG_TIME",
        "TENSORFOLD_TOOL_GRAMMAR",
        "TF_DSV41_TOOL_GRAMMAR",
        "TF_GLM_WORLD",
        "TF_GLM_CLEAR_THINKING",
        "TF_DSV41_SCHEMA_PROMPT",
        "TF_SLIDE_TAKE_OUT_CHECK",
        "TF_RANK_SECRET_FILE",
        "TF_EXPLAIN",
    ];
    if CUDA_BUILD {
        v.extend([
            "TF_CUDA_DEVICE",
            "TF_CUDA_SEGMENTS",
            "TENSORFOLD_CUDA_KERNELS",
            "TENSORFOLD_MEMORY_RESERVE_GIB",
            "TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
            "TENSORFOLD_P2P_DIAGNOSTICS",
            "TENSORFOLD_P2P_PROBE",
        ]);
    }
    if cfg!(target_os = "macos") {
        v.extend(["TF_Q27_PROFILE", "TF_QWEN4_PROFILE"]);
    }
    v
}

/// Upstream: `cli.zig:213  pub fn find`.
#[must_use]
pub fn find(name: &str) -> Option<Flag<'static>> {
    flags().into_iter().find(|f| f.name == name)
}

/// Upstream: `cli.zig:219  pub fn fail`.
///
/// # Errors
/// Always [`UsageError::Usage`].
pub fn fail_usage<T>(u: &mut Usage, message: String) -> Result<T, UsageError> {
    fail(u, message)
}

/// ``serve`` arguments as the switch passes them: the model and full flag
/// names.
///
/// Upstream: `cli.zig:225  pub fn parse`.
///
/// # Errors
/// [`UsageError::Usage`] with the first refusal.
pub fn parse(argv: &[String], u: &mut Usage) -> Result<Args, UsageError> {
    let mut out = Args::default();
    let mut repeated = Repeated::default();
    let mut disk_named = false;
    let mut disk_legacy: Option<String> = None;
    let mut model: Option<String> = None;
    let mut tcp_flag: Option<String> = None;
    let mut i = 0usize;
    while i < argv.len() {
        let token = &argv[i];
        if !token.starts_with("--") {
            if model.is_some() {
                return fail(u, format!("unrecognized arguments: {token}"));
            }
            model = Some(token.clone());
            i += 1;
            continue;
        }
        let eq = token.find('=');
        let name = match eq {
            Some(e) => &token[..e],
            None => token.as_str(),
        };
        let Some(flag) = find(name) else {
            return fail(u, format!("unrecognized arguments: {token}"));
        };
        let mut value: Option<&str> = None;
        if flag.kind != Kind::StoreTrue {
            if let Some(e) = eq {
                value = Some(&token[e + 1..]);
            } else {
                i += 1;
                if i >= argv.len() {
                    return fail(u, format!("argument {name}: expected one argument"));
                }
                if name == "--prompt-cache-disk" && argv[i].starts_with("--") {
                    return fail(u, format!("argument {name}: expected one argument"));
                }
                value = Some(&argv[i]);
            }
        } else if let Some(e) = eq {
            return fail(
                u,
                format!("argument {name}: ignored explicit argument '{}'", &token[e + 1..]),
            );
        }
        if name == "--config" {
            return fail(
                u,
                "argument --config: serve reads it before its other flags; it cannot appear here"
                    .into(),
            );
        }
        if name == "--prompt-cache-disk" {
            if let Some(old) = &disk_legacy {
                return fail(u, format!("argument {name}: not allowed with {old}"));
            }
            disk_named = true;
        } else if name == "--learn-dir" || name == "--learn-conversations" {
            if disk_named {
                return fail(
                    u,
                    format!("argument {name}: not allowed with --prompt-cache-disk"),
                );
            }
            disk_legacy = Some(name.to_string());
        }
        if name == "--host" || name == "--port" {
            tcp_flag = Some(name.to_string());
        }
        one(&mut out, &mut repeated, flag, value, u)?;
        i += 1;
    }
    if out.unix_socket.is_some() {
        if cfg!(windows) {
            return fail(u, "argument --unix-socket: not served on Windows".into());
        } else if let Some(t) = &tcp_flag {
            return fail(u, format!("argument --unix-socket: not allowed with {t}"));
        }
    }
    listen_fd::check(&out, &repeated, tcp_flag.as_deref(), u)?;
    if out.confidential && cfg!(windows) {
        return fail(u, "argument --confidential: not served on Windows".into());
    }
    out.model = model.ok_or_else(|| {
        u.message = "the following arguments are required: model".into();
        UsageError::Usage
    })?;
    if (out.cfg.batched || out.cfg.force_guided) && out.cfg.options().is_none() {
        return fail(
            u,
            "--cfg-batched and --cfg-force-guided need --cfg-gamma or --cfg-allow-request-gamma"
                .into(),
        );
    }
    crate::cli_gpu_flags::ranks(u, &out)?;
    if let Err(err) = out.silence.validate() {
        return fail(
            u,
            format!("invalid silence guard configuration: {err}"),
        );
    }
    if let Err(err) = out.redraw.validate(&out.silence) {
        return fail(u, format!("invalid redraw configuration: {err}"));
    }
    if out.vision_urls && !out.vision {
        return fail(u, "--vision-urls needs --vision".into());
    }
    if out.vision_pdf && !out.vision {
        return fail(u, "--vision-pdf needs --vision".into());
    }
    if out.vision_image_share != ImageShare::Request && !out.vision {
        return fail(u, "--vision-image-share needs --vision".into());
    }
    if out.handover && !out.learn_conversations {
        return fail(
            u,
            "--handover needs --prompt-cache-disk DIR (or --learn-conversations)".into(),
        );
    }
    cli_late::check(&out, &repeated, u)?;
    out.alias = repeated.alias.clone();
    out.name_priority = repeated.priorities.clone();
    out.api_key = repeated.keys.clone();
    out.allowed_host = repeated.hosts.clone();
    out.allowed_origin = repeated.origins.clone();
    out.cors_origin = repeated.cors.clone();
    if out.slide_drift_gate && !out.slide {
        return fail(u, "--slide-drift-gate needs --slide".into());
    }
    spill_with(&out, u)?;
    if let Some(why) = glp_startup::read(&mut out.glp) {
        return fail(u, why);
    }
    Ok(out)
}

/// One flag's own checks and its effect on `out`; a config file's entry is
/// checked with it before the merge.
///
/// Upstream: `cli.zig:286  pub fn one`.
///
/// # Errors
/// [`UsageError::Usage`] for a bad value, choice or non-native flag.
pub fn one(
    out: &mut Args,
    repeated: &mut Repeated,
    flag: Flag<'static>,
    value: Option<&str>,
    u: &mut Usage,
) -> Result<(), UsageError> {
    if let Some(v) = value {
        if !flag.choices.is_empty() && flag.name != "--profile" && !flag.choices.contains(&v) {
            return fail(u, format!("argument {}: invalid choice: '{v}'", flag.name));
        }
    }
    if !flag.native {
        return fail(
            u,
            format!(
                "{} is not served by the native engine yet; the Python engine 0.6.6 serves it: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6",
                flag.name
            ),
        );
    }
    if let Some(allowed) = flag.native_values {
        if let Some(v) = value {
            if !allowed.contains(&v) {
                return fail(
                    u,
                    format!(
                        "{} {v} is not served by the native engine; the Python engine 0.6.6 serves it: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6",
                        flag.name
                    ),
                );
            }
        }
    }
    apply(out, repeated, flag.name, value.unwrap_or(""), u)
}

fn spills(args: &Args) -> bool {
    args.spill_gib.unwrap_or(0.0) > 0.0
}

/// --spill-gib writes to the conversation store: beside --learn's shared
/// prefixes only with --learn-conversations.
///
/// Upstream: `cli.zig:303  fn spillWith`.
///
/// # Errors
/// [`UsageError::Usage`] when evicted states need the conversation store.
pub fn spill_with(out: &Args, u: &mut Usage) -> Result<(), UsageError> {
    if spills(out) && out.learn && !out.learn_conversations {
        return fail(
            u,
            "--spill-gib writes evicted states to the conversation store, which --learn's shared prefixes do not use: use --prompt-cache-disk DIR without --learn-dir, add --learn-conversations, or serve without --learn"
                .into(),
        );
    }
    Ok(())
}

/// Upstream: `cli.zig:312  pub fn savedConversations`.
#[must_use]
pub fn saved_conversations(args: &Args) -> bool {
    (args.learn && args.learn_conversations) || spills(args)
}

/// Upstream: `cli.zig:326  pub fn parallel`.
#[must_use]
pub fn parallel(text: &str) -> Option<u32> {
    cli_parallel::parallel(text)
}

/// Upstream: `cli.zig:386  pub const parallelFixed`.
#[must_use]
pub fn parallel_fixed(text: &str) -> bool {
    cli_parallel::parallel_fixed(text)
}

/// ``--vision-video-tokens``' floor: the fewest visual tokens a request's
/// videos may share.
///
/// Upstream: `cli.zig:473  pub const video_floor`.
pub const VIDEO_FLOOR: u32 = 64;

/// The video tokens a serve takes: the flag when given or a video library
/// loads, else the floor (no rows for videos).
///
/// Upstream: `cli.zig:477  pub fn videoTokens`.
#[must_use]
pub fn video_tokens(args: &Args, library: bool) -> u32 {
    if args.vision_video_tokens_set || library {
        args.vision_video_tokens
    } else {
        VIDEO_FLOOR
    }
}

fn apply(
    out: &mut Args,
    repeated: &mut Repeated,
    name: &str,
    v: &str,
    u: &mut Usage,
) -> Result<(), UsageError> {
    match name {
        "--video-store-mib" => {
            let n = int(u, name, v)?;
            if !(1..=1_048_576).contains(&n) {
                return fail(
                    u,
                    format!("argument --video-store-mib: expected 1 to 1048576 MiB: '{v}'"),
                );
            }
            out.video_store_mib = n as u64;
            return Ok(());
        }
        "--video-ttl-seconds" => {
            let n = int(u, name, v)?;
            if !(1..=31_536_000).contains(&n) {
                return fail(
                    u,
                    format!("argument --video-ttl-seconds: expected 1 to 31536000 seconds: '{v}'"),
                );
            }
            out.video_ttl_seconds = n as u64;
            return Ok(());
        }
        "--video-max-jobs" => {
            let n = int(u, name, v)?;
            if !(1..=4096).contains(&n) {
                return fail(
                    u,
                    format!("argument --video-max-jobs: expected 1 to 4096 jobs: '{v}'"),
                );
            }
            out.video_max_jobs = n as u32;
            return Ok(());
        }
        "--video-queue-depth" => {
            let n = int(u, name, v)?;
            if !(1..=256).contains(&n) {
                return fail(
                    u,
                    format!("argument --video-queue-depth: expected 1 to 256 jobs: '{v}'"),
                );
            }
            out.video_queue_depth = n as u32;
            return Ok(());
        }
        "--silence-floor-dbfs" => {
            out.silence.floor_dbfs = Some(float_arg(u, name, v)?);
            return Ok(());
        }
        "--silence-seconds" => {
            out.silence.seconds = Some(float_arg(u, name, v)?);
            return Ok(());
        }
        "--silence-mid-s" => {
            out.silence.mid_seconds = Some(float_arg(u, name, v)?);
            return Ok(());
        }
        "--silence-mid-min-voiced-s" => {
            out.silence.mid_min_voiced_s = Some(float_arg(u, name, v)?);
            return Ok(());
        }
        "--silence-onset-s" => {
            out.silence.onset_seconds = Some(float_arg(u, name, v)?);
            return Ok(());
        }
        "--silence-onset-voiced-s" => {
            out.silence.onset_voiced_seconds = Some(float_arg(u, name, v)?);
            return Ok(());
        }
        "--allowed-controls" => {
            out.allowed_controls = Some(drama_allow::parse(v).map_err(|_| {
                u.message = format!(
                    "argument --allowed-controls: expected comma-separated UTF-8 names without square brackets: '{v}'"
                );
                UsageError::Usage
            })?);
            return Ok(());
        }
        "--allowed-host" => {
            if !crate::request_guard::valid_host(v) {
                return fail(
                    u,
                    format!(
                        "argument --allowed-host: expected a hostname or bracketed IP without a port: '{v}'"
                    ),
                );
            }
            repeated.hosts.push(v.to_string());
            return Ok(());
        }
        "--allowed-origin" | "--cors-origin" => {
            if !crate::request_guard::valid_origin(v) {
                return fail(
                    u,
                    format!(
                        "argument {name}: expected http(s)://HOST[:PORT] with no path or userinfo: '{v}'"
                    ),
                );
            }
            if name == "--cors-origin" {
                repeated.cors.push(v.to_string());
            } else {
                repeated.origins.push(v.to_string());
            }
            return Ok(());
        }
        _ => {}
    }
    if crate::cli_gpu_flags::cuda_flag(out, name, v, u)?
        || crate::cli_gpu_flags::gpu_flag(out, name, v, u)?
    {
        return Ok(());
    }
    if cli_recall::flag(out, name, v, u)? {
        return Ok(());
    }
    if crate::admission_cli::apply(&mut out.admission, name, v, u)? {
        return Ok(());
    }
    if crate::voice_cli::apply(&mut out.voice, name) {
        return Ok(());
    }
    if crate::speech_cli::apply(&mut out.speech, name) {
        return Ok(());
    }
    match out.cfg.set(name, v) {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(_) => {
            return fail(u, "--cfg-gamma must be 0 (off) or 1 (unguided) through 5".into());
        }
    }
    {
        let mut fsr = cli_fsr::Options {
            ssd_experts_gib: out.ssd_experts_gib.unwrap_or(0.0),
            ple_on_ssd: out.ple_on_ssd,
            fsr_trace: out.fsr_trace.clone().unwrap_or_default(),
        };
        match cli_fsr::apply(&mut fsr, name, v) {
            Ok(true) => {
                out.ssd_experts_gib = if fsr.ssd_experts_gib > 0.0 {
                    Some(fsr.ssd_experts_gib)
                } else {
                    None
                };
                out.ple_on_ssd = fsr.ple_on_ssd;
                out.fsr_trace = if fsr.fsr_trace.is_empty() {
                    None
                } else {
                    Some(fsr.fsr_trace)
                };
                return Ok(());
            }
            Ok(false) => {}
            Err(err) => return fail(u, format!("argument {name}: {err}")),
        }
    }
    match name {
        "--voices" => out.voices = Some(v.to_string()),
        "--default-voice" => {
            if v != "default" && !crate::drama_voice::valid_name(v) {
                return fail(u, format!("invalid --default-voice: {v}"));
            }
            out.default_voice = v.to_string();
        }
        "--chat-template" => out.chat_template = Some(v.to_string()),
        "--profile" => {
            if v == "fast-exact" {
                return fail(
                    u,
                    "argument --profile: fast-exact is not yet qualified: it needs solo, concurrent 1/2/4/8 and resumed runs equal to stable, and a measurement where no served cell for its family gets slower".into(),
                );
            }
            if v == "fast" {
                return fail(
                    u,
                    "argument --profile: fast is not planned: a speed mode that changes output tokens is not shipped, so the arithmetic class has no profile to join".into(),
                );
            }
            if v != "stable" {
                return fail(
                    u,
                    format!(
                        "argument --profile: unknown profile '{v}': stable is the only served profile"
                    ),
                );
            }
            out.profile = Profile::Stable;
        }
        "--max-frames" => {
            let n = int(u, name, v)?;
            if !(1..=8190).contains(&n) {
                return fail(u, format!("argument --max-frames: expected 1 through 8190: '{v}'"));
            }
            out.max_frames = Some(n as u32);
        }
        "--host" => out.host = v.to_string(),
        "--port" => {
            let p = int(u, name, v)?;
            if !(0..=65535).contains(&p) {
                return fail(u, format!("argument --port: invalid port: '{v}'"));
            }
            out.port = p as u16;
        }
        "--check-request" => out.check_request = Some(v.to_string()),
        "--unix-socket" => out.unix_socket = Some(v.to_string()),
        "--listen-fd" => out.listen_fd = Some(int(u, name, v)?),
        "--name" => out.name = v.to_string(),
        "--alias" => repeated.alias.push(v.to_string()),
        "--name-priority" => repeated.priorities.push(v.to_string()),
        "--api-key" => repeated.keys.push(v.to_string()),
        "--api-key-file" => out.api_key_file = Some(v.to_string()),
        "--metrics-open" => out.metrics_open = true,
        "--dashboard" => out.dashboard = true,
        "--log-json" => out.log_json = true,
        "--context" => out.context = Some(int(u, name, v)?),
        "--speed-up" => out.speed_up = Some(v.to_string()),
        "--prompt-cache-gib" => out.prompt_cache_gib = Some(gib(u, name, v)?),
        "--prompt-cache-over-cap" => out.prompt_cache_over_cap = true,
        "--learn" => out.learn = true,
        "--learn-dir" => {
            out.learn = true;
            out.learn_dir = Some(v.to_string());
        }
        "--prompt-cache-disk" => {
            if v.is_empty() {
                return fail(u, "argument --prompt-cache-disk: directory must not be empty".into());
            }
            out.learn = true;
            out.learn_conversations = true;
            out.learn_dir = Some(v.to_string());
        }
        "--learn-min-free-gib" => out.learn_min_free_gib = gib(u, name, v)?,
        "--learn-gib" => {
            out.learn = true;
            out.learn_gib = gib(u, name, v)?;
        }
        "--learn-conversations" => {
            out.learn = true;
            out.learn_conversations = true;
        }
        "--handover" => out.handover = true,
        "--learn-daily-gib" => out.learn_daily_gib = gib(u, name, v)?,
        "--learn-reclaim-others" => out.learn_reclaim_others = true,
        "--spill-max-age" => {
            let days = float_arg(u, name, v)?;
            if !(0.0..=3650.0).contains(&days) {
                return fail(
                    u,
                    format!(
                        "argument --spill-max-age: expected days from 0 (no limit) to 3650: '{v}'"
                    ),
                );
            }
            out.spill_max_age_days = days;
        }
        "--decode-share" => {
            let share = float_arg(u, name, v)?;
            if !(0.0..1.0).contains(&share) {
                return fail(
                    u,
                    format!("argument --decode-share: expected a share from 0 to under 1: '{v}'"),
                );
            }
            out.decode_share = Some(share);
        }
        "--variant" => out.variant = Some(v.to_string()),
        "--prompt-seed" => out.prompt_seed = true,
        "--cache-salt-per-key" => out.cache_salt_per_key = true,
        "--max-tokens" => out.max_tokens = int(u, name, v)?,
        "--temperature" => out.temperature = Some(float_arg(u, name, v)?),
        "--top-p" => out.top_p = Some(float_arg(u, name, v)?),
        "--top-k" => out.top_k = Some(int(u, name, v)?),
        "--min-p" => out.min_p = Some(float_arg(u, name, v)?),
        "--instruct-sampling" => {
            if let Some(why) = family_pairs_problem(v) {
                return fail(u, format!("argument {name}: {why}: '{v}'"));
            }
            out.instruct_sampling = Some(v.to_string());
        }
        "--thinking" => out.thinking = true,
        "--no-thinking" => out.thinking = false,
        "--reasoning-effort" => out.reasoning_effort = Some(v.to_string()),
        "--thinking-budget" => out.thinking_budget = int(u, name, v)?,
        "--thinking-reserve" => out.thinking_reserve = int(u, name, v)?,
        "--loop-guard" => out.loop_guard = true,
        "--loop-guard-stop" => out.loop_guard_stop = true,
        "--tool-think-close" => out.tool_think_close = true,
        "--execution-witness" => out.execution_witness = true,
        "--confidential" => out.confidential = true,
        "--drafter" => out.drafter = Some(v.to_string()),
        "--drafter-bits" => {
            let n = int(u, name, v)?;
            out.drafter_bits = u8::try_from(n).map_err(|_| {
                u.message = format!("argument --drafter-bits: invalid choice: '{v}'");
                UsageError::Usage
            })?;
        }
        "--record" => out.record = Some(v.to_string()),
        "--kv-cache" => out.kv_cache = v.to_string(),
        "--prompt-precision" => out.prompt_precision = v.to_string(),
        "--no-drafts" => out.no_drafts = true,
        "--keep-warm" => out.keep_warm = int(u, name, v)?,
        "--idle-unload" => out.idle_unload = int(u, name, v)?,
        "--compact-at" => {
            out.compact_auto = v == "auto";
            out.compact_fraction = None;
            if !out.compact_auto {
                let f = float_arg(u, name, v)?;
                if !(f > 0.0 && f <= 1.0) {
                    return fail(
                        u,
                        format!("argument --compact-at: expected auto or a fraction in (0, 1]: '{v}'"),
                    );
                }
                out.compact_fraction = Some(f);
            }
        }
        "--compact-keep" => {
            let n = int(u, name, v)?;
            if n < 0 {
                return fail(
                    u,
                    format!("argument --compact-keep: expected a token count from 0: '{v}'"),
                );
            }
            out.compact_keep = Some(u32::try_from(n).map_err(|_| {
                u.message = format!("argument --compact-keep: expected a token count from 0: '{v}'");
                UsageError::Usage
            })?);
        }
        "--compact-memory" => out.compact_memory = Some(v.to_string()),
        "--slide-forget" => out.slide_forget = true,
        "--slide" => out.slide = true,
        "--slide-drift-gate" => out.slide_drift_gate = true,
        "--slide-graph" => out.slide_graph = Some(v.to_string()),
        "--parallel" => {
            out.parallel = v.to_string();
            out.parallel_named = true;
        }
        "--backend" => out.backend = v.to_string(),
        "--cortheon" => out.cortheon = true,
        "--myelin" => out.myelin = true,
        "--myelin-cache-dir" => out.myelin_cache_dir = Some(v.to_string()),
        "--myelin-no-cache" => out.myelin_no_cache = true,
        "--myelin-day0" => out.myelin_day0 = true,
        "--vision" => out.vision = true,
        "--vision-urls" => out.vision_urls = true,
        "--vision-pdf" => out.vision_pdf = true,
        "--vision-image-share" => {
            out.vision_image_share = if v == "fixed" {
                ImageShare::Fixed
            } else {
                ImageShare::Request
            };
        }
        "--vision-max-images" => {
            let n = int(u, name, v)?;
            if !(1..=64).contains(&n) {
                return fail(
                    u,
                    format!("argument --vision-max-images: expected 1 to 64 images: '{v}'"),
                );
            }
            out.vision_max_images = n as u32;
        }
        "--vision-max-videos" => {
            let n = int(u, name, v)?;
            if !(1..=16).contains(&n) {
                return fail(
                    u,
                    format!("argument --vision-max-videos: expected 1 to 16 videos: '{v}'"),
                );
            }
            out.vision_max_videos = n as u32;
        }
        "--vision-video-tokens" => {
            let n = int(u, name, v)?;
            if n < i64::from(VIDEO_FLOOR) || n > 262_144 {
                return fail(
                    u,
                    format!(
                        "argument --vision-video-tokens: expected 64 to 262144 tokens: '{v}'"
                    ),
                );
            }
            out.vision_video_tokens = n as u32;
            out.vision_video_tokens_set = true;
        }
        "--vision-image-tokens" => {
            let n = int(u, name, v)?;
            if !(16..=262_144).contains(&n) {
                return fail(
                    u,
                    format!(
                        "argument --vision-image-tokens: expected 16 to 262144 tokens: '{v}'"
                    ),
                );
            }
            out.vision_image_tokens = n as u32;
            out.vision_image_tokens_set = true;
        }
        "--silence-redraws" => {
            let n = int(u, name, v)?;
            out.redraw.max = Some(u8::try_from(n).map_err(|_| {
                u.message = format!(
                    "argument --silence-redraws: expected 0 to 255 redraws: '{v}'"
                );
                UsageError::Usage
            })?);
        }
        "--silence-redraw-budget-s" => out.redraw.budget_s = Some(float_arg(u, name, v)?),
        "--short-reply-ratio" => out.redraw.short_ratio = Some(float_arg(u, name, v)?),
        "--short-reply-chars-per-s" => {
            out.redraw.short_chars_per_s = Some(float_arg(u, name, v)?);
        }
        "--silence-redraw-controls" => {
            out.redraw.controls = Some(drama_allow::parse(v).map_err(|_| {
                u.message = format!(
                    "argument --silence-redraw-controls: expected comma-separated UTF-8 names without square brackets, or an empty list: '{v}'"
                );
                UsageError::Usage
            })?);
        }
        "--register-redraw-st" => out.redraw.register.st = Some(float_arg(u, name, v)?),
        "--register-redraw-high" => out.redraw.register.high = Some(float_arg(u, name, v)?),
        "--register-high-hz" => out.redraw.register.high_hz = Some(float_arg(u, name, v)?),
        "--glp" => out.glp = Some(glp_startup::with_path(out.glp.take(), v)),
        "--glp-alpha" => {
            let alpha = glp_startup::strength(v).ok_or_else(|| {
                u.message = format!(
                    "argument --glp-alpha: expected a finite strength above 0: '{v}'"
                );
                UsageError::Usage
            })?;
            out.glp = Some(glp_startup::with_alpha(out.glp.take(), alpha));
        }
        // handled by sub-modules above
        "--config" => {}
        _ => {
            // A store_true flag handled only via apply's sub-modules or with no
            // dedicated branch leaves its default; native validation ran in one.
        }
    }
    Ok(())
}

fn family_pairs_problem(text: &str) -> Option<&'static str> {
    let word = text.trim_matches(' ');
    if word == "none" || word == "card" {
        return None;
    }
    const FIELDS: [&str; 6] = [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
    ];
    for pair in word.split(',') {
        let pair = pair.trim_matches(' ');
        let Some((k, v)) = pair.split_once('=') else {
            return Some("expected name=value pairs of temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty");
        };
        if !FIELDS.contains(&k.trim()) || py_float(v.trim()).is_none() {
            return Some("expected name=value pairs of temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty");
        }
    }
    None
}

/// Why a serve cannot ask its engine to open.
///
/// Upstream: `cli.zig:484  pub fn request`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestError {
    OutOfMemory,
    GuidanceRequiresDrama,
    GlpRefused,
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RequestError::OutOfMemory => "OutOfMemory",
            RequestError::GuidanceRequiresDrama => "GuidanceRequiresDrama",
            RequestError::GlpRefused => "GlpRefused",
        })
    }
}

impl std::error::Error for RequestError {}

/// What a server asks of its engine, from its flags.
///
/// Upstream: `cli.zig:484  pub fn request`.
///
/// # Errors
/// [`RequestError`] for a CFG model mismatch or a refused control vector.
pub fn request<'a>(
    dir: &'a str,
    model_type: &'a str,
    args: &'a Args,
) -> Result<Open<'a>, RequestError> {
    let reclaim = std::env::var("TENSORFOLD_LEARN_RECLAIM_OTHERS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut open = Open::new(Path::new(dir), model_type);
    open.context = args.context;
    open.max_frames = args.max_frames;
    open.silence = if args.silence == tensorfold_core::speech_guard::Config::default() {
        None
    } else {
        Some(Feature::new(args.silence))
    };
    open.cfg_batched = args.cfg.batched;
    open.lanes = cli_parallel::parallel(&args.parallel).unwrap_or(8);
    open.lanes_fixed = cli_parallel::parallel_fixed(&args.parallel);
    open.drafts = !args.no_drafts;
    open.drafter = args.drafter.as_deref();
    open.drafter_name = args
        .drafter_name
        .as_deref()
        .or(args.drafter.as_deref());
    open.drafter_bits = args.drafter_bits;
    open.glp = glp_startup::engine(dir, model_type, &args.backend, args.glp.clone())
        .map_err(|_| RequestError::GlpRefused)?
        .map(Feature::new);
    open.rope_yarn = args.rope_yarn;
    open.record = args.record.as_deref();
    open.variant = args.variant.as_deref();
    open.kv8 = args.kv_cache == "fp8";
    open.prompt_int8 = args.prompt_precision == "int8";
    open.speed_up = args.speed_up.as_deref();
    open.prompt_cache_gib = if args.confidential {
        Some(0.0)
    } else {
        args.prompt_cache_gib
    };
    open.prompt_cache_over_cap = args.prompt_cache_over_cap;
    open.ssd_experts_gib = args.ssd_experts_gib;
    open.ple_on_ssd = args.ple_on_ssd;
    open.fsr_trace = args.fsr_trace.as_deref();
    open.learn = if args.learn {
        let path = args
            .learn_dir
            .clone()
            .or_else(tensorfold_lanes::prompt_imprint::default_root)
            .unwrap_or_default();
        Some(Box::leak(path.into_boxed_str()) as &'a str)
    } else if spills(args) {
        let path = tensorfold_lanes::rows_store::spill_root().unwrap_or_default();
        Some(Box::leak(path.into_boxed_str()) as &'a str)
    } else {
        None
    };
    open.learn_gib = if spills(args) {
        args.spill_gib
            .unwrap_or(0.0)
            .min(if args.learn { args.learn_gib } else { f64::INFINITY })
    } else {
        args.learn_gib
    };
    open.learn_min_free_gib = args.learn_min_free_gib;
    open.learn_conversations = saved_conversations(args);
    open.learn_daily_gib = args.learn_daily_gib;
    open.learn_reclaim_others = args.learn_reclaim_others || reclaim;
    open.learn_max_age_s = if args.spill_max_age_days == 0.0 {
        0
    } else {
        ((args.spill_max_age_days * 86_400.0).round() as u64).max(1)
    };
    open.spill = if !spills(args) {
        Spill::Off
    } else if args.learn {
        Spill::Finish
    } else {
        Spill::Evicted
    };
    open.slide = args.slide;
    open.slide_forget = args.slide && args.slide_forget;
    open.recall = args.recall;
    open.device = args.device;
    open.segments = args.segments;
    open.loops = args.loops;
    open.precision = args.precision;
    open.embedding_residency = args.embedding_residency;
    open.mtp_drafts = args.mtp_drafts;
    open.mtp_confidence = args.mtp_confidence;
    open.decode_share = args.decode_share;
    open.keep = if args.confidential {
        None
    } else {
        args.checkpoint_slots
    };
    open.tp = args.tp;
    open.execution_witness = args.execution_witness;
    open.rank = args.rank;
    open.given = Given {
        tp: args.tp_given,
        rank: args.rank_given,
    };
    open.master = &args.master;
    open.master_port = args.master_port;
    open.policy = &args.policy;
    open.vision = if args.vision {
        Some(VisionOpen {
            image_tokens: args.vision_image_tokens,
            image_tokens_set: args.vision_image_tokens_set,
            max_images: args.vision_max_images,
            video_tokens: args.vision_video_tokens,
            max_videos: args.vision_max_videos,
            image_share: args.vision_image_share,
            ..VisionOpen::default()
        })
    } else {
        None
    };
    open.myelin = args.myelin;
    open.myelin_cache_dir = args.myelin_cache_dir.as_deref();
    open.myelin_no_cache = args.myelin_no_cache;
    open.myelin_day0 = args.myelin_day0;
    drama_cfg::with_guidance(args.cfg, open).map_err(|_| RequestError::GuidanceRequiresDrama)
}

/// ``capabilities --json`` (cli_capabilities.zig): the engine side, then the
/// table's native flags and variables.
pub use crate::cli_capabilities::{capabilities, capabilities_for, Engines};

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(argv: &[&str]) -> Args {
        let v: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        let mut u = Usage::default();
        parse(&v, &mut u).unwrap_or_else(|_| panic!("refused: {}", u.message))
    }

    fn parse_err(argv: &[&str]) -> String {
        let v: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        let mut u = Usage::default();
        assert!(parse(&v, &mut u).is_err(), "{argv:?} parsed");
        u.message
    }

    /// Upstream: `cli_test.zig:10  test "stable profile: default and explicit spelling preserve every argument and engine open option"`.
    #[test]
    fn stable_profile_default_and_explicit_spelling_preserve_every_argument_and_engine_open_option() {
        for argv in [
            vec!["m"],
            vec!["m", "--learn-conversations", "--learn-dir=cache", "--prompt-cache-gib=2", "--parallel=4"],
            vec!["m", "--no-thinking", "--temperature=0.7", "--no-drafts"],
        ] {
            let plain = parse_ok(&argv);
            for suffix in [vec!["--profile", "stable"], vec!["--profile=stable"]] {
                let mut ext = argv.clone();
                ext.extend(suffix);
                let explicit = parse_ok(&ext);
                assert_eq!(plain, explicit);
                let a = request("d", "t", &plain).unwrap();
                let b = request("d", "t", &explicit).unwrap();
                assert_eq!(format!("{a:?}"), format!("{b:?}"));
            }
        }
        for argv in [
            vec!["m", "--profile"],
            vec!["m", "--profile="],
            vec!["m", "--profile=fast-exact"],
            vec!["m", "--profile=fast"],
            vec!["m", "--profile=Stable"],
            vec!["m", "--profile=unknown"],
            vec!["m", "--profile", "--no-thinking"],
        ] {
            assert!(parse_err(&argv).contains("--profile"));
        }
        let mut output = String::new();
        let _ = capabilities(&mut output, &Engines { version: "test", ..Engines::default() });
        assert!(output.contains("\"--profile\""));
        assert!(!output.contains("fast-exact"));
        let decoded: serde_json::Value = serde_json::from_str(&output).unwrap();
        let profiles = &decoded["profiles"];
        assert_eq!(profiles["default"], "stable");
        assert_eq!(profiles["available"], serde_json::json!(["stable"]));
        let entries = profiles["registered_switches"].as_array().unwrap();
        assert_eq!(entries.len(), tensorfold_core::profile::ENTRIES.len());
        for (json_entry, row) in entries.iter().zip(tensorfold_core::profile::ENTRIES.iter()) {
            assert_eq!(json_entry["id"], row.name());
            assert!(json_entry["stable"].is_null());
        }
    }

    /// Upstream: `cli_test.zig:49  test "stable profile: capabilities describe the shared paging variable by family without changing its name"`.
    #[test]
    fn stable_profile_capabilities_describe_the_shared_paging_variable_by_family() {
        let mut output = String::new();
        let _ = capabilities(&mut output, &Engines { version: "test", ..Engines::default() });
        let decoded: serde_json::Value = serde_json::from_str(&output).unwrap();
        let entries = decoded["profiles"]["registered_switches"].as_array().unwrap();
        let mut policies = 0usize;
        for row in entries {
            if row["id"] != "TF_KV_PAGES" {
                continue;
            }
            policies += 1;
            assert_eq!(row["backend"], "cuda");
            assert!(row["stable"].is_null());
            let families = row["families"].as_array().unwrap();
            if row["report_values"].is_null() {
                assert_eq!(row["syntax"], "auto");
                assert_eq!(families.len(), 2);
                for (f, want) in families.iter().zip(["glm5_next", "glm_moe_dsa"]) {
                    assert_eq!(f, want);
                }
            } else {
                let values = row["report_values"].as_array().unwrap();
                assert_eq!(values.len(), 2);
                assert_eq!(values[0], "0");
                assert_eq!(values[1], "all");
                assert_eq!(families.len(), 2);
                assert_eq!(families[0], "nemotron_h");
                assert_eq!(families[1], "nemotron_h_omni");
            }
        }
        assert_eq!(policies, 2);
    }

    /// Upstream: `cli_test.zig:76  test "max frames CLI bounds and engine request preserve the default"`.
    #[test]
    fn max_frames_cli_bounds_and_engine_request_preserve_the_default() {
        let defaults = parse_ok(&["m"]);
        assert_eq!(defaults.max_frames, None);
        assert_eq!(request("d", "fish_omni", &defaults).unwrap().max_frames, None);
        for value in ["1", "1024", "4096", "8190"] {
            let args = parse_ok(&["m", "--max-frames", value]);
            let expected: u32 = value.parse().unwrap();
            assert_eq!(args.max_frames, Some(expected));
            assert_eq!(
                request("d", "fish_omni", &args).unwrap().max_frames,
                args.max_frames
            );
        }
        for value in ["0", "-1", "8191", "4294967296", "nan", "1.5"] {
            parse_err(&["m", "--max-frames", value]);
        }
        parse_err(&["m", "--max-frames"]);
    }

    /// Upstream: `cli_test.zig:92  test "voices: CLI defaults and explicit catalog"`.
    #[test]
    fn voices_cli_defaults_and_explicit_catalog() {
        let defaults = parse_ok(&["m"]);
        assert_eq!(defaults.voices, None);
        assert_eq!(defaults.default_voice, "default");
        let named = parse_ok(&["m", "--voices", "catalog", "--default-voice=tone"]);
        assert_eq!(named.voices.as_deref(), Some("catalog"));
        assert_eq!(named.default_voice, "tone");
        parse_err(&["m", "--default-voice=../tone"]);
    }

    /// Upstream: `cli_test.zig:104  test "vision image budget: explicit large budgets reach the engine, with bounded CLI inputs"`.
    #[test]
    fn vision_image_budget_explicit_large_budgets_reach_the_engine_with_bounded_cli_inputs() {
        for value in ["16", "16384", "65536", "262144"] {
            let n: u32 = value.parse().unwrap();
            for argv in [
                vec!["m".to_string(), "--vision".into(), "--vision-image-tokens".into(), value.into()],
                vec!["m".to_string(), "--vision".into(), format!("--vision-image-tokens={value}")],
            ] {
                let args = {
                    let mut u = Usage::default();
                    parse(&argv, &mut u).unwrap()
                };
                let vision = request("d", "t", &args).unwrap().vision.unwrap();
                assert_eq!(vision.image_tokens, n);
                assert!(vision.image_tokens_set);
            }
        }
        let normal = request("d", "t", &parse_ok(&["m", "--vision"]))
            .unwrap()
            .vision
            .unwrap();
        assert_eq!(normal.image_tokens, 4096);
        assert!(!normal.image_tokens_set);
        assert_eq!(normal.image_share, ImageShare::Request);
        assert_eq!(
            request("d", "t", &parse_ok(&["m", "--vision", "--vision-image-share=fixed"]))
                .unwrap()
                .vision
                .unwrap()
                .image_share,
            ImageShare::Fixed
        );
        parse_err(&["m", "--vision", "--vision-image-share", "half"]);
        parse_err(&["m", "--vision-image-share", "fixed"]);
        for bad in ["15", "262145", "-1", "4294967296", "many"] {
            parse_err(&["m", "--vision", "--vision-image-tokens", bad]);
        }
    }

    /// Upstream: `cli_test.zig:133  test "allowed controls CLI is opt-in and validates name syntax only"`.
    #[test]
    fn allowed_controls_cli_is_opt_in_and_validates_name_syntax_only() {
        assert_eq!(parse_ok(&["m"]).allowed_controls, None);
        let on = parse_ok(&["m", "--allowed-controls", "sighs, laughs"]);
        assert_eq!(on.allowed_controls, Some(drama_allow::parse("sighs, laughs").unwrap()));
        let empty = parse_ok(&["m", "--allowed-controls="]);
        assert_eq!(empty.allowed_controls, Some(drama_allow::parse("").unwrap()));
        let open = parse_ok(&["m", "--allowed-controls", "whisper,unknown,gentle robot"]);
        assert_eq!(open.allowed_controls.unwrap().list, "whisper,unknown,gentle robot");
        parse_err(&["m", "--allowed-controls", "[whisper]"]);
        parse_err(&["m", "--allowed-controls"]);
        let mut out = String::new();
        let _ = capabilities(&mut out, &Engines { version: "test", ..Engines::default() });
        assert!(out.contains("\"--allowed-controls\": {}"));
    }

    /// Upstream: `cli_test.zig:156  test "silence redraw flags are opt-in and need a redraw count and the guard"`.
    #[test]
    fn silence_redraw_flags_are_opt_in_and_need_a_redraw_count_and_the_guard() {
        assert_eq!(parse_ok(&["m"]).redraw, crate::speech_redraw::Policy::default());
        let guard = ["m", "--silence-floor-dbfs=-60", "--silence-seconds=1"];
        let mut argv: Vec<&str> = guard.to_vec();
        argv.extend([
            "--silence-redraws", "2", "--silence-redraw-budget-s=30", "--silence-redraw-controls=",
            "--short-reply-ratio=0.25", "--short-reply-chars-per-s", "12",
        ]);
        let on = parse_ok(&argv);
        assert_eq!(on.redraw.max, Some(2));
        assert_eq!(on.redraw.budget_s, Some(30.0));
        assert_eq!(on.redraw.controls.as_ref().unwrap().list, "");
        assert_eq!(on.redraw.short_ratio, Some(0.25));
        assert_eq!(on.redraw.short_chars_per_s, Some(12.0));
        assert!(on.redraw.refusal("nemotron_h").is_some());
        let zero = parse_ok(&["m", "--silence-redraws=0"]);
        assert!(zero.redraw.refusal("nemotron_h").is_some());
        assert!(zero.redraw.refusal("fish_omni").is_none());
        for bad in [
            vec!["m", "--silence-redraws", "1"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraw-budget-s", "30"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraw-controls", "sighs"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "256"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "1", "--silence-redraw-budget-s", "0"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "1", "--silence-redraw-controls", "[sighs]"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--short-reply-ratio", "0.25", "--short-reply-chars-per-s", "12"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "1", "--short-reply-ratio", "0.25"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "1", "--short-reply-chars-per-s", "12"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "1", "--short-reply-ratio", "1", "--short-reply-chars-per-s", "12"],
            vec!["m", "--silence-floor-dbfs=-60", "--silence-seconds=1", "--silence-redraws", "1", "--short-reply-ratio", "0.25", "--short-reply-chars-per-s", "0"],
        ] {
            parse_err(&bad);
        }
        let mut out = String::new();
        let _ = capabilities(&mut out, &Engines { version: "test", ..Engines::default() });
        for flag in [
            "--silence-redraws", "--silence-redraw-budget-s", "--silence-redraw-controls",
            "--short-reply-ratio", "--short-reply-chars-per-s",
        ] {
            assert!(out.contains(&format!("\"{flag}\": {{}}")));
        }
    }

    /// Upstream: `cli_test.zig:190  test "register flags are opt-in, all or none, and may set a redraw budget without silence redraws"`.
    #[test]
    fn register_flags_are_opt_in_all_or_none_and_may_set_a_redraw_budget_without_silence_redraws() {
        assert!(!parse_ok(&["m"]).redraw.register.on());
        let rule = ["m", "--register-redraw-st", "6", "--register-redraw-high=50", "--register-high-hz", "300"];
        let mut with_budget = rule.to_vec();
        with_budget.push("--silence-redraw-budget-s");
        with_budget.push("30");
        let on = parse_ok(&with_budget);
        assert_eq!(
            on.redraw.register,
            crate::speech_register::Rule { st: Some(6.0), high: Some(50.0), high_hz: Some(300.0) }
        );
        assert_eq!(on.redraw.budget_s, Some(30.0));
        for bad in [
            vec!["m", "--register-redraw-st", "6"],
            vec!["m", "--register-redraw-high", "50", "--register-high-hz", "300"],
            vec!["m", "--register-redraw-st", "6", "--register-redraw-high=50"],
            vec!["m", "--register-redraw-st", "6", "--register-redraw-high=50", "--register-high-hz", "300", "--register-redraw-st", "0"],
            vec!["m", "--register-redraw-st", "6", "--register-redraw-high=50", "--register-high-hz", "300", "--register-high-hz", "700"],
            vec!["m", "--register-redraw-st", "6", "--register-redraw-high=50", "--register-high-hz", "300", "--silence-redraw-controls", "sighs"],
        ] {
            parse_err(&bad);
        }
        let mut out = String::new();
        let _ = capabilities(&mut out, &Engines { version: "test", ..Engines::default() });
        for flag in ["--register-redraw-st", "--register-redraw-high", "--register-high-hz"] {
            assert!(out.contains(&format!("\"{flag}\": {{}}")));
        }
    }

    /// Upstream: `cli_test.zig:221  test "parse and capabilities share the table"`.
    #[test]
    fn parse_and_capabilities_share_the_table() {
        let args = parse_ok(&[
            "/models/x", "--port", "9000", "--api-key=k1", "--api-key", "k2", "--no-thinking",
            "--reasoning-effort", "low",
        ]);
        assert_eq!(args.port, 9000);
        assert_eq!(args.api_key.len(), 2);
        assert!(!args.thinking);
        assert_eq!(parse_ok(&["m", "--drafter", "x"]).drafter.as_deref(), Some("x"));
        assert_eq!(parse_ok(&["m", "--drafter-bits", "0"]).drafter_bits, 0);
        parse_err(&["m", "--drafter-bits", "8"]);
        assert_eq!(parse_ok(&["m", "--record", "/r"]).record.as_deref(), Some("/r"));
        assert_eq!(parse_ok(&["m", "--kv-cache", "fp8"]).kv_cache, "fp8");
        parse_err(&["m", "--kv-cache", "int4"]);
        assert_eq!(parse_ok(&["m", "--prompt-precision", "int8"]).prompt_precision, "int8");
        parse_err(&["m", "--prompt-precision", "fp4"]);
        assert_eq!(parse_ok(&["m", "--reasoning-effort", "max"]).reasoning_effort.as_deref(), Some("max"));
        assert_eq!(parse_ok(&["m", "--prompt-cache-gib", "12.5"]).prompt_cache_gib, Some(12.5));
        assert_eq!(parse_ok(&["m", "--prompt-cache-gib", "0"]).prompt_cache_gib, Some(0.0));
        assert!(!parse_ok(&["m", "--prompt-cache-gib", "16"]).prompt_cache_over_cap);
        assert!(parse_ok(&["m", "--prompt-cache-gib", "16", "--prompt-cache-over-cap"]).prompt_cache_over_cap);
        assert!(parse_ok(&["m", "--learn"]).learn);
        let dir = parse_ok(&["m", "--learn-dir", "/x/y"]);
        assert!(dir.learn && dir.learn_dir.as_deref() == Some("/x/y"));
        let capped = parse_ok(&["m", "--learn-gib", "8"]);
        assert!(capped.learn && capped.learn_gib == 8.0);
        let talks = parse_ok(&["m", "--learn-conversations", "--learn-daily-gib", "2.5"]);
        assert!(talks.learn && talks.learn_conversations && talks.learn_daily_gib == 2.5);
        assert!(request("d", "t", &talks).unwrap().learn_conversations);
        assert!(!request("d", "t", &capped).unwrap().learn_conversations);
        let reclaim_args = parse_ok(&["m", "--learn-reclaim-others"]);
        assert!(request("d", "t", &reclaim_args).unwrap().learn_reclaim_others);
        assert!(!parse_ok(&["m"]).learn_reclaim_others);
        assert!(!parse_ok(&["m"]).recall);
        assert!(parse_ok(&["m", "--recall"]).recall);
        let named = parse_ok(&["m", "--recall-dir", "/r", "--recall-gib", "0.5", "--recall-read-only"]);
        assert!(named.recall && named.recall_read_only && named.recall_gib == 0.5);
        assert_eq!(named.recall_dir.as_deref(), Some("/r"));
        parse_err(&["m", "--recall-gib", "0.001"]);
        for bad in ["1e300", "inf", "nan", "-1", "17179869184"] {
            parse_err(&["m", "--prompt-cache-gib", bad]);
        }
        let mut out = String::new();
        let _ = capabilities(&mut out, &Engines { version: "0.6.5", ..Engines::default() });
        let doc = out.as_str();
        assert!(doc.contains("\"--no-thinking\": {}") && doc.contains("\"--learn-reclaim-others\": {}"));
        assert!(doc.contains("\"--recall-read-only\": {}") && doc.contains("\"--drafter\""));
        assert!(doc.contains("\"--compact-at\": {}"));
        let on = parse_ok(&["m", "--compact-at", "auto", "--compact-keep", "100", "--compact-memory", "notes"]);
        assert!(on.compact_auto);
        assert_eq!(on.compact_keep, Some(100));
        assert_eq!(on.compact_memory.as_deref(), Some("notes"));
        assert_eq!(parse_ok(&["m", "--slide-graph", "graph.json"]).slide_graph.as_deref(), Some("graph.json"));
        assert!(parse_ok(&["m", "--slide"]).slide);
        assert!(parse_ok(&["m", "--cortheon"]).cortheon);
        assert!(!parse_ok(&["m"]).cortheon && !parse_ok(&["m"]).log_json);
        assert!(parse_ok(&["m", "--log-json"]).log_json);
        assert!(doc.contains("\"--cortheon\": {}") && doc.contains("\"--log-json\": {}"));
        assert_eq!(parse_ok(&["m", "--compact-at", "0.5"]).compact_fraction, Some(0.5));
        parse_err(&["m", "--compact-at", "0"]);
        parse_err(&["m", "--compact-at", "2"]);
        parse_err(&["m", "--compact-keep", "-1"]);
        let urls = parse_ok(&["m", "--vision", "--vision-urls"]);
        assert!(urls.vision && urls.vision_urls);
        assert_eq!(parse_err(&["m", "--vision-urls"]), "--vision-urls needs --vision");
        let pdfs = parse_ok(&["m", "--vision", "--vision-pdf"]);
        assert!(pdfs.vision && pdfs.vision_pdf);
        assert_eq!(parse_err(&["m", "--vision-pdf"]), "--vision-pdf needs --vision");
        assert!(doc.contains("\"--vision-pdf\": {}"));
    }

    /// Upstream: `cli_test.zig:293  test "learned disk floor parses once with a finite byte-safe default and is a native capability"`.
    #[test]
    fn learned_disk_floor_parses_once_with_a_finite_byte_safe_default_and_is_a_native_capability() {
        let normal = parse_ok(&["m"]);
        assert_eq!(normal.learn_min_free_gib, 4.0);
        let explicit = parse_ok(&["m", "--learn-min-free-gib", "1.5"]);
        assert_eq!(explicit.learn_min_free_gib, 1.5);
        for bad in ["nan", "inf", "-1", "17179869184"] {
            parse_err(&["m", "--learn-min-free-gib", bad]);
        }
    }

    /// Upstream: `cli_test.zig:306  test "an engine is asked for what the flags say, and the defaults of the flags not given"`.
    #[test]
    fn an_engine_is_asked_for_what_the_flags_say_and_the_defaults_of_the_flags_not_given() {
        let defaults = Args::default();
        let plain = request("d", "t", &defaults).unwrap();
        assert_eq!(plain.dir, Path::new("d"));
        assert_eq!(plain.model_type, "t");
        assert_eq!(plain.learn, None);
        assert_eq!(plain.mtp_drafts, None);
        assert_eq!(plain.mtp_confidence, None);
        assert_eq!(plain.keep, None);
        assert_eq!(plain.tp, 1);
        assert_eq!(plain.rank, 0);
        assert_eq!(plain.master_port, 29551);
        assert_eq!(plain.lanes, 8);
        assert!(plain.drafts);
        assert_eq!(plain.device, None);
        assert_eq!(plain.segments, None);
        assert_eq!(plain.policy, "");
        assert_eq!(plain.master, "");
        let args = Args {
            tp: 4,
            rank: 1,
            master: "node0".into(),
            master_port: 29600,
            mtp_drafts: Some(2),
            mtp_confidence: Some(0.5),
            checkpoint_slots: Some(3),
            policy: "matrix=off".into(),
            ..Args::default()
        };
        let gpu = request("d", "t", &args).unwrap();
        assert_eq!(gpu.tp, 4);
        assert_eq!(gpu.rank, 1);
        assert_eq!(gpu.master, "node0");
        assert_eq!(gpu.master_port, 29600);
        assert_eq!(gpu.mtp_drafts, Some(2));
        assert_eq!(gpu.mtp_confidence, Some(0.5));
        assert_eq!(gpu.keep, Some(3));
        assert_eq!(gpu.policy, "matrix=off");
    }

    /// Upstream: `cli_test.zig:330  test "--device and --segments: CUDA builds serve them, values checked; --speed-up is the Mac build's"`.
    #[test]
    fn device_and_segments_cuda_builds_serve_them_values_checked_speed_up_is_the_mac_builds() {
        let cuda_build = CUDA_BUILD;
        if cuda_build {
            let args = parse_ok(&["m", "--device", "1", "--segments=2"]);
            assert_eq!(args.device, Some(1));
            assert_eq!(args.segments, Some(2));
        } else {
            parse_err(&["m", "--device", "1"]);
        }
        if cuda_build {
            parse_err(&["m", "--speed-up", "pair.json"]);
        } else {
            assert_eq!(parse_ok(&["m", "--speed-up", "pair.json"]).speed_up.as_deref(), Some("pair.json"));
        }
        let mut out = Args::default();
        let mut u = Usage::default();
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--device", "0", &mut u).unwrap());
        assert_eq!(out.device, Some(0));
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--device", "-1", &mut u).is_err());
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--segments", "0", &mut u).is_err());
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--segments", "4", &mut u).unwrap());
        assert_eq!(out.segments, Some(4));
        assert!(!crate::cli_gpu_flags::cuda_flag(&mut out, "--port", "1", &mut u).unwrap());
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--loops", "4", &mut u).unwrap());
        assert_eq!(request("d", "dory", &out).unwrap().loops, Some(4));
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--loops", "-1", &mut u).is_err());
        assert!(parallel_fixed("3") && !parallel_fixed("auto") && !parallel_fixed("x"));
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--rope-yarn", "4", &mut u).unwrap());
        assert_eq!(request("d", "qwen3_5_moe", &out).unwrap().rope_yarn, Some(4.0));
        assert!(crate::cli_gpu_flags::cuda_flag(&mut out, "--rope-yarn", "four", &mut u).is_err());
        if cuda_build {
            assert_eq!(parse_ok(&["m", "--rope-yarn", "2"]).rope_yarn, Some(2.0));
        }
    }

    /// Upstream: `cli_test.zig:360  test "the GPU engine's flags: refused and unlisted unless the backend serves them, values checked"`.
    #[test]
    fn the_gpu_engines_flags_refused_and_unlisted_unless_the_backend_serves_them_values_checked() {
        let gated = [
            ["--tp", "2", "--tp"],
            ["--rank", "0", "--tp"],
            ["--master", "node0", "--tp"],
            ["--master-port", "29600", "--tp"],
            ["--rank-secret", "/k", "--tp"],
            ["--policy", "matrix=off", "--policy"],
            ["--mtp-drafts", "2", "--mtp-drafts"],
            ["--mtp-confidence", "0.5", "--mtp-confidence"],
            ["--checkpoint-slots", "3", "--checkpoint-slots"],
            ["--spill-gib", "2", "--spill-gib"],
        ];
        let mut out = String::new();
        let _ = capabilities(&mut out, &Engines { version: "0", ..Engines::default() });
        for g in gated {
            let listed = out.contains(&format!("\"{}\"", g[0]));
            assert_eq!(served_by(NATIVE_SERVES, g[2]), listed);
            if !listed {
                parse_err(&["m", g[0], g[1]]);
            }
        }
        assert!(served_by(&["--tp", "--policy"], "--tp")
            && !served_by(&["--tp"], "--policy")
            && !served_by(&[], "--tp"));
        let mut args = Args::default();
        let mut u = Usage::default();
        for (name, value) in [
            ("--tp", "4"), ("--rank", "2"), ("--master", "node0"), ("--master-port", "29600"),
            ("--mtp-drafts", "2"), ("--mtp-confidence", "0.5"), ("--checkpoint-slots", "3"),
            ("--spill-gib", "1.5"), ("--policy", "matrix=off"), ("--policy", "kernels=reference"),
        ] {
            assert!(crate::cli_gpu_flags::gpu_flag(&mut args, name, value, &mut u).unwrap());
        }
        assert_eq!(args.spill_gib, Some(1.5));
        assert_eq!(args.tp, 4);
        assert_eq!(args.rank, 2);
        assert_eq!(args.master, "node0");
        assert_eq!(args.master_port, 29600);
        assert_eq!(args.mtp_drafts, Some(2));
        assert_eq!(args.mtp_confidence, Some(0.5));
        assert_eq!(args.checkpoint_slots, Some(3));
        assert_eq!(args.policy, "matrix=off,kernels=reference");
        crate::cli_gpu_flags::ranks(&mut u, &args).unwrap();
        args.rank = 4;
        assert!(crate::cli_gpu_flags::ranks(&mut u, &args).is_err());
        for (name, value) in [
            ("--rank", "-1"), ("--master-port", "70000"), ("--mtp-drafts", "65"),
            ("--mtp-confidence", "1.5"), ("--checkpoint-slots", "-1"), ("--spill-gib", "-1"),
            ("--spill-gib", "nan"), ("--policy", "matrix"),
        ] {
            assert!(crate::cli_gpu_flags::gpu_flag(&mut args, name, value, &mut u).is_err());
        }
        assert!(!crate::cli_gpu_flags::gpu_flag(&mut args, "--port", "1", &mut u).unwrap());
    }

    /// Upstream: `cli_test.zig:400  test "--spill-gib asks the engine for the conversation store, spilling only what RAM evicts, and is off without it"`.
    #[test]
    fn spill_gib_asks_the_engine_for_the_conversation_store_spilling_only_what_ram_evicts_and_is_off_without_it() {
        let defaults = Args::default();
        let plain = request("d", "t", &defaults).unwrap();
        assert_eq!(plain.spill, Spill::Off);
        assert_eq!(plain.learn, None);
        assert!(!plain.learn_conversations);
        assert_eq!(plain.learn_gib, 32.0);
        let zero_args = Args { spill_gib: Some(0.0), ..Args::default() };
        let zero = request("d", "t", &zero_args).unwrap();
        assert_eq!(zero.spill, Spill::Off);
        assert_eq!(zero.learn, None);
        assert!(!zero.learn_conversations);
        assert_eq!(zero.learn_gib, 32.0);
        let alone_args = Args {
            spill_gib: Some(2.0),
            checkpoint_slots: Some(3),
            ..Args::default()
        };
        let alone = request("d", "t", &alone_args).unwrap();
        assert_eq!(alone.spill, Spill::Evicted);
        assert!(alone.learn_conversations);
        assert_eq!(alone.learn_gib, 2.0);
        assert!(alone.learn.unwrap().ends_with("/.cache/tensorfold/spilled"));
        assert_eq!(alone.keep, Some(3));
        let both_args = Args {
            spill_gib: Some(8.0),
            learn: true,
            learn_conversations: true,
            learn_dir: Some("/x".into()),
            ..Args::default()
        };
        let both = request("d", "t", &both_args).unwrap();
        assert_eq!(both.spill, Spill::Finish);
        assert!(both.learn_conversations);
        assert_eq!(both.learn_gib, 8.0);
        assert_eq!(both.learn, Some("/x"));
        let capped_args = Args {
            spill_gib: Some(64.0),
            learn: true,
            learn_conversations: true,
            learn_gib: 16.0,
            ..Args::default()
        };
        let capped = request("d", "t", &capped_args).unwrap();
        assert_eq!(capped.spill, Spill::Finish);
        assert_eq!(capped.learn_gib, 16.0);
        let mut u = Usage::default();
        spill_with(&Args { spill_gib: Some(2.0), ..Args::default() }, &mut u).unwrap();
        spill_with(&Args { spill_gib: Some(2.0), learn: true, learn_conversations: true, ..Args::default() }, &mut u).unwrap();
        spill_with(&Args { learn: true, ..Args::default() }, &mut u).unwrap();
        let err = spill_with(&Args { spill_gib: Some(2.0), learn: true, ..Args::default() }, &mut u).unwrap_err();
        assert_eq!(err, UsageError::Usage);
        assert!(u.message.starts_with("--spill-gib writes evicted states to the conversation store"));
    }

    /// Upstream: `cli_test.zig:431  test "silence guard flags are opt-in and reach native open options"`.
    #[test]
    fn silence_guard_flags_are_opt_in_and_reach_native_open_options() {
        assert!(!parse_ok(&["m"]).silence.enabled());
        assert!(parse_ok(&["m", "--silence-seconds=0"]).silence.refusal("nemotron_h").is_some());
        let args = parse_ok(&["m", "--silence-floor-dbfs=-80", "--silence-seconds", "0.5"]);
        let opened = request("m", "drama3", &args).unwrap();
        let silence = opened.silence.as_ref().unwrap().downcast_ref::<tensorfold_core::speech_guard::Config>().unwrap();
        assert_eq!(*silence, args.silence);
        assert!(silence.enabled());
        parse_err(&["m", "--silence-seconds", "1"]);
        parse_err(&["m", "--silence-seconds", "nan"]);
        let onset = parse_ok(&["m", "--silence-floor-dbfs=-80", "--silence-seconds", "2", "--silence-onset-s", "1", "--silence-onset-voiced-s", "0.5"]);
        let opened = request("m", "drama3", &onset).unwrap();
        let got = opened.silence.as_ref().unwrap().downcast_ref::<tensorfold_core::speech_guard::Config>().unwrap();
        assert_eq!(got.floor_dbfs, Some(-80.0));
        assert_eq!(got.seconds, Some(2.0));
        assert_eq!(got.onset_seconds, Some(1.0));
        assert_eq!(got.onset_voiced_seconds, Some(0.5));
        parse_err(&["m", "--silence-floor-dbfs=-80", "--silence-seconds", "2", "--silence-onset-s", "1"]);
        parse_err(&["m", "--silence-onset-s=0"]);
    }

    /// Upstream: `cli_test.zig:452  test "runtime library: capabilities serializes found and missing dependencies with escaped descriptions"`.
    #[test]
    fn runtime_library_capabilities_serializes_found_and_missing_dependencies_with_escaped_descriptions() {
        use tensorfold_core::platform::optional_libraries as libs;
        let specs = [libs::spec(libs::Id::Nccl), libs::spec(libs::Id::Cublaslt)];
        let mut rows: Vec<libs::Status> = specs
            .iter()
            .enumerate()
            .map(|(i, s)| libs::Status {
                name: s.name,
                feature: s.feature,
                soname: s.names[0],
                found: i == 0,
                install: s.install,
                usable: None,
                problem: None,
            })
            .collect();
        rows[1].install = "install the \"runtime\"";
        rows[1].usable = Some(false);
        rows[1].problem = Some("wrong \"version\"".into());
        let mut out = String::new();
        let _ = capabilities(
            &mut out,
            &Engines { version: "test", optional_libraries: &rows, ..Engines::default() },
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let values = parsed["optional_libraries"].as_array().unwrap();
        assert_eq!(values.len(), 2);
        assert_eq!(values[0]["found"], true);
        assert_eq!(values[1]["found"], false);
        assert_eq!(values[0]["soname"], libs::spec(libs::Id::Nccl).names[0]);
        assert_eq!(values[1]["install"], rows[1].install);
        assert!(values[0]["usable"].is_null());
        assert_eq!(values[1]["usable"], false);
        assert_eq!(values[1]["problem"], rows[1].problem.as_deref().unwrap());
    }

    /// Upstream: `cli_test.zig:472  test "capabilities: a p2p summary appears only when the engine gives one, as its own object"`.
    #[test]
    fn capabilities_a_p2p_summary_appears_only_when_the_engine_gives_one_as_its_own_object() {
        let mut none = String::new();
        let _ = capabilities(&mut none, &Engines { version: "test", ..Engines::default() });
        assert!(!none.contains("p2p"));
        let mut out = String::new();
        let _ = capabilities(
            &mut out,
            &Engines {
                version: "test",
                p2p: Some("{\"driver\":\"580.65.06\",\"gpus\":[],\"pairs\":[]}"),
                ..Engines::default()
            },
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["p2p"]["driver"], "580.65.06");
    }

    /// Upstream: `cli_test.zig:485  test "--silence-mid-s is opt-in, needs the tail guard and reaches native open options"`.
    #[test]
    fn silence_mid_s_is_opt_in_needs_the_tail_guard_and_reaches_native_open_options() {
        assert_eq!(parse_ok(&["m"]).silence.mid_seconds, None);
        let args = parse_ok(&["m", "--silence-floor-dbfs=-80", "--silence-seconds", "10", "--silence-mid-s", "3", "--silence-mid-min-voiced-s", "1"]);
        let opened = request("m", "drama3", &args).unwrap();
        let got = opened.silence.as_ref().unwrap().downcast_ref::<tensorfold_core::speech_guard::Config>().unwrap();
        assert_eq!(got.mid_seconds, Some(3.0));
        assert_eq!(got.mid_min_voiced_s, Some(1.0));
        parse_err(&["m", "--silence-floor-dbfs=-80", "--silence-seconds", "10", "--silence-mid-s", "3"]);
        parse_err(&["m", "--silence-floor-dbfs=-80", "--silence-mid-s", "3"]);
        parse_err(&["m", "--silence-floor-dbfs=-80", "--silence-seconds", "3", "--silence-mid-s", "3"]);
    }

    /// Upstream: `cli_test.zig:497  test "prompt precision: parsing and request forwarding cover defaults, explicit modes and refusals"`.
    #[test]
    fn prompt_precision_parsing_and_request_forwarding_cover_defaults_explicit_modes_and_refusals() {
        for (i, argv) in [
            vec!["m"],
            vec!["m", "--prompt-precision", "bf16"],
            vec!["m", "--prompt-precision", "int8"],
        ]
        .into_iter()
        .enumerate()
        {
            let args = parse_ok(&argv);
            assert_eq!(args.prompt_precision, if i == 2 { "int8" } else { "bf16" });
            assert_eq!(request("d", "t", &args).unwrap().prompt_int8, i == 2);
        }
        for argv in [
            vec!["m", "--prompt-precision"],
            vec!["m", "--prompt-precision", "unknown"],
            vec!["m", "--prompt-precision", "fp4"],
        ] {
            parse_err(&argv);
        }
    }

    /// Upstream: `cli_test.zig:514  test "prompt cache disk: new spellings ask the engine for exactly the legacy conversation store"`.
    #[test]
    fn prompt_cache_disk_new_spellings_ask_the_engine_for_exactly_the_legacy_conversation_store() {
        let legacy = parse_ok(&["m", "--learn-conversations", "--learn-dir", "cache with spaces"]);
        for argv in [
            vec!["m", "--prompt-cache-disk", "cache with spaces"],
            vec!["m", "--prompt-cache-disk=cache with spaces"],
            vec!["m", "--learn", "--prompt-cache-disk=cache with spaces"],
            vec!["m", "--prompt-cache-disk=cache with spaces", "--learn"],
        ] {
            let named = parse_ok(&argv);
            assert_eq!(named, legacy);
        }
        let plain_args = parse_ok(&["m"]);
        let defaults = request("d", "t", &plain_args).unwrap();
        assert_eq!(defaults.learn, None);
        assert!(!defaults.learn_conversations);
        assert_eq!(defaults.spill, Spill::Off);
    }

    /// Upstream: `cli_test.zig:532  test "prompt cache disk: mixed spellings refuse both flag orders and name the conflict"`.
    #[test]
    fn prompt_cache_disk_mixed_spellings_refuse_both_flag_orders_and_name_the_conflict() {
        let named = [vec!["--prompt-cache-disk", "cache"], vec!["--prompt-cache-disk=cache"]];
        let legacy = [
            vec!["--learn-dir", "cache"],
            vec!["--learn-dir=cache"],
            vec!["--learn-dir", "other"],
            vec!["--learn-dir=other"],
            vec!["--learn-conversations"],
        ];
        for new in &named {
            for old in &legacy {
                for reverse in [false, true] {
                    let mut argv: Vec<String> = vec!["m".into()];
                    let (first, second) = if reverse { (old, new) } else { (new, old) };
                    argv.extend(first.iter().map(|s| s.to_string()));
                    argv.extend(second.iter().map(|s| s.to_string()));
                    let mut u = Usage::default();
                    assert!(parse(&argv, &mut u).is_err());
                    assert!(u.message.contains("--prompt-cache-disk"));
                    let old_raw = old[0];
                    let old_name = old_raw.split('=').next().unwrap();
                    assert!(u.message.contains(old_name));
                }
            }
        }
        for argv in [
            vec!["m", "--learn-conversations", "--learn-dir=cache", "--prompt-cache-disk=cache"],
            vec!["m", "--prompt-cache-disk=cache", "--learn-conversations", "--learn-dir=cache"],
        ] {
            parse_err(&argv);
        }
    }

    /// Upstream: `cli_test.zig:554  test "prompt cache disk: repeated same spelling keeps last-value precedence and existing disk limits"`.
    #[test]
    fn prompt_cache_disk_repeated_same_spelling_keeps_last_value_precedence_and_existing_disk_limits() {
        for argv in [
            vec!["m", "--prompt-cache-disk=old", "--prompt-cache-disk=new"],
            vec!["m", "--learn-dir=old", "--learn-dir=new", "--learn-conversations"],
            vec!["m", "--learn-conversations", "--learn-dir=old", "--learn-dir=new"],
        ] {
            let parsed = parse_ok(&argv);
            let opened = request("d", "t", &parsed).unwrap();
            assert_eq!(opened.learn, Some("new"));
            assert!(opened.learn_conversations);
        }
        let mut named = parse_ok(&["m", "--prompt-cache-disk=cache", "--prompt-cache-gib=2", "--learn-gib=16", "--learn-daily-gib=3", "--learn-min-free-gib=1"]);
        named.spill_gib = Some(8.0);
        let mut u = Usage::default();
        spill_with(&named, &mut u).unwrap();
        let opened = request("d", "t", &named).unwrap();
        assert_eq!(opened.learn, Some("cache"));
        assert!(opened.learn_conversations);
        assert_eq!(opened.spill, Spill::Finish);
        assert_eq!(opened.learn_gib, 8.0);
        assert_eq!(opened.prompt_cache_gib, Some(2.0));
        assert_eq!(opened.learn_daily_gib, 3.0);
        assert_eq!(opened.learn_min_free_gib, 1.0);
    }

    /// Upstream: `cli_test.zig:576  test "prompt cache disk: missing and empty directories are usage errors and the flag is advertised"`.
    #[test]
    fn prompt_cache_disk_missing_and_empty_directories_are_usage_errors_and_the_flag_is_advertised() {
        for argv in [
            vec!["m", "--prompt-cache-disk"],
            vec!["m", "--prompt-cache-disk", "--no-thinking"],
            vec!["m", "--prompt-cache-disk="],
            vec!["m", "--prompt-cache-disk", ""],
        ] {
            let msg = parse_err(&argv);
            assert!(msg.contains("--prompt-cache-disk"), "{msg}");
        }
        let dash = parse_ok(&["m", "--prompt-cache-disk=--cache"]);
        assert_eq!(dash.learn_dir.as_deref(), Some("--cache"));
        let mut output = String::new();
        let _ = capabilities(&mut output, &Engines { version: "test", ..Engines::default() });
        assert!(output.contains("\"--prompt-cache-disk\": {}"));
    }

    /// Upstream: `voice_cli.zig:31  test "voice CLI: --request-voices and --manage-voices default off and are switches"`.
    #[test]
    fn voice_cli_request_voices_and_manage_voices_default_off_and_are_switches() {
        assert_eq!(parse_ok(&["m"]).voice, crate::voice_cli::Flags::default());
        assert_eq!(parse_ok(&["m", "--request-voices"]).voice, crate::voice_cli::Flags { inline_voices: true, manage: false });
        assert_eq!(
            parse_ok(&["m", "--manage-voices", "--request-voices"]).voice,
            crate::voice_cli::Flags { inline_voices: true, manage: true }
        );
    }

    /// Upstream: `video_jobs_test.zig:347  test "video_jobs_test. the store's
    /// flags parse with defaults and refuse zero or past their bounds"`.
    #[test]
    fn video_store_flags_parse_with_defaults_and_refuse_zero_or_past_their_bounds() {
        let plain = parse_ok(&["m"]);
        assert_eq!(plain.video_store_mib, 512);
        assert_eq!(plain.video_ttl_seconds, 3600);
        assert_eq!(plain.video_max_jobs, 32);
        assert_eq!(plain.video_queue_depth, 4);
        let given = parse_ok(&[
            "m",
            "--video-store-mib",
            "64",
            "--video-ttl-seconds",
            "60",
            "--video-max-jobs",
            "4",
            "--video-queue-depth",
            "2",
        ]);
        assert_eq!(given.video_store_mib, 64);
        assert_eq!(given.video_ttl_seconds, 60);
        assert_eq!(given.video_max_jobs, 4);
        assert_eq!(given.video_queue_depth, 2);
        for (flag, past) in [
            ("--video-store-mib", "1048577"),
            ("--video-ttl-seconds", "31536001"),
            ("--video-max-jobs", "4097"),
            ("--video-queue-depth", "257"),
        ] {
            for bad in ["0", past] {
                let msg = parse_err(&["m", flag, bad]);
                assert!(msg.contains(flag), "{flag} {bad}: {msg}");
            }
        }
    }
}
