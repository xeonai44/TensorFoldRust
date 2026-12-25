//! --confidential: serve starts only when nothing keeps request content on
//! disk, sends it out or dumps it.
//!
//! Port of `zig/src/server/confidential.zig` (216 lines). The CLI argument
//! record keeps the fields this decision reads (upstream `cli_args.zig` Args);
//! the environment is an owned map so a test never mutates the process
//! environment. Process hardening is behind the [`Ops`] trait; the real
//! implementation is [`NativeOps`].

use std::collections::BTreeMap;

/// TensorFold's settings and the loader's injection variables; HOME, PATH,
/// TMPDIR and HF_* stay allowed.
///
/// Upstream: `confidential.zig:7  const prefixes`.
const PREFIXES: &[&str] = &[
    "TENSORFOLD_",
    "TF_",
    "FZ_",
    "GLM_",
    "GEMMA_",
    "MCDMA_",
    "XPU_",
    "DYLD_",
    "LD_",
    "GLIBC_TUNABLES",
    "CUDA_ENABLE_",
    "CUDA_COREDUMP_",
    "CUDA_INJECTION",
    "NVTX_INJECTION",
    "MTL_CAPTURE",
    "METAL_CAPTURE",
    "MTL_DEBUG_LAYER",
    "METAL_DEVICE_WRAPPER_TYPE",
    "MTL_SHADER_VALIDATION",
];

/// Accelerator library, compiler and kernel paths; every NCCL_*_PLUGIN name
/// is refused separately.
///
/// Upstream: `confidential.zig:18  const path_names`.
const PATH_NAMES: &[&str] = &[
    "NCCL_NET_LIBRARY",
    "ZE_DRIVERS",
    "ZE_LIBRARY_PATH",
    "ROCBLAS_TENSILE_LIBRARY",
    "HIPBLASLT_TENSILE_LIBRARY",
    "HIPBLASLT_EXTOP_LIBRARY_PATH",
    "MIOPEN_DEVICE_LIB_PATH",
    "MIOPEN_COMPILER",
    "MIOPEN_CUSTOM_CACHE_DIR",
    "MIOPEN_KERNELS_PATH",
    "MIOPEN_CACHE_DIR",
    "MIOPEN_GCN_ASM_PATH",
];

/// Credentials the engine reads for opt-in features (`--cortheon`'s web
/// search): none stays in a confidential process.
///
/// Upstream: `confidential.zig:38  const credential_names`.
const CREDENTIAL_NAMES: &[&str] = &["BRAVE_SEARCH_API_KEY"];

/// The serve flags the confidential decision reads, mirroring the fields of
/// upstream's `cli_args.zig` Args (the port's CLI has no single record yet).
#[derive(Clone, Debug)]
pub struct Args {
    pub record: Option<String>,
    pub prompt_cache_gib: Option<f64>,
    pub checkpoint_slots: Option<i64>,
    /// `--prompt-cache-disk` or `--learn-conversations`.
    pub learn_conversations: bool,
    pub learn: bool,
    pub recall: bool,
    pub slide: bool,
    pub slide_graph: Option<String>,
    pub spill_gib: Option<f64>,
    pub spill_max_age_days: f64,
    pub compact_memory: Option<String>,
    pub fsr_trace: Option<String>,
    pub cortheon: bool,
    pub tp: u32,
    pub tp_given: bool,
    pub speed_up: Option<String>,
    pub vision_urls: bool,
    pub vision_pdf: bool,
    pub voice: Voice,
    pub vision: bool,
    pub confidential: bool,
}

impl Default for Args {
    fn default() -> Args {
        Args {
            record: None,
            prompt_cache_gib: None,
            checkpoint_slots: None,
            learn_conversations: false,
            learn: false,
            recall: false,
            slide: false,
            slide_graph: None,
            spill_gib: None,
            spill_max_age_days: 7.0,
            compact_memory: None,
            fsr_trace: None,
            cortheon: false,
            tp: 1,
            tp_given: false,
            speed_up: None,
            vision_urls: false,
            vision_pdf: false,
            voice: Voice::default(),
            vision: false,
            confidential: false,
        }
    }
}

/// The voice-management flags upstream carries in `Args.voice`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Voice {
    pub manage: bool,
}

type Env = BTreeMap<String, String>;

/// The first flag that keeps request content on disk, sends it to another
/// process or fetches its URLs; `None`: none.
///
/// Upstream: `confidential.zig:41  pub fn kept`.
pub fn kept(args: &Args) -> Option<&'static str> {
    let checks: [(&'static str, bool); 18] = [
        ("--record", args.record.is_some()),
        (
            "--prompt-cache-gib",
            args.prompt_cache_gib.unwrap_or(0.0) > 0.0,
        ),
        (
            "--checkpoint-slots",
            args.checkpoint_slots.unwrap_or(0) > 0,
        ),
        (
            "--prompt-cache-disk or --learn-conversations",
            args.learn_conversations,
        ),
        ("--learn", args.learn),
        ("--recall", args.recall),
        ("--slide", args.slide || args.slide_graph.is_some()),
        ("--spill-gib", args.spill_gib.unwrap_or(0.0) > 0.0),
        ("--spill-max-age", args.spill_max_age_days != 7.0),
        ("--compact-memory", args.compact_memory.is_some()),
        ("--fsr-route-trace", args.fsr_trace.is_some()),
        ("--cortheon", args.cortheon),
        ("--tp", args.tp > 1),
        ("--speed-up", args.speed_up.is_some()),
        ("--vision-urls", args.vision_urls),
        ("--vision-pdf", args.vision_pdf),
        ("--manage-voices", args.voice.manage),
        ("--vision", args.vision),
    ];
    for (flag, set) in checks {
        if set {
            return Some(flag);
        }
    }
    None
}

/// The refused variables `env` sets, sorted by name; their values are never
/// read.
///
/// Upstream: `confidential.zig:63  pub fn settings`.
pub fn settings(env: &Env) -> Vec<String> {
    let mut names: Vec<String> = env
        .keys()
        .filter(|name| refused(name))
        .cloned()
        .collect();
    names.sort();
    names
}

/// Upstream: `confidential.zig:72  fn refused`.
fn refused(name: &str) -> bool {
    if PREFIXES.iter().any(|p| name.starts_with(p)) {
        return true;
    }
    if PATH_NAMES.contains(&name) || CREDENTIAL_NAMES.contains(&name) {
        return true;
    }
    name.starts_with("NCCL_") && name.ends_with("_PLUGIN")
}

/// Why a confidential start is refused, naming flags and variables but never
/// a value; `None`: it may start.
///
/// Upstream: `confidential.zig:80  pub fn refusal`.
pub fn refusal(args: &Args, env: &Env) -> Option<String> {
    if !args.confidential {
        return None;
    }
    if let Some(flag) = kept(args) {
        return Some(format!(
            "--confidential refuses {flag}: it keeps, sends or fetches request content"
        ));
    }
    let names = settings(env);
    if names.is_empty() {
        return None;
    }
    Some(format!(
        "--confidential reads no TensorFold or loader setting from the environment: unset {}",
        names.join(", ")
    ))
}

/// The exact TracerPid value in Linux self-status; every absent, duplicate or
/// malformed field fails closed.
///
/// Upstream: `confidential.zig:91  pub fn tracerPid`.
pub fn tracer_pid(status: &str) -> Result<u32, TracerStatusInvalid> {
    let label = "TracerPid:";
    let mut found: Option<u32> = None;
    for line in status.split('\n') {
        let Some(rest) = line.strip_prefix(label) else {
            continue;
        };
        if found.is_some() {
            return Err(TracerStatusInvalid);
        }
        let value = rest.trim_matches([' ', '\t', '\r']);
        if value.is_empty() || !value.bytes().all(|ch| ch.is_ascii_digit()) {
            return Err(TracerStatusInvalid);
        }
        found = Some(value.parse::<u32>().map_err(|_| TracerStatusInvalid)?);
    }
    found.ok_or(TracerStatusInvalid)
}

/// The one TracerPid error. Upstream: `error{TracerStatusInvalid}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TracerStatusInvalid;

impl std::fmt::Display for TracerStatusInvalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TracerStatusInvalid")
    }
}

impl std::error::Error for TracerStatusInvalid {}

/// `struct xsw_usage` from `<sys/sysctl.h>`: three `u64`s, a `u32` page size
/// and a 32-bit `boolean_t`.
///
/// Upstream: `confidential.zig:140  pub const SwapUsage`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapUsage {
    pub total: u64,
    pub avail: u64,
    pub used: u64,
    pub pagesize: u32,
    pub encrypted: i32,
}

const _: () = assert!(std::mem::size_of::<SwapUsage>() == 32);

/// The process-hardening refusals; the names match upstream's error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardenError {
    AlreadyTraced,
    TracerStatusUnavailable,
    TracerStatusInvalid,
    NoCoreLimit,
    Undumpable,
    DenyAttach,
    LockedMemoryLimitExceeded,
    PermissionDenied,
    SystemResources,
    UnsupportedOperation,
    SwapUnencrypted,
    SwapUnreadable,
    Unsupported,
    WrongOrder,
}

impl std::fmt::Display for HardenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HardenError::AlreadyTraced => "AlreadyTraced",
            HardenError::TracerStatusUnavailable => "TracerStatusUnavailable",
            HardenError::TracerStatusInvalid => "TracerStatusInvalid",
            HardenError::NoCoreLimit => "NoCoreLimit",
            HardenError::Undumpable => "Undumpable",
            HardenError::DenyAttach => "DenyAttach",
            HardenError::LockedMemoryLimitExceeded => "LockedMemoryLimitExceeded",
            HardenError::PermissionDenied => "PermissionDenied",
            HardenError::SystemResources => "SystemResources",
            HardenError::UnsupportedOperation => "UnsupportedOperation",
            HardenError::SwapUnencrypted => "SwapUnencrypted",
            HardenError::SwapUnreadable => "SwapUnreadable",
            HardenError::Unsupported => "Unsupported",
            HardenError::WrongOrder => "WrongOrder",
        })
    }
}

impl std::error::Error for HardenError {}

/// Real process operations; tests replace only these hooks, never the
/// confidential decision or error mapping.
///
/// Upstream: `confidential.zig:118  pub const native_ops`.
pub trait Ops {
    fn tracer_status(&self, buf: &mut [u8]) -> Result<Vec<u8>, HardenError>;
    fn core_limit(&self) -> Result<(), HardenError>;
    fn no_dump(&self) -> Result<(), HardenError>;
    fn deny_attach(&self) -> Result<(), HardenError>;
    fn swap_usage(&self) -> Result<SwapUsage, HardenError>;
    fn lock_memory(&self) -> Result<(), HardenError>;
}

/// The native process operations.
pub struct NativeOps;

impl Ops for NativeOps {
    fn tracer_status(&self, _buf: &mut [u8]) -> Result<Vec<u8>, HardenError> {
        #[cfg(target_os = "linux")]
        {
            std::fs::read("/proc/self/status")
                .map_err(|_| HardenError::TracerStatusUnavailable)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(HardenError::UnsupportedOperation)
        }
    }

    fn core_limit(&self) -> Result<(), HardenError> {
        #[cfg(unix)]
        {
            let limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: setrlimit reads the two rlim_t fields from a valid local
            // struct and does not retain the pointer.
            let rc = unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limit) };
            if rc != 0 {
                return Err(HardenError::NoCoreLimit);
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            Err(HardenError::Unsupported)
        }
    }

    fn no_dump(&self) -> Result<(), HardenError> {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: prctl(PR_SET_DUMPABLE, 0) takes scalar arguments only.
            let rc = unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) };
            if rc != 0 {
                return Err(HardenError::Undumpable);
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(HardenError::UnsupportedOperation)
        }
    }

    fn deny_attach(&self) -> Result<(), HardenError> {
        #[cfg(target_os = "macos")]
        {
            // PT_DENY_ATTACH from <sys/ptrace.h> (macOS).
            const PT_DENY_ATTACH: i32 = 31;
            // SAFETY: ptrace with PT_DENY_ATTACH takes a null address/data and
            // does not dereference pointers.
            let rc = unsafe {
                libc::ptrace(
                    PT_DENY_ATTACH,
                    0,
                    std::ptr::null_mut::<libc::c_char>(),
                    0,
                )
            };
            if rc != 0 {
                return Err(HardenError::DenyAttach);
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HardenError::UnsupportedOperation)
        }
    }

    fn swap_usage(&self) -> Result<SwapUsage, HardenError> {
        #[cfg(target_os = "macos")]
        {
            let mut usage = SwapUsage::default();
            let mut len = std::mem::size_of::<SwapUsage>();
            // SAFETY: sysctlbyname reads a NUL-terminated name and writes at
            // most `len` bytes into the valid local `usage`; `len` is updated
            // with the bytes written.
            let rc = unsafe {
                libc::sysctlbyname(
                    c"vm.swapusage".as_ptr(),
                    (&mut usage as *mut SwapUsage).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc != 0 || len != std::mem::size_of::<SwapUsage>() {
                return Err(HardenError::SwapUnreadable);
            }
            Ok(usage)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HardenError::SwapUnreadable)
        }
    }

    fn lock_memory(&self) -> Result<(), HardenError> {
        #[cfg(unix)]
        {
            // SAFETY: mlockall takes flag bits only and has no pointers.
            let rc = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
            if rc == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error().raw_os_error();
            Err(if err == Some(libc::ENOMEM) {
                HardenError::LockedMemoryLimitExceeded
            } else if err == Some(libc::EPERM) {
                HardenError::PermissionDenied
            } else if err == Some(libc::EINVAL) {
                HardenError::UnsupportedOperation
            } else {
                HardenError::SystemResources
            })
        }
        #[cfg(not(unix))]
        {
            Err(HardenError::UnsupportedOperation)
        }
    }
}

/// Upstream: `confidential.zig:151  fn hardenWith`.
pub fn harden_with<O: Ops + ?Sized>(ops: &O) -> Result<(), HardenError> {
    if cfg!(windows) {
        return Err(HardenError::Unsupported);
    }
    #[cfg(target_os = "linux")]
    {
        let mut status_buf = [0u8; 16 * 1024];
        let status = ops.tracer_status(&mut status_buf)?;
        let text = String::from_utf8_lossy(&status);
        if tracer_pid(&text).map_err(|_| HardenError::TracerStatusInvalid)? != 0 {
            return Err(HardenError::AlreadyTraced);
        }
        ops.core_limit().map_err(|_| HardenError::NoCoreLimit)?;
        ops.no_dump()?;
        let status_after = ops.tracer_status(&mut status_buf)?;
        let text = String::from_utf8_lossy(&status_after);
        if tracer_pid(&text).map_err(|_| HardenError::TracerStatusInvalid)? != 0 {
            return Err(HardenError::AlreadyTraced);
        }
    }
    #[cfg(all(not(target_os = "linux"), not(windows)))]
    {
        ops.core_limit().map_err(|_| HardenError::NoCoreLimit)?;
        #[cfg(target_os = "macos")]
        ops.deny_attach()?;
    }
    #[cfg(target_os = "macos")]
    {
        let usage = ops.swap_usage().map_err(|_| HardenError::SwapUnencrypted)?;
        if usage.encrypted == 0 {
            return Err(HardenError::SwapUnencrypted);
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        ops.lock_memory()
    }
}

/// No core dumps, no ordinary debugger, no swap readable at rest; every
/// failure refuses confidential startup.
///
/// Upstream: `confidential.zig:176  pub fn harden`.
pub fn harden() -> Result<(), HardenError> {
    harden_with(&NativeOps)
}

/// The refusal text for a hardening error.
///
/// Upstream: `confidential.zig:180  fn hardenRefusal`.
pub fn harden_refusal(err: HardenError) -> &'static str {
    match err {
        HardenError::AlreadyTraced => {
            "--confidential refuses to start with an existing tracer (TracerPid is nonzero)"
        }
        HardenError::TracerStatusUnavailable => {
            "--confidential could not read /proc/self/status to determine whether a tracer is attached"
        }
        HardenError::TracerStatusInvalid => {
            "--confidential found missing or invalid TracerPid state"
        }
        HardenError::NoCoreLimit => "--confidential could not set RLIMIT_CORE to zero",
        HardenError::Undumpable => "--confidential could not make the process non-dumpable",
        HardenError::DenyAttach => "--confidential could not deny debugger attachment",
        HardenError::LockedMemoryLimitExceeded => {
            "--confidential could not lock process memory against swap: raise RLIMIT_MEMLOCK (ulimit -l) before restart"
        }
        HardenError::PermissionDenied | HardenError::SystemResources => {
            "--confidential could not lock process memory against swap; check RLIMIT_MEMLOCK and system permissions"
        }
        HardenError::UnsupportedOperation => {
            "--confidential cannot lock process memory against swap on this platform"
        }
        HardenError::SwapUnencrypted => {
            "--confidential needs encrypted swap on macOS; vm.swapusage reports it off or unreadable"
        }
        _ => "--confidential could not complete process hardening",
    }
}

/// The refusal, then `harden` once it may start: every serving entry point
/// calls it before anything loads.
///
/// Upstream: `confidential.zig:199  pub fn enforceWith`.
pub fn enforce_with<O: Ops + ?Sized>(
    args: &Args,
    env: Option<&Env>,
    ops: &O,
) -> Option<String> {
    if !args.confidential {
        return None;
    }
    let empty = Env::new();
    if let Some(why) = refusal(args, env.unwrap_or(&empty)) {
        return Some(why);
    }
    match harden_with(ops) {
        Ok(()) => None,
        Err(err) => Some(harden_refusal(err).to_string()),
    }
}

/// Pre-main loader injection cannot be undone; refusal and hardening follow.
/// The loader policy is confined through the ported core policy; output
/// confinement (`confidential_output.zig`) remains a separate missing module.
///
/// Upstream: `confidential.zig:209  pub fn enforce`.
pub fn enforce(args: &Args, env: Option<&Env>) -> Option<String> {
    if !args.confidential {
        return None;
    }
    if let Some(why) = enforce_with(args, env, &NativeOps) {
        return Some(why);
    }
    tensorfold_core::platform::load_policy::confine();
    crate::confidential_output::confine();
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &[(&str, &str)]) -> Env {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn confidential() -> Args {
        Args {
            confidential: true,
            ..Args::default()
        }
    }

    /// Mirrors `confidential_test.zig:11`.
    #[test]
    fn off_by_default_and_a_plain_start_with_home_path_and_hf_set_is_not_refused() {
        let env = env_of(&[
            ("TENSORFOLD_REQUEST_LOG", "/tmp/log"),
            ("LD_LIBRARY_PATH", "/tmp/loader"),
        ]);
        assert!(!Args::default().confidential);
        assert_eq!(refusal(&Args::default(), &env), None);
        let clean = env_of(&[
            ("HOME", "x"),
            ("PATH", "x"),
            ("TMPDIR", "x"),
            ("HF_HUB_CACHE", "x"),
            ("HF_HUB_OFFLINE", "x"),
            ("HF_HOME", "x"),
        ]);
        let on = Args {
            confidential: true,
            prompt_cache_gib: Some(0.0),
            ..Args::default()
        };
        assert!(on.confidential);
        assert_eq!(refusal(&on, &clean), None);
    }

    /// Mirrors `confidential_test.zig:37`.
    #[test]
    fn each_flag_that_keeps_or_sends_request_content_names_itself() {
        let env = Env::new();
        let cases: [(&str, Args); 18] = [
            (
                "--record",
                Args {
                    record: Some("/tmp/rows".into()),
                    ..Args::default()
                },
            ),
            (
                "--prompt-cache-gib",
                Args {
                    prompt_cache_gib: Some(2.0),
                    ..Args::default()
                },
            ),
            (
                "--prompt-cache-disk or --learn-conversations",
                Args {
                    learn_conversations: true,
                    ..Args::default()
                },
            ),
            (
                "--learn",
                Args {
                    learn: true,
                    ..Args::default()
                },
            ),
            (
                "--recall",
                Args {
                    recall: true,
                    ..Args::default()
                },
            ),
            (
                "--slide",
                Args {
                    slide: true,
                    ..Args::default()
                },
            ),
            (
                "--slide",
                Args {
                    slide_graph: Some("/tmp/graph".into()),
                    ..Args::default()
                },
            ),
            (
                "--compact-memory",
                Args {
                    compact_memory: Some("/tmp/notes".into()),
                    ..Args::default()
                },
            ),
            (
                "--cortheon",
                Args {
                    cortheon: true,
                    ..Args::default()
                },
            ),
            (
                "--vision-urls",
                Args {
                    vision: true,
                    vision_urls: true,
                    ..Args::default()
                },
            ),
            (
                "--vision-pdf",
                Args {
                    vision: true,
                    vision_pdf: true,
                    ..Args::default()
                },
            ),
            (
                "--manage-voices",
                Args {
                    voice: Voice { manage: true },
                    ..Args::default()
                },
            ),
            (
                "--vision",
                Args {
                    vision: true,
                    ..Args::default()
                },
            ),
            (
                "--checkpoint-slots",
                Args {
                    checkpoint_slots: Some(1),
                    ..Args::default()
                },
            ),
            (
                "--fsr-route-trace",
                Args {
                    fsr_trace: Some("/tmp/trace".into()),
                    ..Args::default()
                },
            ),
            (
                "--spill-gib",
                Args {
                    spill_gib: Some(1.0),
                    ..Args::default()
                },
            ),
            (
                "--spill-max-age",
                Args {
                    spill_max_age_days: 0.0,
                    ..Args::default()
                },
            ),
            (
                "--tp",
                Args {
                    tp: 2,
                    tp_given: true,
                    ..Args::default()
                },
            ),
        ];
        for (flag, case) in cases {
            let args = Args {
                confidential: true,
                ..case
            };
            assert_eq!(kept(&args), Some(flag));
            let why = refusal(&args, &env).expect("refused");
            assert!(why.contains(flag), "{why} lacks {flag}");
        }
        assert_eq!(
            kept(&confidential()),
            None
        );
    }

    /// Mirrors `confidential_test.zig:80`.
    #[test]
    fn every_tensorfold_and_loader_variable_set_is_named_sorted_and_its_value_never_shown() {
        let env = env_of(&[
            ("HOME", "/tmp/home"),
            ("TF_TIMING", "secret-value-1"),
            ("TENSORFOLD_REQUEST_LOG", "secret-value-2"),
            ("MCDMA_RPC_LIBRARY", "secret-value-3"),
            ("DYLD_INSERT_LIBRARIES", "secret-value-4"),
            ("LD_LIBRARY_PATH", "secret-value-5"),
            ("HF_HUB_CACHE", "/tmp/hub"),
        ]);
        let why = refusal(&confidential(), &env).expect("refused");
        assert!(why.ends_with(
            "unset DYLD_INSERT_LIBRARIES, LD_LIBRARY_PATH, MCDMA_RPC_LIBRARY, TENSORFOLD_REQUEST_LOG, TF_TIMING"
        ));
        assert!(!why.contains("secret-value"));
        for name in [
            "FZ_X",
            "GLM_X",
            "XPU_DUMP",
            "TF_NCCL_LIB",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
            "DYLD_FRAMEWORK_PATH",
            "DYLD_INSERT_LIBRARIES",
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "LD_AUDIT",
            "LD_ORIGIN_PATH",
            "LD_HWCAP_MASK",
            "LD_BIND_NOW",
            "GLIBC_TUNABLES",
        ] {
            for value in ["v", ""] {
                let one = env_of(&[(name, value)]);
                assert_eq!(settings(&one), vec![name.to_string()]);
            }
        }
    }

    /// Mirrors `confidential_test.zig:108`.
    #[test]
    fn accelerator_plugin_and_kernel_paths_refuse_empty_values_too() {
        for name in [
            "NCCL_TUNER_PLUGIN",
            "NCCL_PROFILER_PLUGIN",
            "NCCL_NET_PLUGIN",
            "NCCL_COLLNET_PLUGIN",
            "NCCL_EXAMPLE_PLUGIN",
            "NCCL_NET_LIBRARY",
            "ZE_DRIVERS",
            "ZE_LIBRARY_PATH",
            "ROCBLAS_TENSILE_LIBRARY",
            "HIPBLASLT_TENSILE_LIBRARY",
            "HIPBLASLT_EXTOP_LIBRARY_PATH",
            "MIOPEN_DEVICE_LIB_PATH",
            "MIOPEN_COMPILER",
            "MIOPEN_CUSTOM_CACHE_DIR",
            "MIOPEN_KERNELS_PATH",
            "MIOPEN_CACHE_DIR",
            "MIOPEN_GCN_ASM_PATH",
        ] {
            for value in ["v", ""] {
                let one = env_of(&[(name, value)]);
                assert_eq!(settings(&one), vec![name.to_string()]);
            }
        }
    }

    /// Mirrors `confidential_test.zig:128`.
    #[test]
    fn a_credential_the_engine_reads_for_an_opt_in_feature_is_named_and_its_value_never_shown() {
        let one = env_of(&[("BRAVE_SEARCH_API_KEY", "bsk-planted-value")]);
        assert_eq!(settings(&one), vec!["BRAVE_SEARCH_API_KEY".to_string()]);
        let why = refusal(&confidential(), &one).expect("refused");
        assert!(why.contains("BRAVE_SEARCH_API_KEY"));
        assert!(!why.contains("bsk-planted-value"));
    }

    /// Mirrors `confidential_test.zig:139`.
    #[test]
    fn tuning_controls_and_miopen_performance_databases_stay_allowed() {
        let allowed = env_of(&[
            ("NCCL_ALGO", "v"),
            ("NCCL_PROTO", "v"),
            ("NCCL_COMM_ID", "v"),
            ("ZE_AFFINITY_MASK", "v"),
            ("ROCBLAS_LAYER", "v"),
            ("HIPBLASLT_LOG_LEVEL", "v"),
            ("HIPBLASLT_TUNING_FILE", "v"),
            ("MIOPEN_SYSTEM_DB_PATH", "v"),
            ("MIOPEN_USER_DB_PATH", "v"),
        ]);
        assert!(settings(&allowed).is_empty());
    }

    mod test_ops {
        use super::super::{HardenError, Ops, SwapUsage};
        use std::cell::RefCell;

        #[allow(dead_code)]
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub enum Failure {
            None,
            Status,
            Core,
            Dump,
            LockLimit,
            LockUnsupported,
            SwapUnreadable,
        }

        #[allow(dead_code)]
        struct State {
            status: String,
            second_status: Option<String>,
            status_reads: u8,
            failure: Failure,
            step: u8,
            swap: SwapUsage,
            swap_reads: u8,
        }

        impl Default for State {
            fn default() -> State {
                State {
                    status: "Name:\ttest\nTracerPid:\t0\n".into(),
                    second_status: None,
                    status_reads: 0,
                    failure: Failure::None,
                    step: 0,
                    swap: SwapUsage {
                        total: 1 << 30,
                        avail: 1 << 29,
                        used: 1 << 29,
                        pagesize: 16384,
                        encrypted: 1,
                    },
                    swap_reads: 0,
                }
            }
        }

        thread_local! {
            static STATE: RefCell<State> = RefCell::new(State::default());
        }

        #[cfg(target_os = "linux")]
        const AFTER_STATUS: u8 = 1;
        #[cfg(not(target_os = "linux"))]
        const AFTER_STATUS: u8 = 0;
        #[allow(dead_code)]
        pub const AFTER_ALL: u8 = AFTER_STATUS + 3;

        pub fn reset() {
            STATE.with(|s| *s.borrow_mut() = State::default());
        }

        #[allow(dead_code)]
        pub fn set_status(status: &str) {
            STATE.with(|s| s.borrow_mut().status = status.into());
        }

        #[allow(dead_code)]
        pub fn set_second_status(status: Option<&str>) {
            STATE.with(|s| s.borrow_mut().second_status = status.map(str::to_string));
        }

        pub fn set_failure(failure: Failure) {
            STATE.with(|s| s.borrow_mut().failure = failure);
        }

        pub fn set_swap(mut f: impl FnMut(&mut SwapUsage)) {
            STATE.with(|s| f(&mut s.borrow_mut().swap));
        }

        pub fn step() -> u8 {
            STATE.with(|s| s.borrow().step)
        }

        #[allow(dead_code)]
        pub fn status_reads() -> u8 {
            STATE.with(|s| s.borrow().status_reads)
        }

        pub fn swap_reads() -> u8 {
            STATE.with(|s| s.borrow().swap_reads)
        }

        pub struct TestOps;

        impl Ops for TestOps {
            fn tracer_status(&self, _buf: &mut [u8]) -> Result<Vec<u8>, HardenError> {
                STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    let second = st.status_reads != 0;
                    if !second && st.step != 0 {
                        return Err(HardenError::WrongOrder);
                    }
                    if second && st.step != AFTER_STATUS + 2 {
                        return Err(HardenError::WrongOrder);
                    }
                    st.status_reads += 1;
                    if !second {
                        st.step = 1;
                    }
                    if st.failure == Failure::Status {
                        return Err(HardenError::TracerStatusUnavailable);
                    }
                    let current = if second {
                        st.second_status
                            .clone()
                            .unwrap_or_else(|| st.status.clone())
                    } else {
                        st.status.clone()
                    };
                    Ok(current.into_bytes())
                })
            }

            fn core_limit(&self) -> Result<(), HardenError> {
                STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    if st.step != AFTER_STATUS {
                        return Err(HardenError::WrongOrder);
                    }
                    st.step += 1;
                    if st.failure == Failure::Core {
                        return Err(HardenError::NoCoreLimit);
                    }
                    if st.second_status.is_some() {
                        return Ok(());
                    }
                    super::native_ops_ref().core_limit()
                })
            }

            fn no_dump(&self) -> Result<(), HardenError> {
                STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    if st.step != AFTER_STATUS + 1 {
                        return Err(HardenError::WrongOrder);
                    }
                    st.step += 1;
                    if st.failure == Failure::Dump {
                        return Err(HardenError::Undumpable);
                    }
                    if st.second_status.is_some() {
                        return Ok(());
                    }
                    super::native_ops_ref().no_dump()
                })
            }

            fn deny_attach(&self) -> Result<(), HardenError> {
                STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    if st.step != AFTER_STATUS + 1 {
                        return Err(HardenError::WrongOrder);
                    }
                    st.step += 1;
                    if st.failure == Failure::Dump {
                        return Err(HardenError::DenyAttach);
                    }
                    super::native_ops_ref().deny_attach()
                })
            }

            fn swap_usage(&self) -> Result<SwapUsage, HardenError> {
                STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    if st.step != AFTER_STATUS + 2 {
                        return Err(HardenError::WrongOrder);
                    }
                    st.step += 1;
                    st.swap_reads += 1;
                    if st.failure == Failure::SwapUnreadable {
                        return Err(HardenError::SwapUnreadable);
                    }
                    Ok(st.swap)
                })
            }

            fn lock_memory(&self) -> Result<(), HardenError> {
                if cfg!(target_os = "macos") {
                    return Err(HardenError::UnsupportedOperation);
                }
                STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    if st.step != AFTER_STATUS + 2 {
                        return Err(HardenError::WrongOrder);
                    }
                    st.step += 1;
                    if st.failure == Failure::LockLimit {
                        return Err(HardenError::LockedMemoryLimitExceeded);
                    }
                    if st.failure == Failure::LockUnsupported {
                        return Err(HardenError::UnsupportedOperation);
                    }
                    Ok(())
                })
            }
        }
    }

    fn native_ops_ref() -> NativeOps {
        NativeOps
    }

    /// Mirrors `confidential_test.zig:215`.
    #[test]
    fn no_core_dumps_dumpability_hardening_and_memory_locking_happen_in_order() {
        test_ops::reset();
        let env = Env::new();
        assert_eq!(enforce_with(&confidential(), Some(&env), &test_ops::TestOps), None);
        assert_eq!(test_ops::step(), test_ops::AFTER_ALL);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:240`.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_existing_tracer_refuses_startup_before_dumpability_or_memory_locking() {
        test_ops::reset();
        test_ops::set_status("Name:\ttest\nTracerPid:\t4321\n");
        let env = Env::new();
        let why = enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(why.contains("existing tracer"));
        assert!(why.contains("TracerPid"));
        assert_eq!(test_ops::step(), 1);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:256`.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_tracer_on_the_second_read_refuses_before_memory_locking() {
        test_ops::reset();
        test_ops::set_second_status(Some("Name:\ttest\nTracerPid:\t42\n"));
        let env = Env::new();
        let why = enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(why.contains("existing tracer"));
        assert_eq!(test_ops::status_reads(), 2);
        assert_eq!(test_ops::step(), test_ops::AFTER_STATUS + 2);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:271`.
    #[cfg(target_os = "linux")]
    #[test]
    fn unknown_tracer_state_and_memory_lock_failure_are_clear_refusals() {
        let env = Env::new();
        test_ops::reset();
        test_ops::set_status("Name:\ttest\n");
        let invalid = enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(invalid.contains("invalid TracerPid"));
        assert_eq!(test_ops::step(), 1);
        test_ops::reset();
        test_ops::set_failure(test_ops::Failure::Status);
        let unreadable =
            enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(unreadable.contains("could not read /proc/self/status"));
        assert_eq!(test_ops::step(), 1);
        test_ops::reset();
        test_ops::set_failure(test_ops::Failure::LockLimit);
        let limited = enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(limited.contains("RLIMIT_MEMLOCK"));
        assert_eq!(test_ops::step(), test_ops::AFTER_ALL);
        test_ops::reset();
        test_ops::set_failure(test_ops::Failure::LockUnsupported);
        let unsupported =
            enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(unsupported.contains("cannot lock process memory"));
        assert_eq!(test_ops::step(), test_ops::AFTER_ALL);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:305`.
    #[cfg(target_os = "linux")]
    #[test]
    fn core_limit_and_dumpability_failures_stop_before_memory_locking() {
        let env = Env::new();
        test_ops::reset();
        test_ops::set_failure(test_ops::Failure::Core);
        let core = enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(core.contains("RLIMIT_CORE"));
        assert_eq!(test_ops::step(), 2);
        test_ops::reset();
        test_ops::set_failure(test_ops::Failure::Dump);
        let dump = enforce_with(&confidential(), Some(&env), &test_ops::TestOps).expect("refused");
        assert!(dump.contains("non-dumpable"));
        assert_eq!(test_ops::step(), 3);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:327`.
    #[test]
    fn non_confidential_startup_does_no_process_hardening() {
        test_ops::reset();
        let env = Env::new();
        assert_eq!(
            enforce_with(&Args::default(), Some(&env), &test_ops::TestOps),
            None
        );
        assert_eq!(test_ops::step(), 0);
    }

    /// Mirrors `confidential_test.zig:338`.
    #[test]
    fn tracerpid_parsing_is_exact_and_fails_closed() {
        assert_eq!(tracer_pid("Name:\ttest\nTracerPid:\t0\n"), Ok(0));
        assert_eq!(tracer_pid("TracerPid: 1234\r\n"), Ok(1234));
        for status in [
            "",
            "Name:\ttest\n",
            "TracerPid:\n",
            "TracerPid:x\n",
            "TracerPid:0 junk\n",
            "TracerPid:4294967296\n",
            "TracerPid:0\nTracerPid:1\n",
        ] {
            assert_eq!(tracer_pid(status), Err(TracerStatusInvalid));
        }
    }

    /// Mirrors `confidential_test.zig:349`.
    #[test]
    fn the_gpu_drivers_dump_injection_and_capture_variables_are_refused() {
        for name in [
            "CUDA_ENABLE_COREDUMP_ON_EXCEPTION",
            "CUDA_ENABLE_USER_TRIGGERED_COREDUMP",
            "CUDA_COREDUMP_FILE",
            "CUDA_INJECTION64_PATH",
            "MTL_CAPTURE_ENABLED",
            "METAL_CAPTURE_ENABLED",
            "MTL_DEBUG_LAYER",
            "METAL_DEVICE_WRAPPER_TYPE",
            "MTL_SHADER_VALIDATION",
        ] {
            let one = env_of(&[(name, "1")]);
            assert_eq!(settings(&one).len(), 1);
        }
        let allowed = env_of(&[
            ("CUDA_VISIBLE_DEVICES", "0"),
            ("CUDA_HOME", "0"),
            ("MTL_HUD_ENABLED", "0"),
        ]);
        assert!(settings(&allowed).is_empty());
    }

    /// Mirrors `confidential_test.zig:432`.
    #[test]
    fn more_than_one_rank_and_the_two_mac_link_are_refused_and_so_is_image_input_one_rank_starts() {
        assert_eq!(
            kept(&Args {
                confidential: true,
                tp: 2,
                tp_given: true,
                ..Args::default()
            }),
            Some("--tp")
        );
        assert_eq!(
            kept(&Args {
                confidential: true,
                speed_up: Some("/tmp/link.json".into()),
                ..Args::default()
            }),
            Some("--speed-up")
        );
        assert_eq!(
            kept(&Args {
                confidential: true,
                tp: 1,
                tp_given: true,
                ..Args::default()
            }),
            None
        );
        assert_eq!(
            kept(&Args {
                confidential: true,
                vision: true,
                ..Args::default()
            }),
            Some("--vision")
        );
    }

    /// Mirrors `confidential_test.zig:468`.
    #[test]
    fn gemma_draft_trace_which_logs_content_by_presence_is_refused_set_to_1_or_empty() {
        for value in ["1", ""] {
            let env = env_of(&[("GEMMA_DRAFT_TRACE", value)]);
            assert_eq!(refusal(&Args::default(), &env), None);
            let why = refusal(&confidential(), &env).expect("refused");
            assert!(why.ends_with("unset GEMMA_DRAFT_TRACE"));
        }
    }

    const SWAP_MESSAGE: &str =
        "--confidential needs encrypted swap on macOS; vm.swapusage reports it off or unreadable";

    /// Mirrors `confidential_test.zig:505`.
    #[cfg(target_os = "macos")]
    #[test]
    fn on_macos_encrypted_swap_stands_in_for_memory_locking_read_after_debugger_denial() {
        test_ops::reset();
        let env = Env::new();
        assert_eq!(enforce_with(&confidential(), Some(&env), &test_ops::TestOps), None);
        assert_eq!(test_ops::swap_reads(), 1);
        assert_eq!(test_ops::step(), test_ops::AFTER_ALL);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:520`.
    #[cfg(target_os = "macos")]
    #[test]
    fn on_macos_unencrypted_or_unreadable_swap_refuses_startup_with_the_fixed_message() {
        let env = Env::new();
        test_ops::reset();
        test_ops::set_swap(|u| u.encrypted = 0);
        assert_eq!(
            enforce_with(&confidential(), Some(&env), &test_ops::TestOps).as_deref(),
            Some(SWAP_MESSAGE)
        );
        assert_eq!(test_ops::step(), test_ops::AFTER_ALL);
        test_ops::reset();
        test_ops::set_failure(test_ops::Failure::SwapUnreadable);
        assert_eq!(
            enforce_with(&confidential(), Some(&env), &test_ops::TestOps).as_deref(),
            Some(SWAP_MESSAGE)
        );
        assert_eq!(test_ops::swap_reads(), 1);
        test_ops::reset();
    }

    /// Mirrors `confidential_test.zig:541`.
    #[cfg(target_os = "macos")]
    #[test]
    fn this_macs_vm_swapusage_reads_through_sysctlbyname() {
        let usage = NativeOps.swap_usage().expect("read");
        assert!(usage.pagesize > 0);
    }

    /// Mirrors `confidential_test.zig:548`.
    #[test]
    fn spill_age_storage_flags_the_default_is_accepted_and_an_explicit_override_names_the_age_flag() {
        for days in [0.0, 0.5, 1.0, 8.0] {
            assert_eq!(
                kept(&Args {
                    spill_max_age_days: days,
                    ..Args::default()
                }),
                Some("--spill-max-age")
            );
        }
        assert_eq!(kept(&Args::default()), None);
        assert_eq!(
            kept(&Args {
                spill_max_age_days: 7.0,
                ..Args::default()
            }),
            None
        );
    }
}
