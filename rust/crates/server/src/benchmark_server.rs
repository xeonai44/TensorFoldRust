//! A command's own serve child, the benchmark's lock, flags and name by
//! default: port, readiness and a stop that reaps.
//!
//! Port of `zig/src/server/benchmark_server.zig` (427 lines).

use crate::benchmark_log::Sink;
use crate::benchmark_sse;
use crate::benchmark_stream::{self, Fetch, FetchFailed};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// Upstream: `benchmark_server.zig:19  pub const served_name`.
pub const SERVED_NAME: &str = ".tensorfold-benchmark";

/// What the child serves: this executable, the checkpoint directory and the benchmark's settings.
///
/// Upstream: `benchmark_server.zig:22  pub const Plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub exe: String,
    pub dir: String,
    pub backend: String,
    pub tokens: u32,
    pub context: Option<i64>,
    pub drafter_dir: Option<String>,
    pub serial: bool,
    pub kv_cache: String,
}

impl Plan {
    pub fn new(exe: &str, dir: &str, backend: &str, tokens: u32) -> Plan {
        Plan {
            exe: exe.to_string(),
            dir: dir.to_string(),
            backend: backend.to_string(),
            tokens,
            context: None,
            drafter_dir: None,
            serial: false,
            kv_cache: "bf16".into(),
        }
    }
}

/// What a failed start or stop says: the benchmark's words unless a command gives its own.
///
/// Upstream: `benchmark_server.zig:25  pub const Words`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Words {
    pub log: String,
    pub spawn: String,
    pub exited: String,
    pub timed_out: String,
    pub stuck: String,
}

impl Default for Words {
    fn default() -> Words {
        Words {
            log: "Benchmark server could not start; check local checkpoint and directory permissions".into(),
            spawn: "Could not start the benchmark server; check the TensorFold installation".into(),
            exited: "Benchmark server exited during startup; check the checkpoint and backend toolchain".into(),
            timed_out: "Benchmark server startup timed out after".into(),
            stuck: "Benchmark server did not exit after termination; cleanup is incomplete".into(),
        }
    }
}

/// ``argv`` replaces the child's command line (tests use a stand-in); ``tail`` gets an exited child's last log lines.
///
/// Upstream: `benchmark_server.zig:34  pub const Options`.
#[derive(Clone, Debug)]
pub struct Options {
    pub startup_timeout_s: f64,
    pub grace_ms: u32,
    pub bench_dir: String,
    pub argv: Option<Vec<String>>,
    /// The name the serving line and ``/v1/models`` must show.
    pub served: String,
    /// Hold ``bench_dir/.lock`` while the child runs; without it ``bench_dir`` only holds the starting child's log.
    pub lock: bool,
    /// The child in a process group of its own, so a terminal's Ctrl-C reaches only this process.
    pub own_group: bool,
    /// The probes' bearer; normally also the child's only API key (none for a benchmark).
    pub key: Option<String>,
    /// The complete caller credential list for the child environment when it differs from ``key``.
    pub environment_key: Option<String>,
    /// All configured credential forms to remove before a log line is cleaned or truncated.
    pub secrets: Vec<String>,
    pub words: Words,
}

impl Options {
    pub fn new(startup_timeout_s: f64, bench_dir: &str) -> Options {
        Options {
            startup_timeout_s,
            grace_ms: 10_000,
            bench_dir: bench_dir.to_string(),
            argv: None,
            served: SERVED_NAME.into(),
            lock: true,
            own_group: false,
            key: None,
            environment_key: None,
            secrets: Vec::new(),
            words: Words::default(),
        }
    }
}

/// The startup timeout without --startup-timeout: 600 s, plus 6 s per GB of weights past 20 GB, at most 3600 s.
///
/// Upstream: `benchmark_server.zig:56  pub fn startupTimeout`.
pub fn startup_timeout(weight_bytes: u64) -> f64 {
    let gb = weight_bytes as f64 / 1e9;
    (600.0 + 6.0 * (gb - 20.0).max(0.0)).ceil().min(3600.0)
}

/// This build's serve backend: ``--backend``'s native values without ``auto`` (mlx on macOS, cuda or rocm on Linux).
///
/// Upstream: `benchmark_server.zig:62  pub fn buildBackend`.
pub fn build_backend() -> &'static str {
    if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "cuda"
    }
}

/// The child's command line: loopback, a free port, one request at a time, no prompt reuse, no snapshots.
///
/// Upstream: `benchmark_server.zig:70  pub fn argv`.
pub fn argv(plan: &Plan) -> Vec<String> {
    let mut out: Vec<String> = vec![
        plan.exe.clone(),
        "serve".into(),
        plan.dir.clone(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        "0".into(),
        "--name".into(),
        SERVED_NAME.into(),
        "--backend".into(),
        plan.backend.clone(),
        "--snapshot-dir".into(),
        "none".into(),
        "--max-snapshots".into(),
        "0".into(),
        "--prompt-cache-gib".into(),
        "0".into(),
        "--parallel".into(),
        "1".into(),
        "--no-update-check".into(),
        "--max-tokens".into(),
        plan.tokens.to_string(),
        "--drafter".into(),
        plan.drafter_dir.clone().unwrap_or_else(|| "none".into()),
    ];
    if let Some(c) = plan.context {
        out.push("--context".into());
        out.push(c.to_string());
    }
    out.push("--kv-cache".into());
    out.push(plan.kv_cache.clone());
    if plan.serial {
        out.push("--no-drafts".into());
    }
    out
}

/// Parent variables minus the API key, request log, journal, seed salt and upload token; no live line or update check.
///
/// Upstream: `benchmark_server.zig:83  pub fn environ`.
pub fn environ(parent: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut env = parent.clone();
    for k in [
        "TENSORFOLD_API_KEY",
        "TENSORFOLD_REQUEST_LOG",
        "TENSORFOLD_REQUEST_JOURNAL",
        "TENSORFOLD_SEED_SALT",
        "TENSORFOLD_BENCHMARK_TOKEN",
    ] {
        env.remove(k);
    }
    env.insert("TENSORFOLD_NO_LIVE".into(), "1".into());
    env.insert("TENSORFOLD_NO_UPDATE_CHECK".into(), "1".into());
    env.insert("HF_HUB_OFFLINE".into(), "1".into());
    env
}

/// The port in serve's first ``serving SERVED at http://127.0.0.1:PORT/v1`` line.
///
/// Upstream: `benchmark_server.zig:93  pub fn servingPort`.
pub fn serving_port(log: &str, served: &str) -> Option<u16> {
    let head = "[tensorfold] serving ";
    let tail = " at http://127.0.0.1:";
    let mut from = 0usize;
    loop {
        let at = log[from..].find(head)? + from;
        let after = &log[at + head.len()..];
        if let Some(after) = after.strip_prefix(served) {
            if let Some(rest) = after.strip_prefix(tail) {
                let n = rest.bytes().take_while(u8::is_ascii_digit).count();
                if n > 0 && rest[n..].starts_with("/v1") {
                    return rest[..n].parse::<u16>().ok();
                }
            }
        }
        from = at + 1;
    }
}

fn open_lock(path: &Path) -> std::io::Result<File> {
    let cpath = std::ffi::CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| std::io::Error::other("path"))?;
    let flags = libc::O_RDWR | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
    // SAFETY: cpath is a NUL-terminated path string and open only reads it.
    let fd = unsafe { libc::open(cpath.as_ptr(), flags) };
    if fd >= 0 {
        // SAFETY: `fd` is a fresh descriptor owned by this function.
        return Ok(unsafe { File::from_raw_fd(fd) });
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() != Some(libc::ENOENT) {
        return Err(err);
    }
    // SAFETY: same path pointer; O_CREAT|O_EXCL creates the private lock file.
    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            flags | libc::O_CREAT | libc::O_EXCL,
            0o600,
        )
    };
    if fd >= 0 {
        // SAFETY: `fd` is a fresh descriptor owned by this function.
        return Ok(unsafe { File::from_raw_fd(fd) });
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EEXIST) {
        // SAFETY: same path pointer; losing the create race opens the winner's file.
        let fd = unsafe { libc::open(cpath.as_ptr(), flags) };
        if fd >= 0 {
            // SAFETY: `fd` is a fresh descriptor owned by this function.
            return Ok(unsafe { File::from_raw_fd(fd) });
        }
    }
    Err(err)
}

/// Holds ``bench_dir/.lock``, a regular file, for this run; the OS releases it if the benchmark dies.
///
/// Upstream: `benchmark_server.zig:121  pub fn lockRun`.
pub fn lock_run(bench_dir: &Path, problem: &mut String) -> Option<File> {
    let cannot =
        "Could not create the benchmark lock; check the TensorFold directory permissions";
    if std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(bench_dir)
        .is_err()
    {
        *problem = cannot.into();
        return None;
    }
    let path = bench_dir.join(".lock");
    let Ok(file) = open_lock(&path) else {
        *problem = cannot.into();
        return None;
    };
    let regular = file.metadata().is_ok_and(|m| m.is_file());
    let locked = regular && {
        // SAFETY: flock takes a valid descriptor and the operation is advisory.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        rc == 0
    };
    if locked {
        return Some(file);
    }
    drop(file);
    *problem = if regular {
        "Another TensorFold benchmark is running; wait for it to finish".into()
    } else {
        cannot.into()
    };
    None
}

/// The outcome of starting a managed child.
pub struct Started {
    pub managed: Option<Managed>,
    pub problem: String,
    pub tail: Vec<String>,
}

/// Upstream: `benchmark_server.zig:144  pub const Managed`.
pub struct Managed {
    pub pid: i32,
    child: Child,
    log: Option<File>,
    lock: Option<File>,
    grace_ms: u32,
    served: String,
    stuck: String,
    key: Option<String>,
    secrets: Vec<String>,
    sink: Option<Sink>,
    base_url: String,
    reaped: bool,
    closed: bool,
}

/// Spawns the benchmark's child and waits until it serves its name; null with ``problem`` set, or "" when stopped.
///
/// Upstream: `benchmark_server.zig:158  pub fn start`.
pub fn start(env: &BTreeMap<String, String>, plan: &Plan, o: &Options) -> Started {
    let argv = o.argv.clone().unwrap_or_else(|| argv(plan));
    spawn(env, &argv, o)
}

/// Spawns ``child_argv`` and waits until it serves ``o.served``; null with ``problem`` set, or "" when stopped.
///
/// Upstream: `benchmark_server.zig:162  pub fn spawn`.
pub fn spawn(env: &BTreeMap<String, String>, child_argv: &[String], o: &Options) -> Started {
    let mut problem = String::new();
    let mut tail = Vec::new();
    let log_path = Path::new(&o.bench_dir).join(format!(".serve-{}.log", crate::benchmark_receipt::random_hex()));
    let mut child_env = environ(env);
    if let Some(k) = o.environment_key.as_ref().or(o.key.as_ref()) {
        child_env.insert("TENSORFOLD_API_KEY".into(), k.clone());
    }
    let lock = if o.lock {
        match lock_run(Path::new(&o.bench_dir), &mut problem) {
            Some(l) => Some(l),
            None => {
                return Started {
                    managed: None,
                    problem,
                    tail,
                }
            }
        }
    } else {
        None
    };
    let mut log_options = std::fs::OpenOptions::new();
    log_options.write(true).create_new(true).read(true).mode(0o600);
    let Ok(log) = log_options.open(&log_path) else {
        problem = o.words.log.clone();
        return Started {
            managed: None,
            problem,
            tail,
        };
    };
    let Ok(sink_log) = log.try_clone() else {
        problem = o.words.log.clone();
        return Started {
            managed: None,
            problem,
            tail,
        };
    };
    let sink_secrets = sink_secrets(o);
    let secret_refs: Vec<&str> = sink_secrets.iter().map(String::as_str).collect();
    let Ok(mut sink) = Sink::open(sink_log, &secret_refs, &o.served) else {
        let _ = std::fs::remove_file(&log_path);
        drop(log);
        drop(lock);
        problem = o.words.spawn.clone();
        return Started {
            managed: None,
            problem,
            tail,
        };
    };
    let (Ok(fd_out), Ok(fd_err)) = (sink.child_fd(), sink.child_fd()) else {
        sink.close();
        let _ = std::fs::remove_file(&log_path);
        drop(log);
        drop(lock);
        problem = o.words.spawn.clone();
        return Started {
            managed: None,
            problem,
            tail,
        };
    };
    let mut cmd = Command::new(&child_argv[0]);
    cmd.args(&child_argv[1..])
        .env_clear()
        .envs(&child_env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(fd_out))
        .stderr(Stdio::from(fd_err));
    if o.own_group {
        cmd.process_group(0);
    }
    let Ok(child) = cmd.spawn() else {
        sink.close();
        let _ = std::fs::remove_file(&log_path);
        drop(log);
        drop(lock);
        problem = o.words.spawn.clone();
        return Started {
            managed: None,
            problem,
            tail,
        };
    };
    let pid = child.id() as i32;
    crate::benchmark_stop::guard_child(pid);
    let _ = std::fs::remove_file(&log_path);
    if sink.started().is_err() {
        let mut m = Managed {
            pid,
            child,
            log: Some(log),
            lock,
            grace_ms: o.grace_ms,
            served: o.served.clone(),
            stuck: o.words.stuck.clone(),
            key: o.key.clone(),
            secrets: o.secrets.clone(),
            sink: Some(sink),
            base_url: String::new(),
            reaped: false,
            closed: false,
        };
        let _ = m.stop();
        problem = o.words.spawn.clone();
        return Started {
            managed: None,
            problem,
            tail,
        };
    }
    let mut m = Managed {
        pid,
        child,
        log: Some(log),
        lock,
        grace_ms: o.grace_ms,
        served: o.served.clone(),
        stuck: o.words.stuck.clone(),
        key: o.key.clone(),
        secrets: o.secrets.clone(),
        sink: Some(sink),
        base_url: String::new(),
        reaped: false,
        closed: false,
    };
    if m.ready(o.startup_timeout_s, o.words.clone(), &mut tail, &mut problem) {
        return Started {
            managed: Some(m),
            problem: String::new(),
            tail,
        };
    }
    if let Some(cleanup) = m.stop() {
        problem = cleanup;
    }
    Started {
        managed: None,
        problem,
        tail,
    }
}

fn sink_secrets(o: &Options) -> Vec<String> {
    let mut out = o.secrets.clone();
    if let Some(key) = &o.key {
        if !out.iter().any(|s| s == key) {
            out.push(key.clone());
        }
    }
    out
}

impl Managed {
    fn ready(
        &mut self,
        timeout_s: f64,
        words: Words,
        tail: &mut Vec<String>,
        problem: &mut String,
    ) -> bool {
        let deadline = benchmark_stream::deadline_after(timeout_s);
        let mut port: Option<u16> = None;
        while benchmark_stream::now() < deadline {
            if crate::benchmark_stop::requested().is_some() {
                problem.clear();
                return false;
            }
            if self.exited() {
                *problem = words.exited.clone();
                if let Some(sink) = &self.sink {
                    sink.settle(1000);
                    sink.cut_held(1000);
                }
                let log = self.log_end();
                *tail = last_lines_redacted(&log, &self.secrets);
                return false;
            }
            if port.is_none() {
                port = self
                    .sink
                    .as_ref()
                    .and_then(|s| s.serving_port())
                    .or_else(|| {
                        let log = self.log_end();
                        serving_port(&String::from_utf8_lossy(&log), &self.served)
                    });
                if let Some(p) = port {
                    self.base_url = format!("http://127.0.0.1:{p}");
                }
            }
            if port.is_some() && probe(&self.base_url, &self.served, self.key.as_deref()) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        *problem = format!(
            "{} {} s (--startup-timeout, at most 3600); check the checkpoint, GPU memory and backend toolchain",
            words.timed_out, timeout_s
        );
        false
    }

    /// The log's last ``buf.len()`` bytes, excluding a first line cut in the middle.
    fn log_end(&self) -> Vec<u8> {
        let Some(log) = &self.log else {
            return Vec::new();
        };
        let size = log.metadata().map(|m| m.len()).unwrap_or(0);
        let cap = 64usize << 10;
        let start = size.saturating_sub(cap as u64);
        let want = (size - start) as usize;
        let mut got = vec![0u8; want];
        let mut filled = 0usize;
        while filled < want {
            match log.read_at(&mut got[filled..], start + filled as u64) {
                Ok(0) | Err(_) => break,
                Ok(n) => filled += n,
            }
        }
        got.truncate(filled);
        if size > cap as u64 {
            let Some(cut) = got.iter().position(|b| *b == b'\r' || *b == b'\n') else {
                return Vec::new();
            };
            let mut next = cut + 1;
            if got[cut] == b'\r' && next < got.len() && got[next] == b'\n' {
                next += 1;
            }
            return got[next..].to_vec();
        }
        got
    }

    /// ``http://127.0.0.1:PORT``.
    ///
    /// Upstream: `benchmark_server.zig:280  pub fn base`.
    pub fn base(&self) -> &str {
        &self.base_url
    }

    /// The child's last log lines once it has exited on its own, else null.
    ///
    /// Upstream: `benchmark_server.zig:285  pub fn exitedTail`.
    pub fn exited_tail(&mut self) -> Option<Vec<String>> {
        if self.closed || !self.exited() {
            return None;
        }
        if let Some(sink) = &self.sink {
            sink.settle(1000);
            sink.cut_held(1000);
        }
        Some(last_lines_redacted(&self.log_end(), &self.secrets))
    }

    /// TERM, a grace period, KILL, another; always closes the log and the lock. Null when reaped.
    ///
    /// Upstream: `benchmark_server.zig:293  pub fn stop`.
    pub fn stop(&mut self) -> Option<String> {
        if self.closed {
            return None;
        }
        self.closed = true;
        if let Some(mut sink) = self.sink.take() {
            sink.close();
        }
        self.log.take();
        self.lock.take();
        if self.reaped || self.exited() {
            return None;
        }
        // SAFETY: kill sends a standard signal to the recorded child pid.
        unsafe {
            libc::kill(self.pid, libc::SIGTERM);
        }
        if self.wait_exit() {
            return None;
        }
        // SAFETY: kill sends a standard signal to the recorded child pid.
        unsafe {
            libc::kill(self.pid, libc::SIGKILL);
        }
        if self.wait_exit() {
            return None;
        }
        Some(self.stuck.clone())
    }

    fn wait_exit(&mut self) -> bool {
        let mut waited = 0u32;
        while waited <= self.grace_ms {
            if self.exited() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
            waited += 50;
        }
        self.exited()
    }

    /// The child is released from a second Ctrl-C while its exited pid is still reserved, and only then reaped.
    fn exited(&mut self) -> bool {
        if self.reaped {
            return true;
        }
        match self.child.try_wait() {
            Ok(Some(_)) => {
                crate::benchmark_stop::release_child(self.pid);
                self.reaped = true;
                true
            }
            _ => false,
        }
    }
}

/// True once ``pid`` has exited, or is no child of this process, without reaping it.
///
/// Upstream: `benchmark_server.zig:339  pub fn ended`.
pub fn ended(pid: i32) -> bool {
    // SAFETY: waitid only writes into the zeroed local siginfo_t; WNOWAIT
    // leaves the child unreaped for its owner.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        let rc = libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
        );
        if rc < 0 {
            return std::io::Error::last_os_error().raw_os_error() == Some(libc::ECHILD);
        }
        info.si_pid() == pid
    }
}

/// Up to three last ``tensorfold:`` or ``error:`` lines in order (an earlier variable hint first), else the last line.
///
/// Upstream: `benchmark_server.zig:356  pub fn lastLines`.
pub fn last_lines(log: &[u8]) -> Vec<String> {
    last_lines_redacted(log, &[])
}

/// Select managed log lines after sanitization, redaction, limiting and final containment.
///
/// Upstream: `benchmark_server.zig:361  pub fn lastLinesRedacted`.
pub fn last_lines_redacted(log: &[u8], secrets: &[String]) -> Vec<String> {
    let mut picked: Vec<String> = Vec::new(); // newest first
    let mut fallback = String::new();
    let mut hint: Option<String> = None;
    let filtered = drop_invalid_utf8(log);
    let text = String::from_utf8_lossy(&filtered);
    let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    for line in text.rsplit(['\r', '\n']) {
        let Some(text) = benchmark_sse::clean_contained(line, &secret_refs, benchmark_sse::LINE_LIMIT)
        else {
            continue;
        };
        if text.is_empty() || leak_noise(&text) {
            continue;
        }
        if fallback.is_empty() {
            fallback = text.clone();
        }
        if (text.starts_with("tensorfold:") || text.starts_with("error:")) && picked.len() < 3 {
            picked.push(text);
        } else if hint.is_none() && !picked.is_empty() && names_variable(&text) {
            hint = Some(text);
        }
    }
    if picked.is_empty() {
        return if fallback.is_empty() {
            Vec::new()
        } else {
            vec![fallback]
        };
    }
    let named = picked.iter().any(|p| names_variable(p));
    if let Some(h) = hint {
        if !named {
            if picked.len() == 3 {
                picked.pop();
            }
            picked.push(h);
        }
    }
    picked.reverse();
    picked
}

/// Drop bytes that are not part of a valid UTF-8 sequence, keeping valid runs.
fn drop_invalid_utf8(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut rest = bytes;
    while !rest.is_empty() {
        match std::str::from_utf8(rest) {
            Ok(s) => {
                out.extend_from_slice(s.as_bytes());
                break;
            }
            Err(e) => {
                let good = e.valid_up_to();
                out.extend_from_slice(&rest[..good]);
                let skip = e.error_len().unwrap_or(1).max(1);
                rest = &rest[good + skip..];
            }
        }
    }
    out
}

/// A line of an allocator's leak report: ``error(gpa): ... leaked`` or ``(empty stack trace)``.
fn leak_noise(text: &str) -> bool {
    text == "(empty stack trace)" || (text.starts_with("error(") && text.contains("leaked"))
}

/// A line that starts with a letter and names an environment variable, such as ``GLM_LOAD_LIMIT_GB``.
fn names_variable(text: &str) -> bool {
    if !text.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) {
        return false;
    }
    for w in text.split([' ', '\t', '=', ',', ';', ':', '(', ')', '[', ']', '\'', '"', '`', '.']) {
        if w.len() < 4 {
            continue;
        }
        let bytes = w.as_bytes();
        if !bytes[0].is_ascii_uppercase() || !w.contains('_') {
            continue;
        }
        if bytes
            .iter()
            .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || *ch == b'_')
        {
            return true;
        }
    }
    false
}

fn get_object(base_url: &str, route: &str, key: Option<&str>) -> Option<Value> {
    let url = format!("{base_url}{route}");
    let got = benchmark_stream::fetch(&Fetch {
        method: "GET",
        url: &url,
        body: None,
        token: key,
        legacy_key: false,
        limit: 64 << 10,
        timeout_s: 1.0,
        agent: benchmark_stream::USER_AGENT,
    });
    if got.failed != FetchFailed::None || !(200..300).contains(&got.status) {
        return None;
    }
    match crate::json_parse::parse(&got.body) {
        Ok(v) if v.is_object() => Some(v),
        _ => None,
    }
}

/// Ready: ``/health`` not warming and ok, and ``/v1/models`` lists ``served``; ``key`` goes as both requests' bearer.
///
/// Upstream: `benchmark_server.zig:406  pub fn probe`.
pub fn probe(base_url: &str, served: &str, key: Option<&str>) -> bool {
    let Some(health) = get_object(base_url, "/health", key) else {
        return false;
    };
    if health.get("warming").and_then(Value::as_bool) == Some(true) {
        return false;
    }
    let status_ok = health.get("status").and_then(Value::as_str) == Some("ok");
    let ok_true = health.get("ok").and_then(Value::as_bool) == Some(true);
    if !status_ok && !ok_true {
        return false;
    }
    let Some(models) = get_object(base_url, "/v1/models", key) else {
        return false;
    };
    let Some(data) = models.get("data").and_then(Value::as_array) else {
        return false;
    };
    data.iter().any(|d| {
        d.get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| id == served)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark_fake::{json_reply, Fake, Route};
    use crate::benchmark_receipt::test_support::tmp_dir;

    fn plan() -> Plan {
        let mut p = Plan::new("/opt/example/tensorfold-native", "/models/x", "", 256);
        p.context = Some(4096);
        p.serial = true;
        p
    }

    fn healthy() -> (Fake, Vec<Route>) {
        let routes = vec![
            Route::new(
                "GET",
                "/health",
                vec![json_reply("200 OK", "{\"status\": \"ok\", \"warming\": false}")],
            ),
            Route::new(
                "GET",
                "/v1/models",
                vec![json_reply("200 OK", "{\"data\": [{\"id\": \".tensorfold-benchmark\"}]}")],
            ),
        ];
        (Fake::start(routes), Vec::new())
    }

    fn serving(port: u16, tail: &str) -> String {
        format!("printf '[tensorfold] serving .tensorfold-benchmark at http://127.0.0.1:%s/v1 (x)\\n' {port}; {tail}")
    }

    fn start_script(bench: &str, script: &str, timeout_s: f64, grace_ms: u32) -> (Started, BTreeMap<String, String>) {
        let mut env = BTreeMap::new();
        env.insert("PATH".into(), "/usr/bin:/bin".into());
        let mut o = Options::new(timeout_s, bench);
        o.grace_ms = grace_ms;
        o.argv = Some(vec!["/bin/sh".into(), "-c".into(), script.into()]);
        let outcome = start(&env, &plan(), &o);
        (outcome, env)
    }

    /// Upstream: `benchmark_server_test.zig:58  test "the child's environment
    /// drops the key, log, salt and token and turns off the live line"`.
    #[test]
    fn the_childs_environment_drops_the_key_log_salt_and_token_and_turns_off_the_live_line() {
        let mut parent = BTreeMap::new();
        for k in [
            "TENSORFOLD_API_KEY",
            "TENSORFOLD_REQUEST_LOG",
            "TENSORFOLD_REQUEST_JOURNAL",
            "TENSORFOLD_SEED_SALT",
            "TENSORFOLD_BENCHMARK_TOKEN",
            "PATH",
        ] {
            parent.insert(k.into(), "x".into());
        }
        let env = environ(&parent);
        for k in [
            "TENSORFOLD_API_KEY",
            "TENSORFOLD_REQUEST_LOG",
            "TENSORFOLD_REQUEST_JOURNAL",
            "TENSORFOLD_SEED_SALT",
            "TENSORFOLD_BENCHMARK_TOKEN",
        ] {
            assert!(!env.contains_key(k));
        }
        for k in [
            "TENSORFOLD_NO_LIVE",
            "TENSORFOLD_NO_UPDATE_CHECK",
            "HF_HUB_OFFLINE",
        ] {
            assert_eq!(env.get(k).map(String::as_str), Some("1"));
        }
        assert_eq!(env.get("PATH").map(String::as_str), Some("x"));
    }

    /// Upstream: `benchmark_server_test.zig:82  test "the port comes from
    /// serve's serving line, whose format serve.zig still prints"`.
    #[test]
    fn the_port_comes_from_serves_serving_line() {
        assert_eq!(
            serving_port(
                "x\n[tensorfold] serving .tensorfold-benchmark at http://127.0.0.1:51234/v1 (sampling: greedy)\n",
                SERVED_NAME
            ),
            Some(51234)
        );
        assert_eq!(
            serving_port("[tensorfold] serving other at http://127.0.0.1:5/v1 (", SERVED_NAME),
            None
        );
        assert_eq!(
            serving_port("[tensorfold] serving .tensorfold-benchmark at http://127.0.0.1:", SERVED_NAME),
            None
        );
    }

    /// Upstream: `benchmark_server_test.zig:42  test "drafts stay on unless
    /// serial: only serial adds --no-drafts, and a drafter directory goes to
    /// --drafter"` and `:585` cache format.
    #[test]
    fn drafts_stay_on_unless_serial_and_the_cache_format_is_passed_once() {
        for serial in [false, true] {
            for drafter in [None, Some("/models/draft".to_string())] {
                let mut p = plan();
                p.serial = serial;
                p.drafter_dir = drafter.clone();
                let args = argv(&p);
                assert_eq!(args.iter().filter(|a| *a == "--no-drafts").count(), usize::from(serial));
                let at = args.iter().position(|a| a == "--drafter").unwrap();
                assert_eq!(args[at + 1], drafter.unwrap_or_else(|| "none".into()));
            }
        }
        for format in ["bf16", "fp8"] {
            let mut p = plan();
            p.kv_cache = format.into();
            let args = argv(&p);
            assert_eq!(args.iter().filter(|a| *a == "--kv-cache").count(), 1);
            let at = args.iter().position(|a| a == "--kv-cache").unwrap();
            assert_eq!(args[at + 1], format);
        }
    }

    /// Upstream: `benchmark_server_test.zig:345  test "the startup timeout
    /// grows with the weights past 20 GB, 6 s per GB from 600 s, to 3600 s"`.
    #[test]
    fn the_startup_timeout_grows_with_the_weights_past_20_gb_6_s_per_gb_from_600_s_to_3600_s() {
        assert_eq!(startup_timeout(0), 600.0);
        assert_eq!(startup_timeout(20_000_000_000), 600.0);
        assert_eq!(startup_timeout(21_000_000_000), 606.0);
        assert_eq!(startup_timeout(170_000_000_000), 1500.0);
        assert_eq!(startup_timeout(520_000_000_000), 3600.0);
        assert_eq!(startup_timeout(u64::MAX), 3600.0);
    }

    /// Upstream: `benchmark_server_test.zig:280  test "a ready child is
    /// served, then stopped and reaped; its log is private and unlinked, the lock stays"`.
    #[test]
    fn a_ready_child_is_served_then_stopped_and_reaped_and_locked() {
        let _serial = crate::benchmark_stop::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = tmp_dir("server-ready");
        let bench = root.join("benchmarks");
        let (f, _) = healthy();
        let (mut outcome, _) = start_script(
            &bench.to_string_lossy(),
            &serving(f.port, "exec sleep 30"),
            10.0,
            10_000,
        );
        if outcome.managed.is_none() {
            panic!("start failed: {}", outcome.problem);
        }
        let mut m = outcome.managed.take().unwrap();
        assert_eq!(m.base(), f.url(""));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let lock = bench.join(".lock");
            let meta = std::fs::metadata(&lock).unwrap();
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        }
        assert!(m.stop().is_none());
        assert!(m.stop().is_none());
        assert!(ended(m.pid));
        f.stop();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_server_test.zig:105  test "a child that exits
    /// during startup hands back its last log lines, cleaned for a terminal;
    /// a timeout names its limit"`.
    #[test]
    fn an_exited_child_hands_back_its_last_lines_and_a_timeout_names_its_limit() {
        let _serial = crate::benchmark_stop::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = tmp_dir("server-exit");
        let bench = root.join("benchmarks");
        let (outcome, _) = start_script(
            &bench.to_string_lossy(),
            "printf 'loading\\nerror: cannot read tokenizer.json\\n\\n  \\n'; exit 3",
            10.0,
            10_000,
        );
        assert!(outcome.managed.is_none());
        assert_eq!(
            outcome.problem,
            "Benchmark server exited during startup; check the checkpoint and backend toolchain"
        );
        assert_eq!(outcome.tail, vec!["error: cannot read tokenizer.json"]);

        let (outcome, _) = start_script(
            &bench.to_string_lossy(),
            "printf 'still loading\\n'; exec sleep 30",
            0.3,
            10_000,
        );
        assert!(outcome.managed.is_none());
        assert_eq!(
            outcome.problem,
            "Benchmark server startup timed out after 0.3 s (--startup-timeout, at most 3600); check the checkpoint, GPU memory and backend toolchain"
        );
        assert!(outcome.tail.is_empty());

        let lines = |want: &[&str], got: &[String]| {
            assert_eq!(got.iter().map(String::as_str).collect::<Vec<_>>(), want);
        };
        lines(
            &["red alert bell"],
            &last_lines(b"ok\n\x1b[1;31mred\x1b[0m alert\x07 bell\r\n\x1b[2K\n"),
        );
        lines(&[], &last_lines(b"\n \t\n\x1b[0m\n"));
        lines(&["tab here"], &last_lines(b"tab\there"));
        let leaks = b"error: cannot open w.safetensors\ntensorfold: the native engine cannot load m (OpenFailed)\nerror(SafeAllocator): leaked [len: 20] allocated at: \n(empty stack trace)\n\n";
        lines(
            &[
                "error: cannot open w.safetensors",
                "tensorfold: the native engine cannot load m (OpenFailed)",
            ],
            &last_lines(leaks),
        );
        lines(
            &["loading"],
            &last_lines(b"loading\nerror(gpa): memory address 0x10 leaked:\n(empty stack trace)\n"),
        );
        lines(&["caf\u{e9} ok"], &last_lines(b"caf\xc3\xa9\xc2\x9b\xff\x80 ok"));

        let hint = "tensorfold: weights + caches need 184 GB; the limit is 179.2 GB (70% of RAM); raise it with GLM_LOAD_LIMIT_GB=190";
        let failed = "tensorfold: the native engine cannot load X (OverMemoryLimit)";
        lines(
            &[hint, failed],
            &last_lines(format!("{hint}\n{failed}\n").as_bytes()),
        );
        let glm = "error: glm: 169.4 GB of weights and 14.6 GB of caches pass this Mac's 179.2 GB load limit (70% of RAM); load a layer subset or the expert-parallel pair, or set GLM_LOAD_LIMIT_GB";
        let many = format!("{glm}\nerror: one\nerror: two\nerror: three\n{failed}\nTF_AFTER_ERROR=1 is not a hint\n");
        lines(
            &[glm, "error: three", failed],
            &last_lines(many.as_bytes()),
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_server_test.zig:365  test "a second benchmark
    /// finds the lock busy and spawns nothing"`.
    #[test]
    fn a_second_benchmark_finds_the_lock_busy_and_spawns_nothing() {
        let _serial = crate::benchmark_stop::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = tmp_dir("server-lock");
        let bench = root.join("benchmarks");
        let mut problem = String::new();
        let held = lock_run(&bench, &mut problem).expect("lock");
        let marker = root.join("spawned");
        let (outcome, _) = start_script(
            &bench.to_string_lossy(),
            &format!("touch {}", marker.display()),
            10.0,
            10_000,
        );
        assert!(outcome.managed.is_none());
        assert_eq!(
            outcome.problem,
            "Another TensorFold benchmark is running; wait for it to finish"
        );
        assert!(!marker.exists());
        drop(held);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("elsewhere"), bench.join(".lock2")).ok();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_server_test.zig:458  test "a lock path that is
    /// a symlink is refused and its target is never created"`.
    #[cfg(unix)]
    #[test]
    fn a_lock_path_that_is_a_symlink_is_refused_and_its_target_is_never_created() {
        let _serial = crate::benchmark_stop::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = tmp_dir("server-symlink");
        let bench = root.join("benchmarks");
        std::fs::create_dir_all(&bench).unwrap();
        let target = root.join("elsewhere");
        std::os::unix::fs::symlink(&target, bench.join(".lock")).unwrap();
        let mut problem = String::new();
        assert!(lock_run(&bench, &mut problem).is_none());
        assert_eq!(
            problem,
            "Could not create the benchmark lock; check the TensorFold directory permissions"
        );
        assert!(!target.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_server_test.zig:304  test "only a child given a
    /// key gets TENSORFOLD_API_KEY and probes with it; the benchmark's child
    /// gets neither"`.
    #[test]
    fn only_a_child_given_a_key_gets_the_api_key_and_probes_with_it() {
        let _serial = crate::benchmark_stop::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = tmp_dir("server-key");
        let bench = root.join("benchmarks");
        let seen = root.join("key");
        let (f, _) = healthy();
        let script = format!(
            "printf '[%s]' \"${{TENSORFOLD_API_KEY-unset}}\" > {}; {}",
            seen.display(),
            serving(f.port, "exec sleep 30")
        );
        let mut env = BTreeMap::new();
        env.insert("PATH".into(), "/usr/bin:/bin".into());
        env.insert("TENSORFOLD_API_KEY".into(), "parent-key".into());
        let mut o = Options::new(10.0, &bench.to_string_lossy());
        o.argv = Some(vec!["/bin/sh".into(), "-c".into(), script.clone()]);
        let mut outcome = start(&env, &plan(), &o);
        let mut plain = outcome.managed.take().expect(&outcome.problem);
        assert!(plain.stop().is_none());
        assert_eq!(std::fs::read_to_string(&seen).unwrap(), "[unset]");
        let probes = f.count();
        for i in 0..probes {
            assert!(f.header(i, "authorization").is_none());
        }
        let mut o = Options::new(10.0, &bench.to_string_lossy());
        o.argv = Some(vec!["/bin/sh".into(), "-c".into(), script]);
        o.key = Some("child-key".into());
        let mut outcome = start(&env, &plan(), &o);
        let mut keyed = outcome.managed.take().expect(&outcome.problem);
        assert!(keyed.stop().is_none());
        assert_eq!(std::fs::read_to_string(&seen).unwrap(), "[child-key]");
        assert!(f.count() > probes);
        for i in probes..f.count() {
            assert_eq!(
                f.header(i, "authorization").as_deref(),
                Some(b"Bearer child-key".as_slice())
            );
        }
        f.stop();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_server_test.zig:111  test "warming, a missing
    /// name or a starting status time out; an exited child is named without paths"`.
    #[test]
    fn warming_a_missing_name_or_a_starting_status_time_out() {
        let _serial = crate::benchmark_stop::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = tmp_dir("server-timeout");
        let bench = root.join("benchmarks");
        for (health, model) in [
            ("{\"status\": \"ok\", \"warming\": true}", ".tensorfold-benchmark"),
            ("{\"status\": \"starting\"}", ".tensorfold-benchmark"),
            ("{\"ok\": true, \"models\": \"other\"}", "another-server"),
        ] {
            let f = Fake::start(vec![
                Route::new("GET", "/health", vec![json_reply("200 OK", health)]),
                Route::new(
                    "GET",
                    "/v1/models",
                    vec![json_reply(
                        "200 OK",
                        &format!("{{\"data\": [{{\"id\": \"{model}\"}}]}}"),
                    )],
                ),
            ]);
            let (outcome, _) = start_script(
                &bench.to_string_lossy(),
                &serving(f.port, "exec sleep 30"),
                0.3,
                10_000,
            );
            assert!(outcome.managed.is_none());
            assert!(outcome.problem.contains("timed out"), "{}", outcome.problem);
            f.stop();
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
