//! Byte runs of large files on one shared queue: each is checked in memory
//! before it is written to its file.
//!
//! Port of `zig/src/cli/pull_runs.zig` (343 lines). The socket layer is
//! ureq; the run coalescing, retry rules, link caching and authenticated body
//! scanner are ported.

use crate::pull_auth::{Auth, HubCredentialBody};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Upstream: `pull_runs.zig:6  pub const workers`.
pub const WORKERS: usize = 16;
const ATTEMPTS: usize = 6;
/// A resolved location is used this long before the hub is asked again.
const FRESH: Duration = Duration::from_secs(30 * 60);

/// Upstream: `pull_runs.zig:13  pub const Target`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub url: String,
    pub path: String,
    pub size: u64,
}

/// Upstream: `pull_runs.zig:16  pub const Run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub file: u32,
    pub first: u64,
    pub end: u64,
    /// The run's own checks, by index into the caller's table (none for a header run).
    pub units: [u32; 2],
}

/// Upstream: `pull_runs.zig:27  pub const Check`.
pub struct Check<'a> {
    pub run: &'a (dyn Fn(&Run, &[u8]) -> bool + Sync),
}

/// What a run fetch can refuse, named as upstream's errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HubCredentialBody,
    RangeUnsupported,
    ChecksumMismatch,
    HubDenied,
    HubCredentialRedirect,
    Forbidden,
    ReadFailed,
    ShortRange,
    HubStatus,
    HttpRedirectLocationMissing,
    RelativeRedirect,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::HubCredentialBody => "HubCredentialBody",
            Error::RangeUnsupported => "RangeUnsupported",
            Error::ChecksumMismatch => "ChecksumMismatch",
            Error::HubDenied => "HubDenied",
            Error::HubCredentialRedirect => "HubCredentialRedirect",
            Error::Forbidden => "Forbidden",
            Error::ReadFailed => "ReadFailed",
            Error::ShortRange => "ShortRange",
            Error::HubStatus => "HubStatus",
            Error::HttpRedirectLocationMissing => "HttpRedirectLocationMissing",
            Error::RelativeRedirect => "RelativeRedirect",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<HubCredentialBody> for Error {
    fn from(_: HubCredentialBody) -> Error {
        Error::HubCredentialBody
    }
}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Error {
        Error::Io
    }
}

struct Link {
    url: Option<String>,
    at: Option<Instant>,
}

/// A transfer's deterministic final summary (port-added).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub bytes: u64,
    pub total: u64,
    pub elapsed: Duration,
}

/// Receives deterministic progress updates and the final summary (port-added).
pub trait ProgressSink {
    /// Called once at the start with `(0, total, 0)` and once at the end
    /// with the final byte count and elapsed time.
    fn on_progress(&mut self, done: u64, total: u64, elapsed: Duration);
    /// Called once when the fetch settles, after the final progress update.
    fn on_finish(&mut self, summary: &Summary);
}

/// The progress line upstream prints: `  x of y GiB, z MiB/s`.
///
/// Port-added: the shared formatter for writers and injected sinks.
#[must_use]
pub fn progress_line(done: u64, total: u64, elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64();
    let rate = if secs > 0.0 {
        done as f64 / (1 << 20) as f64 / secs
    } else {
        0.0
    };
    format!(
        "  {:.2} of {:.2} GiB, {rate:.1} MiB/s",
        done as f64 / (1u64 << 30) as f64,
        total as f64 / (1u64 << 30) as f64
    )
}

struct WriterSink<'a> {
    writer: &'a mut dyn Write,
}

impl ProgressSink for WriterSink<'_> {
    fn on_progress(&mut self, done: u64, total: u64, elapsed: Duration) {
        let _ = writeln!(self.writer, "{}", progress_line(done, total, elapsed));
        let _ = self.writer.flush();
    }

    fn on_finish(&mut self, summary: &Summary) {
        self.on_progress(summary.bytes, summary.total, summary.elapsed);
    }
}

fn route_agent(url: &str) -> Result<ureq::Agent, Error> {
    if let Some(o) = crate::pull_route::origin_of(url) {
        if crate::pull_route::note(o.tls, &o.host, o.port).is_err() {
            return Err(Error::HubStatus);
        }
    }
    crate::pull_route::ureq_agent(&crate::pull_route::settings(), url).ok_or(Error::HubStatus)
}

fn request(
    method: &str,
    url: &str,
    auth: &Auth,
    headers: &[(&str, &str)],
) -> Result<ureq::Response, Error> {
    let agent = route_agent(url)?;
    let mut req = agent.request(method, url);
    if let Some(h) = auth.header(url) {
        req = req.set("Authorization", h);
    }
    req = req.set("Accept-Encoding", "identity");
    for (k, v) in headers {
        req = req.set(k, v);
    }
    match req.call() {
        Ok(r) => Ok(r),
        Err(ureq::Error::Status(_, r)) => Ok(r),
        Err(e) => {
            crate::pull_route::record_transport_failure(url, &e);
            Err(Error::ReadFailed)
        }
    }
}

/// Where `url` lands: the Location of a redirect, else `url` itself.
///
/// Upstream: `pull_runs.zig:291  pub fn resolve`.
///
/// # Errors
/// The hub status, a missing/unsafe redirect or a reflected credential.
pub fn resolve(auth: &Auth, url: &str) -> Result<String, Error> {
    let response = request("HEAD", url, auth, &[])?;
    let status = response.status();
    if (300..400).contains(&status) {
        let to = response
            .header("location")
            .ok_or(Error::HttpRedirectLocationMissing)?;
        if auth.reflects(to) {
            return Err(Error::HubCredentialRedirect);
        }
        if !to.starts_with("https://") && !to.starts_with("http://") {
            return Err(Error::RelativeRedirect);
        }
        return Ok(to.to_string());
    }
    if status == 401 || status == 403 {
        return Err(Error::HubDenied);
    }
    if status != 200 {
        return Err(Error::HubStatus);
    }
    Ok(url.to_string())
}

/// Bytes [first, first + buf.len()) of `link` into `buf`; the storage must
/// answer 206 for exactly that range.
///
/// Upstream: `pull_runs.zig:311  fn get`.
///
/// # Errors
/// A non-206 status, a short body or a read failure.
pub fn get(auth: &Auth, link: &str, first: u64, buf: &mut [u8]) -> Result<(), Error> {
    if buf.is_empty() {
        return Ok(());
    }
    let range = format!("bytes={first}-{}", first + buf.len() as u64 - 1);
    let response = request("GET", link, auth, &[("Range", &range)])?;
    let status = response.status();
    if status == 403 || status == 410 {
        return Err(Error::Forbidden);
    }
    if status == 401 {
        return Err(Error::HubDenied);
    }
    if status != 206 {
        return Err(Error::RangeUnsupported);
    }
    let mut reader = response.into_reader();
    let mut done = 0usize;
    while done < buf.len() {
        match reader.read(&mut buf[done..]) {
            Ok(0) => return Err(Error::ShortRange),
            Ok(n) => done += n,
            Err(_) => return Err(Error::ReadFailed),
        }
    }
    Ok(())
}

struct Shared<'a> {
    auth: Auth,
    links: Vec<Mutex<Link>>,
    targets: &'a [Target],
    runs: &'a [Run],
    check: Check<'a>,
    next: AtomicUsize,
    stop: AtomicBool,
    failure: Mutex<Option<Error>>,
    bytes: AtomicU64,
}

fn location(s: &Shared<'_>, file: usize) -> Result<String, Error> {
    let l = &s.links[file];
    let mut guard = l.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some(u) = &guard.url {
        if let Some(at) = guard.at {
            if now.duration_since(at) < FRESH {
                return Ok(u.clone());
            }
        }
    }
    let u = resolve(&s.auth, &s.targets[file].url)?;
    guard.url = Some(u.clone());
    guard.at = Some(now);
    Ok(u)
}

fn forget(s: &Shared<'_>, file: usize, link: &str) {
    let l = &s.links[file];
    let mut guard = l.lock().unwrap_or_else(|e| e.into_inner());
    if guard.url.as_deref() == Some(link) {
        guard.at = None;
    }
}

fn one(s: &Shared<'_>, r: Run, buf: &mut [u8]) -> Result<(), Error> {
    let mut last = Error::ReadFailed;
    let mut wait_ms: u64 = 250;
    for attempt in 0..ATTEMPTS {
        let link = match location(s, r.file as usize) {
            Ok(l) => l,
            Err(e @ (Error::HubDenied | Error::HubCredentialRedirect)) => return Err(e),
            Err(e) => {
                last = e;
                if attempt + 1 < ATTEMPTS {
                    std::thread::sleep(Duration::from_millis(wait_ms));
                    wait_ms *= 2;
                }
                continue;
            }
        };
        if let Err(e) = get(&s.auth, &link, r.first, buf) {
            if matches!(e, Error::HubDenied | Error::HubCredentialRedirect) {
                return Err(e);
            }
            last = e;
            if e == Error::Forbidden {
                forget(s, r.file as usize, &link);
            }
            if attempt + 1 < ATTEMPTS {
                std::thread::sleep(Duration::from_millis(wait_ms));
                wait_ms *= 2;
            }
            continue;
        }
        if !(s.check.run)(&r, buf) {
            last = Error::ChecksumMismatch;
            continue;
        }
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&s.targets[r.file as usize].path)?;
        file.seek(SeekFrom::Start(r.first))?;
        file.write_all(buf)?;
        s.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
        return Ok(());
    }
    Err(last)
}

/// Fetches every run over up to 16 connections; a run whose bytes fail
/// `check` comes again, up to six times.
///
/// Upstream: `pull_runs.zig:44  pub fn fetch`.
///
/// # Errors
/// The release's or hub's refusal; target files are deleted on a credential body.
pub fn fetch(
    targets: &[Target],
    runs: &[Run],
    check: &Check<'_>,
    auth: &Auth,
    progress: Option<&mut dyn Write>,
) -> Result<(), Error> {
    match progress {
        Some(writer) => {
            let mut sink = WriterSink { writer };
            fetch_with_progress(targets, runs, check, auth, Some(&mut sink))
        }
        None => fetch_with_progress(targets, runs, check, auth, None),
    }
}

/// Like [`fetch`], delivering deterministic progress updates to an injected
/// sink instead of a progress writer (port-added; upstream's periodic poll
/// had no final summary).
///
/// # Errors
/// The release's or hub's refusal; target files are deleted on a credential body.
pub fn fetch_with_progress(
    targets: &[Target],
    runs: &[Run],
    check: &Check<'_>,
    auth: &Auth,
    mut progress: Option<&mut dyn ProgressSink>,
) -> Result<(), Error> {
    if runs.is_empty() {
        return Ok(());
    }
    for t in targets {
        if auth.bearer.is_some() {
            if let Ok(true) = auth.file_contains(std::path::Path::new(&t.path)) {
                let _ = std::fs::remove_file(&t.path);
                return Err(Error::HubCredentialBody);
            }
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&t.path)?;
        if file.metadata()?.len() != t.size {
            file.set_len(t.size)?;
        }
    }
    let links = targets
        .iter()
        .map(|_| {
            Mutex::new(Link {
                url: None,
                at: None,
            })
        })
        .collect();
    let shared = Shared {
        auth: auth.clone(),
        links,
        targets,
        runs,
        check: Check { run: check.run },
        next: AtomicUsize::new(0),
        stop: AtomicBool::new(false),
        failure: Mutex::new(None),
        bytes: AtomicU64::new(0),
    };
    let total: u64 = runs.iter().map(|r| r.end.saturating_sub(r.first)).sum();
    if let Some(p) = progress.as_mut() {
        p.on_progress(0, total, Duration::ZERO);
    }
    let started = Instant::now();
    let result: Result<(), Error> = if auth.bearer.is_some() {
        fetch_authenticated(&shared)
    } else {
        fetch_plain(&shared)
    };
    let result = result.and_then(|()| finish(&shared));
    if result == Err(Error::HubCredentialBody)
        || shared.failure.lock().map(|f| *f == Some(Error::HubCredentialBody)).unwrap_or(false)
    {
        for t in targets {
            let _ = std::fs::remove_file(&t.path);
        }
        return Err(Error::HubCredentialBody);
    }
    let elapsed = started.elapsed();
    let summary = Summary {
        bytes: shared.bytes.load(Ordering::Relaxed),
        total,
        elapsed,
    };
    if let Some(p) = progress.as_mut() {
        p.on_progress(summary.bytes, summary.total, elapsed);
        p.on_finish(&summary);
    }
    result?;
    if let Some(e) = *shared.failure.lock().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    Ok(())
}

fn fetch_plain(shared: &Shared<'_>) -> Result<(), Error> {
    let mut failure: Option<Error> = None;
    let workers = WORKERS.min(shared.runs.len()).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Option<Error> {
                    let max = shared
                        .runs
                        .iter()
                        .map(|r| r.end - r.first)
                        .max()
                        .unwrap_or(0) as usize;
                    let mut buf = vec![0u8; max];
                    loop {
                        if shared.stop.load(Ordering::Acquire) {
                            return None;
                        }
                        let i = shared.next.fetch_add(1, Ordering::Relaxed);
                        if i >= shared.runs.len() {
                            return None;
                        }
                        let r = shared.runs[i];
                        let len = (r.end - r.first) as usize;
                        if let Err(e) = one(shared, r, &mut buf[..len]) {
                            shared.stop.store(true, Ordering::Release);
                            return Some(e);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            if let Ok(Some(e)) = h.join() {
                if failure.is_none() {
                    failure = Some(e);
                }
            }
        }
    });
    if let Some(e) = failure {
        return Err(e);
    }
    Ok(())
}

fn breaks(secret: &[u8], byte: u8) -> bool {
    byte != b'%'
        && !byte.is_ascii_hexdigit()
        && !secret.contains(&byte)
}

struct AuthState {
    bodies: Vec<crate::pull_auth::Body>,
    positions: Vec<u64>,
}

fn advance(
    state: &mut AuthState,
    file: &mut std::fs::File,
    index: usize,
    bytes: &[u8],
) -> Result<(), Error> {
    let body = &mut state.bodies[index];
    let held = body.buffered();
    let safe = body.feed(bytes)?.to_vec();
    if !safe.is_empty() {
        let at = state.positions[index] - held as u64;
        file.seek(SeekFrom::Start(at))?;
        file.write_all(&safe)?;
        body.commit(safe.len());
    }
    state.positions[index] += bytes.len() as u64;
    Ok(())
}

fn preserved(
    state: &mut AuthState,
    file: &mut std::fs::File,
    index: usize,
    to: u64,
) -> Result<(), Error> {
    let mut buf = vec![0u8; 64 << 10];
    while state.positions[index] < to && state.bodies[index].buffered() > 0 {
        let n = ((to - state.positions[index]) as usize).min(buf.len());
        file.seek(SeekFrom::Start(state.positions[index]))?;
        let mut got = 0usize;
        while got < n {
            match file.read(&mut buf[got..n])? {
                0 => return Err(Error::ShortRange),
                k => got += k,
            }
        }
        let chunk = buf[..n].to_vec();
        advance(state, file, index, &chunk)?;
    }
    Ok(())
}

fn bridge(
    shared: &Shared<'_>,
    state: &mut AuthState,
    file: &mut std::fs::File,
    index: usize,
    to: u64,
) -> Result<(), Error> {
    while state.positions[index] < to && state.bodies[index].buffered() > 0 {
        preserved(state, file, index, to)?;
    }
    if state.positions[index] >= to {
        return Ok(());
    }
    let bearer = shared.auth.bearer.as_deref().unwrap_or("");
    let secret = bearer.strip_prefix("Bearer ").unwrap_or(bearer);
    let mut buf = vec![0u8; 64 << 10];
    let mut end = to;
    while end > state.positions[index] {
        let n = ((end - state.positions[index]) as usize).min(buf.len());
        let from = end - n as u64;
        file.seek(SeekFrom::Start(from))?;
        let mut got = 0usize;
        while got < n {
            match file.read(&mut buf[got..n])? {
                0 => return Err(Error::ShortRange),
                k => got += k,
            }
        }
        let mut k = n;
        let mut freed = false;
        while k > 0 {
            k -= 1;
            if breaks(secret.as_bytes(), buf[k]) {
                state.positions[index] = from + k as u64;
                end = 0;
                freed = true;
                break;
            }
        }
        if !freed {
            end = from;
        }
    }
    while state.positions[index] < to && state.bodies[index].buffered() > 0 {
        preserved(state, file, index, to)?;
    }
    Ok(())
}

fn fetch_authenticated(shared: &Shared<'_>) -> Result<(), Error> {
    let mut state = AuthState {
        bodies: (0..shared.targets.len())
            .map(|_| shared.auth.body())
            .collect(),
        positions: vec![0u64; shared.targets.len()],
    };
    let mut order: Vec<Run> = shared.runs.to_vec();
    order.sort_by_key(|r| (r.file, r.first));
    for r in order {
        if shared.stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let index = r.file as usize;
        if r.first < state.positions[index] {
            return Err(Error::RangeUnsupported);
        }
        let mut buf = vec![0u8; (r.end - r.first) as usize];
        let link = match location(shared, index) {
            Ok(l) => l,
            Err(e @ (Error::HubDenied | Error::HubCredentialRedirect)) => return Err(e),
            Err(_) => {
                return Err(Error::ReadFailed);
            }
        };
        let mut last = Error::ReadFailed;
        let mut ok = false;
        for _ in 0..ATTEMPTS {
            match get(&shared.auth, &link, r.first, &mut buf) {
                Ok(()) => {
                    if (shared.check.run)(&r, &buf) {
                        ok = true;
                        break;
                    }
                    last = Error::ChecksumMismatch;
                }
                Err(e @ (Error::HubDenied | Error::HubCredentialRedirect)) => return Err(e),
                Err(e) => last = e,
            }
        }
        if !ok {
            return Err(last);
        }
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shared.targets[index].path)?;
        bridge(shared, &mut state, &mut file, index, r.first)?;
        advance(&mut state, &mut file, index, &buf)?;
        shared.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
    }
    // finish needs the scanner state, so run it here for the authenticated path.
    finish_authenticated(shared, &mut state)?;
    Ok(())
}

fn finish_authenticated(shared: &Shared<'_>, state: &mut AuthState) -> Result<(), Error> {
    for (i, target) in shared.targets.iter().enumerate() {
        if state.bodies[i].buffered() == 0 {
            continue;
        }
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&target.path)?;
        while state.positions[i] < target.size && state.bodies[i].buffered() > 0 {
            preserved(state, &mut file, i, target.size)?;
        }
        let tail = state.bodies[i].finish()?.to_vec();
        if !tail.is_empty() {
            let at = target.size - tail.len() as u64;
            file.seek(SeekFrom::Start(at))?;
            file.write_all(&tail)?;
        }
    }
    Ok(())
}

fn finish(_shared: &Shared<'_>) -> Result<(), Error> {
    Ok(())
}

/// Runs over sorted (offset, length) pieces of one file: adjacent pieces join
/// while the run stays under `limit` bytes.
///
/// Upstream: `pull_runs.zig:327  pub fn coalesce`.
pub fn coalesce(file: u32, offs: &[[u64; 2]], unit0: u32, limit: u64, out: &mut Vec<Run>) {
    let mut i: usize = 0;
    while i < offs.len() {
        let mut j = i + 1;
        while j < offs.len()
            && offs[j][0] == offs[j - 1][0] + offs[j - 1][1]
            && offs[j][0] + offs[j][1] - offs[i][0] <= limit
        {
            j += 1;
        }
        out.push(Run {
            file,
            first: offs[i][0],
            end: offs[j - 1][0] + offs[j - 1][1],
            units: [unit0 + i as u32, unit0 + j as u32],
        });
        i = j;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pull_runs.zig:333  test "adjacent pieces join into runs up to the limit, and a gap starts a new run"`.
    #[test]
    fn adjacent_pieces_join_into_runs_up_to_the_limit_and_a_gap_starts_a_new_run() {
        let mut out: Vec<Run> = Vec::new();
        let offs = [[100, 10], [110, 10], [120, 10], [140, 10], [150, 10]];
        coalesce(3, &offs, 7, 25, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(
            out[0],
            Run {
                file: 3,
                first: 100,
                end: 120,
                units: [7, 9]
            }
        );
        assert_eq!(
            out[1],
            Run {
                file: 3,
                first: 120,
                end: 130,
                units: [9, 10]
            }
        );
        assert_eq!(
            out[2],
            Run {
                file: 3,
                first: 140,
                end: 160,
                units: [10, 12]
            }
        );
    }

    /// Port-added: the shared progress line carries GiB counts and MiB/s.
    #[test]
    fn progress_line_reports_gib_and_rate() {
        let line = progress_line(2 << 30, 4 << 30, Duration::from_secs(10));
        assert_eq!(line, "  2.00 of 4.00 GiB, 204.8 MiB/s");
        assert_eq!(
            progress_line(0, 0, Duration::ZERO),
            "  0.00 of 0.00 GiB, 0.0 MiB/s"
        );
    }

    /// Port-added: an empty run list settles without work or callbacks.
    #[test]
    fn fetch_with_progress_empty_runs_is_a_noop() {
        struct Sink {
            calls: usize,
        }
        impl ProgressSink for Sink {
            fn on_progress(&mut self, _: u64, _: u64, _: Duration) {
                self.calls += 1;
            }
            fn on_finish(&mut self, _: &Summary) {
                self.calls += 1;
            }
        }
        let auth = Auth::default();
        let mut sink = Sink { calls: 0 };
        let check = Check {
            run: &|_, _| true,
        };
        fetch_with_progress(&[], &[], &check, &auth, Some(&mut sink)).unwrap();
        assert_eq!(sink.calls, 0);
    }

    /// Port-added: a cached target containing the bearer token is deleted and
    /// refuses before any transfer.
    #[test]
    fn fetch_deletes_a_target_holding_a_credential_body() {
        let dir = std::env::temp_dir().join(format!(
            "tf-pull-runs-cred-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cached.bin");
        let secret = "hf_fixturesecrettoken";
        std::fs::write(&path, format!("xx{secret}yy")).unwrap();
        let auth = Auth {
            endpoint: "https://hub.test".into(),
            bearer: Some(format!("Bearer {secret}")),
            source: "HF_TOKEN".into(),
        };
        let target = Target {
            url: "https://hub.test/x".into(),
            path: path.to_string_lossy().into_owned(),
            size: 16,
        };
        let run = Run {
            file: 0,
            first: 0,
            end: 16,
            units: [0, 0],
        };
        let check = Check {
            run: &|_, _| true,
        };
        assert_eq!(
            fetch_with_progress(&[target], &[run], &check, &auth, None),
            Err(Error::HubCredentialBody)
        );
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `breaks` accepts only bytes no raw or percent-encoded
    /// credential can contain.
    #[test]
    fn credential_break_bytes_exclude_secret_hex_and_percent() {
        let secret = b"hf_secret";
        assert!(breaks(secret, b' '));
        assert!(!breaks(secret, b'%'));
        assert!(!breaks(secret, b'a'));
        assert!(!breaks(secret, b'F'));
        assert!(!breaks(secret, b'h'));
    }
}
