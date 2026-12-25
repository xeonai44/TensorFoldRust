//! TENSORFOLD_REQUEST_JOURNAL: an opt-in, owner-only, rotated request journal; crashed requests are quarantined.
//!
//! Port of `zig/src/server/request_journal.zig` (288 lines). The POSIX file
//! descriptor, `flock` and owner-only mode checks live here over `std::fs`
//! and `libc::flock`; the record/recovery state machine matches upstream byte
//! for byte. The `Trace` wrapper (request_trace.zig) stays a documented gap.

#![cfg(unix)]

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};

/// Past this a file becomes `.1`, each older file moves up one, and the oldest of `FILES` is removed.
///
/// Upstream: `file_limit` (request_journal.zig:15).
pub const FILE_LIMIT: usize = 64 << 20;
/// Upstream: `files` (request_journal.zig:16).
pub const FILES: usize = 4;
/// The most one record holds: a larger body or reply is journaled by its size and SHA-256 only.
///
/// Upstream: `record_limit` (request_journal.zig:18).
pub const RECORD_LIMIT: usize = 8 << 20;
/// A quarantine lapses a day after the crash that set it, unless cleared sooner; at most `QUARANTINE_LIMIT` hold.
///
/// Upstream: `quarantine_s` (request_journal.zig:20).
pub const QUARANTINE_S: i64 = 24 * 60 * 60;
/// Upstream: `quarantine_limit` (request_journal.zig:21).
pub const QUARANTINE_LIMIT: usize = 4096;
/// Requests in flight at one crash are only flagged; one in flight at a second crash too is refused.
///
/// Upstream: `refuse_at` (request_journal.zig:23).
const REFUSE_AT: u32 = 2;
/// Upstream: `path_max` (request_journal.zig:24).
const PATH_MAX: usize = 4000;

/// The API key's label, the route and the whole body: one key's crashed request never blocks another key's.
///
/// Upstream: `Fingerprint` (request_journal.zig:32).
pub type Fingerprint = [u8; 32];

/// Why a journal could not be opened or read.
///
/// Upstream: the `error.*` set request_journal.zig returns (the allocator's
/// failure is not representable in Rust).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JournalError {
    Busy,
    Permissions,
    Open,
    Path,
    Read,
    Write,
}

impl JournalError {
    pub fn name(self) -> &'static str {
        match self {
            JournalError::Busy => "JournalBusy",
            JournalError::Permissions => "JournalPermissions",
            JournalError::Open => "JournalOpen",
            JournalError::Path => "JournalPath",
            JournalError::Read => "JournalRead",
            JournalError::Write => "JournalWrite",
        }
    }
}

impl std::fmt::Display for JournalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for JournalError {}

/// The API key's label, the route and the whole body hashed: `fingerprint` (request_journal.zig:34).
pub fn fingerprint(key: &str, chat: bool, body: &Value) -> Fingerprint {
    let mut h = Sha256::new();
    h.update(b"tensorfold-quarantine-1\0");
    h.update(key.as_bytes());
    h.update(b"\0");
    h.update(if chat { &b"chat"[..] } else { &b"completion"[..] });
    h.update(b"\0");
    let text = serde_json::to_string(body).unwrap_or_else(|_| "null".into());
    h.update(text.as_bytes());
    h.finalize().into()
}

/// What serve prints when the journal can't be opened.
///
/// Upstream: `why` (request_journal.zig:45).
pub fn why(e: JournalError) -> &'static str {
    match e {
        JournalError::Busy => "another server holds it (its .lock file is locked)",
        JournalError::Permissions => {
            "it or its .lock file is not a regular file only its owner can read and write"
        }
        JournalError::Open => "it or its .lock file cannot be opened, or is a symbolic link",
        JournalError::Path => "the path is empty or too long",
        JournalError::Read => "JournalRead",
        JournalError::Write => "JournalWrite",
    }
}

/// One request journal: the lock, the current file, the recovery quarantine map.
///
/// Upstream: `Journal` (request_journal.zig:58).
#[derive(Debug)]
pub struct Journal {
    pub path: String,
    lock: Option<File>,
    fd: Option<File>,
    bytes: usize,
    /// The rotation threshold; default [`FILE_LIMIT`] (upstream's `limit`, tests shrink it).
    pub limit: usize,
    /// Records not written since open (upstream `lost`).
    pub lost: AtomicU64,
    blocked: HashMap<Fingerprint, i64>,
}

fn suffix(n: usize) -> &'static str {
    ["", ".1", ".2", ".3", ".4", ".5", ".6", ".7", ".8"][n]
}

fn sibling(path: &str, tail: &str) -> Result<String, JournalError> {
    let out = format!("{path}{tail}");
    if out.len() > PATH_MAX + 15 {
        return Err(JournalError::Path);
    }
    Ok(out)
}

/// Whether `file` is a regular file only its owner can read or write.
///
/// Upstream: `private` (request_log.zig:197 / request_journal.zig:182).
fn private(file: &File) -> bool {
    match file.metadata() {
        Ok(m) => (m.mode() & 0o170000) == 0o100000 && (m.mode() & 0o077) == 0,
        Err(_) => false,
    }
}

/// Opens a regular file with `flags`, mode 0600, refusing links and shared files.
///
/// Upstream: `openPrivate` (request_journal.zig:181).
fn open_private(path: &str, read: bool, write: bool, append: bool, create: bool, excl: bool) -> Result<File, JournalError> {
    let mut opts = OpenOptions::new();
    opts.read(read)
        .write(write)
        .append(append)
        .create(create)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    if excl {
        opts.create_new(true);
    }
    let file = opts.open(path).map_err(|_| JournalError::Open)?;
    if private(&file) {
        Ok(file)
    } else {
        Err(JournalError::Permissions)
    }
}

/// `flock(fd, LOCK_EX | LOCK_NB)`: true when this process took the lock.
fn flock_exclusive(file: &File) -> bool {
    // SAFETY: `file` owns a valid open file descriptor for the call; `flock`
    // only takes an OS advisory lock keyed by that descriptor.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    rc == 0
}

impl Journal {
    /// Takes `path.lock`, reads every kept file and quarantines the requests a crash left without a finish.
    ///
    /// Upstream: `open` (request_journal.zig:70).
    pub fn open(path: &str) -> Result<Journal, JournalError> {
        if path.is_empty() || path.len() > PATH_MAX || path.contains('\0') {
            return Err(JournalError::Path);
        }
        let lock_path = sibling(path, ".lock")?;
        let lock = open_private(&lock_path, true, true, false, true, false)?;
        if !flock_exclusive(&lock) {
            return Err(JournalError::Busy);
        }
        let fd = open_private(path, true, true, true, true, false)?;
        let now = now();
        let mut r = Recovery {
            now,
            ..Recovery::default()
        };
        let mut older = FILES;
        while older > 1 {
            older -= 1;
            let old_path = sibling(path, suffix(older))?;
            if let Ok(mut f) = File::open(&old_path) {
                if r.scan(&mut f).is_err() {
                    return Err(JournalError::Read);
                }
            }
        }
        if r.scan(&mut fd.try_clone().map_err(|_| JournalError::Read)?).is_err() {
            return Err(JournalError::Read);
        }
        let mut j = Journal {
            path: path.to_string(),
            lock: Some(lock),
            fd: Some(fd),
            bytes: r.whole,
            limit: FILE_LIMIT,
            lost: AtomicU64::new(0),
            blocked: HashMap::new(),
        };
        // a crash mid-write leaves a torn last line; the next record starts on a fresh one
        if r.size > r.whole {
            let fd = j.fd.as_mut().ok_or(JournalError::Write)?;
            fd.set_len(r.whole as u64).map_err(|_| JournalError::Write)?;
        }
        r.settle(&mut j)?;
        if r.skipped > 0 {
            eprintln!(
                "request journal {path}: {} unreadable record(s) passed over",
                r.skipped
            );
        }
        if !j.blocked.is_empty() {
            eprintln!(
                "request journal {path}: {} request(s) quarantined after crashes",
                j.blocked.len()
            );
        }
        Ok(j)
    }

    /// Upstream: `close` (request_journal.zig:95).
    pub fn close(self) {
        let lost = self.lost.load(Ordering::Relaxed);
        if lost > 0 {
            eprintln!(
                "request journal {}: {lost} record(s) were not written",
                self.path
            );
        }
        // fields drop: the data descriptor closes before the lock descriptor
        drop(self.fd);
        drop(self.lock);
    }

    /// A clean stop: requests still open now were not in flight at a crash.
    ///
    /// Upstream: `stopped` (request_journal.zig:108).
    pub fn stopped(&mut self) {
        let o = self.record("stop", None);
        self.append(Value::Object(o));
    }

    /// Whether this fingerprint crashed the server and is refused until it lapses or the operator clears it.
    ///
    /// Upstream: `quarantined` (request_journal.zig:116).
    pub fn quarantined(&self, fp: Fingerprint) -> bool {
        match self.blocked.get(&fp) {
            Some(&until) => now() < until,
            None => false,
        }
    }

    /// One record's header fields: version, kind, optional id, timestamp.
    ///
    /// Upstream: `record` (request_journal.zig:122).
    pub fn record(&self, kind: &str, id: Option<&str>) -> Map<String, Value> {
        let mut o = Map::new();
        o.insert("version".into(), Value::from(1));
        o.insert("kind".into(), Value::String(kind.to_string()));
        if let Some(s) = id {
            o.insert("id".into(), Value::String(s.to_string()));
        }
        o.insert("at".into(), Value::from(self.now()));
        o
    }

    /// One record as one line in one write, with no sync; a failure or a full file loses the record, never the request.
    ///
    /// Upstream: `append` (request_journal.zig:133).
    pub fn append(&mut self, value: Value) {
        let mut line = match serde_json::to_string(&value) {
            Ok(s) => s,
            Err(_) => return self.lose(),
        };
        line.push('\n');
        let bytes = line.as_bytes();
        if bytes.len() > RECORD_LIMIT {
            return self.lose();
        }
        if self.fd.is_some() && self.bytes > 0 && self.bytes + bytes.len() > self.limit {
            self.rotate();
        }
        let Some(fd) = self.fd.as_mut() else {
            return self.lose();
        };
        match fd.write(bytes) {
            Ok(n) if n == bytes.len() => {
                self.bytes += bytes.len();
                return;
            }
            Ok(n) => {
                if n > 0 {
                    let _ = fd.set_len(self.bytes as u64);
                }
            }
            Err(_) => {}
        }
        self.lose();
    }

    /// The current file becomes `.1`, older ones move up, and a new one starts; a failure stops the journal.
    ///
    /// Upstream: `rotate` (request_journal.zig:154).
    fn rotate(&mut self) {
        self.fd = None;
        let mut i = FILES - 1;
        while i > 0 {
            if let (Ok(from), Ok(to)) = (
                sibling(&self.path, suffix(i - 1)),
                sibling(&self.path, suffix(i)),
            ) {
                let _ = std::fs::rename(&from, &to);
            }
            i -= 1;
        }
        self.fd = open_private(&self.path, false, true, true, true, true).ok();
        self.bytes = 0;
    }

    fn lose(&self) {
        let previous = self.lost.fetch_add(1, Ordering::Relaxed);
        if previous == 0 {
            eprintln!(
                "request journal {}: a record was not written (a full disk, an I/O error or a record past {} MiB); requests go on",
                self.path,
                RECORD_LIMIT >> 20
            );
        }
    }

    fn now(&self) -> i64 {
        now()
    }
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Default, Clone, Copy)]
struct Crashes {
    n: u32,
    until: i64,
}

/// The kept files read oldest first: starts still open at the end were in flight when the server last stopped.
///
/// Upstream: `Recovery` (request_journal.zig:191).
#[derive(Default)]
struct Recovery {
    now: i64,
    pending: Vec<(String, Fingerprint)>,
    crashes: Vec<(Fingerprint, Crashes)>,
    skipped: usize,
    size: usize,
    whole: usize,
}

impl Recovery {
    fn scan(&mut self, fd: &mut File) -> Result<(), JournalError> {
        let mut line: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 1 << 16];
        let mut over = false;
        self.size = 0;
        self.whole = 0;
        fd.seek(SeekFrom::Start(0)).map_err(|_| JournalError::Read)?;
        loop {
            let n = fd.read(&mut chunk).map_err(|_| JournalError::Read)?;
            if n == 0 {
                break;
            }
            let mut rest = &chunk[..n];
            self.size += rest.len();
            while let Some(at) = rest.iter().position(|&b| b == b'\n') {
                if !over {
                    line.extend_from_slice(&rest[..at]);
                }
                if over {
                    self.skipped += 1;
                } else {
                    let text = String::from_utf8_lossy(&line).into_owned();
                    self.entry(&text);
                }
                line.clear();
                over = false;
                rest = &rest[at + 1..];
                self.whole = self.size - rest.len();
            }
            if !over && line.len() + rest.len() > RECORD_LIMIT {
                over = true;
                line.clear();
            } else if !over {
                line.extend_from_slice(rest);
            }
        }
        Ok(())
    }

    fn entry(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(text) else {
            return self.skip();
        };
        let Some(version) = v.get("version").and_then(Value::as_i64) else {
            return self.skip();
        };
        if version != 1 {
            return self.skip();
        }
        let Some(kind) = v.get("kind").and_then(Value::as_str) else {
            return self.skip();
        };
        if kind == "stop" {
            self.pending.clear();
            return;
        }
        if kind == "clear" {
            let all = v.get("all").is_some_and(crate::pyrepr::truthy);
            if all {
                self.crashes.clear();
            } else {
                let Some(fp) = hex_of(&v) else {
                    return self.skip();
                };
                self.crashes.retain(|(f, _)| *f != fp);
            }
            return;
        }
        let Some(id) = v.get("id").and_then(Value::as_str) else {
            return self.skip();
        };
        if kind == "start" {
            let Some(fp) = hex_of(&v) else {
                return self.skip();
            };
            if let Some(entry) = self.pending.iter_mut().find(|(k, _)| k == id) {
                entry.1 = fp;
            } else {
                self.pending.push((id.to_string(), fp));
            }
            return;
        }
        if kind != "finish" && kind != "quarantine" {
            return;
        }
        self.pending.retain(|(k, _)| k != id);
        if kind != "quarantine" {
            return;
        }
        let Some(at) = v.get("at").and_then(Value::as_i64) else {
            return self.skip();
        };
        let Some(fp) = hex_of(&v) else {
            return self.skip();
        };
        self.add(fp, at + QUARANTINE_S);
    }

    fn add(&mut self, fp: Fingerprint, until: i64) {
        if until <= self.now {
            return;
        }
        if let Some((_, w)) = self.crashes.iter_mut().find(|(f, _)| *f == fp) {
            w.n += 1;
            w.until = w.until.max(until);
        } else {
            self.crashes.push((fp, Crashes { n: 1, until }));
        }
    }

    /// The last session's open starts are quarantined, then every fingerprint in flight at two crashes is refused.
    ///
    /// Upstream: `settle` (request_journal.zig:269).
    fn settle(&mut self, j: &mut Journal) -> Result<(), JournalError> {
        let pending = std::mem::take(&mut self.pending);
        for (id, fp) in pending {
            let mut o = j.record("quarantine", Some(&id));
            o.insert(
                "fingerprint".into(),
                Value::String(hex_text(&fp)),
            );
            j.append(Value::Object(o));
            self.add(fp, self.now + QUARANTINE_S);
        }
        for (fp, w) in &self.crashes {
            if w.n >= REFUSE_AT && j.blocked.len() < QUARANTINE_LIMIT {
                j.blocked.insert(*fp, w.until);
            }
        }
        Ok(())
    }

    fn skip(&mut self) {
        self.skipped += 1;
    }
}

fn hex_text(fp: &Fingerprint) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in fp {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn hex_of(v: &Value) -> Option<Fingerprint> {
    let text = v.get("fingerprint").and_then(Value::as_str)?;
    if text.len() != 64 {
        return None;
    }
    let b = text.as_bytes();
    let mut fp = [0u8; 32];
    for i in 0..32 {
        let hi = (b[i * 2] as char).to_digit(16)?;
        let lo = (b[i * 2 + 1] as char).to_digit(16)?;
        fp[i] = (hi * 16 + lo) as u8;
    }
    Some(fp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    fn temp_path(name: &str) -> String {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-journal-{}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            name
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("requests.jsonl").to_string_lossy().into_owned()
    }

    fn records(path: &str) -> Vec<Value> {
        let raw = std::fs::read_to_string(path).unwrap_or_default();
        raw.split('\n')
            .filter(|line| !line.is_empty())
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    fn kinds(path: &str, kind: &str) -> Vec<Value> {
        records(path)
            .into_iter()
            .filter(|r| r.get("kind").and_then(Value::as_str) == Some(kind))
            .collect()
    }

    fn in_flight(j: &mut Journal, body: &Value, key: &str, id: &str) {
        let fp = fingerprint(key, true, body);
        let mut o = j.record("start", Some(id));
        o.insert("fingerprint".into(), Value::String(hex_text(&fp)));
        o.insert("seed".into(), Value::Null);
        o.insert("body".into(), body.clone());
        j.append(Value::Object(o));
    }

    /// Port-added: the start record carries path, fingerprint, seed and the
    /// redacted body once the caller supplies them; `stopped` closes cleanly.
    #[test]
    fn records_keep_their_header_fields_and_a_clean_stop_quarantines_nothing() {
        let path = temp_path("header");
        let mut j = Journal::open(&path).unwrap();
        let body = json!({"model": "m", "messages": []});
        in_flight(&mut j, &body, "alice", "chatcmpl-1");
        let o = j.record("finish", Some("chatcmpl-1"));
        assert_eq!(o.get("version"), Some(&json!(1)));
        j.append(Value::Object(o));
        j.stopped();
        j.close();
        assert_eq!(kinds(&path, "start").len(), 1);
        assert_eq!(kinds(&path, "finish").len(), 1);
        assert_eq!(kinds(&path, "stop").len(), 1);
        let start = &kinds(&path, "start")[0];
        assert_eq!(start["fingerprint"].as_str().unwrap().len(), 64);
        // reopening after stop quarantines nothing
        let mut j = Journal::open(&path).unwrap();
        assert!(kinds(&path, "quarantine").is_empty());
        j.stopped();
        j.close();
    }

    /// Port-added: a torn last line is cut, an unreadable one passed over, and a second server refused.
    /// Upstream: request_journal_test.zig:382.
    #[test]
    fn a_torn_last_line_is_cut_an_unreadable_one_passed_over_and_a_second_server_refused() {
        let path = temp_path("torn");
        {
            let mut j = Journal::open(&path).unwrap();
            assert_eq!(Journal::open(&path).err(), Some(JournalError::Busy));
            let fd = j.fd.as_mut().unwrap();
            fd.write_all(b"bad\n").unwrap();
            fd.write_all(b"{\"kind\":").unwrap();
        }
        let mut j = Journal::open(&path).unwrap();
        j.stopped();
        j.close();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.starts_with("bad\n{\"version\":1,\"kind\":\"stop\""));
        // shared file and symlink refusals
        let shared = path.replace("requests.jsonl", "shared.jsonl");
        std::fs::write(&shared, "").unwrap();
        std::fs::set_permissions(&shared, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
        assert_eq!(Journal::open(&shared).err(), Some(JournalError::Permissions));
        let link = path.replace("requests.jsonl", "link.jsonl");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert_eq!(Journal::open(&link).err(), Some(JournalError::Open));
    }

    /// Port-added: a request in flight at two crashes is refused after restart, for its own key only.
    /// Upstream: request_journal_test.zig:264.
    #[test]
    fn a_request_in_flight_at_two_crashes_is_refused_after_restart_for_its_own_key_only() {
        let path = temp_path("crashes");
        let crashed = json!({"model": "m", "messages": [{"role": "user", "content": "hello"}], "seed": 9});
        for crash in 0..2 {
            let mut j = Journal::open(&path).unwrap();
            assert_eq!(kinds(&path, "quarantine").len(), crash);
            in_flight(&mut j, &crashed, "alice", &format!("chatcmpl-{crash}"));
            j.close(); // a close without a stop: the process died
        }
        {
            let mut j = Journal::open(&path).unwrap();
            assert_eq!(kinds(&path, "quarantine").len(), 2);
            assert!(j.quarantined(fingerprint("alice", true, &crashed)));
            assert!(!j.quarantined(fingerprint("bob", true, &crashed)));
            assert!(!j.quarantined(fingerprint("alice", true, &json!({"seed": 10}))));
            j.stopped();
        }
        let j = Journal::open(&path).unwrap();
        assert_eq!(kinds(&path, "quarantine").len(), 2); // nothing in flight, nothing new
        assert!(j.quarantined(fingerprint("alice", true, &crashed)));
        j.close();
    }

    /// Port-added: of several requests in flight at one crash, only one in
    /// flight again at a second is refused. Upstream: request_journal_test.zig:294.
    #[test]
    fn of_several_requests_in_flight_at_one_crash_only_one_in_flight_again_at_a_second_is_refused() {
        let path = temp_path("pairs");
        let bodies: Vec<Value> = (1..=3)
            .map(|seed| json!({"model": "m", "seed": seed}))
            .collect();
        let fp = |body: &Value| fingerprint("", true, body);
        let mut id = 0;
        for pair in [[0usize, 1], [0, 2]] {
            let mut j = Journal::open(&path).unwrap();
            for body in &bodies {
                assert!(!j.quarantined(fp(body)));
            }
            for k in pair {
                id += 1;
                in_flight(&mut j, &bodies[k], "", &format!("chatcmpl-{id}"));
            }
            j.close();
        }
        let j = Journal::open(&path).unwrap();
        assert!(j.quarantined(fp(&bodies[0])));
        assert!(!j.quarantined(fp(&bodies[1])) && !j.quarantined(fp(&bodies[2])));
        assert_eq!(kinds(&path, "quarantine").len(), 4);
        j.close();
    }

    /// Port-added: a clean stop quarantines nothing, a clear record lifts one, and an old one lapses.
    /// Upstream: request_journal_test.zig:317.
    #[test]
    fn a_clean_stop_quarantines_nothing_a_clear_record_lifts_one_and_an_old_one_lapses() {
        let path = temp_path("clear");
        let body = json!({"model": "m", "messages": []});
        let fp = fingerprint("", true, &body);
        let hex = hex_text(&fp);
        {
            let mut j = Journal::open(&path).unwrap();
            in_flight(&mut j, &body, "", "id1");
            j.stopped();
        }
        for _ in 0..2 {
            let mut j = Journal::open(&path).unwrap();
            in_flight(&mut j, &body, "", "id2");
        }
        assert_eq!(kinds(&path, "quarantine").len(), 1); // the stopped one was not a crash
        {
            let mut j = Journal::open(&path).unwrap();
            assert!(j.quarantined(fp));
            let line = format!("{{\"version\":1,\"kind\":\"clear\",\"fingerprint\":\"{hex}\"}}\n");
            j.append(serde_json::from_str(line.trim()).unwrap());
        }
        {
            let mut j = Journal::open(&path).unwrap();
            assert!(!j.quarantined(fp));
            let old = now() - QUARANTINE_S - 1;
            for _ in 0..2 {
                j.append(json!({
                    "version": 1, "kind": "quarantine", "id": "x",
                    "fingerprint": hex, "at": old,
                }));
            }
        }
        let j = Journal::open(&path).unwrap();
        assert!(!j.quarantined(fp));
        j.close();
    }

    /// Port-added: files rotate at their cap, four are kept, and a start in a rotated file is still flagged.
    /// Upstream: request_journal_test.zig:400.
    #[test]
    fn files_rotate_at_their_cap_four_are_kept_and_a_start_in_a_rotated_file_is_still_flagged() {
        let path = temp_path("rotate");
        let body = json!({"model": "m", "messages": []});
        {
            let mut j = Journal::open(&path).unwrap();
            j.limit = 2048;
            in_flight(&mut j, &body, "", "id");
            for _ in 0..40 {
                let o = j.record("note", Some("filler"));
                j.append(Value::Object(o));
            }
        }
        assert_eq!(kinds(&format!("{path}.1"), "start").len(), 1);
        {
            let mut j = Journal::open(&path).unwrap();
            assert_eq!(kinds(&path, "quarantine").len(), 1);
            j.limit = 2048;
            for _ in 0..400 {
                let o = j.record("note", Some("filler"));
                j.append(Value::Object(o));
            }
            assert_eq!(j.lost.load(Ordering::Relaxed), 0);
        }
        for name in ["requests.jsonl", "requests.jsonl.1", "requests.jsonl.2", "requests.jsonl.3"] {
            let p = path.replace("requests.jsonl", name);
            let size = std::fs::metadata(&p).unwrap().len();
            assert!(size <= 2048, "{name} is {size}");
        }
        assert!(!std::path::Path::new(&format!("{path}.4")).exists());
    }

    /// Port-added: a write that fails loses its record and the journal keeps
    /// taking later requests. Upstream: request_journal_test.zig:432.
    #[test]
    fn a_write_that_fails_loses_its_record_and_later_appends_go_on() {
        let path = temp_path("lost");
        let mut j = Journal::open(&path).unwrap();
        let writable = j.fd.take();
        j.fd = Some(File::open(&path).unwrap()); // read-only: writes fail, as on a full disk
        let o = j.record("note", Some("x"));
        j.append(Value::Object(o));
        assert!(j.lost.load(Ordering::Relaxed) >= 1);
        j.fd = writable;
        let o = j.record("note", Some("y"));
        j.append(Value::Object(o));
        assert_eq!(kinds(&path, "note").len(), 1);
        j.close();
    }

    /// Port-added: owner-only mode and lock files are created 0600.
    #[test]
    fn the_journal_and_its_lock_are_owner_only_and_path_errors_are_named() {
        let path = temp_path("private");
        let j = Journal::open(&path).unwrap();
        for p in [path.clone(), format!("{path}.lock")] {
            let mode = std::fs::metadata(&p).unwrap().mode() & 0o777;
            assert_eq!(mode, 0o600, "{p}");
        }
        j.close();
        assert_eq!(Journal::open("").err(), Some(JournalError::Path));
        assert_eq!(why(JournalError::Busy), "another server holds it (its .lock file is locked)");
        assert_eq!(why(JournalError::Path), "the path is empty or too long");
    }
}
