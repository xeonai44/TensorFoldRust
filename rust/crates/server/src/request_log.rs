//! TENSORFOLD_REQUEST_LOG: each chat and completion body appended as one JSON
//! line, images and salts redacted.
//!
//! Port of `zig/src/server/request_log.zig` (370 lines, 4 tests). Upstream's
//! raw file descriptors, `flock` and owner-only mode checks live here over
//! `std::fs` and `libc::flock` on Unix; on Windows the log stays off, exactly
//! as upstream refuses Windows files.

use serde_json::{Map, Value};
use std::io::Write as _;
use std::sync::atomic::{AtomicU8, Ordering};

/// Past this the file rotates: it becomes `.1` and a fresh file takes the
/// newest records.
///
/// Upstream: `request_log.zig:10  pub const file_limit`.
pub const FILE_LIMIT: u64 = 64 << 20;
/// The current log and its one previous file, ``path`` and ``path.1``: at
/// most twice ``file_limit`` together.
///
/// Upstream: `request_log.zig:12  pub const files`.
pub const FILES: usize = 2;
/// The most one record holds: a longer body or reply is refused.
///
/// Upstream: `request_log.zig:14  pub const record_limit`.
pub const RECORD_LIMIT: usize = 8 << 20;
/// A refusal's message is kept to this: a longer one is cut.
///
/// Upstream: `request_log.zig:16  pub const error_limit`.
pub const ERROR_LIMIT: usize = 4 << 10;

fn is_file_payload(key: &str) -> bool {
    matches!(key, "file_data" | "data" | "url" | "file_url")
}

fn type_is(v: &Value, name: &str) -> bool {
    v.get("type").and_then(Value::as_str) == Some(name)
}

/// The body with every image part's URL, every inline document payload and
/// any cache salt replaced, the rest kept.
///
/// Upstream: `request_log.zig:22  pub fn redact`.
#[must_use]
pub fn redact(v: &Value) -> Value {
    match v {
        Value::Array(items) => Value::Array(items.iter().map(redact).collect()),
        Value::Object(o) => {
            if type_is(v, "image_url") || type_is(v, "image") || type_is(v, "input_image") {
                let mut copy = o.clone();
                copy.remove("image");
                copy.remove("input_image");
                copy.insert(
                    "image_url".into(),
                    serde_json::json!({"url": "<redacted>"}),
                );
                return Value::Object(copy);
            }
            if type_is(v, "file") || type_is(v, "input_file") {
                let mut copy = o.clone();
                if let Some(Value::Object(f)) = v.get("file") {
                    let mut file_copy = f.clone();
                    for (key, item) in f {
                        if is_file_payload(key) || key == "cache_salt" {
                            file_copy.insert(key.clone(), Value::String("<redacted>".into()));
                        } else {
                            file_copy.insert(key.clone(), redact(item));
                        }
                    }
                    copy.insert("file".into(), Value::Object(file_copy));
                }
                for (key, item) in o {
                    if is_file_payload(key) || key == "cache_salt" {
                        copy.insert(key.clone(), Value::String("<redacted>".into()));
                    } else if key != "file" {
                        copy.insert(key.clone(), redact(item));
                    }
                }
                return Value::Object(copy);
            }
            let mut out = Map::new();
            for (k, item) in o {
                let value = if k == "cache_salt" {
                    Value::String("<redacted>".into())
                } else {
                    redact(item)
                };
                out.insert(k.clone(), value);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Whether ``body`` is background work: batch jobs are not client traffic and
/// are not logged.
///
/// Upstream: `request_log.zig:69  pub fn isBackground`.
#[must_use]
pub fn is_background(body: &Value) -> bool {
    body.get("priority").and_then(Value::as_str) == Some("background")
}

/// Appends ``body`` to ``path`` unless it is background work.
///
/// Upstream: `request_log.zig:75  pub fn append`.
pub fn append(path: &std::path::Path, body: &Value, limit: u64) {
    if is_background(body) {
        return;
    }
    let redacted = redact(body);
    write(path, &redacted, limit);
}

/// The typed request record: the same redacted body ``append`` writes, beside
/// the id its reply will name.
///
/// Upstream: `request_log.zig:81  pub fn appendRequest`.
pub fn append_request(
    path: &std::path::Path,
    id: Option<&str>,
    body: &Value,
    limit: u64,
) {
    if is_background(body) {
        return;
    }
    let mut o = Map::new();
    o.insert("type".into(), Value::String("request".into()));
    o.insert(
        "id".into(),
        id.map_or(Value::Null, |s| Value::String(s.to_string())),
    );
    o.insert("body".into(), redact(body));
    write(path, &Value::Object(o), limit);
}

/// One finished reply: what the client got and what the server measured, or a
/// refusal's message.
///
/// Upstream: `request_log.zig:94  pub const Reply`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply<'a> {
    pub id: &'a str,
    pub status: u16,
    pub stream: bool,
    pub finish_reason: Option<&'a str>,
    pub text: &'a str,
    pub reasoning: Option<&'a str>,
    pub prompt_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub queue_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub decode_tps: Option<f64>,
    pub truncated: bool,
    pub error_message: Option<&'a str>,
}

fn int_or_null(n: Option<i64>) -> Value {
    n.map_or(Value::Null, Value::from)
}

fn float_or_null(v: Option<f64>) -> Value {
    v.map_or(Value::Null, |f| {
        serde_json::Number::from_f64((f * 10.0).round() / 10.0)
            .map_or(Value::Null, Value::Number)
    })
}

/// Appends ``r`` as one reply record (``append``'s rules: owner-only file, no
/// headers or keys).
///
/// Upstream: `request_log.zig:116  pub fn appendReply`.
pub fn append_reply(path: &std::path::Path, r: &Reply<'_>, limit: u64) {
    let mut o = Map::new();
    o.insert("type".into(), Value::String("reply".into()));
    o.insert("id".into(), Value::String(r.id.to_string()));
    o.insert("status".into(), Value::from(r.status));
    if r.status >= 400 {
        let m = r.error_message.unwrap_or("");
        let text = String::from_utf8_lossy(cut_to(m.as_bytes(), ERROR_LIMIT)).into_owned();
        o.insert("error".into(), Value::String(text));
        write(path, &Value::Object(o), limit);
        return;
    }
    o.insert("stream".into(), Value::Bool(r.stream));
    o.insert(
        "finish_reason".into(),
        r.finish_reason
            .map_or(Value::Null, |s| Value::String(s.to_string())),
    );
    o.insert("text".into(), Value::String(r.text.to_string()));
    o.insert(
        "reasoning".into(),
        r.reasoning
            .map_or(Value::Null, |s| Value::String(s.to_string())),
    );
    let mut usage = Map::new();
    usage.insert("prompt_tokens".into(), int_or_null(r.prompt_tokens));
    usage.insert("cached_tokens".into(), int_or_null(r.cached_tokens));
    usage.insert(
        "completion_tokens".into(),
        int_or_null(r.completion_tokens),
    );
    o.insert("usage".into(), Value::Object(usage));
    let mut timings = Map::new();
    timings.insert("queue_ms".into(), float_or_null(r.queue_ms));
    timings.insert("ttft_ms".into(), float_or_null(r.ttft_ms));
    timings.insert("decode_tps".into(), float_or_null(r.decode_tps));
    o.insert("timings".into(), Value::Object(timings));
    o.insert("truncated".into(), Value::Bool(r.truncated));
    if let Some(m) = r.error_message {
        let text = String::from_utf8_lossy(cut_to(m.as_bytes(), ERROR_LIMIT)).into_owned();
        o.insert("error".into(), Value::String(text));
    }
    write(path, &Value::Object(o), limit);
}

/// ``m`` cut to ``max`` bytes, never inside a UTF-8 sequence: a cut record
/// still parses.
///
/// Upstream: `request_log.zig:158  pub fn cutTo`.
#[must_use]
pub fn cut_to(m: &[u8], max: usize) -> &[u8] {
    if m.len() <= max {
        return m;
    }
    let mut i = max;
    while i > 0 && (m[i] & 0xc0) == 0x80 {
        i -= 1;
    }
    &m[..i]
}

/// The reasons the log can stop taking records: each warns once, and one does
/// not silence another.
const WHY_REFUSED: u8 = 1 << 0;
const WHY_OPEN: u8 = 1 << 1;
const WHY_ROTATED: u8 = 1 << 2;
const WHY_IO: u8 = 1 << 3;

static WARNED: AtomicU8 = AtomicU8::new(0);

fn warn_once(path: &std::path::Path, bit: u8, message: &str) {
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    eprintln!("TENSORFOLD_REQUEST_LOG {}: {message}", path.display());
}

/// Whether a file is a regular file only its owner can read or write.
///
/// Upstream: `request_log.zig:193  pub fn private`.
#[cfg(unix)]
#[must_use]
pub fn private_file(file: &std::fs::File) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    match file.metadata() {
        Ok(m) => (m.mode() & 0o170000) == 0o100000 && (m.mode() & 0o077) == 0,
        Err(_) => false,
    }
}

#[cfg(unix)]
fn open_private(
    path: &std::path::Path,
    write: bool,
    append: bool,
    create: bool,
) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(!write).write(write).append(append).create(create).mode(0o600).custom_flags(
        libc::O_NOFOLLOW | libc::O_CLOEXEC,
    );
    opts.open(path)
}

#[cfg(unix)]
fn lock_exclusive(file: &std::fs::File) -> bool {
    use std::os::unix::io::AsRawFd as _;
    loop {
        // SAFETY: `file` owns a valid open descriptor for the call; `flock`
        // only takes an advisory OS lock keyed by that descriptor.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc == 0 {
            return true;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return false;
        }
    }
}

/// The archive cut to its last record boundary within ``limit``: a torn
/// record never survives the cut.
///
/// Upstream: `request_log.zig:278  fn cutToRecord`.
#[cfg(unix)]
fn cut_to_record(file: &std::fs::File, limit: u64) {
    use std::os::unix::fs::FileExt as _;
    let mut buf = [0u8; 4096];
    let mut end = limit;
    while end > 0 {
        let start = end.saturating_sub(buf.len() as u64);
        let want = (end - start) as usize;
        let n = match file.read_at(&mut buf[..want], start) {
            Ok(n) => n,
            Err(_) => return,
        };
        if n == 0 {
            break;
        }
        if let Some(i) = buf[..n].iter().rposition(|&b| b == b'\n') {
            let _ = file.set_len(start + i as u64 + 1);
            return;
        }
        end = start;
    }
    let _ = file.set_len(0);
}

/// One JSON line, appended through the owner-only file both records use.
///
/// Upstream: `request_log.zig:166  fn write`.
fn write(path: &std::path::Path, value: &Value, limit: u64) {
    #[cfg(not(unix))]
    {
        let _ = (path, value, limit);
        warn_once(
            path,
            WHY_OPEN,
            "Windows keeps file access in ACLs this writer cannot set, so the log stays off there",
        );
        return;
    }
    #[cfg(unix)]
    {
        let line = match serde_json::to_string(value) {
            Ok(line) => line,
            Err(_) => return,
        };
        let mut framed = line.into_bytes();
        framed.push(b'\n');
        let needed = framed.len() as u64;
        if needed > RECORD_LIMIT as u64 {
            warn_once(
                path,
                WHY_REFUSED,
                &format!("a record past {} MiB was refused", RECORD_LIMIT >> 20),
            );
            return;
        }
        if needed > limit {
            warn_once(
                path,
                WHY_REFUSED,
                &format!("a record past its {} MiB file limit was refused", limit >> 20),
            );
            return;
        }
        let lock_path = {
            let mut s = path.as_os_str().to_os_string();
            s.push(".lock");
            std::path::PathBuf::from(s)
        };
        let Some(lock_fd) = open_private(&lock_path, true, false, true).ok() else {
            warn_once(
                path,
                WHY_OPEN,
                "its .lock file cannot be opened, or it is a symbolic link",
            );
            return;
        };
        if !private_file(&lock_fd) {
            warn_once(
                path,
                WHY_OPEN,
                "its .lock file is not a regular file only its owner can read",
            );
            return;
        }
        if !lock_exclusive(&lock_fd) {
            warn_once(path, WHY_IO, "its .lock file cannot be locked");
            return;
        }
        let Ok(mut fd) = open_private(path, true, true, true) else {
            warn_once(path, WHY_OPEN, "it cannot be opened, or it is a symbolic link");
            return;
        };
        if !private_file(&fd) {
            warn_once(
                path,
                WHY_OPEN,
                "it is not a regular file only its owner can read",
            );
            return;
        }
        let mut size = match fd.metadata() {
            Ok(m) => m.len(),
            Err(_) => {
                warn_once(path, WHY_IO, "its size cannot be read");
                return;
            }
        };
        if size > limit - needed {
            // the current file becomes .1 and a fresh one takes this line: the
            // log holds two files, never more
            drop(fd);
            let mut older = path.as_os_str().to_os_string();
            older.push(".1");
            let older = std::path::PathBuf::from(older);
            if std::fs::rename(path, &older).is_err() {
                warn_once(path, WHY_IO, "it cannot be rotated");
                return;
            }
            // an archive above the limit keeps whole records within ``limit``:
            // both files stay within ``2 * limit``
            let archive = {
                use std::os::unix::fs::OpenOptionsExt as _;
                std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .mode(0o600)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                    .open(&older)
            };
            match archive {
                Ok(archive) => {
                    if size > limit {
                        cut_to_record(&archive, limit);
                    }
                }
                Err(_) => warn_once(path, WHY_IO, "the archive cannot be opened to cut it"),
            }
            let Ok(reopened) = open_private(path, true, true, true) else {
                warn_once(path, WHY_OPEN, "it cannot be opened, or it is a symbolic link");
                return;
            };
            fd = reopened;
            if !private_file(&fd) {
                warn_once(
                    path,
                    WHY_OPEN,
                    "it is not a regular file only its owner can read",
                );
                return;
            }
            warn_once(
                path,
                WHY_ROTATED,
                &format!("it reached its {} MiB limit and rotated", limit >> 20),
            );
            size = match fd.metadata() {
                Ok(m) => m.len(),
                Err(_) => {
                    warn_once(path, WHY_IO, "its size cannot be read");
                    return;
                }
            };
        }
        match fd.write(&framed) {
            Ok(n) if n == framed.len() => {}
            Ok(n) => {
                if n > 0 {
                    // no torn record for the next line to follow
                    let _ = fd.set_len(size);
                }
                warn_once(path, WHY_IO, "it cannot be written");
            }
            Err(_) => warn_once(path, WHY_IO, "it cannot be written"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Read as _;

    fn tmp_dir(name: &str) -> std::path::PathBuf {
        let base = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = base.join(format!("tf-reqlog-{name}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    fn mode_of(path: &std::path::Path) -> u32 {
        use std::os::unix::fs::MetadataExt as _;
        (std::fs::metadata(path).unwrap().mode() & 0o777) as u32
    }

    /// Upstream: `request_log.zig:353  test "request log replies: redaction removes image aliases as well as image_url"`.
    #[test]
    fn request_log_replies_redaction_removes_image_aliases_as_well_as_image_url() {
        let secret = "https://example.test/private.png";
        for kind in ["image_url", "image", "input_image"] {
            let part = json!({"type": kind, kind: {"url": secret}});
            let text = serde_json::to_string(&redact(&part)).unwrap();
            assert!(!text.contains(secret));
            assert!(text.contains("<redacted>"));
        }
    }

    /// Upstream: `request_log.zig:372  test "the request log is created owner-only and keeps image URLs and cache salts out"`.
    #[cfg(unix)]
    #[test]
    fn the_request_log_is_created_owner_only_and_keeps_image_urls_and_cache_salts_out() {
        let dir = tmp_dir("private");
        let path = dir.join("requests.jsonl");
        let body = json!({
            "messages": [
                {"type": "image_url", "image_url": {"url": "https://example.test/private.png"}},
                {"type": "file", "file": {"filename": "a.pdf", "file_data": "JVBERi1zZWNyZXQ="}}
            ],
            "cache_salt": "tenant-secret-salt"
        });
        append(&path, &body, FILE_LIMIT);
        assert_eq!(mode_of(&path), 0o600);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("<redacted>"));
        assert!(!text.contains("example.test"));
        assert!(!text.contains("tenant-secret-salt"));
        assert!(text.contains("cache_salt"));
        assert!(!text.contains("JVBERi1zZWNyZXQ="));
        assert!(text.contains("a.pdf"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log.zig:398  test "appends from several threads keep every line whole"`.
    #[cfg(unix)]
    #[test]
    fn appends_from_several_threads_keep_every_line_whole() {
        let dir = tmp_dir("threads");
        let path = dir.join("log.jsonl");
        let threads = 8;
        let lines = 200;
        let head = "{\"line\":\"";
        let mut workers = Vec::new();
        for k in 0..threads {
            let p = path.clone();
            workers.push(std::thread::spawn(move || {
                let text: String = std::iter::repeat_n((b'a' + k as u8) as char, 300).collect();
                for _ in 0..lines {
                    let o = json!({"line": text});
                    append(&p, &o, FILE_LIMIT);
                }
            }));
        }
        for w in workers {
            w.join().unwrap();
        }
        let mut got = String::new();
        std::fs::File::open(&path)
            .unwrap()
            .read_to_string(&mut got)
            .unwrap();
        let mut counts = [0usize; 8];
        for line in got.lines() {
            if line.is_empty() {
                continue;
            }
            assert_eq!(line.len(), head.len() + 300 + 2);
            let k = (line.as_bytes()[head.len()] - b'a') as usize;
            assert!(k < threads);
            for &c in &line.as_bytes()[head.len()..][..300] {
                assert_eq!(c, b'a' + k as u8);
            }
            counts[k] += 1;
        }
        for n in counts {
            assert_eq!(n, lines);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log.zig:432  test "a log others can read, or a symbolic link, gets no requests; the owner's own file still does"`.
    #[cfg(unix)]
    #[test]
    fn a_log_others_can_read_or_a_symbolic_link_gets_no_requests_the_owners_own_file_still_does() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tmp_dir("modes");
        let body = json!({"model": "m"});
        // a name another user created first, readable by others: nothing is appended to it
        let taken = dir.join("taken.jsonl");
        std::fs::write(&taken, "").unwrap();
        std::fs::set_permissions(&taken, std::fs::Permissions::from_mode(0o644)).unwrap();
        append(&taken, &body, FILE_LIMIT);
        assert_eq!(std::fs::read_to_string(&taken).unwrap().len(), 0);
        // a symbolic link to another file: the target is never written
        let target = dir.join("target");
        std::fs::write(&target, "").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600)).unwrap();
        let link = dir.join("link.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        append(&link, &body, FILE_LIMIT);
        assert_eq!(std::fs::read_to_string(&target).unwrap().len(), 0);
        // the owner's own 0600 file keeps its lines
        append(&target, &body, FILE_LIMIT);
        assert!(!std::fs::read_to_string(&target).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
    #[cfg(unix)]
    fn only(path: &std::path::Path) -> Value {
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let line = lines.next().expect("one record");
        assert!(lines.next().is_none(), "extra record");
        serde_json::from_str(line).unwrap()
    }

    #[cfg(unix)]
    fn records(path: &std::path::Path) -> Vec<Value> {
        let text = std::fs::read_to_string(path).unwrap();
        text.lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// Upstream: `request_log_replies_test.zig:118` / `149` / `181` (the appendReply record shapes).
    #[cfg(unix)]
    #[test]
    fn request_log_replies_whole_streamed_completion_and_refused_shapes() {
        let dir = tmp_dir("shapes");
        let path = dir.join("whole.jsonl");
        append_reply(
            &path,
            &Reply {
                id: "chatcmpl-abc",
                status: 200,
                stream: false,
                finish_reason: Some("stop"),
                text: "hello",
                reasoning: Some("because"),
                prompt_tokens: Some(7),
                cached_tokens: Some(2),
                completion_tokens: Some(3),
                queue_ms: Some(1.2),
                ttft_ms: Some(3.4),
                decode_tps: Some(56.7),
                truncated: false,
                error_message: None,
            },
            FILE_LIMIT,
        );
        let r = only(&path);
        assert_eq!(r["type"], "reply");
        assert_eq!(r["id"], "chatcmpl-abc");
        assert_eq!(r["status"], 200);
        assert_eq!(r["stream"], false);
        assert_eq!(r["finish_reason"], "stop");
        assert_eq!(r["text"], "hello");
        assert_eq!(r["reasoning"], "because");
        assert_eq!(r["usage"]["prompt_tokens"], 7);
        assert_eq!(r["usage"]["cached_tokens"], 2);
        assert_eq!(r["usage"]["completion_tokens"], 3);
        assert!((r["timings"]["queue_ms"].as_f64().unwrap() - 1.2).abs() < 0.001);
        assert!((r["timings"]["ttft_ms"].as_f64().unwrap() - 3.4).abs() < 0.001);
        assert!((r["timings"]["decode_tps"].as_f64().unwrap() - 56.7).abs() < 0.001);
        assert_eq!(r["truncated"], false);
        let refused = dir.join("refused.jsonl");
        append_reply(
            &refused,
            &Reply {
                id: "chatcmpl-abc",
                status: 400,
                stream: false,
                error_message: Some("model does not exist"),
                ..Reply::default()
            },
            FILE_LIMIT,
        );
        let r = only(&refused);
        assert_eq!(r["status"], 400);
        assert_eq!(r["error"], "model does not exist");
        assert!(r.get("text").is_none() && r.get("usage").is_none() && r.get("timings").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:268` / `296` / `308` (appendRequest).
    #[cfg(unix)]
    #[test]
    fn request_log_replies_the_request_line_keeps_its_id_and_background_is_skipped() {
        let dir = tmp_dir("requestline");
        let path = dir.join("requests.jsonl");
        let body = json!({
            "messages": [
                {"type": "image_url", "image_url": {"url": "https://example.test/private.png"}},
                {"type": "file", "file": {"filename": "a.pdf", "file_data": "JVBERi1zZWNyZXQ="}}
            ],
            "cache_salt": "tenant-secret-salt"
        });
        append_request(&path, Some("chatcmpl-abc"), &body, FILE_LIMIT);
        let r = only(&path);
        assert_eq!(r["type"], "request");
        assert_eq!(r["id"], "chatcmpl-abc");
        let text = serde_json::to_string(&r["body"]).unwrap();
        assert!(text.contains("<redacted>"));
        assert!(!text.contains("example.test"));
        assert!(!text.contains("tenant-secret-salt"));
        assert!(text.contains("cache_salt"));
        assert!(!text.contains("JVBERi1zZWNyZXQ="));
        assert!(text.contains("a.pdf"));
        let bg_path = dir.join("background.jsonl");
        append_request(
            &bg_path,
            Some("chatcmpl-abc"),
            &json!({"priority": "background", "messages": []}),
            FILE_LIMIT,
        );
        assert!(!bg_path.exists());
        assert!(is_background(&json!({"priority": "background"})));
        assert!(!is_background(&json!({"priority": "normal"})));
        assert!(!is_background(&json!({"priority": 1})));
        assert!(!is_background(&json!({"model": "m"})));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:318` / `350` / `379` (record bound, rotation, oversized archive cut).
    #[cfg(unix)]
    #[test]
    fn request_log_replies_record_limit_rotation_and_archive_cut() {
        let dir = tmp_dir("rotate");
        let path = dir.join("record_limit.jsonl");
        let body = json!({"model": "m"});
        let huge = json!({"text": "r".repeat(RECORD_LIMIT + 1024)});
        append_request(&path, Some("chatcmpl-before"), &body, FILE_LIMIT);
        append_request(&path, Some("chatcmpl-huge"), &huge, FILE_LIMIT);
        append_request(&path, Some("chatcmpl-after"), &body, FILE_LIMIT);
        let got = records(&path);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0]["id"], "chatcmpl-before");
        assert_eq!(got[1]["id"], "chatcmpl-after");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.ends_with('\n'));
        assert!(!text.contains("chatcmpl-huge"));
        let fresh = dir.join("refused_first.jsonl");
        append_request(&fresh, Some("chatcmpl-huge"), &huge, FILE_LIMIT);
        assert!(!fresh.exists());

        let rotation = dir.join("rotation.jsonl");
        let older = dir.join("rotation.jsonl.1");
        let limit = 256u64;
        for n in 0..12 {
            append(
                &rotation,
                &json!({"n": n, "pad": "pad-pad-pad-pad"}),
                limit,
            );
        }
        let current = records(&rotation);
        let previous = records(&older);
        assert!(!current.is_empty() && !previous.is_empty());
        assert_eq!(current[current.len() - 1]["n"], 11);
        assert_eq!(previous[0]["n"], 0);
        assert!(std::fs::metadata(&rotation).unwrap().len() <= limit);
        assert!(std::fs::metadata(&older).unwrap().len() <= limit);

        let oversized = dir.join("oversized.jsonl");
        let oversized_old = dir.join("oversized.jsonl.1");
        for _ in 0..40 {
            append_request(&oversized, Some("chatcmpl-abc"), &body, 1024);
        }
        append_request(&oversized, Some("chatcmpl-newest"), &body, 256);
        let current = records(&oversized);
        assert_eq!(current.len(), 1);
        assert_eq!(current[0]["id"], "chatcmpl-newest");
        assert!(std::fs::metadata(&oversized_old).unwrap().len() <= 256);
        let archived_text = std::fs::read_to_string(&oversized_old).unwrap();
        assert!(archived_text.ends_with('\n'));
        let archived = records(&oversized_old);
        assert!(!archived.is_empty());
        for r in &archived {
            assert_eq!(r["type"], "request");
            assert_eq!(r["id"], "chatcmpl-abc");
        }
        let archived_size = std::fs::metadata(&oversized_old).unwrap().len();
        let first_line = archived_text.find('\n').unwrap() as u64 + 1;
        assert_eq!(archived_size % first_line, 0);
        assert!(archived_size + first_line > 256);
        assert_eq!(archived_size / first_line, archived.len() as u64);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:471` / `491` / `547` (error bounds, UTF-8 cut, lock file permissions).
    #[cfg(unix)]
    #[test]
    fn request_log_replies_error_limits_utf8_cut_and_lock_permissions() {
        let dir = tmp_dir("bounds");
        let msg = "e".repeat(4 * ERROR_LIMIT);
        let refused = dir.join("refused_error.jsonl");
        append_reply(
            &refused,
            &Reply {
                id: "chatcmpl-abc",
                status: 400,
                error_message: Some(&msg),
                ..Reply::default()
            },
            FILE_LIMIT,
        );
        let r = only(&refused);
        assert_eq!(r["error"].as_str().unwrap().len(), ERROR_LIMIT);
        let errored = dir.join("error.jsonl");
        append_reply(
            &errored,
            &Reply {
                id: "chatcmpl-def",
                status: 200,
                error_message: Some(&msg),
                ..Reply::default()
            },
            FILE_LIMIT,
        );
        assert_eq!(only(&errored)["error"].as_str().unwrap().len(), ERROR_LIMIT);
        // utf-8 boundary at error_limit: 'a' + "é" repeats + 'b'
        let units = (ERROR_LIMIT - 1) / 2;
        let msg = format!("a{}b", "\u{00e9}".repeat(units));
        let utf8 = dir.join("refused_utf8.jsonl");
        append_reply(
            &utf8,
            &Reply {
                id: "chatcmpl-abc",
                status: 400,
                error_message: Some(&msg),
                ..Reply::default()
            },
            FILE_LIMIT,
        );
        let got = only(&utf8)["error"].as_str().unwrap().to_string();
        assert!(std::str::from_utf8(got.as_bytes()).is_ok());
        assert!(got.len() <= ERROR_LIMIT);

        // lock file others can read gets no records
        use std::os::unix::fs::PermissionsExt as _;
        let lock_path = dir.join("lock.jsonl");
        let lock_file = dir.join("lock.jsonl.lock");
        std::fs::write(&lock_file, "").unwrap();
        std::fs::set_permissions(&lock_file, std::fs::Permissions::from_mode(0o644)).unwrap();
        append_request(&lock_path, Some("chatcmpl-abc"), &json!({"model": "m"}), FILE_LIMIT);
        assert!(!lock_path.exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
