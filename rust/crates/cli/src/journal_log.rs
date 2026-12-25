//! `tensorfold log`: reads the journal's or request log's kept files oldest
//! first; never writes, locks or truncates.
//!
//! Port of `zig/src/cli/journal_log.zig` (447 lines).

use crate::journal_show as show;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;

pub const USAGE: &str = "\
usage: tensorfold log [list] [PATH] [--last N] [--route chat|completions] [--model M] [--json]
       tensorfold log show ID [PATH] [--json]
       tensorfold log follow [PATH] [--json]
PATH defaults to $TENSORFOLD_REQUEST_JOURNAL, or $TENSORFOLD_REQUEST_LOG when that is unset.
PATH.3, PATH.2, PATH.1 and PATH are read, oldest first, whatever the file's shape.
";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    List,
    Show,
    Follow,
}

/// Upstream: `journal_log.zig:15  pub const Options`.
#[derive(Clone, Debug)]
pub struct Options {
    pub command: Command,
    pub id: Option<String>,
    pub path: Option<String>,
    pub last: Option<usize>,
    pub route: Option<String>,
    pub model: Option<String>,
    pub json: bool,
    /// Tests only: how often `follow` looks for new records, and after how many
    /// finished lines it returns.
    pub poll_ms: u64,
    pub follow_limit: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            command: Command::List,
            id: None,
            path: None,
            last: None,
            route: None,
            model: None,
            json: false,
            poll_ms: 250,
            follow_limit: None,
        }
    }
}

pub type EnvMap = HashMap<String, String>;

/// The arguments after `log`; None on anything it doesn't take.
///
/// Upstream: `journal_log.zig:32  pub fn parse`.
pub fn parse(args: &[&str]) -> Option<Options> {
    let mut o = Options::default();
    let mut i = 0usize;
    if let Some(&first) = args.first() {
        if let Some(c) = match first {
            "list" => Some(Command::List),
            "show" => Some(Command::Show),
            "follow" => Some(Command::Follow),
            _ => None,
        } {
            o.command = c;
            i = 1;
        }
    }
    if o.command == Command::Show {
        if i >= args.len() || args[i].starts_with("--") {
            return None;
        }
        o.id = Some(args[i].to_string());
        i += 1;
    }
    while i < args.len() {
        let arg = args[i];
        if arg == "--json" {
            o.json = true;
            i += 1;
            continue;
        }
        if matches!(arg, "--last" | "--route" | "--model") {
            if o.command != Command::List || i + 1 >= args.len() {
                return None;
            }
            i += 1;
            match arg {
                "--last" => o.last = Some(args[i].parse::<usize>().ok()?),
                "--route" => o.route = Some(args[i].to_string()),
                _ => o.model = Some(args[i].to_string()),
            }
            i += 1;
            continue;
        }
        if arg.starts_with("--") || o.path.is_some() {
            return None;
        }
        o.path = Some(arg.to_string());
        i += 1;
    }
    Some(o)
}

/// One request: its records as journaled, in the order the journal first named it.
///
/// Upstream: `journal_log.zig:74  pub const Entry`.
#[derive(Clone, Debug)]
pub struct Entry {
    pub id: String,
    pub start: Option<Value>,
    pub prepared: Option<Value>,
    pub finish: Option<Value>,
    pub quarantined: bool,
    pub bare_body: bool,
}

impl Entry {
    /// Upstream: `journal_log.zig:82  pub fn body`.
    #[must_use]
    pub fn body(&self) -> Option<&Value> {
        let s = self.start.as_ref()?;
        if self.bare_body {
            Some(s)
        } else {
            s.get("body")
        }
    }

    /// Upstream: `journal_log.zig:87  pub fn startedAt`.
    #[must_use]
    pub fn started_at(&self) -> Option<i64> {
        if self.bare_body {
            return None;
        }
        self.start.as_ref().and_then(|s| int(s, "at"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Record {
    Bare,
    Journal,
    Request,
    Reply,
}

fn record_of(v: &Value) -> Record {
    let Some(fields) = v.as_object() else { return Record::Bare };
    // A chat or completion body can carry arbitrary client fields alongside its input.
    if fields.contains_key("messages") || fields.contains_key("prompt") {
        return Record::Bare;
    }
    if fields.get("version").is_some_and(Value::is_i64)
        && fields.get("at").is_some_and(Value::is_i64)
        && str(v, "kind").is_some()
    {
        return Record::Journal;
    }
    let Some(tag) = str(v, "type") else { return Record::Bare };
    let Some(id) = fields.get("id") else { return Record::Bare };
    if tag == "reply" {
        return if id.is_string() && is_reply(v) {
            Record::Reply
        } else {
            Record::Bare
        };
    }
    // Keep unknown tags that use the same envelope as a request.
    if (id.is_string() || id.is_null()) && fields.contains_key("body") {
        Record::Request
    } else {
        Record::Bare
    }
}

fn is_reply(v: &Value) -> bool {
    let Some(fields) = v.as_object() else { return false };
    let Some(status) = fields.get("status").and_then(Value::as_i64) else {
        return false;
    };
    if status >= 400 {
        return str(v, "error").is_some();
    }
    let Some(reason) = fields.get("finish_reason") else {
        return false;
    };
    (reason.is_string() || reason.is_null())
        && fields.get("stream").is_some_and(Value::is_boolean)
        && str(v, "text").is_some()
        && fields.get("usage").is_some_and(Value::is_object)
        && fields.get("timings").is_some_and(Value::is_object)
        && fields.get("truncated").is_some_and(Value::is_boolean)
}

/// Every request the kept files name, oldest first; a torn last line is left
/// for the next read.
///
/// Upstream: `journal_log.zig:114  pub const Log`.
#[derive(Default)]
pub struct Log {
    pub entries: Vec<Entry>,
    pub index: HashMap<String, usize>,
    pub skipped: usize,
    /// The number of request-log lines that have been assigned an id by the reader.
    pub numbered: usize,
}

impl Log {
    /// One complete line as (request index, was its finish); an unreadable
    /// record is passed over and counted.
    ///
    /// Upstream: `journal_log.zig:123  pub fn add`.
    pub fn add(&mut self, text: &str) -> Option<(usize, bool)> {
        if text.trim_matches(|c| c == ' ' || c == '\r').is_empty() {
            return None;
        }
        let Ok(v) = serde_json::from_str::<Value>(text) else {
            self.skipped += 1;
            return None;
        };
        if !v.is_object() {
            self.skipped += 1;
            return None;
        }
        let record = record_of(&v);
        let id = match record {
            Record::Bare => self.numbered_id(),
            Record::Journal => str(&v, "id")?.to_string(),
            Record::Request => match str(&v, "id") {
                Some(id) => id.to_string(),
                None => self.numbered_id(),
            },
            Record::Reply => str(&v, "id")?.to_string(),
        };
        let at = match self.index.get(&id) {
            Some(&at) => at,
            None => {
                self.entries.push(Entry {
                    id: id.clone(),
                    start: None,
                    prepared: None,
                    finish: None,
                    quarantined: false,
                    bare_body: false,
                });
                let at = self.entries.len() - 1;
                self.index.insert(id, at);
                at
            }
        };
        let e = &mut self.entries[at];
        match record {
            Record::Bare => {
                e.start = Some(v);
                e.bare_body = true;
                return Some((at, true));
            }
            Record::Request => e.start = Some(v),
            Record::Reply => {
                e.finish = Some(Value::Object(lifted_finish(&v)));
                return Some((at, true));
            }
            Record::Journal => {
                let kind = str(&v, "kind")?;
                if kind == "finish" {
                    e.finish = Some(v);
                    return Some((at, true));
                }
                if kind == "prepared" {
                    e.prepared = Some(v);
                } else if kind == "quarantine" {
                    e.quarantined = true;
                } else {
                    e.start = Some(v);
                }
            }
        }
        Some((at, false))
    }

    /// Number request-log lines without a server id in the order they are read.
    fn numbered_id(&mut self) -> String {
        self.numbered += 1;
        self.numbered.to_string()
    }

    /// The complete lines of `bytes`; returns how many bytes they span (the
    /// rest is a line still being written).
    ///
    /// Upstream: `journal_log.zig:168  pub fn feed`.
    pub fn feed(&mut self, bytes: &[u8], mut done: Option<&mut Vec<usize>>) -> usize {
        let mut used = 0usize;
        while let Some(rel) = bytes[used..].iter().position(|&b| b == b'\n') {
            let nl = used + rel;
            let line = String::from_utf8_lossy(&bytes[used..nl]);
            if let Some((at, finished)) = self.add(&line) {
                if finished {
                    if let Some(found) = done.as_deref_mut() {
                        found.push(at);
                    }
                }
            }
            used = nl + 1;
        }
        used
    }
}

/// The path to read: the argument, else $TENSORFOLD_REQUEST_JOURNAL, else
/// $TENSORFOLD_REQUEST_LOG.
///
/// Upstream: `journal_log.zig:183  pub fn journalPath`.
#[must_use]
pub fn journal_path(o: &Options, env: Option<&EnvMap>) -> Option<String> {
    if let Some(p) = &o.path {
        return Some(p.clone());
    }
    let m = env?;
    if let Some(v) = m.get("TENSORFOLD_REQUEST_JOURNAL") {
        if !v.is_empty() {
            return Some(v.clone());
        }
    }
    let r = m.get("TENSORFOLD_REQUEST_LOG")?;
    if r.is_empty() {
        None
    } else {
        Some(r.clone())
    }
}

/// Whether the chosen `PATH` came from `$TENSORFOLD_REQUEST_LOG`, whose writer
/// keeps two files, not four.
fn from_request_log(o: &Options, env: Option<&EnvMap>) -> bool {
    if o.path.is_some() {
        return false;
    }
    let Some(m) = env else { return false };
    if let Some(v) = m.get("TENSORFOLD_REQUEST_JOURNAL") {
        if !v.is_empty() {
            return false;
        }
    }
    m.get("TENSORFOLD_REQUEST_LOG").is_some_and(|r| !r.is_empty())
}

const SUFFIXES: [&str; 4] = [".3", ".2", ".1", ""];

/// Reads PATH.3 to PATH into `l`; returns how many of the four files exist.
///
/// Upstream: `journal_log.zig:203  pub fn load`.
///
/// # Errors
/// Any I/O error other than a missing file.
pub fn load(path: &str, l: &mut Log) -> std::io::Result<usize> {
    let mut found = 0usize;
    for suffix in SUFFIXES {
        let name = format!("{path}{suffix}");
        let bytes = match std::fs::read(&name) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        found += 1;
        let _ = l.feed(&bytes, None);
    }
    Ok(found)
}

/// Upstream: `journal_log.zig:218  pub fn run`.
///
/// # Errors
/// Journal reads and output writes.
pub fn run(
    out: &mut dyn Write,
    err: &mut dyn Write,
    env: Option<&EnvMap>,
    args: &[&str],
) -> std::io::Result<u8> {
    let Some(o) = parse(args) else {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    };
    run_with(out, err, env, &o)
}

/// Upstream: `journal_log.zig:226  pub fn runWith`.
///
/// # Errors
/// Journal reads and output writes.
pub fn run_with(
    out: &mut dyn Write,
    err: &mut dyn Write,
    env: Option<&EnvMap>,
    o: &Options,
) -> std::io::Result<u8> {
    let Some(path) = journal_path(o, env) else {
        err.write_all(
            b"tensorfold log: name the journal (tensorfold log list PATH) or set TENSORFOLD_REQUEST_JOURNAL\n",
        )?;
        return Ok(2);
    };
    let mut l = Log::default();
    if load(&path, &mut l)? == 0 && o.command != Command::Follow {
        if from_request_log(o, env) {
            writeln!(
                err,
                "tensorfold log: no journal at {path} (nor {path}.1)"
            )?;
        } else {
            writeln!(
                err,
                "tensorfold log: no journal at {path} (nor {path}.1 to {path}.3)"
            )?;
        }
        return Ok(1);
    }
    match o.command {
        Command::List => list(&l, out, o)?,
        Command::Show => {
            let id = o.id.as_deref().unwrap_or("");
            let Some(&at) = l.index.get(id) else {
                writeln!(err, "tensorfold log: no request {id} in {path}")?;
                return Ok(1);
            };
            let e = &l.entries[at];
            if o.json {
                write_json(out, e)?;
            } else {
                show::entry(out, e)?;
            }
        }
        Command::Follow => follow(&path, &mut l, out, o)?,
    }
    if l.skipped > 0 {
        writeln!(
            err,
            "tensorfold log: {} unreadable record(s) passed over",
            l.skipped
        )?;
    }
    Ok(0)
}

fn list(l: &Log, out: &mut dyn Write, o: &Options) -> std::io::Result<()> {
    let mut picked: Vec<&Entry> = Vec::new();
    for e in &l.entries {
        if e.start.is_none() && e.finish.is_none() && !e.quarantined {
            continue; // a clear or stop record
        }
        if let Some(r) = &o.route {
            if route_of(e) != r && path_of(e) != r {
                continue;
            }
        }
        if let Some(m) = &o.model {
            if model_of(e) != m {
                continue;
            }
        }
        picked.push(e);
    }
    let from = match o.last {
        Some(n) => picked.len().saturating_sub(n),
        None => 0,
    };
    for e in &picked[from..] {
        if o.json {
            write_json(out, e)?;
        } else {
            line(out, e)?;
        }
    }
    Ok(())
}

/// The list line: start time (UTC), reply id, route, model, status and
/// outcome, tokens, first token and decode rate.
///
/// Upstream: `journal_log.zig:246  pub fn line`.
pub fn line(out: &mut dyn Write, e: &Entry) -> std::io::Result<()> {
    let at = if e.start.is_some() {
        e.started_at()
    } else {
        e.finish.as_ref().and_then(|f| int(f, "at"))
    };
    stamp(out, at)?;
    write!(out, "  {}  {}  {}  ", e.id, route_of(e), model_of(e))?;
    if let Some(f) = &e.finish {
        write!(
            out,
            "{} {}",
            int(f, "status").unwrap_or(0),
            str(f, "outcome").unwrap_or("finished")
        )?;
    } else if e.quarantined {
        out.write_all(b"quarantined (in flight at a crash)")?;
    } else {
        out.write_all(b"in flight")?;
    }
    if e.quarantined && e.finish.is_some() {
        out.write_all(b" (quarantined)")?;
    }
    let prompt = e
        .finish
        .as_ref()
        .and_then(|f| int(f, "prompt_tokens"))
        .or_else(|| e.prepared.as_ref().and_then(|p| int(p, "prompt_tokens")));
    out.write_all(b"  prompt ")?;
    opt_int(out, prompt)?;
    out.write_all(b"  out ")?;
    opt_int(out, e.finish.as_ref().and_then(|f| int(f, "completion_tokens")))?;
    out.write_all(b"  ttft ")?;
    if let Some(v) = e.finish.as_ref().and_then(|f| num(f, "ttft_ms")) {
        write!(out, "{v:.1} ms")?;
    } else {
        out.write_all(b"-")?;
    }
    out.write_all(b"  ")?;
    if let Some(v) = e.finish.as_ref().and_then(|f| num(f, "decode_tps")) {
        write!(out, "{v:.1} tok/s")?;
    } else {
        out.write_all(b"- tok/s")?;
    }
    out.write_all(b"\n")
}

/// `--json`: the request's records as journaled, one object a line.
///
/// Upstream: `journal_log.zig:267  pub fn writeJson`.
pub fn write_json(out: &mut dyn Write, e: &Entry) -> std::io::Result<()> {
    let mut map = serde_json::Map::new();
    map.insert("id".into(), Value::String(e.id.clone()));
    map.insert("quarantined".into(), Value::Bool(e.quarantined));
    map.insert("start".into(), e.start.clone().unwrap_or(Value::Null));
    map.insert("prepared".into(), e.prepared.clone().unwrap_or(Value::Null));
    map.insert("finish".into(), e.finish.clone().unwrap_or(Value::Null));
    serde_json::to_writer(&mut *out, &Value::Object(map)).map_err(std::io::Error::other)?;
    out.write_all(b"\n")
}

/// Prints each newly finished request's list line, following PATH across
/// rotations until stopped.
fn follow(path: &str, l: &mut Log, out: &mut dyn Write, o: &Options) -> std::io::Result<()> {
    let mut file: Option<File> = None;
    let mut offset: u64 = 0;
    let mut pending: Vec<u8> = Vec::new();
    let mut printed: usize = 0;
    // the records already kept were read by `load`: follow starts at the current file's end
    if let Ok(f) = File::open(path) {
        let size = f.metadata()?.len();
        let bytes = read_from(&f, 0, size)?;
        offset = last_newline(&bytes) as u64; // a line still being written is read once whole
        file = Some(f);
    }
    loop {
        out.flush()?;
        if let Some(n) = o.follow_limit {
            if printed >= n {
                return Ok(());
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(o.poll_ms));
        if file.is_none() {
            match File::open(path) {
                Ok(f) => {
                    file = Some(f);
                    offset = 0;
                }
                Err(_) => continue,
            }
        }
        let f = file.as_ref().expect("opened above");
        let size = f.metadata()?.len();
        if size > offset {
            pending.extend_from_slice(&read_from(f, offset, size)?);
            offset = size;
            printed += drain(l, &mut pending, out, o)?;
        }
        // rotation: PATH is a new file once the server renamed this one to PATH.1;
        // this one is read to its end first
        let Ok(now) = std::fs::metadata(path) else { continue };
        if file_id(&now) != file_id(&f.metadata()?) {
            file = None;
        }
    }
}

#[cfg(unix)]
fn file_id(m: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    m.ino()
}

#[cfg(not(unix))]
fn file_id(m: &std::fs::Metadata) -> u64 {
    let _ = m;
    0
}

fn drain(
    l: &mut Log,
    pending: &mut Vec<u8>,
    out: &mut dyn Write,
    o: &Options,
) -> std::io::Result<usize> {
    let mut finished: Vec<usize> = Vec::new();
    let used = l.feed(pending, Some(&mut finished));
    pending.drain(..used);
    for &i in &finished {
        if o.json {
            write_json(out, &l.entries[i])?;
        } else {
            line(out, &l.entries[i])?;
        }
    }
    Ok(finished.len())
}

fn read_from(f: &File, from: u64, to: u64) -> std::io::Result<Vec<u8>> {
    if to <= from {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; (to - from) as usize];
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let n = f.read_at(&mut buf, from)?;
        buf.truncate(n);
    }
    #[cfg(not(unix))]
    {
        let mut f = f.try_clone()?;
        f.seek(SeekFrom::Start(from))?;
        let n = f.read(&mut buf)?;
        buf.truncate(n);
    }
    Ok(buf)
}

fn last_newline(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1)
}

/// Upstream: `journal_log.zig:345  pub fn stamp`.
pub fn stamp(out: &mut dyn Write, at: Option<i64>) -> std::io::Result<()> {
    let Some(at) = at else {
        return out.write_all(b"-------------------");
    };
    let secs = at.max(0) as u64;
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    write!(
        out,
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to a proleptic Gregorian (year, month, day).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + i64::from(m <= 2);
    (y, m as u32, d as u32)
}

/// Upstream: `journal_log.zig:357  pub fn pathOf`.
#[must_use]
pub fn path_of(e: &Entry) -> &str {
    let Some(s) = e.start.as_ref() else { return "-" };
    if !e.bare_body {
        if let Some(p) = str(s, "path") {
            return p;
        }
    }
    let Some(body) = e.body() else { return "-" };
    if !body.is_object() {
        return "-";
    }
    // the request log keeps no path, so the body's shape names the route:
    // a prompt list is a completion
    if body.get("messages").is_some() {
        return "chat";
    }
    if body.get("prompt").is_some() {
        return "completions";
    }
    "-"
}

/// Upstream: `journal_log.zig:374  pub fn routeOf`.
#[must_use]
pub fn route_of(e: &Entry) -> &str {
    let p = path_of(e);
    match p {
        "/v1/chat/completions" => "chat",
        "/v1/completions" => "completions",
        _ => p,
    }
}

/// Upstream: `journal_log.zig:381  pub fn modelOf`.
#[must_use]
pub fn model_of(e: &Entry) -> &str {
    let Some(s) = e.start.as_ref() else { return "-" };
    let body = e.body().unwrap_or(s);
    if body.is_object() {
        str(body, "model").unwrap_or("-")
    } else {
        "-"
    }
}

/// Upstream: `journal_log.zig:388  pub fn optInt`.
///
/// # Errors
/// The writer's error.
pub fn opt_int(out: &mut dyn Write, v: Option<i64>) -> std::io::Result<()> {
    if let Some(n) = v {
        write!(out, "{n}")
    } else {
        out.write_all(b"-")
    }
}

/// Upstream: `journal_log.zig:393  pub fn str`.
#[must_use]
pub fn str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.as_object()?.get(key)?.as_str()
}

/// Upstream: `journal_log.zig:399  pub fn int`.
#[must_use]
pub fn int(v: &Value, key: &str) -> Option<i64> {
    let f = v.as_object()?.get(key)?;
    f.as_i64().or_else(|| f.as_f64().map(|x| x as i64))
}

/// Upstream: `journal_log.zig:408  pub fn num`.
#[must_use]
pub fn num(v: &Value, key: &str) -> Option<f64> {
    v.as_object()?.get(key)?.as_f64()
}

/// The measures `line` and `show` read, which a request-log reply record nests
/// under `usage` and `timings`.
const LIFTED: [&str; 6] = [
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "queue_ms",
    "ttft_ms",
    "decode_tps",
];

/// A reply record with its nested measures put beside the rest of its
/// fields, so one reader prints both sources.
fn lifted_finish(v: &Value) -> serde_json::Map<String, Value> {
    let mut fields = v.as_object().cloned().unwrap_or_default();
    for group in ["usage", "timings"] {
        let Some(nested) = fields.get(group).and_then(Value::as_object).cloned() else {
            continue;
        };
        for k in LIFTED {
            if !fields.contains_key(k) {
                if let Some(x) = nested.get(k) {
                    fields.insert(k.to_string(), x.clone());
                }
            }
        }
    }
    fields
}

/// The process environment's two log variables, for `run`'s production caller.
#[must_use]
pub fn process_env() -> EnvMap {
    let mut map = EnvMap::new();
    for name in ["TENSORFOLD_REQUEST_JOURNAL", "TENSORFOLD_REQUEST_LOG"] {
        if let Ok(v) = std::env::var(name) {
            map.insert(name.to_string(), v);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const AB64: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const CD64: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const EF64: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-journal-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn b64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
            out.push(TABLE[(b[0] >> 2) as usize] as char);
            out.push(TABLE[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(b[2] & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    const WHOLE_REPLY: &str = "{\"id\":\"chatcmpl-a\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"Paris.\",\"reasoning_content\":\"The capital.\"},\"finish_reason\":\"stop\"}]}";
    const STREAM_REPLY: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Look \"}}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"It is \"}}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"get\",\"arguments\":\"{\\\"q\\\"\"}}]}}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"sunny.\",\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n\
data: [DONE]\n\n";

    fn start(id: &str, at: i64, body: &str) -> String {
        format!(
            "{{\"version\":1,\"kind\":\"start\",\"id\":\"{id}\",\"at\":{at},\"path\":\"/v1/chat/completions\",\"fingerprint\":\"{AB64}\",\"seed\":null,\"body\":{body}}}\n"
        )
    }

    fn finish(
        id: &str,
        at: i64,
        stream: bool,
        reply: Option<&str>,
        bytes: usize,
        done: &str,
    ) -> String {
        let kept = match reply {
            Some(r) => format!(",\"reply_base64\":\"{}\"", b64(r.as_bytes())),
            None => String::new(),
        };
        format!(
            "{{\"version\":1,\"kind\":\"finish\",\"id\":\"{id}\",\"at\":{at},\"status\":200,\"stream\":{stream},\"outcome\":\"completed\",\"reply_bytes\":{bytes},\"reply_sha256\":\"{CD64}\",\"token_sha256\":\"{EF64}\",{done}{kept}}}\n"
        )
    }

    const TIMINGS: &str = "\"queue_ms\":1.5,\"ttft_ms\":35.2,\"decode_tps\":41,\"prompt_tokens\":12,\"cached_tokens\":4,\"completion_tokens\":7";
    const ASK: &str = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Capital of France?\"}],\"stream\":false}";
    const ASK_STREAM: &str = "{\"model\":\"m2\",\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Weather?\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"<redacted>\"}}]}],\"stream\":true}";

    /// PATH.1: a reply and a crash's open start; PATH: its quarantine, a stream,
    /// in flight, too large, a torn line.
    fn fixture(dir: &TempDir) -> String {
        let path = dir.path().join("requests.jsonl");
        let older = format!(
            "{}{}{}{}",
            start("chatcmpl-a", 1_795_136_000, ASK),
            "{\"version\":1,\"kind\":\"prepared\",\"id\":\"chatcmpl-a\",\"at\":1795136000,\"seed\":5,\"prompt_tokens\":12}\n",
            finish(
                "chatcmpl-a",
                1_795_136_001,
                false,
                Some(WHOLE_REPLY),
                WHOLE_REPLY.len(),
                TIMINGS
            ),
            start("chatcmpl-q", 1_795_136_005, ASK),
        );
        let newer = format!(
            "{}{}{}{}{}{}{}{}",
            "{\"version\":1,\"kind\":\"quarantine\",\"id\":\"chatcmpl-q\",\"at\":1795136009,\"fingerprint\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}\n",
            "{\"version\":1,\"kind\":\"stop\",\"at\":1795136009}\n",
            start("chatcmpl-b", 1_795_136_010, ASK_STREAM),
            finish(
                "chatcmpl-b",
                1_795_136_011,
                true,
                Some(STREAM_REPLY),
                STREAM_REPLY.len(),
                TIMINGS
            ),
            start("chatcmpl-c", 1_795_136_020, ASK),
            start("chatcmpl-d", 1_795_136_030, ASK),
            finish(
                "chatcmpl-d",
                1_795_136_031,
                false,
                None,
                9_000_000,
                "\"queue_ms\":0,\"ttft_ms\":null,\"decode_tps\":0,\"prompt_tokens\":12,\"cached_tokens\":0,\"completion_tokens\":2048"
            ),
            "{\"version\":1,\"kind\":\"start\",\"id\":\"chatcmpl-torn\",\"at\":179",
        );
        std::fs::write(format!("{}.1", path.display()), older).unwrap();
        std::fs::write(&path, newer).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn run_log(o: &Options, env: Option<&EnvMap>) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&mut out, &mut err, env, o).unwrap();
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    /// Upstream: `journal_log_test.zig:96  test "log: arguments name the command, the request and the filters, and refuse what they don't take"`.
    #[test]
    fn log_arguments_name_the_command_the_request_and_the_filters_and_refuse_what_they_dont_take() {
        let l = parse(&[]).unwrap();
        assert!(l.command == Command::List && l.path.is_none() && !l.json);
        let s = parse(&["show", "chatcmpl-a", "j.jsonl", "--json"]).unwrap();
        assert!(s.command == Command::Show && s.json);
        assert_eq!(s.id.as_deref(), Some("chatcmpl-a"));
        assert_eq!(s.path.as_deref(), Some("j.jsonl"));
        let f = parse(&["list", "--last", "3", "--route", "chat", "--model", "m"]).unwrap();
        assert_eq!(f.last, Some(3));
        assert_eq!(f.model.as_deref(), Some("m"));
        assert!(parse(&["show"]).is_none() && parse(&["list", "--last", "x"]).is_none());
        assert!(parse(&["follow", "--last", "2"]).is_none() && parse(&["a", "b"]).is_none());
    }

    /// Upstream: `journal_log_test.zig:109  test "log: list reads PATH.1 then PATH, in flight and quarantined say so, and a torn last line is left out"`.
    #[test]
    fn log_list_reads_path1_then_path_in_flight_and_quarantined_say_so_and_a_torn_last_line_is_left_out() {
        let dir = TempDir::new("list");
        let path = fixture(&dir);
        let (code, out, err) = run_log(
            &Options {
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(code, 0);
        assert_eq!(err, "");
        assert_eq!(
            out,
            "2026-11-20 00:53:20  chatcmpl-a  chat  m  200 completed  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s\n\
2026-11-20 00:53:25  chatcmpl-q  chat  m  quarantined (in flight at a crash)  prompt -  out -  ttft -  - tok/s\n\
2026-11-20 00:53:30  chatcmpl-b  chat  m2  200 completed  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s\n\
2026-11-20 00:53:40  chatcmpl-c  chat  m  in flight  prompt -  out -  ttft -  - tok/s\n\
2026-11-20 00:53:50  chatcmpl-d  chat  m  200 completed  prompt 12  out 2048  ttft -  0.0 tok/s\n"
        );
        let (_, last, _) = run_log(
            &Options {
                path: Some(path.clone()),
                last: Some(2),
                model: Some("m".into()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(last.matches('\n').count(), 2);
        assert!(last.contains("chatcmpl-c") && last.contains("chatcmpl-d"));
        let (_, routed, _) = run_log(
            &Options {
                path: Some(path),
                route: Some("completions".into()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(routed, "");
    }

    /// Upstream: `journal_log_test.zig:134  test "log: show prints the request as journaled and the reply decoded, whole, streamed and too large"`.
    #[test]
    fn log_show_prints_the_request_as_journaled_and_the_reply_decoded_whole_streamed_and_too_large() {
        let dir = TempDir::new("show");
        let path = fixture(&dir);
        let show = |id: &str| {
            run_log(
                &Options {
                    command: Command::Show,
                    id: Some(id.into()),
                    path: Some(path.clone()),
                    ..Options::default()
                },
                None,
            )
        };
        let (_, whole, _) = show("chatcmpl-a");
        assert_eq!(
            whole,
            concat!(
                "id        chatcmpl-a\n",
                "started   2026-11-20 00:53:20 UTC\n",
                "route     /v1/chat/completions\n",
                "model     m\n",
                "status    200 completed\n",
                "tokens    prompt 12, cached 4, completion 7\n",
                "timings   queue 1.5 ms, first token 35.2 ms, decode 41.0 tok/s\n",
                "\nrequest\n",
                "  [user] Capital of France?\n",
                "\nreply\n",
                "  reasoning: The capital.\n",
                "  text: Paris.\n",
                "  finish reason: stop\n",
            )
        );
        let (_, streamed, _) = show("chatcmpl-b");
        for want in [
            "status    200 completed (stream)",
            "  [system] Be brief.",
            "  [user] Weather? {\"type\":\"image_url\",\"image_url\":{\"url\":\"<redacted>\"}}",
            "  reasoning: Look ",
            "  text: It is sunny.",
            "  tool call: get({\"q\":1})",
            "  finish reason: tool_calls",
        ] {
            assert!(streamed.contains(want), "missing {want} in:\n{streamed}");
        }
        let (_, large, _) = show("chatcmpl-d");
        assert!(
            large.contains(&format!("  not kept: 9000000 bytes, sha256 {CD64}")),
            "{large}"
        );
        let (_, flying, _) = show("chatcmpl-c");
        assert!(flying.contains("status    in flight (no finish yet)") && flying.contains("  (none yet)"));
        let (_, crashed, _) = show("chatcmpl-q");
        assert!(crashed.contains("status    quarantined: it was in flight when the server crashed"));
        let (code, _, missing) = show("chatcmpl-torn");
        assert_eq!(code, 1);
        assert!(missing.contains("no request chatcmpl-torn"));
    }

    /// Upstream: `journal_log_test.zig:185  test "log: --json prints each request's records as one parseable object a line"`.
    #[test]
    fn log_json_prints_each_requests_records_as_one_parseable_object_a_line() {
        let dir = TempDir::new("json");
        let path = fixture(&dir);
        let (_, out, _) = run_log(
            &Options {
                path: Some(path),
                json: true,
                ..Options::default()
            },
            None,
        );
        let mut ids = Vec::new();
        for line in out.trim_end_matches('\n').split('\n') {
            let v: Value = serde_json::from_str(line).unwrap();
            let id = v["id"].as_str().unwrap().to_string();
            if id == "chatcmpl-a" {
                assert_eq!(v["finish"]["completion_tokens"].as_i64(), Some(7));
                assert_eq!(v["prepared"]["seed"].as_i64(), Some(5));
            }
            if id == "chatcmpl-q" {
                assert_eq!(v["quarantined"].as_bool(), Some(true));
            }
            ids.push(id);
        }
        assert_eq!(ids.len(), 5);
    }

    /// Upstream: `journal_log_test.zig:208  test "log: no path and no TENSORFOLD_REQUEST_JOURNAL is refused, and a missing journal says so"`.
    #[test]
    fn log_no_path_and_no_journal_env_is_refused_and_a_missing_journal_says_so() {
        let (code, _, err) = run_log(&Options::default(), None);
        assert_eq!(code, 2);
        assert!(err.contains("set TENSORFOLD_REQUEST_JOURNAL"));
        let mut env = EnvMap::new();
        env.insert(
            "TENSORFOLD_REQUEST_JOURNAL".into(),
            ".zig-cache/tmp/no-such-journal.jsonl".into(),
        );
        let (code, _, err) = run_log(&Options::default(), Some(&env));
        assert_eq!(code, 1);
        assert!(err.contains("no journal at .zig-cache/tmp/no-such-journal.jsonl"));
    }

    /// Upstream: `journal_log_test.zig:225  test "log: the request log's own path answers when no journal is set, and the journal wins over it"`.
    #[test]
    fn log_the_request_logs_own_path_answers_when_no_journal_is_set_and_the_journal_wins_over_it() {
        let mut only_log = EnvMap::new();
        only_log.insert("TENSORFOLD_REQUEST_LOG".into(), "requests.jsonl".into());
        assert_eq!(
            journal_path(&Options::default(), Some(&only_log)).as_deref(),
            Some("requests.jsonl")
        );
        assert_eq!(journal_path(&Options::default(), None), None);
        let mut both = EnvMap::new();
        both.insert("TENSORFOLD_REQUEST_JOURNAL".into(), "journal.jsonl".into());
        both.insert("TENSORFOLD_REQUEST_LOG".into(), "requests.jsonl".into());
        assert_eq!(
            journal_path(&Options::default(), Some(&both)).as_deref(),
            Some("journal.jsonl")
        );
        let mut blank = EnvMap::new();
        blank.insert("TENSORFOLD_REQUEST_JOURNAL".into(), "".into());
        blank.insert("TENSORFOLD_REQUEST_LOG".into(), "requests.jsonl".into());
        assert_eq!(
            journal_path(&Options::default(), Some(&blank)).as_deref(),
            Some("requests.jsonl")
        );
        assert_eq!(
            journal_path(
                &Options {
                    path: Some("given.jsonl".into()),
                    ..Options::default()
                },
                Some(&EnvMap::new())
            )
            .as_deref(),
            Some("given.jsonl")
        );
        let mut j = EnvMap::new();
        j.insert(
            "TENSORFOLD_REQUEST_JOURNAL".into(),
            ".zig-cache/tmp/no-such-journal.jsonl".into(),
        );
        let mut r = EnvMap::new();
        r.insert(
            "TENSORFOLD_REQUEST_LOG".into(),
            ".zig-cache/tmp/no-such-log.jsonl".into(),
        );
        let (code, _, err) = run_log(&Options::default(), Some(&j));
        assert_eq!(code, 1);
        assert_eq!(
            err,
            "tensorfold log: no journal at .zig-cache/tmp/no-such-journal.jsonl (nor .zig-cache/tmp/no-such-journal.jsonl.1 to .zig-cache/tmp/no-such-journal.jsonl.3)\n"
        );
        let (code, _, err) = run_log(&Options::default(), Some(&r));
        assert_eq!(code, 1);
        assert_eq!(
            err,
            "tensorfold log: no journal at .zig-cache/tmp/no-such-log.jsonl (nor .zig-cache/tmp/no-such-log.jsonl.1)\n"
        );
    }

    fn journal_half() -> String {
        let done = finish(
            "chatcmpl-c",
            1_795_136_040,
            false,
            Some(WHOLE_REPLY),
            WHOLE_REPLY.len(),
            TIMINGS,
        );
        done[..done.len() / 2].to_string()
    }

    fn journal_rest() -> String {
        let done = finish(
            "chatcmpl-c",
            1_795_136_040,
            false,
            Some(WHOLE_REPLY),
            WHOLE_REPLY.len(),
            TIMINGS,
        );
        done[done.len() / 2..].to_string()
    }

    fn journal_pair() -> String {
        format!(
            "{}{}",
            start("chatcmpl-e", 1_795_136_050, ASK),
            finish(
                "chatcmpl-e",
                1_795_136_051,
                false,
                Some(WHOLE_REPLY),
                WHOLE_REPLY.len(),
                TIMINGS
            )
        )
    }

    fn writer_run(path: &str, first: fn() -> String, second: fn() -> String, after: fn() -> String) {
        use std::io::{Seek, SeekFrom, Write};
        std::thread::sleep(std::time::Duration::from_millis(120));
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let end = f.metadata().unwrap().len();
        let one = first();
        f.seek(SeekFrom::Start(end)).unwrap();
        f.write_all(one.as_bytes()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(80));
        f.seek(SeekFrom::Start(end + one.len() as u64)).unwrap();
        let two = second();
        f.write_all(two.as_bytes()).unwrap();
        drop(f);
        std::thread::sleep(std::time::Duration::from_millis(120));
        let p1 = format!("{path}.1");
        let p2 = format!("{path}.2");
        let _ = std::fs::rename(&p1, &p2);
        std::fs::rename(path, &p1).unwrap();
        std::fs::write(path, after()).unwrap();
    }

    /// Upstream: `journal_log_test.zig:334  test "log: follow prints each newly finished request once its line is whole, across a rotation"`.
    #[test]
    fn log_follow_prints_each_newly_finished_request_once_its_line_is_whole_across_a_rotation() {
        let dir = TempDir::new("follow");
        let path = fixture(&dir);
        let content = std::fs::read(&path).unwrap();
        let last = content.iter().rposition(|&b| b == b'\n').unwrap();
        std::fs::write(&path, &content[..=last]).unwrap();
        let writer_path = path.clone();
        let thread = std::thread::spawn(move || {
            writer_run(
                &writer_path,
                journal_half,
                journal_rest,
                journal_pair,
            );
        });
        let (_, out, _) = run_log(
            &Options {
                command: Command::Follow,
                path: Some(path),
                poll_ms: 20,
                follow_limit: Some(2),
                ..Options::default()
            },
            None,
        );
        thread.join().unwrap();
        assert_eq!(
            out,
            "2026-11-20 00:53:40  chatcmpl-c  chat  m  200 completed  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s\n\
2026-11-20 00:54:10  chatcmpl-e  chat  m  200 completed  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s\n"
        );
    }

    const NO_STAMP: &str = "-------------------";

    /// A request-log file with replies on: two pairs, then a refused one and a
    /// lone reply.
    fn replies_on(dir: &TempDir) -> String {
        let path = dir.path().join("requests.jsonl");
        let data = concat!(
            "{\"type\":\"request\",\"id\":\"chatcmpl-1\",\"body\":{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Capital of France?\"}],\"stream\":false}}\n",
            "{\"type\":\"reply\",\"id\":\"chatcmpl-1\",\"status\":200,\"stream\":false,\"finish_reason\":\"stop\",\"text\":\"Paris.\",\"reasoning\":\"The capital.\",\"usage\":{\"prompt_tokens\":12,\"cached_tokens\":4,\"completion_tokens\":7},\"timings\":{\"queue_ms\":1.5,\"ttft_ms\":35.2,\"decode_tps\":41},\"truncated\":false}\n",
            "{\"type\":\"request\",\"id\":\"chatcmpl-2\",\"body\":{\"model\":\"m2\",\"prompt\":\"Once upon\",\"stream\":false}}\n",
            "{\"type\":\"reply\",\"id\":\"chatcmpl-2\",\"status\":400,\"error\":\"max_tokens must be positive\"}\n",
            "{\"type\":\"request\",\"id\":\"chatcmpl-3\",\"body\":{\"model\":\"m3\",\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}],\"stream\":true}}\n",
            "{\"type\":\"reply\",\"id\":\"chatcmpl-3\",\"status\":200,\"stream\":true,\"finish_reason\":\"tool_calls\",\"text\":\"It is sunny.\",\"reasoning\":null,\"usage\":{\"prompt_tokens\":9,\"cached_tokens\":0,\"completion_tokens\":3},\"timings\":{\"queue_ms\":0.4,\"ttft_ms\":8.1,\"decode_tps\":52.5},\"truncated\":true}\n",
            "{\"type\":\"reply\",\"id\":\"chatcmpl-4\",\"status\":200,\"stream\":false,\"finish_reason\":\"stop\",\"text\":\"Four.\",\"usage\":{\"prompt_tokens\":1,\"cached_tokens\":0,\"completion_tokens\":1},\"timings\":{\"queue_ms\":0.1,\"ttft_ms\":2.5,\"decode_tps\":20},\"truncated\":false}\n",
        );
        std::fs::write(&path, data).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// Upstream: `journal_log_test.zig:381  test "log: the request log's own records list with the reply beside each request"`.
    #[test]
    fn log_the_request_logs_own_records_list_with_the_reply_beside_each_request() {
        let dir = TempDir::new("replies");
        let path = replies_on(&dir);
        let (code, out, err) = run_log(
            &Options {
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(code, 0);
        assert_eq!(err, "");
        assert_eq!(
            out,
            "-------------------  chatcmpl-1  chat  m  200 finished  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s\n\
-------------------  chatcmpl-2  completions  m2  400 finished  prompt -  out -  ttft -  - tok/s\n\
-------------------  chatcmpl-3  chat  m3  200 finished  prompt 9  out 3  ttft 8.1 ms  52.5 tok/s\n\
-------------------  chatcmpl-4  -  -  200 finished  prompt 1  out 1  ttft 2.5 ms  20.0 tok/s\n"
        );
        let (_, routed, _) = run_log(
            &Options {
                path: Some(path.clone()),
                route: Some("completions".into()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(
            routed,
            format!("{NO_STAMP}  chatcmpl-2  completions  m2  400 finished  prompt -  out -  ttft -  - tok/s\n")
        );
        let (_, last, _) = run_log(
            &Options {
                path: Some(path),
                last: Some(1),
                model: Some("m3".into()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(
            last,
            format!("{NO_STAMP}  chatcmpl-3  chat  m3  200 finished  prompt 9  out 3  ttft 8.1 ms  52.5 tok/s\n")
        );
    }

    /// Upstream: `journal_log_test.zig:407  test "log: show of a request-log record prints its body and the reply the record itself holds"`.
    #[test]
    fn log_show_of_a_request_log_record_prints_its_body_and_the_reply_the_record_itself_holds() {
        let dir = TempDir::new("show-replies");
        let path = replies_on(&dir);
        let show = |id: &str| {
            run_log(
                &Options {
                    command: Command::Show,
                    id: Some(id.into()),
                    path: Some(path.clone()),
                    ..Options::default()
                },
                None,
            )
        };
        let (_, whole, _) = show("chatcmpl-1");
        assert_eq!(
            whole,
            concat!(
                "id        chatcmpl-1\n",
                "started   ------------------- UTC\n",
                "route     chat\n",
                "model     m\n",
                "status    200 finished\n",
                "tokens    prompt 12, cached 4, completion 7\n",
                "timings   queue 1.5 ms, first token 35.2 ms, decode 41.0 tok/s\n",
                "\nrequest\n",
                "  [user] Capital of France?\n",
                "\nreply\n",
                "  reasoning: The capital.\n",
                "  text: Paris.\n",
                "  finish reason: stop\n",
            )
        );
        let (_, refused, _) = show("chatcmpl-2");
        assert_eq!(
            refused,
            concat!(
                "id        chatcmpl-2\n",
                "started   ------------------- UTC\n",
                "route     completions\n",
                "model     m2\n",
                "status    400 finished\n",
                "tokens    prompt -, cached -, completion -\n",
                "timings   queue -, first token -, decode -\n",
                "\nrequest\n",
                "  [prompt] Once upon\n",
                "\nreply\n",
                "  error: max_tokens must be positive\n",
            )
        );
        let (_, streamed, _) = show("chatcmpl-3");
        for want in [
            "status    200 finished (stream)",
            "  text: It is sunny.",
            "  finish reason: tool_calls",
            "  (its text was cut at the record's limit)",
        ] {
            assert!(streamed.contains(want), "missing {want} in:\n{streamed}");
        }
        let (_, lone, _) = show("chatcmpl-4");
        assert!(lone.contains("  (its start record is not in the kept files)"));
    }

    /// Upstream: `journal_log_test.zig:450  test "log: --json over the request log lifts each reply's nested measures beside its own fields"`.
    #[test]
    fn log_json_over_the_request_log_lifts_each_replys_nested_measures_beside_its_own_fields() {
        let dir = TempDir::new("json-replies");
        let path = replies_on(&dir);
        let (_, out, _) = run_log(
            &Options {
                path: Some(path),
                json: true,
                ..Options::default()
            },
            None,
        );
        let mut n = 0usize;
        for line in out.trim_end_matches('\n').split('\n') {
            let v: Value = serde_json::from_str(line).unwrap();
            n += 1;
            if n != 1 {
                continue;
            }
            assert_eq!(v["id"].as_str(), Some("chatcmpl-1"));
            let f = &v["finish"];
            assert_eq!(f["completion_tokens"].as_i64(), Some(7));
            assert_eq!(f["prompt_tokens"].as_i64(), Some(12));
            assert_eq!(f["finish_reason"].as_str(), Some("stop"));
            assert_eq!(f["usage"]["cached_tokens"].as_i64(), Some(4));
            assert_eq!(v["start"]["body"]["model"].as_str().unwrap().len(), 1);
        }
        assert_eq!(n, 4);
    }

    /// A request log with replies off, including bodies with client-supplied
    /// fields that resemble log metadata.
    fn replies_off(dir: &TempDir) -> String {
        let path = dir.path().join("requests.jsonl");
        let data = concat!(
            "{\"id\":\"shared\",\"type\":\"reply\",\"status\":400,\"error\":\"client field\",\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Capital of France?\"}]}\n",
            "{\"id\":\"shared\",\"type\":\"request\",\"body\":{\"prompt\":\"extension\"},\"model\":\"m2\",\"prompt\":\"Once upon\"}\n",
            "{\"kind\":\"finish\",\"version\":1,\"at\":1,\"id\":\"3\",\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Weather?\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"<redacted>\"}}]}],\"stream\":true}\n",
            "{\"model\":\"m\",\"kind\":\"stop\",\"type\":\"reply\"}\n",
            "{oops}\n",
        );
        std::fs::write(&path, data).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// Upstream: `journal_log_test.zig:486  test "log: with replies off each body is numbered by its order, and its shape names the route"`.
    #[test]
    fn log_with_replies_off_each_body_is_numbered_by_its_order_and_its_shape_names_the_route() {
        let dir = TempDir::new("replies-off");
        let path = replies_off(&dir);
        let (code, out, err) = run_log(
            &Options {
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(code, 0);
        assert!(err.starts_with("tensorfold log: 1 unreadable record"), "{err}");
        assert_eq!(
            out,
            "-------------------  1  chat  m  in flight  prompt -  out -  ttft -  - tok/s\n\
-------------------  2  completions  m2  in flight  prompt -  out -  ttft -  - tok/s\n\
-------------------  3  chat  m  in flight  prompt -  out -  ttft -  - tok/s\n\
-------------------  4  -  m  in flight  prompt -  out -  ttft -  - tok/s\n"
        );
        let show = |id: &str| {
            run_log(
                &Options {
                    command: Command::Show,
                    id: Some(id.into()),
                    path: Some(path.clone()),
                    ..Options::default()
                },
                None,
            )
        };
        let (_, second, _) = show("2");
        assert!(second.contains("  [prompt] Once upon\n"), "{second}");
        let (_, one, _) = show("3");
        assert!(one.contains(
            "  [user] Weather? {\"type\":\"image_url\",\"image_url\":{\"url\":\"<redacted>\"}}"
        ), "{one}");
        let (_, plain, _) = show("4");
        assert!(
            plain.contains("  {\"model\":\"m\",\"kind\":\"stop\",\"type\":\"reply\"}\n")
                && plain.contains("  (none yet)"),
            "{plain}"
        );
        let (_, routed, _) = run_log(
            &Options {
                path: Some(path),
                route: Some("completions".into()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(routed.matches('\n').count(), 1);
        assert!(routed.contains("  2  completions  m2  "));
    }

    /// Upstream: `journal_log_test.zig:526  pair`.
    fn pair(id: &str, model: &str) -> String {
        format!(
            "{{\"type\":\"request\",\"id\":\"{id}\",\"body\":{{\"model\":\"{model}\"}}}}\n\
{{\"type\":\"reply\",\"id\":\"{id}\",\"status\":200,\"stream\":false,\"finish_reason\":\"stop\",\"text\":\"Nine.\",\"usage\":{{\"prompt_tokens\":3,\"cached_tokens\":1,\"completion_tokens\":2}},\"timings\":{{\"queue_ms\":0.2,\"ttft_ms\":null,\"decode_tps\":30}},\"truncated\":false}}\n"
        )
    }

    /// Upstream: `journal_log_request_test.zig:16  test "log: a request-log record whose id is null still lists under a number that show takes"`.
    #[test]
    fn log_a_request_log_record_whose_id_is_null_still_lists_under_a_number_that_show_takes() {
        let dir = TempDir::new("null-id");
        let path = dir.path().join("requests.jsonl");
        let data = concat!(
            "{\"type\":\"request\",\"id\":null,\"body\":{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Capital of France?\"}],\"stream\":false}}\n",
            "{\"type\":\"reply\",\"id\":\"chatcmpl-n\",\"status\":200,\"stream\":false,\"finish_reason\":\"stop\",\"text\":\"Paris.\",\"usage\":{\"prompt_tokens\":12,\"cached_tokens\":4,\"completion_tokens\":7},\"timings\":{\"queue_ms\":1.5,\"ttft_ms\":35.2,\"decode_tps\":41},\"truncated\":false}\n",
        );
        std::fs::write(&path, data).unwrap();
        let path = path.to_string_lossy().into_owned();
        let (code, out, err) = run_log(
            &Options {
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(code, 0);
        assert_eq!(err, "");
        assert_eq!(
            out,
            "-------------------  1  chat  m  in flight  prompt -  out -  ttft -  - tok/s\n\
-------------------  chatcmpl-n  -  -  200 finished  prompt 12  out 7  ttft 35.2 ms  41.0 tok/s\n"
        );
        let (_, one, _) = run_log(
            &Options {
                command: Command::Show,
                id: Some("1".into()),
                path: Some(path),
                ..Options::default()
            },
            None,
        );
        assert!(one.contains("id        1\n") && one.contains("  [user] Capital of France?"), "{one}");
    }

    const UNKNOWN_LINE: &str = "{\"type\":\"answer\",\"id\":\"chatcmpl-u\",\"body\":{\"model\":\"mu\",\"messages\":[{\"role\":\"user\",\"content\":\"Unknown.\"}],\"stream\":false}}\n";

    fn unknown_pair9() -> String {
        format!("{UNKNOWN_LINE}{}", pair("chatcmpl-9", "m9"))
    }

    /// Upstream: `journal_log_request_test.zig:36  test "log: a typed record the reader does not name still reads as the request"`.
    #[test]
    fn log_a_typed_record_the_reader_does_not_name_still_reads_as_the_request() {
        let dir = TempDir::new("unknown");
        let path = dir.path().join("requests.jsonl");
        std::fs::write(&path, format!("{}{UNKNOWN_LINE}", pair("chatcmpl-1", "m"))).unwrap();
        let path = path.to_string_lossy().into_owned();
        let (code, out, err) = run_log(
            &Options {
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(code, 0);
        assert_eq!(err, "");
        assert_eq!(
            out,
            "-------------------  chatcmpl-1  -  m  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n\
-------------------  chatcmpl-u  chat  mu  in flight  prompt -  out -  ttft -  - tok/s\n"
        );
        let (_, shown, _) = run_log(
            &Options {
                command: Command::Show,
                id: Some("chatcmpl-u".into()),
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert!(shown.contains("  [user] Unknown.") && shown.contains("  (none yet)"));
        let writer_path = path.clone();
        let thread = std::thread::spawn(move || {
            writer_run(&writer_path, unknown_pair9, String::new, String::new);
        });
        let (_, flown, _) = run_log(
            &Options {
                command: Command::Follow,
                path: Some(path),
                poll_ms: 20,
                follow_limit: Some(1),
                ..Options::default()
            },
            None,
        );
        thread.join().unwrap();
        assert_eq!(
            flown,
            format!("{NO_STAMP}  chatcmpl-9  -  m9  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n")
        );
    }

    fn torn_batch() -> String {
        let both = pair("chatcmpl-9", "m9");
        let nl = both.find('\n').unwrap();
        both[..nl + 1 + (both.len() - nl - 1) / 2].to_string()
    }

    fn torn_rest() -> String {
        let both = pair("chatcmpl-9", "m9");
        let nl = both.find('\n').unwrap();
        both[nl + 1 + (both.len() - nl - 1) / 2..].to_string()
    }

    /// Upstream: `journal_log_request_test.zig:80  test "log: follow reads a whole line and the torn tail beside it from one batch"`.
    #[test]
    fn log_follow_reads_a_whole_line_and_the_torn_tail_beside_it_from_one_batch() {
        let dir = TempDir::new("torn-batch");
        let path = dir.path().join("requests.jsonl");
        std::fs::write(&path, pair("chatcmpl-1", "m")).unwrap();
        let path = path.to_string_lossy().into_owned();
        let writer_path = path.clone();
        let thread = std::thread::spawn(move || {
            writer_run(&writer_path, torn_batch, torn_rest, String::new);
        });
        let (_, out, _) = run_log(
            &Options {
                command: Command::Follow,
                path: Some(path),
                poll_ms: 20,
                follow_limit: Some(1),
                ..Options::default()
            },
            None,
        );
        thread.join().unwrap();
        assert_eq!(
            out,
            format!("{NO_STAMP}  chatcmpl-9  -  m9  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n")
        );
    }

    fn log_pair9() -> String {
        pair("chatcmpl-9", "m9")
    }

    fn log_pair10() -> String {
        pair("chatcmpl-10", "m10")
    }

    /// Upstream: `journal_log_request_test.zig:98  test "log: follow over the request log prints each pair once its reply lands, across a rotation"`.
    #[test]
    fn log_follow_over_the_request_log_prints_each_pair_once_its_reply_lands_across_a_rotation() {
        let dir = TempDir::new("follow-log");
        let path = dir.path().join("requests.jsonl");
        std::fs::write(&path, pair("chatcmpl-1", "m")).unwrap();
        let path = path.to_string_lossy().into_owned();
        let writer_path = path.clone();
        let thread = std::thread::spawn(move || {
            writer_run(&writer_path, log_pair9, String::new, log_pair10);
        });
        let (_, out, _) = run_log(
            &Options {
                command: Command::Follow,
                path: Some(path),
                poll_ms: 20,
                follow_limit: Some(2),
                ..Options::default()
            },
            None,
        );
        thread.join().unwrap();
        assert_eq!(
            out,
            "-------------------  chatcmpl-9  -  m9  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n\
-------------------  chatcmpl-10  -  m10  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n"
        );
    }

    /// Upstream: `journal_log_shape_test.zig:38  test "log: a field the reader does not know on either shape still reads as that shape"`.
    #[test]
    fn log_a_field_the_reader_does_not_know_on_either_shape_still_reads_as_that_shape() {
        let dir = TempDir::new("added-field");
        let path = dir.path().join("requests.jsonl");
        let data = concat!(
            "{\"type\":\"request\",\"id\":\"chatcmpl-11\",\"body\":{\"model\":\"m11\"},\"route\":\"/v1/chat/completions\"}\n",
            "{\"type\":\"reply\",\"id\":\"chatcmpl-11\",\"status\":200,\"stream\":false,\"finish_reason\":\"stop\",\"text\":\"Nine.\",\"usage\":{\"prompt_tokens\":3,\"cached_tokens\":1,\"completion_tokens\":2},\"timings\":{\"queue_ms\":0.2,\"ttft_ms\":null,\"decode_tps\":30},\"truncated\":false,\"cache_hits\":7}\n",
        );
        std::fs::write(&path, data).unwrap();
        let path = path.to_string_lossy().into_owned();
        let (code, out, err) = run_log(
            &Options {
                path: Some(path.clone()),
                ..Options::default()
            },
            None,
        );
        assert_eq!(code, 0);
        assert_eq!(err, "");
        assert_eq!(
            out,
            format!("{NO_STAMP}  chatcmpl-11  -  m11  200 finished  prompt 3  out 2  ttft -  30.0 tok/s\n")
        );
        let (_, shown, _) = run_log(
            &Options {
                command: Command::Show,
                id: Some("chatcmpl-11".into()),
                path: Some(path),
                ..Options::default()
            },
            None,
        );
        assert!(shown.contains("  text: Nine."));
    }

    /// Upstream: `journal_log_shape_test.zig:47  test "log: the record readers answer null for a value that is not an object"`.
    #[test]
    fn log_the_record_readers_answer_null_for_a_value_that_is_not_an_object() {
        let scalar = Value::from(1);
        assert_eq!(str(&scalar, "model"), None);
        assert_eq!(int(&scalar, "status"), None);
        assert_eq!(num(&scalar, "ttft_ms"), None);
    }
}
