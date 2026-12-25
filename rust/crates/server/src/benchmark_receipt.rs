//! A receipt as JSON: its value, canonical bytes, private atomic save, bounded
//! load and the indented preview.
//!
//! Port of `zig/src/server/benchmark_receipt.zig` (336 lines).

use crate::benchmark_check::{self, Mode};
use crate::benchmark_form_factor::FormFactor;
use crate::benchmark_suite::{self, Sample};
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};
use std::io::Write as _;
use std::path::Path;

/// Upstream: `benchmark_receipt.zig:9  pub const max_bytes`.
pub const MAX_BYTES: usize = 1 << 20;

/// Upstream: `benchmark_receipt.zig:11  pub const Model`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Model {
    pub repo_id: Option<String>,
    pub revision: Option<String>,
    pub family: Option<String>,
    pub config_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub quantization: Option<String>,
    pub drafter_repo_id: Option<String>,
    pub local: bool,
}

/// Upstream: `benchmark_receipt.zig:22  pub const Gpu`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gpu {
    pub name: String,
    pub memory_bytes: Option<u64>,
    pub cores: Option<u64>,
}

/// Upstream: `benchmark_receipt.zig:24  pub const Hardware`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hardware {
    pub cpu_model: Option<String>,
    pub form_factor: Option<FormFactor>,
    pub system_memory_bytes: Option<u64>,
    pub memory_type: String,
    pub gpus: Vec<Gpu>,
    pub source: String,
}

impl Default for Hardware {
    fn default() -> Hardware {
        Hardware {
            cpu_model: None,
            form_factor: None,
            system_memory_bytes: None,
            memory_type: "unknown".into(),
            gpus: Vec::new(),
            source: "unavailable".into(),
        }
    }
}

/// Upstream: `benchmark_receipt.zig:33  pub const Runtime`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Runtime {
    pub tensorfold_version: String,
    pub backend: String,
    pub python_version: String,
    pub platform: String,
    pub driver: Option<String>,
}

/// Upstream: `benchmark_receipt.zig:41  pub const Settings`.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub thinking_mode: Option<String>,
    pub tokens: u32,
    pub repetitions: u32,
    pub temperatures: Vec<f64>,
    pub serial: bool,
    pub context_tokens: Option<i64>,
    pub managed: bool,
    /// The loaded server attests this count; a missing manifest stays unranked even for a managed run.
    pub rank_count: Option<u8>,
    pub group: Option<Value>,
    /// The cache format the run used (bf16 or fp8); null for an attached run, whose own format is not known.
    pub kv_cache: Option<String>,
}

fn put_str(o: &mut Map<String, Value>, key: &str, s: Option<&str>) {
    o.insert(
        key.to_string(),
        match s {
            Some(x) => Value::String(x.to_string()),
            None => Value::Null,
        },
    );
}

fn put_int<T: Into<Value>>(o: &mut Map<String, Value>, key: &str, n: Option<T>) {
    o.insert(
        key.to_string(),
        match n {
            Some(x) => x.into(),
            None => Value::Null,
        },
    );
}

fn put_float(o: &mut Map<String, Value>, key: &str, f: Option<f64>) {
    o.insert(
        key.to_string(),
        match f.and_then(serde_json::Number::from_f64) {
            Some(n) => Value::Number(n),
            None => Value::Null,
        },
    );
}

/// The receipt in its field order, then sorted at every level as it is saved and shown.
///
/// Upstream: `benchmark_receipt.zig:86  pub fn value`.
pub fn value(
    run_id: &str,
    created_at: &str,
    model: &Model,
    runtime: &Runtime,
    hardware: &Hardware,
    settings: &Settings,
    samples: &[Sample],
) -> Value {
    let mut top = Map::new();
    put_int(&mut top, "schema_version", Some(1u8));
    let mut s = Map::new();
    put_str(&mut s, "id", Some(benchmark_suite::ID));
    put_str(&mut s, "sha256", Some(benchmark_suite::SHA256_HEX));
    top.insert("suite".into(), Value::Object(s));
    put_str(&mut top, "run_id", Some(run_id));
    put_str(&mut top, "created_at", Some(created_at));
    let mut m = Map::new();
    put_str(&mut m, "repo_id", model.repo_id.as_deref());
    put_str(&mut m, "revision", model.revision.as_deref());
    put_str(&mut m, "family", model.family.as_deref());
    put_str(&mut m, "config_sha256", model.config_sha256.as_deref());
    put_str(&mut m, "tokenizer_sha256", model.tokenizer_sha256.as_deref());
    put_str(&mut m, "quantization", model.quantization.as_deref());
    put_str(&mut m, "drafter_repo_id", model.drafter_repo_id.as_deref());
    m.insert("local".into(), Value::Bool(model.local));
    top.insert("model".into(), Value::Object(m));
    let mut r = Map::new();
    put_str(&mut r, "tensorfold_version", Some(&runtime.tensorfold_version));
    put_str(&mut r, "backend", Some(&runtime.backend));
    put_str(&mut r, "python_version", Some(&runtime.python_version));
    put_str(&mut r, "platform", Some(&runtime.platform));
    let mut deps = Map::new();
    if let Some(d) = runtime.driver.as_deref() {
        put_str(&mut deps, "driver", Some(d));
    }
    r.insert("dependencies".into(), Value::Object(deps));
    top.insert("runtime".into(), Value::Object(r));
    top.insert("hardware".into(), hardware_value(hardware));
    let mut st = Map::new();
    put_int(&mut st, "tokens", Some(settings.tokens));
    put_int(&mut st, "repetitions", Some(settings.repetitions));
    st.insert(
        "temperatures".into(),
        Value::Array(
            settings
                .temperatures
                .iter()
                .map(|t| {
                    Value::Number(serde_json::Number::from_f64(*t).unwrap_or_else(|| 0.into()))
                })
                .collect(),
        ),
    );
    st.insert("serial".into(), Value::Bool(settings.serial));
    put_int(&mut st, "context_tokens", settings.context_tokens);
    put_str(&mut st, "kv_cache", settings.kv_cache.as_deref());
    st.insert("managed".into(), Value::Bool(settings.managed));
    put_int(&mut st, "rank_count", settings.rank_count);
    if let Some(mode) = settings.thinking_mode.as_deref() {
        put_str(&mut st, "thinking_mode", Some(mode));
    }
    top.insert("settings".into(), Value::Object(st));
    if let Some(g) = &settings.group {
        top.insert("group".into(), g.clone());
    }
    top.insert(
        "samples".into(),
        Value::Array(samples.iter().map(sample_value).collect()),
    );
    let mut v = Value::Object(top);
    benchmark_suite::sort_keys(&mut v);
    v
}

/// Canonical public hardware fields, shared by local manifests and receipts.
///
/// Upstream: `benchmark_receipt.zig:132  pub fn hardwareValue`.
pub fn hardware_value(hardware: &Hardware) -> Value {
    let mut h = Map::new();
    put_str(&mut h, "cpu_model", hardware.cpu_model.as_deref());
    if let Some(f) = hardware.form_factor {
        put_str(&mut h, "form_factor", Some(f.label()));
    }
    put_int(&mut h, "system_memory_bytes", hardware.system_memory_bytes);
    put_str(&mut h, "memory_type", Some(&hardware.memory_type));
    h.insert(
        "gpus".into(),
        Value::Array(
            hardware
                .gpus
                .iter()
                .map(|g| {
                    let mut gb = Map::new();
                    put_str(&mut gb, "name", Some(&g.name));
                    put_int(&mut gb, "memory_bytes", g.memory_bytes);
                    put_int(&mut gb, "cores", g.cores);
                    Value::Object(gb)
                })
                .collect(),
        ),
    );
    put_int(
        &mut h,
        "gpu_count",
        if hardware.gpus.is_empty() {
            None
        } else {
            Some(hardware.gpus.len())
        },
    );
    put_str(&mut h, "source", Some(&hardware.source));
    Value::Object(h)
}

fn sample_value(x: &Sample) -> Value {
    let mut b = Map::new();
    put_str(&mut b, "fixture_id", Some(&x.fixture_id));
    put_float(&mut b, "temperature", Some(x.temperature));
    put_int(&mut b, "repeat", Some(x.repeat));
    put_int(&mut b, "seed", Some(x.seed));
    put_str(&mut b, "status", Some(x.status.name()));
    put_str(&mut b, "finish_reason", x.finish_reason.as_deref());
    let route = x.route.as_deref().unwrap_or(if x.fixture_id == "chat" {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    });
    put_str(&mut b, "route", Some(route));
    put_int(&mut b, "prompt_tokens", x.prompt_tokens);
    put_int(&mut b, "completion_tokens", x.completion_tokens);
    put_int(&mut b, "cached_tokens", x.cached_tokens);
    put_float(&mut b, "delivery_seconds", x.delivery_seconds);
    put_float(&mut b, "delivery_tps", x.delivery_tps);
    put_float(&mut b, "ttft_seconds", x.ttft_seconds);
    put_float(&mut b, "end_to_end_seconds", x.end_to_end_seconds);
    put_float(&mut b, "server_decode_tps", x.server_decode_tps);
    put_float(&mut b, "server_decode_seconds", x.server_decode_seconds);
    put_float(&mut b, "prefill_seconds", x.prefill_seconds);
    put_str(&mut b, "token_sha", x.token_sha.as_deref());
    put_str(&mut b, "error_code", x.error_code.map(|c| c.name()));
    Value::Object(b)
}

/// The canonical bytes: sorted keys, compact separators, ASCII escapes, no newline.
///
/// Upstream: `benchmark_receipt.zig:171  pub fn canonical`.
pub fn canonical(v: &Value) -> Vec<u8> {
    let mut v = v.clone();
    benchmark_suite::sort_keys(&mut v);
    crate::json::stringify(
        &v,
        &crate::json_write::Options {
            ascii: true,
            compact: true,
        },
    )
    .into_bytes()
}

/// Lowercase hex of bytes.
pub fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Random lowercase hex of `n` bytes.
pub fn random_hex() -> String {
    let mut bytes = [0u8; 8];
    if getrandom::fill(&mut bytes).is_err() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        bytes = now.to_le_bytes();
    }
    hex(&bytes)
}

fn secure_create(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// Checks then writes ``canonical`` plus a newline through a 0600 temp file renamed over ``path``.
///
/// Upstream: `benchmark_receipt.zig:177  pub fn save`.
pub fn save(v: &Value, path: &Path, now_ms: i64, problem: &mut String) -> bool {
    if !benchmark_check::receipt(v, Mode::Save, now_ms, problem) {
        return false;
    }
    let mut bytes = canonical(v);
    bytes.push(b'\n');
    if bytes.len() > MAX_BYTES {
        *problem = "Benchmark receipt exceeds 1 MiB".into();
        return false;
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    if let Err(e) = std::fs::create_dir_all(dir) {
        let _ = e;
        *problem = format!("Could not create the receipt directory {}", dir.display());
        return false;
    }
    let temp = dir.join(format!(".benchmark-{}", random_hex()));
    let failed = format!("Could not save the benchmark receipt to {}", path.display());
    let mut file = match secure_create(&temp) {
        Ok(f) => f,
        Err(_) => {
            *problem = failed;
            return false;
        }
    };
    let written = file.write_all(&bytes).is_ok();
    drop(file);
    if !written || std::fs::rename(&temp, path).is_err() {
        let _ = std::fs::remove_file(&temp);
        *problem = failed;
        return false;
    }
    true
}

/// What ``save`` needs, checked before a run: a file name, not a directory; its directory is made; a file fits there.
///
/// Upstream: `benchmark_receipt.zig:209  pub fn writable`.
pub fn writable(path: &Path, problem: &mut String) -> bool {
    *problem = format!("Could not save the benchmark receipt to {}", path.display());
    let text = path.to_string_lossy();
    let base = text.rsplit('/').next().unwrap_or("");
    if text.is_empty() || text.ends_with('/') || base == "." || base == ".." {
        return false;
    }
    if path.is_dir() {
        return false;
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    if let Err(_e) = std::fs::create_dir_all(dir) {
        *problem = format!("Could not create the receipt directory {}", dir.display());
        return false;
    }
    let temp = dir.join(format!(".benchmark-{}", random_hex()));
    match secure_create(&temp) {
        Ok(file) => {
            drop(file);
            let _ = std::fs::remove_file(&temp);
        }
        Err(_) => return false,
    }
    problem.clear();
    true
}

/// Validate duplicate keys and nonfinite tokens in the parsed bytes.
fn scan_strict(bytes: &[u8]) -> Result<(), &'static str> {
    let mut p = Strict { s: bytes, pos: 0 };
    p.skip();
    p.value()?.then_some(()).ok_or("Invalid benchmark JSON")
}

struct Strict<'a> {
    s: &'a [u8],
    pos: usize,
}

impl Strict<'_> {
    fn skip(&mut self) {
        while self.pos < self.s.len() && matches!(self.s[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn string(&mut self) -> Option<String> {
        let start = self.pos;
        if self.s.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        while self.pos < self.s.len() {
            match self.s[self.pos] {
                b'\\' => self.pos += 2,
                b'"' => {
                    self.pos += 1;
                    let raw = std::str::from_utf8(&self.s[start..self.pos]).ok()?;
                    return serde_json::from_str::<String>(raw).ok();
                }
                _ => self.pos += 1,
            }
        }
        None
    }

    fn value(&mut self) -> Result<bool, &'static str> {
        self.skip();
        let Some(&c) = self.s.get(self.pos) else {
            return Ok(false);
        };
        match c {
            b'"' => Ok(self.string().is_some()),
            b'{' => {
                self.pos += 1;
                self.skip();
                let mut keys = std::collections::HashSet::new();
                if self.s.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(true);
                }
                loop {
                    self.skip();
                    let Some(k) = self.string() else {
                        return Ok(false);
                    };
                    if !keys.insert(k) {
                        return Err("Duplicate JSON field");
                    }
                    self.skip();
                    if self.s.get(self.pos) != Some(&b':') {
                        return Ok(false);
                    }
                    self.pos += 1;
                    if !self.value()? {
                        return Ok(false);
                    }
                    self.skip();
                    match self.s.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(true);
                        }
                        _ => return Ok(false),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip();
                if self.s.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(true);
                }
                loop {
                    if !self.value()? {
                        return Ok(false);
                    }
                    self.skip();
                    match self.s.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(true);
                        }
                        _ => return Ok(false),
                    }
                }
            }
            b't' if self.s[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(true)
            }
            b'f' if self.s[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(true)
            }
            b'n' if self.s[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(true)
            }
            b'N' if self.s[self.pos..].starts_with(b"NaN") => {
                Err("Nonfinite JSON number")
            }
            b'I' if self.s[self.pos..].starts_with(b"Infinity") => {
                Err("Nonfinite JSON number")
            }
            b'-' if self.s[self.pos..].starts_with(b"-Infinity") => {
                Err("Nonfinite JSON number")
            }
            b'-' | b'0'..=b'9' => {
                while self.pos < self.s.len()
                    && matches!(self.s[self.pos], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.pos += 1;
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// A saved receipt, refused past 1 MiB, with duplicate keys, non-finite numbers or a broken rule.
///
/// Upstream: `benchmark_receipt.zig:232  pub fn load`.
pub fn load(path: &Path, now_ms: i64, problem: &mut String) -> Option<Value> {
    let cannot = format!("Could not read the benchmark receipt {}", path.display());
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => {
            *problem = cannot;
            return None;
        }
    };
    if meta.len() > MAX_BYTES as u64 {
        *problem = "Benchmark receipt exceeds 1 MiB".into();
        return None;
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => {
            *problem = cannot;
            return None;
        }
    };
    if bytes.len() > MAX_BYTES {
        *problem = "Benchmark receipt exceeds 1 MiB".into();
        return None;
    }
    let v = match crate::json_parse::parse(&bytes) {
        Ok(v) => v,
        Err(_) => {
            *problem = "Invalid benchmark JSON".into();
            return None;
        }
    };
    if let Err(message) = scan_strict(&bytes) {
        *problem = message.into();
        return None;
    }
    if !benchmark_check::receipt(&v, Mode::Save, now_ms, problem) {
        return None;
    }
    Some(v)
}

/// Python's ``json.dumps(v, indent=2)``: one item per line, two spaces per level.
///
/// Upstream: `benchmark_receipt.zig:280  pub fn preview`.
pub fn preview(v: &Value) -> String {
    let mut out = String::new();
    indented(&mut out, v, 0);
    out.push('\n');
    out
}

fn indented(out: &mut String, v: &Value, depth: usize) {
    match v {
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                out.push_str(if i > 0 { ",\n" } else { "\n" });
                for _ in 0..2 * (depth + 1) {
                    out.push(' ');
                }
                indented(out, item, depth + 1);
            }
            out.push('\n');
            for _ in 0..2 * depth {
                out.push(' ');
            }
            out.push(']');
        }
        Value::Object(o) => {
            if o.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                out.push_str(if i > 0 { ",\n" } else { "\n" });
                for _ in 0..2 * (depth + 1) {
                    out.push(' ');
                }
                out.push_str(&crate::json::quote(k, &crate::json_write::Options::default()));
                out.push_str(": ");
                indented(out, item, depth + 1);
            }
            out.push('\n');
            for _ in 0..2 * depth {
                out.push(' ');
            }
            out.push('}');
        }
        _ => out.push_str(&crate::json::stringify(
            v,
            &crate::json_write::Options::default(),
        )),
    }
}

/// A random lowercase UUID v4, as ``str(uuid.uuid4())``.
///
/// Upstream: `benchmark_receipt.zig:318  pub fn runId`.
pub fn run_id() -> String {
    let mut b = [0u8; 16];
    if getrandom::fill(&mut b).is_err() {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ (std::process::id() as u64).rotate_left(32);
        let mut state = t;
        for slot in &mut b {
            state = state.rotate_left(13) ^ (state >> 7);
            state = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            *slot = (state >> 56) as u8;
        }
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex(&b);
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

/// UTC wall time as ``datetime.isoformat()`` with Z: microseconds only when not zero.
///
/// Upstream: `benchmark_receipt.zig:323  pub fn createdAt`.
pub fn created_at(ns: i128) -> String {
    let n = ns as i64;
    let secs = (n as i128).div_euclid(1_000_000_000) as i64;
    let micros = ((n as i128).rem_euclid(1_000_000_000) / 1000) as i64;
    let secs = secs.max(0) as i128;
    let days = (secs / 86400) as i64;
    let day_secs = (secs % 86400) as i64;
    let (y, mo, d) = civil_from_days(days);
    let hh = day_secs / 3600;
    let mi = (day_secs % 3600) / 60;
    let ss = day_secs % 60;
    if micros == 0 {
        format!("{y:04}-{mo:02}-{d:02}T{hh:02}:{mi:02}:{ss:02}Z")
    } else {
        format!("{y:04}-{mo:02}-{d:02}T{hh:02}:{mi:02}:{ss:02}.{micros:06}Z")
    }
}

/// Howard Hinnant's civil_from_days.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// A file SHA-256, for the manifest module's shared helper.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

#[cfg(test)]
pub mod test_support {
    use super::*;
    use crate::benchmark_suite::Status;

    pub fn valid() -> Value {
        let mut samples: Vec<Sample> = Vec::new();
        for f in ["code", "chat"] {
            let mut s = Sample::new(f, 0.0, 0, 1234);
            s.status = Status::Ok;
            s.finish_reason = Some("length".into());
            s.prompt_tokens = Some(24);
            s.completion_tokens = Some(4);
            s.cached_tokens = Some(0);
            s.delivery_seconds = Some(0.3);
            s.delivery_tps = Some(10.0);
            s.ttft_seconds = Some(0.05);
            s.end_to_end_seconds = Some(0.4);
            s.server_decode_tps = Some(12.0);
            s.server_decode_seconds = Some(0.25);
            s.prefill_seconds = Some(0.04);
            s.token_sha = Some("0123456789ab".into());
            samples.push(s);
        }
        value(
            "00000000-0000-4000-8000-000000000001",
            "2026-01-01T00:00:00Z",
            &Model {
                repo_id: Some("example-org/test-model".into()),
                local: false,
                ..Model::default()
            },
            &Runtime {
                tensorfold_version: "0.0.0-test".into(),
                backend: "cuda".into(),
                python_version: "3.11.0".into(),
                platform: "linux".into(),
                driver: None,
            },
            &Hardware::default(),
            &Settings {
                thinking_mode: None,
                tokens: 4,
                repetitions: 1,
                temperatures: vec![0.0],
                serial: false,
                context_tokens: None,
                managed: false,
                rank_count: None,
                group: None,
                kv_cache: None,
            },
            &samples,
        )
    }

    pub fn as_legacy(v: &mut Value) -> Value {
        let suite = v.get_mut("suite").and_then(Value::as_object_mut).unwrap();
        suite.insert("id".into(), Value::String(benchmark_suite::LEGACY_ID.into()));
        suite.insert(
            "sha256".into(),
            Value::String(benchmark_suite::LEGACY_SHA256_HEX.into()),
        );
        v.get_mut("settings")
            .and_then(Value::as_object_mut)
            .unwrap()
            .shift_remove("kv_cache");
        for sample in v
            .get_mut("samples")
            .and_then(Value::as_array_mut)
            .unwrap()
        {
            let o = sample.as_object_mut().unwrap();
            o.shift_remove("finish_reason");
            o.shift_remove("route");
        }
        v.clone()
    }

    pub fn legacy() -> Value {
        let mut v = valid();
        as_legacy(&mut v)
    }

    /// Replaces the value at ``path`` with parsed ``text``; ``null`` removes the key.
    pub fn set(v: &mut Value, path: &[&str], text: Option<&str>) {
        let mut at = v;
        for k in &path[..path.len() - 1] {
            at = match at {
                Value::Array(items) => &mut items[k.parse::<usize>().expect("index")],
                Value::Object(o) => o.get_mut(*k).expect("key"),
                _ => panic!("path"),
            };
        }
        let last = path[path.len() - 1];
        match at {
            Value::Array(items) => {
                let idx = last.parse::<usize>().expect("index");
                items[idx] = text
                    .map(|t| crate::json_parse::parse(t.as_bytes()).expect("parse"))
                    .unwrap_or(Value::Null);
            }
            Value::Object(o) => match text {
                Some(t) => {
                    o.insert(
                        last.to_string(),
                        crate::json_parse::parse(t.as_bytes()).expect("parse"),
                    );
                }
                None => {
                    o.shift_remove(last);
                }
            },
            _ => panic!("path"),
        }
    }

    /// An absolute temporary directory for a test.
    pub fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-bench-{tag}-{}-{}",
            std::process::id(),
            super::random_hex()
        ));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::benchmark_check as check;

    const GOLDEN: &str = include_str!("../fixtures/benchmark_golden.json");
    const GOLDEN_PREVIEW: &str = include_str!("../fixtures/benchmark_golden_preview.txt");
    const V1: &str = include_str!("../fixtures/benchmark_v1.json");
    const NOW_MS: i64 = 1_767_225_600_000 + 60_000;

    /// Upstream: `benchmark_receipt_test.zig:81  test "the receipt built from
    /// the golden facts equals the golden canonical bytes"`.
    #[test]
    fn the_receipt_built_from_the_golden_facts_equals_the_golden_canonical_bytes() {
        let mut bytes = canonical(&valid());
        bytes.push(b'\n');
        assert_eq!(bytes.len(), 1604);
        assert_eq!(String::from_utf8(bytes).unwrap(), GOLDEN);
    }

    /// Upstream: `benchmark_receipt_test.zig:93  test "the golden compare
    /// fails when 10.0 is written as an integer"`.
    #[test]
    fn the_golden_compare_fails_when_10_0_is_written_as_an_integer() {
        let mut v = valid();
        set(&mut v, &["samples", "0", "delivery_tps"], Some("10"));
        let mut bytes = canonical(&v);
        bytes.push(b'\n');
        assert!(String::from_utf8(bytes).unwrap() != GOLDEN);
    }

    /// Upstream: `benchmark_receipt_test.zig:103  test "the parsed golden
    /// writes back byte for byte, and previews as json.dumps(indent=2)"`.
    #[test]
    fn the_parsed_golden_writes_back_byte_for_byte_and_previews_as_json_dumps_indent_2() {
        let body = GOLDEN.strip_suffix('\n').unwrap_or(GOLDEN);
        let v = crate::json_parse::parse(body.as_bytes()).expect("parse");
        assert_eq!(String::from_utf8(canonical(&v)).unwrap(), body);
        let out = preview(&v);
        assert_eq!(out.len(), 2169);
        assert_eq!(out, GOLDEN_PREVIEW);
    }

    /// Upstream: `benchmark_receipt_test.zig:117  test "a saved receipt is
    /// private, atomic and loads back equal"`.
    #[test]
    fn a_saved_receipt_is_private_atomic_and_loads_back_equal() {
        let root = tmp_dir("save");
        let path = root.join("nested").join("run.json");
        let mut problem = String::new();
        assert!(save(&valid(), &path, NOW_MS, &mut problem));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let st = std::fs::metadata(&path).unwrap();
            assert_eq!(st.permissions().mode() & 0o777, 0o600);
        }
        let names: Vec<_> = std::fs::read_dir(root.join("nested"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["run.json".to_string()]);
        let loaded = load(&path, NOW_MS, &mut problem).expect("load");
        assert!(crate::json::equal(&loaded, &valid()));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), GOLDEN);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_receipt_test.zig:145  test "oversized,
    /// duplicate-key, non-finite and deeply nested files are refused with fixed words"`.
    #[test]
    fn oversized_duplicate_key_non_finite_and_deeply_nested_files_are_refused_with_fixed_words() {
        let root = tmp_dir("refusals");
        let path = root.join("run.json");
        let body = &GOLDEN[..GOLDEN.len() - 2];
        let cases: Vec<(String, &str)> = vec![
            (format!("{body},\"schema_version\":1}}"), "Duplicate JSON field"),
            (
                GOLDEN.replace("\"delivery_tps\":10.0", "\"delivery_tps\":NaN"),
                "Nonfinite JSON number",
            ),
            (
                format!("{}0{}", "[".repeat(1000), "]".repeat(1000)),
                "Invalid benchmark JSON",
            ),
            (
                format!("{GOLDEN}{}", " ".repeat(1 << 20)),
                "Benchmark receipt exceeds 1 MiB",
            ),
        ];
        for (bytes, want) in cases {
            std::fs::write(&path, bytes).unwrap();
            let mut problem = String::new();
            assert!(load(&path, NOW_MS, &mut problem).is_none());
            assert_eq!(problem, want);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_receipt_test.zig:170  test "created_at has
    /// microseconds only when present, and run ids are lowercase v4"`.
    #[test]
    fn created_at_has_microseconds_only_when_present_and_run_ids_are_lowercase_v4() {
        assert_eq!(created_at(1_767_225_600 * 1_000_000_000), "2026-01-01T00:00:00Z");
        assert_eq!(
            created_at(1_767_225_600 * 1_000_000_000 + 5000),
            "2026-01-01T00:00:00.000005Z"
        );
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            let id = run_id();
            let mut v = valid();
            set(&mut v, &["run_id"], Some(&format!("\"{id}\"")));
            let mut why = String::new();
            assert!(check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why), "{why}");
            assert!(seen.insert(id));
        }
    }

    /// Upstream: `benchmark_receipt_test.zig:191  test "a managed native
    /// runtime with python_version none passes publish; null and empty do not"`.
    #[test]
    fn a_managed_native_runtime_with_python_version_none_passes_publish_null_and_empty_do_not() {
        let mut v = valid();
        set(&mut v, &["runtime", "python_version"], Some("\"none\""));
        let mut why = String::new();
        assert!(check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why));
        for bad in ["null", "\"\""] {
            set(&mut v, &["runtime", "python_version"], Some(bad));
            assert!(!check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why));
            assert_eq!(why, "runtime.python_version must be a version string");
        }
    }

    /// Upstream: `benchmark_receipt_test.zig:215  test "every live-board
    /// mutation fails with a message naming its field"`.
    #[test]
    fn every_live_board_mutation_fails_with_a_message_naming_its_field() {
        let mutations: Vec<(Vec<&str>, Option<&str>, &str)> = vec![
            (vec!["suite", "sha256"], Some("\"9bb717da00666b90b4006174abd9ed46108affc37456b43c64a224a9c938d5bf\""), "suite"),
            (vec!["samples", "0", "token_sha"], None, "samples entries"),
            (vec!["client"], Some("\"x\""), "receipt"),
            (vec!["model", "repo_id"], Some("\"https://example.test/private-model\""), "model.repo_id"),
            (vec!["runtime", "backend"], Some("\"metal\""), "runtime.backend"),
            (vec!["runtime", "backend"], Some("\"mlx\""), "runtime.backend"),
            (vec!["runtime", "dependencies"], Some("{\"zig\": \"0.17.0\"}"), "runtime.dependencies"),
            (vec!["created_at"], Some("\"2026-01-01T00:00:00+00:00\""), "created_at"),
            (vec!["created_at"], Some("\"2026-01-01T00:00:00.1234567Z\""), "created_at"),
            (vec!["created_at"], Some("\"2026-02-30T00:00:00Z\""), "created_at"),
            (vec!["created_at"], Some("\"2026-01-01T01:00:00Z\""), "created_at"),
            (vec!["run_id"], Some("\"00000000-0000-4000-8000-00000000000A\""), "run_id"),
            (vec!["samples", "0", "token_sha"], Some("\"0123456789AB\""), "samples token_sha"),
            (vec!["hardware", "gpu_count"], Some("1"), "hardware.gpu_count"),
            (vec!["samples", "0", "temperature"], Some("1.0"), "samples must belong"),
            (vec!["samples", "0", "completion_tokens"], Some("3"), "samples delivery_tps"),
            (vec!["schema_version"], Some("2"), "schema_version"),
            (vec!["samples"], Some("[]"), "samples must hold"),
            (vec!["samples", "0", "prompt_tokens"], Some("false"), "samples prompt_tokens"),
            (vec!["samples", "1", "fixture_id"], Some("\"code\""), "samples must not repeat"),
            (vec!["samples", "0", "repeat"], Some("-1"), "only a failed warm-up"),
            (vec!["samples", "0", "cached_tokens"], Some("25"), "samples cached_tokens"),
            (vec!["samples", "0", "delivery_seconds"], Some("0.301"), "samples delivery_tps"),
            (vec!["settings", "tokens"], Some("true"), "settings.tokens"),
            (vec!["model", "family"], Some("\"<script>alert(1)</script>\""), "model.family"),
        ];
        for (path, text, field) in mutations {
            let mut v = valid();
            set(&mut v, &path, text);
            let mut why = String::new();
            assert!(
                !check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why),
                "mutation of {} passed",
                path[path.len() - 1]
            );
            assert!(why.starts_with(field), "{why} !starts_with {field}");
        }
    }

    /// Upstream: `benchmark_receipt_test.zig:280  test "positive controls pass the publish rules"`.
    #[test]
    fn positive_controls_pass_the_publish_rules() {
        let passes: Vec<(Vec<&str>, Option<&str>)> = vec![
            (vec!["runtime", "python_version"], Some("\"unknown\"")),
            (vec!["runtime", "dependencies"], Some("{\"driver\": \"580.65.06\"}")),
            (vec!["created_at"], Some("\"2026-01-01T00:00:00.123456Z\"")),
            (vec!["settings", "tokens"], Some("4.0")),
            (vec!["samples", "0", "token_sha"], Some("null")),
        ];
        for (path, text) in passes {
            let mut v = valid();
            set(&mut v, &path, text);
            let mut why = String::new();
            assert!(check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why), "positive control failed: {why}");
        }
    }

    /// Upstream: `benchmark_receipt_test.zig:299  test "a local checkpoint and
    /// an over-budget sample save, and publishing refuses them before any network"`.
    #[test]
    fn a_local_checkpoint_and_an_over_budget_sample_save_and_publishing_refuses_them_before_any_network() {
        let mut why = String::new();
        let mut local = valid();
        set(&mut local, &["model", "repo_id"], Some("null"));
        set(&mut local, &["model", "local"], Some("true"));
        assert!(check::receipt(&local, check::Mode::Save, NOW_MS, &mut why));
        assert!(!check::receipt(&local, check::Mode::Publish, NOW_MS, &mut why));
        assert_eq!(why, check::LOCAL_LABEL);
        let mut over = valid();
        set(&mut over, &["samples", "0", "status"], Some("\"error\""));
        set(&mut over, &["samples", "0", "error_code"], Some("\"token_count_mismatch\""));
        set(&mut over, &["samples", "0", "completion_tokens"], Some("5"));
        set(&mut over, &["samples", "0", "delivery_tps"], Some("null"));
        assert!(check::receipt(&over, check::Mode::Save, NOW_MS, &mut why));
        assert!(!check::receipt(&over, check::Mode::Publish, NOW_MS, &mut why));
        assert_eq!(why, check::OVER_BUDGET);
    }

    /// Upstream: `benchmark_receipt_test.zig:327  test "a rocm receipt on linux
    /// saves but never publishes; rocm on macos fails both modes"`.
    #[test]
    fn a_rocm_receipt_on_linux_saves_but_never_publishes_rocm_on_macos_fails_both_modes() {
        let mut why = String::new();
        let mut v = valid();
        set(&mut v, &["runtime", "backend"], Some("\"rocm\""));
        assert!(check::receipt(&v, check::Mode::Save, NOW_MS, &mut why));
        assert!(!check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why));
        assert_eq!(why, check::ROCM_LOCAL);
        set(&mut v, &["runtime", "platform"], Some("\"macos\""));
        assert!(!check::receipt(&v, check::Mode::Save, NOW_MS, &mut why));
        assert_eq!(why, "runtime.backend and platform must be mlx on macos, or cuda or rocm on linux");
        assert!(!check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why));
        assert_eq!(why, "runtime.backend and platform must be mlx on macos or cuda on linux");
        let mut cuda_on_mac = valid();
        set(&mut cuda_on_mac, &["runtime", "platform"], Some("\"macos\""));
        assert!(!check::receipt(&cuda_on_mac, check::Mode::Save, NOW_MS, &mut why));
    }

    /// Upstream: `benchmark_receipt_test.zig:350  test "a receipt path is
    /// checked before a run: a directory name is refused, its directory is
    /// made, a file fits, nothing is left"`.
    #[test]
    fn a_receipt_path_is_checked_before_a_run() {
        let root = tmp_dir("writable");
        let mut problem = String::new();
        let sub = root.join("new").join("sub");
        assert!(writable(&sub.join("run.json"), &mut problem));
        assert_eq!(std::fs::read_dir(&sub).unwrap().count(), 0);
        let blocker = root.join("blocker");
        std::fs::write(&blocker, b"").unwrap();
        assert!(!writable(&blocker.join("run.json"), &mut problem));
        assert_eq!(problem, format!("Could not create the receipt directory {}", blocker.display()));
        assert!(!writable(&sub, &mut problem));
        assert_eq!(problem, format!("Could not save the benchmark receipt to {}", sub.display()));
        let unmade = root.join("unmade").join("dir");
        for suffix in ["/", "/.", "/.."] {
            let named = format!("{}{suffix}", unmade.display());
            assert!(!writable(Path::new(&named), &mut problem));
            assert_eq!(problem, format!("Could not save the benchmark receipt to {named}"));
        }
        assert!(!root.join("unmade").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = root.join("locked");
            std::fs::create_dir_all(&locked).unwrap();
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o500)).unwrap();
            let inside = locked.join("run.json");
            assert!(!writable(&inside, &mut problem));
            assert_eq!(problem, format!("Could not save the benchmark receipt to {}", inside.display()));
            let _ = std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o700));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_receipt_test.zig:391  test "issue 969 v2: legacy
    /// receipts retain v1 completion and ranking partitions"`.
    #[test]
    fn issue_969_v2_legacy_receipts_retain_v1_completion_and_ranking_partitions() {
        let old: Value = crate::json_parse::parse(V1.as_bytes()).expect("parse");
        let mut why = String::new();
        assert!(check::receipt(&old, check::Mode::Save, NOW_MS, &mut why));
        assert_eq!(benchmark_suite::receipt_cells(&old).unwrap()[0].protocol, benchmark_suite::LEGACY_ID);
        let mut v = valid();
        set(&mut v, &["settings", "tokens"], Some("256"));
        set(&mut v, &["settings", "temperatures"], Some("[1.0]"));
        for i in ["0", "1"] {
            set(&mut v, &["samples", i, "temperature"], Some("1.0"));
            set(&mut v, &["samples", i, "completion_tokens"], Some("177"));
            set(&mut v, &["samples", i, "delivery_seconds"], Some("1.0"));
            set(&mut v, &["samples", i, "delivery_tps"], Some("176.0"));
            set(&mut v, &["samples", i, "finish_reason"], Some("\"stop\""));
        }
        assert!(check::receipt(&v, check::Mode::Publish, NOW_MS, &mut why));
        let cs = benchmark_suite::receipt_cells(&v).unwrap();
        assert_eq!(cs[0].protocol, benchmark_suite::ID);
        assert!(cs[0].complete && cs[0].delivery == Some(176.0));
        set(&mut v, &["suite", "id"], Some("\"community-v1\""));
        assert!(!check::receipt(&v, check::Mode::Save, NOW_MS, &mut why));
        set(
            &mut v,
            &["suite", "sha256"],
            Some(&format!("\"{}\"", benchmark_suite::LEGACY_SHA256_HEX)),
        );
        set(&mut v, &["settings", "kv_cache"], None);
        for i in ["0", "1"] {
            set(&mut v, &["samples", i, "finish_reason"], None);
            set(&mut v, &["samples", i, "route"], None);
        }
        assert!(!check::receipt(&v, check::Mode::Save, NOW_MS, &mut why));
        assert!(why.contains("protocol-complete"), "{why}");
    }

    /// Upstream: `benchmark_receipt_test.zig:433  test "the receipt names the
    /// cache format a managed run used and leaves an attached run's unknown"`.
    #[test]
    fn the_receipt_names_the_cache_format_a_managed_run_used_and_leaves_an_attached_runs_unknown() {
        let mut why = String::new();
        let attached = valid();
        assert!(attached.get("settings").and_then(|s| s.get("kv_cache")).unwrap().is_null());
        assert!(check::receipt(&attached, check::Mode::Save, NOW_MS, &mut why));
        let mut attached = attached;
        set(&mut attached, &["settings", "kv_cache"], Some("\"bf16\""));
        assert!(!check::receipt(&attached, check::Mode::Save, NOW_MS, &mut why));
        assert!(why.starts_with("settings.kv_cache"));
        let mut managed = valid();
        set(&mut managed, &["settings", "managed"], Some("true"));
        assert!(!check::receipt(&managed, check::Mode::Save, NOW_MS, &mut why));
        assert!(why.starts_with("settings.kv_cache"));
        set(&mut managed, &["settings", "kv_cache"], Some("\"fp8\""));
        assert!(check::receipt(&managed, check::Mode::Save, NOW_MS, &mut why));
        set(&mut managed, &["settings", "kv_cache"], Some("\"fp4\""));
        assert!(!check::receipt(&managed, check::Mode::Save, NOW_MS, &mut why));
        assert!(why.starts_with("settings.kv_cache"));
    }

    /// Upstream: `benchmark_receipt_test.zig:461  test "thinking benchmark:
    /// server-default samples save locally and cannot publish"`.
    #[test]
    fn thinking_benchmark_server_default_samples_save_locally_and_cannot_publish() {
        let mut value = valid();
        value
            .get_mut("settings")
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert("thinking_mode".into(), Value::String("server_default".into()));
        let mut why = String::new();
        assert!(check::receipt(&value, check::Mode::Save, NOW_MS, &mut why));
        assert!(!check::receipt(&value, check::Mode::Publish, NOW_MS, &mut why));
        assert_eq!(why, check::THINKING_LOCAL);
        for cell in benchmark_suite::receipt_cells(&value).unwrap() {
            assert!(!cell.protocol_complete);
        }
    }
}
