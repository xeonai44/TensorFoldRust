//! The versioned community suite: fixtures, digest, statuses, error codes, the
//! sample record and per-cell medians.
//!
//! Port of `zig/src/server/benchmark_suite.zig` (311 lines).

use serde_json::Value;

/// Upstream: `benchmark_suite.zig:6  pub const legacy_id`.
pub const LEGACY_ID: &str = "community-v1";
/// Upstream: `benchmark_suite.zig:7  pub const legacy_sha256_hex`.
pub const LEGACY_SHA256_HEX: &str =
    "9bb717da00666b90b4006174abd9ed46108affc37456b43c64a224a9c938d5be";
/// Upstream: `benchmark_suite.zig:8  pub const id`.
pub const ID: &str = "community-v2";
/// Upstream: `benchmark_suite.zig:9  pub const sha256_hex`.
pub const SHA256_HEX: &str =
    "51136f5d6775b2ff427834c6b1038b584de27e0a267cfc088ff2694ea069dcdc";
/// Upstream: `benchmark_suite.zig:10  pub const seed_base`.
pub const SEED_BASE: u32 = 1234;
/// Upstream: `benchmark_suite.zig:11  pub const standard_reps`.
pub const STANDARD_REPS: i64 = 5;

/// ``tensorfold benchmark suites``: the manifest and its digest as ``json.dumps(indent=2)`` writes them.
///
/// Upstream: `benchmark_suite.zig:14  pub const suites_text`.
pub const SUITES_TEXT: &str = r#"{
  "id": "community-v2",
  "fixtures": [
    {
      "id": "code",
      "kind": "completion",
      "prompt": "Write a short Python function that computes the Fibonacci sequence and explain it."
    },
    {
      "id": "chat",
      "kind": "chat",
      "prompt": "Explain how matrix multiplication uses a GPU in plain English, then give a small numerical example."
    }
  ],
  "max_tokens": 256,
  "repetitions": 5,
  "warmups_per_cell": 1,
  "temperatures": [
    1.0,
    0.0
  ],
  "seed_base": 1234,
  "sampled_top_k": 20,
  "sampled_top_p": 0.95,
  "thinking": false,
  "ignore_eos": false,
  "concurrency": 1,
  "delivery_rate": "completion_tokens_minus_one_over_first_to_last_nonempty_sse_delivery",
  "min_sampled_stop_tokens": 128,
  "code_route": "completion_unless_chat_only_declared",
  "sample_route": "record_v1_api_path",
  "sha256": "51136f5d6775b2ff427834c6b1038b584de27e0a267cfc088ff2694ea069dcdc"
}
"#;

/// Upstream: `benchmark_suite.zig:50  pub const Fixture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fixture {
    pub id: &'static str,
    pub chat: bool,
    pub prompt: &'static str,
}

/// Upstream: `benchmark_suite.zig:52  pub const fixtures`.
pub const FIXTURES: [Fixture; 2] = [
    Fixture {
        id: "code",
        chat: false,
        prompt: "Write a short Python function that computes the Fibonacci sequence and explain it.",
    },
    Fixture {
        id: "chat",
        chat: true,
        prompt: "Explain how matrix multiplication uses a GPU in plain English, then give a small numerical example.",
    },
];

/// The v1 fixture remains raw; v2 accepts only an explicit chat-only declaration.
///
/// Upstream: `benchmark_suite.zig:58  pub fn requestFixture`.
pub fn request_fixture(protocol_id: &str, fixture: Fixture, chat_only: bool) -> Fixture {
    let mut out = fixture;
    if protocol_id == ID && chat_only && fixture.id == "code" {
        out.chat = true;
    }
    out
}

/// Upstream: `benchmark_suite.zig:64  pub fn route`.
pub fn route(fixture: Fixture) -> &'static str {
    if fixture.chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    }
}

/// Upstream: `benchmark_suite.zig:68  pub const Status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    EarlyEos,
    Error,
    Unmeasured,
}

impl Status {
    /// Upstream's `@tagName(x.status)`.
    pub fn name(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::EarlyEos => "early_eos",
            Status::Error => "error",
            Status::Unmeasured => "unmeasured",
        }
    }
}

/// Upstream: `benchmark_suite.zig:70  pub const ErrorCode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorCode {
    HttpError,
    ConnectionError,
    Timeout,
    Cancelled,
    ServerError,
    InvalidStream,
    TruncatedStream,
    MissingUsage,
    InvalidUsage,
    EmptyOutput,
    UnexpectedFinish,
    TokenCountMismatch,
    UnmeasuredDelivery,
}

impl ErrorCode {
    pub const ALL: [ErrorCode; 13] = [
        ErrorCode::HttpError,
        ErrorCode::ConnectionError,
        ErrorCode::Timeout,
        ErrorCode::Cancelled,
        ErrorCode::ServerError,
        ErrorCode::InvalidStream,
        ErrorCode::TruncatedStream,
        ErrorCode::MissingUsage,
        ErrorCode::InvalidUsage,
        ErrorCode::EmptyOutput,
        ErrorCode::UnexpectedFinish,
        ErrorCode::TokenCountMismatch,
        ErrorCode::UnmeasuredDelivery,
    ];

    /// Upstream's `@tagName`.
    pub fn name(self) -> &'static str {
        match self {
            ErrorCode::HttpError => "http_error",
            ErrorCode::ConnectionError => "connection_error",
            ErrorCode::Timeout => "timeout",
            ErrorCode::Cancelled => "cancelled",
            ErrorCode::ServerError => "server_error",
            ErrorCode::InvalidStream => "invalid_stream",
            ErrorCode::TruncatedStream => "truncated_stream",
            ErrorCode::MissingUsage => "missing_usage",
            ErrorCode::InvalidUsage => "invalid_usage",
            ErrorCode::EmptyOutput => "empty_output",
            ErrorCode::UnexpectedFinish => "unexpected_finish",
            ErrorCode::TokenCountMismatch => "token_count_mismatch",
            ErrorCode::UnmeasuredDelivery => "unmeasured_delivery",
        }
    }

    /// `std.meta.stringToEnum(ErrorCode, code.string)`.
    pub fn parse(s: &str) -> Option<ErrorCode> {
        ErrorCode::ALL.into_iter().find(|c| c.name() == s)
    }
}

/// A reply's ``speculative`` counters: verify rounds, tokens a drafter proposed and tokens the target kept.
///
/// Upstream: `benchmark_suite.zig:112  pub const Drafts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drafts {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
}

/// One attempt as the receipt holds it; nulls are written as null, never left out.
///
/// Upstream: `benchmark_suite.zig:87  pub const Sample`.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub fixture_id: String,
    pub temperature: f64,
    pub repeat: i32,
    pub seed: u32,
    pub status: Status,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub delivery_seconds: Option<f64>,
    pub delivery_tps: Option<f64>,
    pub ttft_seconds: Option<f64>,
    pub end_to_end_seconds: Option<f64>,
    pub server_decode_tps: Option<f64>,
    pub server_decode_seconds: Option<f64>,
    pub prefill_seconds: Option<f64>,
    pub token_sha: Option<String>,
    pub error_code: Option<ErrorCode>,
    pub finish_reason: Option<String>,
    pub route: Option<String>,
    /// The server's draft counters for this attempt; kept in the local draft counts file, never in the receipt.
    pub drafts: Option<Drafts>,
}

impl Sample {
    /// A fresh attempt: the error default and every count null, as upstream's defaults.
    pub fn new(fixture_id: &str, temperature: f64, repeat: i32, seed: u32) -> Sample {
        Sample {
            fixture_id: fixture_id.to_string(),
            temperature,
            repeat,
            seed,
            status: Status::Error,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
            delivery_seconds: None,
            delivery_tps: None,
            ttft_seconds: None,
            end_to_end_seconds: None,
            server_decode_tps: None,
            server_decode_seconds: None,
            prefill_seconds: None,
            token_sha: None,
            error_code: None,
            finish_reason: None,
            route: None,
            drafts: None,
        }
    }
}

/// A cell's medians are set only when every declared repeat is ok.
///
/// Upstream: `benchmark_suite.zig:115  pub const Cell`.
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub fixture_id: String,
    pub temperature: f64,
    pub complete: bool,
    pub protocol_complete: bool,
    pub protocol: String,
    pub delivery: Option<f64>,
    pub ttft: Option<f64>,
}

/// The cells of receipt samples in first-seen order, with medians only for complete cells.
///
/// Upstream: `benchmark_suite.zig:126  pub fn cells`.
pub fn cells(samples: &[Value], expected_reps: i64) -> Vec<Cell> {
    let mut out: Vec<Cell> = Vec::new();
    let mut groups: Vec<Vec<&Value>> = Vec::new();
    for s in samples {
        let f = crate::json::str_or(s.get("fixture_id"));
        let t = number(s.get("temperature")).unwrap_or(0.0);
        let at = match out
            .iter()
            .position(|c| c.fixture_id == f && c.temperature == t)
        {
            Some(i) => i,
            None => {
                out.push(Cell {
                    fixture_id: f.to_string(),
                    temperature: t,
                    complete: false,
                    protocol_complete: false,
                    protocol: ID.to_string(),
                    delivery: None,
                    ttft: None,
                });
                groups.push(Vec::new());
                out.len() - 1
            }
        };
        groups[at].push(s);
    }
    for (cell, group) in out.iter_mut().zip(groups.iter()) {
        cell.complete = complete_cell(group, expected_reps);
        cell.protocol_complete = cell.complete && expected_reps == STANDARD_REPS;
        cell.delivery = median(group, "delivery_tps", cell.complete);
        cell.ttft = median(group, "ttft_seconds", cell.complete);
    }
    out
}

/// Upstream: `benchmark_suite.zig:150  fn completeCell`.
fn complete_cell(group: &[&Value], expected: i64) -> bool {
    if group.len() as i64 != expected {
        return false;
    }
    let mut seen = [false; 32];
    for s in group {
        let Some(r) = s.get("repeat").and_then(crate::json::int64) else {
            return false;
        };
        if r < 0 || r >= expected || r >= seen.len() as i64 || seen[r as usize] {
            return false;
        }
        seen[r as usize] = true;
        if crate::json::str_or(s.get("status")) != "ok" {
            return false;
        }
    }
    true
}

/// Upstream: `benchmark_suite.zig:162  fn median`.
fn median(group: &[&Value], key: &str, complete: bool) -> Option<f64> {
    if !complete {
        return None;
    }
    let mut values: Vec<f64> = Vec::new();
    for s in group {
        let Some(r) = s.get("repeat").and_then(crate::json::int64) else {
            continue;
        };
        if r < 0 {
            continue;
        }
        let v = number(s.get(key))?;
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        values.push(v);
    }
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    })
}

/// A JSON number (bools excluded), as Python's ``isinstance(v, (int, float))`` sees it.
///
/// Upstream: `benchmark_suite.zig:179  pub fn number`.
pub fn number(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Python's ``format(x, "g")``: six significant digits, trailing zeros dropped.
///
/// Upstream: `benchmark_suite.zig:188  pub fn fmtG`.
pub fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let sci = format!("{x:.5e}");
    let Some((mantissa, exp_text)) = sci.split_once('e') else {
        return "?".into();
    };
    let Ok(exp) = exp_text.parse::<i32>() else {
        return "?".into();
    };
    if !(-4..6).contains(&exp) {
        let mantissa = trim_zeros(mantissa);
        let mag = exp.unsigned_abs();
        return format!(
            "{mantissa}e{}{mag:02}",
            if exp < 0 { '-' } else { '+' }
        );
    }
    let decimals = (5 - exp) as usize;
    let fixed = format!("{x:.decimals$}");
    trim_zeros(&fixed).to_string()
}

/// Upstream: `benchmark_suite.zig:205  fn trimZeros`.
fn trim_zeros(s: &str) -> &str {
    if !s.contains('.') {
        return s;
    }
    let t = s.trim_end_matches('0');
    if let Some(stripped) = t.strip_suffix('.') {
        stripped
    } else {
        t
    }
}

/// Every object's keys in byte order, as ``sort_keys=True`` writes them.
///
/// Upstream: `benchmark_suite.zig:212  pub fn sortKeys`.
pub fn sort_keys(v: &mut Value) {
    match v {
        Value::Object(o) => {
            o.sort_keys();
            for item in o.values_mut() {
                sort_keys(item);
            }
        }
        Value::Array(items) => {
            for item in items {
                sort_keys(item);
            }
        }
        _ => {}
    }
}

/// The manifest digest: sorted keys, compact separators, non-ASCII kept.
///
/// Upstream: `benchmark_suite.zig:230  fn manifestDigest`.
#[cfg(test)]
fn manifest_digest(manifest: &mut Value) -> [u8; 64] {
    sort_keys(manifest);
    let bytes = crate::json::stringify(
        manifest,
        &crate::json_write::Options {
            ascii: false,
            compact: true,
        },
    );
    use sha2::Digest as _;
    let digest = sha2::Sha256::digest(bytes.as_bytes());
    let mut out = [0u8; 64];
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for (i, b) in digest.iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0xf) as usize];
    }
    out
}

/// A ranking partition is a recognized manifest, never a label supplied without its digest.
///
/// Upstream: `benchmark_suite.zig:293  pub fn protocol`.
pub fn protocol(v: &Value) -> Option<&'static str> {
    let sid = crate::json::str_or(v.get("id"));
    let digest = crate::json::str_or(v.get("sha256"));
    if sid == ID && digest == SHA256_HEX {
        return Some(ID);
    }
    if sid == LEGACY_ID && digest == LEGACY_SHA256_HEX {
        return Some(LEGACY_ID);
    }
    None
}

/// The receipt's suite is not a recognized community protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnknownProtocol;

/// Cells retain their receipt's protocol so callers cannot present old results as new ones.
///
/// Upstream: `benchmark_suite.zig:302  pub fn receiptCells`.
pub fn receipt_cells(v: &Value) -> Result<Vec<Cell>, UnknownProtocol> {
    let sid = v
        .get("suite")
        .and_then(protocol)
        .ok_or(UnknownProtocol)?;
    let stg = v.get("settings").ok_or(UnknownProtocol)?;
    let samples = v.get("samples").and_then(Value::as_array).ok_or(UnknownProtocol)?;
    let expected = number(stg.get("repetitions")).ok_or(UnknownProtocol)?;
    let mut out = cells(samples, expected as i64);
    for c in &mut out {
        c.protocol = sid.to_string();
        if crate::json::get(stg, "thinking_mode").is_some() {
            c.protocol_complete = false;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `benchmark_stop_test.zig:9  test "the production modules
    /// import no test fake"`.
    #[test]
    fn the_production_modules_import_no_test_fake() {
        for source in [
            include_str!("benchmark_stop.rs"),
            include_str!("benchmark_stream.rs"),
            include_str!("benchmark_sse.rs"),
            include_str!("benchmark_receipt.rs"),
            include_str!("benchmark_check.rs"),
            include_str!("benchmark_suite.rs"),
        ] {
            let needle = concat!("benchmark", "_fake");
            let production = source.split("#[cfg(test)]").next().unwrap_or(source);
            assert!(!production.contains(needle));
        }
    }

    /// Upstream: `benchmark_suite.zig:238  test "the suites text
    /// re-derives the pinned manifest digest and its own sha256 field"`.
    #[test]
    fn the_suites_text_re_derives_the_pinned_manifest_digest_and_its_own_sha256_field() {
        let mut v: Value = crate::json_parse::parse(SUITES_TEXT.as_bytes()).expect("parse");
        assert_eq!(
            v.get("sha256").and_then(Value::as_str),
            Some(SHA256_HEX)
        );
        assert!(v.as_object_mut().unwrap().shift_remove("sha256").is_some());
        sort_keys(&mut v);
        let digest = manifest_digest(&mut v);
        assert_eq!(std::str::from_utf8(&digest).unwrap(), SHA256_HEX);
        let fixtures = v.get("fixtures").and_then(Value::as_array).unwrap();
        for (f, m) in FIXTURES.iter().zip(fixtures) {
            assert_eq!(m.get("id").and_then(Value::as_str), Some(f.id));
            assert_eq!(m.get("prompt").and_then(Value::as_str), Some(f.prompt));
            assert_eq!(
                f.chat,
                m.get("kind").and_then(Value::as_str) == Some("chat")
            );
        }
    }

    /// Upstream: `benchmark_suite.zig:254  test "negative control: integer
    /// temperatures give another manifest digest"`.
    #[test]
    fn negative_control_integer_temperatures_give_another_manifest_digest() {
        let mut v: Value = crate::json_parse::parse(SUITES_TEXT.as_bytes()).expect("parse");
        v.as_object_mut().unwrap().shift_remove("sha256");
        let temps = v.get_mut("temperatures").and_then(Value::as_array_mut).unwrap();
        temps[0] = json!(1);
        temps[1] = json!(0);
        let digest = manifest_digest(&mut v);
        assert_ne!(std::str::from_utf8(&digest).unwrap(), SHA256_HEX);
    }

    /// Upstream: `benchmark_suite.zig:266  test "cells need every repeat ok,
    /// and a kept failed warm-up makes a cell incomplete"`.
    #[test]
    fn cells_need_every_repeat_ok_and_a_kept_failed_warm_up_makes_a_cell_incomplete() {
        let mut text = String::from("[{\"fixture_id\": \"code\", \"temperature\": 0.0, \"repeat\": -1, \"status\": \"error\", \"delivery_tps\": null, \"ttft_seconds\": null}");
        for r in 0..5 {
            text.push_str(&format!(
                ", {{\"fixture_id\": \"code\", \"temperature\": 0.0, \"repeat\": {r}, \"status\": \"ok\", \"delivery_tps\": {}.0, \"ttft_seconds\": 0.5}}",
                r + 1
            ));
        }
        for r in 0..5 {
            text.push_str(&format!(
                ", {{\"fixture_id\": \"chat\", \"temperature\": 0, \"repeat\": {r}, \"status\": \"ok\", \"delivery_tps\": {}.0, \"ttft_seconds\": 0.25}}",
                r + 1
            ));
        }
        text.push(']');
        let parsed: Value = crate::json_parse::parse(text.as_bytes()).expect("parse");
        let samples = parsed.as_array().unwrap();
        let got = cells(samples, 5);
        assert_eq!(got.len(), 2);
        assert!(!got[0].complete && got[0].delivery.is_none());
        assert!(got[1].protocol_complete);
        assert_eq!(got[1].delivery, Some(3.0));
        assert_eq!(got[1].ttft, Some(0.25));
        let custom = cells(&samples[6..7], 1);
        assert!(custom[0].complete && !custom[0].protocol_complete && custom[0].delivery == Some(1.0));
    }

    /// Upstream: `benchmark_suite.zig:286  test "temperatures print as
    /// Python's g format"`.
    #[test]
    fn temperatures_print_as_pythons_g_format() {
        for (x, want) in [
            (1.0, "1"),
            (0.0, "0"),
            (0.95, "0.95"),
            (1.2345678, "1.23457"),
            (0.00001, "1e-05"),
            (2.0, "2"),
        ] {
            assert_eq!(fmt_g(x), want, "{x}");
        }
    }
}
