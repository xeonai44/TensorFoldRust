//! `tensorfold slide audit`: explicitly request a read-only pocket audit
//! from a running --slide server.
//!
//! Port of `zig/src/server/slide_audit_cli.zig` (115 lines): the option
//! parser and the human display; the HTTP client main lives in the CLI
//! binary (its stream helper is ported elsewhere).

use serde_json::Value;

pub const USAGE: &str =
    "usage: tensorfold slide audit [--server URL] [--threshold RATE] [--key-stdin] [--json]\n";

/// Upstream `slide_audit_cli.zig:8 Options`.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub server: String,
    pub threshold: f64,
    pub key_stdin: bool,
    pub json: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            server: "http://127.0.0.1:8080".to_string(),
            threshold: 0.01,
            key_stdin: false,
            json: false,
        }
    }
}

/// Upstream `error.AuditUsage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageError {
    AuditUsage,
    BadAudit,
}

/// A credential-free http(s) URL with a host (upstream `stream.splitUrl`
/// used by the parser).
fn split_url(url: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    if scheme != "http" && scheme != "https" {
        return None;
    }
    if rest.is_empty() || rest.contains(['?', '#', '@']) {
        return None;
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains(':') && authority.ends_with(':') {
        return None;
    }
    Some((authority, path))
}

/// Upstream `slide_audit_cli.zig:10 parse`.
pub fn parse(args: &[String]) -> Result<Options, UsageError> {
    let mut o = Options::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            o.json = true;
        } else if arg == "--key-stdin" {
            o.key_stdin = true;
        } else if arg == "--server" || arg == "--threshold" {
            i += 1;
            if i == args.len() {
                return Err(UsageError::AuditUsage);
            }
            if arg == "--server" {
                o.server = args[i].clone();
            } else {
                o.threshold = args[i]
                    .parse::<f64>()
                    .map_err(|_| UsageError::AuditUsage)?;
            }
        } else {
            return Err(UsageError::AuditUsage);
        }
        i += 1;
    }
    if split_url(&o.server).is_none() || !o.threshold.is_finite() || !(0.0..=1.0).contains(&o.threshold)
    {
        return Err(UsageError::AuditUsage);
    }
    Ok(o)
}

fn int_field(v: &Value, key: &str) -> Option<i64> {
    v.get(key).and_then(Value::as_i64)
}

/// The human report display (upstream `slide_audit_cli.zig:75 display`).
pub fn display(audit: &Value) -> Result<String, UsageError> {
    let mut w = String::new();
    let facts = audit
        .get("facts")
        .and_then(Value::as_array)
        .ok_or(UsageError::BadAudit)?;
    let threshold = audit
        .get("off_subject_threshold")
        .and_then(Value::as_f64)
        .ok_or(UsageError::BadAudit)?;
    let floor = audit
        .get("activation_floor")
        .and_then(Value::as_f64)
        .ok_or(UsageError::BadAudit)?;
    w.push_str(&format!(
        "Pocket audit ({}), read-only; off-subject threshold {:.4}, activation floor {:.6}\n",
        audit.get("version").and_then(Value::as_str).unwrap_or(""),
        threshold,
        floor
    ));
    for f in facts {
        w.push_str(&format!(
            "Fact {}, subject: {}\n",
            int_field(f, "id").unwrap_or(0),
            f.get("subject").and_then(Value::as_str).unwrap_or("")
        ));
        let neurons = f
            .get("neurons")
            .and_then(Value::as_array)
            .ok_or(UsageError::BadAudit)?;
        for n in neurons {
            let rate = n.get("off_subject").ok_or(UsageError::BadAudit)?;
            let flag = n.get("flagged").ok_or(UsageError::BadAudit)?;
            w.push_str(&format!(
                "  L{} neuron {} ({}): {}/{} off-subject ({:.4}) {}\n",
                int_field(n, "layer").unwrap_or(0),
                int_field(n, "neuron").unwrap_or(0),
                n.get("key").and_then(Value::as_str).unwrap_or(""),
                int_field(rate, "fired").unwrap_or(0),
                int_field(rate, "prompts").unwrap_or(0),
                rate.get("rate").and_then(Value::as_f64).unwrap_or(0.0),
                if flag.as_bool() == Some(true) {
                    "FLAG"
                } else {
                    ""
                }
            ));
            let cohorts = n.get("cohorts").ok_or(UsageError::BadAudit)?;
            for name in ["own", "subject", "other", "general"] {
                let group = cohorts.get(name).ok_or(UsageError::BadAudit)?;
                let count = int_field(group, "prompts").unwrap_or(0);
                w.push_str(&format!(
                    "    {name}: {}/{}{}\n",
                    int_field(group, "fired").unwrap_or(0),
                    count,
                    if count == 0 { " (unchecked)" } else { "" }
                ));
            }
            let top = n
                .get("strongest_off_subject")
                .and_then(Value::as_array)
                .ok_or(UsageError::BadAudit)?;
            for p in top {
                w.push_str(&format!(
                    "    {}: {} (activation {:.6}, row {})\n",
                    p.get("cohort").and_then(Value::as_str).unwrap_or(""),
                    p.get("prompt").and_then(Value::as_str).unwrap_or(""),
                    p.get("activation").and_then(Value::as_f64).unwrap_or(0.0),
                    int_field(p, "row").unwrap_or(0)
                ));
            }
        }
    }
    Ok(w)
}


/// A minimal HTTP GET over std's TCP socket (upstream `benchmark_stream.fetch`
/// for the audit's local http:// server). https and proxies are outside
/// this path; the CLI binary uses its own client for those.
fn fetch_http(
    server: &str,
    path: &str,
    token: Option<&str>,
) -> Result<(u16, String), String> {
    let Some((host, rest)) = split_url(server) else {
        return Err("BadServer".into());
    };
    let port = rest
        .split_once(':')
        .and_then(|(_, p)| p.parse::<u16>().ok())
        .unwrap_or(80);
    let addr = if rest.contains(':') {
        rest.to_string()
    } else {
        format!("{rest}:80")
    };
    let _ = host;
    use std::io::{Read, Write};
    let mut stream =
        std::net::TcpStream::connect(&addr).map_err(|e| e.to_string())?;
    let mut req = format!(
        "GET {path} HTTP/1.1\r\nHost: {rest}\r\nConnection: close\r\nAccept: application/json\r\n"
    );
    if let Some(t) = token {
        req.push_str(&format!("Authorization: Bearer {t}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => bytes.extend_from_slice(&buf[..n]),
            Err(e) => return Err(e.to_string()),
        }
    }
    let text = String::from_utf8_lossy(&bytes).to_string();
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return Err("BadResponse".into());
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let chunked = head
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body = if chunked {
        decode_chunked(body).unwrap_or_else(|| body.to_string())
    } else {
        body.to_string()
    };
    let _ = port;
    Ok((status, body))
}

fn decode_chunked(body: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = body;
    loop {
        let (line, after) = rest.split_once("\r\n")?;
        let size = usize::from_str_radix(line.split(';').next()?.trim(), 16).ok()?;
        if size == 0 {
            return Some(out);
        }
        if after.len() < size + 2 {
            return None;
        }
        out.push_str(&after[..size]);
        rest = &after[size + 2..];
    }
}

/// The parsed command's action (upstream `main`).
#[allow(clippy::type_complexity)]
pub fn main_with(
    args: &[String],
    key_stdin: Option<&str>,
    out: &mut dyn std::io::Write,
    fetch: &dyn Fn(&str, &str, Option<&str>) -> Result<(u16, String), String>,
) -> i32 {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        let _ = out.write_all(USAGE.as_bytes());
        return 0;
    }
    let o = match parse(args) {
        Ok(o) => o,
        Err(_) => {
            eprint!("{USAGE}");
            return 2;
        }
    };
    let mut token: Option<String> = None;
    if o.key_stdin {
        let Some(raw) = key_stdin else {
            return 2;
        };
        let key = raw.trim_matches([' ', '\t', '\r', '\n']);
        if key.is_empty() || key.len() > 256 || key.contains(['\r', '\n']) {
            return 2;
        }
        token = Some(key.to_string());
    }
    let base = o.server.trim_end_matches('/');
    let suffix = if base.ends_with("/v1") {
        "/slide/graph"
    } else {
        "/v1/slide/graph"
    };
    let path = format!("{suffix}?audit=1&threshold={}", o.threshold);
    let (status, body) = match fetch(base, &path, token.as_deref()) {
        Ok(r) => r,
        Err(_) => {
            eprintln!("tensorfold: pocket audit failed (HTTP 0, ConnectionFailed); server must support pockets and --slide");
            return 1;
        }
    };
    if status != 200 {
        eprintln!(
            "tensorfold: pocket audit failed (HTTP {status}, None); server must support pockets and --slide"
        );
        return 1;
    }
    let Ok(root) = serde_json::from_str::<Value>(&body) else {
        return 1;
    };
    let Some(audit) = root.get("audit") else {
        return 1;
    };
    let text = if o.json {
        format!(
            "{}\n",
            serde_json::to_string(audit).unwrap_or_else(|_| "null".into())
        )
    } else {
        match display(audit) {
            Ok(t) => t,
            Err(_) => return 1,
        }
    };
    if out.write_all(text.as_bytes()).is_err() {
        return 1;
    }
    let _ = out.flush();
    0
}

/// `tensorfold slide audit` (upstream `slide_audit_cli.zig:30 main`): the
/// port reads stdin directly and fetches over HTTP/1.1.
pub fn main(args: &[String]) -> i32 {
    let key = if args.iter().any(|a| a == "--key-stdin") {
        use std::io::Read;
        let mut buf = String::new();
        let _ = std::io::stdin().take(4096).read_to_string(&mut buf);
        Some(buf)
    } else {
        None
    };
    let mut out = std::io::stdout();
    main_with(args, key.as_deref(), &mut out, &fetch_http)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_audit_cli.zig` "audit CLI: bounded threshold,
    /// authenticated input option and credential-free URL".
    #[test]
    fn audit_cli_bounded_threshold_authenticated_input_option_and_credential_free_url() {
        let o = parse(&[
            "--server".into(),
            "http://127.0.0.1:8080".into(),
            "--threshold".into(),
            "0.2".into(),
            "--json".into(),
            "--key-stdin".into(),
        ])
        .unwrap();
        assert!(o.json && o.key_stdin && o.threshold == 0.2);
        for argv in [
            vec!["--server".to_string()],
            vec!["--server".to_string(), "http://user:password@localhost".to_string()],
            vec!["--threshold".to_string(), "nan".to_string()],
            vec!["--threshold".to_string(), "-0.1".to_string()],
            vec!["--bogus".to_string()],
        ] {
            assert_eq!(parse(&argv), Err(UsageError::AuditUsage), "{argv:?}");
        }
    }

    /// Port-added: the CLI main prints help, errors on bad args, and with a
    /// fake fetch prints the audit JSON or human report.
    #[test]
    fn audit_cli_main_help_errors_and_audit_report() {
        let mut out: Vec<u8> = Vec::new();
        let no_fetch = |_s: &str, _p: &str, _t: Option<&str>| Ok((200, String::new()));
        assert_eq!(main_with(&["--help".into()], None, &mut out, &no_fetch), 0);
        assert!(String::from_utf8_lossy(&out).starts_with("usage: tensorfold slide audit"));
        let mut err = Vec::new();
        assert_eq!(main_with(&["--bogus".into()], None, &mut err, &no_fetch), 2);
        let audit = serde_json::json!({
            "version": "pocket-audit-v1",
            "off_subject_threshold": 0.01,
            "activation_floor": 0.0001,
            "facts": []
        });
        let body = serde_json::json!({"audit": audit}).to_string();
        let mut out = Vec::new();
        let fetch = move |s: &str, p: &str, t: Option<&str>| {
            assert_eq!(s, "http://127.0.0.1:8080");
            assert_eq!(p, "/v1/slide/graph?audit=1&threshold=0.2");
            assert_eq!(t, Some("sk"));
            Ok((200, body.clone()))
        };
        let args = vec![
            "--server".into(),
            "http://127.0.0.1:8080".into(),
            "--threshold".into(),
            "0.2".into(),
            "--key-stdin".into(),
        ];
        assert_eq!(
            main_with(&args, Some(" sk \n"), &mut out, &fetch),
            0
        );
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Pocket audit (pocket-audit-v1), read-only"));
        assert!(text.contains("off-subject threshold 0.0100"));
        // an HTTP failure exits 1
        let bad = |_: &str, _: &str, _: Option<&str>| Ok((404, String::new()));
        let mut out = Vec::new();
        assert_eq!(
            main_with(&["--server".into(), "http://127.0.0.1:8080".into()], None, &mut out, &bad),
            1
        );
    }
}
