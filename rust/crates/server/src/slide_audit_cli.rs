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
}
