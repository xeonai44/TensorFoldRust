//! Explicit read-only graph audit options (upstream `slide_audit.zig:12
//! Options` / `:15 options`), split from the server-driven run.
//!
//! Port of `zig/src/server/slide_audit.zig` (92 lines) for option parsing
//! and its test; `run`/`serve` ride the engine's `audit` learn request in
//! the route tranche.

use crate::slide_audit_report::{DEFAULT_THRESHOLD, Error as ReportError};

/// Upstream `slide_audit.zig:12 Options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub threshold: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            threshold: DEFAULT_THRESHOLD,
        }
    }
}

/// Upstream `error.BadAuditOptions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditError {
    BadAuditOptions,
    BadAudit,
    AuditTooLarge,
    AuditUnsupported,
    AuditUnavailable,
    AuditNonfinite,
}

impl AuditError {
    pub fn name(self) -> &'static str {
        match self {
            AuditError::BadAuditOptions => "BadAuditOptions",
            AuditError::BadAudit => "BadAudit",
            AuditError::AuditTooLarge => "AuditTooLarge",
            AuditError::AuditUnsupported => "AuditUnsupported",
            AuditError::AuditUnavailable => "AuditUnavailable",
            AuditError::AuditNonfinite => "AuditNonfinite",
        }
    }
}

impl From<ReportError> for AuditError {
    fn from(e: ReportError) -> AuditError {
        match e {
            ReportError::BadAudit => AuditError::BadAudit,
            ReportError::AuditNonfinite => AuditError::AuditNonfinite,
        }
    }
}

/// Only `audit=1` requests work; malformed values and duplicate audit
/// options are refused (upstream `slide_audit.zig:15 options`).
pub fn options(path: &str) -> Result<Option<Options>, AuditError> {
    let Some(q) = path.find('?') else {
        return Ok(None);
    };
    let mut audit = false;
    let mut out = Options::default();
    let mut threshold = false;
    for part in path[q + 1..].split('&') {
        if let Some(_rest) = part.strip_prefix("audit=") {
            if audit || part != "audit=1" {
                return Err(AuditError::BadAuditOptions);
            }
            audit = true;
        } else if let Some(rest) = part.strip_prefix("threshold=") {
            if threshold {
                return Err(AuditError::BadAuditOptions);
            }
            threshold = true;
            let Ok(v) = rest.parse::<f64>() else {
                return Err(AuditError::BadAuditOptions);
            };
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(AuditError::BadAuditOptions);
            }
            out.threshold = v;
        }
    }
    if threshold && !audit {
        return Err(AuditError::BadAuditOptions);
    }
    Ok(if audit { Some(out) } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_audit.zig` "audit request: explicit activation, finite
    /// threshold and duplicate rejection".
    #[test]
    fn audit_request_explicit_activation_finite_threshold_and_duplicate_rejection() {
        assert_eq!(options("/v1/slide/graph"), Ok(None));
        assert_eq!(
            options("/v1/slide/graph?audit=1").unwrap().unwrap().threshold,
            0.01
        );
        assert_eq!(
            options("/v1/slide/graph?audit=1&threshold=0.2")
                .unwrap()
                .unwrap()
                .threshold,
            0.2
        );
        for q in [
            "/?audit=0",
            "/?audit=1&audit=1",
            "/?threshold=0.1",
            "/?audit=1&threshold=nan",
            "/?audit=1&threshold=2",
        ] {
            assert_eq!(options(q), Err(AuditError::BadAuditOptions), "{q}");
        }
    }
}
