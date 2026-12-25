//! Explicit read-only graph audit options (upstream `slide_audit.zig:12
//! Options` / `:15 options`), split from the server-driven run.
//!
//! Port of `zig/src/server/slide_audit.zig` (92 lines) for option parsing
//! and its test; `run`/`serve` ride the engine's `audit` learn request in
//! the route tranche.

use crate::slide_audit_report::{DEFAULT_THRESHOLD, Error as ReportError};
#[cfg(target_os = "macos")]
use axum::response::IntoResponse;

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
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditError {
    BadAuditOptions,
    BadAudit,
    AuditTooLarge,
    AuditUnsupported,
    AuditUnavailable,
    AuditNonfinite,
    BadGraph,
    AuditPromptTooLong,
    AuditMissingNeuron,
    AuditUnresolved,
    Refused(String),
}

impl AuditError {
    pub fn name(&self) -> &'static str {
        match self {
            AuditError::BadAuditOptions => "BadAuditOptions",
            AuditError::BadAudit => "BadAudit",
            AuditError::AuditTooLarge => "AuditTooLarge",
            AuditError::AuditUnsupported => "AuditUnsupported",
            AuditError::AuditUnavailable => "AuditUnavailable",
            AuditError::AuditNonfinite => "AuditNonfinite",
            AuditError::BadGraph => "BadGraph",
            AuditError::AuditPromptTooLong => "AuditPromptTooLong",
            AuditError::AuditMissingNeuron => "AuditMissingNeuron",
            AuditError::AuditUnresolved => "AuditUnresolved",
            AuditError::Refused(_) => "Refused",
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


// ---------------------------------------------------------------------------
// Read-only graph audit (upstream slide_audit.zig:28 run / :25 serve). The
// teacher lock serializes it beside lessons; the engine learn call carries
// the audit request (servers with an engine whose learner supports audits).
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
pub fn run(
    state: &crate::state::AppState,
    opts: Options,
) -> Result<String, AuditError> {
    use crate::slide_audit_probes as planning;
    use crate::slide_audit_report as report;
    let _teacher = state.teacher.lock().unwrap();
    // Probe support before touching the graph, rendering a prompt or
    // creating the trainer.
    let (probe_outcome, _) = crate::slide::run_audit(state, true, &[], &[], &mut []);
    if !matches!(probe_outcome, crate::slide::Outcome::None) {
        return Err(AuditError::AuditUnsupported);
    }
    let dir = crate::slide::folder(state);
    let (document, facts) = state.slide.audit_view_at(dir.as_deref());
    let plan = planning::plan(&facts).map_err(|_| AuditError::AuditTooLarge)?;
    let mut ns: Vec<tensorfold_engine::learn::Neuron> = Vec::new();
    for f in &plan.facts {
        ns.extend(f.source.neurons.iter().copied());
    }
    if ns.len() > 1024 {
        return Err(AuditError::AuditTooLarge);
    }
    let mut probe_ids: Vec<Vec<u32>> = Vec::with_capacity(plan.probes.len());
    for p in &plan.probes {
        let ex = crate::slide_ask::prompt_only(state, None, &p.text)
            .map_err(|_| AuditError::AuditUnavailable)?;
        probe_ids.push(ex.ids);
    }
    let mut peaks = vec![
        tensorfold_engine::pocket_audit::Peak::default();
        ns.len() * probe_ids.len()
    ];
    if !ns.is_empty() {
        let (outcome, completed) =
            crate::slide::run_audit(state, false, &ns, &probe_ids, &mut peaks);
        match outcome {
            crate::slide::Outcome::None => {}
            crate::slide::Outcome::Failed(message) => return Err(error_for(&message)),
            _ => return Err(AuditError::AuditUnavailable),
        }
        if !completed {
            return Err(AuditError::AuditUnavailable);
        }
    }
    let mut root: serde_json::Value =
        serde_json::from_str(&document).map_err(|_| AuditError::BadGraph)?;
    let audit = report::value(&plan, &ns, &peaks, opts.threshold)?;
    if let Some(o) = root.as_object_mut() {
        o.insert("audit".to_string(), audit);
    } else {
        return Err(AuditError::BadGraph);
    }
    serde_json::to_string(&root).map_err(|_| AuditError::BadGraph)
}

fn error_for(message: &str) -> AuditError {
    for (name, e) in [
        ("AuditPromptTooLong", AuditError::AuditPromptTooLong),
        ("AuditMissingNeuron", AuditError::AuditMissingNeuron),
        ("AuditNonfinite", AuditError::AuditNonfinite),
        ("AuditUnresolved", AuditError::AuditUnresolved),
    ] {
        if message == name {
            return e;
        }
    }
    AuditError::AuditUnavailable
}

impl AuditError {
    /// The error name as the refusal body prints it (upstream
    /// `@errorName`).
    pub fn message(&self) -> String {
        match self {
            AuditError::Refused(m) => m.clone(),
            other => other.name().to_string(),
        }
    }
}

#[cfg(target_os = "macos")]
pub fn serve(
    state: &crate::state::AppState,
    opts: Options,
) -> axum::response::Response {
    match run(state, opts) {
        Ok(body) => (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            body,
        )
            .into_response(),
        Err(e) => {
            let msg = match &e {
                AuditError::Refused(m) => m.clone(),
                other => other.name().to_string(),
            };
            crate::slide::refuse(400, &msg)
        }
    }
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
