//! Prompt-level pocket firing rates and the strongest off-subject
//! witnesses, never a training verdict.
//!
//! Port of `zig/src/server/slide_audit_report.zig` (109 lines).

use crate::slide_audit_probes::{self, Plan};
use serde_json::{json, Value};
use tensorfold_engine::learn::Neuron;
use tensorfold_engine::pocket_audit::Peak;

/// The activation floor (upstream `pocket_usage.activation_floor`).
pub const ACTIVATION_FLOOR: f64 = 1e-4;

pub const DEFAULT_THRESHOLD: f64 = 0.01;

/// Upstream `slide_audit_report.zig:11 value` failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadAudit,
    AuditNonfinite,
}

fn fires(x: f32) -> bool {
    x.is_finite() && x.abs() > ACTIVATION_FLOOR as f32
}

fn fraction(n: usize, d: usize) -> f64 {
    n as f64 / d.max(1) as f64
}

fn rate(count: usize, fired: usize) -> Value {
    json!({
        "prompts": count,
        "fired": fired,
        "rate": if count == 0 { Value::Null } else { json!(fraction(fired, count)) },
    })
}

fn cohort_index(c: slide_audit_probes::Cohort) -> usize {
    match c {
        slide_audit_probes::Cohort::Own => 0,
        slide_audit_probes::Cohort::Subject => 1,
        slide_audit_probes::Cohort::Other => 2,
        slide_audit_probes::Cohort::General => 3,
    }
}

/// The report object (upstream `slide_audit_report.zig:11 value`).
pub fn value(
    plan: &Plan,
    ns: &[Neuron],
    peaks: &[Peak],
    threshold: f64,
) -> Result<Value, Error> {
    if peaks.len() != plan.probes.len() * ns.len()
        || !threshold.is_finite()
        || !(0.0..=1.0).contains(&threshold)
    {
        return Err(Error::BadAudit);
    }
    let mut facts: Vec<Value> = Vec::new();
    let mut offset = 0usize;
    for f in &plan.facts {
        let mut neurons: Vec<Value> = Vec::new();
        for n in &f.source.neurons {
            if offset >= ns.len() || ns[offset] != *n {
                return Err(Error::BadAudit);
            }
            neurons.push(neuron(plan, peaks, ns.len(), offset, f.source.id, threshold)?);
            offset += 1;
        }
        facts.push(json!({
            "id": f.source.id,
            "subject": f.subject,
            "neurons": neurons,
        }));
    }
    if offset != ns.len() {
        return Err(Error::BadAudit);
    }
    Ok(json!({
        "version": slide_audit_probes::VERSION,
        "read_only": true,
        "activation_source": "host pocket math on live-weight snapshot and forward bf16 layer inputs",
        "activation_floor": ACTIVATION_FLOOR,
        "off_subject_threshold": threshold,
        "measure": "max absolute activation over every rendered prompt row; firing strictly above floor",
        "subject_method": "heuristic from fact and questions; empty means unavailable; questions asked cold",
        "facts": facts,
    }))
}

fn neuron(
    plan: &Plan,
    peaks: &[Peak],
    width: usize,
    col: usize,
    fact: u32,
    threshold: f64,
) -> Result<Value, Error> {
    let mut counts = [0usize; 4];
    let mut fires_count = [0usize; 4];
    let mut strongest: [Option<usize>; 5] = [None; 5];
    for (i, p) in plan.probes.iter().enumerate() {
        let x = peaks[i * width + col].activation;
        if !x.is_finite() {
            return Err(Error::AuditNonfinite);
        }
        let Some(c) = slide_audit_probes::cohort(p, fact) else {
            continue;
        };
        let kind = cohort_index(c);
        counts[kind] += 1;
        fires_count[kind] += usize::from(fires(x));
        if c == slide_audit_probes::Cohort::Own {
            continue;
        }
        for rank in 0..strongest.len() {
            if let Some(old) = strongest[rank] {
                if x.abs() <= peaks[old * width + col].activation.abs() {
                    continue;
                }
            }
            let mut j = strongest.len() - 1;
            while j > rank {
                strongest[j] = strongest[j - 1];
                j -= 1;
            }
            strongest[rank] = Some(i);
            break;
        }
    }
    let mut at = 0usize;
    let mut found: Option<Neuron> = None;
    'find: for f in &plan.facts {
        for n in &f.source.neurons {
            if at == col {
                found = Some(*n);
                break 'find;
            }
            at += 1;
        }
    }
    let Some(n) = found else {
        return Err(Error::BadAudit);
    };
    let count = counts[1] + counts[2] + counts[3];
    let fired = fires_count[1] + fires_count[2] + fires_count[3];
    let mut top: Vec<Value> = Vec::new();
    for idx in strongest.into_iter().flatten() {
        let p = &plan.probes[idx];
        top.push(json!({
            "prompt": p.text,
            "cohort": slide_audit_probes::cohort(p, fact).map(|c| c.name()).unwrap_or(""),
            "activation": peaks[idx * width + col].activation,
            "row": peaks[idx * width + col].row,
        }));
    }
    Ok(json!({
        "layer": n.layer,
        "neuron": n.neuron,
        "key": n.key.name(),
        "cohorts": {
            "own": rate(counts[0], fires_count[0]),
            "subject": rate(counts[1], fires_count[1]),
            "other": rate(counts[2], fires_count[2]),
            "general": rate(counts[3], fires_count[3]),
        },
        "off_subject": rate(count, fired),
        "overall": rate(count + counts[0], fired + fires_count[0]),
        "flagged": count > 0 && fraction(fired, count) > threshold,
        "strongest_off_subject": top,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_graph::{Fact, State};
    use tensorfold_engine::learn::NeuronKey;

    /// Mirrors `slide_audit_test.zig` "unknown subjects and no facts stay
    /// explicitly unmeasured; invalid samples fail".
    #[test]
    fn unknown_subjects_and_no_facts_stay_explicitly_unmeasured_and_invalid_samples_fail() {
        let p = slide_audit_probes::plan(&[]).unwrap();
        let empty = value(&p, &[], &[], 0.01).unwrap();
        assert_eq!(empty["facts"].as_array().unwrap().len(), 0);
        assert_eq!(value(&p, &[], &[], f64::NAN), Err(Error::BadAudit));
    }

    /// Port-added: one clean own prompt and leaked off-subject prompts give
    /// the cohort counts, strongest witness list and threshold flag.
    #[test]
    fn report_counts_cohorts_and_flags_above_the_threshold() {
        let fact = Fact {
            id: 1,
            text: "My dog is called Ginger.".into(),
            source: "chat".into(),
            at: 1,
            state: State::Learned,
            neurons: vec![Neuron {
                layer: 1,
                neuron: 0,
                key: NeuronKey::Reply,
            }],
            questions: vec!["What is my dog called?".into()],
            ..Fact::default()
        };
        let facts = [fact];
        let p = slide_audit_probes::plan(&facts).unwrap();
        let ns: Vec<Neuron> = p.facts[0].source.neurons.clone();
        let peaks: Vec<Peak> = p
            .probes
            .iter()
            .map(|_pr| Peak {
                activation: 1.0,
                row: 0,
            })
            .collect();
        let r = value(&p, &ns, &peaks, 0.01).unwrap();
        let n = &r["facts"][0]["neurons"][0];
        assert_eq!(n["cohorts"]["own"]["fired"], 1);
        assert_eq!(n["cohorts"]["other"]["fired"], 0);
        assert_eq!(n["cohorts"]["subject"]["fired"], 8);
        assert_eq!(n["cohorts"]["general"]["fired"], 256);
        assert_eq!(n["flagged"], true);
        assert_eq!(n["strongest_off_subject"].as_array().unwrap().len(), 5);
        let high = value(&p, &ns, &peaks, 1.0).unwrap();
        assert_eq!(high["facts"][0]["neurons"][0]["flagged"], false);
    }
}
