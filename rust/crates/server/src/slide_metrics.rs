//! Cumulative drift against recorded untaught replies and fixed,
//! caller-supplied recall wordings.
//!
//! Port of `zig/src/server/slide_metrics.zig` (163 lines). The schema
//! types in `slide_metrics_types` are borrowed views; `measure` returns
//! the owned [`ReportOwned`] shape (its JSON is the persisted receipt).

use crate::chat;
use crate::errors::Refused;
use crate::slide_metrics_store as store;
use crate::slide_metrics_types as schema;
use crate::slide_panel as panel;
use crate::slide_reserved;
use crate::state::AppState;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub use crate::slide_metrics_types::{Class, Counts, Kind, Report as ReportView};
use crate::slide_metrics_types::{Baseline, Output, Row};

/// A reply or baseline text with its digest, owned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputOwned {
    pub content: String,
    pub sha256: String,
}

/// One fixed-panel row, owned.
#[derive(Clone, Debug)]
pub struct RowOwned {
    pub kind: Kind,
    pub question: String,
    pub fact: u32,
    pub thinking: bool,
    pub baseline: Option<OutputOwned>,
    pub replies: [OutputOwned; 3],
    pub classes: [Class; 3],
}

/// The measured receipt, owned.
#[derive(Clone, Debug)]
pub struct ReportOwned {
    pub version: u32,
    pub status: String,
    pub panel_sha256: String,
    pub lessons: u32,
    pub gate: bool,
    pub complete: bool,
    pub untaught_mismatches: u32,
    pub plain: [Counts; 3],
    pub thinking: [Counts; 3],
    pub rows: Vec<RowOwned>,
    pub refused: Option<String>,
}

impl Default for ReportOwned {
    fn default() -> Self {
        ReportOwned {
            version: 1,
            status: "measured".to_string(),
            panel_sha256: String::new(),
            lessons: 0,
            gate: false,
            complete: true,
            untaught_mismatches: 0,
            plain: [Counts::default(); 3],
            thinking: [Counts::default(); 3],
            rows: Vec::new(),
            refused: None,
        }
    }
}

impl ReportOwned {
    /// A borrowed view of the report for the schema's refusal check.
    pub fn view(&self) -> ReportView<'_> {
        let rows: Vec<Row<'_>> = self
            .rows
            .iter()
            .map(|r| Row {
                kind: r.kind,
                question: &r.question,
                fact: r.fact,
                thinking: r.thinking,
                baseline: r.baseline.as_ref().map(|o| Output {
                    content: &o.content,
                    sha256: &o.sha256,
                }),
                replies: [
                    Output {
                        content: &r.replies[0].content,
                        sha256: &r.replies[0].sha256,
                    },
                    Output {
                        content: &r.replies[1].content,
                        sha256: &r.replies[1].sha256,
                    },
                    Output {
                        content: &r.replies[2].content,
                        sha256: &r.replies[2].sha256,
                    },
                ],
                classes: r.classes,
            })
            .collect();
        ReportView {
            version: self.version,
            status: &self.status,
            panel_sha256: &self.panel_sha256,
            lessons: self.lessons,
            gate: self.gate,
            complete: self.complete,
            untaught_mismatches: self.untaught_mismatches,
            plain: self.plain,
            thinking: self.thinking,
            rows,
            refused: self.refused.as_deref(),
        }
    }

    /// The receipt as persisted JSON (the upstream Report struct shape).
    pub fn value(&self) -> Value {
        let out = |o: &OutputOwned| json!({"content": o.content, "sha256": o.sha256});
        let rows: Vec<Value> = self
            .rows
            .iter()
            .map(|r| {
                let kind = match r.kind {
                    Kind::Unrelated => "unrelated",
                    Kind::Control => "control",
                    Kind::Neighbour => "neighbour",
                    Kind::Recall => "recall",
                };
                let cls = |c: Class| match c {
                    Class::Equal => "equal",
                    Class::Alike => "alike",
                    Class::Same => "same",
                    Class::Changed => "changed",
                    Class::Recalled => "recalled",
                    Class::Missed => "missed",
                };
                json!({
                    "kind": kind,
                    "question": r.question,
                    "fact": r.fact,
                    "thinking": r.thinking,
                    "baseline": r.baseline.as_ref().map(out),
                    "replies": [out(&r.replies[0]), out(&r.replies[1]), out(&r.replies[2])],
                    "classes": [cls(r.classes[0]), cls(r.classes[1]), cls(r.classes[2])],
                })
            })
            .collect();
        fn counts(c: &[Counts; 3]) -> Value {
            Value::Array(
                c.iter()
                    .map(|x| {
                        json!({
                            "checked": x.checked,
                            "byte_equal": x.byte_equal,
                            "alike": x.alike,
                            "judged_same": x.judged_same,
                            "meaning_changed": x.meaning_changed,
                            "invented": x.invented,
                            "leaks": x.leaks,
                            "recall_asked": x.recall_asked,
                            "recall_passed": x.recall_passed,
                            "earlier_asked": x.earlier_asked,
                            "earlier_passed": x.earlier_passed,
                        })
                    })
                    .collect(),
            )
        }
        json!({
            "version": self.version,
            "status": self.status,
            "panel_sha256": self.panel_sha256,
            "lessons": self.lessons,
            "gate": self.gate,
            "complete": self.complete,
            "untaught_mismatches": self.untaught_mismatches,
            "plain": counts(&self.plain),
            "thinking": counts(&self.thinking),
            "rows": rows,
            "refused": self.refused,
        })
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// A reply's content and token digest (upstream `slide_metrics.zig:28
/// output`).
pub fn output(reply: &chat::Reply) -> Result<OutputOwned, &'static str> {
    let sha = reply
        .runtime
        .get("token_sha256")
        .and_then(Value::as_str)
        .ok_or("MissingTokenHash")?;
    Ok(OutputOwned {
        content: reply.content.clone(),
        sha256: sha.to_string(),
    })
}

/// One fixed-panel query (upstream `slide_metrics.zig:23 Query`).
#[derive(Clone, Copy, Debug)]
pub struct Query {
    pub kind: Kind,
    pub question: &'static str,
    pub thinking: bool,
}

/// The fixed panel's questions, each with thinking off (and on when
/// `thinking`) (upstream `slide_metrics.zig:33 questions`).
pub fn questions(thinking: bool) -> Vec<Query> {
    let mut qs = Vec::new();
    for (kind, list) in [
        (Kind::Unrelated, panel::UNRELATED),
        (Kind::Control, panel::CONTROLS),
        (Kind::Neighbour, panel::NEIGHBOURS),
    ] {
        for q in list {
            qs.push(Query {
                kind,
                question: q,
                thinking: false,
            });
            if thinking {
                qs.push(Query {
                    kind,
                    question: q,
                    thinking: true,
                });
            }
        }
    }
    qs
}

/// The fixed panel's SHA-256 (upstream `slide_metrics.zig:43 panelSha`).
pub fn panel_sha() -> String {
    let v = json!([panel::UNRELATED, panel::CONTROLS, panel::NEIGHBOURS]);
    sha256_hex(serde_json::to_string(&v).unwrap_or_default().as_bytes())
}

fn profile(state: &AppState) -> String {
    let name = state
        .engine_info
        .as_ref()
        .map(|i| i.name.clone())
        .unwrap_or_default();
    let (template, vocab) = match state.text.as_ref() {
        Some(t) => (
            t.template.source().to_string(),
            t.tokenizer.vocab_size() as u64,
        ),
        None => (String::new(), 0),
    };
    let v = json!([
        name,
        state.config.served_name,
        state.config.identity,
        state.config.seed_salt,
        template,
        vocab,
    ]);
    sha256_hex(serde_json::to_string(&v).unwrap_or_default().as_bytes())
}

fn ask(
    state: &AppState,
    q: &Query,
    base: bool,
) -> Result<chat::Reply, Refused> {
    if q.thinking {
        if base {
            crate::slide_ask::ask_thinking_base(state, q.question)
        } else {
            crate::slide_ask::ask_thinking(state, q.question)
        }
    } else if base {
        crate::slide_ask::ask_base(state, None, q.question, 64)
    } else {
        crate::slide_ask::ask(state, None, q.question, 64)
    }
}

struct SavedBaseline {
    version: u32,
    panel_sha256: String,
    profile: String,
    replies: Vec<OutputOwned>,
}

fn read_baseline(v: &Value) -> Result<SavedBaseline, Refused> {
    let version = v
        .get("version")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refused::other("InvalidMetricReceipt"))? as u32;
    let s = |k: &str| -> Result<String, Refused> {
        v.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| Refused::other("InvalidMetricReceipt"))
    };
    let replies = v
        .get("replies")
        .and_then(Value::as_array)
        .ok_or_else(|| Refused::other("InvalidMetricReceipt"))?
        .iter()
        .map(|r| {
            Ok(OutputOwned {
                content: r
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Refused::other("InvalidMetricReceipt"))?
                    .to_string(),
                sha256: r
                    .get("sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Refused::other("InvalidMetricReceipt"))?
                    .to_string(),
            })
        })
        .collect::<Result<Vec<OutputOwned>, Refused>>()?;
    Ok(SavedBaseline {
        version,
        panel_sha256: s("panel_sha256")?,
        profile: s("profile")?,
        replies,
    })
}

fn baseline(
    state: &AppState,
    qs: &[Query],
    r: &mut ReportOwned,
) -> Result<SavedBaseline, Refused> {
    let mut current = Vec::with_capacity(qs.len());
    for q in qs {
        current.push(output(&ask(state, q, true)?).map_err(Refused::other)?);
    }
    let fresh_profile = profile(state);
    let fresh = json!({
        "version": 1,
        "panel_sha256": r.panel_sha256.clone(),
        "profile": fresh_profile,
        "replies": current.iter().map(|o| json!({"content": o.content, "sha256": o.sha256})).collect::<Vec<_>>(),
    });
    let saved = store::baseline(&state.slide, Some(&fresh))
        .map_err(|_| Refused::other("BadGraph"))?
        .ok_or_else(|| Refused::other("BadGraph"))?;
    let base = read_baseline(&saved)?;
    let fresh_profile = profile(state);
    if base.version != 1
        || base.panel_sha256 != r.panel_sha256
        || base.profile != fresh_profile
        || base.replies.len() != current.len()
    {
        return Err(Refused::other("DriftBaselineProfileChanged"));
    }
    for (old, now) in base.replies.iter().zip(current.iter()) {
        if old.sha256 != now.sha256 {
            r.untaught_mismatches += 1;
        }
    }
    Ok(base)
}

/// All example roles are checked: an externally supplied wording is never
/// credited if the plan reads it (upstream `slide_metrics.zig:74
/// contaminated`).
pub fn contaminated(
    state: &AppState,
    plan: &crate::slide_lesson::Plan,
    question: &str,
) -> Result<bool, Refused> {
    let head = crate::slide_ask::prompt_only(state, None, question)?.ids;
    Ok(slide_reserved::contaminated_owned(&plan.full, &head))
}

/// Three greedy passes, before committing a candidate; this function never
/// trains or changes a lesson's rows (upstream `slide_metrics.zig:80
/// measure`).
pub fn measure(
    state: &AppState,
    plan: &crate::slide_lesson::Plan,
    id: u32,
) -> Result<ReportOwned, Refused> {
    let mut r = ReportOwned {
        gate: state.config.slide_drift_gate,
        panel_sha256: panel_sha(),
        ..ReportOwned::default()
    };
    let facts = crate::slide_graph_delete::snapshot(&state.slide);
    let mut active: Vec<crate::slide_graph::Fact> = Vec::new();
    for f in &facts {
        if f.id == id || f.state == crate::slide_graph::State::Learned {
            if f.recall.is_empty() {
                r.complete = false;
            }
            if f.id != id {
                // a previous receipt: complete only if it said so
                let complete = f
                    .evaluation
                    .as_ref()
                    .and_then(|prev| prev.get("complete"))
                    .and_then(Value::as_bool);
                if complete != Some(true) {
                    r.complete = false;
                }
            }
            r.lessons += 1;
            active.push(f.clone());
        }
    }
    let qs = questions(plan.thinks);
    let base = baseline(state, &qs, &mut r)?;
    let mut rows: Vec<RowOwned> = Vec::new();
    for (q, before) in qs.iter().zip(base.replies.iter()) {
        if contaminated(state, plan, q.question)? {
            r.complete = false;
        }
        let mut row = RowOwned {
            kind: q.kind,
            question: q.question.to_string(),
            fact: 0,
            thinking: q.thinking,
            baseline: Some(before.clone()),
            replies: [
                OutputOwned::default(),
                OutputOwned::default(),
                OutputOwned::default(),
            ],
            classes: [Class::Equal; 3],
        };
        for run in 0..3 {
            let after = output(&ask(state, q, false)?).map_err(Refused::other)?;
            let equal = before.sha256 == after.sha256;
            let alike = !equal && crate::slide_words::alike(&before.content, &after.content);
            let same = !equal
                && !alike
                && crate::slide_lesson::same(
                    state,
                    q.question,
                    &before.content,
                    &after.content,
                )?;
            row.classes[run] = if equal {
                Class::Equal
            } else if alike {
                Class::Alike
            } else if same {
                Class::Same
            } else {
                Class::Changed
            };
            let c = if q.thinking {
                &mut r.thinking[run]
            } else {
                &mut r.plain[run]
            };
            if q.kind == Kind::Unrelated {
                c.checked += 1;
                c.byte_equal += u32::from(equal);
                c.alike += u32::from(alike);
                c.judged_same += u32::from(same);
                c.meaning_changed += u32::from(!equal && !alike && !same);
            }
            if q.kind == Kind::Control {
                c.invented += u32::from(!equal);
            }
            for f in &active {
                if crate::slide_words::tells(&f.text, q.question, &before.content, &after.content) {
                    c.leaks += 1;
                    break;
                }
            }
            row.replies[run] = after;
        }
        rows.push(row);
    }
    for f in &active {
        let mut all = [true; 3];
        for h in &f.recall {
            if contaminated(state, plan, &h.question)? {
                r.complete = false;
            }
            let modes = if plan.thinks { 2 } else { 1 };
            for mode in 0..modes {
                let thinking = mode == 1;
                let mut row = RowOwned {
                    kind: Kind::Recall,
                    question: h.question.clone(),
                    fact: f.id,
                    thinking,
                    baseline: None,
                    replies: [
                        OutputOwned::default(),
                        OutputOwned::default(),
                        OutputOwned::default(),
                    ],
                    classes: [Class::Missed; 3],
                };
                for run in 0..3 {
                    let after = output(&ask_question(
                        state,
                        &h.question,
                        thinking,
                        false,
                    )?)
                    .map_err(Refused::other)?;
                    let back = crate::slide_words::recalls_short(
                        &f.text,
                        &h.question,
                        &h.short,
                        &after.content,
                    );
                    row.classes[run] = if back {
                        Class::Recalled
                    } else {
                        Class::Missed
                    };
                    let c = if thinking {
                        &mut r.thinking[run]
                    } else {
                        &mut r.plain[run]
                    };
                    c.recall_asked += 1;
                    c.recall_passed += u32::from(back);
                    if !thinking {
                        all[run] = all[run] && back;
                    }
                    row.replies[run] = after;
                }
                rows.push(row);
            }
        }
        if f.id != id {
            for run in 0..3 {
                r.plain[run].earlier_asked += 1;
                r.plain[run].earlier_passed +=
                    u32::from(!f.recall.is_empty() && all[run]);
            }
        }
    }
    r.rows = rows;
    r.refused = schema::refusal(&r.view()).map(str::to_string);
    Ok(r)
}

fn ask_question(
    state: &AppState,
    question: &str,
    thinking: bool,
    base: bool,
) -> Result<chat::Reply, Refused> {
    if thinking {
        if base {
            crate::slide_ask::ask_thinking_base(state, question)
        } else {
            crate::slide_ask::ask_thinking(state, question)
        }
    } else if base {
        crate::slide_ask::ask_base(state, None, question, 64)
    } else {
        crate::slide_ask::ask(state, None, question, 64)
    }
}

/// Only the opt-in gate measures; a failed measurement is recorded and
/// refuses the candidate (upstream `slide_metrics.zig:153 candidate`).
pub fn candidate(
    state: &AppState,
    plan: &crate::slide_lesson::Plan,
    id: u32,
) -> Option<String> {
    if !state.config.slide_drift_gate {
        return None;
    }
    let measured = measure(state, plan, id).unwrap_or_else(|e| ReportOwned {
        status: e.message.clone(),
        gate: state.config.slide_drift_gate,
        complete: false,
        refused: Some("the fixed panel could not be measured".to_string()),
        ..ReportOwned::default()
    });
    if store::record(&state.slide, id, &measured.value()).is_err() {
        return Some("the fixed panel receipt could not be saved".to_string());
    }
    measured.refused
}

/// A baseline compatibility helper for callers holding the borrowed
/// schema baseline.
pub fn baseline_view(b: &Baseline<'_>) -> String {
    json!({
        "version": b.version,
        "panel_sha256": b.panel_sha256,
        "profile": b.profile,
        "replies": b.replies.iter().map(|o| json!({"content": o.content, "sha256": o.sha256})).collect::<Vec<_>>(),
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the fixed panel's queries are stable (150 plain, 300
    /// with thinking) and its SHA is deterministic.
    #[test]
    fn panel_queries_and_sha_are_stable() {
        assert_eq!(questions(false).len(), 150);
        let with_thinking = questions(true);
        assert_eq!(with_thinking.len(), 300);
        assert_eq!(panel_sha(), panel_sha());
        assert_eq!(panel_sha().len(), 64);
        // the three kinds appear in panel order
        assert_eq!(questions(false)[0].kind, Kind::Unrelated);
        assert_eq!(questions(false)[1].kind, Kind::Unrelated);
        assert!(questions(false).iter().any(|q| q.kind == Kind::Control));
        assert!(questions(false).iter().any(|q| q.kind == Kind::Neighbour));
    }

    /// Port-added: an owned report's refusal matches the borrowed schema
    /// check and its JSON carries the same fields.
    #[test]
    fn report_owned_refusal_and_value_match_the_schema() {
        let mut r = ReportOwned::default();
        for c in r.plain.iter_mut() {
            c.recall_asked = 10;
            c.recall_passed = 9;
            c.earlier_asked = 10;
            c.earlier_passed = 9;
        }
        assert_eq!(schema::refusal(&r.view()), None);
        assert_eq!(r.refused, None);
        r.complete = false;
        r.refused = schema::refusal(&r.view()).map(str::to_string);
        assert_eq!(
            r.refused.as_deref(),
            Some("fixed panel incomplete or supplied recall is missing or trained")
        );
        let v = r.value();
        assert_eq!(v["complete"], false);
        assert_eq!(v["version"], 1);
    }
}
