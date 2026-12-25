//! What a fact's checks expect, as the graph keeps them: each
//! question, the answer its lesson wrote, its fewest words.
//!
//! Port of `zig/src/server/slide_answers.zig` (82 lines). The arena
//! slices become owned Strings and Vecs.

use serde_json::{json, Value};

/// A check's question, its lesson's answer, its fewest words, whether
/// never learned, and the conversation it follows.
/// Upstream: `slide_answers.zig:7  pub const Answer`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Answer {
    pub old: String,
    pub old_short: String,
    pub old_ids: Vec<u32>,
    pub reject_old: bool,
    pub question: String,
    pub answer: String,
    pub short: String,
    pub probe: bool,
    pub context: String,
}

/// The answer-reading failure (upstream `error.BadCorrectionReference`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    BadCorrectionReference,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadCorrectionReference")
    }
}

impl std::error::Error for ReadError {}

/// Copies of `xs` (upstream `slide_answers.zig:10 dupe`).
pub fn dupe(xs: &[Answer]) -> Vec<Answer> {
    xs.to_vec()
}

/// [{"question", "answer", "short", "probe", "context"}], the last
/// three only when they say something, plus the correction fields when
/// `old` is set (upstream `slide_answers.zig:17 value`).
pub fn value(xs: &[Answer]) -> Value {
    let out: Vec<Value> = xs
        .iter()
        .map(|x| {
            let mut o = serde_json::Map::new();
            o.insert("question".into(), json!(x.question));
            o.insert("answer".into(), json!(x.answer));
            if !x.short.is_empty() {
                o.insert("short".into(), json!(x.short));
            }
            if x.probe {
                o.insert("probe".into(), json!(true));
            }
            if !x.context.is_empty() {
                o.insert("context".into(), json!(x.context));
            }
            if !x.old.is_empty() {
                o.insert("old".into(), json!(x.old));
                o.insert("old_short".into(), json!(x.old_short));
                o.insert("reject_old".into(), json!(x.reject_old));
                o.insert("old_ids".into(), json!(x.old_ids));
            }
            Value::Object(o)
        })
        .collect();
    Value::Array(out)
}

/// The answers `v` lists (an entry without a question or an answer is
/// left out) (upstream `slide_answers.zig:40 read`).
pub fn read(v: &Value) -> Result<Vec<Answer>, ReadError> {
    let Some(items) = v.as_array() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for x in items {
        let Some(question) = x.get("question").and_then(Value::as_str) else {
            continue;
        };
        let Some(answer) = x.get("answer").and_then(Value::as_str) else {
            continue;
        };
        let probe = x
            .get("probe")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let old = x.get("old").and_then(Value::as_str).unwrap_or("");
        let mut old_ids = Vec::new();
        let mut reject_old = false;
        if !old.is_empty() {
            let Some(vals) = x.get("old_ids").and_then(Value::as_array) else {
                return Err(ReadError::BadCorrectionReference);
            };
            if vals.is_empty() {
                return Err(ReadError::BadCorrectionReference);
            }
            for token in vals {
                let Some(id) = token.as_u64() else {
                    return Err(ReadError::BadCorrectionReference);
                };
                if id > u64::from(u32::MAX) {
                    return Err(ReadError::BadCorrectionReference);
                }
                old_ids.push(id as u32);
            }
            let Some(reject) = x.get("reject_old").and_then(Value::as_bool) else {
                return Err(ReadError::BadCorrectionReference);
            };
            reject_old = reject;
            let old_short = x.get("old_short").and_then(Value::as_str).unwrap_or("");
            if old_short.is_empty() {
                return Err(ReadError::BadCorrectionReference);
            }
        }
        out.push(Answer {
            old: old.to_string(),
            old_short: x
                .get("old_short")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            old_ids,
            reject_old,
            question: question.to_string(),
            answer: answer.to_string(),
            short: x
                .get("short")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            probe,
            context: x
                .get("context")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_answers.zig` "a fact's expected answers survive the
    /// graph file, short answers, probes and conversations too".
    #[test]
    fn answers_survive_the_graph_file_short_answers_probes_and_conversations_too() {
        let xs = vec![
            Answer {
                question: "What is my dog called?".into(),
                answer: "Your dog is called Ginger.".into(),
                short: "Ginger".into(),
                ..Answer::default()
            },
            Answer {
                question: "Do you know my dog's name?".into(),
                answer: "My dog is called Ginger.".into(),
                probe: true,
                ..Answer::default()
            },
            Answer {
                question: "What is my dog called?".into(),
                answer: "Ginger.".into(),
                context: "recall".into(),
                ..Answer::default()
            },
        ];
        let text = serde_json::to_string(&value(&xs)).unwrap();
        let back = read(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(back.len(), 3);
        assert_eq!(back[0].short, "Ginger");
        assert!(!back[0].probe && back[1].probe);
        assert_eq!(back[1].short, "");
        assert_eq!(dupe(&back)[1].answer, xs[1].answer);
        assert_eq!(back[0].context, "");
        assert_eq!(dupe(&back)[2].context, "recall");
    }

    /// Mirrors the correction reference roundtrip and refusal cases in
    /// `slide_correction_test.zig` "graph references own and roundtrip the
    /// original tokens and refusal flag".
    #[test]
    fn correction_references_roundtrip_and_refuse_bad_shapes() {
        let ids = vec![8u32, 4, 1];
        let owned = vec![Answer {
            question: "Name the capital of Rula.".into(),
            answer: "The capital of Rula is Taren.".into(),
            old: "The capital of Rula is Soren.".into(),
            old_short: "Soren".into(),
            old_ids: ids,
            reject_old: true,
            ..Answer::default()
        }];
        let encoded = serde_json::to_string(&value(&owned)).unwrap();
        let back = read(&serde_json::from_str(&encoded).unwrap()).unwrap();
        assert_eq!(back[0].old_ids, [8, 4, 1]);
        assert_eq!(back[0].old_short, "Soren");
        assert!(back[0].reject_old);
        for bad in [
            r#"[{"question":"q","answer":"n","old":"o","old_short":"o","old_ids":[-1],"reject_old":true}]"#,
            r#"[{"question":"q","answer":"n","old":"o","old_short":"o","old_ids":[4294967296],"reject_old":true}]"#,
            r#"[{"question":"q","answer":"n","old":"o","old_short":"o","old_ids":[],"reject_old":true}]"#,
            r#"[{"question":"q","answer":"n","old":"o","old_short":"o","old_ids":[1]}]"#,
        ] {
            assert_eq!(
                read(&serde_json::from_str(bad).unwrap()),
                Err(ReadError::BadCorrectionReference)
            );
        }
    }
}
