//! External recall wordings stay separate from the writer's training
//! questions.
//!
//! Port of `zig/src/server/slide_recall_input.zig` (33 lines).

use crate::slide_answers::Answer;
use serde_json::Value;

/// Upstream `slide_recall_input.zig:7 Item`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub fact: String,
    pub question: String,
    pub answer: String,
}

/// The bad-recall failure (upstream `error.BadRecall`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadRecall;

impl std::fmt::Display for BadRecall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadRecall")
    }
}

impl std::error::Error for BadRecall {}

/// Upstream `slide_recall_input.zig:14 message`.
pub const MESSAGE: &str =
    "recall must list at most 160 {fact, question, answer} entries; answer must occur in fact";

/// The body's `recall` entries (upstream `slide_recall_input.zig:9 read`).
pub fn read(body: &Value) -> Result<Vec<Item>, BadRecall> {
    let Some(raw) = body.get("recall") else {
        return Ok(Vec::new());
    };
    let Some(xs) = raw.as_array() else {
        return Err(BadRecall);
    };
    if xs.len() > 160 {
        return Err(BadRecall);
    }
    let mut out: Vec<Item> = Vec::new();
    for x in xs {
        let Some(f) = x.get("fact").and_then(Value::as_str) else {
            return Err(BadRecall);
        };
        let Some(q) = x.get("question").and_then(Value::as_str) else {
            return Err(BadRecall);
        };
        let Some(answer) = x.get("answer").and_then(Value::as_str) else {
            return Err(BadRecall);
        };
        if f.is_empty()
            || f.len() > 4096
            || q.is_empty()
            || q.len() > 300
            || answer.is_empty()
            || answer.len() > 300
        {
            return Err(BadRecall);
        }
        if !contains_ignore_case(f, answer) {
            return Err(BadRecall);
        }
        for old in &out {
            if old.fact == f && old.question == q {
                return Err(BadRecall);
            }
        }
        out.push(Item {
            fact: f.to_string(),
            question: q.to_string(),
            answer: answer.to_string(),
        });
    }
    Ok(out)
}

/// ASCII-case-insensitive containment (upstream's
/// `std.ascii.findIgnoreCase`).
pub fn contains_ignore_case(hay: &str, needle: &str) -> bool {
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    (0..=h.len() - n.len()).any(|at| {
        h[at..at + n.len()]
            .iter()
            .zip(n)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

/// The supplied wordings for `fact` as answers (upstream
/// `slide_recall_input.zig:36 select`).
pub fn select(xs: &[Item], fact: &str) -> Vec<Answer> {
    xs.iter()
        .filter(|x| x.fact == fact)
        .map(|x| Answer {
            question: x.question.clone(),
            answer: x.answer.clone(),
            short: x.answer.clone(),
            probe: true,
            ..Answer::default()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: recall entries require the answer inside the fact, a
    /// bounded list and no duplicate fact/question pairs.
    #[test]
    fn recall_entries_are_validated_and_selected_by_fact() {
        assert_eq!(read(&json!({})).unwrap().len(), 0);
        assert!(read(&json!({"recall": "x"})).is_err());
        assert!(read(&json!({"recall": [{"fact": "I like blue.", "question": "Colour?", "answer": "blue"}]})).is_ok());
        assert!(read(&json!({"recall": [{"fact": "I like blue.", "question": "Colour?", "answer": "red"}]})).is_err());
        assert!(read(&json!({"recall": [
            {"fact": "I like blue.", "question": "Colour?", "answer": "blue"},
            {"fact": "I like blue.", "question": "Colour?", "answer": "blue"}
        ]}))
        .is_err());
        let xs = read(&json!({"recall": [
            {"fact": "I like blue.", "question": "Colour?", "answer": "blue"},
            {"fact": "I like red.", "question": "Colour?", "answer": "red"}
        ]}))
        .unwrap();
        let picked = select(&xs, "I like blue.");
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].short, "blue");
        assert!(picked[0].probe);
    }
}
