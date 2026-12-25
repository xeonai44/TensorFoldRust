//! A lesson with thinking on: the model's reasoning to where it restates
//! the question, then a learned recall line.
//!
//! Port of `zig/src/server/slide_think.zig` (81 lines). The upstream
//! `continueIds` rides `chat::generate_with`'s raw prompt-ids path; the
//! `gone` client-left parameter is folded into the route's stream check
//! (the port has no per-call cancellation seam).

use crate::errors::Refused;
use crate::slide_ask;
use crate::slide_lesson::{decide_of, Example};
use crate::slide_words;
use crate::state::AppState;
use serde_json::json;

/// With thinking on, each question is also learned with the reasoning
/// opening on a line recalling the fact.
pub const RECALL_START: &str = "I remember the user told me: \"{s}\"";
pub const READ_START: &str = "I remember reading: \"{s}\"";

/// the reasoning a near miss or a keep prompt holds as it is, from where
/// it decides (upstream `think_steady`)
pub const THINK_STEADY: usize = 12;
/// the reasoning read for the line that restates the question, where a
/// thinking reply decides (upstream `think_lead`)
pub const THINK_LEAD: i64 = 64;
/// checks also asked with thinking on after a lesson, each a thinking
/// reply long (upstream `think_leaks`)
pub const THINK_LEAKS: usize = 6;
/// a thinking answer's tokens at most (the trainer reads 256; upstream
/// `think_rows`)
pub const THINK_ROWS: usize = 240;

/// `question` as the model reads it with thinking on, when the template
/// opens the reasoning there (else None) (upstream `thinkingHead`).
pub fn thinking_head(state: &AppState, question: &str) -> Result<Option<Vec<u32>>, Refused> {
    let Some(text) = state.text.as_ref() else {
        return Ok(None);
    };
    if !text.markers.open.is_empty() {
        // a reply that opens its own reasoning leaves no place to begin it
        return Ok(None);
    }
    let asked = json!([{ "role": "user", "content": question }]);
    let messages = asked.as_array().cloned().unwrap_or_default();
    let head = slide_ask::render_ids(state, &messages, true, true)?;
    if head.is_empty() {
        return Ok(None);
    }
    let tail = text.tokenizer.decode(&head[head.len().saturating_sub(3)..]);
    if !tail
        .trim_end_matches([' ', '\t', '\r', '\n'])
        .ends_with(crate::reply_text::THINK_OPEN)
    {
        return Ok(None);
    }
    Ok(Some(head))
}

/// Where a thinking reply decides: the prompt, the reasoning to the line
/// restating the question, and what follows (upstream `Point`).
#[derive(Clone, Debug, Default)]
pub struct Point {
    pub head: Vec<u32>,
    pub lead: Vec<u32>,
    pub rest: String,
}

/// The prompt, the reasoning to the line that restates the question, and
/// what follows (upstream `thinkingPoint`).
pub fn thinking_point(state: &AppState, q: &str) -> Result<Option<Point>, Refused> {
    let Some(head) = thinking_head(state, q)? else {
        return Ok(None);
    };
    let text = slide_ask::continue_ids(state, &head, THINK_LEAD)?.content;
    let mut cut: Option<usize> = None;
    let mut at = 0usize;
    while let Some(rel) = text[at..].find('\n') {
        let nl = at + rel;
        if cut.is_none() {
            cut = Some(nl + 1); // the first line, unless a later one says the question's words
        }
        if slide_words::shares(&text[at..nl], q) {
            cut = Some(nl + 1);
            break;
        }
        at = nl + 1;
    }
    let Some(c) = cut else {
        return Ok(None);
    };
    let lead = slide_ask::encode(state, &text[..c])?;
    Ok(Some(Point {
        head,
        lead,
        rest: text[c..].to_string(),
    }))
}

/// `question` with thinking on, learned whole: the recall line, the
/// reasoning closed, then the plain answer's ids (upstream
/// `thinkingAnswer`).
pub fn thinking_answer(
    state: &AppState,
    fact: &str,
    q: &str,
    answer: &[u32],
    document: bool,
) -> Result<Option<Example>, Refused> {
    let Some(head) = thinking_head(state, q)? else {
        return Ok(None);
    };
    let line = if document {
        format!("{}\n", READ_START.replace("{s}", fact))
    } else {
        format!("{}\n", RECALL_START.replace("{s}", fact))
    };
    let recall = slide_ask::encode(state, &line)?;
    let close_marker = state
        .text
        .as_ref()
        .map(|t| t.markers.close.to_string())
        .unwrap_or_default();
    let close = slide_ask::encode(state, &close_marker)?;
    if close.is_empty()
        || answer.is_empty()
        || head.len() + recall.len() + close.len() + answer.len() > THINK_ROWS
    {
        return Ok(None);
    }
    let mut ids = Vec::with_capacity(head.len() + recall.len() + close.len() + answer.len());
    ids.extend_from_slice(&head);
    ids.extend_from_slice(&recall);
    ids.extend_from_slice(&close);
    ids.extend_from_slice(answer);
    let start = head.len();
    let decide = decide_of(state, &head);
    Ok(Some(Example {
        ids,
        start,
        decide,
        ..Example::default()
    }))
}

/// `question` with thinking on and the model's reasoning as it writes it
/// now, held from its first row (None: none) (upstream `thinkingSteady`).
pub fn thinking_steady(
    state: &AppState,
    q: &str,
) -> Result<Option<Example>, Refused> {
    let Some(p) = thinking_point(state, q)? else {
        return Ok(None);
    };
    let next = slide_ask::encode(state, &p.rest)?;
    if next.is_empty() {
        return Ok(None);
    }
    let keep = next.len().min(THINK_STEADY);
    let mut ids = Vec::with_capacity(p.head.len() + p.lead.len() + keep);
    ids.extend_from_slice(&p.head);
    ids.extend_from_slice(&p.lead);
    ids.extend_from_slice(&next[..keep]);
    let start = p.head.len();
    let decide = decide_of(state, &p.head);
    Ok(Some(Example {
        ids,
        start,
        decide,
        ..Example::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the recall/read starts keep the upstream format strings
    /// and the constant rows mirror `slide_think.zig`.
    #[test]
    fn think_constants_mirror_upstream() {
        assert_eq!(
            RECALL_START.replace("{s}", "I like blue."),
            "I remember the user told me: \"I like blue.\""
        );
        assert_eq!(
            READ_START.replace("{s}", "Acme opened in 2010."),
            "I remember reading: \"Acme opened in 2010.\""
        );
        assert_eq!(THINK_STEADY, 12);
        assert_eq!(THINK_LEAD, 64);
        assert_eq!(THINK_LEAKS, 6);
        assert_eq!(THINK_ROWS, 240);
    }

    /// Port-added: without a loaded model no thinking head exists and no
    /// continuation is attempted.
    #[test]
    fn no_loaded_model_means_no_thinking_head_or_point() {
        let state = AppState::new(crate::Config::new("m".into()));
        assert_eq!(thinking_head(&state, "What is my dog called?").unwrap(), None);
        assert!(thinking_point(&state, "What is my dog called?")
            .unwrap()
            .is_none());
        assert!(thinking_steady(&state, "What is my dog called?")
            .unwrap()
            .is_none());
        assert!(thinking_answer(&state, "My dog is called Ginger.", "What is my dog called?", &[1, 2], false)
            .unwrap()
            .is_none());
    }

    /// Port-added: the line scan cuts at the first line unless a later
    /// line shares the question's words.
    #[test]
    fn point_cut_prefers_a_line_sharing_the_questions_words() {
        let text = "first line\nunrelated\nWhat is my favourite colour\nanswer";
        let q = "What is my favourite colour?";
        let mut cut = None;
        let mut at = 0usize;
        while let Some(rel) = text[at..].find('\n') {
            let nl = at + rel;
            if cut.is_none() {
                cut = Some(nl + 1);
            }
            if slide_words::shares(&text[at..nl], q) {
                cut = Some(nl + 1);
                break;
            }
            at = nl + 1;
        }
        assert_eq!(cut, Some(text.find("answer").unwrap()));
    }
}
