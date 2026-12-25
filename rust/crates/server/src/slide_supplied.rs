//! The questions a /v1/slide/learn caller supplies with its text: read,
//! bounded, and put ahead of the model's own.
//!
//! Port of `zig/src/server/slide_supplied.zig` (118 lines).

use serde_json::Value;

pub const MAX_QUESTIONS: usize = 16;
pub const MAX_BYTES: usize = 300;

/// Upstream `slide_supplied.zig:9 Refused`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    NotAnArray,
    NotAString,
    TooMany,
    TooLong,
}

/// Upstream `slide_supplied.zig:11 message`.
pub fn message(e: Refused) -> &'static str {
    match e {
        Refused::NotAnArray | Refused::NotAString => "questions must be an array of strings",
        Refused::TooMany => "questions holds at most 16 questions",
        Refused::TooLong => "a question is at most 300 bytes",
    }
}

/// The body's `questions`, trimmed, blanks and repeats left out; none
/// when the field is absent or null (upstream `slide_supplied.zig:20
/// read`).
pub fn read(body: &Value) -> Result<Vec<String>, Refused> {
    let Some(field) = body.get("questions") else {
        return Ok(Vec::new());
    };
    if field.is_null() {
        return Ok(Vec::new());
    }
    let Some(items) = field.as_array() else {
        return Err(Refused::NotAnArray);
    };
    if items.len() > MAX_QUESTIONS {
        return Err(Refused::TooMany);
    }
    let mut out: Vec<String> = Vec::new();
    'next: for item in items {
        let Some(raw) = item.as_str() else {
            return Err(Refused::NotAString);
        };
        let text = raw.trim_matches([' ', '\t', '\r', '\n']);
        if text.len() > MAX_BYTES {
            return Err(Refused::TooLong);
        }
        if text.is_empty() {
            continue;
        }
        for seen in &out {
            if seen == text {
                continue 'next;
            }
        }
        out.push(text.to_string());
    }
    Ok(out)
}

/// The supplied questions first, then the model's own that repeat none;
/// the model's list itself when none are supplied (upstream
/// `slide_supplied.zig:36 ahead`).
pub fn ahead(supplied: &[String], written: &[String]) -> Vec<String> {
    if supplied.is_empty() {
        return written.to_vec();
    }
    let mut out: Vec<String> = supplied.to_vec();
    'next: for q in written {
        for s in supplied {
            if s == q {
                continue 'next;
            }
        }
        out.push(q.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `slide_supplied.zig` "a body without questions supplies none,
    /// with null the same".
    #[test]
    fn a_body_without_questions_supplies_none_with_null_the_same() {
        assert_eq!(read(&json!({"text": "I like blue."})).unwrap().len(), 0);
        assert_eq!(read(&json!({"text": "x", "questions": null})).unwrap().len(), 0);
        assert_eq!(read(&json!({"text": "x", "questions": []})).unwrap().len(), 0);
    }

    /// Mirrors `slide_supplied.zig` "questions are trimmed, blanks and
    /// repeats dropped, order kept".
    #[test]
    fn questions_are_trimmed_blanks_and_repeats_dropped_order_kept() {
        let got = read(&json!({"questions": [
            "  Who is Marta Quill? ", "", "   ", "What is Pebble?", "Who is Marta Quill?"
        ]}))
        .unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], "Who is Marta Quill?");
        assert_eq!(got[1], "What is Pebble?");
    }

    /// Mirrors `slide_supplied.zig` "a field that is not an array of
    /// strings, too many questions and a long one are refused with their
    /// own words".
    #[test]
    fn a_field_not_an_array_of_strings_too_many_and_a_long_one_are_refused_with_their_own_words() {
        assert_eq!(
            read(&json!({"questions": "Who is Marta Quill?"})),
            Err(Refused::NotAnArray)
        );
        assert_eq!(
            read(&json!({"questions": {"q": 1}})),
            Err(Refused::NotAnArray)
        );
        assert_eq!(
            read(&json!({"questions": ["ok", 3]})),
            Err(Refused::NotAString)
        );
        assert_eq!(
            read(&json!({"questions": [null]})),
            Err(Refused::NotAString)
        );
        let many: Vec<String> = (0..MAX_QUESTIONS + 1).map(|i| format!("q{i}")).collect();
        assert_eq!(read(&json!({"questions": many})), Err(Refused::TooMany));
        let over = "x".repeat(MAX_BYTES + 1);
        assert_eq!(read(&json!({"questions": [over]})), Err(Refused::TooLong));
        assert_eq!(
            message(Refused::NotAString),
            "questions must be an array of strings"
        );
        let exact = "x".repeat(MAX_BYTES);
        assert_eq!(read(&json!({"questions": [exact]})).unwrap().len(), 1);
    }

    /// Mirrors `slide_supplied.zig` "without supplied questions the model's
    /// list is returned untouched".
    #[test]
    fn without_supplied_questions_the_models_list_is_returned_untouched() {
        let written = vec![
            "What is our robot called?".to_string(),
            "What do we call the warehouse robot?".to_string(),
        ];
        assert_eq!(ahead(&[], &written), written);
    }

    /// Mirrors `slide_supplied.zig` "supplied questions come first and the
    /// model's repeats of them are left out".
    #[test]
    fn supplied_questions_come_first_and_the_models_repeats_are_left_out() {
        let supplied = vec![
            "What is Pebble?".to_string(),
            "Who looks after Pebble?".to_string(),
        ];
        let written = vec![
            "What is our robot called?".to_string(),
            "What is Pebble?".to_string(),
            "What do we call the warehouse robot?".to_string(),
        ];
        let got = ahead(&supplied, &written);
        assert_eq!(got.len(), 4);
        assert_eq!(got[0], "What is Pebble?");
        assert_eq!(got[1], "Who looks after Pebble?");
        assert_eq!(got[2], "What is our robot called?");
        assert_eq!(got[3], "What do we call the warehouse robot?");
    }
}
