//! /v1/systemone on a readout engine: Clef's record encoded, its joint schema
//! head's logits, the reference's answers.
//!
//! Port of the pure request validation in `zig/src/server/clef_systemone.zig`
//! (186 lines): the 422 pydantic shapes, the 400 value/bounds/media refusals,
//! and the FastAPI detail body. The readout submission itself waits on the
//! engine's readout feature seam (an opaque payload with no typed logit
//! storage yet); `clef_encode`/`clef_answer` carry the encoder and answers.

use crate::errors::{self, Refused};
use serde_json::{json, Map, Value};

/// Upstream: `clef_systemone.zig:17  pub const max_length`.
pub const MAX_LENGTH: usize = 16384;
/// Upstream: `clef_systemone.zig:18  pub const max_questions`.
pub const MAX_QUESTIONS: usize = 64;
/// Upstream: `clef_systemone.zig:19  pub const max_group`.
pub const MAX_GROUP: usize = 256;
/// Upstream: `clef_systemone.zig:20  pub const max_options`.
pub const MAX_OPTIONS: usize = 1024;
/// Upstream: `clef_systemone.zig:21  pub const score_levels`.
pub const SCORE_LEVELS: (usize, usize) = (2, 10);

/// The engine's readout bounds, from `latent` `lanes::readout::Info`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limit {
    pub max_rows: u32,
    pub max_questions: u32,
    pub max_options: u32,
}

impl Default for Limit {
    fn default() -> Limit {
        Limit {
            max_rows: MAX_LENGTH as u32,
            max_questions: MAX_QUESTIONS as u32,
            max_options: MAX_OPTIONS as u32,
        }
    }
}

/// A FastAPI validation error: where (`loc`), what (`msg`) and its pydantic type.
///
/// Upstream: `clef_systemone.zig:27  const Issue`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    pub loc: Vec<String>,
    pub msg: &'static str,
    pub kind: &'static str,
}

fn add(issues: &mut Vec<Issue>, loc: &[&str], msg: &'static str, kind: &'static str) {
    issues.push(Issue {
        loc: loc.iter().map(|s| (*s).to_string()).collect(),
        msg,
        kind,
    });
}

fn missing(issues: &mut Vec<Issue>, loc: &[&str]) {
    add(issues, loc, "Field required", "missing");
}

/// 422's checks: every field the request needs is there with its JSON kind;
/// values are judged after (400).
///
/// Upstream: `clef_systemone.zig:40  fn shapes`.
pub fn shapes(body: &Value) -> Vec<Issue> {
    let mut issues = Vec::new();
    let Some(obj) = body.as_object() else {
        add(
            &mut issues,
            &["body"],
            "Input should be a valid dictionary or object to extract fields from",
            "dict_type",
        );
        return issues;
    };
    match obj.get("model") {
        Some(Value::String(_)) => {}
        Some(_) => add(
            &mut issues,
            &["body", "model"],
            "Input should be a valid string",
            "string_type",
        ),
        None => missing(&mut issues, &["body", "model"]),
    }
    if !obj.contains_key("state") {
        missing(&mut issues, &["body", "state"]);
    }
    if let Some(raw) = obj.get("raw") {
        if !raw.is_boolean() {
            add(
                &mut issues,
                &["body", "raw"],
                "Input should be a valid boolean",
                "bool_type",
            );
        }
    }
    let Some(qs) = obj.get("questions") else {
        missing(&mut issues, &["body", "questions"]);
        return issues;
    };
    let Some(qobj) = qs.as_object() else {
        add(
            &mut issues,
            &["body", "questions"],
            "Input should be a valid dictionary",
            "dict_type",
        );
        return issues;
    };
    for (id, q) in qobj {
        let Some(qmap) = q.as_object() else {
            add(
                &mut issues,
                &["body", "questions", id],
                "Input should be a valid dictionary",
                "dict_type",
            );
            continue;
        };
        let Some(t) = qmap.get("type") else {
            missing(&mut issues, &["body", "questions", id, "type"]);
            continue;
        };
        if !t.is_string() {
            add(
                &mut issues,
                &["body", "questions", id, "type"],
                "Input should be a valid string",
                "string_type",
            );
        }
        let Some(crit) = qmap.get("criteria") else {
            continue;
        };
        let kind = t.as_str().and_then(|s| {
            match s {
                "noul" => Some("noul"),
                "choice" => Some("choice"),
                "score" => Some("score"),
                _ => None,
            }
        });
        let loc = ["body", "questions", id.as_str(), "criteria"];
        match kind {
            Some("choice") => {
                if !crit.is_object() {
                    add(
                        &mut issues,
                        &loc,
                        "Input should be a valid dictionary",
                        "dict_type",
                    );
                }
            }
            Some("score") => {
                if !crit.is_array() {
                    add(
                        &mut issues,
                        &loc,
                        "Input should be a valid list",
                        "list_type",
                    );
                }
            }
            Some("noul")
                if !crit.is_object() && crate::pyrepr::truthy(crit) =>
            {
                add(
                    &mut issues,
                    &loc,
                    "Input should be a valid dictionary",
                    "dict_type",
                );
            }
            _ => {}
        }
    }
    issues
}

/// The 422 FastAPI detail body: `{"detail": [{"type","loc","msg"}]}`.
///
/// Upstream: `clef_systemone.zig:92  fn detail`.
#[must_use]
pub fn detail(issues: &[Issue]) -> Value {
    let list: Vec<Value> = issues
        .iter()
        .map(|issue| {
            json!({
                "type": issue.kind,
                "loc": issue.loc,
                "msg": issue.msg,
            })
        })
        .collect();
    json!({"detail": list})
}

fn refusal_message(body: &Map<String, Value>, limit: Limit) -> Option<Refused> {
    for key in ["images", "videos"] {
        if body.get(key).is_some_and(crate::pyrepr::truthy) {
            return Some(Refused::request(format!(
                "{key}: this engine reads text records only"
            )));
        }
    }
    let qs = body.get("questions").and_then(Value::as_object)?;
    if qs.is_empty() {
        return Some(Refused::request("at least one question is required"));
    }
    let max_questions = MAX_QUESTIONS.min(limit.max_questions as usize);
    if qs.len() > max_questions {
        return Some(Refused::request(format!(
            "at most {max_questions} questions"
        )));
    }
    let mut total: usize = 0;
    for (id, q) in qs {
        let kind = q
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("");
        let kind = match kind {
            "noul" | "choice" | "score" => kind,
            _ => {
                return Some(Refused::request(format!(
                    "{id}: type must be noul, choice, or score"
                )));
            }
        };
        let crit = q.get("criteria").unwrap_or(&Value::Null);
        if kind != "noul" && !crate::pyrepr::truthy(crit) {
            return Some(Refused::request(format!(
                "{id}: criteria must not be empty"
            )));
        }
        let n: usize = match kind {
            "noul" => 2,
            "choice" => crit.as_object().map_or(0, Map::len),
            "score" => crit.as_array().map_or(0, Vec::len),
            _ => 0,
        };
        if kind == "score" && (n < SCORE_LEVELS.0 || n > SCORE_LEVELS.1) {
            return Some(Refused::request(format!(
                "{id}: a score has {} to {} levels",
                SCORE_LEVELS.0, SCORE_LEVELS.1
            )));
        }
        if n > MAX_GROUP {
            return Some(Refused::request(format!(
                "{id}: at most {MAX_GROUP} options"
            )));
        }
        total += n;
    }
    let max_options = MAX_OPTIONS.min(limit.max_options as usize);
    if total > max_options {
        return Some(Refused::request(format!(
            "at most {max_options} options in all"
        )));
    }
    None
}

/// 400's checks on a well-shaped request: known types, non-empty criteria,
/// the engine's bounds, no media.
///
/// Upstream: `clef_systemone.zig:121  fn values`.
pub fn values(body: &Value, limit: Limit) -> Option<Refused> {
    refusal_message(body.as_object()?, limit)
}

/// The route's pre-engine validation: 422 detail, a 400 wrapped refusal, or
/// Ok when the body reaches the readout encoder.
///
/// Upstream: `clef_systemone.zig:155  pub fn reply`'s checks before `fields`.
pub fn validate(body: &Value, limit: Limit) -> Result<(), (u16, Value)> {
    let issues = shapes(body);
    if !issues.is_empty() {
        return Err((422, detail(&issues)));
    }
    if let Some(refused) = values(body, limit) {
        return Err((
            400,
            errors::wrap_error(errors::error_body(&refused, "body")),
        ));
    }
    Ok(())
}

/// The request's questions object reached past validation, for the encoder.
#[must_use]
pub fn questions(body: &Value) -> Option<&Value> {
    body.get("questions")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    fn expect_err(result: Result<(), (u16, Value)>, status: u16, needle: &str) {
        match result {
            Err((code, body)) => {
                let text = crate::json_write::dumps_with(
                    &body,
                    &crate::json_write::Options {
                        ascii: false,
                        compact: true,
                    },
                );
                assert_eq!(code, status, "{text}");
                assert!(text.contains(needle), "want {needle:?} in {text}");
            }
            Ok(()) => panic!("expected {status} containing {needle:?}"),
        }
    }

    /// Upstream: `clef_systemone_test.zig:47  test "Clef System One: a request missing or mistyping a field is a 422 naming its location"`.
    #[test]
    fn clef_system_one_a_request_missing_or_mistyping_a_field_is_a_422_naming_its_location() {
        let cases = [
            ("[]", "{\"type\":\"dict_type\",\"loc\":[\"body\"]"),
            (
                "{}",
                "\"loc\":[\"body\",\"model\"],\"msg\":\"Field required\"},{\"type\":\"missing\",\"loc\":[\"body\",\"state\"]",
            ),
            (
                "{\"model\":1,\"state\":null,\"questions\":{}}",
                "{\"type\":\"string_type\",\"loc\":[\"body\",\"model\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":[]}",
                "{\"type\":\"dict_type\",\"loc\":[\"body\",\"questions\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":1}}",
                "\"loc\":[\"body\",\"questions\",\"q\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{}}}",
                "{\"type\":\"missing\",\"loc\":[\"body\",\"questions\",\"q\",\"type\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":3}}}",
                "{\"type\":\"string_type\",\"loc\":[\"body\",\"questions\",\"q\",\"type\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"choice\",\"criteria\":[1]}}}",
                "{\"type\":\"dict_type\",\"loc\":[\"body\",\"questions\",\"q\",\"criteria\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"score\",\"criteria\":{\"a\":1}}}}",
                "{\"type\":\"list_type\",\"loc\":[\"body\",\"questions\",\"q\",\"criteria\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"noul\",\"criteria\":[1]}}}",
                "{\"type\":\"dict_type\",\"loc\":[\"body\",\"questions\",\"q\",\"criteria\"]",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"raw\":\"yes\",\"questions\":{\"q\":{\"type\":\"noul\"}}}",
                "{\"type\":\"bool_type\",\"loc\":[\"body\",\"raw\"]",
            ),
        ];
        for (body, needle) in cases {
            expect_err(validate(&parsed(body), Limit::default()), 422, needle);
        }
        let issue = Issue {
            loc: vec!["body".into()],
            msg: "Field required",
            kind: "missing",
        };
        assert_eq!(
            detail(&[issue]),
            json!({"detail": [{"type": "missing", "loc": ["body"], "msg": "Field required"}]})
        );
    }

    /// Upstream: `clef_systemone_test.zig:87  test "Clef System One: unknown types, empty criteria, the bounds, media and a too-long schema are 400s"` (the validation cases; the schema-too-long check is the encoder's).
    #[test]
    fn clef_system_one_unknown_types_empty_criteria_bounds_and_media_are_400s() {
        let limit = Limit {
            max_rows: 300,
            max_questions: 64,
            max_options: 1024,
        };
        let mut many = String::from("{\"model\":\"x\",\"state\":1,\"questions\":{");
        for i in 0..65 {
            if i > 0 {
                many.push(',');
            }
            many.push_str(&format!("\"q{i}\":{{\"type\":\"noul\"}}"));
        }
        many.push_str("}}");
        let mut wide = String::from(
            "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"choice\",\"criteria\":{",
        );
        for i in 0..257 {
            if i > 0 {
                wide.push(',');
            }
            wide.push_str(&format!("\"o{i}\":null"));
        }
        wide.push_str("}}}}");
        let cases: Vec<(String, &str)> = vec![
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"maybe\"}}}".into(),
                "q: type must be noul, choice, or score",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"choice\",\"criteria\":{}}}}".into(),
                "q: criteria must not be empty",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"score\",\"criteria\":[\"a\"]}}}".into(),
                "q: a score has 2 to 10 levels",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{\"q\":{\"type\":\"score\",\"criteria\":[1,2,3,4,5,6,7,8,9,10,11]}}}".into(),
                "a score has 2 to 10 levels",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"questions\":{}}".into(),
                "at least one question is required",
            ),
            (many, "at most 64 questions"),
            (wide, "q: at most 256 options"),
            (
                "{\"model\":\"x\",\"state\":1,\"images\":[\"a\"],\"questions\":{\"q\":{\"type\":\"noul\"}}}".into(),
                "images: this engine reads text records only",
            ),
            (
                "{\"model\":\"x\",\"state\":1,\"videos\":[\"a\"],\"questions\":{\"q\":{\"type\":\"noul\"}}}".into(),
                "videos: this engine reads text records only",
            ),
        ];
        for (body, needle) in cases {
            expect_err(validate(&parsed(&body), limit), 400, needle);
        }
    }

    /// Upstream: `clef_systemone_test.zig:282`'s 1,024 option cap.
    #[test]
    fn clef_system_one_one_thousand_twenty_four_options_pass_validation_and_more_refuse() {
        let build = |qs: usize, options: usize| {
            let mut body = Map::new();
            body.insert("model".into(), json!("x"));
            body.insert("state".into(), json!(1));
            let mut questions = Map::new();
            for q in 0..qs {
                let mut criteria = Map::new();
                for o in 0..options {
                    criteria.insert(format!("o{o}"), Value::Null);
                }
                questions.insert(
                    format!("q{q}"),
                    json!({"type": "choice", "criteria": Value::Object(criteria)}),
                );
            }
            body.insert("questions".into(), Value::Object(questions));
            Value::Object(body)
        };
        assert!(validate(&build(4, 256), Limit::default()).is_ok());
        expect_err(
            validate(&build(5, 205), Limit::default()),
            400,
            "at most 1024 options in all",
        );
    }
}
