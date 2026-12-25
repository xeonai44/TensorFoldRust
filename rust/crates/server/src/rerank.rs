//! POST /v1/rerank in #1895's shape, SGLang's request fields too: request
//! parsing and validation, refusal envelopes and the response helpers.
//!
//! Port of `zig/src/server/rerank.zig` (438 lines). The request parser
//! (`parse`), `encode`, `error_body`, `max_length_default` and the flag /
//! content / `top_n` rules are ported whole. The prompt-rendering and engine
//! scoring half (`reply`, `replyOptions`, `validate`, `ready`, `build`) needs
//! the template's rendered spans and the engine's score/decide hooks, which
//! the port's `Text` and ported server surface do not yet expose together
//! (tracked gap: rerank score/decide route).

use crate::errors::{self, Refused};
use crate::json_write;
use crate::pyrepr;
use crate::reply_text::py_strip;
use serde_json::{json, Value};

/// Upstream: `max_length_default` (rerank.zig:38).
pub const MAX_LENGTH_DEFAULT: usize = 8192;

/// The request's fields once checked; `documents` holds each document's
/// text, `given` the item as the request sent it.
///
/// Upstream: `Ask` (rerank.zig:17).
#[derive(Clone, Debug)]
pub struct Ask {
    pub query: String,
    pub documents: Vec<String>,
    pub given: Vec<Value>,
    pub instruct: Option<String>,
    pub top_n: Option<usize>,
    /// #1895's cap on a prompt's tokens: a longer prompt's content is cut from
    /// its end to fit.
    pub max_length: usize,
    pub return_documents: bool,
    pub return_logits: bool,
    pub return_ids: bool,
    /// False refuses a prompt past max_length instead of cutting it (the TEI
    /// and pair-score shapes' default).
    pub truncate: bool,
}

impl Default for Ask {
    fn default() -> Ask {
        Ask {
            query: String::new(),
            documents: Vec::new(),
            given: Vec::new(),
            instruct: None,
            top_n: None,
            max_length: MAX_LENGTH_DEFAULT,
            return_documents: true,
            return_logits: false,
            return_ids: false,
            truncate: true,
        }
    }
}

/// Compact separators and UTF-8 as it is.
///
/// Upstream: `encode` (rerank.zig:47).
pub fn encode(v: &Value) -> String {
    json_write::dumps_with(
        v,
        &json_write::Options {
            ascii: false,
            compact: true,
        },
    )
}

/// The server's error envelope, as every route sends it:
/// `{"error": {"message", "type", ...}}`.
///
/// Upstream: `errorBody` (rerank.zig:52).
pub fn error_body(refused: &Refused) -> Value {
    errors::wrap_error(errors::error_body(refused, "documents"))
}

/// A query or document as the schema reads it; `media` names a well-formed
/// image or video part (unreadable here).
struct Content {
    text: String,
    string: bool,
    empty: bool,
    media: Option<String>,
}

fn content(v: &Value, field: &str) -> Result<Content, Refused> {
    match v {
        Value::String(s) => Ok(Content {
            text: s.clone(),
            string: true,
            empty: s.is_empty(),
            media: None,
        }),
        Value::Object(o) => {
            let Some(s) = crate::json::str_field(v, "text") else {
                return Err(Refused::other(format!(
                    "{field}: an object needs its text as a string"
                )));
            };
            let _ = o;
            Ok(Content {
                text: s.to_string(),
                string: true,
                empty: s.is_empty(),
                media: None,
            })
        }
        Value::Array(items) => {
            let mut out = String::new();
            let mut media: Option<String> = None;
            let mut texts = 0usize;
            for part in items {
                let Some(kind) = crate::json::str_field(part, "type") else {
                    return Err(Refused::other(format!(
                        "{field}: each content part needs a type"
                    )));
                };
                if kind == "text" {
                    let Some(t) = crate::json::str_field(part, "text") else {
                        return Err(Refused::other(format!(
                            "{field}: a text part needs its text as a string"
                        )));
                    };
                    if texts > 0 {
                        out.push(' ');
                    }
                    out.push_str(t);
                    texts += 1;
                } else if kind == "image_url" || kind == "video_url" {
                    let Some(payload) = crate::json::get(part, kind) else {
                        return Err(Refused::other(format!(
                            "{field}: a {kind} part needs its {kind} object"
                        )));
                    };
                    if payload.as_object().and_then(|o| o.get("url")).and_then(Value::as_str).is_none()
                    {
                        return Err(Refused::other(format!(
                            "{field}: a {kind} part needs a url string"
                        )));
                    }
                    if media.is_none() {
                        media = Some(kind.to_string());
                    }
                } else {
                    return Err(Refused::other(format!(
                        "{field}: {kind} is not a content part type"
                    )));
                }
            }
            Ok(Content {
                text: out,
                string: false,
                empty: items.is_empty(),
                media,
            })
        }
        _ => Err(Refused::other(format!(
            "{field}: input should be a string, a {{\"text\"}} object or a list of content parts"
        ))),
    }
}

fn media_refused(kind: &str) -> Refused {
    Refused::request(format!(
        "this reranker reads text: {kind} parts are not supported"
    ))
}

/// top_n as pydantic's lax int takes it: an integer, an integral float or
/// string, or a bool; at least 1.
///
/// Upstream: `topN` (rerank.zig:284).
pub fn top_n(v: &Value) -> Result<usize, Refused> {
    const BAD: &str = "top_n: input should be a valid integer";
    let (digits, negative): (String, bool) = match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    ((-i).to_string(), true)
                } else {
                    (i.to_string(), false)
                }
            } else if let Some(u) = n.as_u64() {
                (u.to_string(), false)
            } else {
                let x = n.as_f64().unwrap_or(f64::NAN);
                if !x.is_finite() || x != x.trunc() || x.abs() >= 9.223_372_036_854_776e18 {
                    return Err(Refused::other(BAD));
                }
                if x < 1.0 {
                    return Err(Refused::other(
                        "Value error, parameter top_n should be larger than 0.",
                    ));
                }
                ((x as u64).to_string(), false)
            }
        }
        Value::Bool(b) => (if *b { "1" } else { "0" }.to_string(), false),
        Value::String(raw) => {
            let stripped = py_strip(raw);
            let (digits, negative) = int_text(stripped, BAD)?;
            if digits.is_empty() {
                return Err(Refused::other(BAD));
            }
            (digits.to_string(), negative)
        }
        _ => return Err(Refused::other(BAD)),
    };
    let n = match digits.parse::<usize>() {
        Ok(n) => n,
        Err(_) => {
            if digits.chars().all(|c| c.is_ascii_digit()) {
                usize::MAX
            } else {
                return Err(Refused::other(BAD));
            }
        }
    };
    if negative || n == 0 {
        return Err(Refused::other(
            "Value error, parameter top_n should be larger than 0.",
        ));
    }
    Ok(n)
}

/// A string's integer as pydantic reads it (sign, single underscores, an
/// all-zero fraction): its digits and sign.
///
/// Upstream: `intText` (rerank.zig:311).
fn int_text(str: &str, bad: &str) -> Result<(String, bool), Refused> {
    let mut rest = str;
    let mut negative = false;
    if rest.starts_with('-') || rest.starts_with('+') {
        negative = rest.starts_with('-');
        rest = &rest[1..];
    }
    let whole: &str = if let Some(dot) = rest.find('.') {
        if dot + 1 == rest.len() {
            return Err(Refused::other(bad)); // "2." has no fraction to be zero
        }
        if !rest[dot + 1..].chars().all(|c| c == '0') {
            return Err(Refused::other(bad));
        }
        &rest[..dot]
    } else {
        rest
    };
    if whole.is_empty() || whole.starts_with('_') || whole.ends_with('_') {
        return Err(Refused::other(bad));
    }
    let bytes = whole.as_bytes();
    let mut out = String::new();
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'_' {
            if bytes[i - 1] == b'_' {
                return Err(Refused::other(bad));
            }
            continue;
        }
        if !c.is_ascii_digit() {
            return Err(Refused::other(bad));
        }
        out.push(c as char);
    }
    Ok((out, negative))
}

/// An optional boolean as pydantic's lax bool takes it (true/false, 0/1, and
/// its yes/no words); null is refused.
///
/// Upstream: `flag` (rerank.zig:340).
pub fn flag(body: &Value, key: &str, default: bool) -> Result<bool, Refused> {
    let Some(v) = body.get(key) else {
        return Ok(default);
    };
    let bad = format!("{key}: input should be a valid boolean");
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i == 0 {
                    return Ok(false);
                }
                if i == 1 {
                    return Ok(true);
                }
                return Err(Refused::other(bad));
            }
            if let Some(x) = n.as_f64() {
                if x == 0.0 {
                    return Ok(false);
                }
                if x == 1.0 {
                    return Ok(true);
                }
            }
            Err(Refused::other(bad))
        }
        Value::String(s) => {
            if s.len() > 8 {
                return Err(Refused::other(bad));
            }
            let low = s.to_ascii_lowercase();
            if ["0", "off", "f", "false", "n", "no"].contains(&low.as_str()) {
                return Ok(false);
            }
            if ["1", "on", "t", "true", "y", "yes"].contains(&low.as_str()) {
                return Ok(true);
            }
            Err(Refused::other(bad))
        }
        _ => Err(Refused::other(bad)),
    }
}

/// The request (#1895's fields and SGLang's): its schema whole first ("Bad
/// Request"), then the handler's checks.
///
/// Upstream: `parse` (rerank.zig:179).
pub fn parse(body: &Value) -> Result<Ask, Refused> {
    let Some(obj) = body.as_object() else {
        return Err(Refused::other("body: input should be a valid dictionary"));
    };
    let query_val = obj
        .get("query")
        .ok_or_else(|| Refused::other("query: field required"))?;
    let query = content(query_val, "query")?;
    let docs_val = obj
        .get("documents")
        .ok_or_else(|| Refused::other("documents: field required"))?;
    let Some(docs) = docs_val.as_array() else {
        return Err(Refused::other("documents: input should be a valid list"));
    };
    let mut parts: Vec<Content> = Vec::with_capacity(docs.len());
    for d in docs {
        parts.push(content(d, "documents")?);
    }
    let instruction_val = match obj.get("instruction") {
        Some(v) => Some(v),
        None => obj.get("instruct"),
    };
    let instruct: Option<String> = match instruction_val {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if s.is_empty() {
                None
            } else {
                Some(s.clone())
            }
        }
        _ => {
            return Err(Refused::other(
                "instruction: input should be a valid string",
            ));
        }
    };
    let top_n_choice: Option<usize> = match obj.get("top_n") {
        None | Some(Value::Null) => None,
        Some(v) => Some(top_n(v)?),
    };
    let max_length: usize = match obj.get("max_length") {
        None | Some(Value::Null) => MAX_LENGTH_DEFAULT,
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                if i < 1 {
                    return Err(Refused::other("max_length: input should be at least 1"));
                }
                i as usize
            } else if let Some(u) = n.as_u64() {
                if u == 0 {
                    return Err(Refused::other("max_length: input should be at least 1"));
                }
                usize::try_from(u).unwrap_or(usize::MAX)
            } else {
                return Err(Refused::other(
                    "max_length: input should be a valid integer",
                ));
            }
        }
        _ => {
            return Err(Refused::other(
                "max_length: input should be a valid integer",
            ));
        }
    };
    let return_documents = flag(body, "return_documents", true)?;
    let return_logits = flag(body, "return_logits", false)?;
    let return_ids = flag(body, "return_prompt_token_ids", false)?;
    // the handler's checks, in its order (serving_rerank.py _validate_request),
    // then this reranker's own
    if query.empty {
        return Err(Refused::request("Query cannot be empty"));
    }
    if query.string && py_strip(&query.text).is_empty() {
        return Err(Refused::request(
            "Query cannot be empty or whitespace only",
        ));
    }
    if parts.is_empty() {
        return Err(Refused::request("Documents cannot be empty"));
    }
    for d in &parts {
        if d.empty {
            return Err(Refused::request(
                "Each document must be a non-empty string",
            ));
        }
        if d.string && py_strip(&d.text).is_empty() {
            return Err(Refused::request(
                "Each document cannot be empty or whitespace only",
            ));
        }
    }
    if let Some(kind) = &query.media {
        return Err(media_refused(kind));
    }
    for d in &parts {
        if let Some(kind) = &d.media {
            return Err(media_refused(kind));
        }
    }
    // whitespace text parts: SGLang leaves them to the model; this reranker
    // refuses a prompt with nothing to read
    if py_strip(&query.text).is_empty() {
        return Err(Refused::request(
            "Query cannot be empty or whitespace only",
        ));
    }
    let mut documents = Vec::with_capacity(parts.len());
    for d in &parts {
        if py_strip(&d.text).is_empty() {
            return Err(Refused::request(
                "Each document cannot be empty or whitespace only",
            ));
        }
        documents.push(d.text.clone());
    }
    Ok(Ask {
        query: query.text,
        documents,
        given: docs.clone(),
        instruct,
        top_n: top_n_choice,
        max_length,
        return_documents,
        return_logits,
        return_ids,
        truncate: true,
    })
}

/// The result of one document's scoring, exposed for the route half.
///
/// Upstream: `Scored` (rerank.zig:41).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scored {
    pub score: f64,
    pub yes: f64,
    pub no: f64,
}

/// score = sigmoid(yes - no), refusing non-finite logits as a failed pass.
///
/// Upstream: `replyOptions`'s row loop (rerank.zig:133).
pub fn score_row(yes: f64, no: f64) -> Result<Scored, Refused> {
    if !yes.is_finite() || !no.is_finite() {
        return Err(Refused::server("rerank inference failed"));
    }
    Ok(Scored {
        score: 1.0 / (1.0 + (no - yes).exp()),
        yes,
        no,
    })
}

/// Upstream's `build` result ordering helper (rerank.zig:376): results best
/// first, equal scores keeping request order, cut to `top_n`.
pub fn order_results(scored: &[Scored], top_n: Option<usize>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scored.len()).collect();
    order.sort_by(|&a, &b| scored[b].score.total_cmp(&scored[a].score));
    let n = top_n.map_or(order.len(), |n| n.min(order.len()));
    order.truncate(n);
    order
}

/// Upstream `pyrepr.repr` of a JSON string, for the route's messages.
pub fn repr_string(s: &str) -> String {
    pyrepr::repr(&json!(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse_text(text: &str) -> Result<Ask, Refused> {
        let body: Value = serde_json::from_str(text).expect("json");
        parse(&body)
    }

    /// Upstream: `rerank_test.zig:305  test "rerank: refusals name their
    /// reasons in the server's envelope and run no score"`.
    #[test]
    fn refusals_name_their_reasons_in_the_servers_envelope() {
        const S: &str = "";
        const H: &str = "invalid_request_error";
        let cases: [(&str, &str, &str); 40] = [
            ("[1]", "body: input should be a valid dictionary", S),
            ("{\"documents\": [\"d\"]}", "query: field required", S),
            ("{\"query\": \"\", \"documents\": [\"d\"]}", "Query cannot be empty", H),
            ("{\"query\": \" \\n\", \"documents\": [\"d\"]}", "Query cannot be empty or whitespace only", H),
            ("{\"query\": \"\\u3000\\u00a0\", \"documents\": [\"d\"]}", "Query cannot be empty or whitespace only", H),
            ("{\"query\": \"q\", \"documents\": [\"\\u001c\\u2028\"]}", "Each document cannot be empty or whitespace only", H),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": -3}", "Value error, parameter top_n should be larger than 0.", S),
            ("{\"query\": [], \"documents\": [\"d\"]}", "Query cannot be empty", H),
            ("{\"query\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}], \"documents\": [\"d\"]}", "this reranker reads text: image_url parts are not supported", H),
            ("{\"query\": [{\"text\": \"q\"}], \"documents\": [\"d\"]}", "query: each content part needs a type", S),
            ("{\"query\": [{\"type\": \"text\", \"text\": 3}], \"documents\": [\"d\"]}", "query: a text part needs its text as a string", S),
            ("{\"query\": [{\"type\": \"bogus\"}], \"documents\": [\"d\"]}", "query: bogus is not a content part type", S),
            ("{\"query\": \"q\", \"documents\": [[{\"type\": \"video_url\"}]]}", "documents: a video_url part needs its video_url object", S),
            ("{\"query\": [{\"type\": \"image_url\", \"image_url\": {}}], \"documents\": [\"d\"]}", "query: a image_url part needs a url string", S),
            ("{\"query\": \"\", \"documents\": \"d\"}", "documents: input should be a valid list", S),
            ("{\"query\": [{\"type\": \"text\", \"text\": \" \"}], \"documents\": [\"d\"]}", "Query cannot be empty or whitespace only", H),
            ("{\"query\": 3, \"documents\": [\"d\"]}", "query: input should be a string, a {\"text\"} object or a list of content parts", S),
            ("{\"query\": \"q\"}", "documents: field required", S),
            ("{\"query\": \"q\", \"documents\": []}", "Documents cannot be empty", H),
            ("{\"query\": \"q\", \"documents\": \"d\"}", "documents: input should be a valid list", S),
            ("{\"query\": \"q\", \"documents\": [\"d\", \"\"]}", "Each document must be a non-empty string", H),
            ("{\"query\": \"q\", \"documents\": [\"\\t\"]}", "Each document cannot be empty or whitespace only", H),
            ("{\"query\": \"q\", \"documents\": [[{\"type\": \"video_url\", \"video_url\": {\"url\": \"v\"}}]]}", "this reranker reads text: video_url parts are not supported", H),
            ("{\"query\": \"q\", \"documents\": [1]}", "documents: input should be a string, a {\"text\"} object or a list of content parts", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": 0}", "Value error, parameter top_n should be larger than 0.", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": \"two\"}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": 1.5}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": 1e19}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": \"1__0\"}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": \"_1\"}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": \"2.5\"}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": \"2.\"}", "top_n: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": \"0\"}", "Value error, parameter top_n should be larger than 0.", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"return_documents\": \"maybe\"}", "return_documents: input should be a valid boolean", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"return_documents\": null}", "return_documents: input should be a valid boolean", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"return_logits\": 2}", "return_logits: input should be a valid boolean", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"instruct\": 2}", "instruction: input should be a valid string", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"max_length\": 0}", "max_length: input should be at least 1", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"max_length\": \"8\"}", "max_length: input should be a valid integer", S),
            ("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": false}", "Value error, parameter top_n should be larger than 0.", S),
        ];
        for (body, want, kind) in cases {
            let err = parse_text(body).expect_err(body);
            assert_eq!(err.message, want, "{body}");
            assert_eq!(err.status(), 400);
            let e = error_body(&err);
            let e = e.get("error").unwrap();
            assert_eq!(e.get("message").unwrap().as_str(), Some(want));
            if kind.is_empty() {
                assert!(e.get("type").is_none(), "{body}");
            } else {
                assert_eq!(e.get("type").unwrap().as_str(), Some(kind));
            }
        }
    }

    /// Upstream: `rerank_test.zig:540  test "rerank: top_n and the flags take
    /// what pydantic's lax mode takes, as SGLang's schema does"`.
    #[test]
    fn top_n_and_flags_take_what_pydantics_lax_mode_takes() {
        let docs = "\"documents\": [\"low\", \"high\", \"mid\"]";
        for n in ["\"2\"", "2.0", "\" 2 \"", "\"+2\"", "\"2.0\"", "\"\\u00a02\\u3000\"", "\"0_2\""] {
            let ask = parse_text(&format!("{{\"query\": \"q\", {docs}, \"top_n\": {n}}}")).unwrap();
            assert_eq!(ask.top_n, Some(2), "{n}");
        }
        for f in ["\"false\"", "0", "\"no\"", "\"OFF\"", "0.0"] {
            let ask = parse_text(&format!(
                "{{\"query\": \"q\", {docs}, \"return_documents\": {f}}}"
            ))
            .unwrap();
            assert!(!ask.return_documents, "{f}");
        }
        for f in ["\"true\"", "1", "\"Yes\"", "\"t\""] {
            let ask = parse_text(&format!(
                "{{\"query\": \"q\", {docs}, \"return_documents\": {f}}}"
            ))
            .unwrap();
            assert!(ask.return_documents, "{f}");
        }
        let ask = parse_text("{\"query\": \"q\", \"instruction\": \"find\", \"documents\": [{\"text\": \"low\"}, {\"text\": \"high\"}]}").unwrap();
        assert_eq!(ask.instruct.as_deref(), Some("find"));
        assert_eq!(ask.documents, vec!["low", "high"]);
        let ask = parse_text("{\"query\": \"q\", \"documents\": [\"d\"], \"instruct\": \"\"}").unwrap();
        assert_eq!(ask.instruct, None);
        let ask = parse_text("{\"query\": \"q\", \"documents\": [\"d\"], \"top_n\": true}").unwrap();
        assert_eq!(ask.top_n, Some(1));
    }

    /// Upstream: `rerank_test.zig:528  test "rerank: text parts join with a
    /// space, as SGLang extracts them"`.
    #[test]
    fn text_parts_join_with_a_space_and_the_document_is_kept_as_sent() {
        let ask = parse_text(
            "{\"query\": [{\"type\": \"text\", \"text\": \"a\"}, {\"type\": \"text\", \"text\": \"b\"}], \"documents\": [[{\"type\": \"text\", \"text\": \"high\"}], \"mid\"]}",
        )
        .unwrap();
        assert_eq!(ask.query, "a b");
        assert_eq!(ask.documents, vec!["high", "mid"]);
        assert_eq!(ask.given[0][0]["text"], "high");
    }

    /// Port-added: ranking and sigmoid scoring.
    #[test]
    fn scores_order_by_relevance_and_ties_keep_request_order() {
        let rows = vec![
            score_row(0.5, 0.0).unwrap(),
            score_row(3.0, -1.0).unwrap(),
            score_row(0.5, 0.0).unwrap(),
        ];
        assert_eq!(order_results(&rows, None), vec![1, 0, 2]);
        assert_eq!(order_results(&rows, Some(2)), vec![1, 0]);
        assert!(score_row(f64::NAN, 0.0).is_err());
        assert_eq!(encode(&json!({"a": 1, "b": "é"})), "{\"a\":1,\"b\":\"é\"}");
    }
}
