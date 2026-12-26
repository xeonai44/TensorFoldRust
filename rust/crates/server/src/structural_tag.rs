//! response_format structural_tag: free text; each structure's begin opens a
//! region its schema holds to its end.
//!
//! Port of `zig/src/server/structural_tag.zig` (211 lines, 3 tests). The Zig
//! `Cx` refusals become owned messages; the built grammar is xgrammar's
//! structural_tag JSON.

use serde_json::{json, Value};

/// The most structures one request may list, and the most triggers.
///
/// Upstream: `structural_tag.zig:12  pub const most`.
pub const MOST: usize = 64;
/// The longest begin, end or trigger, in bytes.
///
/// Upstream: `structural_tag.zig:15  pub const longest`.
pub const LONGEST: usize = 256;
/// The most blanks a region's JSON takes between two tokens.
const BLANKS: i64 = 32;

const FIELD: &str = "response_format structural_tag";
const NO_STRUCTURES: &str =
    "response_format structural_tag needs structures: a non-empty list of {\"begin\", \"schema\", \"end\"}";
const BAD_TRIGGERS: &str =
    "response_format structural_tag triggers must be a non-empty list of non-empty strings";

/// xgrammar's structural tag for `rf` (triggered_tags: text, and a tag
/// wherever a trigger starts), or its refusal.
///
/// Upstream: `structural_tag.zig:21  pub fn build`.
pub fn build(rf: &Value) -> Result<String, String> {
    let structures = rf.get("structures").filter(|v| !v.is_null());
    let Some(structures) = structures else {
        if rf.get("format").is_some_and(|v| !v.is_null()) {
            return Err(format!(
                "{FIELD} takes structures and triggers, not xgrammar's format object"
            ));
        }
        return Err(NO_STRUCTURES.into());
    };
    let Some(list) = structures.as_array().filter(|l| !l.is_empty()) else {
        return Err(NO_STRUCTURES.into());
    };
    if list.len() > MOST {
        return Err(format!("{FIELD} takes at most {MOST} structures"));
    }
    let mut tags = Vec::with_capacity(list.len());
    let mut begins = Vec::with_capacity(list.len());
    for (i, s) in list.iter().enumerate() {
        if !s.is_object() {
            return Err(format!(
                "{FIELD} structures[{i}] must be an object with begin, schema and end"
            ));
        }
        let begin = tag_text(s.get("begin"), i, "begin")?.to_string();
        let end = tag_text(s.get("end"), i, "end")?.to_string();
        let Some(raw) = s.get("schema").filter(|v| !v.is_null()) else {
            return Err(format!(
                "{FIELD} structures[{i}] needs schema (a JSON schema object)"
            ));
        };
        let where_ = format!("{FIELD} structures[{i}].schema");
        let schema = crate::grammar::schema_text(raw, &where_)?;
        let schema_value: Value =
            serde_json::from_str(&schema).map_err(|_| format!("{where_} is not valid JSON"))?;
        let content = json!({
            "type": "json_schema",
            "json_schema": schema_value,
            "max_whitespace_cnt": BLANKS,
        });
        tags.push(json!({
            "type": "tag",
            "begin": begin,
            "end": end,
            "content": content,
        }));
        begins.push(begin);
    }
    let triggers = match rf.get("triggers").filter(|v| !v.is_null()) {
        Some(t) => triggers_value(t, &begins)?,
        None => defaults(&begins),
    };
    let format = json!({
        "type": "triggered_tags",
        "triggers": triggers,
        "tags": tags,
        "stop_after_first": false,
    });
    let doc = json!({
        "type": "structural_tag",
        "format": format,
    });
    let text = crate::json_write::dumps_with(
        &doc,
        &crate::json_write::Options {
            ascii: false,
            compact: true,
        },
    );
    if text.len() > crate::grammar::MAX_TEXT {
        return Err(format!(
            "{FIELD} compiles to {} bytes of grammar, past the {}-byte limit: send fewer or smaller schemas",
            text.len(),
            crate::grammar::MAX_TEXT
        ));
    }
    Ok(text)
}

/// A structure's begin or end: a non-empty string of at most `LONGEST` bytes.
fn tag_text<'a>(v: Option<&'a Value>, i: usize, key: &str) -> Result<&'a str, String> {
    let Some(Value::String(s)) = v else {
        return Err(format!(
            "{FIELD} structures[{i}].{key} must be a non-empty string"
        ));
    };
    if s.is_empty() {
        return Err(format!(
            "{FIELD} structures[{i}].{key} must be a non-empty string"
        ));
    }
    if s.len() > LONGEST {
        return Err(format!(
            "{FIELD} structures[{i}].{key} is {} bytes, past the {LONGEST}-byte limit",
            s.len()
        ));
    }
    Ok(s)
}

/// Without triggers: each distinct begin no shorter begin starts, so every
/// begin starts with exactly one trigger.
fn defaults(begins: &[String]) -> Vec<Value> {
    let mut out = Vec::new();
    for (i, b) in begins.iter().enumerate() {
        let held = begins.iter().enumerate().any(|(j, x)| {
            b.starts_with(x.as_str()) && (x.len() < b.len() || j < i)
        });
        if !held {
            out.push(Value::String(b.clone()));
        }
    }
    out
}

/// Given triggers: distinct, each starting some begin, and every begin
/// starting with exactly one (as xgrammar needs).
fn triggers_value(v: &Value, begins: &[String]) -> Result<Vec<Value>, String> {
    let Some(list) = v.as_array().filter(|l| !l.is_empty()) else {
        return Err(BAD_TRIGGERS.into());
    };
    if list.len() > MOST {
        return Err(format!("{FIELD} takes at most {MOST} triggers"));
    }
    for (k, t) in list.iter().enumerate() {
        let Some(t) = t.as_str().filter(|s| !s.is_empty()) else {
            return Err(BAD_TRIGGERS.into());
        };
        if t.len() > LONGEST {
            return Err(format!(
                "{FIELD} triggers[{k}] is {} bytes, past the {LONGEST}-byte limit",
                t.len()
            ));
        }
        for x in &list[..k] {
            if x.as_str() == Some(t) {
                return Err(format!("{FIELD} trigger {t} is listed twice"));
            }
        }
        if !begins.iter().any(|b| b.starts_with(t)) {
            return Err(format!("{FIELD} trigger {t} starts no structure's begin"));
        }
    }
    for (i, b) in begins.iter().enumerate() {
        let mut first: Option<&str> = None;
        for t in list {
            let t = t.as_str().unwrap_or_default();
            if !b.starts_with(t) {
                continue;
            }
            if let Some(f) = first {
                return Err(format!(
                    "{FIELD} structures[{i}].begin {b} starts with two triggers, {f} and {t}"
                ));
            }
            first = Some(t);
        }
        if first.is_none() {
            return Err(format!(
                "{FIELD} structures[{i}].begin {b} starts with none of the triggers"
            ));
        }
    }
    Ok(list.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar;

    const WEATHER: &str =
        "{\"begin\":\"<weather>\",\"schema\":{\"type\":\"object\",\"required\":[\"city\"]},\"end\":\"</weather>\"}";
    const TIME: &str =
        "{\"begin\":\"<time>\",\"schema\":\"{\\\"type\\\": \\\"object\\\"}\",\"end\":\"</time>\"}";
    const SHORT: &str =
        "{\"begin\":\"<w\",\"schema\":{\"type\":\"object\"},\"end\":\"</w\"}";
    const HEAD: &str = "{\"response_format\":{\"type\":\"structural_tag\"";

    fn spec_text(body: &str) -> String {
        let value: Value = serde_json::from_str(body)
            .unwrap_or_else(|e| panic!("body json {body:?}: {e}"));
        let spec = grammar::spec(&value)
            .expect("the spec")
            .expect("a structural tag");
        assert_eq!(spec.kind, tensorfold_engine::StructureKind::StructuralTag);
        assert_eq!(spec.field, "response_format");
        spec.text
    }

    fn spec_err(body: &str) -> String {
        let value: Value = serde_json::from_str(body)
            .unwrap_or_else(|e| panic!("body json {body:?}: {e}"));
        grammar::spec(&value).expect_err("refused")
    }

    /// Upstream: `structural_tag.zig:148  test "structural_tag: one region, several regions, default and given triggers, in xgrammar's triggered_tags form"`.
    #[test]
    fn structural_tag_one_region_several_regions_default_and_given_triggers_in_xgrammars_triggered_tags_form() {
        let cases: [(&str, &[&str], &[&str]); 4] = [
            (
                &format!("{HEAD},\"structures\":[{WEATHER}]}}}}"),
                &["<weather>"],
                &["<weather>"],
            ),
            (
                &format!("{HEAD},\"structures\":[{WEATHER},{TIME},{WEATHER}]}}}}"),
                &["<weather>", "<time>"],
                &["<weather>", "<time>", "<weather>"],
            ),
            (
                &format!("{HEAD},\"structures\":[{WEATHER},{TIME}],\"triggers\":[\"<\"]}}}}"),
                &["<"],
                &["<weather>", "<time>"],
            ),
            (
                &format!(
                    "{HEAD},\"structures\":[{WEATHER},{SHORT}],\"triggers\":null}}}}"
                ),
                &["<w"],
                &["<weather>", "<w"],
            ),
        ];
        for (body, triggers, begins) in cases {
            let text = spec_text(body);
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(v["type"], json!("structural_tag"));
            let f = &v["format"];
            assert_eq!(f["type"], json!("triggered_tags"));
            assert_eq!(f["stop_after_first"], json!(false));
            let ts: Vec<&str> = f["triggers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_str().unwrap())
                .collect();
            assert_eq!(ts, triggers);
            let tags = f["tags"].as_array().unwrap();
            assert_eq!(tags.len(), begins.len());
            for (t, b) in tags.iter().zip(begins) {
                assert_eq!(t["type"], json!("tag"));
                assert_eq!(t["begin"], json!(b));
                assert_eq!(t["end"], json!(format!("</{}", &b[1..])));
                assert_eq!(t["content"]["type"], json!("json_schema"));
                assert_eq!(t["content"]["json_schema"]["type"], json!("object"));
                assert_eq!(t["content"]["max_whitespace_cnt"], json!(BLANKS));
            }
        }
    }

    /// Upstream: `structural_tag.zig:176  test "structural_tag: an invalid region or trigger list is refused with what is wrong"`.
    #[test]
    fn structural_tag_an_invalid_region_or_trigger_list_is_refused_with_what_is_wrong() {
        let long = format!("<{}>", "a".repeat(LONGEST));
        let mut many = String::from(HEAD);
        many.push_str(",\"structures\":[");
        many.push_str(WEATHER);
        for _ in 0..MOST {
            many.push(',');
            many.push_str(WEATHER);
        }
        many.push_str("]}}");
        let mut lots = format!(
            "{HEAD},\"structures\":[{WEATHER}],\"triggers\":[\"<weather>\""
        );
        for k in 0..MOST {
            lots.push_str(&format!(",\"<w{k}\""));
        }
        lots.push_str("]}}");
        let filler = "x".repeat(grammar::MAX_TEXT);
        let body = |suffix: &str| format!("{}{}", HEAD, suffix);
        let long_body = format!(
            "{}{}",
            HEAD,
            r#","structures":[{"begin":"LONG","schema":{},"end":"</a>"}]}}"#
                .replace("LONG", &long)
        );
        let big_body = format!(
            "{}{}",
            HEAD,
            r#","structures":[{"begin":"<a>","schema":{"description":"FILLER"},"end":"</a>"}]}}"#
                .replace("FILLER", &filler)
        );
        let refused: Vec<(String, &str)> = vec![
            (body("}}"), "needs structures"),
            (body(",\"structures\":[]}}"), "needs structures"),
            (
                body(",\"format\":{\"type\":\"any_text\"}}}"),
                "not xgrammar's format object",
            ),
            (
                body(",\"structures\":[\"<a>\"]}}"),
                "structures[0] must be an object",
            ),
            (
                body(",\"structures\":[{\"begin\":\"\",\"schema\":{},\"end\":\"</a>\"}]}}"),
                "structures[0].begin must be",
            ),
            (
                body(",\"structures\":[{\"begin\":\"<a>\",\"schema\":{}}]}}"),
                "structures[0].end must be",
            ),
            (
                long_body,
                "structures[0].begin is 258 bytes, past the 256-byte limit",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER},{{\"begin\":\"<a>\",\"end\":\"</a>\"}}]}}}}")),
                "structures[1] needs schema",
            ),
            (
                body(",\"structures\":[{\"begin\":\"<a>\",\"schema\":\"{nope\",\"end\":\"</a>\"}]}}"),
                "structures[0].schema is not valid JSON",
            ),
            (
                body(",\"structures\":[{\"begin\":\"<a>\",\"schema\":[1],\"end\":\"</a>\"}]}}"),
                "structures[0].schema must be a JSON schema object",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER}],\"triggers\":[]}}}}")),
                "triggers must be a non-empty list",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER}],\"triggers\":[\"<weather>\",\"[\"]}}}}")),
                "trigger [ starts no structure",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER},{TIME}],\"triggers\":[\"<w\"]}}}}")),
                "structures[1].begin <time> starts with none",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER}],\"triggers\":[\"<\",\"<\"]}}}}")),
                "trigger < is listed twice",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER}],\"triggers\":[\"<\",\"<w\"]}}}}")),
                "structures[0].begin <weather> starts with two triggers, < and <w",
            ),
            (
                body(&format!(",\"structures\":[{WEATHER}],\"triggers\":[\"{long}\"]}}}}")),
                "triggers[0] is 258 bytes",
            ),
            (many, "takes at most 64 structures"),
            (lots, "takes at most 64 triggers"),
            (big_body, "past the 524288-byte limit"),
        ];
        for (body, says) in refused {
            let got = spec_err(&body);
            assert!(got.contains(says), "want {says:?}, got {got:?}");
        }
    }

    /// Upstream: `structural_tag.zig:198  test "structural_tag: requests without it get the spec they get today"`.
    #[test]
    fn structural_tag_requests_without_it_get_the_spec_they_get_today() {
        let none: Value = serde_json::from_str("{\"messages\":[]}").unwrap();
        assert!(grammar::spec(&none).unwrap().is_none());
        let text: Value =
            serde_json::from_str("{\"response_format\":{\"type\":\"text\"}}").unwrap();
        assert!(grammar::spec(&text).unwrap().is_none());
        let obj: Value = serde_json::from_str(
            "{\"response_format\":{\"type\":\"json_object\"}}",
        )
        .unwrap();
        assert_eq!(
            grammar::spec(&obj).unwrap().unwrap().kind,
            tensorfold_engine::StructureKind::Json
        );
        for schema in [
            "{\"type\":\"object\",\"properties\":{\"é\":{}}}",
            "\"{\\\"type\\\": \\\"object\\\"}\"",
            "true",
        ] {
            let body = format!(
                "{{\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"schema\":{schema}}}}}}}"
            );
            let value: Value = serde_json::from_str(&body).unwrap();
            let s = grammar::spec(&value).unwrap().unwrap();
            let raw: Value = serde_json::from_str(schema).unwrap();
            let value = match raw {
                Value::String(inner) => serde_json::from_str(&inner).unwrap(),
                Value::Bool(true) => json!({}),
                other => other,
            };
            let want = crate::json_write::dumps_with(
                &value,
                &crate::json_write::Options {
                    ascii: false,
                    compact: false,
                },
            );
            assert_eq!(s.text, want);
        }
        let bogus: Value =
            serde_json::from_str("{\"response_format\":{\"type\":\"bogus\"}}").unwrap();
        assert_eq!(
            grammar::spec(&bogus).unwrap_err(),
            "response_format type must be text, json_object or json_schema, not 'bogus'"
        );
    }
}
