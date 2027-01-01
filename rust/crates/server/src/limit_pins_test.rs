//! Pins for the limits docs/api.md and the README state: one accepted bound and one refused neighbour each.
//!
//! Mirrors `zig/src/server/limit_pins_test.zig` (8 walks), adapted to the
//! port's `Result<_, String>` field helpers and `Store`-backed Responses
//! translation.

use crate::cli;
use crate::cli_args::Usage;
use crate::errors::Refused;
use crate::fields;
use crate::responses_store::Store;
use crate::responses_translate;
use serde_json::{Map, Value, json};

fn fill(n: usize, ch: char) -> String {
    std::iter::repeat_n(ch, n).collect()
}

fn metadata_request(pairs: usize, key: &str, value: &str) -> Value {
    let mut meta = Map::new();
    for i in 0..pairs {
        meta.insert(format!("{key}{i}"), json!(value));
    }
    json!({"model": "m", "input": "hi", "metadata": meta})
}

fn parse_argv(argv: &[String]) -> Result<crate::cli_args::Args, String> {
    let mut u = Usage::default();
    cli::parse(argv, &mut u).map_err(|_| u.message)
}

fn append_values(flag: &str, count: usize, scheme: &str) -> Vec<String> {
    let mut argv = vec!["m".to_string()];
    for i in 0..count {
        argv.push(format!("{flag}={scheme}h{i}.example.com"));
    }
    argv
}

/// Upstream: `limit_pins_test.zig:44  test "limit pins: sampling numbers at their documented bounds"`.
#[test]
fn limit_pins_sampling_numbers_at_their_documented_bounds() {
    for text in [
        r#"{"min_p":0}"#,
        r#"{"min_p":1}"#,
        r#"{"frequency_penalty":-2}"#,
        r#"{"frequency_penalty":2}"#,
        r#"{"presence_penalty":-2}"#,
        r#"{"presence_penalty":2}"#,
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert!(fields::parse_numbers(&body).is_ok(), "{text}");
    }
    let stored = fields::parse_numbers(&json!({
        "min_p": 0.25, "frequency_penalty": -1.5, "presence_penalty": 2
    }))
    .unwrap();
    assert_eq!(stored["min_p"], json!(0.25));
    assert_eq!(stored["frequency_penalty"], json!(-1.5));
    assert_eq!(stored["presence_penalty"], json!(2.0));
    for (text, want) in [
        (
            r#"{"min_p":-0.5}"#,
            "min_p must be between 0 and 1, or null",
        ),
        (r#"{"min_p":1.5}"#, "min_p must be between 0 and 1, or null"),
        (
            r#"{"frequency_penalty":-2.5}"#,
            "frequency_penalty must be between -2 and 2, or null",
        ),
        (
            r#"{"frequency_penalty":2.5}"#,
            "frequency_penalty must be between -2 and 2, or null",
        ),
        (
            r#"{"presence_penalty":2.5}"#,
            "presence_penalty must be between -2 and 2, or null",
        ),
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            fields::parse_numbers(&body),
            Err(want.to_string()),
            "{text}"
        );
    }
}

/// Upstream: `limit_pins_test.zig:73  test "limit pins: n takes one through sixteen choices"`.
#[test]
fn limit_pins_n_takes_one_through_sixteen_choices() {
    for text in [r#"{}"#, r#"{"n":null}"#, r#"{"n":1}"#] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(fields::choice_count(&body), Ok(1), "{text}");
    }
    assert_eq!(fields::choice_count(&json!({"n": 3})), Ok(3));
    assert_eq!(fields::choice_count(&json!({"n": 16})), Ok(16));
    for text in [
        r#"{"n":0}"#,
        r#"{"n":17}"#,
        r#"{"n":-1}"#,
        r#"{"n":"2"}"#,
        r#"{"n":2.0}"#,
        r#"{"n":true}"#,
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            fields::choice_count(&body),
            Err("n must be an integer between 1 and 16".to_string()),
            "{text}"
        );
    }
}

/// Upstream: `limit_pins_test.zig:87  test "limit pins: Responses and the one-reply routes keep n at one"`.
#[test]
fn limit_pins_responses_and_the_one_reply_routes_keep_n_at_one() {
    let store = Store::default();
    for text in [
        r#"{"input":"hi"}"#,
        r#"{"input":"hi","n":null}"#,
        r#"{"input":"hi","n":1}"#,
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert!(
            responses_translate::translate(&body, &store).is_ok(),
            "{text}"
        );
    }
    for text in [r#"{"n":2}"#, r#"{"n":16}"#, r#"{"n":"1"}"#, r#"{"n":0}"#] {
        let mut req: Value = serde_json::from_str(text).unwrap();
        req.as_object_mut()
            .unwrap()
            .insert("input".into(), json!("hi"));
        let got = match responses_translate::translate(&req, &store) {
            Ok(_) => panic!("{text} parsed"),
            Err(got) => got,
        };
        assert_eq!(
            got.message, "n must be 1; multiple choices are not supported",
            "{text}"
        );
        assert_eq!(
            fields::single_choice(&req),
            Err("n must be 1; multiple choices are not supported".to_string()),
            "{text}"
        );
    }
}

/// Upstream: `limit_pins_test.zig:103  test "limit pins: top_logprobs stays within twenty"`.
#[test]
fn limit_pins_top_logprobs_stays_within_twenty() {
    assert_eq!(
        fields::probability_options(&json!({"n": 1}), true),
        Ok(None)
    );
    assert_eq!(
        fields::probability_options(&json!({"n": 1, "logprobs": true, "top_logprobs": 0}), true),
        Ok(Some(0))
    );
    assert_eq!(
        fields::probability_options(&json!({"n": 1, "logprobs": true, "top_logprobs": 20}), true),
        Ok(Some(20))
    );
    for (text, want) in [
        (
            r#"{"logprobs":true,"top_logprobs":21}"#,
            "top_logprobs must be an integer between 0 and 20, or null",
        ),
        (
            r#"{"logprobs":true,"top_logprobs":-1}"#,
            "top_logprobs must be an integer between 0 and 20, or null",
        ),
        (
            r#"{"top_logprobs":2}"#,
            "top_logprobs requires logprobs: true",
        ),
        (
            r#"{"logprobs":false,"top_logprobs":2}"#,
            "top_logprobs requires logprobs: true",
        ),
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            fields::probability_options(&body, true),
            Err(want.to_string()),
            "{text}"
        );
    }
}

/// Upstream: `limit_pins_test.zig:123  test "limit pins: a nonempty logit_bias is refused by name"`.
#[test]
fn limit_pins_a_nonempty_logit_bias_is_refused_by_name() {
    assert!(fields::parse_numbers(&json!({})).is_ok());
    assert!(fields::parse_numbers(&json!({"logit_bias": {}})).is_ok());
    assert!(fields::parse_numbers(&json!({"logit_bias": null})).is_ok());
    for text in [
        r#"{"logit_bias":{"42":-100}}"#,
        r#"{"logit_bias":[1,2]}"#,
        r#"{"logit_bias":true}"#,
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            fields::parse_numbers(&body),
            Err("logit_bias is not supported by this server".to_string()),
            "{text}"
        );
    }
}

/// Upstream: `limit_pins_test.zig:142  test "limit pins: completions logprobs stays within twenty"`.
#[test]
fn limit_pins_completions_logprobs_stays_within_twenty() {
    assert_eq!(fields::completion_logprobs(&json!({}), true), Ok(None));
    assert_eq!(
        fields::completion_logprobs(&json!({"logprobs": 0}), true),
        Ok(Some(0))
    );
    assert_eq!(
        fields::completion_logprobs(&json!({"logprobs": 20}), true),
        Ok(Some(20))
    );
    for text in [
        r#"{"logprobs":21}"#,
        r#"{"logprobs":-1}"#,
        r#"{"logprobs":true}"#,
    ] {
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            fields::completion_logprobs(&body, true),
            Err("logprobs must be an integer between 0 and 20, or null".to_string()),
            "{text}"
        );
    }
}

/// Upstream: `limit_pins_test.zig:161  test "limit pins: Responses metadata caps"`.
#[test]
fn limit_pins_responses_metadata_caps() {
    let store = Store::default();
    let key62 = fill(62, 'k');
    let key63 = fill(63, 'k');
    let key64 = fill(64, 'k');
    let val512 = fill(512, 'v');
    let val513 = fill(513, 'v');
    assert!(responses_translate::translate(&metadata_request(16, &key62, &val512), &store).is_ok());
    let message =
        "metadata must be at most 16 string pairs (keys up to 64 characters, values up to 512)";
    let cases: Vec<Value> = vec![
        metadata_request(17, &key62, &val512),
        metadata_request(1, &key64, "v"),
        metadata_request(1, &key63, &val513),
        json!({"model": "m", "input": "hi", "metadata": {"k": 1}}),
    ];
    for body in cases {
        let got = match responses_translate::translate(&body, &store) {
            Ok(_) => panic!("metadata accepted"),
            Err(got) => got,
        };
        assert_eq!(got, Refused::request(message));
    }
}

/// Upstream: `limit_pins_test.zig:192  test "limit pins: serve flags at their documented bounds"`.
#[test]
fn limit_pins_serve_flags_at_their_documented_bounds() {
    let off = parse_argv(&["m".into(), "--cfg-gamma".into(), "0".into()]).unwrap();
    assert_eq!(off.cfg.gamma, 0.0);
    let top = parse_argv(&["m".into(), "--cfg-gamma".into(), "5".into()]).unwrap();
    assert_eq!(top.cfg.gamma, 5.0);
    for v in ["5.5", "-0.5"] {
        assert_eq!(
            parse_argv(&["m".into(), "--cfg-gamma".into(), v.into()]),
            Err("--cfg-gamma must be 0 (off) or 1 (unguided) through 5".to_string())
        );
    }
    let share = parse_argv(&["m".into(), "--decode-share".into(), "0".into()]).unwrap();
    assert_eq!(share.decode_share, Some(0.0));
    for v in ["1", "-0.1"] {
        let got = parse_argv(&["m".into(), "--decode-share".into(), v.into()]).unwrap_err();
        assert!(
            got.starts_with("argument --decode-share: expected a share from 0 to under 1: "),
            "{got}"
        );
    }
    assert!(parse_argv(&["m".into(), "--snapshot-dir".into(), "none".into()]).is_ok());
    assert!(parse_argv(&["m".into(), "--max-snapshots".into(), "0".into()]).is_ok());
    assert!(parse_argv(&["m".into(), "--snapshot-dir".into(), "cache".into()]).is_err());
    assert!(parse_argv(&["m".into(), "--max-snapshots".into(), "3".into()]).is_err());
    let hosts = parse_argv(&append_values("--allowed-host", 64, "")).unwrap();
    assert_eq!(hosts.allowed_host.len(), 64);
    assert_eq!(
        parse_argv(&append_values("--allowed-host", 65, "")),
        Err("at most 64 --allowed-host and 64 --allowed-origin entries are allowed".to_string())
    );
    let origins = parse_argv(&append_values("--allowed-origin", 64, "https://")).unwrap();
    assert_eq!(origins.allowed_origin.len(), 64);
    assert_eq!(
        parse_argv(&append_values("--allowed-origin", 65, "https://")),
        Err("at most 64 --allowed-host and 64 --allowed-origin entries are allowed".to_string())
    );
}
