//! TensorFold token streams: committed token ids beside ordinary SSE deltas.
//!
//! Port of `zig/src/server/token_stream.zig` (63 lines). The wire helpers and
//! request validation are ported; the route-level stream-capture walks in
//! `token_stream_test.zig` depend on the port's stream bridge and remain
//! documented gaps.

use crate::errors::Refused;
use serde_json::{json, Map, Value};

/// Wire versions this server implements.
///
/// Upstream: `token_stream.zig:9  pub const versions`.
pub const VERSIONS: [u32; 1] = [1];

/// The streamed ids' offset cursor.
///
/// Upstream: `token_stream.zig:10  pub const Cursor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub count: usize,
    pub last: Option<u32>,
}

/// Whether a request asked for a tensorfold token stream; refuses unsupported
/// versions, non-streaming requests and Cortheon.
///
/// Upstream: `token_stream.zig:12  pub fn requested`.
///
/// # Errors
/// [`Refused`] with the exact wire refusal wording.
pub fn requested(
    body: &Value,
    streaming: bool,
    cortheon: bool,
) -> Result<bool, Refused> {
    let Some(options) = body.get("stream_options") else {
        return Ok(false);
    };
    let Some(version) = options.get("tensorfold_token_stream_version") else {
        return Ok(false);
    };
    if !version.is_i64() || version.as_i64() != Some(1) {
        return Err(Refused::request(
            "stream_options.tensorfold_token_stream_version must be the integer 1",
        ));
    }
    if !streaming || body.get("stream").and_then(Value::as_bool) != Some(true) {
        return Err(Refused::request(
            "tensorfold token streams require stream: true",
        ));
    }
    if cortheon {
        return Err(Refused::request(
            "tensorfold token stream version 1 does not support Cortheon's multi-round replies",
        ));
    }
    Ok(true)
}

/// One `tensorfold.token.chunk` object.
///
/// Upstream: `token_stream.zig:34  fn payload`.
#[must_use]
pub fn payload(id: &str, model: &str, offset: usize, ids: &[u32]) -> Value {
    let mut out = Map::new();
    out.insert("object".into(), json!("tensorfold.token.chunk"));
    out.insert("version".into(), json!("1"));
    out.insert("id".into(), json!(id));
    out.insert("model".into(), json!(model));
    out.insert("offset".into(), json!(offset));
    out.insert("token_ids".into(), token_ids(ids));
    Value::Object(out)
}

/// Upstream: `token_stream.zig:46  pub fn tokenIds`.
#[must_use]
pub fn token_ids(ids: &[u32]) -> Value {
    Value::Array(ids.iter().map(|&id| json!(id)).collect())
}

/// Adds the `tensorfold_stream` anchor to an ordinary delta chunk.
///
/// Upstream: `token_stream.zig:53  pub fn anchor`.
pub fn anchor(out: &mut Map<String, Value>, cursor: Cursor, delta: Option<&Value>) {
    let mut value = Map::new();
    value.insert("version".into(), json!("1"));
    value.insert("token_count".into(), json!(cursor.count));
    value.insert(
        "token_id".into(),
        cursor.last.map_or(Value::Null, |id| json!(id)),
    );
    // each logprob entry's raw token position, in the shape of the chunk's logprobs
    if let Some(at) = delta
        .and_then(|d| d.get("logprob_positions"))
    {
        value.insert("logprob_positions".into(), at.clone());
    }
    out.insert("tensorfold_stream".into(), Value::Object(value));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(version: Option<Value>, stream: Option<Value>) -> Value {
        let mut b = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 512,
            "return_token_ids": true
        });
        if let Some(s) = stream {
            b["stream"] = s;
        }
        let mut opts = Map::new();
        if let Some(v) = version {
            opts.insert("tensorfold_token_stream_version".into(), v);
        }
        b["stream_options"] = Value::Object(opts);
        b
    }

    /// Upstream: `token_stream_test.zig:459  test "token stream: unsupported versions and nonstreaming or Cortheon chat refuse before submission"` (the pure requested() surface).
    #[test]
    fn token_stream_unsupported_versions_and_nonstreaming_or_cortheon_chat_refuse() {
        for version in [
            json!(0),
            json!(2),
            json!(true),
            json!("1"),
            json!(1.0),
            Value::Null,
        ] {
            let b = body(Some(version), Some(json!(true)));
            assert!(requested(&b, true, false).is_err());
        }
        for stream in [json!(false), json!(1), json!("true"), Value::Null] {
            let b = body(Some(json!(1)), Some(stream));
            assert!(requested(&b, true, false).is_err());
        }
        let ok = body(Some(json!(1)), Some(json!(true)));
        assert_eq!(requested(&ok, true, false), Ok(true));
        assert!(requested(&ok, true, true).is_err());
        // fewer than two stream options: not asked at all
        assert_eq!(requested(&json!({"stream": true}), true, false), Ok(false));
    }

    /// Upstream: `token_stream_test.zig:190  test "token stream: committed token ids arrive with contiguous offsets and semantic anchors"` (the payload/anchor shape).
    #[test]
    fn token_stream_payload_and_anchor_carry_offsets_ids_and_positions() {
        let p = payload("chatcmpl-abc", "m", 3, &[79, 75, 0]);
        assert_eq!(p["object"], "tensorfold.token.chunk");
        assert_eq!(p["version"], "1");
        assert_eq!(p["id"], "chatcmpl-abc");
        assert_eq!(p["offset"], 3);
        assert_eq!(p["token_ids"], json!([79, 75, 0]));
        let delta = json!({"content": "x", "logprob_positions": {"content": [3, 4]}});
        let mut out = Map::new();
        anchor(
            &mut out,
            Cursor {
                count: 8,
                last: Some(0),
            },
            Some(&delta),
        );
        assert_eq!(
            out["tensorfold_stream"],
            json!({
                "version": "1",
                "token_count": 8,
                "token_id": 0,
                "logprob_positions": {"content": [3, 4]}
            })
        );
        let mut empty = Map::new();
        anchor(
            &mut empty,
            Cursor {
                count: 0,
                last: None,
            },
            None,
        );
        assert_eq!(empty["tensorfold_stream"]["token_id"], Value::Null);
        assert_eq!(VERSIONS, [1]);
    }
}
