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

#[cfg(test)]
mod stream_route_tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use serde_json::Value;
    use std::sync::Arc;
    use tower::util::ServiceExt;

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("the byte vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    struct Script;

    impl tensorfold_engine::Engine for Script {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 4096,
                ..tensorfold_engine::engine::Info::default()
            }
        }
        fn submit(
            &self,
            id: tensorfold_engine::Id,
            _request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            sink.event(id, tensorfold_engine::event::Event::Prefilled(0));
            sink.event(
                id,
                tensorfold_engine::event::Event::Tokens(&[b'O' as u32, b'K' as u32, 0]),
            );
            sink.event(id, tensorfold_engine::event::Event::Tokens(&[b'X' as u32]));
            sink.event(
                id,
                tensorfold_engine::event::Event::Finished(tensorfold_engine::event::Finished {
                    reason: tensorfold_engine::event::Reason::Stop,
                    stats: tensorfold_engine::event::Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: tensorfold_engine::Id) {}
        fn status(&self, _s: &mut [u32]) -> tensorfold_engine::engine::Status {
            tensorfold_engine::engine::Status::default()
        }
        fn memory(&self, _r: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    fn fixture(tag: &str) -> (Arc<crate::AppState>, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "tf-token-stream-{tag}-{}-{}",
            std::process::id(),
            crate::clock::now_ns()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
        )
        .unwrap();
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![0]));
        let engine: Arc<dyn tensorfold_engine::Engine> = Arc::new(Script);
        let mut config = crate::Config::new("m".into());
        config.model_ids = vec!["m".into()];
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(crate::AppState::new(config).with_engine(engine, text));
        (state, dir)
    }

    fn sha256(tokens: &[u32]) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for (i, t) in tokens.iter().enumerate() {
            if i > 0 {
                h.update(b",");
            }
            h.update(t.to_string().as_bytes());
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Upstream: `token_stream_test.zig:190  test "token stream: committed token ids arrive with contiguous offsets and semantic anchors"` (the live chat/completions stream walk).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn token_stream_committed_ids_arrive_with_contiguous_offsets_and_semantic_anchors() {
        for is_chat in [false, true] {
            let (state, dir) = fixture(if is_chat { "chat" } else { "completion" });
            let body = if is_chat {
                r#"{"model":"m","messages":[{"role":"user","content":"x"}],"stream":true,"max_tokens":512,"return_token_ids":true,"stream_options":{"tensorfold_token_stream_version":1}}"#
            } else {
                r#"{"model":"m","prompt":[1],"stream":true,"max_tokens":512,"return_token_ids":true,"stream_options":{"tensorfold_token_stream_version":1}}"#
            };
            let app = crate::routes::router(state);
            let response = app
                .oneshot(
                    HttpRequest::builder()
                        .method("POST")
                        .uri(if is_chat { "/v1/chat/completions" } else { "/v1/completions" })
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&bytes);
            let events: Vec<Value> = text
                .lines()
                .filter_map(|l| l.strip_prefix("data: ").filter(|d| *d != "[DONE]"))
                .filter_map(|d| serde_json::from_str(d).ok())
                .collect();
            let mut ids: Vec<u32> = Vec::new();
            let mut final_runtime: Option<Value> = None;
            let mut usage_completion: Option<u64> = None;
            for event in &events {
                if event.get("object").and_then(Value::as_str) == Some("tensorfold.token.chunk") {
                    assert_eq!(event["version"], json!("1"));
                    assert_eq!(event["offset"], json!(ids.len()));
                    for v in event["token_ids"].as_array().unwrap() {
                        ids.push(v.as_u64().unwrap() as u32);
                    }
                } else if event.get("choices").is_some() {
                    let anchor = event.get("tensorfold_stream").expect("token anchor");
                    assert_eq!(anchor["version"], json!("1"));
                    assert_eq!(anchor["token_count"], json!(ids.len()));
                    if ids.is_empty() {
                        assert!(anchor["token_id"].is_null());
                    } else {
                        assert_eq!(anchor["token_id"], json!(*ids.last().unwrap()));
                    }
                }
                if event.get("usage").is_some() {
                    usage_completion = event["usage"]["completion_tokens"].as_u64();
                }
                if event.get("tensorfold").is_some() {
                    final_runtime = Some(event["tensorfold"].clone());
                }
            }
            assert_eq!(ids, vec![b'O' as u32, b'K' as u32, 0]);
            assert_eq!(usage_completion, Some(3));
            let runtime = final_runtime.expect("final reply runtime");
            assert_eq!(runtime["token_ids"], json!([b'O' as u32, b'K' as u32, 0]));
            assert_eq!(runtime["token_sha256"], json!(sha256(&ids)));
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
