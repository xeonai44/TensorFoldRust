//! ``suffix`` on /v1/completions: a fill-in-the-middle prompt from the
//! tokenizer's own FIM tokens, and its end tokens.
//!
//! Port of the pure pieces of `zig/src/server/completion_fim.zig` (62
//! lines): the Qwen FIM spellings, the end-token spellings, the request
//! validation wording and the prompt-text assembly. The route-level tokenizer
//! walk (`fimIds` through `encodeMasked`) stays a documented gap.

use serde_json::Value;

/// Qwen's FIM spellings in prefix-suffix-middle order: before the prompt's
/// text, before the suffix, before the reply.
///
/// Upstream: `completion_fim.zig:12  pub const marks`.
pub const MARKS: [&str; 3] = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"];
/// Tokens that end a FIM reply beside the model's own end tokens, where the
/// vocabulary holds them whole.
///
/// Upstream: `completion_fim.zig:14  pub const ends`.
pub const ENDS: [&str; 2] = ["<|fim_pad|>", "<|endoftext|>"];

/// What the request offers the suffix checks: the body's suffix, `echo`, the
/// legacy prompt presence and its text shape, and the tokenizer's support.
pub struct Request<'a> {
    pub suffix: Option<&'a Value>,
    pub echo: bool,
    pub has_legacy_prompt: bool,
    pub prompt_is_text: bool,
    pub has_marks: bool,
    pub encode_masked: bool,
}

/// The suffix text to fill around, or None for an ordinary completion.
///
/// Upstream: `completion_fim.zig:18  pub fn prompt`'s checks.
///
/// # Errors
/// The refusal wording for a bad suffix, suffix with echo, a non-text
/// prompt, or a tokenizer without FIM marks or masked encoding.
pub fn suffix_text<'a>(req: &'a Request<'a>) -> Result<Option<&'a str>, &'static str> {
    let Some(suffix) = req.suffix else {
        return Ok(None);
    };
    let Some(text) = suffix.as_str() else {
        return Err("suffix must be a string or null");
    };
    if text.is_empty() {
        return Ok(None); // nothing follows the cursor: an ordinary completion
    }
    if req.echo {
        return Err(
            "suffix and echo cannot be combined: echo would return the fill-in-the-middle prompt",
        );
    }
    if !req.has_legacy_prompt || !req.prompt_is_text {
        return Err(
            "suffix is supported with a text prompt, not token ids, a list or messages",
        );
    }
    if !req.has_marks {
        return Err(
            "suffix is not supported by this model: its tokenizer has no fill-in-the-middle tokens",
        );
    }
    if !req.encode_masked {
        return Err("suffix is not supported by this model's tokenizer");
    }
    Ok(Some(text))
}

/// The text whose marks wrap the prefix and the suffix, in prefix-suffix-middle order.
///
/// Upstream: `completion_fim.zig:34  fn fimIds`'s concat.
#[must_use]
pub fn fim_text(before: &str, after: &str) -> String {
    format!(
        "{}{}{}{}{}",
        MARKS[0], before, MARKS[1], after, MARKS[2]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `completion_fim_test.zig:215`'s refusal wordings, as a pure validation walk.
    #[test]
    fn completions_suffix_validates_text_prompt_echo_marks_and_masked_encoding() {
        let plain = Request {
            suffix: None,
            echo: false,
            has_legacy_prompt: true,
            prompt_is_text: true,
            has_marks: true,
            encode_masked: true,
        };
        assert_eq!(suffix_text(&plain), Ok(None));
        let empty = json!("");
        let empty_req = Request {
            suffix: Some(&empty),
            ..plain
        };
        assert_eq!(suffix_text(&empty_req), Ok(None));
        let int = json!(3);
        let int_req = Request {
            suffix: Some(&int),
            ..plain
        };
        assert_eq!(suffix_text(&int_req), Err("suffix must be a string or null"));
        let text = json!(" def");
        let ok = Request {
            suffix: Some(&text),
            ..plain
        };
        assert_eq!(suffix_text(&ok), Ok(Some(" def")));
        let with_echo = Request {
            suffix: Some(&text),
            echo: true,
            ..plain
        };
        assert_eq!(
            suffix_text(&with_echo),
            Err("suffix and echo cannot be combined: echo would return the fill-in-the-middle prompt")
        );
        let ids_prompt = Request {
            suffix: Some(&text),
            prompt_is_text: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&ids_prompt),
            Err("suffix is supported with a text prompt, not token ids, a list or messages")
        );
        let messages = Request {
            suffix: Some(&text),
            has_legacy_prompt: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&messages),
            Err("suffix is supported with a text prompt, not token ids, a list or messages")
        );
        let no_marks = Request {
            suffix: Some(&text),
            has_marks: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&no_marks),
            Err("suffix is not supported by this model: its tokenizer has no fill-in-the-middle tokens")
        );
        let no_masked = Request {
            suffix: Some(&text),
            encode_masked: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&no_masked),
            Err("suffix is not supported by this model's tokenizer")
        );
        assert_eq!(
            fim_text("abc", "def"),
            "<|fim_prefix|>abc<|fim_suffix|>def<|fim_middle|>"
        );
        assert_eq!(ENDS, ["<|fim_pad|>", "<|endoftext|>"]);
    }
}

#[cfg(test)]
mod route_tests {
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use std::sync::{Arc, Mutex};
    use tower::util::ServiceExt;

    const TOKENIZER_JSON: &str = r#"{"model":{"type":"BPE","vocab":{"H":0,"O":1,"K":2,"<":3,"|":4,"f":5,"i":6,"m":7,"_":8,"s":9,"u":10,"x":11,">":12,
 "<|fim_prefix|>":100,"<|fim_middle|>":101,"<|fim_suffix|>":102,"<|fim_pad|>":103,"<|endoftext|>":104,"<|im_end|>":105},
 "merges":[]},"decoder":{"type":"Fuse"},"added_tokens":[
 {"id":100,"content":"<|fim_prefix|>","single_word":false,"lstrip":false,"rstrip":false,"special":false,"normalized":false},
 {"id":101,"content":"<|fim_middle|>","single_word":false,"lstrip":false,"rstrip":false,"special":false,"normalized":false},
 {"id":102,"content":"<|fim_suffix|>","single_word":false,"lstrip":false,"rstrip":false,"special":false,"normalized":false},
 {"id":103,"content":"<|fim_pad|>","single_word":false,"lstrip":false,"rstrip":false,"special":false,"normalized":false},
 {"id":104,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"special":true,"normalized":false},
 {"id":105,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"special":true,"normalized":false}]}"#;

    struct Capture {
        prompt: Arc<Mutex<Vec<u32>>>,
        eos: Arc<Mutex<Vec<u32>>>,
    }

    impl tensorfold_engine::Engine for Capture {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 4096,
                reasoning: false,
                ..tensorfold_engine::engine::Info::default()
            }
        }
        fn submit(
            &self,
            id: tensorfold_engine::Id,
            request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            *self.prompt.lock().unwrap() = request.prompt.to_vec();
            *self.eos.lock().unwrap() = request.eos.to_vec();
            sink.event(id, tensorfold_engine::event::Event::Prefilled(0));
            sink.event(id, tensorfold_engine::event::Event::Tokens(&[1]));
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

    type Fixture = (
        Arc<crate::AppState>,
        Arc<Mutex<Vec<u32>>>,
        Arc<Mutex<Vec<u32>>>,
        std::path::PathBuf,
    );

    fn fixture(tag: &str, fim_tokens: bool) -> Fixture {
        let dir = std::env::temp_dir().join(format!(
            "tf-fim-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let json = if fim_tokens {
            TOKENIZER_JSON.to_string()
        } else {
            r#"{"model":{"type":"BPE","vocab":{"H":0,"O":1,"K":2,"<|endoftext|>":3},"merges":[],"unk_token":"<|endoftext|>"},"decoder":{"type":"Fuse"},"added_tokens":[{"id":3,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"special":true,"normalized":false}]}"#.to_string()
        };
        std::fs::write(dir.join("tokenizer.json"), json).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let tokenizer = tensorfold_core::Tokenizer::open(&dir).unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![105]));
        let prompt = Arc::new(Mutex::new(Vec::new()));
        let eos = Arc::new(Mutex::new(Vec::new()));
        let engine: Arc<dyn tensorfold_engine::Engine> = Arc::new(Capture {
            prompt: Arc::clone(&prompt),
            eos: Arc::clone(&eos),
        });
        let mut config = crate::Config::new("m".into());
        config.model_ids = vec!["m".into()];
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(crate::AppState::new(config).with_engine(engine, text));
        (state, prompt, eos, dir)
    }

    async fn post(state: Arc<crate::AppState>, body: &str) -> (StatusCode, String) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    /// Upstream: `completion_fim_test.zig:157` prompt ids and end tokens around suffix.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_suffix_marks_go_around_the_texts_and_end_tokens_join_eos() {
        let (state, prompt, eos, dir) = fixture("ok", true);
        let (status, _) = post(
            state,
            r#"{"model":"m","prompt":"HO","suffix":"K","max_tokens":4}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            *prompt.lock().unwrap(),
            vec![100, 0, 1, 102, 2, 101]
        );
        assert_eq!(*eos.lock().unwrap(), vec![105, 103, 104]);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Upstream: `completion_fim_test.zig:181` client text reads as plain text.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_suffix_client_text_reads_as_plain_text() {
        let (state, prompt, _eos, dir) = fixture("plain", true);
        let (status, _) = post(
            state,
            r#"{"model":"m","prompt":"H<|fim_suffix|>","suffix":"K","max_tokens":4}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let spelled = [
            3u32, 4, 5, 6, 7, 8, 9, 10, 5, 5, 6, 11, 4, 12,
        ];
        let mut want = vec![100u32, 0];
        want.extend_from_slice(&spelled);
        want.extend_from_slice(&[102, 2, 101]);
        assert_eq!(*prompt.lock().unwrap(), want);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Upstream: `completion_fim_test.zig:195` absent/null/empty suffix leaves
    /// the prompt as it was.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_suffix_absent_null_or_empty_leaves_prompt_and_end_tokens() {
        for field in ["", ",\"suffix\":null", ",\"suffix\":\"\""] {
            let (state, prompt, eos, dir) = fixture("empty", true);
            let body = format!(
                "{{\"model\":\"m\",\"prompt\":\"HO\",\"max_tokens\":3{field}}}"
            );
            let (status, _) = post(state, &body).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(*prompt.lock().unwrap(), vec![0, 1]);
            assert_eq!(*eos.lock().unwrap(), vec![105]);
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Upstream: `completion_fim_test.zig:213` refusals name the cause before submission.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_suffix_refused_by_name_before_submission() {
        let cases: [(&str, &str, &str); 6] = [
            (
                "notokens",
                r#"{"prompt":"H","suffix":"K"}"#,
                "suffix is not supported by this model: its tokenizer has no fill-in-the-middle tokens",
            ),
            ("ok", r#"{"prompt":"H","suffix":5}"#, "suffix must be a string or null"),
            ("ok", r#"{"prompt":[0],"suffix":"K"}"#, "suffix is supported with a text prompt"),
            ("ok", r#"{"prompt":["H"],"suffix":"K"}"#, "suffix is supported with a text prompt"),
            (
                "ok",
                r#"{"messages":[{"role":"user","content":"H"}],"suffix":"K"}"#,
                "suffix is supported with a text prompt",
            ),
            (
                "ok",
                r#"{"prompt":"H","suffix":"K","echo":true}"#,
                "suffix and echo cannot be combined",
            ),
        ];
        for (i, (kind, body, want)) in cases.iter().enumerate() {
            let (state, prompt, _eos, dir) = fixture(&format!("refuse{i}"), *kind == "ok");
            let (status, text) = post(state, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
            assert!(text.contains(want), "{body}: {text}");
            assert!(prompt.lock().unwrap().is_empty(), "{body}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
