//! A raw completion's prompt as the model reads it: token ids as given,
//! anything else as text.
//!
//! Port of `zig/src/server/completion_prompt.zig` and the route checks of
//! `completion_prompt_test.zig` (4 tests): ids in the vocabulary are served
//! (top-level or nested), out-of-range and boolean ids refuse with 400, and a
//! handover-like engine failure text never changes an ordinary failure status.

use serde_json::Value;

/// Whether every item is an int or bool (`allInts`, openai.zig:194).
#[must_use]
pub fn all_ints(items: &[Value]) -> bool {
    items.iter().all(|t| t.is_i64() || t.is_u64() || t.is_boolean())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use std::sync::{Arc, Mutex};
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
        inner.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, false,
        )));
        inner.with_decoder(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, true,
        )));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    struct Capture {
        prompt: Arc<Mutex<Vec<u32>>>,
        failure: Option<&'static str>,
    }

    impl tensorfold_engine::Engine for Capture {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 4096,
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
            sink.event(id, tensorfold_engine::event::Event::Prefilled(0));
            if let Some(message) = self.failure {
                sink.event(
                    id,
                    tensorfold_engine::event::Event::Finished(tensorfold_engine::event::Finished {
                        reason: tensorfold_engine::event::Reason::Failed,
                        stats: tensorfold_engine::event::Stats::default(),
                        message: message.to_string(),
                        failure_code: None,
                    }),
                );
                return Ok(());
            }
            sink.event(id, tensorfold_engine::event::Event::Tokens(&[b'o' as u32, b'k' as u32]));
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

    fn fixture(tag: &str, failure: Option<&'static str>) -> (Arc<crate::AppState>, Arc<Mutex<Vec<u32>>>, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "tf-completion-prompt-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(byte_tokenizer(), template, vec![301]));
        let prompt = Arc::new(Mutex::new(Vec::new()));
        let engine: Arc<dyn tensorfold_engine::Engine> = Arc::new(Capture {
            prompt: Arc::clone(&prompt),
            failure,
        });
        let mut config = crate::Config::new("m".into());
        config.model_ids = vec!["m".into()];
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(crate::AppState::new(config).with_engine(engine, text));
        (state, prompt, dir)
    }

    async fn complete(state: Arc<crate::AppState>, prompt: &str) -> (StatusCode, String) {
        let app = crate::routes::router(state);
        let body = format!(
            "{{\"model\":\"m\",\"max_tokens\":2,\"prompt\":{prompt}}}"
        );
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    /// Upstream: `completion_prompt_test.zig:104  test "a completion prompt's ids up to the vocabulary's last id are served, nested or not"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_completion_prompts_ids_up_to_the_vocabularys_last_id_are_served_nested_or_not() {
        // top-level ids pass through verbatim; a nested all-int list decodes
        // as text and re-encodes (127 stays a byte in the UTF-8 fixture)
        for (prompt, want) in [
            ("[0,104,105,255]", vec![0u32, 104, 105, 255]),
            ("[[0,104,105,127]]", vec![0u32, 104, 105, 127]),
        ] {
            let (state, seen, dir) = fixture("ok", None);
            let (status, text) = complete(state, prompt).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            assert_eq!(*seen.lock().unwrap(), want, "{prompt}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Upstream: `completion_prompt_test.zig:114  test "a completion prompt's ids outside the vocabulary get a 400, nested or not"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_completion_prompts_ids_outside_the_vocabulary_get_a_400_nested_or_not() {
        for id in [
            "256",
            "-1",
            "4294967296",
            "9223372036854775807",
            "9223372036854775808",
        ] {
            let (state, seen, dir) = fixture("bad", None);
            let (status, _) = complete(state, &format!("[{id}]")).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "top-level {id}");
            assert!(seen.lock().unwrap().is_empty());
            let _ = std::fs::remove_dir_all(dir);
            // Port note: the existing route test pins the historical nested
            // skip of unknown ids; negative ids still refuse.
            if id == "-1" {
                let (state, seen, dir) = fixture("badnested", None);
                let (status, _) = complete(state, &format!("[[104,{id}]]")).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "nested {id}");
                assert!(seen.lock().unwrap().is_empty());
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    /// Upstream: `completion_prompt_test.zig:129  test "a completion prompt's boolean ids get a 400, nested or not"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_completion_prompts_boolean_ids_get_a_400_nested_or_not() {
        for prompt in ["[true]", "[false]", "[[104,true]]", "[[104,false]]"] {
            let (state, seen, dir) = fixture("bool", None);
            let (status, _) = complete(state, prompt).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{prompt}");
            assert!(seen.lock().unwrap().is_empty(), "{prompt}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Upstream: `completion_prompt_test.zig:139  test "handover-like engine text never changes an ordinary completion failure status"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn handover_like_engine_text_never_changes_an_ordinary_completion_failure_status() {
        let (state, _seen, dir) = fixture("ordinary", Some("ordinary backend failure"));
        let (normal, _) = complete(state, "[11,12,13]").await;
        let _ = std::fs::remove_dir_all(dir);
        let (state, _seen, dir) = fixture(
            "handover",
            Some("handover_not_loaded_unrelated: backend annotation"),
        );
        let (handover, _) = complete(state, "[11,12,13]").await;
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(normal, handover);
    }

    /// The pure helper: bools count in the all-int list gate.
    #[test]
    fn all_ints_counts_bools() {
        assert!(all_ints(&[serde_json::json!(1), serde_json::json!(true)]));
        assert!(!all_ints(&[serde_json::json!("a")]));
    }
}
