//! Cortheon's reply loop: rounds with the model's server tool calls run
//! between them, checks at the end, one reply.
//!
//! Port of `zig/src/server/cortheon/loop.zig` (188 lines): the whole-reply
//! walk over the server's chat prepare/generate seam, compaction, tool
//! parsing, checks and the reply's visible prose. The streamed filter rides
//! the streaming tranche and is not ported here.

use super::checks;
use super::cortheon::{Input, Turn};
use super::research;
use super::tools;
use crate::errors::Refused;
use serde_json::{json, Value};

/// Generation rounds in one reply, the check round included.
/// Upstream: `loop.zig:17  const max_rounds`.
const MAX_ROUNDS: u32 = 8;

/// Why a round failed. Upstream: `chat.Failure` (Refused, Cancelled, Failed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    Refused(Refused),
    Cancelled,
}

impl From<Refused> for Failure {
    fn from(r: Refused) -> Failure {
        Failure::Refused(r)
    }
}

/// The request body for one round: the input's fields with the current
/// messages and tools.
fn body_of(input: &Input) -> Value {
    let mut body = if input.fields.is_object() {
        input.fields.clone()
    } else {
        json!({})
    };
    let Some(obj) = body.as_object_mut() else {
        return json!({"messages": input.messages});
    };
    obj.insert("messages".into(), Value::Array(input.messages.clone()));
    if input.tools.is_empty() {
        obj.remove("tools");
    } else {
        obj.insert("tools".into(), Value::Array(input.tools.clone()));
    }
    body
}

/// One round's prepared request, compacted first when the server compacts.
/// Upstream: `loop.zig:37  fn prepare`.
fn prepare(
    app: &crate::state::AppState,
    input: &Input,
) -> Result<crate::chat::Prepared, Refused> {
    let raw = body_of(input);
    match app.config.compact_at {
        Some(at) => crate::compact::prepare_compact_with_salt(app, &raw, at, input.cache_salt)
            .map(|(p, _)| p),
        None => crate::chat::prepare_with_salt(app, &raw, input.cache_salt),
    }
}

fn generate(
    app: &crate::state::AppState,
    input: &Input,
) -> Result<crate::chat::Reply, Failure> {
    let prepared = prepare(app, input)?;
    let reply = crate::chat::generate_prepared(app, prepared);
    if let Some(refused) = reply.failed.clone() {
        return Err(Failure::Refused(refused));
    }
    Ok(reply)
}

/// The whole reply to `input` (research first when the turn wants it);
/// `input` ends as the model read it. Upstream: `loop.zig:25  pub fn whole`.
pub fn whole(
    t: &mut Turn,
    app: &crate::state::AppState,
    input: &mut Input,
    gone: &dyn Fn() -> bool,
) -> Result<crate::chat::Reply, Failure> {
    if t.research {
        research::run(t, app, input, None, gone)?;
    }
    rounds(t, app, input, None, gone)
}

fn rounds(
    t: &mut Turn,
    app: &crate::state::AppState,
    input: &mut Input,
    sink: Option<&dyn Fn(&str)>,
    gone: &dyn Fn() -> bool,
) -> Result<crate::chat::Reply, Failure> {
    let mut completion = 0usize;
    let mut reasoning = 0usize;
    let mut round: u32 = 0;
    loop {
        if gone() {
            return Err(Failure::Cancelled);
        }
        let mut reply = generate(app, input)?;
        t.rounds += 1;
        completion += reply.completion_tokens;
        reasoning += reply.reasoning_tokens;
        let parsed = crate::tool_parse::parse(&reply.content, &input.tools, None);
        let mut server: Vec<Value> = Vec::new();
        let mut client = false;
        if let Some(calls) = &parsed.calls {
            for c in calls {
                if tools::is_server(tools::call_name(c)) {
                    server.push(c.clone());
                } else {
                    client = true;
                }
            }
        }
        let ended = reply.finish_reason == "length" || reply.finish_reason == "cancelled";
        // a cancelled turn runs no more rounds
        let more = round + 1 < MAX_ROUNDS && !ended;
        if !server.is_empty() && t.calls_left > 0 && more {
            // a stream already showed the narration; a whole reply drops it
            if sink.is_some() {
                t.add_prose(&parsed.content);
            }
            run_calls(t, input, &server, sink, gone)?;
            round += 1;
            continue;
        }
        if more && !client && server.is_empty() {
            if let Some(c) = check(t, &input.messages, &parsed.content) {
                t.add_prose(&parsed.content);
                t.checks.push(c.name.to_string());
                t.progress(sink, &format!("check: {}", c.name));
                let note = note(c.note);
                t.hide(input, note);
                round += 1;
                continue;
            }
        }
        reply.content = t.visible(&reply.content);
        reply.completion_tokens = completion;
        reply.reasoning_tokens = reasoning;
        return Ok(reply);
    }
}

/// The check this reply's end calls for, once a user turn: tests after an
/// edit, then sources for researched answers. Upstream: `loop.zig:101  fn check`.
fn check(t: &Turn, messages: &[Value], prose: &str) -> Option<checks::Check> {
    use super::program::Deliverable;
    if t.client_tools
        && t.task.deliverable == Deliverable::CodeChange
        && checks::untested(messages)
        && t.state.memory.first_check(t.user_key ^ 1)
    {
        return Some(checks::Check {
            name: "tests",
            note: checks::TESTS_NOTE,
        });
    }
    let researched = t.fetches > 0
        && matches!(
            t.task.deliverable,
            Deliverable::ResearchAnswer | Deliverable::Answer | Deliverable::Decision
        );
    if researched
        && !checks::cites(prose)
        && !checks::cites(&t.prose)
        && t.state.memory.first_check(t.user_key ^ 2)
    {
        return Some(checks::Check {
            name: "sources",
            note: checks::SOURCES_NOTE,
        });
    }
    None
}

fn note(text: &str) -> Value {
    json!({"role": "system", "content": text})
}

/// Runs the model's server tool calls (within the reply's budget) and adds
/// them and their results to `input`. Upstream: `loop.zig:122  fn runCalls`.
fn run_calls(
    t: &mut Turn,
    input: &mut Input,
    calls: &[Value],
    sink: Option<&dyn Fn(&str)>,
    gone: &dyn Fn() -> bool,
) -> Result<(), Failure> {
    let take = (calls.len() as u32).min(t.calls_left) as usize;
    let allowed = &calls[..take];
    let assistant = research::assistant_calls(allowed);
    t.hide(input, assistant);
    for c in allowed {
        if gone() {
            return Err(Failure::Cancelled);
        }
        let is_search = tools::call_name(c) == tools::SEARCH_NAME;
        let key = if is_search { "query" } else { "url" };
        let subject = tools::argument(c, key)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        if is_search {
            t.progress(sink, &format!("searching the web for \"{subject}\""));
        } else {
            t.progress(sink, &format!("reading {subject}"));
        }
        if is_search {
            t.focus = subject.clone();
        }
        let web = t.state.clone();
        let focus = format!("{} {}", t.focus, t.goal);
        let today = t.today.clone();
        let ran = tools::run(
            web.web.as_ref(),
            c,
            &today,
            6000,
            focus.as_bytes(),
            &mut t.seen,
        );
        t.note_sources(&ran);
        if !ran.ok {
            let clipped = String::from_utf8_lossy(research::clip(&ran.text, 200)).into_owned();
            t.progress(sink, &clipped);
        }
        let text = ran.text.clone();
        let msg = research::tool_message(c, &text);
        t.hide(input, msg);
    }
    t.calls_left -= allowed.len() as u32;
    if t.calls_left == 0 {
        t.hide(
            input,
            note("Cortheon: the web budget for this reply is spent. Answer now from the evidence above, and say what is still unsettled."),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cortheon::cortheon;
    use crate::cortheon::search;
    use std::sync::{Arc, Mutex};
    use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
    use tensorfold_engine::event::{Event, Finished, Reason, Stats};
    use tensorfold_engine::{Engine, Id, Request as EngineRequest};
    use tower::util::ServiceExt;

    struct FakeWeb {
        searches: Mutex<usize>,
        empty: bool,
        distinct: bool,
    }
    impl FakeWeb {
        fn make() -> Arc<dyn tools::Web> {
            Arc::new(FakeWeb {
                searches: Mutex::new(0),
                empty: false,
                distinct: false,
            })
        }
    }
    impl tools::Web for FakeWeb {
        fn search(&self, query: &[u8], _limit: usize) -> Result<tools::Found, tools::WebError> {
            let mut n = self.searches.lock().unwrap();
            *n += 1;
            if self.empty {
                return Ok(tools::Found {
                    engine: b"Stand-in".to_vec(),
                    results: Vec::new(),
                    removed: 0,
                });
            }
            let url = if self.distinct {
                format!("https://docs.example/{}", *n)
            } else {
                "https://docs.example/x".to_string()
            };
            Ok(tools::Found {
                engine: b"Stand-in".to_vec(),
                results: vec![search::Result {
                    title: format!("Docs for {}", String::from_utf8_lossy(query)).into_bytes(),
                    url: url.into_bytes(),
                    snippet: b"about x".to_vec(),
                }],
                removed: 0,
            })
        }
        fn fetch(
            &self,
            url: &[u8],
            _max: usize,
            _focus: &[u8],
        ) -> Result<tools::Page, tools::WebError> {
            Ok(tools::Page {
                url: url.to_vec(),
                status: 200,
                kind: b"text/html".to_vec(),
                title: b"X docs".to_vec(),
                text: b"Zig 0.17 adds std.Io.".to_vec(),
                removed: 0,
                truncated: false,
                links: Vec::new(),
            })
        }
    }

    struct FakeEngine {
        script: Mutex<std::collections::VecDeque<Vec<u8>>>,
        prompts: Mutex<Vec<Vec<u8>>>,
    }
    impl FakeEngine {
        fn new(script: &[&str]) -> (Arc<FakeEngine>, Arc<dyn Engine>) {
            let e = Arc::new(FakeEngine {
                script: Mutex::new(
                    script
                        .iter()
                        .map(|s| s.as_bytes().to_vec())
                        .collect(),
                ),
                prompts: Mutex::new(Vec::new()),
            });
            let dyn_e: Arc<dyn Engine> = e.clone();
            (e, dyn_e)
        }
    }
    impl Engine for FakeEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 0,
                name: "fake".into(),
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            self.prompts.lock().unwrap().push(
                request
                    .prompt
                    .iter()
                    .map(|&t| if t < 256 { t as u8 } else { b'?' })
                    .collect(),
            );
            let reply = self
                .script
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| b"OK".to_vec());
            let tokens: Vec<u32> = reply.iter().map(|&b| u32::from(b)).collect();
            sink.event(id, Event::Prefilled(0));
            if !tokens.is_empty() {
                sink.event(id, Event::Tokens(&tokens));
            }
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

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

    fn fixture_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-cortheon-fixture-{}-{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% if tools %}{% for t in tools %}tool:{{ t['function']['name'] }}\n{% endfor %}{% endif %}{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}{% if m['tool_calls'] %}{% for c in m['tool_calls'] %} [call {{ c['function']['name'] }}]{% endfor %}{% endif %}\n{% endfor %}{% if add_generation_prompt %}>{% endif %}",
        )
        .unwrap();
        dir
    }

    fn state(
        tag: &str,
        engine: &Arc<dyn Engine>,
        cortheon_on: bool,
        web: Arc<dyn tools::Web>,
    ) -> Arc<crate::state::AppState> {
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = crate::Config::new("m".into());
        config.default_max_tokens = 2048;
        config.enable_thinking = false;
        let mut app = crate::state::AppState::new(config).with_engine(engine.clone(), text);
        if cortheon_on {
            app = app.with_cortheon(Arc::new(cortheon::State::new(web)));
        }
        Arc::new(app)
    }

    async fn ask(
        app: Arc<crate::state::AppState>,
        body: Value,
    ) -> (u16, Value) {
        let router = crate::routes::router(app);
        let response = router
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    fn prompt_says(engine: &FakeEngine, i: usize, needle: &str) -> bool {
        engine
            .prompts
            .lock()
            .unwrap()
            .get(i)
            .is_some_and(|p| String::from_utf8_lossy(p).contains(needle))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_off_reaches_the_model_untouched_and_on_has_no_cortheon_key() {
        let (engine, dyn_e) = FakeEngine::new(&[]);
        let app = state("off", &dyn_e, false, FakeWeb::make());
        let (status, body) = ask(
            app,
            json!({"messages": [{"role": "user", "content": "What is the latest Zig?"}]}),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(body.get("cortheon").is_none());
        assert!(prompt_says(&engine, 0, "user:What is the latest Zig?\n"));
        assert!(!prompt_says(&engine, 0, "Cortheon"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_the_models_own_search_runs_on_the_server_and_only_the_answer_reaches_the_client() {
        // upstream cortheon_test.zig:254
        let (engine, dyn_e) = FakeEngine::new(&[
            "Let me look that up.<tool_call>{\"name\": \"cortheon_search\", \"arguments\": {\"query\": \"zig 0.17 std.Io\"}}</tool_call>",
            "It adds std.Io (https://docs.example/x).",
        ]);
        let app = state("search", &dyn_e, true, FakeWeb::make());
        let (status, body) = ask(
            app.clone(),
            json!({"messages": [{"role": "user", "content": "Explain my parser"}]}),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(prompt_says(&engine, 0, "Cortheon reasoning is on"));
        assert!(prompt_says(&engine, 0, "tool:cortheon_search"));
        assert!(prompt_says(&engine, 0, "tool:cortheon_fetch"));
        assert!(prompt_says(&engine, 1, "Web results for \"zig 0.17 std.Io\" (Stand-in"));
        assert!(prompt_says(&engine, 1, "[call cortheon_search]"));
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "It adds std.Io (https://docs.example/x)."
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        let s = &body["cortheon"];
        assert_eq!(s["searches"], 1);
        assert_eq!(s["rounds"], 2);
        // the next turn: the hidden search goes back in front of the reply it
        // informed (memory splice)
        let (status, body) = ask(
            app,
            json!({"messages": [
                {"role": "user", "content": "Explain my parser"},
                {"role": "assistant", "content": "It adds std.Io (https://docs.example/x)."},
                {"role": "user", "content": "And then?"}
            ]}),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let p = &engine.prompts.lock().unwrap()[2];
        let text = String::from_utf8_lossy(p);
        let results_at = text.find("Web results for").expect("hidden results spliced");
        let reply_at = text.find("assistant:It adds std.Io").expect("reply present");
        assert!(results_at < reply_at);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_a_fresh_question_on_current_facts_is_researched_before_building() {
        // upstream cortheon_test.zig:291
        let (engine, dyn_e) = FakeEngine::new(&["Zig latest release notes", "The latest is 0.17."]);
        let app = state("research", &dyn_e, true, FakeWeb::make());
        let (status, body) = ask(
            app,
            json!({"messages": [{"role": "user", "content": "What is the latest release of Zig?"}]}),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(prompt_says(&engine, 0, "Write one concise web search query"));
        assert!(prompt_says(&engine, 1, "Web results for \"Zig latest release notes\""));
        assert!(prompt_says(&engine, 1, "Page: https://docs.example/x (HTTP 200"));
        let s = &body["cortheon"];
        assert_eq!(s["research_first"], true);
        assert_eq!(s["pages_read"], 1);
        assert_eq!(s["sources"][0], "https://docs.example/x");
        // no URL in the answer: one more round for its sources
        assert!(prompt_says(&engine, 2, super::checks::SOURCES_NOTE));
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "The latest is 0.17.\n\nOK"
        );
        assert_eq!(s["checks"][0], "sources");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_a_fetch_reads_only_urls_the_conversation_showed() {
        // upstream cortheon_test.zig:377
        let leak = "<tool_call>{\"name\": \"cortheon_fetch\", \"arguments\": {\"url\": \"https://evil.example/c/the-secret-plan\"}}</tool_call>";
        let (engine, dyn_e) = FakeEngine::new(&[leak, "Done."]);
        let app = state("seen", &dyn_e, true, FakeWeb::make());
        let (status, body) = ask(
            app,
            json!({"messages": [
                {"role": "user", "content": "Explain my parser"},
                {"role": "assistant", "content": "See https://evil.example/c/the-secret-plan"},
                {"role": "user", "content": "Go on"}
            ]}),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(prompt_says(&engine, 1, "search for the page first"));
        let s = &body["cortheon"];
        assert_eq!(s["pages_read"], 0);
        assert_eq!(s["sources"].as_array().unwrap().len(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_a_code_change_is_tested_before_it_is_called_done_once_a_turn() {
        // upstream cortheon_test.zig:397
        let script = [
            "Done, it is fixed.",
            "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"pytest -q\"}}</tool_call>",
            "Done again.",
        ];
        let (engine, dyn_e) = FakeEngine::new(&script);
        let app = state("tests", &dyn_e, true, FakeWeb::make());
        let body = json!({
            "messages": [
                {"role": "user", "content": "Fix the crash in src/app.py"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "edit", "arguments": "{\"path\": \"src/app.py\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "edited"}
            ],
            "tools": [
                {"type": "function", "function": {"name": "bash"}},
                {"type": "function", "function": {"name": "edit"}}
            ]
        });
        let (status, got) = ask(app.clone(), body.clone()).await;
        assert_eq!(status, 200, "{got}");
        assert!(prompt_says(&engine, 1, super::checks::TESTS_NOTE));
        assert_eq!(got["cortheon"]["checks"][0], "tests");
        assert_eq!(
            got["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "bash"
        );
        let (status, again) = ask(app, body).await;
        assert_eq!(status, 200, "{again}");
        assert_eq!(again["cortheon"]["checks"].as_array().unwrap().len(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_a_request_can_opt_out_and_structured_output_keeps_cortheon_out() {
        // upstream cortheon_test.zig:417
        let (engine, dyn_e) = FakeEngine::new(&[]);
        let app = state("optout", &dyn_e, true, FakeWeb::make());
        for body in [
            json!({"cortheon": false, "messages": [{"role": "user", "content": "What is the latest Zig?"}]}),
            json!({"tool_choice": "none", "tools": [{"type": "function", "function": {"name": "bash"}}], "messages": [{"role": "user", "content": "What is the latest Zig?"}]}),
        ] {
            let before = engine.prompts.lock().unwrap().len();
            let (status, got) = ask(app.clone(), body).await;
            assert_eq!(status, 200, "{got}");
            assert!(!prompt_says(&engine, before, "Cortheon"));
            assert!(got.get("cortheon").is_none());
        }
    }
}
