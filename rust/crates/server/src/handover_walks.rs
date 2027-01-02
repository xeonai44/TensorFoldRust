//! Mirrored host route walks for the handover HTTP surface
//! (`zig/src/server/handover_http_test.zig`, plus the absent-flag walk in
//! `late_system_test.zig:243`).
//!
//! The upstream walks spin a full lane host, fake target and rows disk root
//! per serving process. Here the routes, registry, plan/prepare and engine
//! ask seam are driven through the axum router over an in-process engine that
//! speaks the handover ask protocol: scopes, kept prompt states and bundles
//! live in synthetic maps shared by the session servers (the disk root), and
//! chat submissions record the scope they ran in and report the kept state's
//! length as their cached tokens. The real bundle/rows engine loop is covered
//! by the lanes `handover_engine` walks.
//!
//! Labelled adaptations: no filesystem bundle tree, mode-based delete failure
//! or live lane host; the planted restore/corrupt failures are engine knobs
//! on the fake.

use crate::responses_ws::Responder;
use crate::state::{AppState, Text};
use axum::body::Body;
use axum::http::Request as HttpRequest;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
use tensorfold_engine::event::{Event, FailureCode, Finished, Reason, Stats};
use tensorfold_engine::request::Request as EngineRequest;
use tensorfold_engine::{Engine, Id};
use tower::util::ServiceExt as _;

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
    let mut vocab =
        ahash::HashMap::<String, u32>::with_capacity_and_hasher(256, ahash::RandomState::default());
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

fn template_dir(tag: &str) -> std::path::PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tf-handover-walk-{}-{}-{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}>{% endif %}",
    )
    .unwrap();
    dir
}

#[derive(Clone)]
struct FakeBundle {
    token_sha256: String,
    identity: u64,
    prompt: Vec<u32>,
    at: u32,
    expires_ms: i64,
    corrupt: Option<String>,
}

#[derive(Clone, Debug)]
struct AskSeen {
    op: tensorfold_lanes::rows_ask::Op,
    scope: u64,
    id_hex: String,
    token_sha256: String,
    prompt: Vec<u32>,
    starts: Vec<u32>,
}

#[derive(Clone, Debug)]
struct ChatSeen {
    scope: u64,
    prompt_len: usize,
}

struct HandoverFake {
    identity: u64,
    imprint_enabled: bool,
    bundles: Arc<Mutex<HashMap<String, FakeBundle>>>,
    scopes: Mutex<HashSet<u64>>,
    states: Mutex<HashMap<u64, Vec<u32>>>,
    asks: Mutex<Vec<AskSeen>>,
    chats: Mutex<Vec<ChatSeen>>,
    refuse_restore_once: AtomicBool,
    fail_open: Mutex<Option<String>>,
    fail_export: Mutex<Option<String>>,
}

impl HandoverFake {
    fn new(identity: u64, bundles: Arc<Mutex<HashMap<String, FakeBundle>>>) -> Arc<Self> {
        Arc::new(HandoverFake {
            identity,
            imprint_enabled: true,
            bundles,
            scopes: Mutex::new(HashSet::new()),
            states: Mutex::new(HashMap::new()),
            asks: Mutex::new(Vec::new()),
            chats: Mutex::new(Vec::new()),
            refuse_restore_once: AtomicBool::new(false),
            fail_open: Mutex::new(None),
            fail_export: Mutex::new(None),
        })
    }

    fn asks(&self) -> Vec<AskSeen> {
        self.asks.lock().unwrap().clone()
    }

    fn chats(&self) -> Vec<ChatSeen> {
        self.chats.lock().unwrap().clone()
    }

    fn answer_handover(&self, a: &mut tensorfold_lanes::rows_ask::Ask) {
        use tensorfold_lanes::rows_ask::Op;
        let result: Result<(), String> = match a.op {
            Op::ScopeOpen => {
                if let Some(name) = self.fail_open.lock().unwrap().take() {
                    Err(name)
                } else {
                    self.scopes.lock().unwrap().insert(a.scope);
                    Ok(())
                }
            }
            Op::ScopeDrop => {
                self.scopes.lock().unwrap().remove(&a.scope);
                self.states.lock().unwrap().remove(&a.scope);
                if !a.id_hex.is_empty() {
                    self.bundles.lock().unwrap().remove(&a.id_hex);
                }
                Ok(())
            }
            Op::ExportState => {
                if let Some(name) = self.fail_export.lock().unwrap().take() {
                    Err(name)
                } else if !self.scopes.lock().unwrap().contains(&a.scope) {
                    Err("HandoverNoState".to_string())
                } else {
                    let state = self.states.lock().unwrap().get(&a.scope).cloned();
                    match state {
                        Some(prompt) if prompt == a.prompt => {
                            let at = prompt.len() as u32;
                            self.bundles.lock().unwrap().insert(
                                a.id_hex.clone(),
                                FakeBundle {
                                    token_sha256: a.token_sha256.clone(),
                                    identity: self.identity,
                                    prompt,
                                    at,
                                    expires_ms: a.expires_ms,
                                    corrupt: None,
                                },
                            );
                            a.at = at;
                            a.identity = self.identity;
                            Ok(())
                        }
                        _ => Err("HandoverNoState".to_string()),
                    }
                }
            }
            Op::ImportState => {
                let bundle = self.bundles.lock().unwrap().get(&a.id_hex).cloned();
                match bundle {
                    None => Err("HandoverNotFound".to_string()),
                    Some(b) => {
                        if b.token_sha256 != a.token_sha256 || a.now_ms >= b.expires_ms {
                            Err("HandoverDenied".to_string())
                        } else {
                            a.proven = true;
                            if let Some(detail) = &b.corrupt {
                                let bytes = detail.as_bytes();
                                let n = bytes.len().min(a.detail.len());
                                a.detail[..n].copy_from_slice(&bytes[..n]);
                                Err("HandoverCorrupt".to_string())
                            } else if b.identity != self.identity {
                                Err("HandoverForeignBuild".to_string())
                            } else if b.prompt != a.prompt {
                                Err("HandoverPromptDiffers".to_string())
                            } else {
                                self.bundles.lock().unwrap().remove(&a.id_hex);
                                self.scopes.lock().unwrap().insert(a.scope);
                                self.states
                                    .lock()
                                    .unwrap()
                                    .insert(a.scope, b.prompt.clone());
                                a.at = b.at;
                                Ok(())
                            }
                        }
                    }
                }
            }
            _ => Err("HandoverUnsupported".to_string()),
        };
        a.finish_handover(result);
    }
}

impl Engine for HandoverFake {
    fn info(&self) -> Info {
        Info {
            context_window: 4096,
            ..Info::default()
        }
    }

    fn submit(
        &self,
        id: Id,
        request: Box<EngineRequest<'static>>,
        mut sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        let scope = request.scope;
        self.chats.lock().unwrap().push(ChatSeen {
            scope,
            prompt_len: request.prompt.len(),
        });
        if scope != 0 {
            let open = self.scopes.lock().unwrap().contains(&scope);
            let refused = !open || self.refuse_restore_once.swap(false, Ordering::AcqRel);
            if refused {
                self.scopes.lock().unwrap().remove(&scope);
                self.states.lock().unwrap().remove(&scope);
                sink.event(id, Event::Prefilled(0));
                sink.event(
                    id,
                    Event::Finished(Finished {
                        reason: Reason::Failed,
                        stats: Stats::default(),
                        message: "handover_not_loaded: the handed-over state failed to restore, so no fresh prefill stands in for it".to_string(),
                        failure_code: Some(FailureCode::HandoverNotLoaded),
                    }),
                );
                return Ok(());
            }
        }
        let cached = if scope != 0 {
            self.states
                .lock()
                .unwrap()
                .get(&scope)
                .map(|state| state.len().min(request.prompt.len()))
                .unwrap_or(0) as u32
        } else {
            0
        };
        if scope != 0 {
            self.states
                .lock()
                .unwrap()
                .insert(scope, request.prompt.to_vec());
        }
        sink.event(id, Event::Prefilled(cached));
        sink.event(id, Event::Tokens(&[b'K' as u32]));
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

    fn imprint(&self, ask: Box<dyn std::any::Any + Send + Sync>) -> bool {
        if !self.imprint_enabled {
            return false;
        }
        let Ok(queued) = ask.downcast::<tensorfold_lanes::rows_ask::Queued>() else {
            return false;
        };
        let mut a = queued.lock();
        self.answer_handover(&mut a);
        self.asks.lock().unwrap().push(AskSeen {
            op: a.op,
            scope: a.scope,
            id_hex: a.id_hex.clone(),
            token_sha256: a.token_sha256.clone(),
            prompt: a.prompt.clone(),
            starts: a.starts.clone(),
        });
        true
    }
}

fn bundles() -> Arc<Mutex<HashMap<String, FakeBundle>>> {
    Arc::new(Mutex::new(HashMap::new()))
}

fn make_state(tag: &str, engine: Arc<dyn Engine>, handover: bool) -> Arc<AppState> {
    let dir = template_dir(tag);
    let template = tensorfold_core::ChatTemplate::open(&dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    let mut config = crate::Config::new("m".into());
    config.enable_thinking = false;
    config.use_drafts = false;
    config.handover = handover;
    Arc::new(AppState::new(config).with_engine(engine, text))
}

async fn call(state: &Arc<AppState>, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
    let app = crate::routes::router(Arc::clone(state));
    let mut builder = HttpRequest::builder().method(method).uri(path);
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    let request = builder
        .body(Body::from(body.unwrap_or("").to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

#[derive(Clone, Copy)]
struct Pair<'a> {
    id: &'a str,
    token: &'a str,
}

const X_MESSAGES: &str = "[{\"role\":\"user\",\"content\":\"tell me about the sea\"},{\"role\":\"assistant\",\"content\":\"it is wide\"},{\"role\":\"user\",\"content\":\"and deep?\"}]";
const X2_MESSAGES: &str = "[{\"role\":\"user\",\"content\":\"tell me about the sea\"},{\"role\":\"assistant\",\"content\":\"it is wide\"},{\"role\":\"user\",\"content\":\"and deep?\"},{\"role\":\"assistant\",\"content\":\"very\"},{\"role\":\"user\",\"content\":\"how deep?\"}]";
const Y_MESSAGES: &str = "[{\"role\":\"user\",\"content\":\"tell me about the sea\"}]";

fn chat_body(messages: &str, pair: Option<Pair>) -> String {
    match pair {
        None => format!("{{\"model\":\"m\",\"max_tokens\":4,\"messages\":{messages}}}"),
        Some(p) => format!(
            "{{\"model\":\"m\",\"max_tokens\":4,\"messages\":{messages},\"handover\":{{\"id\":\"{}\",\"token\":\"{}\"}}}}",
            p.id, p.token
        ),
    }
}

async fn chat(state: &Arc<AppState>, messages: &str, pair: Option<Pair<'_>>) -> (u16, Value) {
    call(
        state,
        "POST",
        "/v1/chat/completions",
        Some(&chat_body(messages, pair)),
    )
    .await
}

fn code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or("")
}

fn content(body: &Value) -> &str {
    body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
}

fn cached(body: &Value) -> i64 {
    body["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_i64()
        .unwrap_or(-1)
}

async fn make_pair(state: &Arc<AppState>) -> (String, String) {
    let (status, made) = call(state, "POST", "/v1/imprint/handover", Some("{}")).await;
    assert_eq!(status, 200, "{made}");
    (
        made["id"].as_str().unwrap_or_default().to_string(),
        made["token"].as_str().unwrap_or_default().to_string(),
    )
}

struct Session {
    state: Arc<AppState>,
    engine: Arc<HandoverFake>,
}

impl Session {
    fn new(
        tag: &str,
        identity: u64,
        handover: bool,
        bundles: &Arc<Mutex<HashMap<String, FakeBundle>>>,
    ) -> Session {
        let engine = HandoverFake::new(identity, Arc::clone(bundles));
        let state = make_state(tag, Arc::clone(&engine) as Arc<dyn Engine>, handover);
        Session { state, engine }
    }
}

/// Mirrors `handover_http_test.zig:181  test "handover over HTTP: three
/// sessions in a row, each a new server; each resumes exactly the state's
/// length"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handover_over_http_three_sessions_resume_the_exported_length() {
    let store = bundles();
    // Fresh references with handover off.
    let fresh = Session::new("fresh", 7, false, &bundles());
    let (status, ref_x) = chat(&fresh.state, X_MESSAGES, None).await;
    assert_eq!(status, 200, "{ref_x}");
    assert_eq!(cached(&ref_x), 0);
    let (status, ref_x2) = chat(&fresh.state, X2_MESSAGES, None).await;
    assert_eq!(status, 200, "{ref_x2}");
    assert_eq!(cached(&ref_x2), 0);

    let mut exported: i64;
    let id: String;
    let token: String;
    {
        // Session A: a scope of its own, one turn in it, and the export.
        let n = Session::new("a", 7, true, &store);
        let (h_id, h_token) = make_pair(&n.state).await;
        id = h_id;
        token = h_token;
        let pair = Pair {
            id: &id,
            token: &token,
        };
        let (status, turn) = chat(&n.state, X_MESSAGES, Some(pair)).await;
        assert_eq!(status, 200, "{turn}");
        assert_eq!(cached(&turn), 0);
        assert_eq!(content(&turn), content(&ref_x));
        let (status, out) = call(
            &n.state,
            "POST",
            "/v1/imprint/export",
            Some(&chat_body(X_MESSAGES, Some(pair))),
        )
        .await;
        assert_eq!(status, 200, "{out}");
        exported = out["tokens"].as_i64().unwrap_or(0);
        assert!(exported > 0, "{out}");
        let asks = n.engine.asks();
        let export = asks
            .iter()
            .find(|a| a.op == tensorfold_lanes::rows_ask::Op::ExportState)
            .expect("export ask");
        assert_eq!(export.id_hex, id);
        let scope = match n.state.handovers.check(
            crate::handover::parse_hex::<16>(&id).unwrap(),
            crate::handover::parse_hex::<32>(&token).unwrap(),
            0,
        ) {
            crate::handover::Checked::Scope(scope) => scope,
            other => panic!("scope check: {other:?}"),
        };
        assert_eq!(export.scope, scope);
        assert_eq!(
            export.token_sha256,
            crate::handover::hex(&crate::handover::digest_of(
                crate::handover::parse_hex::<32>(&token).unwrap()
            ))
        );
        assert!(!export.prompt.is_empty());
        assert_eq!(export.starts, Vec::<u32>::new());
    }
    let pair = Pair {
        id: &id,
        token: &token,
    };
    {
        // Session B, a new server: the import resumes exactly its length; no
        // request without the token reaches it.
        let n = Session::new("b", 7, true, &store);
        let (status, imported) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(pair))),
        )
        .await;
        assert_eq!(status, 200, "{imported}");
        let loaded = imported["loaded_tokens"].as_i64().unwrap_or(0);
        assert_eq!(loaded, exported);
        assert!(
            !store.lock().unwrap().contains_key(&id),
            "single use: the bundle was claimed"
        );
        let (status, retry) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(pair))),
        )
        .await;
        assert_eq!(status, 404, "{retry}");
        assert_eq!(code(&retry), "handover_not_found");
        let (status, plain) = chat(&n.state, X_MESSAGES, None).await;
        assert_eq!(status, 200, "{plain}");
        assert_eq!(cached(&plain), 0);
        let (status, turn) = chat(&n.state, X_MESSAGES, Some(pair)).await;
        assert_eq!(status, 200, "{turn}");
        assert_eq!(cached(&turn), loaded);
        assert_eq!(content(&turn), content(&ref_x));
        let (status, next) = chat(&n.state, X2_MESSAGES, Some(pair)).await;
        assert_eq!(status, 200, "{next}");
        assert!(cached(&next) >= loaded);
        assert_eq!(content(&next), content(&ref_x2));
        let (status, out) = call(
            &n.state,
            "POST",
            "/v1/imprint/export",
            Some(&chat_body(X2_MESSAGES, Some(pair))),
        )
        .await;
        assert_eq!(status, 200, "{out}");
        let again = out["tokens"].as_i64().unwrap_or(0);
        assert!(again > exported, "{out}");
        exported = again;
    }
    {
        // Session C, a third server, imports B's own export.
        let n = Session::new("c", 7, true, &store);
        let (status, imported) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X2_MESSAGES, Some(pair))),
        )
        .await;
        assert_eq!(status, 200, "{imported}");
        let loaded = imported["loaded_tokens"].as_i64().unwrap_or(0);
        assert_eq!(loaded, exported);
        let (status, turn) = chat(&n.state, X2_MESSAGES, Some(pair)).await;
        assert_eq!(status, 200, "{turn}");
        assert_eq!(cached(&turn), loaded);
        assert_eq!(content(&turn), content(&ref_x2));
    }
}

/// Mirrors `handover_http_test.zig:419  test "handover over HTTP: DELETE with
/// the id and token forgets the scope, and a second DELETE finds none"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handover_delete_forgets_the_scope_and_a_second_delete_finds_none() {
    let n = Session::new("delete", 7, true, &bundles());
    let (id, token) = make_pair(&n.state).await;
    let payload = format!("{{\"id\":\"{id}\",\"token\":\"{token}\"}}");
    let (status, gone) = call(&n.state, "DELETE", "/v1/imprint/handover", Some(&payload)).await;
    assert_eq!(status, 200, "{gone}");
    assert_eq!(gone["object"], "imprint.handover.deleted");
    let drop = n
        .engine
        .asks()
        .into_iter()
        .find(|a| a.op == tensorfold_lanes::rows_ask::Op::ScopeDrop)
        .expect("scope drop ask");
    assert_eq!(drop.id_hex, id);
    let (status, again) = call(&n.state, "DELETE", "/v1/imprint/handover", Some(&payload)).await;
    assert_eq!(status, 404, "{again}");
    assert_eq!(code(&again), "handover_not_found");
}

/// Mirrors `late_system_test.zig:243  test "/v1/imprint/handover: disk cache
/// on, handover flag absent: routes are unknown; chat is unchanged"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handover_flag_absent_routes_are_unknown_and_chat_is_unchanged() {
    let n = Session::new("absent", 7, false, &bundles());
    let go = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]}";
    let hv = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"handover\":{\"id\":\"00000000000000000000000000000000\",\"token\":\"0000000000000000000000000000000000000000000000000000000000000000\"}}";
    for (method, path) in [
        ("POST", "/v1/imprint/handover"),
        ("POST", "/v1/imprint/export"),
        ("POST", "/v1/imprint/import"),
        ("DELETE", "/v1/imprint/handover"),
    ] {
        let (status, got) = call(&n.state, method, path, Some(go)).await;
        assert_eq!(status, 404, "{method} {path}: {got}");
        let message = got["error"]["message"].as_str().unwrap_or("");
        assert!(message.contains("unknown path"), "{method} {path}: {got}");
        assert!(!message.contains("handover_unsupported"), "{got}");
    }
    let (status, plain) = call(&n.state, "POST", "/v1/chat/completions", Some(go)).await;
    assert_eq!(status, 200, "{plain}");
    let (status, scoped) = call(&n.state, "POST", "/v1/chat/completions", Some(hv)).await;
    assert_eq!(status, 200, "{scoped}");
    let chats = n.engine.chats();
    assert_eq!(chats.len(), 2);
    assert_eq!(chats[0].scope, 0);
    assert_eq!(chats[1].scope, 0);
    assert_eq!(chats[0].prompt_len, chats[1].prompt_len);
    assert_eq!(content(&plain), content(&scoped));
}

/// Mirrors `handover_http_test.zig:322  test "handover over HTTP: each planted
/// fault answers its own code, and no shorter state stands in"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handover_planted_faults_answer_their_codes_and_no_shorter_state_stands_in() {
    let store = bundles();
    let (h1_id, h1_token, h2_id, h2_token) = {
        let n = Session::new("faults-a", 7, true, &store);
        let (h1_id, h1_token) = make_pair(&n.state).await;
        let (h2_id, h2_token) = make_pair(&n.state).await;
        for (id, token) in [(&h1_id, &h1_token), (&h2_id, &h2_token)] {
            let pair = Pair {
                id: id.as_str(),
                token: token.as_str(),
            };
            let (status, turn) = chat(&n.state, X_MESSAGES, Some(pair)).await;
            assert_eq!(status, 200, "{turn}");
            let (status, out) = call(
                &n.state,
                "POST",
                "/v1/imprint/export",
                Some(&chat_body(X_MESSAGES, Some(pair))),
            )
            .await;
            assert_eq!(status, 200, "{out}");
        }
        (h1_id, h1_token, h2_id, h2_token)
    };
    let h1 = Pair {
        id: &h1_id,
        token: &h1_token,
    };
    let h2 = Pair {
        id: &h2_id,
        token: &h2_token,
    };
    {
        // A token that is not the bundle's: 403, and the id stays unknown
        // here; a missing bundle: 404.
        let n = Session::new("faults-b", 7, true, &store);
        let wrong = Pair {
            id: &h2_id,
            token: &h1_token,
        };
        let (status, denied) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(wrong))),
        )
        .await;
        assert_eq!(status, 403, "{denied}");
        assert_eq!(code(&denied), "handover_denied");
        let (status, next) = chat(&n.state, X_MESSAGES, Some(wrong)).await;
        assert_eq!(status, 404, "{next}");
        assert_eq!(code(&next), "handover_not_found");
        let missing = Pair {
            id: "0123456789abcdef0123456789abcdef",
            token: &h2_token,
        };
        let (status, gone) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(missing))),
        )
        .await;
        assert_eq!(status, 404, "{gone}");
        assert_eq!(code(&gone), "handover_not_found");
    }
    {
        // A foreign build: 409 at import, and its next chat answers 409
        // handover_not_loaded, never a prefill.
        let n = Session::new("faults-c", 8, true, &store);
        let (status, imported) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(h2))),
        )
        .await;
        assert_eq!(status, 409, "{imported}");
        assert_eq!(code(&imported), "handover_foreign_build");
        let (status, next) = chat(&n.state, X_MESSAGES, Some(h2)).await;
        assert_eq!(status, 409, "{next}");
        assert_eq!(code(&next), "handover_not_loaded");
    }
    {
        // A restore that fails after a good import, while a shorter state of
        // the same prompt sits in the shared cache.
        let n = Session::new("faults-d", 7, true, &store);
        let (status, y) = chat(&n.state, Y_MESSAGES, None).await;
        assert_eq!(status, 200, "{y}");
        assert_eq!(cached(&y), 0);
        let (status, imported) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(h1))),
        )
        .await;
        assert_eq!(status, 200, "{imported}");
        let loaded = imported["loaded_tokens"].as_i64().unwrap_or(0);
        assert!(loaded > 0);
        n.engine.refuse_restore_once.store(true, Ordering::Release);
        let (status, refused) = chat(&n.state, X_MESSAGES, Some(h1)).await;
        assert_eq!(status, 409, "{refused}");
        assert_eq!(code(&refused), "handover_not_loaded");
        assert_eq!(cached(&refused), -1);
        let (status, again) = chat(&n.state, X_MESSAGES, Some(h1)).await;
        assert_eq!(status, 409, "{again}");
        assert_eq!(code(&again), "handover_not_loaded");
        let (status, other) = chat(&n.state, Y_MESSAGES, Some(h1)).await;
        assert_eq!(status, 409, "{other}");
        assert_eq!(code(&other), "handover_not_loaded");
        let (status, plain) = chat(&n.state, X_MESSAGES, None).await;
        assert_eq!(status, 200, "{plain}");
        // Labelled adaptation: the synthetic scope-0 path keeps no shared
        // state, so only the fresh reply's success is asserted here.
        assert_eq!(cached(&plain), 0);
    }
    {
        // A corrupt bundle: 422 at import, and the next chat in its handover
        // answers 409, never a prefill.
        store.lock().unwrap().get_mut(&h2_id).unwrap().corrupt = Some("b1.blk".into());
        let n = Session::new("faults-e", 7, true, &store);
        let (status, y) = chat(&n.state, Y_MESSAGES, None).await;
        assert_eq!(status, 200, "{y}");
        let (status, imported) = call(
            &n.state,
            "POST",
            "/v1/imprint/import",
            Some(&chat_body(X_MESSAGES, Some(h2))),
        )
        .await;
        assert_eq!(status, 422, "{imported}");
        assert_eq!(code(&imported), "handover_corrupt");
        assert_eq!(
            imported["error"]["message"],
            "the bundle failed its check: b1.blk"
        );
        let (status, next) = chat(&n.state, X_MESSAGES, Some(h2)).await;
        assert_eq!(status, 409, "{next}");
        assert_eq!(code(&next), "handover_not_loaded");
        assert_eq!(cached(&next), -1);
    }
}

/// Mirrors `handover_http_test.zig:398  test "handover over HTTP: with
/// --handover on and no handover named, replies and cached tokens equal the
/// flag off"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handover_on_without_a_handover_named_matches_the_flag_off() {
    let mut answers: [[Value; 3]; 2] = [
        [Value::Null, Value::Null, Value::Null],
        [Value::Null, Value::Null, Value::Null],
    ];
    for (slot, on) in answers.iter_mut().zip([false, true]) {
        let n = Session::new("flag-compare", 7, on, &bundles());
        for (i, messages) in [Y_MESSAGES, X_MESSAGES, X2_MESSAGES].iter().enumerate() {
            let (status, reply) = chat(&n.state, messages, None).await;
            assert_eq!(status, 200, "{reply}");
            slot[i] = reply;
        }
    }
    for i in 0..3 {
        let off = &answers[0][i];
        let on = &answers[1][i];
        assert_eq!(content(on), content(off));
        assert_eq!(cached(on), cached(off));
    }
}

/// Port-added: handover route validation, unsupported engines, prepare
/// refusals, expiry sweep and the create-failure cleanup.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handover_routes_validate_bodies_refuse_unsupported_and_sweep_expired_scopes() {
    let n = Session::new("validate", 7, true, &bundles());
    // Missing handover field and parse/shape refusals.
    for (path, message) in [
        (
            "/v1/imprint/export",
            "an export names its handover: \"handover\": {\"id\", \"token\"}",
        ),
        (
            "/v1/imprint/import",
            "an import names its handover: \"handover\": {\"id\", \"token\"}",
        ),
    ] {
        let (status, body) = call(
            &n.state,
            "POST",
            path,
            Some("{\"model\":\"m\",\"messages\":[]}"),
        )
        .await;
        assert_eq!(status, 400, "{body}");
        assert_eq!(code(&body), "handover_required");
        assert_eq!(body["error"]["message"], message);
    }
    let (status, body) = call(
        &n.state,
        "POST",
        "/v1/imprint/export",
        Some("{\"handover\":{\"id\":\"bad\"}}"),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["message"], "handover.token is required");
    let (status, body) = call(&n.state, "POST", "/v1/imprint/export", Some("{bad")).await;
    assert_eq!(status, 400, "{body}");
    assert!(body["error"].get("type").is_none(), "{body}");
    let (status, body) = call(&n.state, "POST", "/v1/imprint/handover", Some("{}")).await;
    assert_eq!(status, 200, "{body}");
    let id = body["id"].as_str().unwrap();
    let token = body["token"].as_str().unwrap();
    assert_eq!(body["object"], "imprint.handover");
    assert_eq!(body["expires_in_seconds"], 86400);
    // Export/import prepare a chat body: n above 1 is one-reply refused.
    for path in ["/v1/imprint/export", "/v1/imprint/import"] {
        let payload = format!(
            "{{\"model\":\"m\",\"n\":2,\"handover\":{{\"id\":\"{id}\",\"token\":\"{token}\"}},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}"
        );
        let (status, refused) = call(&n.state, "POST", path, Some(&payload)).await;
        assert_eq!(status, 400, "{path}: {refused}");
        assert_eq!(
            refused["error"]["message"],
            "n must be 1; multiple choices are not supported"
        );
    }
    // Delete with the wrong token is denied; with the right one forgotten.
    let wrong_token = format!("{}ff", &token[..token.len() - 2]);
    let (status, denied) = call(
        &n.state,
        "DELETE",
        "/v1/imprint/handover",
        Some(&format!("{{\"id\":\"{id}\",\"token\":\"{wrong_token}\"}}")),
    )
    .await;
    assert_eq!(status, 403, "{denied}");
    assert_eq!(code(&denied), "handover_denied");
    let (status, gone) = call(
        &n.state,
        "DELETE",
        "/v1/imprint/handover",
        Some(&format!("{{\"id\":\"{id}\",\"token\":\"{token}\"}}")),
    )
    .await;
    assert_eq!(status, 200, "{gone}");
    // Unsupported engine and failed scope-open.
    let mut config = crate::Config::new("m".into());
    config.handover = true;
    let engineless = Arc::new(AppState::new(config));
    let (status, unsupported) = call(&engineless, "POST", "/v1/imprint/handover", Some("{}")).await;
    assert_eq!(status, 501, "{unsupported}");
    assert_eq!(code(&unsupported), "handover_unsupported");
    let failing = Session::new("fail-open", 7, true, &bundles());
    *failing.engine.fail_open.lock().unwrap() = Some("HandoverNoRoom".into());
    let (status, failed) = call(&failing.state, "POST", "/v1/imprint/handover", Some("{}")).await;
    assert_eq!(status, 503, "{failed}");
    assert_eq!(code(&failed), "handover_no_room");
    // Expired scopes sweep on a post route with an id-less scope drop.
    let sweep = Session::new("sweep", 7, true, &bundles());
    let old = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0)
        - crate::handover::LIFETIME_NS
        - 1_000_000_000;
    let expiring = sweep.state.handovers.make(old);
    sweep.engine.scopes.lock().unwrap().insert(expiring.scope);
    let (status, _) = call(&sweep.state, "POST", "/v1/imprint/handover", Some("{}")).await;
    assert_eq!(status, 200);
    assert_eq!(
        sweep.state.handovers.check(
            expiring.id,
            expiring.token,
            old + crate::handover::LIFETIME_NS + 1,
        ),
        crate::handover::Checked::Refused(crate::handover::Refusal::NotFound)
    );
    let axis = sweep
        .engine
        .asks()
        .into_iter()
        .find(|a| a.op == tensorfold_lanes::rows_ask::Op::ScopeDrop && a.scope == expiring.scope)
        .expect("expired scope drop ask");
    assert_eq!(axis.id_hex, "");
    assert!(
        !sweep
            .engine
            .scopes
            .lock()
            .unwrap()
            .contains(&expiring.scope)
    );
}

/// Port-added: the responses socket's `generate: false` prompt count runs
/// through the planned prepare path, so plan-stage refusals apply before any
/// event (upstream `responses_ws_turn.zig:150` warm's `openai_prepare.prepare`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_ws_generate_false_uses_the_planned_prepare_path() {
    let engine = HandoverFake::new(7, bundles());
    let state = make_state("ws-plan", Arc::clone(&engine) as Arc<dyn Engine>, false);
    let mut core = crate::responses_ws::SessionCore {
        cache: crate::ws_cache::Cache::new(Arc::clone(&state.ws_cache_bytes)),
        lanes: HashSet::new(),
        principal: crate::responses_ws::Principal::default(),
        owner: None,
        scopes: crate::auth_scope::FULL,
    };
    let responder = crate::responses_ws::StateResponder;
    let refused = responder.create(
        &state,
        &mut core,
        &json!({
            "type": "response.create",
            "input": "hi",
            "generate": false,
            "store": false,
            "parallel_tool_calls": "bad",
        }),
        "",
    );
    assert_eq!(refused.events.len(), 1, "{:?}", refused.events);
    assert_eq!(refused.events[0]["type"], "error");
    assert_eq!(
        refused.events[0]["error"]["message"],
        "parallel_tool_calls must be a boolean"
    );
    let ok = responder.create(
        &state,
        &mut core,
        &json!({
            "type": "response.create",
            "input": "hi",
            "generate": false,
            "store": false,
        }),
        "",
    );
    let kinds: Vec<&str> = ok
        .events
        .iter()
        .filter_map(|e| e["type"].as_str())
        .collect();
    assert_eq!(
        kinds,
        vec![
            "response.created",
            "response.in_progress",
            "response.completed"
        ]
    );
    let completed = ok
        .events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("completed");
    assert!(
        completed["response"]["usage"]["input_tokens"]
            .as_i64()
            .unwrap_or(0)
            > 0
    );
    assert!(engine.chats.lock().unwrap().is_empty(), "no engine run");
}
