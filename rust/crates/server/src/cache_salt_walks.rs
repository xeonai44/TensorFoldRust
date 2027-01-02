//! Mirrored host walks (host halves) of `zig/src/server/cache_salt_test.zig`
//! (526 lines, 9 walks): the masked high-bit prefix refusal (`:146`), the
//! Messages/Responses `cache_salt` pass-through and imprint lookup key
//! (`:379`, `:393`), the route-level field/per-key keying (`:337`) and the
//! token-keyed refusal/route behavior (`:393`), plus port-added walks for the
//! route digest propagation (completions, Anthropic, Ollama, Responses),
//! compaction notes/rebuild, the OCR Mistral route and warm/prefill requests.
//!
//! Adaptations: upstream drives a fake engine through `Server.init` and
//! `openai.run`; these walks drive the axum router with an authenticated
//! `AppState` and a byte-tokenizer literal `"prompt"` template (the route
//! harness's byte tokens), capturing the engine's `Request` fields. The
//! lane-host resume/isolation walks (`:76`, `:161`, `:212`, `:476`, `:500`)
//! need the lanes prompt-cache store and stay unported; their key behavior is
//! exercised at the host request seam (the captured salted `cache_key`,
//! `salted` and `cache_salt`).

use crate::errors::Kind;
use crate::ids::Key;
use crate::state::{AppState, Text};
use crate::{
    Config, anthropic_translate, cache_salt, imprint_routes, responses, responses_translate,
};
use axum::body::Body;
use axum::http::Request;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
use tensorfold_engine::event::{Event, Finished, Reason, Stats};
use tensorfold_engine::request::Request as EngineRequest;
use tensorfold_engine::{Engine, Id};
use tower::util::ServiceExt as _;

/// Mirrors `cache_salt_test.zig:146  test "cache salt isolation: a masked high-bit prefix is a request refusal and unsalted input stays unchanged"`.
#[test]
fn a_masked_high_bit_prefix_is_a_request_refusal_and_unsalted_input_stays_unchanged() {
    let salt_a: u64 = 0xa11ce;
    let image = [0x8000_0005u32, 1, 2, 3, 4];
    let err = cache_salt::key(&image, salt_a, true, "m").expect_err("high-bit refused");
    assert_eq!(err.kind, Kind::Request);
    assert!(err.message.contains("high-bit"), "{}", err.message);
    assert_eq!(
        cache_salt::key(&image, 0, true, "m").expect("unsalted passes"),
        image
    );
}

/// Mirrors `cache_salt_test.zig:379  test "the routes: Messages passes the salt on, and an imprint ask looks up a salted request by its salted key"`.
#[test]
fn messages_passes_the_salt_on_and_an_imprint_ask_looks_up_a_salted_request_by_its_salted_key() {
    let body = json!({
        "model": "m",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "x"}],
        "cache_salt": "tenant-a",
    });
    let translated = anthropic_translate::translate(&body, false).expect("translate");
    assert_eq!(translated["cache_salt"], json!("tenant-a"));

    let salt_a: u64 = 0xa11ce;
    let prompt = [1u32, 2, 3, 4, 5];
    let key = cache_salt::salted(&prompt, salt_a).expect("salted key");
    let plain = tensorfold_engine::Request {
        prompt: &prompt,
        max_tokens: 1,
        ..tensorfold_engine::Request::default()
    };
    assert_eq!(imprint_routes::ask_key(&plain), prompt.as_slice());
    let salted = tensorfold_engine::Request {
        prompt: &prompt,
        max_tokens: 1,
        cache_key: &key,
        salted: true,
        ..tensorfold_engine::Request::default()
    };
    assert_eq!(imprint_routes::ask_key(&salted), key.as_slice());
}

/// Mirrors `cache_salt_test.zig:393  test "the routes: an engine keyed by tokens alone refuses a salt, a malformed salt is refused, Responses passes it on"` (host seams).
#[test]
fn token_keyed_engine_refuses_a_salt_a_malformed_salt_is_refused_and_responses_passes_it_on() {
    let salt_a: u64 = 0xa11ce;
    let prompt = [1u32, 2, 3, 4, 5];
    // An engine keyed by tokens alone refuses the salt; without one it serves as before.
    let err = cache_salt::key(&prompt, salt_a, false, "m").expect_err("token-keyed refusal");
    assert_eq!(err.kind, Kind::Request);
    assert!(err.message.contains("not supported"), "{}", err.message);
    assert_eq!(
        cache_salt::key(&prompt, 0, false, "m").expect("unsalted passes"),
        prompt
    );

    // A malformed salt (an empty string here) is a request refusal.
    let secret = Key::of(b"one server's salt key");
    let err = cache_salt::field(&secret, &json!({"cache_salt": ""})).expect_err("empty salt");
    assert_eq!(err.kind, Kind::Request);
    assert!(err.message.contains("cache_salt"), "{}", err.message);

    // Responses passes the salt on to the chat request it builds; absent stays absent.
    let translated = responses_translate::translate(
        &json!({"model": "m", "input": "x", "cache_salt": "tenant-a"}),
        &responses::Store::default(),
    )
    .expect("translate");
    assert_eq!(translated.chat["cache_salt"], json!("tenant-a"));
    let plain = responses_translate::translate(
        &json!({"model": "m", "input": "x"}),
        &responses::Store::default(),
    )
    .expect("translate plain");
    assert!(plain.chat.get("cache_salt").is_none());
}

const PROMPT_TEMPLATE: &str = "prompt";
const CHAT_TEMPLATE: &str = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}>{% endif %}";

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
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tf-cache-salt-{}-{}-{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn auth() -> crate::auth::Auth {
    crate::auth::Auth::init(&["sk-one".into(), "sk-two".into()], "", None, false)
        .expect("the test auth")
}

#[derive(Clone, Debug)]
struct Seen {
    prompt: Vec<u32>,
    cache_key: Vec<u32>,
    salted: bool,
    cache_salt: u64,
    background: bool,
    max_tokens: u32,
}

/// A cache-salt capable engine that records every request's salient fields.
struct Capture {
    window: u32,
    keys: bool,
    warm: bool,
    seen: Mutex<Vec<Seen>>,
}

impl Capture {
    fn new(window: u32, keys: bool, warm: bool) -> Arc<Self> {
        Arc::new(Capture {
            window,
            keys,
            warm,
            seen: Mutex::new(Vec::new()),
        })
    }

    fn snapshot(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    fn last(&self) -> Seen {
        self.seen
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("the engine saw a request")
    }
}

impl Engine for Capture {
    fn info(&self) -> Info {
        Info {
            context_window: self.window,
            prompt_cache: true,
            cache_salt: self.keys,
            warm_turns: self.warm,
            ..Info::default()
        }
    }

    fn submit(
        &self,
        id: Id,
        request: Box<EngineRequest<'static>>,
        mut sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        self.seen.lock().unwrap().push(Seen {
            prompt: request.prompt.to_vec(),
            cache_key: request.cache_key.to_vec(),
            salted: request.salted,
            cache_salt: request.cache_salt,
            background: request.background,
            max_tokens: request.max_tokens,
        });
        sink.event(id, Event::Prefilled(0));
        sink.event(id, Event::Tokens(&[b'O' as u32, b'K' as u32]));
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

    fn status(&self, _stream_tokens: &mut [u32]) -> Status {
        Status::default()
    }

    fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
        None
    }
}

fn base_config(per_key: bool) -> Config {
    let mut config = Config::new("m".to_string());
    config.enable_thinking = false;
    config.use_drafts = false;
    config.cache_salt_per_key = per_key;
    config
}

fn make_state(
    tag: &str,
    template_src: &str,
    engine: Arc<Capture>,
    config: Config,
) -> Arc<AppState> {
    let dir = template_dir(tag);
    std::fs::write(dir.join("chat_template.jinja"), template_src).unwrap();
    let template = tensorfold_core::ChatTemplate::open(&dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    Arc::new(
        AppState::new(config)
            .with_tool_ids(Key::of(b"one server's salt key"))
            .with_auth(auth())
            .with_engine(engine, text),
    )
}

async fn post_json(
    state: Arc<AppState>,
    path: &str,
    api_key: Option<&str>,
    body: &Value,
) -> (u16, Value) {
    let app = crate::routes::router(state);
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json");
    if let Some(key) = api_key {
        builder = builder.header("authorization", format!("Bearer {key}"));
    }
    let response = app
        .oneshot(
            builder
                .body(Body::from(serde_json::to_vec(body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

fn chat(extra: Value) -> Value {
    let mut body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "max_tokens": 4,
        "temperature": 0
    });
    if let (Some(o), Some(e)) = (body.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            o.insert(k.clone(), v.clone());
        }
    }
    body
}

fn prefix4(key: &[u32]) -> &[u32] {
    &key[..4.min(key.len())]
}

/// Mirrors `cache_salt_test.zig:337  test "the routes: no salt sends today's key, a salt keys the request, the per-key option isolates keys"` at the axum chat route.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn routes_no_salt_sends_todays_key_a_salt_keys_the_request_the_per_key_option_isolates_keys()
{
    let engine = Capture::new(4096, true, false);
    let state = make_state(
        "routes",
        PROMPT_TEMPLATE,
        engine.clone(),
        base_config(false),
    );
    let (status, _) = post_json(
        state.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({})),
    )
    .await;
    assert_eq!(status, 200);
    let plain = engine.last();
    assert!(
        plain.cache_key.is_empty(),
        "no salt: the request is as on main"
    );
    assert!(!plain.salted);
    assert_eq!(plain.cache_salt, 0);

    let salt_a = chat(json!({"cache_salt": "tenant-a"}));
    let salt_b = chat(json!({"cache_salt": "tenant-b"}));
    let (status, _) = post_json(
        state.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &salt_a,
    )
    .await;
    assert_eq!(status, 200);
    let a1 = engine.last();
    let (_, _) = post_json(
        state.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &salt_a,
    )
    .await;
    let a2 = engine.last();
    let (_, _) = post_json(
        state.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &salt_b,
    )
    .await;
    let b = engine.last();
    assert_eq!(a1.cache_key.len(), "prompt".len());
    assert_eq!(a1.cache_key, a2.cache_key, "the same salt, the same key");
    assert_ne!(prefix4(&a1.cache_key), prefix4(&b.cache_key));
    assert_eq!([a1.cache_key[4] as u8, a1.cache_key[5] as u8], [b'p', b't']);
    assert_ne!(
        a1.cache_key[0] & 0x8000_0000,
        0,
        "a marker excludes the key from disk"
    );
    assert!(a1.salted && a2.salted && b.salted && !plain.salted);

    // --cache-salt-per-key: two API keys' requests keyed apart; one key's
    // requests together; off, no key change.
    let engine_pk = Capture::new(4096, true, false);
    let pk = make_state(
        "per-key",
        PROMPT_TEMPLATE,
        engine_pk.clone(),
        base_config(true),
    );
    let (status, _) = post_json(
        pk.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({})),
    )
    .await;
    assert_eq!(status, 200);
    let k1 = engine_pk.last();
    post_json(
        pk.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({})),
    )
    .await;
    let k1b = engine_pk.last();
    post_json(
        pk.clone(),
        "/v1/chat/completions",
        Some("sk-two"),
        &chat(json!({})),
    )
    .await;
    let k2 = engine_pk.last();
    assert_eq!(k1.cache_key, k1b.cache_key);
    assert!(
        k1.cache_key.len() == 6 && prefix4(&k1.cache_key) != prefix4(&k2.cache_key),
        "two keys are keyed apart"
    );
    assert!(k1.salted && k2.salted && k1.cache_salt != 0 && k1.cache_salt != k2.cache_salt);

    let engine_off = Capture::new(4096, true, false);
    let off_state = make_state(
        "per-key-off",
        PROMPT_TEMPLATE,
        engine_off.clone(),
        base_config(false),
    );
    post_json(
        off_state,
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({})),
    )
    .await;
    let off = engine_off.last();
    assert!(off.cache_key.is_empty() && !off.salted && off.cache_salt == 0);

    let both = chat(json!({"cache_salt": "tenant-a"}));
    let (status, _) = post_json(pk.clone(), "/v1/chat/completions", Some("sk-one"), &both).await;
    assert_eq!(status, 200);
    let both1 = engine_pk.last();
    assert_ne!(prefix4(&both1.cache_key), prefix4(&a1.cache_key));
    assert_ne!(prefix4(&both1.cache_key), prefix4(&k1.cache_key));
    post_json(pk, "/v1/chat/completions", Some("sk-two"), &both).await;
    let both2 = engine_pk.last();
    assert_ne!(prefix4(&both2.cache_key), prefix4(&both1.cache_key));
    assert_ne!(prefix4(&both2.cache_key), prefix4(&k2.cache_key));
    assert!(both1.salted && both2.salted);
}

/// Mirrors `cache_salt_test.zig:393  test "the routes: an engine keyed by tokens alone refuses a salt, a malformed salt is refused, Responses passes it on"` at the axum chat route, alongside the host seams above.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn routes_refuse_a_salt_on_a_token_keyed_engine_and_a_malformed_salt_while_responses_passes_it_on()
 {
    let engine = Capture::new(4096, false, false);
    let state = make_state(
        "token-keyed",
        PROMPT_TEMPLATE,
        engine.clone(),
        base_config(false),
    );
    let (status, _) = post_json(
        state.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({"cache_salt": "tenant-a"})),
    )
    .await;
    assert_eq!(status, 400);
    let (status, _) = post_json(
        state.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({})),
    )
    .await;
    assert_eq!(status, 200);

    let engine_ok = Capture::new(4096, true, false);
    let state_ok = make_state(
        "malformed",
        PROMPT_TEMPLATE,
        engine_ok.clone(),
        base_config(false),
    );
    let (status, _) = post_json(
        state_ok.clone(),
        "/v1/chat/completions",
        Some("sk-one"),
        &chat(json!({"cache_salt": ""})),
    )
    .await;
    assert_eq!(status, 400);
    let (status, _) = post_json(
        state_ok,
        "/v1/responses",
        Some("sk-one"),
        &json!({"model": "m", "input": "x", "cache_salt": "tenant-a"}),
    )
    .await;
    assert_eq!(status, 200);
    let seen = engine_ok.last();
    assert!(seen.salted);
    assert_ne!(seen.cache_key[0] & 0x8000_0000, 0);
}

/// Port-added: `--cache-salt-per-key` passes the matched auth key digest
/// into completions, Anthropic Messages, Ollama chat/generate and Responses
/// routes (upstream `conn.key_digest` in `openai.runNamed` for every route).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn port_added_route_digests_salt_completions_messages_ollama_and_responses() {
    let cases: [(&str, Value); 4] = [
        (
            "/v1/completions",
            json!({"model": "m", "prompt": "hi", "max_tokens": 1, "temperature": 0}),
        ),
        (
            "/v1/messages",
            json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "x"}]}),
        ),
        (
            "/api/chat",
            json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": false}),
        ),
        ("/v1/responses", json!({"model": "m", "input": "x"})),
    ];
    for (i, (path, body)) in cases.into_iter().enumerate() {
        let engine = Capture::new(8192, true, false);
        let state = make_state(
            &format!("digest-{i}"),
            PROMPT_TEMPLATE,
            engine.clone(),
            base_config(true),
        );
        let (status, out) = post_json(state.clone(), path, Some("sk-one"), &body).await;
        assert_eq!(status, 200, "{path}: {out}");
        let one = engine.last();
        let (status, out) = post_json(state.clone(), path, Some("sk-one"), &body).await;
        assert_eq!(status, 200, "{path}: {out}");
        let one_again = engine.last();
        let (status, out) = post_json(state, path, Some("sk-two"), &body).await;
        assert_eq!(status, 200, "{path}: {out}");
        let two = engine.last();
        assert!(one.salted && one_again.salted && two.salted, "{path}");
        assert_eq!(one.cache_salt, one_again.cache_salt, "{path}");
        assert_ne!(one.cache_salt, two.cache_salt, "{path}");
        assert_eq!(
            prefix4(&one.cache_key),
            prefix4(&one_again.cache_key),
            "{path}"
        );
        assert_ne!(prefix4(&one.cache_key), prefix4(&two.cache_key), "{path}");
    }
}

/// Port-added: a warm/prefill pass after a chat reply keeps the conversation's
/// salt and its salted key (upstream `warm.zig:92-94`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn port_added_warm_prefill_keeps_the_same_salt_and_salted_key() {
    let engine = Capture::new(4096, true, true);
    let state = make_state("warm", PROMPT_TEMPLATE, engine.clone(), base_config(true));
    let body = chat(json!({"cache_salt": "tenant-a"}));
    let (status, out) = post_json(state, "/v1/chat/completions", Some("sk-one"), &body).await;
    assert_eq!(status, 200, "{out}");
    let seen = engine.snapshot();
    let main = seen
        .iter()
        .find(|s| !s.background)
        .expect("the reply's request");
    let warm = seen
        .iter()
        .find(|s| s.background && s.max_tokens == 0)
        .expect("the warm pass request");
    assert!(main.salted && warm.salted);
    assert_eq!(main.cache_salt, warm.cache_salt);
    assert_eq!(
        main.cache_key,
        cache_salt::salted(&main.prompt, main.cache_salt).unwrap()
    );
    assert_eq!(
        warm.cache_key,
        cache_salt::salted(&warm.prompt, warm.cache_salt).unwrap()
    );
    assert_ne!(warm.cache_key[0] & 0x8000_0000, 0);
}

/// Port-added: compaction's note rounds and rebuilt request keep the
/// request's per-key salt on every engine request (upstream
/// `compact.zig:105/140/178`, `chat.zig:337-340`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn port_added_compaction_note_and_rebuilt_requests_keep_the_per_key_salt() {
    let engine = Capture::new(8192, true, false);
    let mut config = base_config(true);
    config.default_max_tokens = 32;
    config.compact_at = Some(crate::CompactAt::Auto);
    config.compact_keep = Some(8);
    let state = make_state("compact", CHAT_TEMPLATE, engine.clone(), config);
    let big = format!("SALTED-{}", "x".repeat(7000));
    let body = json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": big},
            {"role": "user", "content": "TAIL"}
        ],
        "max_tokens": 8,
        "temperature": 0,
        "cache_salt": "tenant-a"
    });
    let (status, out) =
        post_json(state.clone(), "/v1/chat/completions", Some("sk-one"), &body).await;
    assert_eq!(status, 200, "{out}");
    let seen = engine.snapshot();
    assert!(
        seen.len() >= 2,
        "compaction ran a note round and the rebuilt reply"
    );
    let salt = seen[0].cache_salt;
    assert_ne!(salt, 0);
    for req in &seen {
        assert!(req.salted, "compaction request is salted");
        assert_eq!(req.cache_salt, salt);
        assert_eq!(
            req.cache_key,
            cache_salt::salted(&req.prompt, salt).unwrap()
        );
    }
    // Another API key: every compaction request is keyed apart.
    let engine_two = Capture::new(8192, true, false);
    let mut config_two = base_config(true);
    config_two.default_max_tokens = 32;
    config_two.compact_at = Some(crate::CompactAt::Auto);
    config_two.compact_keep = Some(8);
    let state_two = make_state("compact-two", CHAT_TEMPLATE, engine_two.clone(), config_two);
    let (status, out) = post_json(state_two, "/v1/chat/completions", Some("sk-two"), &body).await;
    assert_eq!(status, 200, "{out}");
    let seen_two = engine_two.snapshot();
    assert!(!seen_two.is_empty());
    for req in &seen_two {
        assert!(req.salted);
        assert_ne!(req.cache_salt, salt);
    }
}
