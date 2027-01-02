//! Host walks for auto compaction when the 16384 reserve is larger than the
//! window.
//!
//! Mirrors both walks of `zig/src/server/compact_auto_test.zig` (182 lines, 2
//! walks). The upstream `Text` fake renders messages as `role:content\n` and
//! an add-generation-prompt `>`; this test writes the equivalent Jinja sidecar
//! and drives the ported `chat::generate_with` over an engine that records the
//! prompt tokens as bytes (the byte tokenizer is the one the server route
//! walks use, upstream's `TestText` vtable fake).

use crate::chat;
use crate::compact::{note_budget_tokens, reserve_tokens};
use crate::state::{AppState, Text};
use crate::{CompactAt, Config};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tensorfold_engine::Engine;
use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
use tensorfold_engine::event::{Event, Finished, Reason, Stats};
use tensorfold_engine::request::Request;

/// Upstream: `compact_auto_test.zig:16  test "auto note budget fits a window under the reserve floor"`.
#[test]
fn auto_note_budget_fits_a_window_under_the_reserve_floor() {
    assert_eq!(reserve_tokens(1000, CompactAt::Auto), 16_384);
    assert_eq!(note_budget_tokens(8192, CompactAt::Auto), 982);
    assert_eq!(note_budget_tokens(200_000, CompactAt::Auto), 8192);
}

const PROMPTS: &str = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}>{% endif %}";

fn byte_tokenizer() -> tensorfold_core::Tokenizer {
    // The run's byte→char table, built the way the route tests' harness
    // builds upstream's TestText tokenizer: one byte, one token.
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

/// The template dir: `PROMPTS`, with a PID-unique folder like the route
/// fixture's.
fn template_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("tf-srv-compact-auto-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), PROMPTS).unwrap();
    dir
}

/// Upstream's `Eng`: records every prompt's bytes and answers "OK" then stop.
struct Eng {
    window: u32,
    prompts: Mutex<Vec<Vec<u8>>>,
}

impl Eng {
    fn new(window: u32) -> Eng {
        Eng {
            window,
            prompts: Mutex::new(Vec::new()),
        }
    }
}

impl Engine for Eng {
    fn info(&self) -> Info {
        Info {
            context_window: self.window,
            cache_salt: true,
            ..Info::default()
        }
    }

    fn submit(
        &self,
        id: tensorfold_engine::Id,
        request: Box<Request<'static>>,
        mut sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        let bytes: Vec<u8> = request.prompt.iter().map(|&tok| tok as u8).collect();
        self.prompts.lock().unwrap().push(bytes);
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

    fn cancel(&self, _id: tensorfold_engine::Id) {}

    fn status(&self, _stream_tokens: &mut [u32]) -> Status {
        Status::default()
    }

    fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
        None
    }
}

fn pads(head: &str, n: usize) -> String {
    format!("{head}{}", "x".repeat(n))
}

/// Upstream: `compact_auto_test.zig:22  test "auto under the reserve floor leaves a short request and compacts past fifteen percent"`.
#[test]
fn auto_under_the_reserve_floor_leaves_a_short_request_and_compacts_past_fifteen_percent() {
    let dir = template_dir();
    let template = tensorfold_core::ChatTemplate::open(&dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    let engine = Arc::new(Eng::new(8192));
    let mut config = Config::new("m".to_string());
    config.enable_thinking = false;
    config.use_drafts = true;
    config.default_max_tokens = 32;
    config.compact_at = Some(CompactAt::Auto);
    config.compact_keep = Some(8);
    let state =
        Arc::new(AppState::new(config).with_engine(engine.clone() as Arc<dyn Engine>, text));

    let light = chat::generate_with(
        &state,
        &json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "temperature": 0
        }),
    )
    .expect("the light reply");
    assert!(light.runtime.get("compaction").is_none());
    assert_eq!(engine.prompts.lock().unwrap().len(), 1);

    let msgs: Vec<Value> = vec![
        json!({"role": "user", "content": pads("BIG-", 7000)}),
        json!({"role": "user", "content": "TAIL"}),
    ];
    let reply = chat::generate_with(
        &state,
        &json!({
            "model": "m",
            "messages": msgs,
            "max_tokens": 8,
            "temperature": 0
        }),
    )
    .expect("the compacted reply");
    assert!(reply.runtime.get("compaction").is_some());
    let prompts = engine.prompts.lock().unwrap();
    assert!(
        prompts
            .iter()
            .skip(1)
            .any(|prompt| prompt.windows(4).any(|window| window == b"BIG-")),
        "a post-light prompt carries the chunk text"
    );
}


/// Port-added: compaction's memory notes honor the request's `cache_salt`
/// field (upstream `compact.zig:105/140/178` keyed by `cx.cache_salt`): a
/// salted request neither writes nor reads the shared note, an absent salt
/// writes the note, and a malformed salt is a request refusal.
#[test]
fn compaction_notes_skip_salted_requests_and_accept_the_plain_body() {
    let template_dir = template_dir();
    let template = tensorfold_core::ChatTemplate::open(&template_dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    let engine = Arc::new(Eng::new(8192));
    let make_state = |notes: std::path::PathBuf| {
        let mut config = Config::new("m".to_string());
        config.enable_thinking = false;
        config.use_drafts = true;
        config.default_max_tokens = 32;
        config.compact_at = Some(CompactAt::Auto);
        config.compact_keep = Some(8);
        config.compact_memory = Some(notes);
        Arc::new(
            AppState::new(config)
                .with_tool_ids(crate::ids::Key::of(b"one server's salt key"))
                .with_engine(engine.clone() as Arc<dyn Engine>, Arc::clone(&text)),
        )
    };
    let notes_dir = |tag: &str| {
        let dir = std::env::temp_dir().join(format!(
            "tf-srv-compact-salt-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    };
    let messages = || {
        vec![
            json!({"role": "user", "content": pads("SALTED-", 7000)}),
            json!({"role": "user", "content": "TAIL"}),
        ]
    };

    let salted_dir = notes_dir("salted");
    let salted_state = make_state(salted_dir.clone());
    let reply = chat::generate_with(
        &salted_state,
        &json!({
            "model": "m",
            "messages": messages(),
            "max_tokens": 8,
            "temperature": 0,
            "cache_salt": "tenant-a"
        }),
    )
    .expect("the salted compacted reply");
    assert!(reply.runtime.get("compaction").is_some());
    assert_eq!(
        std::fs::read_dir(&salted_dir).unwrap().count(),
        0,
        "a salted request writes no shared note"
    );
    let refused = match chat::generate_with(
        &salted_state,
        &json!({
            "model": "m",
            "messages": messages(),
            "max_tokens": 8,
            "cache_salt": ""
        }),
    ) {
        Ok(_) => panic!("empty salt refused"),
        Err(refused) => refused,
    };
    assert!(refused.message.contains("cache_salt"), "{}", refused.message);
    std::fs::remove_dir_all(&salted_dir).ok();

    let plain_dir = notes_dir("plain");
    let plain_state = make_state(plain_dir.clone());
    let reply = chat::generate_with(
        &plain_state,
        &json!({
            "model": "m",
            "messages": messages(),
            "max_tokens": 8,
            "temperature": 0
        }),
    )
    .expect("the plain compacted reply");
    assert!(reply.runtime.get("compaction").is_some());
    assert!(
        std::fs::read_dir(&plain_dir).unwrap().count() >= 2,
        "an unsalted request stores the note and its hash"
    );
    std::fs::remove_dir_all(&plain_dir).ok();
}

/// Port-added: a compacted reply writes its request log line once at the plan
/// stage; the rebuild's planned message prepares do not repeat the log
/// (`openai.zig:122-134`, `compact.zig:176` reuses the planned input).
#[test]
fn compacted_request_logs_its_body_once_across_rebuild_prepares() {
    let dir = std::env::temp_dir().join(format!(
        "tf-srv-compact-log-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), PROMPTS).unwrap();
    let log = dir.join("requests.jsonl");
    let template = tensorfold_core::ChatTemplate::open(&dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    let engine = Arc::new(Eng::new(8192));
    let mut config = Config::new("m".to_string());
    config.enable_thinking = false;
    config.use_drafts = true;
    config.default_max_tokens = 32;
    config.compact_at = Some(CompactAt::Auto);
    config.compact_keep = Some(8);
    config.request_log = Some(log.clone());
    config.request_log_replies = false;
    let state =
        Arc::new(AppState::new(config).with_engine(engine.clone() as Arc<dyn Engine>, text));
    let reply = chat::generate_with(
        &state,
        &json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": pads("BIG-", 7000)},
                {"role": "user", "content": "TAIL"}
            ],
            "max_tokens": 8,
            "temperature": 0
        }),
    )
    .expect("the compacted reply");
    assert!(reply.runtime.get("compaction").is_some());
    let logged = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<Value> = logged
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["messages"].as_array().unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(dir);
}
