//! Feasible host-safe walks from `zig/src/server/logprob_parts_test.zig`.
//!
//! Mirrored:
//! - `:211` "a call past parallel_tool_calls false is dropped, not read as
//!   prose" (upstream also calls the production projection directly).
//! - `:203` "answer text that repeats the reasoning takes the answer's own
//!   entries" (adapted to the production `logprob_parts::project` seam).
//!
//! Labelled adaptations and gaps: the live chat/responses routes still carry
//! the older 0.6.6 constraints (`chat.rs` refuses logprobs with stream, tools,
//! stops, structured output or a thinking budget, and returns only
//! `content`; `responses_translate.rs` refuses logprobs/include and
//! `responses.rs` emits empty logprobs arrays), and `responses_translate.rs`
//! is reserved for concurrent tranche 302. The remaining nine fixture-engine
//! integration walks therefore cannot pass without that product wiring and
//! stay documented gaps; these two walks exercise the already-ported
//! `logprob_parts::project` and `tool_parse::parse` host seams that the
//! integration wiring calls.
//!
//! The fixture tokenizer is constructed in place: the byte vocabulary plus
//! the fixture's think-close token 300 (`" response"`); template render and
//! token ids match `logprobs_test.zig`'s `Text`/`Script` shape.

use crate::logprob_parts::{project, Capture, Form};
use crate::reply_text::Stops;
use crate::state::Text;
use serde_json::Value;
use tensorfold_engine::LogprobRow;

const CALL: &str = "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
const TOOLS_JSON: &str = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]";

/// A temporary chat-template directory matching the fixture's `render`
/// ("prompt" is not needed by direct projection) and removed on drop.
struct TemplateDir(std::path::PathBuf);

impl Drop for TemplateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn template_dir(tag: &str) -> TemplateDir {
    let dir = std::env::temp_dir().join(format!(
        "tf-srv-logprob-parts-{}-{}-{}",
        tag,
        std::process::id(),
        crate::clock::now_ns()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("template dir");
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}\n{% endfor %}",
    )
    .expect("template file");
    TemplateDir(dir)
}

/// The fixture `Text`: bytes 0..=255 as the byte vocabulary and the think
/// close token 300 decoding to `" response"`.
fn fixture_text(tag: &str) -> (Text, TemplateDir) {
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
            cs.push(char::from_u32(256 + n).expect("byte char"));
            n += 1;
        }
    }
    let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
        301,
        ahash::RandomState::default(),
    );
    for (b, c) in cs.iter().enumerate() {
        vocab.insert(c.to_string(), b as u32);
    }
    // Filler ids 256..=299 keep the think close at exactly 300.
    for id in 256u32..300 {
        vocab.insert(format!("\u{e000}{id}"), id);
    }
    vocab.insert(crate::reply_text::THINK_MARKERS.close.to_string(), 300);
    let bpe = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .expect("fixture vocab builds");
    let mut inner = tokenizers::Tokenizer::new(bpe);
    inner.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
        false, false, false,
    )));
    inner.with_decoder(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
        false, false, true,
    )));
    let dir = template_dir(tag);
    let template = tensorfold_core::ChatTemplate::open(&dir.0).expect("fixture template");
    let mut text = Text::read(
        tensorfold_core::Tokenizer::for_tests(inner),
        template,
        vec![301],
    );
    text.think_end = Some(300);
    (text, dir)
}

fn bytes_of_entries(entries: &[Value]) -> String {
    let mut out = Vec::new();
    for row in entries {
        for b in row["bytes"].as_array().expect("bytes") {
            out.push(b.as_i64().expect("byte") as u8);
        }
    }
    String::from_utf8(out).expect("utf8")
}

fn rows_for(tokens: &[u32], logprob: impl Fn(usize) -> f32) -> Vec<LogprobRow> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, token)| LogprobRow {
            token: *token,
            logprob: logprob(i),
            ..LogprobRow::default()
        })
        .collect()
}

/// Mirrors `logprob_parts_test.zig:211  test "logprob combinations: a call
/// past parallel_tool_calls false is dropped, not read as prose"`.
#[test]
fn a_call_past_parallel_tool_calls_false_is_dropped_not_read_as_prose() {
    let (text, _dir) = fixture_text("call-past-parallel");
    // Exact upstream reply: the kept call followed by a second call, then 'b'.
    let reply = format!(
        "a{CALL}<tool_call>{{\"name\":\"f\",\"arguments\":{{\"b\":1}}}}</tool_call>b"
    );
    let ids: Vec<u32> = reply.bytes().map(u32::from).collect();
    debug_assert_eq!(ids.len(), reply.len());
    let rows = rows_for(&ids, |i| -((i + 1) as f32));
    let tools: Vec<Value> = serde_json::from_str::<Value>(TOOLS_JSON)
        .expect("tools json")
        .as_array()
        .expect("tools array")
        .clone();
    let parsed = crate::tool_parse::parse(&reply, &tools, Some(1));
    assert_eq!(parsed.content, "ab");
    let lp = project(
        &text,
        Capture::new(&ids, &rows, false, Stops { strings: &[] }),
        &parsed.content,
        None,
        &tools,
        parsed.calls.as_deref(),
        Form::Entries,
    )
    .expect("projection");
    let prose = lp["content"].as_array().expect("content entries");
    assert_eq!(bytes_of_entries(prose), "ab");
    assert_eq!(
        prose[1]["logprob"].as_f64().expect("logprob"),
        -(reply.len() as f64)
    );
    let calls = lp["tool_calls"].as_array().expect("tool_calls groups");
    assert_eq!(
        bytes_of_entries(calls[0]["content"].as_array().expect("call entries")),
        CALL
    );
}

/// Mirrors `logprob_parts_test.zig:203  test "logprob combinations: answer
/// text that repeats the reasoning takes the answer's own entries"`, adapted
/// to the production `project` seam (see the module note on the old route
/// projection).
#[test]
fn answer_text_that_repeats_the_reasoning_takes_the_answers_own_entries() {
    let (text, _dir) = fixture_text("repeat-reasoning");
    let ids = [b'H' as u32, b'i' as u32, 300, b'H' as u32, b'i' as u32];
    let rows = rows_for(&ids, |i| -((i + 1) as f32) / 4.0);
    let lp = project(
        &text,
        Capture::new(&ids, &rows, true, Stops { strings: &[] }),
        "Hi",
        Some("Hi"),
        &[],
        None,
        Form::Entries,
    )
    .expect("projection");
    let content = lp["content"].as_array().expect("content");
    assert_eq!(
        content[0]["logprob"].as_f64().expect("logprob"),
        -1.0
    );
    assert_eq!(bytes_of_entries(content), "Hi");
    let reasoning = lp["reasoning_content"]
        .as_array()
        .expect("reasoning_content");
    assert_eq!(
        reasoning[0]["logprob"].as_f64().expect("logprob"),
        -0.25
    );
    assert_eq!(bytes_of_entries(reasoning), "Hi");
}
