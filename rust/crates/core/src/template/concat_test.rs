//! Interleaved string growth preserves immutable values and request byte
//! ranges.
//!
//! Port of `zig/src/core/template/concat_test.zig` (154 lines). The Zig tests
//! render into a fixed-buffer allocator to prove memory stays linear; Rust has
//! no scoped allocator (ADR-050), so the port renders normally and pins the
//! same text and provenance.

use super::engine::{self, Error};
use super::sequence::List;
use super::value::{Seq, Value};
use serde_json::{Value as Json, json};
use std::rc::Rc;

/// Upstream renders each of these with `add_generation_prompt` false.
fn render(source: &str, messages: &Json, tools: &Json, context: &Json) -> Result<Vec<u8>, Error> {
    engine::render_chat(source.as_bytes(), messages, tools, context, false, None)
}

/// Every byte of `spans` is marked exactly where the text came from request
/// bytes; upstream checks the same by scanning each span.
fn marked(text: &[u8], spans: &[[usize; 2]]) -> Vec<bool> {
    (0..text.len())
        .map(|i| spans.iter().any(|span| span[0] <= i && i < span[1]))
        .collect()
}

/// Upstream: `concat_test.zig:5  test "interleaved concatenations keep
/// namespace append memory linear"`.
#[test]
fn interleaved_concatenations_keep_namespace_append_memory_linear() {
    let content = String::from_utf8(vec![b'x'; 1000]).unwrap();
    let messages: Vec<Json> = (0..600).map(|_| json!({ "content": content })).collect();
    let context = json!({ "pad": "p".repeat(4096) });
    let source = "{% set ns=namespace(out='') %}{% for m in messages %}{% set unrelated=pad+pad %}{% set ns.out=ns.out+m.content %}{% endfor %}{{ ns.out }}";
    let out = render(source, &Json::Array(messages), &Json::Null, &context).unwrap();
    assert_eq!(out.len(), 600_000);
    assert!(out.iter().all(|&byte| byte == b'x'));
}

/// Upstream: `concat_test.zig:33  test "independent namespace strings retain
/// their own append buffers"`.
#[test]
fn independent_namespace_strings_retain_their_own_append_buffers() {
    let content = "x".repeat(1000);
    let messages: Vec<Json> = (0..600).map(|_| json!(content)).collect();
    let source = "{% set ns=namespace(a='', b='') %}{% for m in messages %}{% set ns.a=ns.a+m %}{% set ns.b=ns.b~'<'~m~'>' %}{% endfor %}{{ ns.a }}|{{ ns.b }}";
    let out = render(source, &Json::Array(messages), &Json::Null, &Json::Null).unwrap();
    assert_eq!(out.len(), 600_000 + 1 + 601_200);
    assert!(out[..600_000].iter().all(|&byte| byte == b'x'));
    assert_eq!(out[600_000], b'|');
    for i in 0..600 {
        let chunk = &out[600_001 + i * 1002..][..1002];
        assert_eq!(chunk[0], b'<');
        assert_eq!(&chunk[1..1001], content.as_bytes());
        assert_eq!(chunk[1001], b'>');
    }
}

/// Upstream: `concat_test.zig:60  test "appending forks old aliases without
/// changing their text or provenance"`.
#[test]
fn appending_forks_old_aliases_without_changing_their_text_or_provenance() {
    let seed = "s".repeat(8192);
    let context = json!({ "seed": seed.clone() });
    let source = "{% set ns=namespace(out=seed+'a') %}{% set saved=ns.out %}{% set ns.out=ns.out+'b' %}{% set fork=saved+'c' %}{% set ns.out=ns.out+ns.out %}{{ saved }}|{{ fork }}|{{ ns.out }}";
    let t = engine::compile(source.as_bytes(), None).unwrap();
    let out =
        engine::render_provenance(&t, &Json::Null, &Json::Null, &context, false, None).unwrap();
    let want = format!("{seed}a|{seed}ac|{seed}ab{seed}ab");
    assert_eq!(out.s.as_ref(), want.as_bytes());
    for (i, &byte) in out.s.iter().enumerate() {
        let marked = out.spans.iter().any(|span| span[0] <= i && i < span[1]);
        assert_eq!(byte == b's', marked, "byte {i}");
    }
}

/// Upstream: `concat_test.zig:86  test "namespace list append and prefix
/// replacement use linear memory"`.
#[test]
fn namespace_list_append_and_prefix_replacement_use_linear_memory() {
    let content = "x".repeat(256);
    let messages: Vec<Json> = (0..2000).map(|_| json!(content)).collect();
    let sources = [
        "{% set ns=namespace(xs=[]) %}{% for m in messages %}{% set ns.xs=ns.xs+[m] %}{% endfor %}{{ ns.xs|join('') }}",
        "{% set ns=namespace(xs=messages) %}{% for m in messages %}{% set ns.xs=ns.xs[:-1]+[m] %}{% endfor %}{{ ns.xs|join('') }}",
    ];
    for source in sources {
        let out = render(
            source,
            &Json::Array(messages.clone()),
            &Json::Null,
            &Json::Null,
        )
        .unwrap();
        assert_eq!(out.len(), 512_000);
        assert!(out.iter().all(|&byte| byte == b'x'));
    }
}

/// Upstream: `concat_test.zig:111  test "list concatenation and slice forks
/// preserve saved elements and provenance"`.
#[test]
fn list_concatenation_and_slice_forks_preserve_saved_elements_and_provenance() {
    let context = json!({ "seed": "s" });
    let source = "{% set ns=namespace(xs=[seed]) %}{% set saved=ns.xs %}{% set ns.xs=ns.xs+['a'] %}{% set prefix=ns.xs[:-1] %}{% set fork=prefix+['b'] %}{% set ns.xs=ns.xs[:-1]+['c'] %}{% set doubled=ns.xs+ns.xs %}{{ saved|join }}|{{ prefix|join }}|{{ fork|join }}|{{ ns.xs|join }}|{{ doubled|join }}|{{ doubled[::-1]|join }}|{{ doubled[1::2]|join }}|{{ doubled[9:1]|length }}|{{ (1,)+(2,) }}";
    let t = engine::compile(source.as_bytes(), None).unwrap();
    let out =
        engine::render_provenance(&t, &Json::Null, &Json::Null, &context, false, None).unwrap();
    assert_eq!(out.s.as_ref(), b"s|s|sb|sc|scsc|cscs|cc|0|(1, 2)");
    let marks = marked(&out.s, &out.spans);
    for (byte, marked) in out.s.iter().zip(marks) {
        assert_eq!(*byte == b's', marked);
    }
}

/// Upstream: `concat_test.zig:138  test "deep sequence concatenations flatten
/// without using the call stack"`.
#[test]
fn deep_sequence_concatenations_flatten_without_using_the_call_stack() {
    // The flattening is iterative; releasing the 20,000-deep link chain is
    // Rust's recursive `Rc` drop, so the walk runs on a roomier stack.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let mut xs = Rc::new(List::new(Vec::new(), Seq::List));
            for i in 0..20_000i64 {
                let next = Rc::new(List::new(vec![Value::Int(i)], Seq::List));
                xs = List::concat(&xs, &next);
            }
            assert!(matches!(xs.at(19_999), Value::Int(19_999)));
            let values = xs.values();
            for (i, item) in values.iter().enumerate() {
                assert!(matches!(item, Value::Int(x) if *x == i as i64));
            }
            assert!(Rc::ptr_eq(&values, &xs.values()), "the flat memo is reused");
        })
        .unwrap()
        .join()
        .unwrap();
}
