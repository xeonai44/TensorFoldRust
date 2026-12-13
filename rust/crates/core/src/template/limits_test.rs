//! The limits a chat template is held to: nesting when it is parsed, then
//! steps, recursion and memory when it renders.
//!
//! Port of `zig/src/core/template/limits_test.zig` (96 lines). The render's
//! byte cap has no Rust counterpart (ADR-050), so that walk is not ported.

use super::engine::{self, Diag, Error, Limits};
use serde_json::Value as Json;

/// `head`, then `open` and `close` each `n` times around `middle`, then
/// `tail`.
///
/// Upstream: `limits_test.zig:6  fn nested`.
fn nested(head: &str, open: &str, n: usize, middle: &str, close: &str, tail: &str) -> String {
    let mut out = String::new();
    out.push_str(head);
    for _ in 0..n {
        out.push_str(open);
    }
    out.push_str(middle);
    for _ in 0..n {
        out.push_str(close);
    }
    out.push_str(tail);
    out
}

/// Compiling `source` fails with a message that holds `part`.
///
/// Upstream: `limits_test.zig:17  fn refused`.
fn refused(source: &str, part: &str) {
    let mut diag = Diag::default();
    match engine::compile(source.as_bytes(), Some(&mut diag)) {
        Err(Error::TemplateFailed) => assert!(diag.msg.contains(part), "{}", diag.msg),
        Ok(_) => panic!(
            "compiled instead of failing: {}",
            &source[..source.len().min(80)]
        ),
    }
}

/// `source` rendered with no variables under `limits`: its text, or a
/// failure whose message holds one of `part`.
///
/// Upstream: `limits_test.zig:30  fn rendered`.
fn rendered(source: &str, limits: Option<Limits>, want: &str, part: Option<&str>) {
    let mut diag = Diag::default();
    let mut t = engine::compile(source.as_bytes(), Some(&mut diag)).expect("a compile");
    if let Some(l) = limits {
        t.limits = l;
    }
    match engine::render(
        &t,
        &Json::Null,
        &Json::Null,
        &Json::Null,
        true,
        Some(&mut diag),
    ) {
        Ok(out) => {
            assert!(
                part.is_none(),
                "failed expected: {}",
                &source[..source.len().min(80)]
            );
            assert_eq!(String::from_utf8(out).expect("UTF-8"), want);
        }
        Err(_) => {
            let part = part.unwrap_or_else(|| panic!("unexpected failure: {}", diag.msg));
            assert!(
                part.split('|').any(|one| diag.msg.contains(one)),
                "failed with: {} ({})",
                diag.msg,
                &source[..source.len().min(80)]
            );
        }
    }
}

/// Runs a walk on a stack large enough for the port's debug frames.
fn on_large_stack(walk: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(walk)
        .expect("a test thread")
        .join()
        .expect("the walks");
}

/// Upstream: `limits_test.zig:49  test "security: a template nested past the
/// parser's depth is refused before anything recurses through it"`.
#[test]
fn a_template_nested_past_the_parsers_depth_is_refused() {
    // The legal nested renders recurse through the evaluator: MAX_DEPTH is
    // tuned for Zig's frames, and the port's debug frames are larger.
    on_large_stack(|| {
        let n = 100_000;
        let shapes: &[(&str, &str, &str, &str, &str)] = &[
            ("{{ ", "(", "1", ")", " }}"),
            ("{{ ", "[", "1", "]", " }}"),
            ("{{ ", "not ", "x", "", " }}"),
            ("{{ ", "- ", "1", "", " }}"),
            ("{{ 1", "", "", " if x else 1", " }}"),
            ("", "{% if x %}", "", "{% endif %}", ""),
            ("{{ 1", "", "", " + 1", " }}"),
            ("{{ x", "", "", ".a", " }}"),
            ("{{ x", "", "", "|string", " }}"),
            ("{{ x", "", "", " or x", " }}"),
            ("{% set ", "(", "y", ")", " = 1 %}"),
            ("{{ f", "", "", "(1)", " }}"),
        ];
        for &(head, open, middle, close, tail) in shapes {
            refused(
                &nested(head, open, n, middle, close, tail),
                "nested more than",
            );
        }
        // What a real template nests is far inside the limit and renders as
        // before.
        rendered(&nested("{{ ", "(", 100, "1", ")", " }}"), None, "1", None);
        rendered(
            &nested("{{ 1", "", 199, "", " + 1", " }}"),
            None,
            "200",
            None,
        );
        rendered(
            &nested("", "{% if true %}", 40, "deep", "{% endif %}", ""),
            None,
            "deep",
            None,
        );
    });
}

/// Upstream: `limits_test.zig:70  test "security: a render stops at its
/// steps, its recursion and its memory, and says which"`.
#[test]
fn a_render_stops_at_its_steps_and_its_recursion() {
    // The recursion walks need more stack than a test thread's default, and
    // the stack probe must trip before the real stack does.
    on_large_stack(|| {
        let loops =
            "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}done";
        rendered(
            loops,
            Some(Limits {
                steps: 100_000,
                ..Limits::default()
            }),
            "",
            Some("ran more than 100000 steps"),
        );
        rendered(
            "{% for a in range(1000) %}{% endfor %}done",
            Some(Limits {
                steps: 100_000,
                ..Limits::default()
            }),
            "done",
            None,
        );
        // A macro that calls itself stops at the macro limit, or sooner
        // at the stack's when its frames are large.
        rendered(
            "{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}",
            None,
            "",
            Some("recursion depth exceeded|of stack deep"),
        );
        // Whatever the call is nested in, the stack limit stops it: each
        // shape's frames are a different size.
        for (open, close) in [
            ("not ", ""),
            ("", " | string"),
            ("[", "]"),
            ("namespace(a=", ")"),
            ("- ", ""),
        ] {
            let source = nested(
                "{% macro f(n) %}{{ ",
                open,
                40,
                "f(n + 1)",
                close,
                " }}{% endmacro %}{{ f(0) }}",
            );
            rendered(
                &source,
                None,
                "",
                Some("recursion depth exceeded|of stack deep"),
            );
            rendered(
                &source,
                Some(Limits {
                    stack: 256 << 10,
                    ..Limits::default()
                }),
                "",
                Some("recursed more than 256 KiB of stack deep"),
            );
        }
        // ADR-050: upstream's 8 MiB doubling walk is not ported, because
        // Rust cannot cap a render's allocator; the fits-in-memory walk is.
        rendered(
            "{% set s = '0123456789abcdef' * 1000 %}{{ s | length }}",
            Some(Limits {
                bytes: 8 << 20,
                ..Limits::default()
            }),
            "16000",
            None,
        );
        // An empty sequence repeated is empty at once, whatever the count.
        rendered(
            "{{ ('' * 1000000000000000000) | length }}|{{ ([] * 1000000000000000000) | length }}",
            None,
            "0|0",
            None,
        );
    });
}

/// Upstream: `limits_test.zig:92  test "security: a loop's filter takes a
/// step for each item it tests"`.
#[test]
fn a_loops_filter_takes_a_step_for_each_item_it_tests() {
    rendered(
        "{% for b in range(100000) if b < 0 %}{% endfor %}done",
        Some(Limits {
            steps: 50_000,
            ..Limits::default()
        }),
        "",
        Some("ran more than 50000 steps"),
    );
    rendered(
        "{% for b in range(10) if b is even %}{{ b }}{% endfor %}",
        Some(Limits {
            steps: 50_000,
            ..Limits::default()
        }),
        "02468",
        None,
    );
}
