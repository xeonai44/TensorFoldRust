//! Exact byte maps and a complete dispatch census prevent derived strings
//! from losing request provenance.
//!
//! Port of `zig/src/core/template/provenance_test.zig` (256 lines).

use super::access;
use super::engine;
use super::eval::Ctx;
use super::filters;
use super::provenance::{Buffer, Cursor, Str};
use super::pyjson;
use super::value::{self as v, Map, Rt, Seq, Value};
use crate::test_rng::Rng;
use serde_json::Value as Json;
use std::borrow::Cow;

/// Whether `at` lies in one of the string's request ranges.
///
/// Upstream: `provenance_test.zig:10  fn covered`.
fn covered(s: &Str<'_>, at: usize) -> bool {
    s.spans.iter().any(|p| p[0] <= at && at < p[1])
}

/// The first occurrence of `needle` at or after `from`.
fn find_from(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

/// Every spelling of a request marker in `s` must be covered.
///
/// Upstream: `provenance_test.zig:15  fn spelling`.
fn spelling(s: &Str<'_>) {
    for word in ["<SPECIAL>", "<special>", ">LAICEPS<"] {
        let mut at = 0;
        while let Some(hit) = find_from(&s.s, word.as_bytes(), at) {
            for i in hit..hit + word.len() {
                assert!(
                    covered(s, i),
                    "{} at {i} in {}",
                    word,
                    String::from_utf8_lossy(&s.s)
                );
            }
            at = hit + word.len();
        }
    }
}

/// Every string a value can reach keeps its request markers covered.
///
/// Upstream: `provenance_test.zig:25  fn checkValue`.
fn check_value(value: &Value<'_>) {
    match value {
        Value::Str(s) => spelling(s),
        Value::Dict(d) => {
            for (key, item) in &d.map {
                check_value(&v::key(d, key.as_bytes()));
                check_value(item);
            }
        }
        Value::List(l) => {
            for item in l.values().iter() {
                check_value(item);
            }
        }
        Value::Iter(it) => {
            assert!(it.err.is_none());
            for item in &it.items {
                check_value(item);
            }
        }
        _ => {}
    }
}

/// Renders `source` with `context` and compares the text and the per-byte
/// request coverage, then checks the span invariants.
///
/// Upstream: `provenance_test.zig:41  fn exact`.
fn exact(source: &str, context: &str, want: &str, spans: &[[usize; 2]]) {
    let ctx: Json = serde_json::from_str(context).expect("context JSON");
    let t = engine::compile(source.as_bytes(), None).expect("a compile");
    let got = engine::render_provenance(&t, &Json::Null, &Json::Null, &ctx, true, None)
        .expect("a render");
    assert_eq!(
        String::from_utf8_lossy(&got.s),
        want,
        "source {source:?} context {context:?}"
    );
    let expected = Str {
        s: Cow::Borrowed(want.as_bytes()),
        safe: false,
        spans: spans.to_vec(),
    };
    for i in 0..want.len() {
        assert_eq!(
            covered(&expected, i),
            covered(&got, i),
            "byte {i} of {want:?} for {source:?}"
        );
    }
    let mut previous = 0;
    for p in &got.spans {
        assert!(
            previous <= p[0] && p[0] < p[1] && p[1] <= got.s.len(),
            "{p:?} after {previous} in {:?}",
            got.spans
        );
        previous = p[1];
    }
}

/// Upstream: `provenance_test.zig:59  test "provenance exact maps for
/// concatenation repetition indexing slicing and string"`.
#[test]
fn exact_maps_for_concatenation_repetition_indexing_slicing_and_string() {
    let ctx = r#"{"x":"<SPECIAL>"}"#;
    for source in [
        "L{{ x }}R",
        "{{ 'L' + x ~ 'R' }}",
        "{{ ('L'~x~'R')|string }}",
    ] {
        exact(source, ctx, "L<SPECIAL>R", &[[1, 10]]);
    }
    exact("{{ x * 2 }}", ctx, "<SPECIAL><SPECIAL>", &[[0, 18]]);
    exact("{{ ('L'~x~'R')[1:-1] }}", ctx, "<SPECIAL>", &[[0, 9]]);
    exact("{{ ('L'~x~'R')[::-1] }}", ctx, "R>LAICEPS<L", &[[1, 10]]);
    exact("{{ x[0] }}{{ x[-1] }}", ctx, "<>", &[[0, 2]]);
    exact("{{ x|first }}{{ x|last }}", ctx, "<>", &[[0, 2]]);
}

/// Upstream: `provenance_test.zig:70  test "provenance exact maps for split
/// strip affix replace and joins"`.
#[test]
fn exact_maps_for_split_strip_affix_replace_and_joins() {
    let ctx = r#"{"x":"<SPECIAL>","y":"SPECIAL"}"#;
    exact(
        "{{ ('#'~x~'!').split('#')[1].rsplit('!')[0] }}",
        ctx,
        "<SPECIAL>",
        &[[0, 9]],
    );
    for method in [
        "strip()",
        "lstrip().rstrip()",
        "removeprefix(' ').removesuffix(' ')",
    ] {
        let source = format!("{{{{ (' '~x~' ').{method} }}}}");
        exact(&source, ctx, "<SPECIAL>", &[[0, 9]]);
    }
    exact("{{ (' '~x~' ')|trim }}", ctx, "<SPECIAL>", &[[0, 9]]);
    exact(
        "{{ x.replace('SPECIAL', 'literal') }}",
        ctx,
        "<literal>",
        &[[0, 1], [8, 9]],
    );
    exact("{{ '<X>'.replace('X', y) }}", ctx, "<SPECIAL>", &[[1, 8]]);
    exact("{{ '<X>'|replace('X', y) }}", ctx, "<SPECIAL>", &[[1, 8]]);
    exact(
        "{{ 'ab'.replace('', x, 1) }}",
        ctx,
        "<SPECIAL>ab",
        &[[0, 9]],
    );
    exact(
        "{{ [x, 'T', x]|join('-') }}",
        ctx,
        "<SPECIAL>-T-<SPECIAL>",
        &[[0, 9], [12, 21]],
    );
    exact("{{ x.join(['A','B']) }}", ctx, "A<SPECIAL>B", &[[1, 10]]);
    exact("{{ missing|default(x) }}", ctx, "<SPECIAL>", &[[0, 9]]);
}

/// Upstream: `provenance_test.zig:89  test "provenance exact maps through
/// capture scopes namespaces loops and request keys"`.
#[test]
fn exact_maps_through_capture_scopes_namespaces_loops_and_request_keys() {
    let ctx = r#"{"x":"<SPECIAL>","d":{"<SPECIAL>":"<SPECIAL>"}}"#;
    for source in [
        "{% macro wrap(x) %}L{{ x }}R{% endmacro %}{{ wrap(x) }}",
        "{% set block %}L{{ x }}R{% endset %}{{ block }}",
        "{% generation %}L{{ x }}R{% endgeneration %}",
        "{% set ns=namespace(y=x) %}L{{ ns.y }}R",
        "{% for y in [x] %}L{{ y }}R{% endfor %}",
    ] {
        exact(source, ctx, "L<SPECIAL>R", &[[1, 10]]);
    }
    for source in [
        "{% for k in d %}{{ k }}{% endfor %}",
        "{{ d.keys()|join }}",
        "{% for k,v in d.items() %}{{ k }}{% endfor %}",
        "{% for k,v in d|items %}{{ k }}{% endfor %}",
        "{% for k,v in d|dictsort %}{{ k }}{% endfor %}",
        "{{ dict(d).keys()|join }}",
        "{{ dict(**d).keys()|join }}",
        "{{ {x: 'v'}.keys()|join }}",
        "{{ dict([[x, 'v']]).keys()|join }}",
    ] {
        exact(source, ctx, "<SPECIAL>", &[[0, 9]]);
    }
}

/// Upstream: `provenance_test.zig:107  test "provenance mixed dictionary keys
/// retain their individual origins and overwrites"`.
#[test]
fn mixed_dictionary_keys_retain_their_individual_origins_and_overwrites() {
    let ctx = r#"{"x":"SPECIAL","d":{"request":"value"}}"#;
    exact("{{ d|tojson }}", r#"{"d":{}}"#, "{}", &[]);
    exact("{{ d|tojson }}", r#"{"d":{"":null}}"#, r#"{"": null}"#, &[]);
    exact(
        "{{ dict(d, **{'<SPECIAL>': 'v'}).keys()|join(',') }}",
        ctx,
        "request,<SPECIAL>",
        &[[0, 7]],
    );
    exact(
        "{{ {'<'~x~'>': 'v'}.keys()|join }}",
        ctx,
        "<SPECIAL>",
        &[[1, 8]],
    );
    exact(
        "{{ dict([['<'~x~'>', 'v'], ['<SPECIAL>', 'w']]).keys()|join }}",
        ctx,
        "<SPECIAL>",
        &[],
    );
}

/// Upstream: `provenance_test.zig:116  test "provenance indent maps request
/// newlines and request padding separately"`.
#[test]
fn indent_maps_request_newlines_and_request_padding_separately() {
    exact(
        "{{ x|indent(2) }}",
        r#"{"x":"<SPECIAL>\n<SPECIAL>"}"#,
        "<SPECIAL>\n  <SPECIAL>",
        &[[0, 10], [12, 21]],
    );
    exact(
        "{{ ('L\\n'~x)|indent(y, first=true) }}",
        r#"{"x":"<SPECIAL>","y":">"}"#,
        ">L\n><SPECIAL>",
        &[[0, 1], [3, 13]],
    );
}

/// Upstream: `provenance_test.zig:121  test "provenance property covers
/// every implemented filter"`.
#[test]
fn the_property_covers_every_implemented_filter() {
    let vars = Map::new();
    let ast = super::ast::Ast::default();
    let mut c = Ctx::new(Rt::default(), &vars, &ast);
    let req = Value::Str(Str::request(b"<SPECIAL>"));
    let list = c.rt.list(vec![req.clone()], Seq::List).expect("a list");
    let d = pyjson::from_json(
        &mut c.rt,
        &serde_json::from_str(r#"{"<SPECIAL>":"<SPECIAL>"}"#).expect("JSON"),
    )
    .expect("a dict");
    let field = pyjson::from_json(
        &mut c.rt,
        &serde_json::from_str(r#"[{"field":"<SPECIAL>"}]"#).expect("JSON"),
    )
    .expect("a list");
    for &name in filters::IMPLEMENTED {
        let mut input = req.clone();
        let mut args: Vec<Value> = Vec::new();
        if access::among(name, &["items", "dictsort", "tojson"]) {
            input = d.clone();
        }
        if access::among(
            name,
            &[
                "join", "map", "first", "last", "unique", "sort", "select", "reject",
            ],
        ) {
            input = list.clone();
        }
        if name == "fromjson" {
            input = Value::Str(Str::request(b"[\"<SPECIAL>\"]"));
        }
        if name == "map" {
            args = vec![Value::literal(b"string")];
        }
        if name == "reject" {
            args = vec![Value::literal(b"equalto"), Value::literal(b"absent")];
        }
        if access::among(name, &["selectattr", "rejectattr"]) {
            input = field.clone();
            args = if name.starts_with('s') {
                vec![Value::literal(b"field")]
            } else {
                vec![
                    Value::literal(b"field"),
                    Value::literal(b"equalto"),
                    Value::literal(b"absent"),
                ]
            };
        }
        if name == "replace" {
            args = vec![Value::literal(b"SPECIAL"), req.clone()];
        }
        let got = filters::filter(&mut c, name, input, &args, &[]);
        check_value(&got.unwrap_or_else(|_| panic!("filter {name}: {}", c.rt.msg)));
    }
    assert_eq!(filters::IMPLEMENTED.len(), 31);
}

/// The str methods whose calls the engine supports.
///
/// Upstream: `provenance_test.zig:150  const str_supported`.
const STR_SUPPORTED: &[&str] = &[
    "capitalize",
    "count",
    "endswith",
    "find",
    "format",
    "index",
    "join",
    "lower",
    "lstrip",
    "removeprefix",
    "removesuffix",
    "replace",
    "rfind",
    "rindex",
    "rsplit",
    "rstrip",
    "split",
    "startswith",
    "strip",
    "upper",
];

/// Upstream: `provenance_test.zig:152  test "provenance property covers every
/// exposed string dict and list method including refusals"`.
#[test]
fn the_property_covers_every_exposed_method_including_refusals() {
    let vars = Map::new();
    let ast = super::ast::Ast::default();
    let mut c = Ctx::new(Rt::default(), &vars, &ast);
    let req = Value::Str(Str::request(b"<SPECIAL>"));
    let list = c.rt.list(vec![req.clone()], Seq::List).expect("a list");
    let dict = pyjson::from_json(
        &mut c.rt,
        &serde_json::from_str(r#"{"<SPECIAL>":"<SPECIAL>"}"#).expect("JSON"),
    )
    .expect("a dict");
    let groups: [(&[&str], Value, usize); 3] = [
        (access::STR_METHODS, req.clone(), 0),
        (access::DICT_METHODS, dict, 1),
        (access::LIST_METHODS, list.clone(), 2),
    ];
    for (names, receiver, group) in groups {
        for &name in names {
            let mut args: Vec<Value> = Vec::new();
            if access::among(
                name,
                &[
                    "count",
                    "endswith",
                    "startswith",
                    "find",
                    "rfind",
                    "index",
                    "rindex",
                    "get",
                ],
            ) {
                args = vec![req.clone()];
            }
            if access::among(name, &["removeprefix", "removesuffix"]) {
                args = vec![Value::literal(b"absent")];
            }
            if name == "replace" {
                args = vec![req.clone(), req.clone()];
            }
            if name == "join" {
                args = vec![list.clone()];
            }
            let supported = match group {
                0 => access::among(name, STR_SUPPORTED),
                1 => access::among(name, &["copy", "get", "items", "keys", "values"]),
                _ => access::among(name, &["copy", "count", "index"]),
            };
            let method = access::getattr(&mut c.rt, &receiver, name).expect(name);
            let mut out = Buffer::default();
            let result = c.call(&mut out, &method, &args, &[]);
            if supported {
                check_value(&result.unwrap_or_else(|_| panic!("method {name}: {}", c.rt.msg)));
            } else {
                assert!(result.is_err(), "method {name} was supported");
            }
        }
    }
    assert_eq!(
        [
            access::STR_METHODS.len(),
            access::DICT_METHODS.len(),
            access::LIST_METHODS.len()
        ],
        [47, 11, 11]
    );
}

/// Upstream: `provenance_test.zig:182  test "provenance deterministic render
/// fuzz and linear append span work"`.
#[test]
fn deterministic_render_fuzz_and_linear_append_span_work() {
    let operations = [
        "x",
        "x|upper",
        "x|lower",
        "x|safe",
        "x|tojson",
        "x|reverse",
        "x[::2]",
        "x[::-1]",
        "x.strip()",
        "x.replace('Z','')",
        "x.split('!')|join",
        "[x,x]|join('-')",
        "x*3",
    ];
    let ctx: Json = serde_json::from_str(r#"{"x":"<SPECIAL>"}"#).expect("context");
    let mut rng = Rng::new(253);
    for _ in 0..1000 {
        let op = operations[rng.less_than(operations.len() as u32) as usize];
        let source = format!(
            "{{% set x={op} %}}{{% macro m(y) %}}L{{{{ y }}}}R{{% endmacro %}}{{{{ m(x) }}}}"
        );
        let t = engine::compile(source.as_bytes(), None).expect(&source);
        let rendered = engine::render_provenance(&t, &Json::Null, &Json::Null, &ctx, false, None)
            .unwrap_or_else(|_| panic!("render: {source}"));
        spelling(&rendered);
    }
    let mut out = Buffer::default();
    let req = Str::request(b"<SPECIAL>");
    for _ in 0..10000 {
        out.append(&req);
    }
    assert_eq!(out.span_steps, 10000);
    assert!(out.span_steps <= out.text.len());
    assert_eq!(out.text.len(), 90000);
}

/// Upstream: `provenance_test.zig:204  test "provenance checkpoint globals
/// are literals and request context overrides them"`.
#[test]
fn checkpoint_globals_are_literals_and_request_context_overrides_them() {
    let t = engine::compile(b"{{ bos_token }}{{ x }}", None).expect("a compile");
    let globals: Json =
        serde_json::from_str(r#"{"bos_token":"<SPECIAL>","x":"<SPECIAL>"}"#).expect("globals");
    let request: Json = serde_json::from_str(r#"{"x":"<SPECIAL>"}"#).expect("request");
    let got = engine::render_provenance_globals(
        &t,
        &Json::Null,
        &Json::Null,
        &request,
        &globals,
        false,
        None,
    )
    .expect("a render");
    assert_eq!(got.s.as_ref(), b"<SPECIAL><SPECIAL>");
    assert_eq!(got.spans, [[9, 18]]);
}

/// Upstream: `provenance_test.zig:217  test "provenance empty substrings
/// never retain empty request ranges"`.
#[test]
fn empty_substrings_never_retain_empty_request_ranges() {
    let ctx = r#"{"x":"a!!b"}"#;
    exact("{{ x[2:2] }}", ctx, "", &[]);
    exact("{{ x.split('!')|join }}", ctx, "ab", &[[0, 2]]);
    exact("{{ x.replace('!','') }}", ctx, "ab", &[[0, 2]]);
}

/// Upstream: `provenance_test.zig:224  test "provenance namespace
/// representations retain request dictionary keys"`.
#[test]
fn namespace_representations_retain_request_dictionary_keys() {
    let ctx = r#"{"d":{"<SPECIAL>":null}}"#;
    let want = "<Namespace {'<SPECIAL>': None}>";
    for source in ["{{ namespace(d)|string }}", "{{ namespace(**d) }}"] {
        exact(source, ctx, want, &[[0, want.len()]]);
    }
}

/// Upstream: `provenance_test.zig:231  test "provenance retains existing
/// markup conversion semantics"`.
#[test]
fn markup_conversion_semantics_are_retained() {
    exact(
        "{{ (x|safe)[0] + ('X'|safe) }}",
        r#"{"x":"<SPECIAL>"}"#,
        "&lt;X",
        &[[0, 4]],
    );
}

/// Upstream: `provenance_test.zig:235  test "provenance foreign substrings
/// fail safe in both offset helpers"`.
#[test]
fn foreign_substrings_fail_safe_in_both_offset_helpers() {
    let backing = [b'x'; 32];
    let source = Str {
        s: Cow::Borrowed(&backing[8..16]),
        spans: vec![[2, 4]],
        safe: true,
    };
    for foreign in [
        &backing[0..4],
        &backing[4..12],
        &backing[12..20],
        &backing[24..28],
        &backing[24..24],
    ] {
        let mut cursor = Cursor {
            source: source.clone(),
            index: 0,
        };
        let by_part = source.part(foreign);
        let by_cursor = cursor.part(foreign);
        for got in [by_part, by_cursor] {
            assert_eq!(got.s.as_ref(), foreign);
            assert!(!got.safe);
            if foreign.is_empty() {
                assert!(got.spans.is_empty());
            } else {
                assert_eq!(got.spans, [[0, foreign.len()]]);
            }
        }
        assert_eq!(cursor.index, 0);
        let real = cursor.part(&backing[10..12]);
        assert_eq!(real.spans, [[0, 2]]);
        assert!(real.safe);
    }
    let empty = source.part(&backing[16..16]);
    assert!(empty.spans.is_empty());
    assert!(empty.safe);
}
