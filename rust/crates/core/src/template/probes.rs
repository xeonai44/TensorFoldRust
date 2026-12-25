//! The upstream template probes, rendered by the ported engine.
//!
//! Port of `zig/src/core/template/tests.zig` (251 lines): the probe table is
//! copied by a generator from the upstream source (Zig literals decoded and
//! re-encoded as Rust literals), never retyped. The allocator-budget tests
//! (a render's memory staying linear, the caller's allocator left with only
//! text and spans) have no Rust counterpart and are noted with the map entry.

use super::engine::{self, Diag};
use serde_json::Value as Json;

/// The shared variables: messages, tools, bos/eos tokens.
///
/// Upstream: `tests.zig:43  const shared`.
const SHARED: &str = "{\"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \" Hello \"}, {\"role\": \"user\", \"content\": \"Bye\"}], \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}], \"bos_token\": \"<s>\", \"eos_token\": \"</s>\"}";

/// One probe: source, expected text or None, expected raised message or None.
///
/// Upstream: `tests.zig:45  const probes`.
const PROBES: &[(&str, Option<&str>, Option<&str>)] = &[
    (
        "{% for m in messages %}{{ loop.index }}/{{ loop.length }} {{ loop.revindex0 }} {{ loop.first }} {{ loop.last }} {{ loop.previtem.role if loop.previtem }}|{{ loop.nextitem.role if loop.nextitem is defined }}\n{% endfor %}",
        Some(
            "1/3 2 True False |assistant\n2/3 1 False False user|user\n3/3 0 False True assistant|\n",
        ),
        None,
    ),
    (
        "{% set x = 1 %}{% for i in [1, 2] %}{{ x }}{% set x = x + i %}{{ x }}{% endfor %}{{ x }}",
        Some("12131"),
        None,
    ),
    (
        "{% set ns = namespace(n=0, s='') %}{% for i in range(5) if i is odd %}{% set ns.n = ns.n + i %}{% set ns.s = ns.s ~ i %}{% endfor %}{{ ns.n }}:{{ ns.s }}:{{ ns }}",
        Some("4:13:<Namespace {'n': 4, 's': '13'}>"),
        None,
    ),
    (
        "{% macro m(a, b=2, c='x') %}[{{ a }}|{{ b }}|{{ c }}|{{ d }}]{% endmacro %}{{ m(1) }}{{ m(1, 3) }}{{ m(1, c='z') }}{{ m() }}{% set d = 'late' %}{{ m(4) }}",
        Some("[1|2|x|][1|3|x|][1|2|z|][|2|x|][4|2|x|late]"),
        None,
    ),
    (
        "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, 2) }}",
        None,
        None,
    ),
    (
        "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, b=2) }}",
        None,
        None,
    ),
    (
        "{% for i in [3, 1, 2] %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% if i == 2 %}{% break %}{% endif %}{% else %}empty{% endfor %}",
        Some("32"),
        None,
    ),
    (
        "{% for i in [] %}x{% else %}empty{% endfor %}|{% for i in [1] %}{% continue %}{% else %}else-after-continue{% endfor %}",
        Some("empty|else-after-continue"),
        None,
    ),
    (
        "{%- if true -%}   trimmed   {%- endif -%}  |  {% if true %}\n  kept\n{% endif %}\n    {% if true %}lstrip{% endif %}  {%+ if true %}plus{% endif %}  {{- ' dash' }}  {#- comment -#}  end",
        Some("trimmed|    kept\nlstrip  plus dashend"),
        None,
    ),
    (
        "{{ 'a\\tb\\n\\x41\u{e9}\\101\\\\q' if false else 'esc:\\t\\x41\u{e9}\\101\\q' }}|{{ \"it's\" }}|{{ 'say \"hi\"' }}",
        Some("esc:\tA\u{e9}A\\q|it's|say \"hi\""),
        None,
    ),
    (
        "{{ [1, 'a', none, true, 1.5, [2], {'k': 'v'}, ('t',), (1, 2)] }}|{{ {'a': 1, 'b': [1.0, 1e16, -0.0]} }}|{{ (1,) | string }}",
        Some(
            "[1, 'a', None, True, 1.5, [2], {'k': 'v'}, ('t',), (1, 2)]|{'a': 1, 'b': [1.0, 1e+16, -0.0]}|(1,)",
        ),
        None,
    ),
    (
        "{{ messages | tojson }}|{{ tools | tojson(indent=2) }}|{{ {'b': 1, 'a': '\u{e9}'} | tojson(sort_keys=true, ensure_ascii=true) }}|{{ [1, [2]] | tojson(separators=(',', ':')) }}",
        Some(
            "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \" Hello \"}, {\"role\": \"user\", \"content\": \"Bye\"}]|[\n  {\n    \"type\": \"function\",\n    \"function\": {\n      \"name\": \"weather\",\n      \"description\": \"Get weather\",\n      \"parameters\": {\n        \"type\": \"object\",\n        \"properties\": {\n          \"city\": {\n            \"type\": \"string\"\n          }\n        },\n        \"required\": [\n          \"city\"\n        ]\n      }\n    }\n  }\n]|{\"a\": \"\\u00e9\", \"b\": 1}|[1,[2]]",
        ),
        None,
    ),
    (
        "{{ 'Hello World'[::-1] }}|{{ 'h\u{e9}llo'[1:4] }}|{{ [1, 2, 3, 4][-2:] }}|{{ 'abc'[5:] }}|{{ (1, 2, 3)[::2] }}|{{ 'abc'[-1] }}|{{ 'abc'[10] is defined }}",
        Some("dlroW olleH|\u{e9}ll|[3, 4]||(1, 3)|c|False"),
        None,
    ),
    (
        "{{ '  x y  '.strip() }}|{{ 'xxhixx'.strip('x') }}|{{ 'a,b,,c'.split(',') }}|{{ ' a  b '.split() }}|{{ 'a b c'.split(None, 1) }}|{{ 'a b c'.rsplit(' ', 1) }}|{{ 'aaa'.replace('a', 'b', 2) }}|{{ 'abc'.replace('', '-') }}",
        Some("x y|hi|['a', 'b', '', 'c']|['a', 'b']|['a', 'b c']|['a b', 'c']|bba|-a-b-c-"),
        None,
    ),
    (
        "{{ 'hello'.find('l') }}|{{ 'hello'.rfind('l') }}|{{ 'h\u{e9}llo'.find('l') }}|{{ 'hello'.startswith(('x', 'he')) }}|{{ 'hello'.endswith('lo', 0, 5) }}|{{ 'a-b'.count('-') }}|{{ 'x'.join(['a', 'b']) }}|{{ 'pre_x'.removeprefix('pre_') }}",
        Some("2|3|2|True|True|1|axb|x"),
        None,
    ),
    (
        "{{ '\u{c6}\u{d8}\u{c5} stra\u{df}e'.lower() }}|{{ '\u{c6}\u{d8}\u{c5} stra\u{df}e'.upper() }}|{{ 'abc' | upper }}|{{ none | upper }}|{{ 'ABC' | lower }}|{{ 42 | string }}|{{ 1.0 | string }}|{{ [1] | string }}",
        Some("\u{e6}\u{f8}\u{e5} stra\u{df}e|\u{c6}\u{d8}\u{c5} STRASSE|ABC|NONE|abc|42|1.0|[1]"),
        None,
    ),
    (
        "{{ '\u{3a3}\u{391}\u{3a3} \u{39f}\u{394}\u{3a5}\u{3a3}\u{3a3}\u{395}\u{3a5}\u{3a3} A\u{3a3}\\'b' | lower }}|{{ ['\u{3a3}a', '\u{3c3}b', '\u{3a3}A'] | sort }}|{{ {'\u{c4}rger': 1, '\u{e4}pfel': 2, 'Zed': 3} | dictsort }}",
        Some(
            "\u{3c3}\u{3b1}\u{3c2} \u{3bf}\u{3b4}\u{3c5}\u{3c3}\u{3c3}\u{3b5}\u{3c5}\u{3c2} a\u{3c3}'b|['\u{3a3}a', '\u{3a3}A', '\u{3c3}b']|[('Zed', 3), ('\u{e4}pfel', 2), ('\u{c4}rger', 1)]",
        ),
        None,
    ),
    (
        "{{ undefined_name }}|{{ undefined_name is defined }}|{{ undefined_name | default('dflt') }}|{{ '' | default('empty', true) }}|{{ none | default('n') }}|{{ undefined_name | length }}|{{ undefined_name ~ 'x' }}",
        Some("|False|dflt|empty|None|0|x"),
        None,
    ),
    ("{{ x.y }}", None, None),
    ("{{ 'a' + undefined_name }}", None, None),
    ("{{ messages[0].nope.deeper }}", None, None),
    (
        "{{ messages[0]['role'] }}|{{ messages[0].role }}|{{ messages.0.role }}|{{ messages[0].items is defined }}|{{ messages[0].get('role') }}|{{ messages[0].get('nope', 'd') }}|{{ messages[0].pop is defined }}",
        Some("user|user|user|True|user|d|False"),
        None,
    ),
    (
        "{{ [3, 1, 2] | sort }}|{{ ['b', 'A', 'a'] | sort }}|{{ ['b', 'A', 'a'] | sort(case_sensitive=true) }}|{{ ['b', 'a'] | sort(reverse=true) }}|{{ ['a', 'A', 'b'] | unique | list }}|{{ [1, 2] | reverse | list }}|{{ 'abc' | reverse }}",
        Some("[1, 2, 3]|['A', 'a', 'b']|['A', 'a', 'b']|['b', 'a']|['a', 'b']|[2, 1]|cba"),
        None,
    ),
    (
        "{{ {'b': 1, 'A': 2, 'a': 3} | dictsort }}|{{ {'b': 1, 'a': 2} | dictsort(by='value', reverse=true) }}|{{ {'x': 1} | items | list }}|{{ [1, 2, 3] | first }}|{{ [1, 2, 3] | last }}|{{ [] | first is defined }}",
        Some("[('A', 2), ('a', 3), ('b', 1)]|[('a', 2), ('b', 1)]|[('x', 1)]|1|3|False"),
        None,
    ),
    (
        "{{ ['a', 'b'] | map('upper') | list }}|{{ messages | map(attribute='role') | join(',') }}|{{ messages | selectattr('role', 'equalto', 'user') | list | length }}|{{ [0, 1, 2] | select | list }}|{{ [0, 1, 2] | reject('odd') | list }}|{{ messages | rejectattr('content') | list | length }}",
        Some("['A', 'B']|user,assistant,user|2|[1, 2]|[0, 2]|0"),
        None,
    ),
    (
        "{{ 'a\\nb\\n\\nc' | indent(2) }}|{{ 'a\\nb' | indent(2, true) }}|{{ 'a\\n\\nb' | indent('> ', blank=true) }}|{{ 'x&<>\"\\'' | e }}|{{ ('<b>' | safe) + '<i>' }}|{{ '<i>' + ('<b>' | safe) }}|{{ 'x' | replace('x', 'y') }}",
        Some(
            "a\n  b\n\n  c|  a\n  b|a\n> \n> b|x&amp;&lt;&gt;&#34;&#39;|<b>&lt;i&gt;|&lt;i&gt;<b>|y",
        ),
        None,
    ),
    (
        "{{ 1 + 2 }}|{{ 7 // 2 }}|{{ -7 // 2 }}|{{ 7 % 3 }}|{{ -7 % 3 }}|{{ 7 / 2 }}|{{ 2 ** 10 }}|{{ 2 ** -1 }}|{{ 1.5 * 2 }}|{{ -7.5 // 2 }}|{{ -7.5 % 2 }}|{{ true + 1 }}|{{ 'ab' * 2 }}|{{ [1] * 2 }}|{{ 10 / 4 }}|{{ 0.1 + 0.2 }}|{{ 1e300 * 1e10 }}",
        Some("3|3|-4|1|2|3.5|1024|0.5|3.0|-4.0|0.5|2|abab|[1, 1]|2.5|0.30000000000000004|inf"),
        None,
    ),
    (
        "{{ 1 == 1.0 }}|{{ 'a' < 'b' }}|{{ [1, 2] < [1, 3] }}|{{ 1 < 2 < 3 }}|{{ 3 > 2 > 2 }}|{{ 'a' in 'cat' }}|{{ 'x' not in ['x'] }}|{{ 'k' in {'k': 1} }}|{{ none == none }}|{{ undefined_name == undefined_other }}|{{ (1, 2) == [1, 2] }}",
        Some("True|True|True|True|False|True|False|True|True|True|False"),
        None,
    ),
    ("{{ 1 < 'a' }}", None, None),
    ("{{ 'a' in 1 }}", None, None),
    (
        "{{ none is none }}|{{ 1 is number }}|{{ true is number }}|{{ true is integer }}|{{ 1.0 is float }}|{{ 'x' is string }}|{{ {} is mapping }}|{{ {} is sequence }}|{{ 'x' is sequence }}|{{ undefined_name is sequence }}|{{ undefined_name is iterable }}|{{ none is iterable }}|{{ 3 is odd }}|{{ 4 is even }}|{{ 9 is divisibleby 3 }}|{{ 'a' is in 'abc' }}|{{ 1 is eq 1 }}|{{ 2 is gt 1 }}|{{ false is sameas false }}|{{ 'tojson' is filter }}|{{ 'odd' is test }}|{{ x is callable }}|{{ range is callable }}",
        Some(
            "True|True|True|False|True|True|True|True|True|True|True|False|True|True|True|True|True|True|True|True|True|True|True",
        ),
        None,
    ),
    (
        "{{ range(3) | list }}|{{ range(1, 10, 3) | list }}|{{ range(5, 0, -2) | list }}|{{ range(3) }}|{{ range(0, 10, 2) }}|{{ range(3) | length }}",
        Some("[0, 1, 2]|[1, 4, 7]|[5, 3, 1]|range(0, 3)|range(0, 10, 2)|3"),
        None,
    ),
    (
        "{% set captured %}  inner {{ 1 + 1 }}  {% endset %}[{{ captured }}]|{% set up | upper %}shout{% endset %}{{ up }}",
        Some("[  inner 2  ]|SHOUT"),
        None,
    ),
    (
        "{% set a, b = [1, 2] %}{{ a }}{{ b }}|{% for k, v in {'x': 1, 'y': 2} | items %}{{ k }}={{ v }};{% endfor %}|{% for a, (b, c) in [(1, (2, 3))] %}{{ a }}{{ b }}{{ c }}{% endfor %}",
        Some("12|x=1;y=2;|123"),
        None,
    ),
    ("{% set a, b = [1] %}", None, None),
    (
        "{{ raise_exception('custom failure: ' ~ 42) }}",
        None,
        Some("custom failure: 42"),
    ),
    (
        "{{ messages[0].content if messages else 'none' }}|{{ 'yes' if '' else 'no' }}|{{ ('a' if false) is defined }}|{{ none or 'fallback' }}|{{ 0 and 'never' }}|{{ not none }}",
        Some("Hi|no|False|fallback|0|True"),
        None,
    ),
    (
        "{% for i in range(3) %}{{ loop.cycle('odd', 'even') }}{{ loop.changed(i // 2) }}{% endfor %}",
        Some("oddTrueevenFalseoddTrue"),
        None,
    ),
    (
        "{% generation %}gen {{ 1 }}{% endgeneration %}|{% raw %}{{ raw }} {% not a tag %}{% endraw %}",
        Some("gen 1|{{ raw }} {% not a tag %}"),
        None,
    ),
    (
        "{% macro outer() %}{{ inner() }}{% endmacro %}{% macro inner() %}inner-ok{% endmacro %}{{ outer() }}",
        Some("inner-ok"),
        None,
    ),
    (
        "{% for m in messages %}{{ late_var }}{% endfor %}{% set late_var = 'root' %}{{ late_var }}",
        Some("root"),
        None,
    ),
    (
        "{% if false %}{% set y = 1 %}{% endif %}{{ y }}|{% if true %}{% set y = 2 %}{% endif %}{{ y }}",
        Some("|2"),
        None,
    ),
    (
        "{{ messages | length }}|{{ messages[-1].role }}|{{ messages[99] is defined }}|{{ messages[0]['nope'] is defined }}|{{ (messages | first).role }}|{{ tools | length if tools else 0 }}|{{ documents }}|{{ bos_token }}{{ eos_token }}",
        Some("3|user|False|False|user|1|None|<s></s>"),
        None,
    ),
    (
        "{{ messages[0].content.type }}|{{ 'abc'.nope is defined }}|{{ none.x is defined }}|{{ (1).real is defined }}|{{ {}.items() | list }}|{{ {'a': 1}.items() }}|{{ {'a': 1}.keys() | list }}|{{ {'a': 1}.values() | list }}",
        Some("|False|False|True|[]|dict_items([('a', 1)])|['a']|[1]"),
        None,
    ),
    (
        "{{ [1, 2, 3] | join('-') }}|{{ [1, none, 'x'] | join }}|{{ 'abc' | list }}|{{ {'a': 1, 'b': 2} | list }}|{{ 'h\u{e9}llo' | length }}|{{ {'a': 1} | length }}|{{ 'a b' | trim }}|{{ ' x ' | trim('x ') }}",
        Some("1-2-3|1Nonex|['a', 'b', 'c']|['a', 'b']|5|1|a b|"),
        None,
    ),
    ("{{ x | nofilter }}", None, None),
    (
        "{{ 'a' ~ 1 ~ none ~ 1.5 ~ [1] ~ true }}|{{ -1 }}|{{ -(1) }}|{{ +1 }}|{{ - 1.5 }}|{{ not true }}|{{ 'x' * 0 }}|{{ 1.0 == 1 }}|{{ 1e2 }}|{{ 1_000 }}|{{ 0x1F }}|{{ 1.5e-7 }}|{{ 12.5E3 }}",
        Some("a1None1.5[1]True|-1|-1|1|-1.5|False||True|100.0|1000|31|1.5e-07|12500.0"),
        None,
    ),
    (
        "{{ dict(a=1, b='x') }}|{{ namespace(a=1).a }}|{{ namespace({'q': 2}).q }}|{% set n = namespace() %}{% set n.v = [1] %}{{ n.v }}",
        Some("{'a': 1, 'b': 'x'}|1|2|[1]"),
        None,
    ),
    ("{% set t = 'x' %}{% set t.attr = 1 %}", None, None),
    (
        "{{ messages[0].content[0] }}|{{ 'abc'[0:2] }}|{{ 'abc'[:-1] }}|{{ 'abc'['upper']() }}",
        Some("H|ab|ab|ABC"),
        None,
    ),
    (
        "{{ ['b', 'a'] | sort | join }}{{ [{'n': 'b'}, {'n': 'a'}] | sort(attribute='n') | map(attribute='n') | join }}{{ [{'n': 1}] | map(attribute='m', default='d') | join }}",
        Some("ababd"),
        None,
    ),
    (
        "{% for x in 'ab' %}{{ x }}{{ loop.index0 }}{% endfor %}|{% for k in {'p': 1, 'q': 2} %}{{ k }}{% endfor %}|{% for x in none %}{% endfor %}",
        None,
        None,
    ),
    (
        "{%- for m in messages -%}\n    {%- set content = m.content | trim -%}\n    {{- '<' + m.role + '>' + content -}}\n{%- endfor %}\nx",
        Some("<user>Hi<assistant>Hello<user>Byex"),
        None,
    ),
    (
        "{{ '0.5'|float }}|{{ 3|float }}|{{ 'abc'|float }}|{{ 'abc'|float(2.5) }}|{{ true|float }}|{{ ' 7 '|float }}|{{ none|float }}|{{ 0.9|float }}|{{ '1e3'|float }}|{{ ''|float }}|{{ '0x10'|float }}",
        Some("0.5|3.0|0.0|2.5|1.0|7.0|0.0|0.9|1000.0|0.0|0.0"),
        None,
    ),
    (
        "{{ '1_0'|float }}|{{ '1__0'|float }}|{{ '_1'|float }}|{{ '1_'|float }}|{{ '1_0.5_5'|float }}|{{ [1]|float }}|{{ {}|float(7) }}|{{ 'x'|float(default=2.5) }}",
        Some("10.0|0.0|0.0|0.0|10.55|0.0|7|2.5"),
        None,
    ),
    (
        "{{ '1.'|float }}|{{ '.5'|float }}|{{ '+3'|float }}|{{ '-0'|float }}|{{ 'inf'|float }}|{{ 'nan'|float }}|{{ '1e'|float }}|{{ '1e1_0'|float }}|{{ '1_.5'|float }}",
        Some("1.0|0.5|3.0|-0.0|inf|nan|0.0|10000000000.0|0.0"),
        None,
    ),
    ("{{ 1|float(2, 3) }}", None, None),
    ("{{ 1|float(boolean=true) }}", None, None),
    ("{{ undefined_name|float }}", None, None),
];

/// The `str.format` cases that render.
///
/// Upstream: `tests.zig:107-110  test "str.format: ..."`.
const FORMAT_OK: &[(&str, &str)] = &[
    (
        "{{ '<a{}b>'.format('X') }}|{{ '{}{}'.format(1, 'z') }}|{{ '{1}{0}'.format('a','b') }}|{{ '{{}}{}'.format(none) }}|{{ 'x'.format() }}",
        "<aXb>|1z|ba|{}None|x",
    ),
    (
        "{{ '{}'.format(true) }}|{{ '{}'.format(1.5) }}|{{ '{0}{0}'.format('q') }}|{{ '{00}'.format('z') }}",
        "True|1.5|qq|z",
    ),
];

/// The `str.format` cases Python raises on or the engine refuses.
///
/// Upstream: `tests.zig:112-116`.
const FORMAT_FAILS: &[&str] = &[
    "{{ '{}{}'.format(1) }}",
    "{{ '{0}{}'.format(1,2) }}",
    "{{ '{'.format() }}",
    "{{ '}'.format() }}",
    "{{ '{+0}'.format(1) }}",
    "{{ '{-0}'.format(1) }}",
    "{{ '{0_0}'.format(1) }}",
    "{{ '{:>4}'.format(1) }}",
    "{{ '{a}'.format(a=1) }}",
    "{{ '{!r}'.format('s') }}",
];

/// What a probe expects: rendered text, or a raised message.
///
/// Upstream: `tests.zig:9  const Outcome`.
struct Outcome {
    text: Option<&'static str>,
    raised: Option<&'static str>,
}

/// Upstream: `tests.zig:20  fn expect`.
fn expect(source: &str, vars: &str, want: Outcome) {
    let parsed: Json = serde_json::from_str(vars).expect("the shared variables");
    let obj = parsed.as_object().expect("an object");
    let messages = obj.get("messages").cloned().unwrap_or(Json::Null);
    let tools = obj.get("tools").cloned().unwrap_or(Json::Null);
    let generation = obj
        .get("add_generation_prompt")
        .and_then(|g| g.as_bool())
        .unwrap_or(true);
    let mut diag = Diag::default();
    match engine::render_chat(
        source.as_bytes(),
        &messages,
        &tools,
        &parsed,
        generation,
        Some(&mut diag),
    ) {
        Ok(out) => {
            let out = String::from_utf8(out).expect("UTF-8");
            assert!(
                want.text.is_some(),
                "{source}\nrendered instead of failing: {out}"
            );
            assert_eq!(out, want.text.unwrap(), "{source}");
        }
        Err(_) => {
            assert!(want.text.is_none(), "{source}\nfailed: {}", diag.msg);
            if let Some(msg) = want.raised {
                assert!(diag.raised, "{source}");
                assert_eq!(diag.msg, msg, "{source}");
            }
        }
    }
}

/// Upstream: `tests.zig:107  test "str.format: positional fields and escapes
/// match Python, the fields it does not run are refused"`.
#[test]
fn str_format_probes() {
    for &(source, text) in FORMAT_OK {
        expect(
            source,
            SHARED,
            Outcome {
                text: Some(text),
                raised: None,
            },
        );
    }
    for &source in FORMAT_FAILS {
        expect(
            source,
            SHARED,
            Outcome {
                text: None,
                raised: None,
            },
        );
    }
}

/// Upstream: `tests.zig:119  test "feature probes match Python jinja2"`.
#[test]
fn feature_probes_match_python_jinja2() {
    for &(source, text, raised) in PROBES {
        expect(source, SHARED, Outcome { text, raised });
    }
}

/// Upstream: `tests.zig:123  test "engine bridge: NUL content, merged system
/// prompt and generation prompt"`.
#[test]
fn engine_bridge_nul_content_merged_system_prompt_and_generation_prompt() {
    expect(
        "{% for m in messages %}{{m.role}}:{{m.content}}{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}",
        "{\"messages\":[{\"role\":\"system\",\"content\":\"first\\n\\nsecond\"},{\"role\":\"user\",\"content\":\"a\\u0000b\"}]}",
        Outcome {
            text: Some("system:first\n\nseconduser:a\u{0}bassistant:"),
            raised: None,
        },
    );
}

/// Upstream: `tests.zig:129  test "engine context: thinking switches and
/// effort defaults"`.
#[test]
fn engine_context_thinking_switches_and_effort_defaults() {
    let source = "{{ 'on' if enable_thinking else 'off' }}:{{ reasoning_effort|default('unset') }}";
    expect(
        source,
        "{\"enable_thinking\":true,\"reasoning_effort\":\"medium\"}",
        Outcome {
            text: Some("on:medium"),
            raised: None,
        },
    );
    expect(
        source,
        "{\"enable_thinking\":false}",
        Outcome {
            text: Some("off:unset"),
            raised: None,
        },
    );
}

/// Upstream: `tests.zig:135  test "numeric members, undefined tools and
/// documents"`.
#[test]
fn numeric_members_undefined_tools_and_documents() {
    expect(
        "{{ messages.0.role }}|{{ tools }}|{{ documents }}|{{ tools is defined }}",
        "{\"messages\":[{\"role\":\"user\"}]}",
        Outcome {
            text: Some("user|None|None|True"),
            raised: None,
        },
    );
}

/// Upstream: `tests.zig:139  test "syntax and unknown filters fail at compile
/// time"`.
#[test]
fn syntax_and_unknown_filters_fail_at_compile_time() {
    for source in ["{{ x | nofilter }}", "{% if %}", "{% for x in y %}"] {
        expect(
            source,
            SHARED,
            Outcome {
                text: None,
                raised: None,
            },
        );
    }
}

/// Upstream: `tests.zig:148  fn expectRenderRejected`.
fn expect_render_rejected(source: &str) {
    let mut diag = Diag::default();
    let compiled = engine::compile(source.as_bytes(), Some(&mut diag)).expect("a compile");
    let context = Json::Object(serde_json::Map::new());
    assert!(
        engine::render(&compiled, &Json::Null, &Json::Null, &context, false, Some(&mut diag))
            .is_err(),
        "rendered instead of failing: {source}"
    );
}

/// Upstream: `tests.zig:154  test "fromjson reads a string's JSON into values
/// a template walks"`.
#[test]
fn fromjson_reads_a_strings_json_into_values_a_template_walks() {
    expect(
        "{% for k, x in '{\"city\": \"Paris\", \"days\": 3}' | fromjson | items %}{{ k }}={{ x }};{% endfor %}",
        "{}",
        Outcome {
            text: Some("city=Paris;days=3;"),
            raised: None,
        },
    );
}

/// Upstream: `tests.zig:158  test "dynamic keyword mappings feed dict
/// constructors and scoped macros"`.
#[test]
fn dynamic_keyword_mappings_feed_dict_constructors_and_scoped_macros() {
    for (source, vars, text) in [
        (
            "{{ dict({'a': 1}, b=2, **{'c': 3}) | tojson }}",
            "{}",
            "{\"a\": 1, \"b\": 2, \"c\": 3}",
        ),
        (
            "{{ dict({'a': 1}, **{'a': 2}) | tojson }}",
            "{}",
            "{\"a\": 2}",
        ),
        (
            "{{ dict(**{}) | tojson }}|{{ dict(a=1, **{},) | tojson }}",
            "{}",
            "{}|{\"a\": 1}",
        ),
        (
            "{{ dict(**options) | tojson }}",
            "{\"options\":{\"a\":1}}",
            "{\"a\": 1}",
        ),
        (
            "{% macro m(a, b=2, c=3) %}{{ a }}:{{ b }}:{{ c }}{% endmacro %}{% for options in [{'c': 9}, {}] %}{{ m(1, b=4, **options) }};{% endfor %}{{ m(**{'a': 5}) }}",
            "{}",
            "1:4:9;1:4:3;5:2:3",
        ),
        (
            "{{ [1, 3, 2] | sort(**{'reverse': true}) | join(',') }}",
            "{}",
            "3,2,1",
        ),
    ] {
        expect(
            source,
            vars,
            Outcome {
                text: Some(text),
                raised: None,
            },
        );
    }
}

/// Upstream: `tests.zig:167  test "dynamic keyword expansion rejects
/// non-mappings and non-string keys"`.
#[test]
fn dynamic_keyword_expansion_rejects_non_mappings_and_non_string_keys() {
    for source in [
        "{{ dict(**[1, 2]) }}",
        "{{ dict(**none) }}",
        "{{ dict(**'x') }}",
        "{{ dict(**1) }}",
        "{{ dict(**missing) }}",
        "{{ dict(**namespace(a=1)) }}",
        "{{ dict(**{1: 'x'}) }}",
        "{{ dict(**dict([(1, 'x')])) }}",
    ] {
        expect_render_rejected(source);
    }
}

/// Upstream: `tests.zig:180  test "dynamic keyword expansion rejects duplicate
/// and unknown keyword names"`.
#[test]
fn dynamic_keyword_expansion_rejects_duplicate_and_unknown_keyword_names() {
    for source in [
        "{{ dict(x=1, **{'x': 2}) }}",
        "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(a=1, **{'a': 2}) }}",
        "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, **{'a': 2}) }}",
        "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(**{'unknown': 2}) }}",
    ] {
        expect_render_rejected(source);
    }
    expect(
        "{{ dict(x=1, x=2) }}",
        "{}",
        Outcome {
            text: None,
            raised: None,
        },
    );
}

/// Upstream: `tests.zig:188  test "dynamic keyword mapping must be the final
/// call argument"`.
#[test]
fn dynamic_keyword_mapping_must_be_the_final_call_argument() {
    for source in [
        "{{ dict(**{}, a=1) }}",
        "{{ dict(**{}, {}) }}",
        "{{ dict(**{}, **{}) }}",
        "{{ dict(a=1, {}) }}",
        "{{ dict(*[]) }}",
    ] {
        expect(
            source,
            "{}",
            Outcome {
                text: None,
                raised: None,
            },
        );
    }
}

/// Upstream: `tests.zig:198  test "appending to a long string in a namespace
/// stays linear in memory"`, the rendered text half (the port has no scoped
/// fixed-buffer allocator to pin memory: ADR-050; concat_test covers the
/// namespace append property).
#[test]
fn appending_to_a_long_string_in_a_namespace_stays_linear_in_memory() {
    let filler = "x".repeat(1000);
    let messages: Vec<Json> = (0..600)
        .map(|_| serde_json::json!({"role": "user", "content": filler}))
        .collect();
    let context = serde_json::json!({"messages": messages});
    let source = "{% set ns = namespace(out='') %}{% for m in messages %}{% set ns.out = ns.out + m.content %}{% set ns.out = ns.out ~ '|' %}{% endfor %}{{ ns.out }}";
    let tilde = "{% set ns = namespace(out='') %}{% for m in messages %}{% set ns.out = ns.out ~ m.content ~ '|' %}{% endfor %}{{ ns.out }}";
    let mut diag = Diag::default();
    let out = engine::render_chat(
        source.as_bytes(),
        &context["messages"],
        &Json::Null,
        &context,
        false,
        Some(&mut diag),
    )
    .expect("a render");
    assert_eq!(out.len(), 600 * 1001);
    let prefix = format!("{}|{}|", "x".repeat(1000), "x".repeat(1000));
    assert!(out.starts_with(prefix.as_bytes()));
    let out2 = engine::render_chat(
        tilde.as_bytes(),
        &context["messages"],
        &Json::Null,
        &context,
        false,
        Some(&mut diag),
    )
    .expect("a render");
    assert_eq!(out, out2);
}
