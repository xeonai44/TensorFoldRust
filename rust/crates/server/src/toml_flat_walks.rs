//! Mirrored host walks of `zig/src/server/toml_flat_test.zig` (175 lines,
//! 6 walks): what the flat TOML reader accepts, how it decodes it, and each
//! refusal with its line.
//!
//! Adaptation: upstream passes an arena allocator and receives an error with
//! the problem out-parameter; the port's `parse` returns `Result<Vec<Entry>,
//! Problem>` with owned values, so the helpers below compare the same bytes,
//! scalar variants and 1-based line numbers.

use crate::toml_flat::{Entry, Scalar, Value, parse};

/// Upstream: `toml_flat_test.zig:6  fn read`.
fn read(text: &[u8]) -> Vec<Entry> {
    parse(text)
        .unwrap_or_else(|problem| panic!("refused at line {}: {}", problem.line, problem.message))
}

/// Upstream: `toml_flat_test.zig:15  fn refused`: `text` is refused on
/// `line` with a message that holds `needle`.
fn refused(text: &[u8], line: u32, needle: &str) {
    let problem = match parse(text) {
        Err(problem) => problem,
        Ok(entries) => panic!(
            "expected a refusal, got {} entries for {:?}",
            entries.len(),
            String::from_utf8_lossy(text)
        ),
    };
    assert_eq!(
        problem.line,
        line,
        "text: {:?}",
        String::from_utf8_lossy(text)
    );
    assert!(
        problem.message.contains(needle),
        "text: {:?}\nline {line}: {}",
        String::from_utf8_lossy(text),
        problem.message
    );
}

fn scalar(entry: &Entry) -> &Scalar {
    match &entry.value {
        Value::Scalar(s) => s,
        Value::Array(_) => panic!("expected a scalar"),
    }
}

fn string_of(entry: &Entry) -> &[u8] {
    match scalar(entry) {
        Scalar::String(s) => s,
        other => panic!("expected a string, got {other:?}"),
    }
}

fn array_of(entry: &Entry) -> &[Vec<u8>] {
    match &entry.value {
        Value::Array(a) => a,
        other => panic!("expected an array, got {other:?}"),
    }
}

/// Mirrors `toml_flat_test.zig:23  test "flat TOML: scalars, comments and line ends decode in file order"`.
#[test]
fn flat_toml_scalars_comments_and_line_ends_decode_in_file_order() {
    let entries = read(
        b"# a launch\n\
          model = \"org/Model\"   # trailing comment\n\
          \n\
          port=8080\n\
          \x20 temperature   =   0.6\n\
          thinking = false\n\
          dashboard = true\n\
          path = 'C:\\raw\\n'\n\
          \"quoted key\" = \"a # not a comment\"\n\
          'lit-key' = \"\"\n",
    );
    assert_eq!(entries.len(), 8);
    assert_eq!(entries[0].key, b"model");
    assert_eq!(entries[0].line, 2);
    assert_eq!(string_of(&entries[0]), b"org/Model");
    match scalar(&entries[1]) {
        Scalar::Integer(v) => assert_eq!(v, b"8080"),
        other => panic!("expected integer, got {other:?}"),
    }
    assert_eq!(entries[1].line, 4);
    match scalar(&entries[2]) {
        Scalar::Float(v) => assert_eq!(v, b"0.6"),
        other => panic!("expected float, got {other:?}"),
    }
    assert_eq!(scalar(&entries[3]), &Scalar::Boolean(false));
    assert_eq!(scalar(&entries[4]), &Scalar::Boolean(true));
    assert_eq!(string_of(&entries[5]), b"C:\\raw\\n");
    assert_eq!(entries[6].key, b"quoted key");
    assert_eq!(string_of(&entries[6]), b"a # not a comment");
    assert_eq!(entries[7].key, b"lit-key");
    assert_eq!(string_of(&entries[7]), b"");
    assert_eq!(read(b"").len(), 0);
    assert_eq!(read(b"  # only a comment").len(), 0);
    let crlf = read(b"a = 1\r\nb = [\r\n  \"2\",\r\n]\r\n# end\r\n");
    assert_eq!(crlf.len(), 2);
    assert_eq!(crlf[1].line, 2);
    assert_eq!(array_of(&crlf[1])[0], b"2");
}

/// Mirrors `toml_flat_test.zig:61  test "flat TOML: every escape of a basic string decodes"`.
#[test]
fn flat_toml_every_escape_of_a_basic_string_decodes() {
    let entries = read(b"s = \"\\b\\t\\n\\f\\r\\\"\\\\ \\u00e9 \\U0001F600 tab\traw \xc3\xa9\"\n");
    assert_eq!(
        string_of(&entries[0]),
        b"\x08\t\n\x0c\r\"\\ \xc3\xa9 \xf0\x9f\x98\x80 tab\traw \xc3\xa9"
    );
}

/// Mirrors `toml_flat_test.zig:69  test "flat TOML: numbers keep their text without underscores or an integer's plus"`.
#[test]
fn flat_toml_numbers_keep_their_text_without_underscores_or_an_integers_plus() {
    struct Case {
        text: &'static str,
        want: &'static str,
        float: bool,
    }
    for case in [
        Case {
            text: "0",
            want: "0",
            float: false,
        },
        Case {
            text: "-0",
            want: "-0",
            float: false,
        },
        Case {
            text: "1_000",
            want: "1000",
            float: false,
        },
        Case {
            text: "+7",
            want: "7",
            float: false,
        },
        Case {
            text: "-17",
            want: "-17",
            float: false,
        },
        Case {
            text: "-0.5",
            want: "-0.5",
            float: true,
        },
        Case {
            text: "+1.0",
            want: "+1.0",
            float: true,
        },
        Case {
            text: "6.02e+23",
            want: "6.02e+23",
            float: true,
        },
        Case {
            text: "1e3",
            want: "1e3",
            float: true,
        },
        Case {
            text: "1E-03",
            want: "1E-03",
            float: true,
        },
        Case {
            text: "9_224.617_445e1_0",
            want: "9224.617445e10",
            float: true,
        },
        Case {
            text: "inf",
            want: "inf",
            float: true,
        },
        Case {
            text: "-nan",
            want: "-nan",
            float: true,
        },
    ] {
        let text = format!("n = {}\n", case.text);
        let entries = read(text.as_bytes());
        let got = scalar(&entries[0]);
        if case.float {
            match got {
                Scalar::Float(v) => assert_eq!(v, case.want.as_bytes(), "{}", case.text),
                other => panic!("expected float for {}: {other:?}", case.text),
            }
        } else {
            match got {
                Scalar::Integer(v) => assert_eq!(v, case.want.as_bytes(), "{}", case.text),
                other => panic!("expected integer for {}: {other:?}", case.text),
            }
        }
    }
}

/// Mirrors `toml_flat_test.zig:95  test "flat TOML: arrays take strings on one line or several, with comments and a trailing comma"`.
#[test]
fn flat_toml_arrays_take_strings_on_one_line_or_several_with_comments_and_a_trailing_comma() {
    let entries = read(
        b"empty = []\n\
          one = [\"a\", 'b', \"c, d]\"]\n\
          many = [ # the aliases\n\
          \x20 \"x\",\n\
          \n\
          \x20 \"y\", # second\n\
          ]\n\
          after = 1\n",
    );
    assert_eq!(array_of(&entries[0]).len(), 0);
    let one = array_of(&entries[1]);
    assert_eq!(one.len(), 3);
    assert_eq!(one[0], b"a");
    assert_eq!(one[1], b"b");
    assert_eq!(one[2], b"c, d]");
    assert_eq!(array_of(&entries[2]).len(), 2);
    assert_eq!(array_of(&entries[2])[1], b"y");
    assert_eq!(entries[2].line, 3);
    assert_eq!(entries[3].line, 8);
}

/// Mirrors `toml_flat_test.zig:121  test "flat TOML: what the subset leaves out is refused by line and by name"`.
#[test]
fn flat_toml_what_the_subset_leaves_out_is_refused_by_line_and_by_name() {
    refused(b"a = 1\n[server]\nb = 2\n", 2, "tables are not read");
    refused(b"[[servers]]\n", 1, "tables are not read");
    refused(b"a.b = 1\n", 1, "dotted keys");
    refused(b"\"a\" . b = 1\n", 1, "dotted keys");
    refused(b"a = { b = 1 }\n", 1, "inline tables");
    refused(b"a = [[1], [2]]\n", 1, "nested arrays");
    refused(
        b"a = [\n  { b = 1 },\n]\n",
        2,
        "nested arrays and inline tables",
    );
    refused(b"a = \"\"\"\nx\n\"\"\"\n", 1, "multi-line strings");
    refused(b"a = '''x'''\n", 1, "multi-line strings");
    for token in [
        "0x10",
        "0o7",
        "0b1",
        "1979-05-27",
        "07:32:00",
        "1979-05-27T07:32:00Z",
        "01",
        "-01",
        "1__0",
        "1.",
        ".5",
        "1_",
        "_1",
        "1e",
        "1.5e",
        "1.e5",
        "1.2.3",
        "+",
        "Inf",
        "NaN",
        "True",
        "yes",
        "bare",
    ] {
        let text = format!("ok = 1\nn = {token}\n");
        refused(
            text.as_bytes(),
            2,
            "not a string, a decimal number, true or false",
        );
    }
}

/// Mirrors `toml_flat_test.zig:138  test "flat TOML: malformed text is refused by line"`.
#[test]
fn flat_toml_malformed_text_is_refused_by_line() {
    refused(b"a = 1\nb = 2\na = 3\n", 3, "key defined twice");
    for spelling in ["\"a\"", "'a'", "\"\\u0061\""] {
        let text = format!("a = 1\n{spelling} = 2\n");
        refused(text.as_bytes(), 2, "key defined twice");
    }
    refused(b"a = \"open\nb = 1\n", 1, "unterminated string");
    refused(b"a = 'open", 1, "unterminated string");
    refused(b"a = [\"1\", \"2\"\nb = 3\n", 2, "expected ',' or ']'");
    refused(b"a = [\"1\",\n  \"2\",\n", 3, "unterminated array");
    refused(b"a = [\"1\" \"2\"]\n", 1, "expected ',' or ']'");
    for list in ["[,]", "[1]", "[\"a\", 2.5]", "[true]", "[\"a\",\n\n  bare]"] {
        let text = format!("a = {list}\n");
        let line = if list.contains('\n') { 3 } else { 1 };
        refused(text.as_bytes(), line, "an array holds strings only");
    }
    refused(b"a = 1 2\n", 1, "unexpected text after the value");
    refused(b"a = \"x\" y\n", 1, "unexpected text after the value");
    refused(b"\n\na 1\n", 3, "expected '='");
    refused(b"a\n", 1, "expected '='");
    refused(b"a =\n", 1, "expected a value");
    refused(b"a = # nothing\n", 1, "expected a value");
    refused(b"= 1\n", 1, "expected a key");
    refused(b"a b = 1\n", 1, "expected '='");
    refused(b"a = \"\\q\"\n", 1, "unknown escape");
    refused(b"a = \"\\uD800\"\n", 1, "Unicode scalar value");
    refused(b"a = \"\\u12\"\n", 1, "Unicode scalar value");
    refused(b"a = \"\\u+123\"\n", 1, "Unicode scalar value");
    refused(b"a = \"\\U00110000\"\n", 1, "Unicode scalar value");
    refused(b"a = \"\\u00e", 1, "unterminated string");
    refused(b"a = \"bell\x07\"\n", 1, "control character in a string");
    refused(b"a = 'del\x7f'\n", 1, "control character in a string");
    refused(b"a = 1 # bell\x07\n", 1, "control character in a comment");
    refused(b"a = 1\r# x\n", 1, "carriage return without a line feed");
    refused(b"a = 1\n# x\ry\n", 2, "control character in a comment");
    refused(
        b"a = \x00\n",
        1,
        "not a string, a decimal number, true or false",
    );
    refused(b"\xef\xbb\xbfa = 1\n", 1, "byte order mark");
    refused(b"a = 1\nb = 2\nc = \"\xff\"\n", 3, "invalid UTF-8");
    refused(b"a = \"\xc3\"", 1, "invalid UTF-8");
}
