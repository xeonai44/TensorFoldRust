//! Host mirrors of `zig/src/server/query_test.zig` (5 walks): the one match,
//! form decoding, malformed escapes, repeated names and pydantic booleans.
//! `query.rs` keeps its two port-added tests beside the parser.

use super::query::{Error, boolean, get};
use std::borrow::Cow;

/// Upstream: `query_test.zig:6` "the one match after the question mark".
#[test]
fn ocr_query_the_one_match_after_the_question_mark() {
    let path = "/ocr?det_arch=db_resnet50&resolve_blocks=true&flag&empty=";
    assert_eq!(
        get(path, "resolve_blocks").unwrap().as_deref(),
        Some(b"true".as_slice())
    );
    assert_eq!(
        get(path, "det_arch").unwrap().as_deref(),
        Some(b"db_resnet50".as_slice())
    );
    assert_eq!(get(path, "flag").unwrap().as_deref(), Some(b"".as_slice()));
    assert_eq!(get(path, "empty").unwrap().as_deref(), Some(b"".as_slice()));
    assert!(get(path, "missing").unwrap().is_none());
    assert!(get(path, "resolve").unwrap().is_none());
    assert!(get("/ocr", "format").unwrap().is_none());
    assert!(get("/ocr?", "format").unwrap().is_none());
    assert_eq!(
        get("/ocr/?&&format=doctr", "format").unwrap().as_deref(),
        Some(b"doctr".as_slice())
    );
}

/// Upstream: `query_test.zig:22` "plus and percent escapes decode in names and values".
#[test]
fn ocr_query_plus_and_percent_escapes_decode_in_names_and_values() {
    let path = "/ocr?a+b=c+d&path=x%2Fy%2fz&n%61me=%41%20B&raw=plain";
    assert_eq!(
        get(path, "a b").unwrap().as_deref(),
        Some(b"c d".as_slice())
    );
    assert_eq!(
        get(path, "path").unwrap().as_deref(),
        Some(b"x/y/z".as_slice())
    );
    assert_eq!(
        get(path, "name").unwrap().as_deref(),
        Some(b"A B".as_slice())
    );
    let raw = get(path, "raw").unwrap().unwrap();
    assert!(matches!(raw, Cow::Borrowed(_)));
    assert_eq!(raw.as_ref(), b"plain");
    let offset = raw.as_ptr() as usize - path.as_ptr() as usize;
    assert_eq!(offset, path.len() - "plain".len());
}

/// Upstream: `query_test.zig:34` "a malformed escape in the matched value is malformed".
#[test]
fn ocr_query_a_malformed_escape_in_the_matched_value_is_malformed() {
    assert_eq!(get("/ocr?x=%G1", "x").err(), Some(Error::Malformed));
    assert_eq!(get("/ocr?x=ab%4", "x").err(), Some(Error::Malformed));
    assert_eq!(get("/ocr?x=%", "x").err(), Some(Error::Malformed));
    assert_eq!(
        get("/ocr?y=%G1&x=1", "x").unwrap().as_deref(),
        Some(b"1".as_slice())
    );
    assert!(get("/ocr?x%G1=1", "x").unwrap().is_none());
}

/// Upstream: `query_test.zig:45` "a name sent twice is refused, whatever the values or their spelling".
#[test]
fn ocr_query_a_name_sent_twice_is_refused_whatever_the_values_or_their_spelling() {
    let cases = [
        (
            "/ocr?resolve_lines=true&resolve_lines=false",
            "resolve_lines",
        ),
        ("/ocr?x=1&y=2&x=1", "x"),
        ("/ocr?x&x=", "x"),
        ("/ocr?x=1&%78=1", "x"),
        ("/ocr?x=%G1&x=1", "x"),
    ];
    for (path, name) in cases {
        assert_eq!(get(path, name).err(), Some(Error::Repeated), "{path}");
    }
    assert_eq!(
        get("/ocr?x=1&y=2&x=1", "y").unwrap().as_deref(),
        Some(b"2".as_slice())
    );
}

/// Upstream: `query_test.zig:60` "pydantic boolean words".
#[test]
fn ocr_query_pydantic_boolean_words() {
    let yes = [
        "true", "TRUE", "True", "t", "T", "1", "yes", "YeS", "y", "on", "ON",
    ];
    let no = [
        "false", "False", "f", "F", "0", "no", "NO", "n", "off", "Off",
    ];
    let neither = ["", "2", "tru", "truee", " true", "maybe", "none", "null"];
    for word in yes {
        assert_eq!(boolean(word.as_bytes()), Some(true), "{word}");
    }
    for word in no {
        assert_eq!(boolean(word.as_bytes()), Some(false), "{word}");
    }
    for word in neither {
        assert_eq!(boolean(word.as_bytes()), None, "{word}");
    }
}
