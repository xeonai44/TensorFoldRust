//! Lazy dual raw + JSON-escaped suffix copy proposals.
//!
//! Port of `zig/src/core/lanes/json_copy_test.zig` (210 lines).

use core::ffi::c_void;

use tensorfold_lanes::json_copy::{JsonCopy, json_escape};
use tensorfold_lanes::proposer::{CodecError, Params, SuffixLookup, TextCodec};

/// Deterministic BPE-like test codec where JSON escapes (`\n`, `\"`)
/// tokenize into distinct ids from raw bytes (json_copy_test.zig:9).
#[derive(Default)]
struct SplitCodec {
    encode_calls: usize,
}

impl SplitCodec {
    fn codec(&mut self) -> TextCodec {
        TextCodec {
            ctx: self as *mut SplitCodec as *mut c_void,
            decode: Self::decode_fn,
            encode: Self::encode_fn,
            piece: None,
        }
    }

    fn encode_raw(text: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i: usize = 0;
        while i < text.len() {
            if i + 1 < text.len() && text[i] == b'\\' && text[i + 1] == b'n' {
                out.push(500);
                i += 2;
            } else if i + 1 < text.len() && text[i] == b'\\' && text[i + 1] == b'"' {
                out.push(501);
                i += 2;
            } else if i + 1 < text.len() && text[i] == b'\\' && text[i + 1] == b'\\' {
                out.push(502);
                i += 2;
            } else if i + 2 < text.len() && &text[i..i + 3] == b"\nfn" {
                out.push(600);
                i += 3;
            } else {
                out.push(u32::from(text[i]));
                i += 1;
            }
        }
        out
    }

    fn encode_fn(ctx: *mut c_void, text: &[u8]) -> Result<Vec<u32>, CodecError> {
        // SAFETY: the codec's ctx is the live SplitCodec the test holds.
        let c = unsafe { &mut *(ctx as *mut SplitCodec) };
        c.encode_calls += 1;
        Ok(Self::encode_raw(text))
    }

    fn decode_fn(_: *mut c_void, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
        let mut out = Vec::new();
        for id in ids {
            match id {
                500 => out.extend_from_slice(b"\\n"),
                501 => out.extend_from_slice(b"\\\""),
                502 => out.extend_from_slice(b"\\\\"),
                600 => out.extend_from_slice(b"\nfn"),
                _ => out.push(*id as u8),
            }
        }
        Ok(out)
    }
}

/// Upstream: `json_copy_test.zig:63  test "jsonEscape escapes quotes,
/// backslashes, newlines, carriage returns and tabs"`.
#[test]
fn json_escape_escapes_everything_it_names() {
    let got = json_escape(b"a=\"b\\c\"\r\n\td");
    assert_eq!(got, b"a=\\\"b\\\\c\\\"\\r\\n\\td");
}

/// Upstream: `json_copy_test.zig:70  test "json shadow copy recovers tokens
/// across BPE JSON-escape boundary splits"`.
#[test]
fn json_shadow_copy_recovers_tokens_across_bpe_json_escape_boundary_splits() {
    let prompt_text = b"const msg = \"hi\";\nfn work() { return 1; }\n";
    let prompt_ids = SplitCodec::encode_raw(prompt_text);
    let reply_prefix = SplitCodec::encode_raw(b"{\"code\":\"const msg = \\\"hi\\\";\\nfn ");
    let expected = SplitCodec::encode_raw(b"work() {");
    let history: Vec<u32> = prompt_ids.iter().chain(&reply_prefix).copied().collect();

    let mut raw_only = SuffixLookup::new(Params {
        ngram: 3,
        min_match: 6,
        ..Params::default()
    })
    .unwrap();
    assert_eq!(raw_only.propose(&history, 8).unwrap().len(), 0);

    let mut sc = SplitCodec::default();
    let mut dual = SuffixLookup::new(Params {
        ngram: 3,
        min_match: 6,
        codec: Some(sc.codec()),
        prompt_len: prompt_ids.len(),
        ..Params::default()
    })
    .unwrap();
    let got = dual.propose(&history, 8).unwrap().to_vec();
    assert_eq!(got, expected);
    assert!(dual.json.built);
    assert_eq!(sc.encode_calls, 1);
    assert!(dual.last_end <= prompt_ids.len());
}

/// Upstream: `json_copy_test.zig:96  test "lazy json trigger never builds
/// shadow index on plain prose or code without JSON escapes"`.
#[test]
fn lazy_json_trigger_never_builds_on_plain_prose() {
    let prompt_text = b"const x = \"abc\";\nfn alpha() { return 42; }\n";
    let prompt_ids = SplitCodec::encode_raw(prompt_text);
    let reply_ids =
        SplitCodec::encode_raw(b"Here is a plain summary without escaped quotes or newlines.\n");
    let history: Vec<u32> = prompt_ids.iter().chain(&reply_ids).copied().collect();

    let mut sc = SplitCodec::default();
    let mut dual = SuffixLookup::new(Params {
        ngram: 3,
        min_match: 6,
        codec: Some(sc.codec()),
        prompt_len: prompt_ids.len(),
        ..Params::default()
    })
    .unwrap();
    let _ = dual.propose(&history, 8);
    assert!(!dual.json.built);
    assert_eq!(sc.encode_calls, 0);
}

/// Upstream: `json_copy_test.zig:114  test "split backslash across adjacent
/// tokens and speculative tail triggers json cue"`.
#[test]
fn split_backslash_across_tokens_and_speculative_tail_triggers_the_cue() {
    let prompt_text = b"line1\nfn work_tail_content\n";
    let prompt_ids = SplitCodec::encode_raw(prompt_text);
    let reply_start: Vec<u32> = "{\"s\":\"line1\\".bytes().map(u32::from).collect();
    let history: Vec<u32> = prompt_ids.iter().chain(&reply_start).copied().collect();

    let mut sc = SplitCodec::default();
    let mut dual = SuffixLookup::new(Params {
        ngram: 3,
        min_match: 4,
        codec: Some(sc.codec()),
        prompt_len: prompt_ids.len(),
        ..Params::default()
    })
    .unwrap();
    let _ = dual.propose(&history, 4);
    assert!(!dual.json.built);
    let tail: Vec<u32> = "nfn work".bytes().map(u32::from).collect();
    let got = dual.propose_after(&history, &tail, 5).unwrap().to_vec();
    assert!(dual.json.built);
    assert_eq!(got, "_tail".bytes().map(u32::from).collect::<Vec<u32>>());
}

/// Upstream: `json_copy_test.zig:134  test "json shadow silence tracker is
/// independent of raw silence and recovers after silence_rounds"`.
#[test]
fn json_shadow_silence_is_independent_of_raw_silence_and_recovers() {
    let prompt_text = b"const k = \"v\";\nfn keep() {}\n";
    let prompt_ids = SplitCodec::encode_raw(prompt_text);
    let reply_ids = SplitCodec::encode_raw(b"{\"x\":\"const k = \\\"v\\\";\\nfn ");
    let history: Vec<u32> = prompt_ids.iter().chain(&reply_ids).copied().collect();

    let mut sc = SplitCodec::default();
    let mut dual = SuffixLookup::new(Params {
        ngram: 3,
        min_match: 6,
        silence_rounds: 2,
        window: 2,
        codec: Some(sc.codec()),
        prompt_len: prompt_ids.len(),
        ..Params::default()
    })
    .unwrap();
    dual.observe(4, 0);
    dual.observe(4, 0);
    assert_eq!(dual.silent_for(), 2);
    let got = dual.propose(&history, 4).unwrap().to_vec();
    assert_eq!(got, "keep".bytes().map(u32::from).collect::<Vec<u32>>());
    dual.observe(4, 0);
    dual.observe(4, 0);
    assert_eq!(dual.propose(&history, 4).unwrap().len(), 0);
    assert_eq!(dual.propose(&history, 4).unwrap().len(), 0);
    assert_eq!(
        dual.propose(&history, 4).unwrap().to_vec(),
        "keep".bytes().map(u32::from).collect::<Vec<u32>>()
    );
}

/// The ASCII piece table (json_copy_test.zig:159).
const ASCII_TABLE: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = i as u8;
        i += 1;
    }
    t
};

/// Upstream: `json_copy_test.zig:165  test "piece fast-path scans plain prose
/// with zero decode calls and still triggers on escapes"`.
#[test]
fn piece_fast_path_scans_prose_with_zero_decode_calls() {
    struct PieceCodec {
        decode_calls: usize,
    }
    impl PieceCodec {
        fn codec(&mut self) -> TextCodec {
            TextCodec {
                ctx: self as *mut PieceCodec as *mut c_void,
                decode: Self::dec,
                encode: Self::enc,
                piece: Some(Self::piece_fn),
            }
        }
        fn piece_fn(_: *mut c_void, id: u32) -> Option<&'static [u8]> {
            match id {
                500 => Some(b"\\n"),
                501 => Some(b"\\\""),
                _ => {
                    if id < 128 {
                        Some(&ASCII_TABLE[id as usize..id as usize + 1])
                    } else {
                        None
                    }
                }
            }
        }
        fn dec(ctx: *mut c_void, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
            // SAFETY: the codec's ctx is the live PieceCodec the test holds.
            let c = unsafe { &mut *(ctx as *mut PieceCodec) };
            c.decode_calls += 1;
            SplitCodec::decode_fn(ctx, ids)
        }
        fn enc(_: *mut c_void, text: &[u8]) -> Result<Vec<u32>, CodecError> {
            Ok(SplitCodec::encode_raw(text))
        }
    }
    let prompt_ids = SplitCodec::encode_raw(b"const a = \"x\";\nfn run() {}\n");
    let prose_ids = SplitCodec::encode_raw(b"Plain prose with zero escapes.\n");
    let h_prose: Vec<u32> = prompt_ids.iter().chain(&prose_ids).copied().collect();
    let mut pc = PieceCodec { decode_calls: 0 };
    let mut dual = SuffixLookup::new(Params {
        ngram: 3,
        min_match: 6,
        codec: Some(pc.codec()),
        prompt_len: prompt_ids.len(),
        ..Params::default()
    })
    .unwrap();
    let _ = dual.propose(&h_prose, 8);
    assert!(!dual.json.built);
    assert_eq!(pc.decode_calls, 0);
    let json_ids = SplitCodec::encode_raw(b"{\"s\":\"const a = \\\"x\\\";\\nfn ");
    let h_json: Vec<u32> = h_prose.iter().chain(&json_ids).copied().collect();
    let got = dual.propose(&h_json, 4).unwrap().to_vec();
    assert!(dual.json.built);
    assert_eq!(pc.decode_calls, 1);
    assert_eq!(got, "run(".bytes().map(u32::from).collect::<Vec<u32>>());
}

/// The public type is reachable as the proposer's field.
#[test]
fn the_shadow_index_is_the_proposers_field() {
    let s = SuffixLookup::new(Params::default()).unwrap();
    let _: &JsonCopy = &s.json;
}
