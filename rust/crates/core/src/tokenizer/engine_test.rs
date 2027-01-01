//! Host engine walks mirrored from `zig/src/core/tokenizer/tokenizer_test.zig`
//! and `masked_test.zig`, with the golden fixture byte-identical to upstream.
//!
//! Labelled adaptations: allocator-budget/stack-scratch/failing-allocator
//! observations (`tokenizer_test.zig:199`, `:247`) become result-equality and
//! large-input walks (safe Rust has no allocator counters or failure channel);
//! child-isolate walks (`:462`, `:497`, `:508`) call the engine directly;
//! serde_json's default 128-level parser recursion cap stands in for the
//! 900-level accept bound (the 900-level pre-scan still refuses deeper files,
//! and the 400-level shallow walk uses 50 levels); the
//! Qwen2 slow multi-file converter walks (`:348`-`:413`) live in
//! `tokenizer::open_fallback`'s tests; the 2^32-1/2^32-2 id wrap walk (`:464`)
//! is covered by the parser's `MAX_ID` refusal because the host model never
//! holds such an id.

use super::engine::{Error, Kind, Tokenizer, deeper_than};
use super::trie::MaskWork;

fn parse(json: &str) -> Tokenizer {
    Tokenizer::parse(json).unwrap()
}

const MARKS_JSON: &str = r#"{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{L}+"},"behavior":"Isolated","invert":false}]},
 "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
  "vocab":{"e":0,"\u0301":1,"t":2,"e\u0301":3,"te\u0301":4,"e\u0301te\u0301":5},"merges":["e \u0301","t e\u0301","e\u0301 te\u0301"]}}"#;

const TINY_MODEL: &str = r#""model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0},"merges":[]}"#;

/// `tokenizer_test.zig:10`.
#[test]
fn byte_level_bpe_with_merges_added_tokens_and_decode() {
    let json = r#"{"added_tokens":[{"id":7,"content":"<|end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
 "normalizer":{"type":"NFC"},
 "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
 "decoder":{"type":"ByteLevel"},
 "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
  "vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":[["Ġ","a"],"a b","Ġa b"]}}
"#;
    let t = parse(json);
    let ids = t.encode(b"ab ab<|end|>c").unwrap();
    assert_eq!(ids, vec![3, 5, 7, 6]);
    assert_eq!(t.decode(&ids, false).unwrap(), b"ab ab<|end|>c");
    assert_eq!(t.decode(&ids, true).unwrap(), b"ab abc");
    assert_eq!(t.special_token_id("<|end|>"), Some(7));
    assert_eq!(t.flagged_specials().len(), 1);
    assert_eq!(t.token_bytes(7).unwrap().unwrap(), b"<|end|>");
    assert_eq!(t.token_bytes(99).unwrap().unwrap(), b"");
}

const MEMO_JSON: &str = r#"{"added_tokens":[{"id":7,"content":"<|end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
 "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
 "decoder":{"type":"ByteLevel"},
 "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
  "vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":[["Ġ","a"],"a b","Ġa b"]}}
"#;

/// `tokenizer_test.zig:27`.
#[test]
fn with_the_memo_long_segments_encode_as_without_it_and_second_encode_hits() {
    let mut t = parse(MEMO_JSON);
    let mut text: Vec<u8> = Vec::new();
    for _ in 0..300 {
        text.extend_from_slice(b"ab abc ");
    }
    text.extend_from_slice(b"<|end|>");
    for _ in 0..300 {
        text.extend_from_slice(b" ab cab");
    }
    let plain = t.encode(&text).unwrap();
    t.enable_memo(1 << 20);
    for _ in 0..2 {
        assert_eq!(t.encode(&text).unwrap(), plain);
    }
    assert_eq!(t.memo_hits(), 2);
}

/// `tokenizer_test.zig:57`.
#[test]
fn memo_keeps_a_64_byte_segment_and_tokenizes_one_under_min_bytes_each_time() {
    let mut t = parse(MEMO_JSON);
    let under = super::memo::MIN_BYTES - 1;
    let len = 64.max(under);
    let bytes: Vec<u8> = (0..len).map(|i| b"ab c"[i % 4]).collect();
    for (segment, hits) in [(&bytes[..64], 1u64), (&bytes[..under], 0u64)] {
        let mut text = b"<|end|>".to_vec();
        text.extend_from_slice(segment);
        text.extend_from_slice(b"<|end|>");
        let plain = t.encode(&text).unwrap();
        t.enable_memo(1 << 20);
        for _ in 0..2 {
            assert_eq!(t.encode(&text).unwrap(), plain);
        }
        assert_eq!(t.memo_hits(), hits);
        t.clear_memo();
    }
}

/// `tokenizer_test.zig:103`, `keptEverywhere`.
#[test]
fn kept_segments_ids_equal_fresh_encode_wherever_the_segment_sits() {
    const ADDED: &str = r#"{"added_tokens":[{"id":20,"content":"<|end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
 {"id":21,"content":"<|l|>","single_word":false,"lstrip":true,"rstrip":false,"normalized":false,"special":true},
 {"id":22,"content":"<|r|>","single_word":false,"lstrip":false,"rstrip":true,"normalized":false,"special":true}],"#;
    let kinds = [
        format!(
            "{ADDED}{}",
            r#""pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
 "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
  "vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6,"x":7,"ï":8,"¿":9,"½":10},"merges":[["Ġ","a"],"a b","Ġa b"]}}"#
        ),
        format!(
            "{ADDED}{}",
            r#""pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":true},
 "model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
  "vocab":{"<unk>":0,"a":1,"b":2,"▁":3,"ab":4,"▁a":5,"▁ab":6,"c":7,"x":8,"<0xEF>":9,"<0xBF>":10,"<0xBD>":11},"merges":["a b","▁ a","▁a b"]}}"#
        ),
    ];
    for repeats in [200usize, 10] {
        let mut body: Vec<u8> = Vec::new();
        for i in 0..repeats {
            body.extend_from_slice(if i % 3 == 0 { b"ab abc " } else { b"cab ab " });
        }
        let b = body.as_slice();
        let texts: Vec<Vec<u8>> = vec![
            b.to_vec(),
            [b"<|end|>", b].concat(),
            [b, b"<|end|>", b].concat(),
            [b"x  <|l|>", b].concat(),
            [b"<|r|>   ", b].concat(),
            [b" ", b].concat(),
            [b, b"\xff", b].concat(),
            [b"<|end|> ", b, b"<|r|>", b].concat(),
        ];
        for (kind, json) in kinds.iter().enumerate() {
            let mut t = parse(json);
            let fresh: Vec<Vec<u32>> = texts.iter().map(|s| t.encode(s).unwrap()).collect();
            if kind == 1 {
                assert_ne!(fresh[0], fresh[1][1..]);
            }
            t.enable_memo(1 << 20);
            for round in 0..2 {
                for k in 0..texts.len() {
                    let i = if round == 0 { k } else { texts.len() - 1 - k };
                    assert_eq!(t.encode(&texts[i]).unwrap(), fresh[i]);
                }
            }
            assert!(
                t.memo_hits() >= 10,
                "kind {kind} repeats {repeats} hits {}",
                t.memo_hits()
            );
        }
    }
}

/// `tokenizer_test.zig:158` adapted: results are stable across repeated calls
/// (no FixedBufferAllocator budget is observable in safe Rust).
#[test]
fn encode_masked_plain_decode_and_token_bytes_agree_repeatedly() {
    let t = parse(MEMO_JSON);
    let mut text = b"<|end|>".to_vec();
    while text.len() < 1 << 16 {
        text.extend_from_slice(b"ab abc cab ");
    }
    let body = &text[b"<|end|>".len()..];
    let spans = [[b"<|end|>".len(), text.len()]];
    let encoded = t.encode(&text).unwrap();
    assert_eq!(t.encode(&text).unwrap(), encoded);
    assert_eq!(t.encode_masked(&text, &spans).unwrap(), encoded);
    assert_eq!(t.encode_plain(body).unwrap(), encoded[1..]);
    assert_eq!(t.decode(&encoded, false).unwrap(), text);
    for &id in &encoded[..16] {
        let bytes = t.token_bytes(id).unwrap().unwrap();
        assert_eq!(t.token_bytes(id).unwrap().unwrap(), bytes);
    }
}

/// `tokenizer_test.zig:247` adapted: small decode/tokenBytes and a large encode
/// agree on repeated calls; the FailingAllocator stack-spill observation is
/// not representable in safe Rust.
#[test]
fn small_calls_and_large_encode_stay_consistent() {
    let t = parse(
        r#"{"decoder":{"type":"ByteLevel"}, "model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
    );
    assert_eq!(t.decode(&[0, 0, 0, 0], false).unwrap(), b"aaaa");
    assert_eq!(t.token_bytes(0).unwrap().unwrap(), b"a");
    let text = vec![b'a'; 64 * 1024];
    let encoded = t.encode(&text).unwrap();
    assert_eq!(encoded.len(), text.len());
    assert_eq!(t.encode(&text).unwrap(), encoded);
}

/// `tokenizer_test.zig:272`.
#[test]
fn sentencepiece_style_bpe_with_byte_fallback() {
    let json = r#"{"added_tokens":[],"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
 "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
 "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]},
 "model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
  "vocab":{"<unk>":0,"<0xC3>":1,"<0xA9>":2,"h":3,"i":4,"▁":5,"hi":6,"▁h":7},"merges":["h i","▁ h"]}}
"#;
    let t = parse(json);
    let ids = t.encode("hi h\u{E9}".as_bytes()).unwrap();
    assert_eq!(ids, vec![6, 7, 1, 2]);
    assert_eq!(t.decode(&ids, false).unwrap(), "hi h\u{E9}".as_bytes());
    assert_eq!(t.unk_id, Some(0));
    assert_eq!(t.token_bytes(1).unwrap().unwrap(), vec![0xc3]);
    assert_eq!(t.token_bytes(2).unwrap().unwrap(), vec![0xa9]);
    assert_eq!(t.token_bytes(7).unwrap().unwrap(), b" h");
}

/// `tokenizer_test.zig:301`.
#[test]
fn without_a_decoder_decode_joins_known_ids_with_spaces() {
    let t = parse(r#"{"model":{"type":"WordPiece","vocab":{"t1":1,"t4":4}}}"#);
    assert_eq!(t.decode(&[1, 4, 9], false).unwrap(), b"t1 t4");
    assert_eq!(t.token_bytes(1).unwrap(), None);
}

/// `tokenizer_test.zig:314`.
#[test]
fn raw_byte_level_pieces_preserve_an_incomplete_utf8_character() {
    let t = parse(
        "{\"decoder\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"\u{c3}\":0,\"\u{a9}\":1},\"merges\":[]}}",
    );
    assert_eq!(t.token_bytes(0).unwrap().unwrap(), vec![0xc3]);
    assert_eq!(t.token_bytes(1).unwrap().unwrap(), vec![0xa9]);
    assert_eq!(t.decode(&[0, 1], false).unwrap(), "\u{e9}".as_bytes());
    assert_eq!(t.decode(&[0], false).unwrap(), "\u{fffd}".as_bytes());
}

/// `tokenizer_test.zig:338`: a Fuse-joined decoder chain makes tokenBytes
/// conservative.
#[test]
fn raw_token_bytes_refuse_replacements_after_decoder_joins_boundaries() {
    let json = r#"{"decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"x"}]},
 "model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
    let t = parse(json);
    assert_eq!(t.decode(&[0, 1], false).unwrap(), b"x");
    assert_eq!(t.token_bytes(0).unwrap(), None);
}

/// `tokenizer_test.zig:369`: context-sensitive decoder kinds refuse tokenBytes.
#[test]
fn raw_token_bytes_refuse_context_sensitive_decoder_kinds() {
    let decoders = [
        r#"{"type":"Strip","content":" ","start":1,"stop":0}"#,
        r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"}"#,
        r###"{"type":"WordPiece","prefix":"##","cleanup":false}"###,
        r#"{"type":"Replace","pattern":{"Regex":"a+"},"content":"x"}"#,
        r#"{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"x"}]}"#,
    ];
    for decoder in decoders {
        let json = format!(
            r#"{{"decoder":{decoder},"model":{{"type":"BPE","vocab":{{"a":0}},"merges":[]}}}}"#
        );
        let t = parse(&json);
        assert_eq!(t.token_bytes(0).unwrap(), None, "{decoder}");
    }
}

/// `tokenizer_test.zig:413`.
#[test]
fn normalized_added_tokens_match_compatibility_forms_but_decode_original_spelling() {
    let json = r#"{"added_tokens":[{"id":2,"content":"ǅ","special":false,"normalized":true}],
"normalizer":{"type":"NFKC"},
"model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"Dž":1}}}"#;
    let t = parse(json);
    for input in ["ǅ", "Dž"] {
        let ids = t.encode(input.as_bytes()).unwrap();
        assert_eq!(ids, vec![2]);
        assert_eq!(t.decode(&ids, false).unwrap(), "ǅ".as_bytes());
    }
}

/// `tokenizer_test.zig:468`.
#[test]
fn regex_split_override_keeps_combining_mark_and_refuses_bad_pattern() {
    let mut t = parse(MARKS_JSON);
    let word = "e\u{301}te\u{301}";
    assert_eq!(t.encode(word.as_bytes()).unwrap(), vec![0, 1, 2, 0, 1]);
    t.override_split("[\\p{L}\\p{M}]+").unwrap();
    assert_eq!(t.encode(word.as_bytes()).unwrap(), vec![5]);
    assert!(t.override_split("[\\p{L}").is_err());
    let mut bare = parse(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#);
    assert!(bare.override_split("a+").is_err());
}

/// `tokenizer_test.zig:491`.
#[test]
fn regex_override_after_encodes_forgets_the_memos_old_ids() {
    let mut t = parse(MARKS_JSON);
    t.enable_memo(1 << 20);
    let text = "e\u{301}te\u{301}".repeat(300);
    for _ in 0..2 {
        let _ = t.encode(text.as_bytes()).unwrap();
    }
    assert!(t.memo_hits() > 0);
    t.override_split("[\\p{L}\\p{M}]+").unwrap();
    let after = t.encode(text.as_bytes()).unwrap();
    let mut fresh = parse(MARKS_JSON);
    fresh.override_split("[\\p{L}\\p{M}]+").unwrap();
    assert_eq!(fresh.encode(text.as_bytes()).unwrap(), after);
    assert!(after.len() < 300 * 5);
}

/// `tokenizer_test.zig:462`: an id of 2^32 - 1 (or 2^32 - 2) is refused, never
/// wrapped into the dense id table.
#[test]
fn vocabulary_ids_past_max_id_are_refused_not_wrapped() {
    for id in [4294967295u64, 4294967294, 16777216] {
        let json =
            format!(r#"{{"model":{{"type":"WordLevel","unk_token":"a","vocab":{{"a":{id}}}}}}}"#);
        assert_eq!(Tokenizer::parse(&json).err(), Some(Error::InvalidTokenizer));
    }
    let ok = parse(
        r#"{"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1},"merges":[]}}"#,
    );
    assert_eq!(ok.encode(b"b").unwrap(), vec![1]);
}

/// `tokenizer_test.zig:532`: nesting past 900 levels is refused by name before
/// parsing; brackets in strings do not count and shallow real files still load.
#[test]
fn tokenizer_json_nested_past_900_levels_is_refused_by_name() {
    let mut deep = vec![b'['; 1000];
    deep.extend(std::iter::repeat_n(b']', 1000));
    let deep_str = String::from_utf8(deep).unwrap();
    let plain = format!("{{\"normalizer\":{deep_str},{TINY_MODEL}}}");
    assert_eq!(
        Tokenizer::parse(&plain).err(),
        Some(Error::TokenizerNestingTooDeep)
    );
    assert!(!deeper_than("[[[]]]", 3));
    assert!(deeper_than("[[[[]]]]", 3));
    assert!(!deeper_than("[\"[[[[\\\"[[[[\"]", 1));
    assert!(deeper_than("{\"a\":\"\\\\\",\"b\":[[]]}", 2));
    let mut nested = String::from("{\"normalizer\":");
    for _ in 0..50 {
        nested.push_str("{\"type\":\"Sequence\",\"normalizers\":[");
    }
    nested.push_str("{\"type\":\"NFC\"}");
    for _ in 0..50 {
        nested.push_str("]}");
    }
    nested.push(',');
    nested.push_str(TINY_MODEL);
    nested.push('}');
    let _shallow = parse(&nested);
    let quoted = format!(
        "{{\"normalizer\":{{\"type\":\"Replace\",\"pattern\":{{\"String\":\"{deep_str}\"}},\"content\":\"x\"}},{TINY_MODEL}}}"
    );
    let _strings = parse(&quoted);
}

// ---- masked_test.zig ----

fn masked_fixture(normalized: bool, normalizer: bool) -> Tokenizer {
    let source = format!(
        r#"{{"added_tokens":[{{"content":"<S>","special":true,"normalized":{}}},
{{"content":"<L>","special":true,"normalized":false,"lstrip":true}},
{{"content":"<R>","special":true,"normalized":false,"rstrip":true}}],
"normalizer":{},"model":{{"type":"WordLevel","unk_token":"?","vocab":{{"?":0,"a":1,"b":2}}}}}}"#,
        normalized,
        if normalizer {
            "{\"type\":\"NFC\"}"
        } else {
            "null"
        }
    );
    Tokenizer::parse(&source).unwrap()
}

fn unicode_fixture(form: &str) -> Tokenizer {
    let source = format!(
        r#"{{"added_tokens":[{{"content":"é","special":true,"normalized":true}},
{{"content":"<L>","special":true,"normalized":false,"lstrip":true}}],
"normalizer":{{"type":"{form}"}},
"model":{{"type":"WordLevel","unk_token":"?","vocab":{{"?":0,"a":1,"b":2,"e":3}}}}}}"#
    );
    Tokenizer::parse(&source).unwrap()
}

/// `masked_test.zig:19`.
#[test]
fn masked_encode_preserves_benign_ids_and_rejects_every_partly_requested_added_match() {
    let t = masked_fixture(false, false);
    let source = b"<S>a<S>";
    assert_eq!(
        t.encode_masked(source, &[[3, 4]]).unwrap(),
        t.encode(source).unwrap()
    );
    let special = t.special_token_id("<S>").unwrap();
    for i in 0..3 {
        let ids = t.encode_masked(b"<S>", &[[i, i + 1]]).unwrap();
        assert!(!ids.contains(&special));
    }
    assert_eq!(
        t.encode_masked(b"<S>", &[[0, 1], [1, 3]]).unwrap(),
        t.encode_plain(b"<S>").unwrap()
    );
    assert_eq!(
        t.encode_masked(source, &[[4, 3]]).err(),
        Some(Error::BadRequestSpans)
    );
    assert_eq!(
        t.encode_masked(source, &[[1, 4], [3, 5]]).err(),
        Some(Error::BadRequestSpans)
    );
}

/// `masked_test.zig:35`.
#[test]
fn masked_added_matches_retain_lstrip_and_rstrip_across_request_whitespace() {
    let t = masked_fixture(false, false);
    let source = b"a   <L>b<R>   a";
    assert_eq!(
        t.encode_masked(source, &[[1, 4], [11, 14]]).unwrap(),
        t.encode(source).unwrap()
    );
}

/// `masked_test.zig:48`.
#[test]
fn normalized_added_matches_honor_exact_identity_masks_and_refuse_unknown_offsets() {
    let identity = masked_fixture(true, false);
    let id = identity.special_token_id("<S>").unwrap();
    let masked = identity.encode_masked(b"<S>", &[[1, 2]]).unwrap();
    assert!(!masked.contains(&id));
    assert_eq!(identity.encode_masked(b"<S>", &[]).unwrap(), vec![id]);
    let changed = masked_fixture(true, true);
    assert_eq!(
        changed.encode_masked(b"<S>", &[[1, 2]]).err(),
        Some(Error::UnsafeNormalizedAddedTokenMask)
    );
    let _ = changed.encode_masked(b"abc", &[[0, 3]]).unwrap();
}

/// `masked_test.zig:68`.
#[test]
fn normalized_gap_memo_never_crosses_masks_for_identical_text() {
    let mut t = masked_fixture(true, false);
    t.enable_memo(1 << 20);
    let mut source = vec![b'a'; 8192];
    source[4000..4003].copy_from_slice(b"<S>");
    let open = t.encode(&source).unwrap();
    let before = t.memo_hits();
    let masked = t.encode_masked(&source, &[[4001, 4002]]).unwrap();
    assert_eq!(t.memo_hits(), before);
    let special = t.special_token_id("<S>").unwrap();
    assert!(open.contains(&special));
    assert!(!masked.contains(&special));
    assert_eq!(t.encode(&source).unwrap(), open);
}

/// `masked_test.zig:88`.
#[test]
fn lossy_utf8_keeps_its_request_mask_while_adjacent_literal_matches_survive() {
    let t = masked_fixture(false, false);
    let ids = t.encode_masked(b"\xff<S>", &[[0, 1]]).unwrap();
    assert_eq!(ids, t.encode("\u{fffd}<S>".as_bytes()).unwrap());
}

/// `masked_test.zig:98`.
#[test]
fn masked_gaps_refuse_added_ids_emitted_by_wordlevel_and_bpe_vocabulary_overlap() {
    let sources = [
        r#"{"added_tokens":[{"content":"<V>","special":true,"normalized":false}],"model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"<V>":1}}}"#,
        r#"{"added_tokens":[{"content":"<V>","special":true,"normalized":false}],"model":{"type":"BPE","ignore_merges":true,"vocab":{"?":0,"<":1,"V":2,">":3,"<V>":4},"merges":[]}}"#,
        r#"{"added_tokens":[{"content":"<V>","special":true,"normalized":true}],"model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"<V>":1}}}"#,
    ];
    for source in sources {
        let t = parse(source);
        let id = t.special_token_id("<V>").unwrap();
        assert_eq!(t.encode_plain(b"<V>").unwrap(), vec![id]);
        assert_eq!(t.encode_masked(b"<V>", &[]).unwrap(), vec![id]);
        for i in 0..3 {
            assert_eq!(
                t.encode_masked(b"<V>", &[[i, i + 1]]).err(),
                Some(Error::UnsafeAddedTokenMask)
            );
        }
        assert_eq!(t.encode_masked(b"?", &[[0, 1]]).unwrap(), vec![0]);
    }
}

/// `masked_test.zig:121`.
#[test]
fn masked_gap_overlap_checks_memo_hits_even_when_no_added_spelling_occurs() {
    let t = masked_fixture(false, false);
    let text = vec![b'a'; 8192];
    let long: String = text.iter().map(|&b| char::from(b)).collect();
    let source = format!(
        r#"{{"added_tokens":[{{"content":"<V>","special":true,"normalized":false}}],"model":{{"type":"WordLevel","unk_token":"?","vocab":{{"?":0,"<V>":1,"{long}":1}}}}}}"#
    );
    let mut t2 = parse(&source);
    t2.enable_memo(1 << 20);
    assert_eq!(t2.encode(&text).unwrap(), vec![1]);
    let hits = t2.memo_hits();
    assert_eq!(
        t2.encode_masked(&text, &[[0, text.len()]]).err(),
        Some(Error::UnsafeAddedTokenMask)
    );
    assert!(t2.memo_hits() > hits);
    assert_eq!(t2.encode(&text).unwrap(), vec![1]);
    let _ = t.encode(b"a").unwrap();
}

/// `masked_test.zig:141`.
#[test]
fn template_only_normalized_match_in_a_mixed_gap_keeps_its_added_id() {
    let t = masked_fixture(true, false);
    assert_eq!(
        t.encode_masked(b"<S>a", &[[3, 4]]).unwrap(),
        t.encode(b"<S>a").unwrap()
    );
}

/// `masked_test.zig:151`.
#[test]
fn request_gap_with_no_normalized_added_spelling_takes_the_memo_path() {
    let mut t = masked_fixture(true, true);
    t.enable_memo(1 << 20);
    let mut text = vec![0u8; 96];
    for (i, c) in text.iter_mut().enumerate() {
        *c = b"ab "[i % 3];
    }
    let spans = [[0, text.len()]];
    let mut work = MaskWork::default();
    let _ = t
        .encode_masked_counted(&text, &spans, Some(&mut work))
        .unwrap();
    assert_eq!(work.masked, 0);
    let hits = t.memo_hits();
    let ids = t
        .encode_masked_counted(&text, &spans, Some(&mut work))
        .unwrap();
    assert_eq!(t.memo_hits(), hits + 1);
    assert_eq!(work.masked, 0);
    let fresh = masked_fixture(true, true);
    assert_eq!(fresh.encode_masked(&text, &spans).unwrap(), ids);
}

/// `masked_test.zig:173`.
#[test]
fn request_gap_carrying_a_normalized_added_spelling_still_takes_the_mask() {
    let mut t = masked_fixture(true, false);
    t.enable_memo(1 << 20);
    let special = t.special_token_id("<S>").unwrap();
    let mut work = MaskWork::default();
    let inside = t
        .encode_masked_counted(b"a<S>b", &[[1, 4]], Some(&mut work))
        .unwrap();
    assert_eq!(work.masked, 1);
    assert!(!inside.contains(&special));
    assert_eq!(t.memo_hits(), 0);
    let mut beside = MaskWork::default();
    let outside = t
        .encode_masked_counted(b"a<S>b", &[[0, 1]], Some(&mut beside))
        .unwrap();
    assert_eq!(beside.masked, 1);
    assert!(outside.contains(&special));
    let changed = masked_fixture(true, true);
    let mut refused = MaskWork::default();
    assert_eq!(
        changed
            .encode_masked_counted(b"a<S>b", &[[1, 4]], Some(&mut refused))
            .err(),
        Some(Error::UnsafeNormalizedAddedTokenMask)
    );
    assert_eq!(refused.masked, 1);
}

fn hex_decode(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16).unwrap();
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap();
        out.push((hi * 16 + lo) as u8);
        i += 2;
    }
    out
}

/// `masked_test.zig:195`: 96 golden masked walks over the four fixtures.
#[test]
fn request_gaps_keep_the_base_commits_ids_over_random_and_adversarial_texts() {
    let mut fixtures = [
        masked_fixture(true, true),
        masked_fixture(false, true),
        unicode_fixture("NFC"),
        unicode_fixture("NFD"),
    ];
    for f in &mut fixtures {
        f.enable_memo(1 << 20);
    }
    let golden = include_str!("fixtures/masked_golden.txt");
    let mut cases = 0usize;
    for line in golden.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split(' ').filter(|s| !s.is_empty());
        assert_eq!(fields.next().unwrap(), "G");
        let which: usize = fields.next().unwrap().parse().unwrap();
        let text = hex_decode(fields.next().unwrap());
        let span_field = fields.next().unwrap();
        let mut spans: Vec<[usize; 2]> = Vec::new();
        if span_field != "-" {
            for part in span_field.split(',') {
                let mut ends = part.split('-');
                let from: usize = ends.next().unwrap().parse().unwrap();
                let to: usize = ends.next().unwrap().parse().unwrap();
                spans.push([from, to]);
            }
        }
        let got = fixtures[which].encode_masked(&text, &spans);
        let first = fields.next().unwrap();
        if let Some(name) = first.strip_prefix('!') {
            let want = if name == "UnsafeNormalizedAddedTokenMask" {
                Error::UnsafeNormalizedAddedTokenMask
            } else {
                assert_eq!(name, "UnsafeAddedTokenMask");
                Error::UnsafeAddedTokenMask
            };
            assert_eq!(got.err(), Some(want), "line: {line}");
        } else {
            let mut want = vec![first.parse::<u32>().unwrap()];
            for id in fields {
                want.push(id.parse::<u32>().unwrap());
            }
            let ids = got.unwrap_or_else(|e| panic!("line: {line} err: {e:?}"));
            assert_eq!(ids, want, "line: {line}");
            assert_eq!(fixtures[which].encode_masked(&text, &spans).unwrap(), want);
        }
        cases += 1;
    }
    assert_eq!(cases, 96);
}

/// Port-added: the host engine parses a nested decoder step and keeps
/// `Kind` available for callers.
#[test]
fn port_added_parse_keeps_kind_and_refuses_unknown_steps() {
    let t = parse(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#);
    assert_eq!(t.kind, Kind::Bpe);
    assert_eq!(
        Tokenizer::parse(
            r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"decoder":{"type":"Nope"}}"#
        )
        .err(),
        Some(Error::UnsupportedDecoder)
    );
    assert_eq!(
        Tokenizer::parse(r#"{"model":{"type":"Nope","vocab":{"a":0}}}"#).err(),
        Some(Error::UnsupportedModel)
    );
}

/// `fast_bpe_test.zig:10` `buildO200kTokenizerJson` host subset: all 256
/// byte-level alphabet tokens, a few merges and the two chat markers.
fn o200k_json() -> String {
    use serde_json::{Value, json};
    let mut vocab = serde_json::Map::new();
    let mut id = 0u32;
    for &cp in &super::fast_bpe::byte_chars {
        vocab.insert(char::from_u32(cp).unwrap().to_string(), Value::from(id));
        id += 1;
    }
    for w in ["a", "b", "ab", "Ġa", "Ġab"] {
        vocab.insert(w.to_string(), Value::from(id));
        id += 1;
    }
    let sys_id = id;
    let end_id = id + 1;
    json!({
        "added_tokens": [
            {"id": sys_id, "content": "<|sys|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": end_id, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": super::fast_split::O200K_PATTERN}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
            "vocab": vocab, "merges": [["Ġ", "a"], ["Ġa", "b"]]}
    })
    .to_string()
}

/// `fast_bpe_test.zig:157` and `:251` adapted to the host engine: the fast
/// ByteLevel-BPE path matches the slow path across encode, encodePlain and
/// encodeMasked, and overrideSplit updates fast-path availability cleanly.
#[test]
fn fast_bpe_matches_slow_path_and_override_split_updates_fast_path() {
    let json = o200k_json();
    let mut fast = parse(&json);
    assert!(fast.has_fast_path());
    let mut slow = parse(&json);
    slow.disable_fast_path();
    assert!(!slow.has_fast_path());
    let mut lines = Vec::new();
    for i in 0..40 {
        lines.extend_from_slice(
            format!("<|sys|>hello world pub fn return const 123456 café 🚀 #{i}<|end|>\n")
                .as_bytes(),
        );
    }
    lines.extend_from_slice(b"<|sys|>partial\xffutf8<|end|>");
    assert_eq!(fast.encode(&lines).unwrap(), slow.encode(&lines).unwrap());
    assert_eq!(
        fast.encode_plain(&lines).unwrap(),
        slow.encode_plain(&lines).unwrap()
    );
    let spans = [[0, 7], [15, 25]];
    assert_eq!(
        fast.encode_masked(&lines[..80], &spans).unwrap(),
        slow.encode_masked(&lines[..80], &spans).unwrap()
    );
    fast.override_split(" ?\\S+|\\s+").unwrap();
    assert!(!fast.has_fast_path());
    assert!(!fast.encode(b"hello world").unwrap().is_empty());
    fast.override_split(super::fast_split::O200K_PATTERN)
        .unwrap();
    assert!(fast.has_fast_path());
}
