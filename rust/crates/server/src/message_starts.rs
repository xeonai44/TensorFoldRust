//! Where each message the chat template renders begins, in tokens: only at
//! proven boundaries of the prompt's encoding.
//!
//! Port of `zig/src/server/message_starts.zig` (59 lines) and the proof
//! tests `message_starts_proof_test.zig` (fused unknown and normalized byte
//! cases). The chat render's byte marks (`RenderOptions.message_starts` in
//! upstream's template engine) are not exposed through the port's
//! minijinja-backed `ChatTemplate` yet, so the route's `message_starts` stays
//! empty; this module carries the proof and tests over explicit marks.

use tensorfold_core::Tokenizer;

/// Token offsets of the byte starts where the tokens before spell the text
/// exactly and each side re-encodes alone.
///
/// `spans` are the request's byte ranges the template wrote (non-empty spans
/// mean a provenance-aware renderer whose masks are not carried by the port's
/// tokenizer; the call returns empty). `bytes` are the message start marks.
///
/// Upstream: `message_starts.zig:7  pub fn tokens`.
pub fn tokens(
    tokenizer: &Tokenizer,
    text: &str,
    spans: &[[usize; 2]],
    ids: &[u32],
    bytes: &[usize],
    has_segments: bool,
) -> Vec<u32> {
    if bytes.is_empty() || has_segments || !spans.is_empty() {
        return Vec::new();
    }
    let edges = token_edges(tokenizer, text, ids, bytes);
    if edges.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<u32> = Vec::new();
    let mut cursor = 0usize;
    let mut lo = Edge { byte: 0, token: 0 };
    let mut lo_ok = false;
    for j in 0..=edges.len() {
        let hi = if j < edges.len() {
            edges[j]
        } else {
            Edge {
                byte: text.len(),
                token: ids.len(),
            }
        };
        let piece_text = &text[lo.byte..hi.byte];
        let got = tokenizer.encode(piece_text);
        let ok = !got.is_empty() && got.as_slice() == &ids[lo.token..hi.token];
        if j > 0 && lo_ok && ok {
            out.push(lo.token as u32);
        }
        let _ = &mut cursor;
        lo = hi;
        lo_ok = ok;
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    byte: usize,
    token: usize,
}

/// The candidates in `bytes` where a token of `ids` begins, while the tokens'
/// own bytes still spell `text` exactly.
fn token_edges(tokenizer: &Tokenizer, text: &str, ids: &[u32], bytes: &[usize]) -> Vec<Edge> {
    let mut edges: Vec<Edge> = Vec::new();
    let mut seen: std::collections::HashMap<u32, Option<Vec<u8>>> = std::collections::HashMap::new();
    let mut at = 0usize;
    let mut next = 0usize;
    let text_bytes = text.as_bytes();
    for (i, id) in ids.iter().enumerate() {
        while next < bytes.len() && bytes[next] < at {
            next += 1;
        }
        if i > 0 && next < bytes.len() && bytes[next] == at {
            edges.push(Edge {
                byte: at,
                token: i,
            });
        }
        if next == bytes.len() {
            break;
        }
        // a fused unknown, a normalizer or a context-dependent decoder ends
        // the proof here
        let own = seen
            .entry(*id)
            .or_insert_with(|| tokenizer.token_bytes(*id))
            .clone();
        let Some(own) = own else { break };
        if own.is_empty() || !text_bytes[at..].starts_with(&own) {
            break;
        }
        at += own.len();
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer(json: &str, tag: &str) -> Tokenizer {
        let dir = std::env::temp_dir().join(format!(
            "tf-message-starts-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), json).unwrap();
        let t = Tokenizer::open(&dir).expect("tokenizer opens");
        let _ = std::fs::remove_dir_all(&dir);
        t
    }

    const SPECIALS: &str = r#" "added_tokens":[{"id":127901,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":127906,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#;

    fn fused_unk() -> String {
        format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"C":0,"<unk>":1,"<|endoftext|>":127901,"<|im_end|>":127906}},"merges":[], "unk_token":"<unk>","fuse_unk":true}},"decoder":{{"type":"Fuse"}},{}"#,
            &SPECIALS[1..]
        )
    }

    fn replaced() -> String {
        format!(
            r#"{{"normalizer":{{"type":"Replace","pattern":{{"String":"Q"}},"content":"q"}},"model":{{"type":"BPE","vocab":{{"A":0,"B":1,"q":2,"<|endoftext|>":127901,"<|im_end|>":127906}},"merges":[]}},"decoder":{{"type":"Fuse"}},{}"#,
            &SPECIALS[1..]
        )
    }

    fn lossless() -> String {
        format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"A":0,"B":1,"Q":2,"<|endoftext|>":127901,"<|im_end|>":127906}},"merges":[]}},"decoder":{{"type":"Fuse"}},{}"#,
            &SPECIALS[1..]
        )
    }

    /// Upstream: `message_starts_proof_test.zig:46  test "message starts: a start inside a fused unknown token is dropped (A12)"`.
    #[test]
    fn message_starts_a_start_inside_a_fused_unknown_token_is_dropped() {
        let t = tokenizer(&fused_unk(), "fused");
        let text = "xyC";
        let ids = t.encode(text);
        assert_eq!(ids, vec![1, 0], "one unknown for xy, then C");
        // "x" alone encodes to the same unknown id, which a match on encoded
        // pieces would take as a start at 1
        let starts = tokens(&t, text, &[], &ids, &[0, 1], false);
        assert!(starts.is_empty(), "{starts:?}");
    }

    /// Upstream: `message_starts_proof_test.zig:58  test "message starts: a start after a normalized byte is dropped, and kept when nothing is normalized (A12)"`.
    #[test]
    fn message_starts_a_start_after_a_normalized_byte_is_dropped_and_kept_when_nothing_is_normalized() {
        let t = tokenizer(&replaced(), "replaced");
        let text = "AQB";
        let ids = t.encode(text);
        assert_eq!(ids, vec![0, 2, 1]);
        assert!(tokens(&t, text, &[], &ids, &[0, 2], false).is_empty());
        let kept_tokenizer = tokenizer(&lossless(), "lossless");
        let kept_ids = kept_tokenizer.encode(text);
        assert_eq!(kept_ids, vec![0, 2, 1]);
        assert_eq!(
            tokens(&kept_tokenizer, text, &[], &kept_ids, &[0, 2], false),
            vec![2]
        );
    }

    /// Port-added: empty marks, request spans or Kimi segments make no starts.
    #[test]
    fn message_starts_need_marks_without_request_spans_or_segments() {
        let t = tokenizer(&lossless(), "guards");
        let ids = t.encode("AQB");
        assert!(tokens(&t, "AQB", &[], &ids, &[], false).is_empty());
        assert!(tokens(&t, "AQB", &[[0, 1]], &ids, &[0, 2], false).is_empty());
        assert!(tokens(&t, "AQB", &[], &ids, &[0, 2], true).is_empty());
    }

    /// Port-added: the chat template's marked render carries the byte marks
    /// through `message_starts::tokens`, with a template of two same-text
    /// messages starting at token 2.
    #[test]
    fn message_starts_from_a_marked_chat_template_render_bind_message_boundaries() {
        let dir = std::env::temp_dir().join(format!(
            "tf-message-starts-template-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // templates open from chat_template.jinja
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.content }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let messages = vec![
            serde_json::json!({"role": "user", "content": "AB"}),
            serde_json::json!({"role": "assistant", "content": "AB"}),
        ];
        let (text, marks) = template
            .render_with_marks(
                &messages,
                tensorfold_core::RenderOptions {
                    add_generation_prompt: false,
                    enable_thinking: false,
                    ..tensorfold_core::RenderOptions::default()
                },
            )
            .unwrap();
        assert_eq!(text, "ABAB");
        assert_eq!(marks, vec![0, 2]);
        let t = tokenizer(&lossless(), "template");
        let ids = t.encode(&text);
        assert_eq!(ids, vec![0, 1, 0, 1]);
        assert_eq!(tokens(&t, &text, &[], &ids, &marks, false), vec![2]);
    }
}
