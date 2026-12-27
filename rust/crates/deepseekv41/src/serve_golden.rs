//! The committed DeepSeek-V4.1 serve goldens (`template.jsonl`,
//! `dsml.jsonl`, `sampling.jsonl`, `mini_tokenizer.json`) and the env-gated
//! tokenizer goldens, replayed bit for bit.
//!
//! Port of `zig/src/families/deepseek_v41/serve/golden_test.zig` (376 lines).

#![cfg(test)]

use serde_json::Value;

use crate::sampling::{candidate_count, key, Pick, Picker, Row, NUCLEUS_COUNT};
use crate::template::{self, budget_of, effort_of, ImageHook, Options, Problem};
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::tools::{self, Call, Delta, IdSource, Stream, Tools};
use tensorfold_lanes::sampling::Sampling;

const TEMPLATE_GOLDEN: &str = include_str!("../fixtures/serve/template.jsonl");
const DSML_GOLDEN: &str = include_str!("../fixtures/serve/dsml.jsonl");
const SAMPLING_GOLDEN: &str = include_str!("../fixtures/serve/sampling.jsonl");
const MINI_TOKENIZER: &[u8] = include_bytes!("../fixtures/serve/mini_tokenizer.json");

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn read_golden(name: &str) -> Option<Vec<u8>> {
    let dir = env("TF_DSV41_GOLDEN")?;
    let path = std::path::Path::new(&dir).join(name);
    match std::fs::read(&path) {
        Ok(data) => Some(data),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => panic!("read {}: {e}", path.display()),
    }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn int(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.at..self.at + 4].try_into().expect("4 bytes"));
        self.at += 4;
        v
    }

    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let out = &self.b[self.at..self.at + n];
        self.at += n;
        out
    }

    fn ids(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.int()).collect()
    }
}

/// Mirrors `golden_test.zig:30  test "the release tokenizer encodes the golden corpus to tokenizers' ids exactly"`.
#[test]
fn release_tokenizer_encodes_golden_corpus_exactly() {
    let Some(dir) = env("TF_DSV41_MODEL") else {
        return;
    };
    let tok = Tokenizer::load(&dir).expect("tokenizer");
    let Some(data) = read_golden("tokenizer.golden") else {
        return;
    };
    let mut r = Reader { b: &data, at: 0 };
    let mut docs = 0usize;
    let mut bad = 0usize;
    while r.at < data.len() {
        let n = r.int() as usize;
        let text = r.bytes(n).to_vec();
        let m = r.int() as usize;
        let want = r.ids(m);
        let got = tok.encode_all(&text);
        docs += 1;
        if want != got {
            bad += 1;
            if bad <= 5 {
                let mut first = 0usize;
                while first < want.len().min(got.len()) && want[first] == got[first] {
                    first += 1;
                }
                eprintln!(
                    "doc {}: ids differ at {first} (want {} got {}); text {:?}",
                    docs - 1,
                    want.len(),
                    got.len(),
                    String::from_utf8_lossy(&text[..text.len().min(160)])
                );
                eprintln!(
                    "  want {:?}\n  got  {:?}",
                    &want[first..want.len().min(first + 8)],
                    &got[first..got.len().min(first + 8)]
                );
            }
        }
    }
    if bad > 0 || env("TF_DSV41_GOLDEN").is_some() {
        eprintln!(
            "tokenizer golden: {}/{} documents equal",
            docs - bad,
            docs
        );
    }
    assert_eq!(bad, 0);
}

/// Mirrors `golden_test.zig:78  test "the release tokenizer decodes ids to tokenizers' text exactly, whole and a token at a time"`.
#[test]
fn release_tokenizer_decodes_golden_exactly() {
    let Some(dir) = env("TF_DSV41_MODEL") else {
        return;
    };
    let tok = Tokenizer::load(&dir).expect("tokenizer");
    let Some(data) = read_golden("decode.golden") else {
        return;
    };
    let mut r = Reader { b: &data, at: 0 };
    let mut cases = 0usize;
    let mut bad = 0usize;
    let mut streamed: Vec<u8> = Vec::new();
    while r.at < data.len() {
        let n = r.int() as usize;
        let ids = r.ids(n);
        let m = r.int() as usize;
        let want = r.bytes(m).to_vec();
        let got = tok.decode_all(&ids);
        let mut d = Detokenizer::new(&tok);
        streamed.clear();
        for &id in &ids {
            d.push(id, &mut streamed);
        }
        d.flush(&mut streamed);
        cases += 1;
        if want != got || want != streamed {
            bad += 1;
            if bad <= 5 {
                eprintln!(
                    "decode case {}: want {:?}\n got {:?}",
                    cases - 1,
                    String::from_utf8_lossy(&want[..want.len().min(120)]),
                    String::from_utf8_lossy(&got[..got.len().min(120)])
                );
            }
        }
    }
    if bad > 0 || env("TF_DSV41_GOLDEN").is_some() {
        eprintln!("decode golden: {}/{} cases equal", cases - bad, cases);
    }
    assert_eq!(bad, 0);
}

/// Port-added: the mini tokenizer fixture used by the server tests parses,
/// encodes the release special tokens, and round-trips plain text.
#[test]
fn mini_tokenizer_parses_and_round_trips() {
    let tok = Tokenizer::parse(MINI_TOKENIZER).expect("mini tokenizer");
    assert_eq!(tok.vocab_size(), 1011);
    assert_eq!(tok.token_id(template::BOS), Some(1000));
    assert_eq!(tok.token_id(template::EOS), Some(1001));
    let ids = tok.encode_all(template::BOS.as_bytes());
    assert_eq!(ids.first(), Some(&1000));
    assert_eq!(tok.decode_all(&ids), template::BOS.as_bytes());
    let text = b"hello world 123";
    let ids = tok.encode_all(text);
    assert!(!ids.is_empty());
    assert_eq!(tok.decode_all(&ids), text);
}

/// Each line of a gen_template.py golden rendered here: equal text, or a
/// refusal where the reference refused.
///
/// Mirrors `golden_test.zig:117  fn checkTemplates`.
fn check_templates(lines: &str) {
    let mut cases = 0usize;
    let mut bad = 0usize;
    let mut jinja = 0usize;
    let mut efforts = 0usize;
    for line in lines.split('\n').filter(|l| !l.is_empty()) {
        let c: Value = serde_json::from_str(line).expect("template golden line");
        cases += 1;
        let base_thinking = c
            .get("thinking_v4")
            .or_else(|| c.get("thinking"))
            .and_then(Value::as_bool)
            .expect("thinking");
        let mut opts = Options {
            tools: &[],
            thinking: base_thinking,
            budget: budget_of(c.get("budget").expect("budget")).unwrap_or(0),
            drop_thinking: c.get("drop_thinking").and_then(Value::as_bool).expect("drop_thinking"),
            response_format: None,
            add_generation_prompt: c.get("generation").and_then(Value::as_bool).expect("generation"),
            image: None,
        };
        if let Some(field) = c.get("effort_field") {
            let text = match field {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                other => panic!("unexpected effort_field {other}"),
            };
            let level = effort_of(&text).expect("effort_field resolves");
            opts.thinking = level.is_some();
            opts.budget = level.unwrap_or(template::DEFAULT_BUDGET);
            assert_eq!(base_thinking, opts.thinking);
            efforts += 1;
        }
        if let Some(Value::Array(t)) = c.get("tools") {
            opts.tools = t;
        }
        if let Some(rf) = c.get("response_format") {
            if !rf.is_null() {
                opts.response_format = Some(rf);
            }
        }
        let image_text = match c.get("image_text") {
            Some(Value::String(s)) => s.clone(),
            _ => String::new(),
        };
        let image_fn = |_: &Value| image_text.clone();
        let hook = ImageHook { text: &image_fn };
        if matches!(c.get("image_text"), Some(Value::String(_))) {
            opts.image = Some(&hook);
        }
        let mut problem = Problem::default();
        let got = template::render(c.get("messages").expect("messages"), opts, &mut problem);
        let want = c
            .get("expected_v4")
            .or_else(|| c.get("expected"))
            .expect("expected");
        if c.get("expected_v4").is_some() {
            let reason = c
                .get("v4_reason")
                .and_then(Value::as_str)
                .expect("v4_reason");
            assert!(!reason.is_empty());
        }
        let ok = if let Some(w) = want.as_str() {
            matches!(&got, Ok(g) if g == w)
        } else {
            matches!(&got, Err(template::Error::Refused))
        };
        if let Some(Value::String(j)) = c.get("jinja") {
            assert_eq!(
                c.get("expected").and_then(Value::as_str).expect("expected"),
                j.as_str()
            );
            jinja += 1;
        }
        if !ok {
            bad += 1;
            if bad <= 3 {
                eprintln!(
                    "template case {} differs ({})",
                    cases - 1,
                    match want.as_str() {
                        Some(_) => "want text",
                        None => c.get("error").and_then(Value::as_str).unwrap_or("refusal"),
                    }
                );
                match &got {
                    Ok(g) => {
                        if let Some(w) = want.as_str() {
                            let k = g
                                .bytes()
                                .zip(w.bytes())
                                .take_while(|(a, b)| a == b)
                                .count();
                            eprintln!(
                                "  at byte {k}:\n  want {:?}\n  got  {:?}",
                                &w[k.min(w.len())..w.len().min(k + 160)],
                                &g[k.min(g.len())..g.len().min(k + 160)]
                            );
                        }
                    }
                    Err(_) => eprintln!("  refused: {}", problem.message),
                }
            }
        }
    }
    if bad > 0 || env("TF_DSV41_GOLDEN").is_some() {
        eprintln!(
            "template golden: {}/{} equal to encoding.encode ({efforts} reasoning_effort values resolved as app.options does; {jinja} also the release chat_template.jinja's text)",
            cases - bad,
            cases
        );
    }
    assert_eq!(bad, 0);
    // Port-added: the committed file is the whole recorded set.
    assert_eq!(cases, 328);
    assert_eq!(efforts, 28);
    assert_eq!(jinja, 80);
}

/// Mirrors `golden_test.zig:188  test "the chat encoding renders the committed conversations as the Python engine and the release template do"`.
#[test]
fn committed_template_golden_matches_python_and_release_template() {
    check_templates(TEMPLATE_GOLDEN);
}

/// Mirrors `golden_test.zig:192  test "the chat encoding renders the full generated set (TF_DSV41_GOLDEN/template.jsonl)"`.
#[test]
fn env_template_golden_matches() {
    let Some(data) = read_golden("template.jsonl") else {
        return;
    };
    let text = String::from_utf8(data).expect("utf8 golden");
    check_templates(&text);
}

fn delta_equal(want: &Value, got: &Delta) -> bool {
    let w = want.as_array().expect("delta array");
    let kind = w[0].as_str().expect("kind");
    match got {
        Delta::Reasoning(t) => kind == "r" && w[1].as_str() == Some(t.as_str()),
        Delta::Content(t) => kind == "c" && w[1].as_str() == Some(t.as_str()),
        Delta::Call { index, name, .. } => {
            kind == "open"
                && w[1].as_u64() == Some(*index as u64)
                && w[2].as_str() == Some(name.as_str())
        }
        Delta::Arguments { index, text } => {
            kind == "args"
                && w[1].as_u64() == Some(*index as u64)
                && w[2].as_str() == Some(text.as_str())
        }
    }
}

fn calls_equal(want: &Value, got: &[Call]) -> bool {
    let Some(arr) = want.as_array() else {
        return false;
    };
    if arr.len() != got.len() {
        return false;
    }
    for (w, c) in arr.iter().zip(got) {
        let pair = w.as_array().expect("call pair");
        if pair[0].as_str() != Some(c.name.as_str()) {
            return false;
        }
        if pair[1].as_str() != Some(c.arguments().as_str()) {
            return false;
        }
    }
    true
}

/// Each recorded reply parsed whole and fed in the recorded pieces: the same
/// parts, deltas at every feed, and calls.
///
/// Mirrors `golden_test.zig:222  fn checkDsml`.
fn check_dsml(lines: &str) {
    let mut cases = 0usize;
    let mut bad = 0usize;
    let mut feeds = 0usize;
    for line in lines.split('\n').filter(|l| !l.is_empty()) {
        let c: Value = serde_json::from_str(line).expect("dsml golden line");
        cases += 1;
        let text = c.get("text").and_then(Value::as_str).expect("text");
        let thinking = c
            .get("thinking_v4")
            .or_else(|| c.get("thinking"))
            .and_then(Value::as_bool)
            .expect("thinking");
        let mut offered = Tools::init(match c.get("tools") {
            Some(Value::Array(a)) => a.as_slice(),
            _ => &[],
        });
        // the reference behaviour: a call to a tool not offered stays in the content
        offered.unknown_calls = false;
        let mut why: Option<&'static str> = None;
        let p = tools::parse(text, thinking, &offered, &IdSource::default());
        let wp = c.get("parse").expect("parse");
        if wp.get("reasoning").and_then(Value::as_str) != Some(p.reasoning.as_str()) {
            why = Some("parse reasoning");
        }
        if why.is_none() && wp.get("content").and_then(Value::as_str) != Some(p.content.as_str()) {
            why = Some("parse content");
        }
        if why.is_none() && !calls_equal(wp.get("calls").expect("calls"), &p.calls) {
            why = Some("parse calls");
        }
        let mut s = Stream::new(thinking, offered.clone(), IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let cuts = c.get("cuts").and_then(Value::as_array).expect("cuts");
        let deltas = c.get("deltas").and_then(Value::as_array).expect("deltas");
        for (k, want) in deltas.iter().enumerate() {
            if why.is_some() {
                break;
            }
            out.clear();
            if k < cuts.len() {
                let cut = cuts[k].as_u64().expect("cut") as usize;
                s.feed(&text[..cut], false, &mut out);
            } else {
                s.finish(text, &mut out);
            }
            feeds += 1;
            let want_arr = want.as_array().expect("delta list");
            if want_arr.len() != out.len() {
                why = Some("stream delta count");
            } else {
                for (w, g) in want_arr.iter().zip(out.iter()) {
                    if !delta_equal(w, g) {
                        why = Some("stream delta");
                    }
                }
            }
            if why.is_some() && bad < 3 {
                eprintln!(
                    "  feed {k}/{}: want {} deltas, got {}",
                    deltas.len(),
                    want_arr.len(),
                    out.len()
                );
            }
        }
        if why.is_none()
            && !calls_equal(c.get("stream_calls").expect("stream_calls"), &s.calls)
        {
            why = Some("stream calls");
        }
        if let Some(w) = why {
            bad += 1;
            if bad <= 3 {
                eprintln!(
                    "dsml case {}: {w}; thinking={thinking} text {:?}",
                    cases - 1,
                    &text[..text.len().min(400)]
                );
            }
        }
    }
    if bad > 0 || env("TF_DSV41_GOLDEN").is_some() {
        eprintln!(
            "dsml golden: {}/{} replies equal to dsml.py ({feeds} stream feeds)",
            cases - bad,
            cases
        );
    }
    assert_eq!(bad, 0);
    // Port-added: the committed file is the whole recorded set.
    assert_eq!(cases, 300);
}

/// Mirrors `golden_test.zig:270  test "DSML replies parse and stream as the Python engine's dsml.py does (committed set)"`.
#[test]
fn committed_dsml_golden_parses_and_streams() {
    check_dsml(DSML_GOLDEN);
}

/// Mirrors `golden_test.zig:274  test "DSML replies parse and stream as dsml.py does (TF_DSV41_GOLDEN/dsml.jsonl)"`.
#[test]
fn env_dsml_golden_parses_and_streams() {
    let Some(data) = read_golden("dsml.jsonl") else {
        return;
    };
    let text = String::from_utf8(data).expect("utf8 golden");
    check_dsml(&text);
}

/// Each rank's best `k` of its vocabulary half (`pick.top`), gathered in rank
/// order, as the engine hands them.
///
/// Mirrors `golden_test.zig:281  fn gather`.
fn gather(row: &[f32], world: usize, k: usize, values: &mut Vec<f32>, ids: &mut Vec<u32>) {
    values.clear();
    ids.clear();
    let mut keys: Vec<u64> = Vec::new();
    let mut lo = 0usize;
    for w in 0..world {
        // numpy's array_split: the first (len % world) halves one longer
        let size = row.len() / world + usize::from(w < row.len() % world);
        keys.clear();
        for (i, &v) in row.iter().enumerate().skip(lo).take(size) {
            keys.push(key(v, i as u32));
        }
        keys.sort_unstable_by(|a, b| b.cmp(a));
        for &kk in keys.iter().take(k.min(size)) {
            let id = 0xFFFF_FFFFu32 - (kk as u32);
            values.push(row[id as usize]);
            ids.push(id);
        }
        lo += size;
    }
}

/// Mirrors `golden_test.zig:308  fn checkSampling`.
fn check_sampling(lines: &str) {
    use base64::Engine as _;
    let mut picker = Picker::new(129280 * 2);
    let mut values: Vec<f32> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut rows = 0usize;
    let mut bad = 0usize;
    let mut fallbacks = 0usize;
    for line in lines.split('\n').filter(|l| !l.is_empty()) {
        let c: Value = serde_json::from_str(line).expect("sampling golden line");
        rows += 1;
        let b64 = c.get("logits").and_then(Value::as_str).expect("logits");
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("base64 logits");
        assert_eq!(raw.len() % 4, 0);
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|ch| f32::from_le_bytes(ch.try_into().expect("4 bytes")))
            .collect();
        let world = c.get("world").and_then(Value::as_u64).expect("world") as usize;
        let count = c.get("count").and_then(Value::as_u64).expect("count") as usize;
        let sv = c.get("sampling").expect("sampling");
        let s: Option<Sampling> = if sv.is_array() {
            let a = sv.as_array().expect("array");
            Some(Sampling {
                seed: a[0]
                    .as_u64()
                    .or_else(|| a[0].as_i64().map(|x| x as u64))
                    .expect("seed"),
                temperature: a[1].as_f64().expect("temperature"),
                top_k: a[2].as_u64().expect("top_k") as u32,
                top_p: a[3].as_f64().expect("top_p"),
                min_p: a[4].as_f64().expect("min_p"),
            })
        } else {
            None
        };
        let position = c.get("position").and_then(Value::as_u64).expect("position");
        assert_eq!(
            count as u32,
            candidate_count(s.as_ref(), logits.len() as u32, NUCLEUS_COUNT)
        );
        let stats: Vec<[f64; 2]> = c
            .get("stats")
            .and_then(Value::as_array)
            .expect("stats")
            .iter()
            .map(|st| {
                let a = st.as_array().expect("stat pair");
                [a[0].as_f64().expect("max"), a[1].as_f64().expect("sum")]
            })
            .collect();
        gather(&logits, world, count, &mut values, &mut ids);
        let mut got = picker.pick(
            Row {
                values: &values,
                ids: &ids,
                stats: &stats,
                count,
            },
            position,
            s.as_ref(),
        );
        let full = got == Pick::FullRow;
        if full {
            fallbacks += 1;
            gather(&logits, world, logits.len(), &mut values, &mut ids);
            got = picker.pick(
                Row {
                    values: &values,
                    ids: &ids,
                    stats: &[],
                    count: 0,
                },
                position,
                s.as_ref(),
            );
        }
        let want = c.get("token").and_then(Value::as_u64).expect("token") as u32;
        let want_full = c.get("full").and_then(Value::as_bool).expect("full");
        if got != Pick::Token(want) || full != want_full {
            bad += 1;
            if bad <= 5 {
                eprintln!(
                    "sampling row {}: want {want} (full {want_full}) got {got:?} (full {full}); vocab {} world {world} count {count} sampling {s:?}",
                    rows - 1,
                    logits.len()
                );
            }
        }
    }
    if bad > 0 || env("TF_DSV41_GOLDEN").is_some() {
        eprintln!(
            "sampling golden: {}/{} rows picked as the Python engine picks them ({fallbacks} nucleus rows on the whole row)",
            rows - bad,
            rows
        );
    }
    assert_eq!(bad, 0);
    // Port-added: the committed file is the whole recorded set.
    assert_eq!(rows, 240);
}

/// Mirrors `golden_test.zig:368  test "rows sample as the Python engine's host rule does (TF_DSV41_GOLDEN/sampling.jsonl)"`.
#[test]
fn env_sampling_golden_picks_as_python_engine() {
    let Some(data) = read_golden("sampling.jsonl") else {
        return;
    };
    let text = String::from_utf8(data).expect("utf8 golden");
    check_sampling(&text);
}

/// Mirrors `golden_test.zig:374  test "rows sample as the Python engine's host rule does (committed set)"`.
#[test]
fn committed_sampling_golden_picks_as_python_engine() {
    check_sampling(SAMPLING_GOLDEN);
}
