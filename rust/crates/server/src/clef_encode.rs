//! Clef's record encoder (Cloudflare `joint_schema_model.encode_record`): the
//! prompt and each question's spans.
//!
//! Port of `zig/src/server/clef_encode.zig` (203 lines). The record owns its
//! ids and option ids; question order follows the request's JSON map order.
//! One named value gap remains on the port's `serde_json::Value`: literals
//! beyond i64/u64 and NaN/Infinity (see `json_parse.rs`).

use crate::json::truthy;
use serde_json::{Map, Value};

pub const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
pub const PREFIX_TEXT: &str = "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n";
pub const SUFFIX_TEXT: &str = "\n<|im_end|>\n<|im_start|>assistant\n\u{ff5c}thinking\u{ff5c}\n\n\u{ff5c}/\u{ff5c}\n\nJOINT SCHEMA DECISIONS:";

/// Upstream: `clef_encode.zig:12  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Noul = 0,
    Choice = 1,
    Score = 2,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Score => "score",
        }
    }
    fn from_name(name: &str) -> Option<Kind> {
        match name {
            "noul" => Some(Kind::Noul),
            "choice" => Some(Kind::Choice),
            "score" => Some(Kind::Score),
            _ => None,
        }
    }
}

/// A question's criteria in the shape its type needs; the request's
/// validation builds them (`fields`).
///
/// Upstream: `clef_encode.zig:15  pub const Criteria`.
#[derive(Clone, Debug, PartialEq)]
pub enum Criteria {
    /// Overrides of the true and false descriptions; `None`: none.
    Noul(Option<Map<String, Value>>),
    /// Option id to description, in request order, not empty.
    Choice(Map<String, Value>),
    /// Level descriptions, not empty.
    Score(Vec<Value>),
}

impl Criteria {
    fn kind(&self) -> Kind {
        match self {
            Criteria::Noul(_) => Kind::Noul,
            Criteria::Choice(_) => Kind::Choice,
            Criteria::Score(_) => Kind::Score,
        }
    }
}

/// One question of a validated request, in request order.
///
/// Upstream: `clef_encode.zig:22  pub const Field`.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub id: String,
    /// As given; missing, null and "" fall back to the id.
    pub instructions: Option<Value>,
    pub criteria: Criteria,
}

impl Field {
    pub fn kind(&self) -> Kind {
        self.criteria.kind()
    }
}

/// Upstream: `clef_encode.zig:34  pub const Question`.
#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub id: String,
    pub kind: Kind,
    /// The rendered instruction's rows.
    pub span: [u32; 2],
    /// Each option's rendered semantics rows, in encoding order.
    pub options: Vec<[u32; 2]>,
    /// Encoding order: noul true then false, choice sorted, score by level.
    pub option_ids: Vec<String>,
}

/// Upstream: `clef_encode.zig:43  pub const Record`.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub ids: Vec<u32>,
    pub questions: Vec<Question>,
    /// The state's rows kept after truncation.
    pub state_rows: u32,
}

/// Upstream: `clef_encode.zig:49  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
    Template,
    SchemaTooLong,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// The fields of a request's `questions` object, or Invalid when a question
/// lacks its type's shape.
///
/// Upstream: `clef_encode.zig:52  pub fn fields`.
///
/// # Errors
/// `Invalid` for a non-object/empty questions map or a malformed question.
#[allow(clippy::result_unit_err)]
pub fn fields(questions: &Value) -> Result<Vec<Field>, ()> {
    let Some(object) = questions.as_object() else {
        return Err(());
    };
    if object.is_empty() {
        return Err(());
    }
    let mut out = Vec::with_capacity(object.len());
    for (id, q) in object {
        let Some(q) = q.as_object() else {
            return Err(());
        };
        let Some(kind) = q.get("type").and_then(Value::as_str).and_then(Kind::from_name) else {
            return Err(());
        };
        let c = q.get("criteria").unwrap_or(&Value::Null);
        let criteria = match kind {
            // `criteria.update(question.get("criteria") or {})`: any falsy
            // value overrides nothing
            Kind::Noul => {
                if let Some(map) = c.as_object() {
                    Criteria::Noul(Some(map.clone()))
                } else if truthy(c) {
                    return Err(());
                } else {
                    Criteria::Noul(None)
                }
            }
            Kind::Choice => match c.as_object() {
                Some(map) if !map.is_empty() => Criteria::Choice(map.clone()),
                _ => return Err(()),
            },
            Kind::Score => match c.as_array() {
                Some(list) if !list.is_empty() => Criteria::Score(list.clone()),
                _ => return Err(()),
            },
        };
        out.push(Field {
            id: id.clone(),
            instructions: q.get("instructions").cloned(),
            criteria,
        });
    }
    Ok(out)
}

/// `json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`,
/// a string as itself (Clef's `render`).
///
/// Upstream: `clef_encode.zig:74  pub fn render`.
pub fn render(v: &Value) -> String {
    if let Value::String(s) = v {
        return s.clone();
    }
    let mut out = String::new();
    dump(&mut out, v);
    out
}

fn dump(out: &mut String, v: &Value) {
    let opts = crate::json_write::Options {
        ascii: false,
        compact: true,
    };
    match v {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&crate::json_write::float_json(f));
            }
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                dump(out, item);
            }
            out.push(']');
        }
        Value::Object(obj) => {
            let mut idx: Vec<&String> = obj.keys().collect();
            // Python sorts str keys by code point, which is UTF-8 byte order.
            idx.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
            out.push('{');
            for (i, k) in idx.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&crate::json::quote(k.as_str(), &opts));
                out.push(':');
                dump(out, &obj[k.as_str()]);
            }
            out.push('}');
        }
        other => out.push_str(&crate::json_write::dumps_with(other, &opts)),
    }
}

/// Upstream: `clef_encode.zig:113  pub const Opt`.
#[derive(Clone, Debug, PartialEq)]
pub struct Opt {
    pub id: String,
    pub desc: Value,
}

/// `question_options`: noul's true then false (criteria may override them),
/// choice's ids sorted, score's levels.
///
/// Upstream: `clef_encode.zig:120  pub fn options`.
pub fn options(c: &Criteria) -> Vec<Opt> {
    match c {
        Criteria::Noul(given) => {
            let mut out = vec![
                Opt {
                    id: "true".into(),
                    desc: Value::String(
                        "The proposition is true or the answer is yes.".into(),
                    ),
                },
                Opt {
                    id: "false".into(),
                    desc: Value::String(
                        "The proposition is false or the answer is no.".into(),
                    ),
                },
            ];
            if let Some(o) = given {
                for x in &mut out {
                    if let Some(d) = o.get(&x.id) {
                        x.desc = d.clone();
                    }
                }
            }
            out
        }
        Criteria::Choice(o) => {
            let mut out: Vec<Opt> = o
                .iter()
                .map(|(k, d)| Opt {
                    id: k.clone(),
                    desc: d.clone(),
                })
                .collect();
            out.sort_by(|l, r| l.id.as_bytes().cmp(r.id.as_bytes()));
            out
        }
        Criteria::Score(levels) => levels
            .iter()
            .enumerate()
            .map(|(i, d)| Opt {
                id: i.to_string(),
                desc: d.clone(),
            })
            .collect(),
    }
}

/// The tokenizer operations `encode` reads.
pub trait EncodeText {
    fn encode(&self, text: &str) -> Vec<u32>;
}

impl EncodeText for tensorfold_core::Tokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        tensorfold_core::Tokenizer::encode(self, text)
    }
}

impl EncodeText for crate::state::Text {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }
}

fn add<T: EncodeText + ?Sized>(text: &T, ids: &mut Vec<u32>, piece: &str) {
    ids.extend(text.encode(piece));
}

/// The prompt and spans of a validated record: each piece tokenized alone,
/// special-token text as its token.
///
/// Upstream: `clef_encode.zig:150  pub fn encode`.
///
/// # Errors
/// [`Error::SchemaTooLong`] when the fixed prompt alone exceeds `max_length`.
pub fn encode<T: EncodeText + ?Sized>(
    text: &T,
    state: &Value,
    record: &[Field],
    max_length: u32,
) -> Result<Record, Error> {
    let mut schema: Vec<u32> = Vec::new();
    add(text, &mut schema, "\n\nSCHEMA FIELDS:\n");
    let mut questions = Vec::with_capacity(record.len());
    for (qi, f) in record.iter().enumerate() {
        let head = format!(
            "\nFIELD {}\nID: {}\nTYPE: {}\nINSTRUCTION: ",
            qi + 1,
            f.id,
            f.kind().name()
        );
        add(text, &mut schema, &head);
        let q_start = schema.len() as u32;
        let empty = match f.instructions.as_ref() {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => s.is_empty(),
            Some(_) => false,
        };
        let instruction = if empty {
            f.id.clone()
        } else {
            render(f.instructions.as_ref().unwrap_or(&Value::Null))
        };
        add(text, &mut schema, &instruction);
        let q_end = schema.len() as u32;
        add(text, &mut schema, "\nALLOWED OPTIONS:\n");
        let opts = options(&f.criteria);
        let mut spans = Vec::with_capacity(opts.len());
        let mut names = Vec::with_capacity(opts.len());
        for (oi, o) in opts.iter().enumerate() {
            add(text, &mut schema, &format!("OPTION {}: ", oi + 1));
            let o_start = schema.len() as u32;
            let mut sem = Map::new();
            sem.insert("option_id".into(), Value::String(o.id.clone()));
            if !o.desc.is_null() {
                sem.insert("description".into(), o.desc.clone());
            }
            add(text, &mut schema, &render(&Value::Object(sem)));
            spans.push([o_start, schema.len() as u32]);
            names.push(o.id.clone());
            add(text, &mut schema, "\n");
        }
        add(text, &mut schema, "END FIELD\n");
        questions.push(Question {
            id: f.id.clone(),
            kind: f.kind(),
            span: [q_start, q_end],
            options: spans,
            option_ids: names,
        });
    }
    let mut prefix: Vec<u32> = Vec::new();
    add(text, &mut prefix, PREFIX_TEXT);
    let mut suffix: Vec<u32> = Vec::new();
    add(text, &mut suffix, SUFFIX_TEXT);
    let mut state_ids: Vec<u32> = Vec::new();
    add(text, &mut state_ids, &render(state));
    let fixed = prefix.len() + schema.len() + suffix.len();
    if fixed > max_length as usize {
        return Err(Error::SchemaTooLong);
    }
    let keep = state_ids.len().min(max_length as usize - fixed);
    let offset = (prefix.len() + keep) as u32;
    for q in &mut questions {
        q.span = [q.span[0] + offset, q.span[1] + offset];
        for option in &mut q.options {
            *option = [option[0] + offset, option[1] + offset];
        }
    }
    let mut ids = Vec::with_capacity(prefix.len() + keep + schema.len() + suffix.len());
    ids.extend_from_slice(&prefix);
    ids.extend_from_slice(&state_ids[..keep]);
    ids.extend_from_slice(&schema);
    ids.extend_from_slice(&suffix);
    Ok(Record {
        ids,
        questions,
        state_rows: keep as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Greedy longest match over `table` (ids from 256), else one id per
    /// byte; ": {" and "\n\n" merge across pieces.
    struct Tiny;

    const TABLE: [&str; 8] = [
        "<|im_start|>",
        "<|im_end|>",
        " thinking",
        "</think>",
        "\n\n",
        ": {",
        "OPTION",
        "FIELD",
    ];

    impl EncodeText for Tiny {
        fn encode(&self, input: &str) -> Vec<u32> {
            let bytes = input.as_bytes();
            let mut ids = Vec::new();
            let mut i = 0usize;
            while i < bytes.len() {
                let mut best: Option<usize> = None;
                for (j, t) in TABLE.iter().enumerate() {
                    if input.as_bytes()[i..].starts_with(t.as_bytes())
                        && best.is_none_or(|b| t.len() > TABLE[b].len())
                    {
                        best = Some(j);
                    }
                }
                if let Some(j) = best {
                    ids.push(256 + j as u32);
                    i += TABLE[j].len();
                } else {
                    ids.push(u32::from(bytes[i]));
                    i += 1;
                }
            }
            ids
        }
    }

    fn spelled(ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            if id >= 256 {
                out.extend_from_slice(TABLE[(id - 256) as usize].as_bytes());
            } else {
                out.push(u8::try_from(id).unwrap());
            }
        }
        String::from_utf8(out).unwrap()
    }

    fn parse(text: &str) -> Value {
        crate::json_parse::parse_text(text.as_bytes()).expect("json")
    }

    fn encode_body(body: &str, max_length: u32) -> Result<Record, Error> {
        let v = parse(body);
        let fields = fields(v.get("questions").expect("questions")).map_err(|()| Error::Template)?;
        encode(&Tiny, v.get("state").expect("state"), &fields, max_length)
    }

    fn instruction(r: &Record, q: usize) -> String {
        let span = r.questions[q].span;
        spelled(&r.ids[span[0] as usize..span[1] as usize])
    }

    fn option(r: &Record, q: usize, o: usize) -> String {
        let span = r.questions[q].options[o];
        spelled(&r.ids[span[0] as usize..span[1] as usize])
    }

    /// Mirrors `clef_encode_test.zig:52`.
    #[test]
    fn clef_render_is_json_dumps_with_sorted_keys_compact_separators_and_text_as_itself() {
        let parsed = parse(
            "{\"b\":[1,2.5,1e20,-0.0,true,null],\"a\":\"caf\\u00e9 \\\"q\\\"\\n\",\"\\u00e9\":{\"z\":1,\"y\":0.1}}",
        );
        assert_eq!(
            render(&parsed),
            "{\"a\":\"café \\\"q\\\"\\n\",\"b\":[1,2.5,1e+20,-0.0,true,null],\"é\":{\"y\":0.1,\"z\":1}}"
        );
        assert_eq!(render(&Value::String("plain text".into())), "plain text");
        // control characters escape, DEL and non-ASCII stay raw, floats as Python repr
        let odd = parse("[\"\\u0001\\u007f\\t\\ud83d\\ude00\",1e20,-0.0,1e-5,{}]");
        assert_eq!(
            render(&odd),
            "[\"\\u0001\x7f\\t\u{1F600}\",1e+20,-0.0,1e-05,{}]"
        );
        // more keys than any fixed buffer: sorted in one pass
        let mut many = String::from("{");
        for i in 0..100 {
            if i > 0 {
                many.push(',');
            }
            many.push_str(&format!("\"k{i:03}\":{}", 99 - i));
        }
        many.push('}');
        let sorted = render(&parse(&many));
        assert!(sorted.starts_with("{\"k000\":99,\"k001\":98,"));
        assert!(sorted.ends_with("\"k099\":0}"));
    }

    /// Mirrors `clef_encode_test.zig:82`.
    #[test]
    fn clef_the_prompt_is_prefix_state_numbered_fields_and_suffix_and_the_spans_hold_the_rendered_pieces() {
        let body = "{\"state\":\"S\",\"questions\":{\"q1\":{\"type\":\"noul\",\"instructions\":\"Is it?\"},\"q2\":{\"type\":\"choice\",\"instructions\":{\"b\":1,\"a\":\"x\"},\"criteria\":{\"y\":\"Why\",\"x\":null}}}}";
        let r = encode_body(body, 16384).unwrap();
        let want = format!(
            "{}S\n\nSCHEMA FIELDS:\n\nFIELD 1\nID: q1\nTYPE: noul\nINSTRUCTION: Is it?\nALLOWED OPTIONS:\nOPTION 1: {{\"description\":\"The proposition is true or the answer is yes.\",\"option_id\":\"true\"}}\nOPTION 2: {{\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}}\nEND FIELD\n\nFIELD 2\nID: q2\nTYPE: choice\nINSTRUCTION: {{\"a\":\"x\",\"b\":1}}\nALLOWED OPTIONS:\nOPTION 1: {{\"option_id\":\"x\"}}\nOPTION 2: {{\"description\":\"Why\",\"option_id\":\"y\"}}\nEND FIELD\n{}",
            PREFIX_TEXT, SUFFIX_TEXT
        );
        assert_eq!(spelled(&r.ids), want);
        assert_eq!(instruction(&r, 0), "Is it?");
        assert_eq!(instruction(&r, 1), "{\"a\":\"x\",\"b\":1}");
        assert_eq!(option(&r, 1, 0), "{\"option_id\":\"x\"}");
        assert_eq!(
            option(&r, 1, 1),
            "{\"description\":\"Why\",\"option_id\":\"y\"}"
        );
        assert_eq!(r.questions[0].kind, Kind::Noul);
        assert_eq!(r.questions[1].kind, Kind::Choice);
        assert_eq!(r.state_rows, 1);
        let whole = Tiny.encode(&want);
        assert!(whole.len() < r.ids.len());
    }

    /// Mirrors `clef_encode_test.zig:115`.
    #[test]
    fn clef_options_in_encoding_order_noul_true_then_false_choice_ids_by_code_point_score_levels_by_index() {
        let body = "{\"state\":\"\",\"questions\":{\"c\":{\"type\":\"choice\",\"criteria\":{\"b\":\"B\",\"\\u00e9\":\"E\",\"a\":\"a\",\"B\":\"b\",\"10\":\"ten\",\"9\":\"nine\"}},\"n\":{\"type\":\"noul\",\"criteria\":{\"false\":\"F\",\"maybe\":\"ignored\",\"true\":\"T\"}},\"s\":{\"type\":\"score\",\"criteria\":[\"low\",\"mid\",\"high\"]}}}";
        let r = encode_body(body, 16384).unwrap();
        let ids: [&[&str]; 3] = [
            &["10", "9", "B", "a", "b", "é"],
            &["true", "false"],
            &["0", "1", "2"],
        ];
        for (want, q) in ids.iter().zip(r.questions.iter()) {
            assert_eq!(want.len(), q.option_ids.len());
            for (w, got) in want.iter().zip(q.option_ids.iter()) {
                assert_eq!(*w, got);
            }
        }
        assert_eq!(
            option(&r, 0, 5),
            "{\"description\":\"E\",\"option_id\":\"é\"}"
        );
        assert_eq!(
            option(&r, 1, 0),
            "{\"description\":\"T\",\"option_id\":\"true\"}"
        );
        assert_eq!(
            option(&r, 1, 1),
            "{\"description\":\"F\",\"option_id\":\"false\"}"
        );
        assert_eq!(
            option(&r, 2, 2),
            "{\"description\":\"high\",\"option_id\":\"2\"}"
        );
        assert_eq!(r.state_rows, 0);
    }

    /// Mirrors `clef_encode_test.zig:134`.
    #[test]
    fn clef_instructions_fall_back_to_the_id_only_when_missing_null_or_empty_other_falsy_values_render() {
        let body = "{\"state\":\"x\",\"questions\":{\"missing\":{\"type\":\"noul\"},\"null\":{\"type\":\"noul\",\"instructions\":null},\"empty\":{\"type\":\"noul\",\"instructions\":\"\"},\"false\":{\"type\":\"noul\",\"instructions\":false},\"zero\":{\"type\":\"noul\",\"instructions\":0},\"list\":{\"type\":\"noul\",\"instructions\":[]},\"dict\":{\"type\":\"noul\",\"instructions\":{}},\"space\":{\"type\":\"noul\",\"instructions\":\" \"}}}";
        let r = encode_body(body, 16384).unwrap();
        let want = ["missing", "null", "empty", "false", "0", "[]", "{}", " "];
        for (i, w) in want.iter().enumerate() {
            assert_eq!(instruction(&r, i), *w);
        }
    }

    /// Mirrors `clef_encode_test.zig:146`.
    #[test]
    fn clef_a_null_description_drops_its_key_for_choice_noul_overrides_and_score_levels() {
        let body = "{\"state\":\"x\",\"questions\":{\"c\":{\"type\":\"choice\",\"criteria\":{\"a\":null,\"b\":false}},\"n\":{\"type\":\"noul\",\"criteria\":{\"true\":null}},\"s\":{\"type\":\"score\",\"criteria\":[null,0]}}}";
        let r = encode_body(body, 16384).unwrap();
        assert_eq!(option(&r, 0, 0), "{\"option_id\":\"a\"}");
        assert_eq!(
            option(&r, 0, 1),
            "{\"description\":false,\"option_id\":\"b\"}"
        );
        assert_eq!(option(&r, 1, 0), "{\"option_id\":\"true\"}");
        assert_eq!(
            option(&r, 1, 1),
            "{\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}"
        );
        assert_eq!(option(&r, 2, 0), "{\"option_id\":\"0\"}");
        assert_eq!(
            option(&r, 2, 1),
            "{\"description\":0,\"option_id\":\"1\"}"
        );
    }

    /// Mirrors `clef_encode_test.zig:158`.
    #[test]
    fn clef_fields_and_options_are_numbered_from_1_in_order() {
        let body = "{\"state\":\"x\",\"questions\":{\"z\":{\"type\":\"score\",\"criteria\":[\"a\",\"b\",\"c\"]},\"a\":{\"type\":\"noul\"},\"m\":{\"type\":\"noul\"}}}";
        let prompt = spelled(&encode_body(body, 16384).unwrap().ids);
        for w in [
            "\nFIELD 1\nID: z\n",
            "\nFIELD 2\nID: a\n",
            "\nFIELD 3\nID: m\n",
            "OPTION 3: {\"description\":\"c\"",
        ] {
            assert!(prompt.contains(w), "missing {w:?} in {prompt:?}");
        }
        assert!(!prompt.contains("FIELD 0") && !prompt.contains("OPTION 0"));
        assert!(!prompt.contains("OPTION 4"));
    }

    /// Mirrors `clef_encode_test.zig:168`.
    #[test]
    fn clef_the_state_is_cut_from_its_tail_to_fit_a_fixed_part_past_the_limit_is_refused() {
        let body = "{\"state\":\"abcdef\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"I\"}}}";
        let full = encode_body(body, 16384).unwrap();
        assert_eq!(full.state_rows, 6);
        let fixed = full.ids.len() as u32 - 6;
        let at = encode_body(body, fixed).unwrap();
        assert_eq!(at.state_rows, 0);
        assert_eq!(at.ids.len(), fixed as usize);
        let over = encode_body(body, fixed + 1).unwrap();
        assert_eq!(over.state_rows, 1);
        let prefix = Tiny.encode(PREFIX_TEXT).len();
        assert_eq!(
            spelled(&over.ids[prefix..prefix + 1]),
            "a"
        );
        assert_eq!(
            full.questions[0].span[0] - 5,
            over.questions[0].span[0]
        );
        assert_eq!(
            full.questions[0].options[1][1] - 5,
            over.questions[0].options[1][1]
        );
        assert_eq!(instruction(&over, 0), "I");
        assert_eq!(encode_body(body, fixed - 1), Err(Error::SchemaTooLong));
        let exact = encode_body(body, fixed + 6).unwrap();
        assert_eq!(full.ids, exact.ids);
    }

    /// Mirrors `clef_encode_test.zig:188`.
    #[test]
    fn clef_a_unicode_state_stays_raw_as_text_or_inside_json_control_characters_escape() {
        let text_state = "{\"state\":\"na\\u00efve \\u6771\\u4eac \\ud83d\\ude00 e\\u0301\",\"questions\":{\"q\":{\"type\":\"noul\"}}}";
        let r = encode_body(text_state, 16384).unwrap();
        let prefix = Tiny.encode(PREFIX_TEXT).len();
        assert_eq!(
            spelled(&r.ids[prefix..prefix + r.state_rows as usize]),
            "naïve 東京 \u{1F600} e\u{301}"
        );
        let json_state = "{\"state\":{\"k\\u00e9\":\"\\u0001\\u6771\"},\"questions\":{\"q\":{\"type\":\"noul\"}}}";
        let j = encode_body(json_state, 16384).unwrap();
        assert_eq!(
            spelled(&j.ids[prefix..prefix + j.state_rows as usize]),
            "{\"ké\":\"\\u0001東\"}"
        );
    }

    /// Mirrors `clef_encode_test.zig:202`.
    #[test]
    fn clef_fields_keeps_request_order_and_refuses_criteria_of_the_wrong_shape() {
        let ok = parse("{\"b\":{\"type\":\"noul\",\"criteria\":[]},\"a\":{\"type\":\"noul\",\"criteria\":false}}");
        let f = fields(&ok).unwrap();
        assert_eq!(f[0].id, "b");
        assert!(matches!(f[0].criteria, Criteria::Noul(None)));
        assert!(matches!(f[1].criteria, Criteria::Noul(None)));
        for bad in [
            "{}",
            "[]",
            "{\"q\":1}",
            "{\"q\":{\"type\":\"maybe\"}}",
            "{\"q\":{\"type\":\"choice\"}}",
            "{\"q\":{\"type\":\"choice\",\"criteria\":{}}}",
            "{\"q\":{\"type\":\"choice\",\"criteria\":[1]}}",
            "{\"q\":{\"type\":\"score\",\"criteria\":[]}}",
            "{\"q\":{\"type\":\"score\",\"criteria\":{}}}",
            "{\"q\":{\"type\":\"noul\",\"criteria\":[[\"true\",\"x\"]]}}",
            "{\"q\":{\"type\":1}}",
        ] {
            assert_eq!(fields(&parse(bad)), Err(()), "{bad}");
        }
    }

    /// Port-added: a `Value` built programmatically renders sorted keys, and
    /// `json!` object fields stay request-ordered for `fields`.
    #[test]
    fn clef_render_sorts_programmatic_objects_and_fields_follows_json_order() {
        let mut obj = Map::new();
        obj.insert("z".into(), json!(1));
        obj.insert("a".into(), json!(2));
        assert_eq!(render(&Value::Object(obj)), "{\"a\":2,\"z\":1}");
        let q = json!({"m": {"type": "noul"}, "a": {"type": "score", "criteria": [1, 2]}});
        let f = fields(&q).unwrap();
        assert_eq!(f[0].id, "m");
        assert_eq!(f[1].id, "a");
    }
}
