//! /v1/systemone: llama-server's System One request, its options read at
//! single-token forms through the engine.
//!
//! Port of `zig/src/server/systemone.zig` (472 lines) and its four
//! `systemone_test.zig` walks: state and picture shaping, question criteria,
//! single-token option codes, the packed `decide` path or a `score` pass a
//! question, and the published JSON reply.

use crate::errors::Refused;
use crate::state::AppState;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const BOS: &str = "<|startoftext|>";
const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];
const MEDIA: [&str; 4] = ["input_audio", "audio", "video_url", "video"];
const MAX_PICTURES: usize = 4;

/// A server without pictures: its checkpoint has no tower, or it started
/// without --vision (core's gate).
///
/// Upstream: `systemone.zig:62  pub const no_pictures`.
pub const NO_PICTURES: &str =
    "this server reads no pictures: start it with --vision on a checkpoint with a vision tower";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Noul,
    Choice,
    Score,
}

struct Question {
    id: String,
    kind: Kind,
    instructions: String,
    keys: Vec<String>,
    /// choice descriptions; noul: the true and false descriptions
    texts: Vec<Option<Value>>,
}

#[derive(Clone, Debug)]
struct Code {
    text: String,
    id: u32,
}

struct Seen {
    urls: Vec<String>,
    state: Value,
}

/// Python's ``v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)``.
fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => crate::json_write::dumps_with(
            v,
            &crate::json_write::Options {
                ascii: false,
                compact: false,
            },
        ),
    }
}

fn write_indented(out: &mut String, v: &Value, level: usize) {
    use std::fmt::Write as _;
    let pad = |out: &mut String, n: usize| {
        for _ in 0..n {
            out.push(' ');
        }
    };
    match v {
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                out.push_str(if i > 0 { ",\n" } else { "\n" });
                pad(out, 2 * (level + 1));
                write_indented(out, item, level + 1);
            }
            out.push('\n');
            pad(out, 2 * level);
            out.push(']');
        }
        Value::Object(obj) => {
            if obj.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, item)) in obj.iter().enumerate() {
                out.push_str(if i > 0 { ",\n" } else { "\n" });
                pad(out, 2 * (level + 1));
                out.push_str(&crate::json_write::dumps_with(
                    &Value::String(k.clone()),
                    &crate::json_write::Options {
                        ascii: false,
                        compact: true,
                    },
                ));
                out.push_str(": ");
                write_indented(out, item, level + 1);
            }
            out.push('\n');
            pad(out, 2 * level);
            out.push('}');
        }
        _ => {
            let _ = write!(
                out,
                "{}",
                crate::json_write::dumps_with(
                    v,
                    &crate::json_write::Options {
                        ascii: false,
                        compact: true,
                    },
                )
            );
        }
    }
}

fn prefix(state: &Value, head: bool) -> String {
    let mut out = String::new();
    if head {
        out.push_str(BOS);
        out.push_str(IM_START);
        out.push_str("user\n");
    }
    match state {
        Value::Null => {}
        Value::String(s) => out.push_str(s),
        other => write_indented(&mut out, other, 0),
    }
    if state != &Value::Null {
        out.push_str("\n\n\nQUESTION:\n");
    }
    out
}

fn url(v: &Value) -> Result<String, Refused> {
    match v {
        Value::String(s) if !s.is_empty() => Ok(s.clone()),
        _ => Err(Refused::request(
            "image_url must contain a non-empty url string",
        )),
    }
}

/// The pictures (files, images, then the state's image parts) and the state
/// without them; other media refused.
///
/// Upstream: `systemone.zig:132  fn pictures`.
fn pictures(body: &Value, state: &Value) -> Result<Seen, Refused> {
    let mut urls: Vec<String> = Vec::new();
    for key in ["files", "images"] {
        let Some(v) = body.get(key) else { continue };
        match v {
            Value::Null => {}
            Value::Array(items) => {
                for item in items {
                    urls.push(url(item)?);
                }
            }
            _ => {
                return Err(Refused::request(format!(
                    "{key} must be an array of data URLs"
                )))
            }
        }
    }
    if body.get("videos").is_some_and(crate::pyrepr::truthy) {
        return Err(Refused::request("videos are not supported"));
    }
    let messages: &Value = match state {
        Value::Object(o) => o.get("messages").unwrap_or(&Value::Null),
        other => other,
    };
    let mut kept_state = state.clone();
    if let Value::Array(list) = messages {
        if !list.is_empty() {
            let mut kept: Vec<Value> = Vec::with_capacity(list.len());
            for message in list {
                let mut out = message.clone();
                let content = match message {
                    Value::Object(o) => o.get("content").unwrap_or(&Value::Null),
                    _ => &Value::Null,
                };
                let Value::Array(parts) = content else {
                    kept.push(out);
                    continue;
                };
                let mut kept_parts: Vec<Value> = Vec::new();
                for part in parts {
                    let kind = match part {
                        Value::Object(o) => o.get("type").unwrap_or(&Value::Null),
                        _ => &Value::Null,
                    };
                    if kind.as_str() == Some("image_url") {
                        let u = part.get("image_url").unwrap_or(&Value::Null);
                        let raw = match u {
                            Value::Object(o) => o.get("url").unwrap_or(&Value::Null),
                            other => other,
                        };
                        urls.push(url(raw)?);
                        continue;
                    }
                    if let Some(k) = kind.as_str() {
                        if MEDIA.contains(&k) {
                            return Err(Refused::request(format!(
                                "{k} is not supported: a decision state takes images"
                            )));
                        }
                    }
                    kept_parts.push(part.clone());
                }
                if let Value::Object(o) = message {
                    let mut copy = Map::new();
                    for (k, v) in o {
                        if k == "content" {
                            copy.insert(k.clone(), Value::Array(kept_parts.clone()));
                        } else {
                            copy.insert(k.clone(), v.clone());
                        }
                    }
                    out = Value::Object(copy);
                }
                kept.push(out);
            }
            if let Value::Object(o) = state {
                let mut copy = Map::new();
                for (k, v) in o {
                    if k == "messages" {
                        copy.insert(k.clone(), Value::Array(kept.clone()));
                    } else {
                        copy.insert(k.clone(), v.clone());
                    }
                }
                kept_state = Value::Object(copy);
            } else {
                kept_state = Value::Array(kept);
            }
        }
    }
    if urls.len() > MAX_PICTURES {
        return Err(Refused::request(format!(
            "at most {MAX_PICTURES} pictures a request"
        )));
    }
    Ok(Seen {
        urls,
        state: kept_state,
    })
}

fn parse_question(id: &str, raw: &Value) -> Result<Question, Refused> {
    let Some(obj) = raw.as_object() else {
        return Err(Refused::request(
            "a question is an object with type, instructions and criteria",
        ));
    };
    let default_kind = json!("choice");
    let kind_v = obj.get("type").unwrap_or(&default_kind);
    let instr_v = obj.get("instructions").unwrap_or(&Value::Null);
    if instr_v.is_null() {
        return Err(Refused::request(
            "a question needs instructions (llama-server's System One requires them)",
        ));
    }
    let instructions = text(instr_v);
    let crit = obj.get("criteria").unwrap_or(&Value::Null);
    let kind = match kind_v.as_str() {
        Some("noul") => Kind::Noul,
        Some("choice") => Kind::Choice,
        Some("score") => Kind::Score,
        _ => {
            return Err(Refused::request(format!(
                "unknown question type {}: choose noul, choice or score",
                crate::pyrepr::repr(kind_v)
            )))
        }
    };
    let mut q = Question {
        id: id.to_string(),
        kind,
        instructions,
        keys: Vec::new(),
        texts: Vec::new(),
    };
    match kind {
        Kind::Noul => {
            if crit.is_null() {
                return Ok(q);
            }
            let Some(c) = crit.as_object() else {
                return Err(Refused::request(
                    "noul criteria is an object with true and false",
                ));
            };
            q.keys = vec!["true".into(), "false".into()];
            q.texts = vec![c.get("true").cloned(), c.get("false").cloned()];
        }
        Kind::Score => {
            let Some(list) = crit.as_array() else {
                return Err(Refused::request(
                    "score criteria is a list of 2 to 10 levels, lowest first",
                ));
            };
            if list.len() < 2 || list.len() > 10 {
                return Err(Refused::request(
                    "score criteria is a list of 2 to 10 levels, lowest first",
                ));
            }
            q.keys = list.iter().map(text).collect();
        }
        Kind::Choice => {
            let Some(c) = crit.as_object() else {
                return Err(Refused::request(
                    "choice criteria is a non-empty object of option: description",
                ));
            };
            if c.is_empty() {
                return Err(Refused::request(
                    "choice criteria is a non-empty object of option: description",
                ));
            }
            for (k, v) in c {
                q.keys.push(k.clone());
                q.texts.push(Some(v.clone()));
            }
        }
    }
    Ok(q)
}

/// Prompt pieces and readout tokens for the served tokenizer.
///
/// Upstream: `systemone.zig:219  const Format`.
struct Format<'a> {
    text: &'a crate::Text,
    one: HashMap<String, Option<u32>>,
}

impl Format<'_> {
    fn encode(&self, s: &str) -> Result<Vec<u32>, Refused> {
        Ok(self.text.tokenizer.encode(s))
    }

    /// The token `s` is when it is exactly one.
    fn single(&mut self, s: &str) -> Result<Option<u32>, Refused> {
        if let Some(hit) = self.one.get(s) {
            return Ok(*hit);
        }
        let ids = self.encode(s)?;
        let id = if ids.len() == 1 { Some(ids[0]) } else { None };
        self.one.insert(s.to_string(), id);
        Ok(id)
    }

    /// A distinct single-token code per option: single letters as given, else
    /// A.. (00.. past 26), else the pool's next.
    fn codes(&mut self, keys: &[String]) -> Result<Vec<Code>, Refused> {
        let letters = keys.iter().all(|k| {
            let s = crate::reply_text::py_strip(k);
            s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic()
        });
        let mut out = Vec::with_capacity(keys.len());
        let mut used: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (i, k) in keys.iter().enumerate() {
            let wanted = if letters {
                crate::reply_text::py_strip(k).to_string()
            } else if keys.len() <= 26 {
                ((b'A' + i as u8) as char).to_string()
            } else {
                format!("{i:02}")
            };
            let mut n = 0usize;
            let mut candidate = wanted;
            loop {
                if n > 0 {
                    candidate = pool(n - 1).ok_or_else(|| {
                        Refused::request(format!(
                            "no single-token code left for {} options",
                            keys.len()
                        ))
                    })?;
                }
                let Some(id) = self.single(&candidate)? else {
                    n += 1;
                    continue;
                };
                if used.contains(&id) {
                    n += 1;
                    continue;
                }
                used.insert(id);
                out.push(Code {
                    text: candidate,
                    id,
                });
                break;
            }
        }
        Ok(out)
    }

    /// Token ids an option is read at; an option scores its best form.
    fn readout(&mut self, q: &Question, codes: &[Code]) -> Result<Vec<Vec<u32>>, Refused> {
        match q.kind {
            Kind::Noul => {
                let yes = self.forms(&YES_FORMS.map(str::to_string))?;
                let no = self.forms(&NO_FORMS.map(str::to_string))?;
                if yes.is_empty() || no.is_empty() {
                    return Err(Refused::request(
                        "this tokenizer has no single-token yes/no, which a noul question is read at",
                    ));
                }
                Ok(vec![yes, no])
            }
            Kind::Score => {
                let mut groups = Vec::with_capacity(q.keys.len());
                for i in 0..q.keys.len() {
                    let forms = self.forms(&[i.to_string()])?;
                    if forms.is_empty() {
                        return Err(Refused::request(format!(
                            "a score with {} levels needs single-token digits",
                            q.keys.len()
                        )));
                    }
                    groups.push(forms);
                }
                Ok(groups)
            }
            Kind::Choice => {
                let mut groups = Vec::with_capacity(codes.len());
                for c in codes {
                    let extra = self.single(&format!(" {}", c.text))?;
                    let group = match extra {
                        Some(x) if x != c.id => vec![c.id, x],
                        _ => vec![c.id],
                    };
                    groups.push(group);
                }
                Ok(groups)
            }
        }
    }

    fn forms(&mut self, texts: &[String]) -> Result<Vec<u32>, Refused> {
        let mut seen: Vec<u32> = Vec::new();
        for t in texts {
            if let Some(id) = self.single(t)? {
                if !seen.contains(&id) {
                    seen.push(id);
                }
            }
        }
        Ok(seen)
    }
}

/// The pool's `i`th code: A-Z, 00-99, a-z, #0-#199, then AA-ZZ; null past its end.
///
/// Upstream: `systemone.zig:295  fn pool`.
fn pool(i: usize) -> Option<String> {
    if i < 26 {
        Some(((b'A' + i as u8) as char).to_string())
    } else if i < 126 {
        Some(format!("{:02}", i - 26))
    } else if i < 152 {
        Some(((b'a' + (i - 126) as u8) as char).to_string())
    } else if i < 352 {
        Some(format!("#{}", i - 152))
    } else if i < 352 + 676 {
        let n = i - 352;
        Some(format!(
            "{}{}",
            (b'A' + (n / 26) as u8) as char,
            (b'A' + (n % 26) as u8) as char
        ))
    } else {
        None
    }
}

fn suffix(q: &Question, codes: &[Code]) -> String {
    let mut out = String::new();
    out.push_str(&q.instructions);
    match q.kind {
        Kind::Choice => {
            out.push_str("\n\nOptions:\n");
            for (i, (c, key)) in codes.iter().zip(&q.keys).enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(&c.text);
                out.push(' ');
                let desc = q.texts.get(i).and_then(|t| t.as_ref());
                if let Some(d) = desc.filter(|d| crate::pyrepr::truthy(d)) {
                    out.push_str(&text(d));
                } else {
                    for ch in key.chars() {
                        out.push(if ch == '_' { ' ' } else { ch });
                    }
                }
            }
            out.push_str("\n\nReply with the option code only.");
        }
        Kind::Noul => {
            let any = q.texts.len() == 2
                && (q.texts[0].as_ref().is_some_and(|v| !v.is_null())
                    || q.texts[1].as_ref().is_some_and(|v| !v.is_null()));
            if any {
                for (name, t) in ["Yes", "No"].into_iter().zip(&q.texts) {
                    let shown = match t {
                        Some(v) if !v.is_null() => v.clone(),
                        _ => json!("None"),
                    };
                    out.push_str(&format!("\n{name}: {}", text(&shown)));
                }
            }
            out.push_str("\n\nReply with yes or no only.");
        }
        Kind::Score => {
            out.push_str("\n\n");
            for (i, name) in q.keys.iter().enumerate() {
                out.push_str(&format!("{}{i} {name}", if i > 0 { "\n" } else { "" }));
            }
            out.push_str(&format!(
                "\n\nReply with a single digit 0-{} only.",
                q.keys.len() - 1
            ));
        }
    }
    out.push_str(IM_END);
    out.push('\n');
    out.push_str(IM_START);
    out.push_str("assistant\n");
    out
}

fn answer(q: &Question, scores: &[f64]) -> Value {
    let mut peak = scores[0];
    for s in &scores[1..] {
        if *s > peak {
            peak = *s;
        }
    }
    let mut p = vec![0.0f64; scores.len()];
    let mut z = 0.0f64;
    for (s, x) in scores.iter().zip(p.iter_mut()) {
        *x = (*s - peak).exp();
        z += *x;
    }
    for x in p.iter_mut() {
        *x /= z;
    }
    let mut best = 0usize;
    for (i, x) in p.iter().enumerate() {
        if *x > p[best] {
            best = i;
        }
    }
    let mut o = Map::new();
    o.insert(
        "type".into(),
        json!(match q.kind {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Score => "score",
        }),
    );
    match q.kind {
        Kind::Noul => {
            o.insert("noul".into(), json!(p[0]));
        }
        Kind::Choice => {
            o.insert("choice".into(), json!(q.keys[best]));
            o.insert("confidence".into(), json!(p[best]));
            let mut probs = Map::new();
            for (k, x) in q.keys.iter().zip(&p) {
                probs.insert(k.clone(), json!(x));
            }
            o.insert("probabilities".into(), Value::Object(probs));
        }
        Kind::Score => {
            let mut expected = 0.0f64;
            for (i, x) in p.iter().enumerate() {
                expected += i as f64 * x;
            }
            o.insert("score".into(), json!(expected));
            o.insert("confidence".into(), json!(p[best]));
            let mut probs = Map::new();
            let mut legend = Map::new();
            for (i, (k, x)) in q.keys.iter().zip(&p).enumerate() {
                let name = i.to_string();
                probs.insert(name.clone(), json!(x));
                legend.insert(name, json!(k));
            }
            o.insert("probabilities".into(), Value::Object(probs));
            o.insert("legend".into(), Value::Object(legend));
        }
    }
    Value::Object(o)
}

/// Each question's option scores (its best form's logit): one packed pass
/// when the engine decides, else a pass each.
///
/// Upstream: `systemone.zig:387  fn scoreAll`.
fn score_all(
    state: &AppState,
    trunk: &[u32],
    head_len: usize,
    pictures: &[String],
    branches: &[Vec<u32>],
    groups: &[Vec<Vec<u32>>],
    read: &mut usize,
) -> Result<Vec<Vec<f64>>, Refused> {
    let Some(engine) = state.engine.as_ref() else {
        return Err(Refused::request(
            "decision scoring is not supported by this engine",
        ));
    };
    let mut labels: Vec<u32> = Vec::new();
    let mut counts: Vec<usize> = Vec::with_capacity(groups.len());
    for g in groups {
        let mut n = 0usize;
        for forms in g {
            labels.extend_from_slice(forms);
            n += forms.len();
        }
        counts.push(n);
    }
    let mut logits = vec![0.0f64; labels.len()];
    let picture_bytes: Vec<&[u8]> = pictures.iter().map(String::as_bytes).collect();
    let branch_refs: Vec<&[u32]> = branches.iter().map(Vec::as_slice).collect();
    let mut decided = false;
    {
        let mut d = tensorfold_engine::Decision {
            trunk,
            at: head_len,
            pictures: &picture_bytes,
            branches: &branch_refs,
            counts: &counts,
            labels: &labels,
            logits: &mut logits,
            read: 0,
            problem: String::new(),
        };
        match engine.decide(&mut d) {
            Ok(()) => {
                *read = d.read;
                decided = true;
            }
            Err(tensorfold_engine::DecideError::Refused) => {
                return Err(Refused::request(d.problem))
            }
            Err(tensorfold_engine::DecideError::Failed) => {
                return Err(Refused::server("decision scoring failed"))
            }
            Err(tensorfold_engine::DecideError::Unsupported) => {}
        }
    }
    if !decided {
        let mut at = 0usize;
        for (b, n) in branches.iter().zip(&counts) {
            let mut prompt = Vec::with_capacity(trunk.len() + b.len());
            prompt.extend_from_slice(trunk);
            prompt.extend_from_slice(b);
            match engine.score(
                &prompt,
                &labels[at..at + *n],
                &mut logits[at..at + *n],
                false,
            ) {
                Ok(_) => {}
                Err(tensorfold_engine::ScoreError::Unsupported) => {
                    return Err(Refused::request(
                        "decision scoring is not supported by this engine",
                    ))
                }
                Err(tensorfold_engine::ScoreError::Failed) => {
                    return Err(Refused::server("decision scoring failed"))
                }
            }
            at += *n;
        }
    }
    let mut out = Vec::with_capacity(groups.len());
    let mut at = 0usize;
    for g in groups {
        let mut scores = Vec::with_capacity(g.len());
        for forms in g {
            let mut best = logits[at];
            for x in &logits[at..at + forms.len()] {
                if *x > best {
                    best = *x;
                }
            }
            scores.push(best);
            at += forms.len();
        }
        out.push(scores);
    }
    Ok(out)
}

/// The answers to a System One body, or its refusal.
///
/// Upstream: `systemone.zig:65  pub fn reply`.
pub fn reply(state: &AppState, body: &Value) -> Result<Value, Refused> {
    let Some(text_arc) = state.text.as_ref() else {
        return Err(Refused::request(state.engineless_problem.clone()));
    };
    let Some(engine) = state.engine.as_ref() else {
        return Err(Refused::request(state.engineless_problem.clone()));
    };
    let info = engine.info();
    let Some(state_v) = body.get("state") else {
        return Err(Refused::request(
            "a request needs a state (null when the question is the whole state)",
        ));
    };
    let Some(raw_questions) = body.get("questions") else {
        return Err(Refused::request("a request needs questions"));
    };
    let seen = pictures(body, state_v)?;
    let Some(qobj) = raw_questions.as_object() else {
        return Err(Refused::request(
            "questions is a non-empty object of id: question",
        ));
    };
    if qobj.is_empty() {
        return Err(Refused::request(
            "questions is a non-empty object of id: question",
        ));
    }
    let mut questions: Vec<Question> = Vec::with_capacity(qobj.len());
    for (id, raw) in qobj {
        questions.push(parse_question(id, raw)?);
    }
    if !seen.urls.is_empty() && !info.pictures {
        return Err(Refused::request(NO_PICTURES));
    }

    let mut fmt = Format {
        text: text_arc,
        one: HashMap::new(),
    };
    // with pictures the head and the state are encoded apart, the pictures'
    // tokens between them (the processor's ids)
    let head = if !seen.urls.is_empty() {
        fmt.encode(&format!("{BOS}{IM_START}user\n"))?
    } else {
        Vec::new()
    };
    let trunk = if !seen.urls.is_empty() {
        let mut t = head.clone();
        t.extend(fmt.encode(&prefix(&seen.state, false))?);
        t
    } else {
        fmt.encode(&prefix(&seen.state, true))?
    };
    let mut codes: Vec<Vec<Code>> = Vec::with_capacity(questions.len());
    let mut branches: Vec<Vec<u32>> = Vec::with_capacity(questions.len());
    for q in &questions {
        let c = if q.kind == Kind::Choice {
            fmt.codes(&q.keys)?
        } else {
            Vec::new()
        };
        let b = fmt.encode(&suffix(q, &c))?;
        codes.push(c);
        branches.push(b);
    }
    let mut groups: Vec<Vec<Vec<u32>>> = Vec::with_capacity(questions.len());
    for (q, c) in questions.iter().zip(&codes) {
        groups.push(fmt.readout(q, c)?);
    }
    let window = info.context_window;
    let mut read = trunk.len();
    for b in &branches {
        if b.is_empty() {
            return Err(Refused::request(
                "each question needs a nonempty token sequence",
            ));
        }
        // with pictures the engine checks the expanded trunk
        if seen.urls.is_empty() && window > 0 && trunk.len() + b.len() > window as usize {
            return Err(Refused::context_length(format!(
                "a decision sequence exceeds the {window}-token context"
            )));
        }
        read += b.len();
    }
    let scores = score_all(
        state,
        &trunk,
        head.len(),
        &seen.urls,
        &branches,
        &groups,
        &mut read,
    )?;
    let mut answers = Map::new();
    for (q, s) in questions.iter().zip(&scores) {
        answers.insert(q.id.clone(), answer(q, s));
    }
    let mut usage = Map::new();
    usage.insert("input_tokens".into(), json!(read));
    usage.insert("output_tokens".into(), json!(0));
    let mut out = Map::new();
    out.insert("model".into(), json!(state.config.served_name));
    out.insert("answers".into(), Value::Object(answers));
    out.insert("usage".into(), Value::Object(usage));
    Ok(Value::Object(out))
}

/// POST /v1/systemone and /systemone.
pub async fn post(
    axum::extract::State(state): axum::extract::State<std::sync::Arc<AppState>>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    let gate = crate::request_gate::enter(
        &state,
        None,
        crate::load_ledger::RouteGroup::ChatCompletions,
        crate::request_gate::RouteKind {
            text: true,
            systemone: true,
            ..crate::request_gate::RouteKind::default()
        },
    );
    if let Some(refusal) = gate.refusal.clone() {
        return crate::request_gate::refuse_response(refusal, false);
    }
    let gate_held = gate.held;
    let result = tokio::task::block_in_place(|| {
        let _held = gate_held;
        if state.engine.is_none() || state.text.is_none() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": {"message": state.engineless_problem, "type": "engine_unavailable"}}),
            ));
        }
        let body = match crate::json_parse::parse(&body) {
            Ok(v) => v,
            Err(message) => {
                return Err((StatusCode::BAD_REQUEST, json!({"error": {"message": message}})))
            }
        };
        if state
            .engine_info
            .as_ref()
            .is_some_and(|i| i.readouts.is_some())
        {
            let limit = crate::clef_systemone::Limit {
                max_rows: crate::clef_systemone::MAX_LENGTH as u32,
                max_questions: crate::clef_systemone::MAX_QUESTIONS as u32,
                max_options: crate::clef_systemone::MAX_OPTIONS as u32,
            };
            return match crate::clef_systemone::validate(&body, limit) {
                Err((status, value)) => Err((
                    StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                    value,
                )),
                Ok(()) => Err((
                    StatusCode::NOT_IMPLEMENTED,
                    crate::errors::wrap_error(crate::errors::error_body(
                        &crate::errors::Refused::unimplemented(
                            "the readout head is not attached to this build",
                        ),
                        "body",
                    )),
                )),
            };
        }
        match reply(&state, &body) {
            Ok(payload) => Ok((StatusCode::OK, payload)),
            Err(refused) => {
                let status = if refused.kind == crate::errors::Kind::Server {
                    StatusCode::INTERNAL_SERVER_ERROR
                } else {
                    StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST)
                };
                let body = if refused.kind == crate::errors::Kind::ContextLength {
                    json!({"error": {
                        "message": refused.message,
                        "type": "invalid_request_error",
                        "param": null,
                        "code": "context_length_exceeded",
                    }})
                } else {
                    crate::errors::wrap_error(crate::errors::error_body(&refused, "input"))
                };
                Err((status, body))
            }
        }
    });
    match result {
        Ok((status, value)) => (status, crate::json_write::PythonJson(value)).into_response(),
        Err((status, value)) => (status, crate::json_write::PythonJson(value)).into_response(),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tensorfold_engine::{
        DecideError, Decision, Engine, EventSink, Info, Memory, Request, ScoreError, Status,
        SubmitError,
    };

    fn byte_level_chars() -> Vec<char> {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        cs
    }

    fn byte_level_char(b: u8) -> char {
        byte_level_chars()[b as usize]
    }

    fn byte_level_str(s: &str) -> String {
        s.bytes().map(byte_level_char).collect()
    }

    /// Greedy longest match over the Zig test's table (ids from 256), else
    /// the byte-level bytes: a BPE with the table's merges reproduces it.
    fn table_tokenizer() -> tensorfold_core::Tokenizer {
        let cs = byte_level_chars();
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            280,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let table = [
            "<|startoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "yes",
            "Yes",
            "no",
            "No",
            " A",
            " B",
            "AB",
        ];
        for (i, t) in table.iter().enumerate() {
            vocab.insert(byte_level_str(t), 256 + i as u32);
        }
        vocab.insert("ye".into(), 266);
        vocab.insert("Ye".into(), 267);
        let merges = vec![
            ("y".to_string(), "e".to_string()),
            ("Y".to_string(), "e".to_string()),
            ("ye".to_string(), "s".to_string()),
            ("Ye".to_string(), "s".to_string()),
            ("n".to_string(), "o".to_string()),
            ("N".to_string(), "o".to_string()),
            (byte_level_char(b' ').to_string(), "A".to_string()),
            (byte_level_char(b' ').to_string(), "B".to_string()),
            ("A".to_string(), "B".to_string()),
        ];
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .expect("the table vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        inner.add_special_tokens(&[
            tokenizers::AddedToken::from("<|startoftext|>", true),
            tokenizers::AddedToken::from("<|im_start|>", true),
            tokenizers::AddedToken::from("<|im_end|>", true),
        ]);
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn text() -> Arc<crate::Text> {
        let dir = std::env::temp_dir().join(format!(
            "tf-systemone-template-{}-{}",
            std::process::id(),
            crate::clock::now_ns()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        Arc::new(crate::Text::read(table_tokenizer(), template, vec![]))
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Hook {
        Decides,
        Score,
    }

    type SeenDecision = (Vec<u32>, usize, Vec<String>, usize);

    struct Head {
        text: Arc<crate::Text>,
        prompts: Mutex<Vec<String>>,
        window: u32,
        pictures: bool,
        hook: Hook,
        seen: Mutex<Option<SeenDecision>>,
    }

    impl Head {
        fn new(text: &Arc<crate::Text>, hook: Hook) -> Arc<Head> {
            Arc::new(Head {
                text: Arc::clone(text),
                prompts: Mutex::new(Vec::new()),
                window: 4096,
                pictures: false,
                hook,
                seen: Mutex::new(None),
            })
        }
        fn reset(&self) {
            self.prompts.lock().unwrap().clear();
            *self.seen.lock().unwrap() = None;
        }
        fn prompts(&self) -> Vec<String> {
            self.prompts.lock().unwrap().clone()
        }
        fn score_prompt(&self, prompt: &[u32], labels: &[u32], logits: &mut [f64]) -> Result<f64, ScoreError> {
            let text = self.text.tokenizer.decode(prompt);
            self.prompts.lock().unwrap().push(text);
            for (id, x) in labels.iter().zip(logits.iter_mut()) {
                *x = f64::from((id * 37) % 101) / 10.0;
            }
            Ok(0.0)
        }
    }

    impl Engine for Head {
        fn info(&self) -> Info {
            Info {
                context_window: self.window,
                pictures: self.pictures,
                ..Info::default()
            }
        }
        fn submit(
            &self,
            _id: tensorfold_engine::Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            Ok(())
        }
        fn cancel(&self, _id: tensorfold_engine::Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset: bool) -> Option<Memory> {
            None
        }
        fn score(
            &self,
            prompt: &[u32],
            labels: &[u32],
            logits: &mut [f64],
            _mass: bool,
        ) -> Result<f64, ScoreError> {
            if self.hook == Hook::Score {
                return self.score_prompt(prompt, labels, logits).map_err(|_| ScoreError::Failed);
            }
            Err(ScoreError::Unsupported)
        }
        fn decide(&self, d: &mut Decision<'_>) -> Result<(), DecideError> {
            if self.hook != Hook::Decides {
                return Err(DecideError::Unsupported);
            }
            *self.seen.lock().unwrap() = Some((
                d.trunk.to_vec(),
                d.at,
                d.pictures.iter().map(|p| String::from_utf8_lossy(p).into_owned()).collect(),
                d.read,
            ));
            let mut at = 0usize;
            d.read = d.trunk.len();
            for (b, n) in d.branches.iter().zip(d.counts.iter()) {
                let mut prompt = d.trunk.to_vec();
                prompt.extend_from_slice(b);
                self.score_prompt(
                    &prompt,
                    &d.labels[at..at + *n],
                    &mut d.logits[at..at + *n],
                )
                .map_err(|_| DecideError::Failed)?;
                at += *n;
                d.read += b.len();
            }
            Ok(())
        }
    }

    fn state_with(head: Arc<Head>, text: Arc<crate::Text>) -> Arc<AppState> {
        let mut config = crate::Config::new("m".into());
        config.model_ids = vec!["m".into()];
        config.enable_thinking = false;
        config.use_drafts = false;
        let engine: Arc<dyn Engine> = head;
        Arc::new(AppState::new(config).with_engine(engine, text))
    }

    fn expect_same(want: &Value, got: &Value) {
        match (want, got) {
            (Value::Number(w), Value::Number(g)) => {
                if w.is_f64() || g.is_f64() {
                    let (Some(w), Some(g)) = (w.as_f64(), g.as_f64()) else {
                        panic!("number {want} != {got}");
                    };
                    let diff = (w - g).abs();
                    assert!(
                        diff <= 1e-12 * w.abs().max(1.0),
                        "want {w} got {g}"
                    );
                } else {
                    assert_eq!(w, g);
                }
            }
            (Value::Object(w), Value::Object(g)) => {
                assert_eq!(w.len(), g.len(), "want {want} got {got}");
                for ((wk, wv), (gk, gv)) in w.iter().zip(g.iter()) {
                    assert_eq!(wk, gk);
                    expect_same(wv, gv);
                }
            }
            (Value::Array(w), Value::Array(g)) => {
                assert_eq!(w.len(), g.len());
                for (wv, gv) in w.iter().zip(g) {
                    expect_same(wv, gv);
                }
            }
            _ => assert_eq!(want, got),
        }
    }

    struct Golden(&'static str, &'static str, &'static [&'static str]);

    const ANSWERED: [Golden; 6] = [
        Golden(
            "{\"state\": \"I was charged twice, refund one.\", \"questions\": {\"refund\": {\"type\": \"noul\", \"instructions\": \"Is this a refund request?\"}}}",
            "{\"model\": \"m\", \"answers\": {\"refund\": {\"type\": \"noul\", \"noul\": 0.2689414213699951}}, \"usage\": {\"input_tokens\": 115, \"output_tokens\": 0}}",
            &["<|startoftext|><|im_start|>user\nI was charged twice, refund one.\n\n\nQUESTION:\nIs this a refund request?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n"],
        ),
        Golden(
            "{\"state\": null, \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"Is the sky green?\", \"criteria\": {\"true\": \"green\", \"false\": null}}}}",
            "{\"model\": \"m\", \"answers\": {\"q\": {\"type\": \"noul\", \"noul\": 0.2689414213699951}}, \"usage\": {\"input_tokens\": 78, \"output_tokens\": 0}}",
            &["<|startoftext|><|im_start|>user\nIs the sky green?\nYes: green\nNo: None\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n"],
        ),
        Golden(
            "{\"state\": {\"user\": \"Ana\", \"items\": [1, 2.5, true, null, {}], \"note\": \"café ☕\", \"empty\": []}, \"questions\": {\"mood\": {\"instructions\": \"Which mood?\", \"criteria\": {\"happy_now\": null, \"sad\": \"feeling low\", \"n\": {\"x\": 1}, \"zero\": 0}}, \"rate\": {\"type\": \"score\", \"instructions\": \"Rate it.\", \"criteria\": [\"bad\", \"ok\", {\"level\": \"good\"}]}}}",
            "{\"model\": \"m\", \"answers\": {\"mood\": {\"type\": \"choice\", \"choice\": \"zero\", \"confidence\": 0.6544767103154275, \"probabilities\": {\"happy_now\": 0.24076852645056343, \"sad\": 0.08857379096230497, \"n\": 0.01618097227170413, \"zero\": 0.6544767103154275}}, \"rate\": {\"type\": \"score\", \"score\": 0.9775308804049918, \"confidence\": 0.974293192524506, \"probabilities\": {\"0\": 0.02408796353525111, \"1\": 0.974293192524506, \"2\": 0.0016188439402429462}, \"legend\": {\"0\": \"bad\", \"1\": \"ok\", \"2\": \"{\\\"level\\\": \\\"good\\\"}\"}}}, \"usage\": {\"input_tokens\": 338, \"output_tokens\": 0}}",
            &[
                "<|startoftext|><|im_start|>user\n{\n  \"user\": \"Ana\",\n  \"items\": [\n    1,\n    2.5,\n    true,\n    null,\n    {}\n  ],\n  \"note\": \"café ☕\",\n  \"empty\": []\n}\n\n\nQUESTION:\nWhich mood?\n\nOptions:\nA happy now\nB feeling low\nC {\"x\": 1}\nD zero\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n",
                "<|startoftext|><|im_start|>user\n{\n  \"user\": \"Ana\",\n  \"items\": [\n    1,\n    2.5,\n    true,\n    null,\n    {}\n  ],\n  \"note\": \"café ☕\",\n  \"empty\": []\n}\n\n\nQUESTION:\nRate it.\n\n0 bad\n1 ok\n2 {\"level\": \"good\"}\n\nReply with a single digit 0-2 only.<|im_end|>\n<|im_start|>assistant\n",
            ],
        ),
        Golden(
            "{\"state\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"hi\"}]}], \"questions\": {\"letters\": {\"type\": \"choice\", \"instructions\": \"Pick.\", \"criteria\": {\"A\": \"first\", \"B\": \"second\", \"c\": null}}, \"dup\": {\"type\": \"choice\", \"instructions\": \"Pick.\", \"criteria\": {\"a\": \"x\", \" a\": \"y\"}}}}",
            "{\"model\": \"m\", \"answers\": {\"letters\": {\"type\": \"choice\", \"choice\": \"A\", \"confidence\": 0.7288809234577932, \"probabilities\": {\"A\": 0.7288809234577932, \"B\": 0.26814030680217804, \"c\": 0.002978769740028626}}, \"dup\": {\"type\": \"choice\", \"choice\": \" a\", \"confidence\": 0.9426758241011313, \"probabilities\": {\"a\": 0.05732417589886881, \" a\": 0.9426758241011313}}}, \"usage\": {\"input_tokens\": 288, \"output_tokens\": 0}}",
            &[
                "<|startoftext|><|im_start|>user\n[\n  {\n    \"role\": \"user\",\n    \"content\": [\n      {\n        \"type\": \"text\",\n        \"text\": \"hi\"\n      }\n    ]\n  }\n]\n\n\nQUESTION:\nPick.\n\nOptions:\nA first\nB second\nc c\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n",
                "<|startoftext|><|im_start|>user\n[\n  {\n    \"role\": \"user\",\n    \"content\": [\n      {\n        \"type\": \"text\",\n        \"text\": \"hi\"\n      }\n    ]\n  }\n]\n\n\nQUESTION:\nPick.\n\nOptions:\na x\nA y\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n",
            ],
        ),
        Golden(
            "{\"state\": \"many\", \"questions\": {\"big\": {\"type\": \"choice\", \"instructions\": \"Pick one.\", \"criteria\": {\"opt0\": null, \"opt1\": null, \"opt2\": null, \"opt3\": null, \"opt4\": null, \"opt5\": null, \"opt6\": null, \"opt7\": null, \"opt8\": null, \"opt9\": null, \"opt10\": null, \"opt11\": null, \"opt12\": null, \"opt13\": null, \"opt14\": null, \"opt15\": null, \"opt16\": null, \"opt17\": null, \"opt18\": null, \"opt19\": null, \"opt20\": null, \"opt21\": null, \"opt22\": null, \"opt23\": null, \"opt24\": null, \"opt25\": null, \"opt26\": null}}}}",
            "{\"model\": \"m\", \"answers\": {\"big\": {\"type\": \"choice\", \"choice\": \"opt25\", \"confidence\": 0.27603257025325034, \"probabilities\": {\"opt0\": 0.05573001478724626, \"opt1\": 0.02050192669640839, \"opt2\": 0.003745364218770724, \"opt3\": 0.15148988649592537, \"opt4\": 0.0002517091227195988, \"opt5\": 0.010180955496845168, \"opt6\": 1.6916240653643228e-05, \"opt7\": 0.0006842163343460532, \"opt8\": 0.02767470632342445, \"opt9\": 4.598310957463856e-05, \"opt10\": 0.0018598928283877349, \"opt11\": 0.07522765130690531, \"opt12\": 0.0001249950511727811, \"opt13\": 0.005055712878287677, \"opt14\": 0.20448995754521404, \"opt15\": 0.0003397717762502794, \"opt16\": 0.013742852446955769, \"opt17\": 2.2834536437395574e-05, \"opt18\": 0.000923595445204387, \"opt19\": 0.03735694607775379, \"opt20\": 6.207070545905834e-05, \"opt21\": 0.002510592715546627, \"opt22\": 0.10154670768988264, \"opt23\": 0.00016872567072899193, \"opt24\": 0.006824498557332045, \"opt25\": 0.27603257025325034, \"opt26\": 0.0033889456893167716}}}, \"usage\": {\"input_tokens\": 296, \"output_tokens\": 0}}",
            &["<|startoftext|><|im_start|>user\nmany\n\n\nQUESTION:\nPick one.\n\nOptions:\nA opt0\nB opt1\nC opt2\nD opt3\nE opt4\nF opt5\nG opt6\nH opt7\nI opt8\nJ opt9\nK opt10\nL opt11\nM opt12\nN opt13\nO opt14\nP opt15\nQ opt16\nR opt17\nS opt18\nT opt19\nU opt20\nV opt21\nW opt22\nX opt23\nY opt24\nZ opt25\na opt26\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n"],
        ),
        Golden(
            "{\"state\": 42, \"questions\": {\"n\": {\"type\": \"noul\", \"instructions\": \"Even?\", \"criteria\": {}}}}",
            "{\"model\": \"m\", \"answers\": {\"n\": {\"type\": \"noul\", \"noul\": 0.2689414213699951}}, \"usage\": {\"input_tokens\": 65, \"output_tokens\": 0}}",
            &["<|startoftext|><|im_start|>user\n42\n\n\nQUESTION:\nEven?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n"],
        ),
    ];

    /// Upstream: `systemone_test.zig:159  test "System One answers and prompts equal the goldens, packed or a pass a question"`.
    #[test]
    fn system_one_answers_and_prompts_equal_the_goldens_packed_or_a_pass_a_question() {
        let text = text();
        for hook in [Hook::Decides, Hook::Score] {
            let head = Head::new(&text, hook);
            let state = state_with(Arc::clone(&head), Arc::clone(&text));
            for Golden(body, want, prompts) in &ANSWERED {
                head.reset();
                let body: Value = serde_json::from_str(body).unwrap();
                let out = reply(&state, &body).expect("answered");
                let want: Value = serde_json::from_str(want).unwrap();
                expect_same(&want, &out);
                let got = head.prompts();
                assert_eq!(prompts.len(), got.len(), "{}", prompts.len());
                for (w, g) in prompts.iter().zip(&got) {
                    assert_eq!(*w, g);
                }
            }
        }
    }

    const REFUSED: [(&str, &str); 14] = [
        ("{\"questions\": {}}", "a request needs a state (null when the question is the whole state)"),
        ("{\"state\": \"x\"}", "a request needs questions"),
        ("{\"state\": \"x\", \"questions\": []}", "questions is a non-empty object of id: question"),
        ("{\"state\": \"x\", \"questions\": {}}", "questions is a non-empty object of id: question"),
        ("{\"state\": \"x\", \"questions\": {\"q\": 1}}", "a question is an object with type, instructions and criteria"),
        ("{\"state\": \"x\", \"questions\": {\"q\": {\"type\": \"noul\"}}}", "a question needs instructions (llama-server's System One requires them)"),
        ("{\"state\": \"x\", \"questions\": {\"q\": {\"type\": \"maybe\", \"instructions\": \"i\"}}}", "unknown question type 'maybe': choose noul, choice or score"),
        ("{\"state\": \"x\", \"questions\": {\"q\": {\"type\": null, \"instructions\": \"i\"}}}", "unknown question type None: choose noul, choice or score"),
        ("{\"state\": \"x\", \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"i\", \"criteria\": [1]}}}", "noul criteria is an object with true and false"),
        ("{\"state\": \"x\", \"questions\": {\"q\": {\"type\": \"score\", \"instructions\": \"i\", \"criteria\": [\"one\"]}}}", "score criteria is a list of 2 to 10 levels, lowest first"),
        ("{\"state\": \"x\", \"questions\": {\"q\": {\"type\": \"choice\", \"instructions\": \"i\", \"criteria\": {}}}}", "choice criteria is a non-empty object of option: description"),
        ("{\"state\": \"x\", \"images\": \"data:x\", \"questions\": {}}", "images must be an array of data URLs"),
        ("{\"state\": \"x\", \"videos\": [\"v\"], \"questions\": {}}", "videos are not supported"),
        ("{\"state\": [{\"role\": \"user\", \"content\": [{\"type\": \"input_audio\"}]}], \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"i\"}}}", "input_audio is not supported: a decision state takes images"),
    ];

    /// Upstream: `systemone_test.zig:181  test "System One refuses in the goldens' words, before any scoring"`.
    #[test]
    fn system_one_refuses_in_the_goldens_words_before_any_scoring() {
        let text = text();
        let head = Head::new(&text, Hook::Decides);
        let state = state_with(Arc::clone(&head), Arc::clone(&text));
        for (body, message) in REFUSED {
            let body: Value = serde_json::from_str(body).unwrap();
            let refused = reply(&state, &body).expect_err("refused");
            assert_eq!(refused.message, message);
        }
        let pictured = "{\"state\": \"x\", \"images\": [\"data:image/png;base64,AA\"], \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"i\"}}}";
        let body: Value = serde_json::from_str(pictured).unwrap();
        let refused = reply(&state, &body).expect_err("refused");
        assert_eq!(refused.message, NO_PICTURES);
        // a window smaller than the decision sequence refuses by its length
        let small = Arc::new(Head {
            text: Arc::clone(&text),
            prompts: Mutex::new(Vec::new()),
            window: 8,
            pictures: false,
            hook: Hook::Decides,
            seen: Mutex::new(None),
        });
        let state = state_with(Arc::clone(&small), Arc::clone(&text));
        let body: Value = serde_json::from_str(ANSWERED[0].0).unwrap();
        let refused = reply(&state, &body).expect_err("refused");
        assert_eq!(
            refused.message,
            "a decision sequence exceeds the 8-token context"
        );
        assert!(small.prompts().is_empty());
    }

    /// Upstream: `systemone_test.zig:217  test "pictures reach the engine in llama-server's order, the state's image parts taken out of its text"`.
    #[test]
    fn pictures_reach_the_engine_in_llama_servers_order_the_states_image_parts_taken_out_of_its_text() {
        let text = text();
        let head = Arc::new(Head {
            text: Arc::clone(&text),
            prompts: Mutex::new(Vec::new()),
            window: 4096,
            pictures: true,
            hook: Hook::Decides,
            seen: Mutex::new(None),
        });
        let state = state_with(Arc::clone(&head), Arc::clone(&text));
        let body = "{\"state\": {\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"look\"}, {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,BBB\"}}]}, {\"role\": \"assistant\", \"content\": \"ok\"}], \"note\": 1}, \"images\": [\"data:image/png;base64,AAA\"], \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"i\"}}}";
        let body: Value = serde_json::from_str(body).unwrap();
        let _ = reply(&state, &body).expect("answered");
        let (trunk, at, pictures, _) = head.seen.lock().unwrap().clone().unwrap();
        assert_eq!(pictures.len(), 2);
        assert_eq!(pictures[0], "data:image/png;base64,AAA");
        assert_eq!(pictures[1], "data:image/png;base64,BBB");
        let head_text = text.tokenizer.decode(&trunk[..at]);
        assert_eq!(head_text, "<|startoftext|><|im_start|>user\n");
        let want = "{\n  \"messages\": [\n    {\n      \"role\": \"user\",\n      \"content\": [\n        {\n          \"type\": \"text\",\n          \"text\": \"look\"\n        }\n      ]\n    },\n    {\n      \"role\": \"assistant\",\n      \"content\": \"ok\"\n    }\n  ],\n  \"note\": 1\n}\n\n\nQUESTION:\n";
        assert_eq!(text.tokenizer.decode(&trunk[at..]), want);
        let five = "{\"state\": null, \"images\": [\"a\", \"b\", \"c\", \"d\", \"e\"], \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"i\"}}}";
        let body: Value = serde_json::from_str(five).unwrap();
        let refused = reply(&state, &body).expect_err("refused");
        assert_eq!(refused.message, "at most 4 pictures a request");
    }

    /// Upstream: `systemone_test.zig:296  test "capability audit: decision context errors keep the code on System One too"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn decision_context_errors_keep_the_code_on_system_one_too() {
        use axum::body::Body;
        use axum::http::{Request as HttpRequest, StatusCode};
        use tower::util::ServiceExt;
        let text = text();
        let head = Arc::new(Head {
            text: Arc::clone(&text),
            prompts: Mutex::new(Vec::new()),
            window: 8,
            pictures: false,
            hook: Hook::Score,
            seen: Mutex::new(None),
        });
        let state = state_with(Arc::clone(&head), Arc::clone(&text));
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(ANSWERED[0].0))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let err = body.get("error").unwrap();
        assert_eq!(err.get("code").unwrap(), "context_length_exceeded");
        assert_eq!(err.get("type").unwrap(), "invalid_request_error");
        assert!(err.get("param").unwrap().is_null());
        assert_eq!(
            err.get("message").unwrap(),
            "a decision sequence exceeds the 8-token context"
        );
        assert!(head.prompts().is_empty());
    }
}
