//! One reply or stream fanned over several engine requests: a prompt list, or n choices of one prompt (choices.zig).
//!
//! Port of `zig/src/server/prompt_list.zig` (301 lines): the pure merge,
//! stamping, usage and prompt-list parsing, plus the host-safe fan/choice
//! aggregator (`Out`, `Fan`, `Choice`, `whole`, `streamed`). The route
//! scheduler (`run`) lives at the completion/chat routes over their existing
//! submit and stream bridge seams.

use crate::errors::Refused;
use serde_json::{Map, Value, json};
use std::sync::{Arc, Mutex};

/// Prompts one request may list.
///
/// Upstream: `max_prompts` (prompt_list.zig:11).
pub const MAX_PROMPTS: usize = 64;

/// How a merge counts its prompt: each reply's own prompt (a list), or one prompt shared by all replies (n choices).
///
/// Upstream: `PromptSum` (prompt_list.zig:14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptSum {
    Each,
    Once,
}

/// What one request's reply sent its client, held for the merge (its values live in its arena).
///
/// Upstream: `Slot` (prompt_list.zig:30).
#[derive(Clone, Debug, Default)]
pub struct Slot {
    /// A whole reply's status, or a refusal's (0: none: its client left).
    pub status: u16,
    pub body: Option<Value>,
    /// A stream's finish chunk, sent once every choice finished.
    pub final_: Option<Value>,
    /// A stream's usage, taken off its chunks.
    pub usage: Option<Value>,
    /// A stream's event after its finish (a loop stop's error).
    pub after: Option<Value>,
}

/// Prompts in flight at once: the rest wait for a free worker.
///
/// Upstream: `workers` (prompt_list.zig:27).
pub const WORKERS: usize = 8;

/// The client's output is gone.
///
/// Upstream: `error.Closed` (openai.zig).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closed;

/// What a fan writes the client: the route's SSE/whole sink.
///
/// Upstream: `openai.Out` (openai.zig:31) as `Fan`/`Choice` use it.
pub trait Out: Send {
    /// 200 with text/event-stream: the stream's head.
    fn open(&mut self, prompt_len: usize) -> Result<(), Closed>;
    /// One ``data:`` payload; None is ``[DONE]``.
    fn event(&mut self, payload: Option<Value>) -> Result<(), Closed>;
    /// A whole JSON reply.
    fn reply(&mut self, status: u16, payload: Value);
    /// Keepalive bytes; a route without one ignores it.
    fn keepalive(&mut self) -> Result<(), Closed> {
        Ok(())
    }
}

struct FanInner {
    out: Box<dyn Out>,
    opened: bool,
    failed: bool,
    error_sent: bool,
    slots: Vec<Slot>,
}

/// The client's one reply or stream, shared by the fanned requests under `mutex`.
///
/// Upstream: `Fan` (prompt_list.zig:41).
pub struct Fan {
    inner: Mutex<FanInner>,
}

impl Fan {
    /// A fan over `slots` requests, writing through `out`.
    #[must_use]
    pub fn new(out: Box<dyn Out>, slots: usize) -> Arc<Fan> {
        Arc::new(Fan {
            inner: Mutex::new(FanInner {
                out,
                opened: false,
                failed: false,
                error_sent: false,
                slots: vec![Slot::default(); slots],
            }),
        })
    }

    /// Whether a choice failed or was refused: no prompt starts after it.
    ///
    /// Upstream: `stopped` (prompt_list.zig:50).
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.inner.lock().unwrap().failed
    }

    /// A slot's status and body for a route reading a single refusal.
    #[must_use]
    pub fn slot_reply(&self, i: usize) -> Option<(u16, Value)> {
        let inner = self.inner.lock().unwrap();
        let slot = inner.slots.get(i)?;
        if slot.status != 0 && slot.status != 200 {
            Some((slot.status, slot.body.clone().unwrap_or(Value::Null)))
        } else {
            None
        }
    }

    /// The first refusal (by index) as the reply, else every choice's reply in one body; nothing if a client left.
    ///
    /// Upstream: `whole` (prompt_list.zig:153).
    pub fn whole(&self, prompt_logprobs: bool, sum: PromptSum) {
        let mut inner = self.inner.lock().unwrap();
        if let Some((status, body)) = inner
            .slots
            .iter()
            .find(|s| s.status != 0 && s.status != 200)
            .map(|s| (s.status, s.body.clone().unwrap_or(Value::Null)))
        {
            inner.out.reply(status, body);
            return;
        }
        if inner.slots.iter().any(|s| s.status == 0) {
            return;
        }
        let Some(merged) = merge_whole(&inner.slots, prompt_logprobs, sum) else {
            return;
        };
        inner.out.reply(200, merged);
    }

    /// The stream's end: held finishes in index order, the usage of all once, then one [DONE].
    ///
    /// Upstream: `streamed` (prompt_list.zig:184).
    pub fn streamed(&self, separate_usage: bool, sum: PromptSum) {
        let mut inner = self.inner.lock().unwrap();
        if !inner.opened {
            // no head went out: the first refusal is the reply (a client gone: nothing)
            if let Some((status, body)) = inner
                .slots
                .iter()
                .find(|s| s.status != 0)
                .map(|s| (s.status, s.body.clone().unwrap_or(Value::Null)))
            {
                inner.out.reply(status, body);
            }
            return;
        }
        if !inner.error_sent {
            if let Some(body) = inner
                .slots
                .iter()
                .find(|s| s.status != 0)
                .map(|s| s.body.clone().unwrap_or(Value::Null))
            {
                let _ = inner.out.event(Some(body));
                let _ = inner.out.event(None);
                return;
            }
        }
        if inner.failed {
            let _ = inner.out.event(None);
            return;
        }
        if inner.slots.iter().any(|s| s.final_.is_none()) {
            let _ = inner.out.event(None);
            return;
        }
        let usages: Vec<Value> = inner
            .slots
            .iter()
            .map(|s| s.usage.clone().unwrap_or(Value::Null))
            .collect();
        let use_value = usage(&usages, sum);
        let count = inner.slots.len();
        for i in 0..count {
            let Some(mut last) = inner.slots[i].final_.clone() else {
                return;
            };
            let s_usage = inner.slots[i].usage.clone();
            if let Some(rt) = last.get("tensorfold").cloned() {
                if let Some(o) = last.as_object_mut() {
                    o.insert("tensorfold".into(), stamp(Some(&rt), s_usage.as_ref()));
                }
            }
            if i + 1 == count && !separate_usage {
                if let Some(o) = last.as_object_mut() {
                    o.insert("usage".into(), use_value.clone());
                }
            }
            if inner.out.event(Some(last)).is_err() {
                let _ = inner.out.event(None);
                return;
            }
        }
        if separate_usage {
            let head = inner.slots[0].final_.clone().unwrap_or(Value::Null);
            let mut u = Map::new();
            for k in ["id", "object", "created", "model"] {
                if let Some(v) = head.get(k) {
                    u.insert(k.into(), v.clone());
                }
            }
            u.insert("choices".into(), json!([]));
            u.insert("usage".into(), use_value);
            let _ = inner.out.event(Some(Value::Object(u)));
        }
        let after: Vec<Value> = inner.slots.iter().filter_map(|s| s.after.clone()).collect();
        for p in after {
            if inner.out.event(Some(p)).is_err() {
                break;
            }
        }
        let _ = inner.out.event(None);
    }
}

/// One choice's view of the client: its chunks get its index; the head opens once; finishes wait for the rest.
///
/// Upstream: `Choice` (prompt_list.zig:62).
#[derive(Clone)]
pub struct Choice {
    fan: Arc<Fan>,
    i: u32,
}

impl Choice {
    /// Choice `i` of `fan`.
    #[must_use]
    pub fn new(fan: Arc<Fan>, i: u32) -> Choice {
        Choice { fan, i }
    }

    /// The stream's head: opens once, none after a failure.
    ///
    /// Upstream: `Choice.open` (prompt_list.zig:78).
    pub fn open(&self, prompt_len: usize) -> Result<(), Closed> {
        let mut inner = self.fan.inner.lock().unwrap();
        if inner.failed {
            return Err(Closed);
        }
        if inner.opened {
            return Ok(());
        }
        inner.out.open(prompt_len)?;
        inner.opened = true;
        Ok(())
    }

    /// One of the choice's chunks or its error event.
    ///
    /// Upstream: `Choice.event` (prompt_list.zig:89).
    pub fn event(&self, payload: Option<Value>) -> Result<(), Closed> {
        let mut inner = self.fan.inner.lock().unwrap();
        let Some(mut p) = payload else {
            return Ok(());
        };
        let i = self.i as usize;
        if p.is_object() {
            if let Some(o) = p.as_object_mut() {
                if let Some(u) = o.remove("usage") {
                    if let Some(slot) = inner.slots.get_mut(i) {
                        slot.usage = Some(u);
                    }
                }
            }
        }
        let list_len = p.get("choices").and_then(Value::as_array).map(Vec::len);
        let progress = p
            .get("tensorfold")
            .and_then(|r| r.get("progress"))
            .is_some();
        if list_len == Some(0) && !progress {
            return Ok(());
        }
        if inner.slots.get(i).is_some_and(|s| s.final_.is_some()) {
            if let Some(slot) = inner.slots.get_mut(i) {
                slot.after = Some(p);
            }
            return Ok(());
        }
        if p.get("error").is_some() {
            if inner.failed {
                return Ok(());
            }
            inner.failed = true;
            inner.error_sent = true;
            return inner.out.event(Some(p));
        }
        if inner.failed {
            return Err(Closed);
        }
        let Some(list) = p.get("choices").and_then(Value::as_array) else {
            return inner.out.event(Some(p));
        };
        if list.is_empty() || !list[0].is_object() {
            return inner.out.event(Some(p));
        }
        if let Some(o) = p
            .get_mut("choices")
            .and_then(Value::as_array_mut)
            .and_then(|l| l.first_mut())
            .and_then(Value::as_object_mut)
        {
            o.insert("index".into(), json!(self.i));
        }
        let finished = p
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|l| l.first())
            .and_then(|c| c.get("finish_reason"))
            .is_some_and(|r| !r.is_null());
        if finished {
            if let Some(slot) = inner.slots.get_mut(i) {
                slot.final_ = Some(p);
            }
            return Ok(());
        }
        inner.out.event(Some(p))
    }

    /// A whole refusal or body for this choice.
    ///
    /// Upstream: `Choice.reply` (prompt_list.zig:121).
    pub fn reply(&self, status: u16, payload: Value) {
        let mut inner = self.fan.inner.lock().unwrap();
        if let Some(slot) = inner.slots.get_mut(self.i as usize) {
            slot.status = status;
            slot.body = Some(payload);
        }
        if status != 200 {
            inner.failed = true;
        }
    }

    /// Keepalive bytes when the head is open.
    ///
    /// Upstream: `Choice.keepalive` (prompt_list.zig:130).
    pub fn keepalive(&self) -> Result<(), Closed> {
        let mut inner = self.fan.inner.lock().unwrap();
        if inner.failed {
            return Err(Closed);
        }
        if !inner.opened {
            return Ok(());
        }
        inner.out.keepalive()
    }
}

/// A raw completion's prompts: a list of two or more strings; empty for any other ``prompt``, which keeps its meaning.
///
/// Upstream: `texts` (prompt_list.zig:19).
pub fn texts(prompt: Option<&Value>) -> Result<Vec<String>, Refused> {
    let Some(Value::Array(list)) = prompt else {
        return Ok(Vec::new());
    };
    if list.len() < 2 {
        return Ok(Vec::new());
    }
    if !list.iter().all(Value::is_string) {
        return Ok(Vec::new());
    }
    if list.len() > MAX_PROMPTS {
        return Err(Refused::request(format!(
            "a prompt list holds at most {MAX_PROMPTS} prompts"
        )));
    }
    Ok(list
        .iter()
        .map(|x| x.as_str().unwrap_or_default().to_string())
        .collect())
}

/// Choice 0's body with every choice indexed, each with its own tensorfold block, and the usage of all.
///
/// Upstream: `mergeWhole` (prompt_list.zig:163).
pub fn merge_whole(slots: &[Slot], prompt_logprobs: bool, sum: PromptSum) -> Option<Value> {
    let first = slots.first()?.body.as_ref()?;
    let prompt_rows = if prompt_logprobs {
        only_choice(first).and_then(|c| c.get("prompt_logprobs").cloned())
    } else {
        None
    };
    let mut o = first.as_object()?.clone();
    o.remove("stop_sequence");
    o.remove("error");
    let mut list = Vec::with_capacity(slots.len());
    let mut usages = Vec::with_capacity(slots.len());
    for (i, s) in slots.iter().enumerate() {
        let b = s.body.as_ref()?;
        let choice = only_choice(b)?;
        let mut c = choice.as_object()?.clone();
        c.insert("index".into(), json!(i));
        c.insert(
            "tensorfold".into(),
            stamp(b.get("tensorfold"), b.get("usage")),
        );
        for k in ["stop_sequence", "error"] {
            if let Some(v) = b.get(k) {
                c.insert(k.into(), v.clone());
            }
        }
        if let Some(rows) = &prompt_rows {
            c.insert("prompt_logprobs".into(), rows.clone());
        }
        list.push(Value::Object(c));
        usages.push(b.get("usage").cloned().unwrap_or(Value::Null));
    }
    o.insert("choices".into(), Value::Array(list));
    o.insert("usage".into(), usage(&usages, sum));
    Some(Value::Object(o))
}

fn only_choice(body: &Value) -> Option<&Value> {
    body.get("choices")?.as_array()?.first()
}

/// A choice's tensorfold block with its cached prompt tokens (what the prompt cache held of its prompt).
///
/// Upstream: `stamp` (prompt_list.zig:214).
pub fn stamp(runtime: Option<&Value>, used: Option<&Value>) -> Value {
    let Some(rt) = runtime else {
        return Value::Null;
    };
    let Some(obj) = rt.as_object() else {
        return rt.clone();
    };
    let mut o = obj.clone();
    if let Some(d) = used.and_then(|u| u.get("prompt_tokens_details")) {
        if let Some(c) = d.get("cached_tokens") {
            o.insert("cached_tokens".into(), c.clone());
        }
    }
    Value::Object(o)
}

/// One integer count from a JSON object, zero when absent or not an integer.
///
/// Upstream: `count` (prompt_list.zig:228).
pub fn count(v: Option<&Value>, key: &str) -> i64 {
    v.and_then(|x| x.get(key))
        .and_then(Value::as_i64)
        .unwrap_or(0)
}

/// One request's usage over its replies' (Run.usage's shape): each reply's tokens, and the prompt once or per reply.
///
/// Upstream: `usage` (prompt_list.zig:234).
pub fn usage(each: &[Value], sum: PromptSum) -> Value {
    let mut completion: i64 = 0;
    let mut reasoning: i64 = 0;
    let mut prompt: i64 = 0;
    let mut cached_sum: i64 = 0;
    for u in each {
        completion += count(Some(u), "completion_tokens");
        reasoning += count(u.get("completion_tokens_details"), "reasoning_tokens");
    }
    match sum {
        PromptSum::Each => {
            for u in each {
                prompt += count(Some(u), "prompt_tokens");
                cached_sum += count(u.get("prompt_tokens_details"), "cached_tokens");
            }
        }
        PromptSum::Once => {
            if let Some(first) = each.first() {
                prompt = count(Some(first), "prompt_tokens");
                cached_sum = count(first.get("prompt_tokens_details"), "cached_tokens");
            }
        }
    }
    let mut o = Map::new();
    o.insert("prompt_tokens".into(), json!(prompt));
    o.insert("completion_tokens".into(), json!(completion));
    o.insert("total_tokens".into(), json!(prompt + completion));
    let mut cached = Map::new();
    cached.insert("cached_tokens".into(), json!(cached_sum));
    o.insert("prompt_tokens_details".into(), Value::Object(cached));
    let mut thought = Map::new();
    thought.insert("reasoning_tokens".into(), json!(reasoning));
    o.insert("completion_tokens_details".into(), Value::Object(thought));
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choice_body(text: &str, seed: u64, stop: Option<&str>, cached: i64) -> Value {
        let mut choice = json!({
            "index": 0,
            "text": text,
            "finish_reason": "stop",
        });
        let mut body = json!({
            "choices": [choice.clone()],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "total_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            "tensorfold": {"seed": seed, "token_sha": "abc"},
            "id": "c1",
            "model": "m",
        });
        if let Some(stop) = stop {
            choice["stop_sequence"] = json!(stop);
            body["choices"] = json!([choice]);
            body["stop_sequence"] = json!(stop);
        }
        body
    }

    fn slot(body: Value, status: u16) -> Slot {
        Slot {
            status,
            body: Some(body),
            ..Slot::default()
        }
    }

    /// Port-added: a list of 64 prompts is accepted and 65 refused by name;
    /// non-string lists keep the single-prompt meaning. Upstream: prompt_list_test.zig:230.
    #[test]
    fn a_prompt_list_holds_up_to_64_strings_and_any_other_prompt_is_empty() {
        let list: Vec<Value> = (0..64).map(|_| json!("p")).collect();
        assert_eq!(texts(Some(&Value::Array(list))).unwrap().len(), 64);
        let many: Vec<Value> = (0..65).map(|_| json!("p")).collect();
        let err = texts(Some(&Value::Array(many))).unwrap_err();
        assert_eq!(err.message, "a prompt list holds at most 64 prompts");
        assert!(texts(None).unwrap().is_empty());
        assert!(texts(Some(&json!(["hi"]))).unwrap().is_empty());
        assert!(texts(Some(&json!([104, 105]))).unwrap().is_empty());
        assert!(texts(Some(&json!([["a"], ["b"]]))).unwrap().is_empty());
        assert!(texts(Some(&json!(["a", [104]]))).unwrap().is_empty());
        assert_eq!(
            texts(Some(&json!(["ab", "xyz", "q"]))).unwrap(),
            vec!["ab", "xyz", "q"]
        );
    }

    /// Port-added: merging whole choices indexes every choice, stamps each
    /// tensorfold block with its cached tokens, moves stop/error/per-choice
    /// fields, copies choice 0's prompt rows, and sums or shares usage.
    #[test]
    fn merge_whole_indexes_choices_stamps_cached_tokens_and_sums_or_shares_usage() {
        let slots = vec![
            slot(choice_body("ab", 7, Some("b"), 1), 200),
            slot(choice_body("xyz", 8, None, 2), 200),
        ];
        let merged = merge_whole(&slots, true, PromptSum::Each).unwrap();
        assert!(merged.get("stop_sequence").is_none());
        let choices = merged["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 2);
        assert_eq!(choices[0]["index"], 0);
        assert_eq!(choices[1]["index"], 1);
        assert_eq!(choices[0]["tensorfold"]["cached_tokens"], 1);
        assert_eq!(choices[1]["tensorfold"]["cached_tokens"], 2);
        assert_eq!(choices[0]["stop_sequence"], "b");
        assert!(choices[1].get("stop_sequence").is_none());
        let u = &merged["usage"];
        assert_eq!(u["prompt_tokens"], 6);
        assert_eq!(u["completion_tokens"], 2);
        assert_eq!(u["total_tokens"], 8);
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 3);

        let once = merge_whole(&slots, false, PromptSum::Once).unwrap();
        let u = &once["usage"];
        assert_eq!(u["prompt_tokens"], 3);
        assert_eq!(u["total_tokens"], 5);
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 1);
    }

    /// Port-added: usage sums completion and reasoning and shares the prompt
    /// once when asked; stamp leaves non-objects as they are and injects
    /// cached_tokens only when present. Upstream: prompt_list.zig:214,234.
    #[test]
    fn usage_and_stamp_match_the_shared_and_per_reply_shapes() {
        let each = vec![
            json!({"prompt_tokens": 10, "completion_tokens": 2,
                   "prompt_tokens_details": {"cached_tokens": 4},
                   "completion_tokens_details": {"reasoning_tokens": 1}}),
            json!({"prompt_tokens": 10, "completion_tokens": 3,
                   "prompt_tokens_details": {"cached_tokens": 4},
                   "completion_tokens_details": {"reasoning_tokens": 2}}),
        ];
        let u = usage(&each, PromptSum::Each);
        assert_eq!(u["prompt_tokens"], 20);
        assert_eq!(u["completion_tokens"], 5);
        assert_eq!(u["total_tokens"], 25);
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 8);
        assert_eq!(u["completion_tokens_details"]["reasoning_tokens"], 3);
        let once = usage(&each, PromptSum::Once);
        assert_eq!(once["prompt_tokens"], 10);
        assert_eq!(once["total_tokens"], 15);
        assert_eq!(once["prompt_tokens_details"]["cached_tokens"], 4);

        assert_eq!(stamp(None, None), Value::Null);
        assert_eq!(stamp(Some(&json!(7)), None), json!(7));
        assert_eq!(
            stamp(
                Some(&json!({"seed": 1})),
                Some(&json!({"prompt_tokens_details": {"cached_tokens": 5}}))
            ),
            json!({"seed": 1, "cached_tokens": 5})
        );
        assert_eq!(count(Some(&json!({"a": 4})), "a"), 4);
        assert_eq!(count(None, "a"), 0);
        assert_eq!(count(Some(&json!({"a": 1.5})), "a"), 0);
    }
}
