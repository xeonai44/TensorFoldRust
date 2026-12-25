//! What a reply's client never saw (server tool rounds, Cortheon notes), kept
//! to splice back in front of it next turn.
//!
//! Port of `zig/src/server/cortheon/memory.zig` (327 lines). The store's
//! insertion-order map becomes a `Vec` of entries under a `Mutex`; the hash
//! is a deterministic 64-bit FNV-1a fold (the keys are in-process only, so
//! the exact Wyhash constants are not observable).

use crate::json;
use serde_json::Value;
use std::sync::Mutex;

const MAX_ENTRIES: usize = 512;
const MAX_BYTES: usize = 32 << 20;

/// Upstream: `memory.zig:10  pub const Store`.
#[derive(Default)]
pub struct Store {
    mutex: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    map: Vec<(u64, Vec<u8>)>, // insertion order is age order
    bytes: usize,
    checked: Vec<u64>, // user turns a Cortheon check already ran on
}

impl Store {
    // Upstream: `memory.zig:19  pub fn deinit` — Rust drops the entries.

    /// Keeps `hidden` (a JSON array of messages) for the reply `key` names,
    /// oldest entries dropped past the caps.
    ///
    /// Upstream: `memory.zig:24  pub fn put`.
    pub fn put(&self, key: u64, hidden: &[u8]) {
        if hidden.len() > MAX_BYTES / 4 {
            return;
        }
        let copy = hidden.to_vec();
        let mut inner = self.lock();
        if let Some(pos) = inner.map.iter().position(|(k, _)| *k == key) {
            let (_, old) = inner.map.remove(pos);
            inner.bytes -= old.len();
        }
        while !inner.map.is_empty()
            && (inner.map.len() >= MAX_ENTRIES || inner.bytes + copy.len() > MAX_BYTES)
        {
            let (_, oldest) = inner.map.remove(0);
            inner.bytes -= oldest.len();
        }
        inner.bytes += copy.len();
        inner.map.push((key, copy));
    }

    /// The hidden messages kept for `key`, copied.
    ///
    /// Upstream: `memory.zig:45  pub fn get`.
    pub fn get(&self, key: u64) -> Option<Vec<u8>> {
        let inner = self.lock();
        inner
            .map
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
    }

    /// True the first time a check runs for the user turn `key`; false
    /// after.
    ///
    /// Upstream: `memory.zig:53  pub fn firstCheck`.
    pub fn first_check(&self, key: u64) -> bool {
        let mut inner = self.lock();
        if inner.checked.contains(&key) {
            return false;
        }
        if inner.checked.len() >= 4 * MAX_ENTRIES {
            inner.checked.remove(0);
        }
        inner.checked.push(key);
        true
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.mutex.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn role(m: &Value) -> &str {
    json::str_field(m, "role").unwrap_or("")
}

/// A message's words: its content string, or its text parts joined with
/// nothing between them.
///
/// Upstream: `memory.zig:70  pub fn text`.
pub fn text(m: &Value) -> Vec<u8> {
    let Some(c) = json::get(m, "content") else {
        return Vec::new();
    };
    if let Some(s) = c.as_str() {
        return s.as_bytes().to_vec();
    }
    let Some(arr) = c.as_array() else {
        return Vec::new();
    };
    let mut buf: Vec<u8> = Vec::new();
    let mut one: Option<&str> = None;
    for part in arr {
        if !part.is_object() {
            continue;
        }
        let Some(kind) = json::get(part, "type") else {
            continue;
        };
        if kind.as_str() != Some("text") {
            continue;
        }
        let Some(t) = json::get(part, "text") else {
            continue;
        };
        let Some(t) = t.as_str() else {
            continue;
        };
        if one.is_none() && buf.is_empty() {
            one = Some(t);
            continue;
        }
        if buf.is_empty() {
            if let Some(s) = one {
                buf.extend_from_slice(s.as_bytes());
            }
        }
        one = None;
        buf.extend_from_slice(t.as_bytes());
    }
    if !buf.is_empty() {
        buf
    } else {
        one.map(|s| s.as_bytes().to_vec()).unwrap_or_default()
    }
}

/// How many bytes `text` would return: the content string, or the text parts
/// joined.
///
/// Upstream: `memory.zig:96  pub fn textLen`.
pub fn text_len(m: &Value) -> usize {
    let Some(c) = json::get(m, "content") else {
        return 0;
    };
    if let Some(s) = c.as_str() {
        return s.len();
    }
    let Some(arr) = c.as_array() else {
        return 0;
    };
    let mut n = 0usize;
    for part in arr {
        if !part.is_object() {
            continue;
        }
        let Some(kind) = json::get(part, "type") else {
            continue;
        };
        if kind.as_str() != Some("text") {
            continue;
        }
        let Some(t) = json::get(part, "text") else {
            continue;
        };
        if let Some(t) = t.as_str() {
            n += t.len();
        }
    }
    n
}

/// A deterministic 64-bit fold (FNV-1a with the upstream seeds).
struct Hash {
    state: u64,
}

impl Hash {
    fn new(seed: u64) -> Hash {
        Hash {
            state: 0xcbf29ce484222325 ^ seed,
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(0x100000001b3);
        }
    }

    fn finalize(self) -> u64 {
        self.state
    }
}

/// Folds `s` into `h` with runs of whitespace as one space and the ends
/// trimmed, as clients reshape whitespace.
///
/// Upstream: `memory.zig:123  fn foldText`.
fn fold_text(h: &mut Hash, s: &[u8]) {
    let mut space = false;
    let mut started = false;
    for &ch in s {
        if ch.is_ascii_whitespace() {
            space = started;
            continue;
        }
        if space {
            h.update(b" ");
        }
        space = false;
        started = true;
        h.update(&[ch]);
    }
    h.update(b"\0");
}

/// A call's arguments in one canonical form: parsed and written compactly,
/// else the raw text.
///
/// Upstream: `memory.zig:139  fn foldArguments`.
fn fold_arguments(h: &mut Hash, args: Option<&Value>) {
    let Some(v) = args else {
        h.update(b"\0");
        return;
    };
    let parsed: Value;
    let value: &Value = if let Some(s) = v.as_str() {
        match crate::json_parse::parse_text(s.as_bytes()) {
            Ok(x) => {
                parsed = x;
                &parsed
            }
            Err(_) => {
                h.update(s.as_bytes());
                return;
            }
        }
    } else {
        v
    };
    let sorted = sorted_value(value);
    let canon = match serde_json::to_string(&sorted) {
        Ok(c) => c,
        Err(_) => {
            h.update(b"\0");
            return;
        }
    };
    h.update(canon.as_bytes());
    h.update(b"\0");
}

/// `v` with every object's keys in byte order, so key order never changes a
/// key.
///
/// Upstream: `memory.zig:155  fn sorted`.
fn sorted_value(v: &Value) -> Value {
    match v {
        Value::Array(items) => Value::Array(items.iter().map(sorted_value).collect()),
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for k in keys {
                out.insert(k.clone(), sorted_value(&o[k]));
            }
            Value::Object(out)
        }
        _ => v.clone(),
    }
}

/// The key of the assistant reply at `i`: the user turn before it, its
/// prose, and its first call.
///
/// Upstream: `memory.zig:180  pub fn replyKey`.
pub fn reply_key(messages: &[Value], i: usize) -> u64 {
    let mut h = Hash::new(0x636f727468656f6e);
    let mut user: Vec<u8> = Vec::new();
    let mut j = i;
    while j > 0 {
        j -= 1;
        if role(&messages[j]) == "user" {
            user = text(&messages[j]);
            break;
        }
    }
    fold_text(&mut h, &user);
    let prose = text(&messages[i]);
    fold_text(&mut h, &prose);
    if let Some(calls) = json::get(&messages[i], "tool_calls") {
        if let Some(arr) = calls.as_array() {
            if !arr.is_empty() {
                let f = arr[0].get("function").unwrap_or(&Value::Null);
                h.update(json::str_field(f, "name").unwrap_or("").as_bytes());
                h.update(b"\0");
                fold_arguments(&mut h, json::get(f, "arguments"));
            }
        }
    }
    h.finalize()
}

/// The key of the latest user turn: its text and position, so a check runs
/// once per turn.
///
/// Upstream: `memory.zig:202  pub fn userKey`.
pub fn user_key(messages: &[Value]) -> u64 {
    let mut h = Hash::new(0x75736572);
    let mut n = 0usize;
    for m in messages {
        if role(m) == "user" {
            n += 1;
        }
    }
    let mut j = messages.len();
    while j > 0 {
        j -= 1;
        if role(&messages[j]) == "user" {
            let owned = text(&messages[j]);
            fold_text(&mut h, &owned);
            break;
        }
    }
    h.update(&n.to_ne_bytes());
    h.finalize()
}

/// `messages` with every earlier reply's hidden messages back in front of it.
///
/// Upstream: `memory.zig:222  pub fn splice`.
pub fn splice(store: &Store, messages: &[Value], salt: u64) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut found = false;
    for (i, m) in messages.iter().enumerate() {
        if role(m) == "assistant" {
            if let Some(stored) = store.get(reply_key(messages, i) ^ salt) {
                if let Ok(Value::Array(v)) =
                    crate::json_parse::parse_text(&stored)
                {
                    if !found {
                        out.extend(messages[..i].iter().cloned());
                        found = true;
                    }
                    out.extend(v);
                }
            }
        }
        if found {
            out.push(m.clone());
        }
    }
    if found { out } else { messages.to_vec() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msg(r: &str, content: &str) -> Value {
        json!({"role": r, "content": content})
    }

    fn parse(text: &str) -> Value {
        crate::json_parse::parse_text(text.as_bytes()).unwrap()
    }

    #[test]
    fn a_kept_exchange_goes_back_in_front_of_its_reply_whitespace_and_argument_order_aside() {
        // upstream memory.zig:258
        let store = Store::default();
        let turn = [
            msg("user", "What changed in Zig 0.17?"),
            msg("assistant", "It added  std.Io.\n"),
        ];
        store.put(
            reply_key(&turn, 1),
            b"[{\"role\": \"tool\", \"content\": \"notes\"}]",
        );
        let later = [
            msg("system", "s"),
            msg("user", "What changed in Zig 0.17?"),
            msg("assistant", " It added std.Io."),
            msg("user", "And 0.16?"),
        ];
        let out = splice(&store, &later, 0);
        assert_eq!(out.len(), 5);
        assert_eq!(
            splice(&store, &later, 0x5a17).len(),
            later.len()
        );
        assert_eq!(out[2]["role"], "tool");
        assert_eq!(out[3]["role"], "assistant");
        let other = [
            msg("user", "Different question"),
            msg("assistant", "It added std.Io."),
        ];
        assert_eq!(splice(&store, &other, 0).len(), 2);
        let call_a = parse("{\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"c1\", \"function\": {\"name\": \"bash\", \"arguments\": \"{\\\"b\\\": 1, \\\"a\\\": 2}\"}}]}");
        let call_b = parse("{\"role\": \"assistant\", \"content\": null, \"tool_calls\": [{\"id\": \"zz\", \"function\": {\"name\": \"bash\", \"arguments\": {\"a\": 2, \"b\": 1}}}]}");
        let u = msg("user", "run it");
        assert_eq!(
            reply_key(&[u.clone(), call_a], 1),
            reply_key(&[u, call_b], 1)
        );
    }

    fn text_part(s: &str) -> Value {
        json!({"type": "text", "text": s})
    }

    fn image_part() -> Value {
        json!({"type": "image_url", "image_url": {"url": "https://images.example/pic.png"}})
    }

    fn content_message(r: &str, parts: Vec<Value>) -> Value {
        json!({"role": r, "content": parts})
    }

    #[test]
    fn text_joins_well_formed_text_parts_in_order_with_nothing_between_them() {
        // upstream memory.zig:283
        let message = content_message(
            "user",
            vec![text_part("PART-ONE-"), text_part("PART-TWO-")],
        );
        assert_eq!(text(&message), b"PART-ONE-PART-TWO-");
    }

    #[test]
    fn an_image_part_adds_no_words_beside_the_text_parts() {
        // upstream memory.zig:298
        let message = content_message(
            "user",
            vec![text_part("PART-ONE-"), image_part(), text_part("PART-TWO-")],
        );
        let words = text(&message);
        assert_eq!(words, b"PART-ONE-PART-TWO-");
        assert!(!String::from_utf8_lossy(&words).contains("https://images.example/pic.png"));
    }

    #[test]
    fn a_content_part_user_turn_keys_the_same_reply_and_check_as_its_joined_string() {
        // upstream memory.zig:313
        let words = "What changed in Zig 0.17?";
        let parts = content_message(
            "user",
            vec![text_part("What changed in "), text_part("Zig 0.17?")],
        );
        let plain = msg("user", words);
        let assistant = msg("assistant", "It added std.Io.");
        assert_eq!(
            reply_key(&[plain.clone(), assistant.clone()], 1),
            reply_key(&[parts.clone(), assistant], 1)
        );
        assert_eq!(user_key(&[plain]), user_key(&[parts]));
    }

    #[test]
    fn the_store_drops_its_oldest_entries_and_checks_run_once_a_turn() {
        // upstream memory.zig:332
        let store = Store::default();
        for k in 0..MAX_ENTRIES + 10 {
            store.put(k as u64, b"[]");
        }
        assert!(store.lock().map.len() <= MAX_ENTRIES);
        assert!(store.get(0).is_none());
        assert!(store.first_check(7));
        assert!(!store.first_check(7));
    }
}
