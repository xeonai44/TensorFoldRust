//! Tool-call ids for the OpenAI surface: each call the client gets takes the
//! request's keyed id for its place in the reply (`ids.Calls`).
//!
//! Host port of the id-numbering half of `zig/src/server/openai_calls.zig`
//! (92 lines): `numbered` (openai_calls.zig:68) and `streamed`
//! (openai_calls.zig:75). The reply parsing/projection half stays in
//! `chat.rs`/`tool_parse.rs`.

use crate::ids::Calls;
use serde_json::Value;

/// Each call the client gets takes the request's id for its place in the
/// reply (`ids.Calls`).
///
/// Upstream: `numbered` (openai_calls.zig:66).
pub fn numbered(calls: &mut [Value], call_ids: &mut Calls<'_>, choice: u32) {
    for (i, call) in calls.iter_mut().enumerate() {
        if let Some(o) = call.as_object_mut() {
            o.insert("id".into(), Value::String(call_ids.id(choice, i as u64)));
        }
    }
}

/// A streamed call's opening delta takes the id `attach` gives the call at
/// its index, so both replies agree; a choice of `n` takes its own.
///
/// Upstream: `streamed` (openai_calls.zig:73).
pub fn streamed(delta: &mut Value, call_ids: &mut Calls<'_>, choice: u32) {
    let Some(list) = delta.get_mut("tool_calls") else {
        return;
    };
    let Some(list) = list.as_array_mut() else {
        return;
    };
    for one in list {
        let Some(o) = one.as_object_mut() else {
            continue;
        };
        if !o.contains_key("id") {
            continue;
        }
        let Some(at) = o
            .get("index")
            .and_then(Value::as_i64)
            .and_then(|i| u64::try_from(i).ok())
        else {
            continue;
        };
        o.insert("id".into(), Value::String(call_ids.id(choice, at)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{Key, TEST_KEY_TEXT};
    use serde_json::json;

    /// Port-added: numbered assigns each call's keyed id for its index and
    /// ignores non-object entries. Upstream: openai_calls.zig:66.
    #[test]
    fn numbered_assigns_the_keyed_id_by_call_index() {
        let key = Key::of(TEST_KEY_TEXT.as_bytes());
        let body = json!({"messages": [{"role": "user", "content": "x"}]});
        let mut calls = vec![json!({"id": "", "type": "function"}), json!(7)];
        let mut ids = Calls::new(&key, body);
        numbered(&mut calls, &mut ids, 2);
        assert_eq!(calls[0]["id"], json!(ids.id(2, 0)));
        assert_eq!(calls[1], json!(7));
    }
}
