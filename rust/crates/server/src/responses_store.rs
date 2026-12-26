//! The Responses store: finished responses and their chains, each visible
//! only to its creating key identity.
//!
//! Port of `zig/src/server/responses_store.zig` (174 lines). The store
//! moved here from `responses.rs` so upstream's module split is kept; the
//! `io` parameter of upstream's methods disappears because this port's
//! lock is a std mutex and the store owns its values.

use crate::errors::Refused;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

/// The newest stored responses kept by entry count.
pub const LIMIT: usize = 1024;
/// The newest stored responses kept by total serialized bytes (256 MiB).
pub const MAX_BYTES: usize = 256 * 1024 * 1024;

/// A stored response with the messages it added. Upstream: `Entry`
/// (responses_store.zig:11).
struct Entry {
    id: String,
    response: Value,
    parent: Option<String>,
    messages: Vec<Value>,
    size: usize,
    owner: Option<[u8; 32]>,
}

#[derive(Default)]
struct StoreInner {
    /// The newest stored responses, oldest first.
    entries: Vec<Entry>,
    bytes: usize,
}

/// The newest stored responses, in memory, for GET, DELETE and
/// `previous_response_id`.
///
/// Upstream: `Store` (responses_store.zig:24): 1,024 entries, 256 MiB.
#[derive(Clone, Default)]
pub struct Store {
    inner: Arc<Mutex<StoreInner>>,
}

impl Store {
    fn find_owned(s: &StoreInner, id: &str, owner: Option<[u8; 32]>) -> Option<usize> {
        s.entries
            .iter()
            .position(|e| e.id == id && e.owner == owner)
    }

    /// Keeps a finished response with the messages it added; the oldest go
    /// past 1,024 entries or 256 MiB.
    ///
    /// Upstream: `put` (responses_store.zig:53) — the response's own output
    /// items translate back into chat messages (a failed translation stores
    /// nothing, the caller's `catch {}`).
    pub fn put(&self, response: &Value, added: &[Value]) {
        self.put_owned(response, added, None);
    }

    /// `put` under the creating key identity (upstream `put(..., owner)`).
    pub fn put_owned(&self, response: &Value, added: &[Value], owner: Option<[u8; 32]>) {
        let output = response
            .get("output")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let Ok(from_output) = crate::responses_translate::messages(&output) else {
            return;
        };
        let mut messages = added.to_vec();
        messages.extend(from_output);
        self.insert(response, messages, true, owner);
    }

    /// Keeps a finished response with its whole conversation and no stored
    /// parent (its public fields stay as sent).
    ///
    /// Upstream: `putWhole` (responses_store.zig:60).
    pub fn put_whole_owned(
        &self,
        response: &Value,
        messages: &[Value],
        owner: Option<[u8; 32]>,
    ) {
        self.insert(response, messages.to_vec(), false, owner);
    }

    /// Upstream: `putWhole` with no owner identity.
    pub fn put_whole(&self, response: &Value, messages: &[Value]) {
        self.put_whole_owned(response, messages, None);
    }

    /// One entry for `response` with these messages; `chained` links it to
    /// its `previous_response_id`.
    ///
    /// Upstream: `insert` (responses_store.zig:65).
    fn insert(
        &self,
        response: &Value,
        messages: Vec<Value>,
        chained: bool,
        owner: Option<[u8; 32]>,
    ) {
        let id = response
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let parent = if chained {
            response
                .get("previous_response_id")
                .and_then(Value::as_str)
                .map(str::to_string)
        } else {
            None
        };
        let size = serde_json::to_string(response).map(|s| s.len()).unwrap_or(0)
            + serde_json::to_string(&Value::Array(messages.clone()))
                .map(|s| s.len())
                .unwrap_or(0);
        let entry = Entry {
            id,
            response: response.clone(),
            parent,
            messages,
            size,
            owner,
        };
        let mut s = self.inner.lock().unwrap();
        if let Some(i) = Self::find_owned(&s, &entry.id, owner) {
            let old = s.entries.remove(i);
            s.bytes -= old.size;
        }
        s.bytes += entry.size;
        s.entries.push(entry);
        while !s.entries.is_empty()
            && (s.entries.len() > LIMIT || s.bytes > MAX_BYTES)
        {
            let old = s.entries.remove(0);
            s.bytes -= old.size;
        }
    }

    /// The stored response, a fresh copy.
    ///
    /// Upstream: `get` (responses_store.zig:88).
    pub fn get(&self, id: &str) -> Option<Value> {
        self.get_owned(id, None)
    }

    /// `get` under the creating key identity.
    pub fn get_owned(&self, id: &str, owner: Option<[u8; 32]>) -> Option<Value> {
        let s = self.inner.lock().unwrap();
        Self::find_owned(&s, id, owner).map(|i| s.entries[i].response.clone())
    }

    /// Removes a stored response. Upstream: `delete` (responses_store.zig:94).
    pub fn delete(&self, id: &str) -> bool {
        self.delete_owned(id, None)
    }

    /// `delete` under the creating key identity.
    pub fn delete_owned(&self, id: &str, owner: Option<[u8; 32]>) -> bool {
        let mut s = self.inner.lock().unwrap();
        match Self::find_owned(&s, id, owner) {
            Some(i) => {
                let old = s.entries.remove(i);
                s.bytes -= old.size;
                true
            }
            None => false,
        }
    }

    /// Walk a chain from `id` back, moving each found entry newest, and return
    /// the messages oldest first; Err carries the first missing id.
    ///
    /// Upstream: `History.walk` (responses_store.zig:127).
    fn walk_owned(&self, id: &str, owner: Option<[u8; 32]>) -> Result<Vec<Value>, String> {
        let mut s = self.inner.lock().unwrap();
        let mut chain: Vec<Vec<Value>> = Vec::new();
        let mut at = Some(id.to_string());
        while let Some(x) = at {
            let Some(i) = Self::find_owned(&s, &x, owner) else {
                return Err(x);
            };
            let e = s.entries.remove(i);
            at = e.parent.clone();
            s.entries.push(e);
            chain.push(s.entries.last().unwrap().messages.clone());
        }
        drop(s);
        let mut out: Vec<Value> = Vec::new();
        for part in chain.iter().rev() {
            out.extend(part.iter().cloned());
        }
        Ok(out)
    }

    /// Every message of a stored response's chain, oldest first (the chain
    /// stays newest in the store).
    ///
    /// Upstream: `History.conversation` (responses_store.zig:105).
    pub(crate) fn conversation_owned(
        &self,
        rid: &Value,
        owner: Option<[u8; 32]>,
    ) -> Result<Vec<Value>, Refused> {
        let Some(at) = rid.as_str() else {
            return Err(Refused::request("previous_response_id must be a string"));
        };
        match self.walk_owned(at, owner) {
            Ok(messages) => Ok(messages),
            Err(id) => Err(Refused::request(format!(
                "previous response {} is not stored here (store: false, deleted, or evicted): send the conversation's items instead",
                crate::pyrepr::repr(&json!(id)),
            ))),
        }
    }

    /// `conversation` with no owner identity (tests).
    #[cfg(test)]
    pub(crate) fn conversation(&self, rid: &Value) -> Result<Vec<Value>, Refused> {
        self.conversation_owned(rid, None)
    }

    /// The chain's messages, or None when any response of it is not stored.
    ///
    /// Upstream: `History.lookup` (responses_store.zig:119).
    pub(crate) fn lookup_owned(&self, id: &str, owner: Option<[u8; 32]>) -> Option<Vec<Value>> {
        self.walk_owned(id, owner).ok()
    }
}

/// Every message of a stored response's chain, oldest first (the chain stays
/// newest in the store).
///
/// Upstream: `History` (responses_store.zig:100). Upstream carries the `io`
/// value; this port's lock owns its synchronization.
#[derive(Clone, Copy)]
pub struct History<'a> {
    pub store: &'a Store,
    pub owner: Option<[u8; 32]>,
}

impl History<'_> {
    /// Upstream: `History.conversation` (responses_store.zig:105).
    ///
    /// # Errors
    /// [`Refused`] when the id is not a string or a response of the chain is
    /// not stored.
    pub fn conversation(&self, rid: &Value) -> Result<Vec<Value>, Refused> {
        self.store.conversation_owned(rid, self.owner)
    }

    /// The chain's messages, or None when any response of it is not stored.
    ///
    /// Upstream: `History.lookup` (responses_store.zig:119).
    #[must_use]
    pub fn lookup(&self, id: &str) -> Option<Vec<Value>> {
        self.store.lookup_owned(id, self.owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored response with a parent and the messages it added.
    fn stored(id: &str, parent: Option<&str>, text: &str) -> Value {
        json!({
            "id": id,
            "previous_response_id": parent,
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": text}]}],
        })
    }

    /// The store's round trip: put replaces by id, get copies, delete
    /// removes (responses_store.zig:53-104).
    #[test]
    fn the_store_round_trip() {
        let s = Store::default();
        assert!(s.get("r").is_none());
        s.put(&stored("r1", None, "one"), &[json!({"role": "user", "content": "u"})]);
        assert_eq!(s.get("r1").unwrap()["id"], "r1");
        // A second put of the same id replaces, no duplicate
        s.put(&stored("r1", None, "one again"), &[]);
        {
            let inner = s.inner.lock().unwrap();
            assert_eq!(inner.entries.len(), 1);
            assert_eq!(inner.entries[0].size, inner.bytes);
        }
        assert!(s.delete("r1"));
        assert!(!s.delete("r1"));
        assert!(s.get("r1").is_none());
        // The oldest go past 1,024 entries
        for i in 0..1025 {
            s.put(&stored(&format!("r{i}"), None, "x"), &[]);
        }
        {
            let inner = s.inner.lock().unwrap();
            assert_eq!(inner.entries.len(), LIMIT);
            assert!(!inner.entries.iter().any(|e| e.id == "r0"));
        }
    }

    /// A stored response's messages: the added ones plus its output items
    /// translated back (responses_store.zig:53's from_output).
    #[test]
    fn the_stored_messages() {
        let s = Store::default();
        s.put(
            &json!({
                "id": "r1", "previous_response_id": null,
                "output": [
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "hmm"}]},
                    {"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": "hi"}]},
                    {"type": "function_call", "call_id": "c", "name": "n", "arguments": "{}"},
                ],
            }),
            &[json!({"role": "user", "content": "u"})],
        );
        let inner = s.inner.lock().unwrap();
        assert_eq!(
            serde_json::to_value(&inner.entries[0].messages).unwrap(),
            json!([
                {"role": "user", "content": "u"},
                {"role": "assistant", "reasoning_content": "hmm",
                 "content": [{"type": "text", "text": "hi"}],
                 "tool_calls": [{"id": "c", "type": "function",
                                 "function": {"name": "n", "arguments": "{}"}}]},
            ])
        );
    }

    /// A chain's messages, oldest first; each read entry moves newest
    /// (responses_store.zig:105's History.conversation); the missing parent the
    /// exact refusal.
    #[test]
    fn the_conversation_chain() {
        let s = Store::default();
        s.put(&stored("r1", None, "one"), &[json!({"role": "user", "content": "u1"})]);
        s.put(&stored("r2", Some("r1"), "two"), &[json!({"role": "user", "content": "u2"})]);
        let msgs = s.conversation(&json!("r2")).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["content"], "u1");
        assert_eq!(msgs[2]["content"], "u2");
        // The read chain moved newest: r1 at the back after r2's read
        {
            let inner = s.inner.lock().unwrap();
            assert_eq!(inner.entries.last().unwrap().id, "r1");
        }
        // The missing parent
        let err = s.conversation(&json!("gone")).unwrap_err();
        assert_eq!(
            err.message,
            "previous response 'gone' is not stored here (store: false, deleted, or evicted): send the conversation's items instead"
        );
        // A non-string parent
        assert_eq!(
            s.conversation(&json!(5)).unwrap_err().message,
            "previous_response_id must be a string"
        );
    }

    /// Upstream: `responses_store.zig:153  test "a whole response keeps its own conversation and no stored parent, and a lookup miss is null"`.
    #[test]
    fn a_whole_response_keeps_its_own_conversation_and_no_stored_parent_and_a_lookup_miss_is_null() {
        let s = Store::default();
        let h = History {
            store: &s,
            owner: None,
        };
        let user = json!({"role": "user", "content": "x"});
        let one = [user.clone()];
        s.put(&json!({"id": "resp_p", "output": []}), &one);
        s.put(
            &json!({"id": "resp_d", "previous_response_id": "resp_p", "output": []}),
            &one,
        );
        let three = [user.clone(), user.clone(), user];
        s.put_whole(
            &json!({"id": "resp_c", "previous_response_id": "resp_p", "output": []}),
            &three,
        );
        assert_eq!(h.lookup("resp_d").unwrap().len(), 2);
        assert_eq!(h.lookup("resp_c").unwrap().len(), 3);
        assert_eq!(
            s.get("resp_c").unwrap().get("previous_response_id").unwrap(),
            "resp_p"
        );
        assert!(h.lookup("resp_x").is_none());
        assert!(h.conversation(&json!("resp_x")).is_err());
        assert_eq!(h.conversation(&json!("resp_c")).unwrap().len(), 3);
    }
}
