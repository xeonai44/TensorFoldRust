//! TF_SSE_KEEPALIVE_DELTA=1: a chat stream's keepalive as an empty content
//! delta, for clients that skip comments.
//!
//! Port of `zig/src/server/keepalive_delta.zig` (121 lines, 1 test).

use serde_json::{json, Map, Value};

/// The stream was closed; an event could not be delivered.
///
/// Upstream: `error{Closed}` (keepalive_delta.zig:28).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closed;

/// The stream's own out: its events, and its keepalive (a comment by default).
///
/// Upstream: `Out` (the vtable keepalive_delta.zig:26-32 builds over).
pub trait StreamOut {
    fn open(&mut self, prompt_len: usize) -> Result<(), Closed>;
    fn event(&mut self, payload: Option<Value>) -> Result<(), Closed>;
    fn reply(&mut self, status: u16, payload: Value);
    /// The stream's keepalive when no delta chunk can be built; a comment.
    fn keepalive(&mut self) -> Result<(), Closed> {
        self.event(None)
    }
}

/// A beat that replaces the stream's keepalive with an empty content delta.
///
/// Upstream: `Beat(Out)` (keepalive_delta.zig:9).
pub struct Beat<O: StreamOut> {
    pub to: O,
    pub id: String,
    pub created: i64,
    pub model: String,
}

impl<O: StreamOut> Beat<O> {
    pub fn new(to: O, id: impl Into<String>, created: i64, model: impl Into<String>) -> Beat<O> {
        Beat {
            to,
            id: id.into(),
            created,
            model: model.into(),
        }
    }

    /// A chat.completion.chunk of this stream: one choice, `{"content": ""}` as
    /// its delta, no finish reason.
    ///
    /// Upstream: `chunk` (keepalive_delta.zig:23).
    pub fn chunk(&self) -> Value {
        let mut delta = Map::new();
        delta.insert("content".into(), json!(""));
        let choice = json!({
            "index": 0,
            "delta": Value::Object(delta),
            "finish_reason": Value::Null,
        });
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [choice],
        })
    }
}

impl<O: StreamOut> StreamOut for Beat<O> {
    fn open(&mut self, prompt_len: usize) -> Result<(), Closed> {
        self.to.open(prompt_len)
    }

    fn event(&mut self, payload: Option<Value>) -> Result<(), Closed> {
        self.to.event(payload)
    }

    fn reply(&mut self, status: u16, payload: Value) {
        self.to.reply(status, payload);
    }

    fn keepalive(&mut self) -> Result<(), Closed> {
        let payload = self.chunk();
        self.to.event(Some(payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// openai.Out's shape: the stream's events and comment keepalive.
    struct Seen {
        events: Vec<String>,
        comments: usize,
    }

    impl StreamOut for Seen {
        fn open(&mut self, _: usize) -> Result<(), Closed> {
            Ok(())
        }
        fn event(&mut self, payload: Option<Value>) -> Result<(), Closed> {
            self.events.push(match payload {
                Some(p) => serde_json::to_string(&p).map_err(|_| Closed)?,
                None => "[DONE]".to_string(),
            });
            Ok(())
        }
        fn reply(&mut self, _: u16, _: Value) {}
        fn keepalive(&mut self) -> Result<(), Closed> {
            self.comments += 1;
            Ok(())
        }
    }

    /// Upstream: `keepalive_delta.zig:87  test "a delta keepalive is a whole chat chunk with an empty content delta; events pass through unchanged"`.
    #[test]
    fn a_delta_keepalive_is_a_whole_chat_chunk_with_an_empty_content_delta_events_pass_through_unchanged() {
        let mut b = Beat::new(Seen { events: Vec::new(), comments: 0 }, "chatcmpl-x", 1764900000, "glm");
        b.keepalive().unwrap();
        b.event(None).unwrap();
        assert_eq!(b.to.comments, 0);
        assert_eq!(b.to.events.len(), 2);
        let parsed: Value = serde_json::from_str(&b.to.events[0]).unwrap();
        let root = parsed.as_object().unwrap();
        assert_eq!(root.get("id").unwrap(), "chatcmpl-x");
        assert_eq!(root.get("object").unwrap(), "chat.completion.chunk");
        assert_eq!(root.get("created").unwrap(), 1764900000i64);
        assert_eq!(root.get("model").unwrap(), "glm");
        let choice = root.get("choices").unwrap().as_array().unwrap()[0]
            .as_object()
            .unwrap();
        assert_eq!(choice.get("index").unwrap(), 0);
        assert_eq!(
            choice.get("delta").unwrap().get("content").unwrap(),
            ""
        );
        assert!(choice.get("finish_reason").unwrap().is_null());
        assert_eq!(b.to.events[1], "[DONE]");
        // Port-added: the underlying stream's comment keepalive still stands when Beat is not used.
        let mut plain = Seen { events: Vec::new(), comments: 0 };
        plain.keepalive().unwrap();
        assert_eq!(plain.comments, 1);
    }
}
