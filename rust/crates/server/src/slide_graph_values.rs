//! The fact graph's JSON values and small word helpers, for
//! slide_graph.
//!
//! Port of `zig/src/server/slide_graph_values.zig` (97 lines). The
//! graph's own implementation carries these helpers inline (Rust module
//! boundaries); this module re-exports them for callers that cite the
//! upstream file.

pub use crate::slide_graph::{
    is_common, neuron_list, now_ms, records, round4, share_word, string_list, Error, Fact, Save,
    SaveState,
};
use serde_json::{json, Value};

/// A JSON array of strings (upstream `slide_graph_values.zig:29 strings`).
pub fn strings(xs: &[String]) -> Value {
    json!(xs)
}

/// Copies of every string (upstream `slide_graph_values.zig:51 dupeAll`).
pub fn dupe_all(xs: &[String]) -> Vec<String> {
    xs.to_vec()
}

/// {"state", "at", "seconds", "bytes", "files", "message"} (upstream
/// `slide_graph_values.zig:71 saveValue`).
pub fn save_value(s: &Save) -> Value {
    let mut o = serde_json::Map::new();
    o.insert("state".into(), json!(s.state.as_str()));
    o.insert("at".into(), json!(s.at));
    if s.state == SaveState::Saving {
        return Value::Object(o);
    }
    o.insert("seconds".into(), json!((s.seconds * 10.0).round() / 10.0));
    o.insert("bytes".into(), json!(s.bytes));
    o.insert("files".into(), json!(s.files));
    if !s.message.is_empty() {
        o.insert("message".into(), json!(s.message));
    }
    Value::Object(o)
}

/// Records fallback for a fact (upstream `slide_graph_values.zig:36
/// records`).
pub fn records_of(f: &Fact) -> Vec<crate::slide_answers::Answer> {
    records(f)
}

/// (upstream `slide_graph_values.zig:17 int` — strict JSON integer)
pub fn int(v: Option<&Value>) -> Result<i64, Error> {
    v.and_then(Value::as_i64).ok_or(Error::BadGraph)
}
