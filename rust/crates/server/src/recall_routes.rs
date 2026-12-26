//! GET and DELETE /v1/recall: Recall's record (not the prompt cache's
//! learned states), its state and its emptying.
//!
//! Port of `zig/src/server/recall_routes.zig` (123 lines). The HTTP handlers
//! are reduced to the pure reply values and refusal messages the axum layer
//! will wrap (the axum recall routes are not registered yet); the record
//! itself is the ported `tensorfold_lanes::recall_store`.

use serde_json::{json, Map, Value};
use tensorfold_lanes::recall_store::{self, Store};

/// Upstream: `recall_routes.zig:12  pub const path`.
pub const PATH: &str = "/v1/recall";

/// Upstream: `recall_routes.zig:31  const read_only`.
pub const READ_ONLY: &str = "this server reads the record only (--recall-read-only, or another server writes it): empty it from the server that writes it";

/// Upstream: `recall_routes.zig:33  const unlinked`'s format text.
pub fn unlinked(why: &str) -> String {
    format!(
        "the record was not emptied on disk: {why}. Its memory is empty, and the server adds nothing to it until a DELETE removes every chunk file"
    )
}

/// The refusal when Recall is off.
///
/// Upstream: `recall_routes.zig:37  fn off`.
pub const OFF: &str = "Recall is off: serve with --recall";

/// The `{"error": {"message": ...}}` body a refusal sends.
///
/// Upstream: `recall_routes.zig:40  fn refuse`.
#[must_use]
pub fn refusal(message: &str) -> Value {
    json!({"error": {"message": message}})
}

/// The record's state in a word: on, read-only, or one of the reasons it
/// stopped adding.
///
/// Upstream: `recall_routes.zig:47  pub fn state`.
#[must_use]
pub fn state(s: &Store, st: &recall_store::Stats) -> &'static str {
    if s.read_only {
        return "read-only";
    }
    if !s.writes {
        return "read-only: another server writes this record";
    }
    if st.left {
        return "reading: an empty left a chunk file, nothing more is added";
    }
    if st.writes {
        "on"
    } else {
        "reading: a write failed, nothing more is added"
    }
}

/// The GET body: what the record holds and how its copies land.
///
/// Upstream: `recall_routes.zig:54  fn value`.
#[must_use]
pub fn value(s: &Store) -> Value {
    let st = s.stats();
    let mut o = Map::new();
    o.insert("state".into(), json!(state(s, &st)));
    o.insert("directory".into(), json!(s.dir));
    o.insert("tokenizer".into(), json!(s.identity.short()));
    o.insert("vocab".into(), json!(s.identity.vocab));
    o.insert("first_written_by".into(), json!(s.name));
    for (key, n) in [
        ("ids", st.ids),
        ("disk_bytes", st.disk_bytes),
        ("ram_bytes", st.ram_bytes),
        ("cap_bytes", st.cap_bytes),
        ("added_ids", st.added),
        ("already_held_ids", st.held),
    ] {
        o.insert(key.into(), json!(n));
    }
    o.insert(
        "copies".into(),
        json!({
            "proposals": st.proposals,
            "proposed": st.proposed,
            "accepted": st.accepted,
        }),
    );
    let bands: Vec<Value> = st
        .rates
        .iter()
        .zip(recall_store::BANDS)
        .map(|(rate, from)| json!({"matched_from": from, "landing_rate": rate}))
        .collect();
    o.insert("bands".into(), Value::Array(bands));
    o.insert("probe_every".into(), json!(st.probe_every));
    Value::Object(o)
}

/// The startup line: the record's state, size and place.
///
/// Upstream: `recall_routes.zig:89  pub fn line`.
#[must_use]
pub fn line(s: &Store) -> String {
    let st = s.stats();
    format!(
        "recall: {}, {} ids ({} MiB on disk of {} MiB, {} MiB in RAM) in {}, tokenizer {}",
        state(s, &st),
        st.ids,
        st.disk_bytes >> 20,
        st.cap_bytes >> 20,
        st.ram_bytes >> 20,
        s.dir,
        s.identity.short(),
    )
}

/// The DELETE success body (`{"emptied": true}`).
///
/// Upstream: `recall_routes.zig:28  conn.sendJson(200, "{\"emptied\": true}")`.
#[must_use]
pub fn emptied() -> Value {
    json!({"emptied": true})
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensorfold_lanes::recall_store::{Identity, Options};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tf-recall-routes-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Upstream: `recall_routes.zig:97  test "the record's state and size as
    /// GET reports them, and its state in a word"`.
    ///
    /// Adaptation: upstream's Zig temporary directory becomes a unique
    /// `std::env::temp_dir` folder; the store is the ported
    /// `lanes::recall_store::Store`.
    #[test]
    fn the_records_state_and_size_as_get_reports_them_and_its_state_in_a_word() {
        let dir = tmp_dir("get");
        let id = Identity {
            digest: [3u8; 32],
            vocab: 1000,
            name: "m".to_string(),
        };
        let options = Options {
            dir: dir.to_string_lossy().into_owned(),
            cap_bytes: 64 << 20,
            read_only: false,
        };
        let mut s = Store::open(id.clone(), options).expect("open store");
        s.admission.floor = 0;
        let mut prompt = [0u32; 300];
        for (i, t) in prompt.iter_mut().enumerate() {
            *t = ((i * 37) % 1000) as u32;
        }
        s.read_prompt(&prompt, 0);
        let v = value(&s);
        assert_eq!(v["state"], "on");
        assert_eq!(v["ids"], 301);
        assert_eq!(v["bands"].as_array().map(Vec::len), Some(3));
        assert_eq!(v["copies"]["proposals"], 0);
        s.empty().expect("empty");
        assert_eq!(value(&s)["ids"], 0);
        let ro = Store::open(
            id,
            Options {
                dir: dir.to_string_lossy().into_owned(),
                cap_bytes: 64 << 20,
                read_only: true,
            },
        )
        .expect("open read-only");
        assert_eq!(state(&ro, &ro.stats()), "read-only");
        assert_eq!(refusal(OFF), json!({"error": {"message": OFF}}));
        assert_eq!(emptied(), json!({"emptied": true}));
        assert!(line(&s).starts_with("recall: on, 0 ids ("));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
