//! Small specification-built in-memory containers for reader and
//! corruption-control tests.
//!
//! Port of `zig/src/core/exlr8_fixture.zig` (31 lines).

use crate::exlr8_metadata::{Error, View};
use serde_json::{Value, json};

/// One tensor of the fixture.
pub struct Item<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// An in-memory EXLR8 image over the metadata document and the items, parsed
/// as a view (exlr8_fixture.zig:5). The image is leaked so the view may borrow
/// it, as upstream's arena owns it for the test's life.
///
/// # Errors
/// The metadata's or header's refusal.
pub fn view(metadata: &Value, items: &[Item<'_>]) -> Result<View<'static>, Error> {
    let md = serde_json::to_string(metadata).expect("a JSON value writes");
    let mut header = format!("{{\"__metadata__\":{md}");
    let mut size = 0usize;
    for item in items {
        let name = serde_json::to_string(item.name).expect("a string writes");
        let desc = json!({
            "dtype": item.dtype,
            "shape": item.shape,
            "data_offsets": [size, size + item.bytes.len()],
        });
        header.push_str(&format!(",{name}:{desc}"));
        size += item.bytes.len();
    }
    header.push('}');
    let mut memory = vec![0u8; 8 + header.len() + size];
    memory[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
    memory[8..8 + header.len()].copy_from_slice(header.as_bytes());
    let mut at = 8 + header.len();
    for item in items {
        memory[at..at + item.bytes.len()].copy_from_slice(item.bytes);
        at += item.bytes.len();
    }
    let memory: &'static [u8] = Box::leak(memory.into_boxed_slice());
    View::parse(memory)
}

/// The 64-byte `i64[8]` record of the fields, little-endian
/// (exlr8_fixture.zig:27).
pub fn record(fields: [i64; 8]) -> Vec<u8> {
    fields.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The image parses as a view over its metadata and tensors, and a record
    /// is the eight words (exlr8_fixture.zig:5).
    #[test]
    fn the_fixture_builds_a_view_and_a_record() {
        let metadata = json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let bytes = [1u8, 2, 3, 4];
        let items = [Item {
            name: "t",
            dtype: "U8",
            shape: &[4],
            bytes: &bytes,
        }];
        let v = view(&metadata, &items).unwrap();
        assert_eq!(v.get("t").unwrap().data, bytes);
        assert!(v.get("missing").is_none());
        let rec = record([1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(rec.len(), 64);
        assert_eq!(&rec[..8], &1i64.to_le_bytes());
        assert_eq!(&rec[56..], &8i64.to_le_bytes());
    }
}
