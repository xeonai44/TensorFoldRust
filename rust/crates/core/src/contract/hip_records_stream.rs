//! Gate 5 for every plain and SwiGLU stream specialization; group size is a runtime argument.
//!
//! Port of `zig/src/core/contract/hip_records_stream.zig` (22 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;

/// Every plain and SwiGLU stream specialization's records, joined.
///
/// Upstream: `hip_records_stream.zig:21  pub const records`.
pub fn records() -> Vec<Record> {
    let mut out = super::hip_records_stream_plain::RECORDS.to_vec();
    out.extend_from_slice(&super::hip_records_stream_swiglu::RECORDS);
    out
}
