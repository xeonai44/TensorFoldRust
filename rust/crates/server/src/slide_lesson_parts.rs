//! The examples and question references accumulated by one lesson writer.
//!
//! Port of `zig/src/server/slide_lesson_parts.zig` (31 lines). The port's
//! existing `Parts` struct in `slide_lesson` is re-exported; the newer
//! fields (`reserved`, `all`, thinking/asked/unasked lists, subject and
//! sibling words) are TODO(upstream: slide_lesson_parts.zig:8) for the
//! lesson-writer tranche that extends `lesson`.

pub use crate::slide_lesson::Parts;
