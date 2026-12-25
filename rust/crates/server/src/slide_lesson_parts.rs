//! The examples and question references accumulated by one lesson writer.
//!
//! Port of `zig/src/server/slide_lesson_parts.zig` (31 lines). The port's
//! `Parts` struct in `slide_lesson` is re-exported; it now carries the
//! newer fields (`reserved`, `all`, thinking/asked/unasked lists, subject
//! and sibling words) populated by the parity lesson writer.

pub use crate::slide_lesson::Parts;
