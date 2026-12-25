//! Cortheon: what a model reads before it answers.
//!
//! Port of `zig/src/server/cortheon/`. Existing modules reused where already
//! ported: `crate::phrase` (phrase.zig), `crate::seen` (seen.zig) and
//! `crate::live` (live.zig's snapshot). `quarantine` is ported here.

pub mod budget;
#[allow(clippy::module_inception)] // upstream path cortheon/cortheon.zig
pub mod cortheon;
pub mod r#loop;
pub mod checks;
pub mod html;
pub mod live;
pub mod memory;
pub mod program;
pub mod quarantine;
pub mod research;
pub mod search;
pub mod tools;
pub mod web;
#[cfg(test)]
mod fuzz;
