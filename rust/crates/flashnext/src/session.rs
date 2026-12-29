//! Session capacity and overhead sizing shared by session and snapshot
//! planning.
//!
//! Port of the pure host sizing functions of
//! `zig/src/families/flashnext/session.zig` (`bytesFor` `:318`,
//! `overheadFor` `:330`, `bytes` `:338`, `overhead` `:342`). The GPU session
//! owner — per-slot caches, selectors, `moveTo`/`normalizeGpu` and its Metal
//! `Buffer` fields (`session.zig:9-310`) — is not ported yet, so this module
//! carries only the arithmetic those functions share with
//! `window_config_test.zig:308`.

use crate::replay_buffers::KW;
use crate::shape::{FLASHNEXT_125B, Shape};
use crate::sources::MAXR;

/// Bytes of a session's caches for shape `s` at `capacity` rows
/// (`session.zig:318  Session.bytesFor`).
#[must_use]
pub fn bytes_for(s: Shape, has_mtp: bool, capacity: usize) -> u64 {
    let attn = s.attention_layer_count(has_mtp) as u64;
    let lin = s.linear_layers() as u64;
    let kv_row = s.kv_layer_bytes_per_token() as u64;
    let pool_block = s.pooled_bytes_per_block() as u64;
    let cap = capacity as u64;
    lin * (s.cs_row_bytes() as u64 + s.so_row_bytes() as u64)
        + attn * (cap * kv_row + cap.div_ceil(4) * pool_block)
        + overhead_for(s, has_mtp, capacity)
}

/// Metadata and selector bytes owned even when the original engine supplies
/// this slot's caches (`session.zig:330  Session.overheadFor`).
#[must_use]
pub fn overhead_for(s: Shape, has_mtp: bool, capacity: usize) -> u64 {
    let catch_n = s.attention_layer_count(has_mtp) as u64;
    let cap = capacity as u64;
    let blocks = cap / 4 + 1;
    let maxr = MAXR as u64;
    catch_n * (maxr * cap.div_ceil(4) * 4 + maxr * KW as u64 * 4 + 4096)
        + maxr * 17 * 64
        + 64
        + (blocks * 3 * 4).max(64)
        + (2 << 20)
}

/// Bytes of the 125B shape's session with MTP (`session.zig:338
/// Session.bytes`).
#[must_use]
pub fn bytes(capacity: usize) -> u64 {
    bytes_for(FLASHNEXT_125B, true, capacity)
}

/// Overhead of the 125B shape's session with MTP (`session.zig:342
/// Session.overhead`).
#[must_use]
pub fn overhead(capacity: usize) -> u64 {
    overhead_for(FLASHNEXT_125B, true, capacity)
}
