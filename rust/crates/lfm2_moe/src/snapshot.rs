//! Kept prompt states: a stream's conv states and its keys and values through
//! `at` tokens.
//!
//! Port of `zig/src/families/lfm2_moe/snapshot.zig` host byte accounting and
//! state layout (`Snap`, `bytes`, row layout). Device buffer copies need Metal
//! and are not part of this slice.

use crate::config::{self, LAYERS};
use crate::state;

/// A row's keys or values for every kv head of one attention layer.
pub const ROW_BYTES: usize = config::KV_HEADS * config::HEAD_DIM * 2;

/// One state: conv states by conv layer, then keys and values
/// `[kv head][at][head dim]` by attention layer.
///
/// Upstream: `snapshot.zig:9  pub const Snap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub at: u32,
    pub bytes: Vec<u8>,
    pub draft: Option<Vec<u8>>,
}

/// Upstream: `snapshot.zig:14  pub fn bytes`.
#[must_use]
pub fn bytes(attention: &[bool; LAYERS], at: u32) -> u64 {
    let mut n: u64 = 0;
    for &a in attention {
        n += if a {
            2 * at as u64 * ROW_BYTES as u64
        } else {
            state::CONV_BYTES as u64
        };
    }
    n
}

/// The save copy plan: `(dst offset in snapshot, source kind/offset, length)`
/// for a cache at `at`, in `snapshot.zig:18` save order: conv states first, then
/// attention layers' keys and values by kv head.
///
/// Upstream: `snapshot.zig:18  pub fn save`.
#[must_use]
pub fn layout(attention: &[bool; LAYERS], at: u32, _capacity: usize) -> Vec<CopyPiece> {
    let mut out = Vec::new();
    let mut off = 0usize;
    for (layer, &a) in attention.iter().enumerate() {
        if !a {
            out.push(CopyPiece {
                layer,
                kv: None,
                head: None,
                offset: off,
                len: state::CONV_BYTES,
            });
            off += state::CONV_BYTES;
        } else {
            for kv in [false, true] {
                for h in 0..config::KV_HEADS {
                    let n = at as usize * config::HEAD_DIM * 2;
                    out.push(CopyPiece {
                        layer,
                        kv: Some(kv),
                        head: Some(h),
                        offset: off,
                        len: n,
                    });
                    off += n;
                }
            }
        }
    }
    out
}

/// One piece of a state copy: the snapshot destination offset and length, plus
/// the layer/head it comes from (conv layers have no head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyPiece {
    pub layer: usize,
    pub kv: Option<bool>,
    pub head: Option<usize>,
    pub offset: usize,
    pub len: usize,
}

/// Returns whether a restore into a cache at `cache_len` and capacity accepts a
/// state at `snap_at` (the position guard from `snapshot.zig:34 restore`).
#[must_use]
pub fn restore_ok(cache_len: usize, capacity: usize, snap_at: u32) -> bool {
    cache_len == 0 && snap_at as usize <= capacity
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `snapshot.zig:67  test "a state's bytes: fixed conv states, then a key and value row per kv head and attention layer a token"`.
    #[test]
    fn a_states_bytes_fixed_conv_states_then_a_key_and_value_row_per_kv_head_and_attention_layer_a_token()
    {
        let mut attention = [false; LAYERS];
        attention[2] = true;
        attention[6] = true;
        let fixed = (LAYERS - 2) * state::CONV_BYTES;
        assert_eq!(bytes(&attention, 0) as usize, fixed);
        assert_eq!(
            bytes(&attention, 1) as usize - bytes(&attention, 0) as usize,
            2 * 2 * config::KV_HEADS * config::HEAD_DIM * 2
        );
    }

    /// Port-added: the copy layout covers every byte of a state and refuses
    /// restores onto non-empty caches or past capacity.
    #[test]
    fn port_added_copy_layout_covers_state_bytes_and_restore_guard_checks_capacity() {
        let mut attention = [false; LAYERS];
        attention[2] = true;
        let layout = layout(&attention, 5, 64);
        let mut at = 0usize;
        for p in &layout {
            assert_eq!(p.offset, at);
            at += p.len;
        }
        assert_eq!(at as u64, bytes(&attention, 5));
        assert!(restore_ok(0, 64, 64));
        assert!(!restore_ok(0, 64, 65));
        assert!(!restore_ok(1, 64, 1));
    }
}
