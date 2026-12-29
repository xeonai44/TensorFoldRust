//! `TF_QWEN_MERGE_WIDE`: the decode attention merge with a thread per head
//! value (`tf_q35_attn_merge_wide`).
//!
//! Port of `zig/src/families/qwen3_5/cuda_merge_wide.zig` (37 lines), including
//! its inline walk at `:31`.

use std::sync::atomic::{AtomicU8, Ordering};

use tensorfold_core::{environment_read, profile};

/// The environment switch read once.
///
/// Upstream: `cuda_merge_wide.zig:15` `"TF_QWEN_MERGE_WIDE"`.
pub const SWITCH_NAME: &str = "TF_QWEN_MERGE_WIDE";

/// Threads a (head, row) block for the warp kernel.
///
/// Upstream: `cuda_merge_wide.zig:5  pub const warp_threads`.
pub const WARP_THREADS: usize = 32;
/// Threads a (head, row) block when each head value gets its own thread.
///
/// Upstream: `cuda_merge_wide.zig:6  pub const wide_threads`.
pub const WIDE_THREADS: usize = 256;

/// 0 unread, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the decode merge runs the wide kernel: the switch, read once.
///
/// Upstream: `cuda_merge_wide.zig:11  pub fn on`.
#[must_use]
pub fn on() -> bool {
    let mut v = STATE.load(Ordering::Relaxed);
    if v == 0 {
        let profile_raw = profile::lookup(SWITCH_NAME);
        let enabled =
            environment_read::value::<Option<bool>>(SWITCH_NAME, profile_raw.as_deref(), None)
                .ok()
                .flatten()
                .unwrap_or(false);
        v = if enabled { 2 } else { 1 };
        STATE.store(v, Ordering::Relaxed);
    }
    v == 2
}

/// The merge kernel for `wide`: the wide one when set, else the warp one.
///
/// Upstream: `cuda_merge_wide.zig:22  pub fn kernel`.
#[must_use]
pub fn kernel<T: Copy>(wide: bool, warp: T, thread_per_value: T) -> T {
    if wide { thread_per_value } else { warp }
}

/// The merge's block width for `wide`.
///
/// Upstream: `cuda_merge_wide.zig:27  pub fn threads`.
#[must_use]
pub fn threads(wide: bool) -> usize {
    if wide { WIDE_THREADS } else { WARP_THREADS }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::HEAD_DIM;

    /// Mirrors `cuda_merge_wide.zig:31  test "Qwen merge wide: a warp a head and
    /// row unless set, then a thread a value"`.
    #[test]
    fn qwen_merge_wide_a_warp_a_head_and_row_unless_set_then_a_thread_a_value() {
        assert_eq!(1, kernel(false, 1u8, 2));
        assert_eq!(2, kernel(true, 1u8, 2));
        assert_eq!(32, threads(false));
        assert_eq!(256, threads(true));
        assert_eq!(HEAD_DIM, WIDE_THREADS);
    }

    /// Port-added: the switch is a registered profile name and reading it is
    /// idempotent (a pure read, no value asserted).
    #[test]
    fn port_added_switch_is_registered_and_read_is_stable() {
        assert_eq!(
            profile::registered(SWITCH_NAME),
            Some(profile::Switch::TfQwenMergeWide)
        );
        let first = on();
        assert_eq!(first, on());
    }
}
