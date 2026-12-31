//! Captured TF_EXPLAIN checks for Qwen3.5's native Metal selectors; no Metal
//! SDK or device.
//!
//! Mirrors `zig/src/families/qwen3_5/explain_test.zig` (76 lines; 3 walks).
//! Labelled adaptation: Rust unit tests run in parallel while core's seen set
//! is process-wide, so each walk holds a local mutex and resets the core seen
//! set before and after (upstream's `core.resetForTest()` / `defer`).

use std::sync::{Mutex, MutexGuard};

use tensorfold_core::explain;

use crate::explain::{attention, head, projection, recurrence, storage, width};

static EXPLAIN_LOCK: Mutex<()> = Mutex::new(());

struct Guard {
    _lock: MutexGuard<'static, ()>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        explain::reset_for_test();
    }
}

fn test_guard() -> Guard {
    let lock = EXPLAIN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    explain::reset_for_test();
    Guard { _lock: lock }
}

fn count(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

/// Mirrors `explain_test.zig:8  test "TF_EXPLAIN Qwen Metal projection names
/// every registered n/k pair identically off and on"`.
#[test]
fn projection_names_every_registered_n_k_pair_identically_off_and_on() {
    let _guard = test_guard();
    let shapes: [(usize, usize); 7] = [
        (6144, 2048),
        (2048, 2048),
        (16, 2048),
        (4096, 2048),
        (512, 2048),
        (2048, 6144),
        (248320, 2048),
    ];
    let mut buf: Vec<u8> = Vec::new();
    for &(n, k) in &shapes {
        let mut off: Vec<u8> = Vec::new();
        let without = projection(n, k, 17, false, Some(&mut off)).expect("registered shape");
        let with = projection(n, k, 17, true, Some(&mut buf)).expect("registered shape");
        assert_eq!(without, with);
        assert!(off.is_empty());
    }
    assert!(projection(7, 9, 1, false, None).is_none());
    let text = std::str::from_utf8(&buf).expect("utf8");
    assert_eq!(
        shapes.len(),
        count(text, "TF_EXPLAIN qwen_metal_projection")
    );
    assert!(text.contains("chosen=qmm_248320_2048"));
    assert_eq!(
        shapes.len(),
        count(text, "other fixed QMM kernels: their n/k differs")
    );
}

/// Mirrors `explain_test.zig:31  test "TF_EXPLAIN Qwen Metal cache,
/// recurrence and head decisions are unchanged"`.
#[test]
fn cache_recurrence_and_head_decisions_are_unchanged() {
    let _guard = test_guard();
    let mut buf: Vec<u8> = Vec::new();
    let mut off: Vec<u8> = Vec::new();
    assert!(!attention(false, 1, 4096, false, Some(&mut off)));
    assert!(!attention(false, 1, 4096, true, Some(&mut buf)));
    assert!(attention(true, 16, 131072, true, Some(&mut buf)));
    assert!(!recurrence(false, 1, false, Some(&mut off)));
    assert!(!recurrence(false, 1, true, Some(&mut buf)));
    assert!(recurrence(true, 32, true, Some(&mut buf)));
    assert!(!head(false, 1, false, Some(&mut off)));
    assert!(!head(false, 1, true, Some(&mut buf)));
    assert!(head(true, 32, true, Some(&mut buf)));
    assert!(off.is_empty());
    let text = std::str::from_utf8(&buf).expect("utf8");
    let paged_attention = "chosen=qwen35_keys_paged + qwen35_attn_partial_paged + attn_merge";
    assert!(text.contains(paged_attention));
    assert!(text.contains("chosen=gdn_pre + gdn_chain(record=1) + gdn_post"));
    assert!(text.contains("chosen=qmm_248320_2048 (all rows)"));
    assert!(text.contains("contiguous kernels: this cache has a paged layout"));
    assert!(text.contains("snapshot recording is required for draft acceptance/replay"));
    assert!(text.contains("last-only: verification requested every row's logits"));
}

/// Mirrors `explain_test.zig:52  test "TF_EXPLAIN Qwen Metal wide-lane and
/// storage admission retain decisions"`.
#[test]
fn wide_lane_and_storage_admission_retain_decisions() {
    let _guard = test_guard();
    let mut buf: Vec<u8> = Vec::new();
    let mut off: Vec<u8> = Vec::new();
    assert_eq!(1, width(1, false, Some(&mut off)));
    assert_eq!(1, width(1, true, Some(&mut buf)));
    assert_eq!(16, width(16, true, Some(&mut buf)));
    assert!(!storage(false, false, Some(&mut off)));
    assert!(!storage(false, true, Some(&mut buf)));
    assert!(storage(true, true, Some(&mut buf)));
    assert!(off.is_empty());
    let text = std::str::from_utf8(&buf).expect("utf8");
    assert!(text.contains("wide lanes: real-weight exactness qualification failed"));
    assert!(text.contains("wide multi-row output and committed state matched exactly"));
    assert!(text.contains("a full pool returns LaneMemory"));
}
