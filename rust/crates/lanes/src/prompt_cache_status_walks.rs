//! Host walks for the prompt-cache status snapshot and state-name stem.
//!
//! Mirrors the two remaining walks of `zig/src/core/prompt_cache_status_test.zig`
//! (`:21` counts/most-recent touch and `:71` state name stem). Labelled
//! adaptation: the port has no process-global `named` flag; `Seen::of` takes
//! its named/dashboard switch explicitly, and the store is built without a
//! disk tier (as in the upstream walk).

use crate::prompt_cache::{Entry, Rules, Seen, Store};
use crate::prompt_cache_fake::Fake;
use crate::prompt_cache_status::prompt_cache;
use tensorfold_core::rows_chain::{self, Keying};

fn entry(at: u32, seen: Seen) -> Entry {
    Entry {
        id: 0,
        serial: 0,
        tokens: vec![1, 2],
        salt: None,
        decode_spans: Vec::new(),
        at,
        saved: Box::new(()),
        bytes: u64::from(at) * 4,
        born: 0,
        used: 1,
        resume_credit: 0,
        last: Vec::new(),
        shared: false,
        seen,
        branched: false,
        rewind: false,
        intermediate: false,
        ext: Vec::new(),
        borrowers: 0,
        images: Vec::new(),
        image_frame: 0,
        image_noted: false,
        expired: false,
        removed_as: crate::prompt_cache_miss::Reason::None,
        gone: crate::why::Reason::None,
    }
}

/// Upstream: `prompt_cache_status_test.zig:21  test "the snapshot copies counts and the most recent touch"`.
#[test]
fn snapshot_copies_counts_and_the_most_recent_touch() {
    let fake = Fake::default();
    let mut s = Store::new(fake, Rules::default(), 1 << 20);
    s.counts.hits = 7;
    s.counts.misses = 3;
    s.counts.kept = 9;
    s.counts.evicted = 2;
    s.counts.refused = 1;
    s.counts.failed = 4;
    s.held = 500_000;
    s.hold = true;
    s.entries.push(entry(
        256,
        Seen {
            created_ms: 10,
            last_ms: 300,
            hits: 2,
            ..Seen::default()
        },
    ));
    s.entries.push(entry(
        512,
        Seen {
            created_ms: 20,
            last_ms: 200,
            hits: 5,
            ..Seen::default()
        },
    ));
    let view = prompt_cache(&mut s);
    assert_eq!(view.hits, 7);
    assert_eq!(view.misses, 3);
    assert_eq!(view.kept, 9);
    assert_eq!(view.evicted, 2);
    assert_eq!(view.refused, 1);
    assert_eq!(view.failed, 4);
    assert_eq!(view.budget_bytes, 1 << 20);
    assert!(view.hold);
    assert_eq!(view.entry_count, 2);
    assert_eq!(view.last_access_ms, 300);
    // most recently used first, not the newest kept
    assert_eq!(view.entries[0].at, 256);
    assert_eq!(view.entries[0].created_at_ms, 10);
    assert_eq!(view.entries[0].hits, 2);
    assert_eq!(view.entries[1].at, 512);
}

/// Upstream: `prompt_cache_status_test.zig:71  test "an entry's id is its state name's stem, as the disk tier names the file"`.
#[test]
fn an_entrys_id_is_its_state_names_stem_as_the_disk_tier_names_the_file() {
    let tokens = [5u32, 6, 7, 8];
    assert_eq!(Seen::of(&tokens, &[], 3, false).id, [0; 16]); // dashboard off
    let seen = Seen::of(&tokens, &[], 3, true);
    let name = rows_chain::state(
        Keying {
            identity: 0,
            block: 0,
            ..Keying::default()
        },
        &tokens,
        &[],
        &[],
        3,
    );
    assert_eq!(seen.id, rows_chain::stem(name));
    let other = [5u32, 6, 7, 9];
    assert_ne!(seen.id, Seen::of(&other, &[], 3, true).id);
    assert!(seen.created_ms > 0 && seen.created_ms == seen.last_ms);
}
