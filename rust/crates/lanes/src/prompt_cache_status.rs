//! Read-only copies of the prompt cache and the disk tier for the dashboard:
//! plain data, no store touched.
//!
//! Port of `zig/src/core/prompt_cache_status.zig` (144 lines): the kept
//! states' copy. The disk tier's copy follows its module.

use crate::prompt_cache::{Snapshots, Store};
use tensorfold_core::engine_status::{EntryView, PromptCache};

/// The kept states' copy: counts, capacity, spare bytes and the most recently
/// used entries, most recent first.
///
/// Upstream: `prompt_cache_status.zig:48  pub fn PromptCache`.
pub fn prompt_cache<F: Snapshots>(s: &mut Store<F>) -> PromptCache {
    let spare = s.family.spare();
    let mut out = PromptCache {
        states: s.entries.len() as u64,
        bytes: s.held + spare,
        hits: s.counts.hits,
        misses: s.counts.misses,
        miss_reasons: s.miss_counts,
        kept: s.counts.kept,
        evicted: s.counts.evicted,
        refused: s.counts.refused,
        failed: s.counts.failed,
        budget_bytes: s.budget,
        spare_bytes: spare,
        hold: s.hold,
        entry_count: s.entries.len() as u64,
        ..PromptCache::default()
    };
    let mut n: usize = 0; // the copy keeps the most recently used, sorted newest first by insertion
    for e in &s.entries {
        out.last_access_ms = out.last_access_ms.max(e.seen.last_ms);
        let mut i = n.min(out.entries.len());
        if i == out.entries.len() && out.entries[i - 1].last_access_ms >= e.seen.last_ms {
            continue;
        }
        if i == out.entries.len() {
            i -= 1;
        } else {
            n += 1;
        }
        while i > 0 && out.entries[i - 1].last_access_ms < e.seen.last_ms {
            out.entries[i] = out.entries[i - 1];
            i -= 1;
        }
        out.entries[i] = EntryView {
            id: e.seen.id,
            at: e.at,
            bytes: e.bytes,
            shared: e.shared,
            branched: e.branched,
            borrowers: e.borrowers,
            last_access_ms: e.seen.last_ms,
            created_at_ms: e.seen.created_ms,
            hits: e.seen.hits,
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Rules, Store as CacheStore};
    use crate::prompt_cache_fake::Fake;

    /// The copy names the counts and the most recently used entries first.
    #[test]
    fn the_status_copy_names_the_most_recent_entries() {
        let mut fake = Fake::default();
        let mut s = CacheStore::new(
            fake.clone(),
            Rules { lookahead: 1, min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9];
        let p = s.begin(&t1, 5, &[], &[], std::ptr::null_mut(), &[]);
        fake.pass(&mut s, &t1, &p);
        let t2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p = s.begin(&t2, 6, &[], &[], std::ptr::null_mut(), &[]);
        fake.pass(&mut s, &t2, &p);
        assert_eq!(s.entries.len(), 2);
        s.entries[0].seen.last_ms = 10;
        s.entries[1].seen.last_ms = 20;
        s.entries[0].seen.hits = 3;
        s.hold = true;
        let held = s.held;
        let c = prompt_cache(&mut s);
        assert_eq!((c.states, c.entry_count), (2, 2));
        assert_eq!(c.last_access_ms, 20);
        assert_eq!(c.entries[0].last_access_ms, 20); // most recent first
        assert_eq!(c.entries[1].hits, 3);
        assert_eq!(c.bytes, held + c.spare_bytes);
        assert!(c.hold);
    }
}
