//! Read-only copies of the prompt cache and the disk tier for the dashboard:
//! plain data, no store touched.
//!
//! Port of `zig/src/core/prompt_cache_status.zig` (144 lines): the kept
//! states' copy. The disk tier's copy follows its module.

use crate::prompt_cache::{Snapshots, Store};
use tensorfold_core::engine_status::{DiskCache, EntryView, PromptCache};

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

/// The disk tier's copy (--learn-conversations), or None: no tier, nothing
/// to show.
///
/// Upstream: `prompt_cache_status.zig:87  pub fn Disk`.
pub fn disk_cache<F: Snapshots>(s: &mut Store<F>) -> Option<DiskCache> {
    let disk = s.disk.as_ref()?;
    let mut out = DiskCache {
        states: disk.states.len() as u64,
        held_bytes: disk.held(),
        cap_bytes: disk.cap,
        daily_cap_bytes: disk.daily,
        queue_len: disk.queue.len() as u64,
        read_rate_bps: disk.read_rate,
        read_ms_last: disk.file_io.read_ms_last,
        read_ms_ema: disk.file_io.read_ms_ema,
        write_ms_last: disk.file_io.write_ms_last,
        write_ms_ema: disk.file_io.write_ms_ema,
        read_ms_p50: disk.file_io.read_lat.percentile(0.5),
        read_ms_p95: disk.file_io.read_lat.percentile(0.95),
        write_ms_p50: disk.file_io.write_lat.percentile(0.5),
        write_ms_p95: disk.file_io.write_lat.percentile(0.95),
        last_read_ms: disk.file_io.last_read_ms,
        last_write_ms: disk.file_io.last_write_ms,
        written_bytes: disk.counts.written,
        read_bytes: disk.counts.read,
        reads: disk.counts.reads,
        writes: disk.counts.writes,
        skipped: disk.counts.skipped,
        failed: disk.counts.failed,
        evicted: disk.counts.evicted,
        verified: disk.counts.verified,
        differed: disk.counts.differed,
        waited: disk.counts.waited,
        failure_count: disk.failures.count,
        admission_retry_at: disk.admission.retry_at_value(),
        ..DiskCache::default()
    };
    if disk.failures.count > 0 {
        let at = ((disk.failures.count - 1) % crate::rows_write::RECORDS as u64) as usize;
        if let Some(f) = &disk.failures.records[at] {
            out.last_error = f.err.clone();
        }
    }
    if let Some(imprint) = &s.imprint {
        out.imprint_states = imprint.metas.len() as u64;
        out.imprint_bytes = imprint.total();
    }
    if let Some(fetch) = &disk.fetch {
        let c = fetch.snapshot();
        out.prefetch_made = c.counts.made;
        out.prefetch_used = c.counts.used;
        out.prefetch_freed = c.counts.freed;
        out.prefetch_failed = c.counts.failed;
        out.prefetch_cancelled = c.counts.cancelled;
        out.prefetch_timeouts = c.counts.timeouts;
        out.prefetch_held_reads = c.held_reads as u64;
        out.prefetch_held_bytes = c.held_bytes;
    }
    Some(out)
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

    /// Upstream: `prompt_cache_status_test.zig:65  test "the snapshot hides a disk tier the store lacks"`.
    #[test]
    fn the_snapshot_hides_a_disk_tier_the_store_lacks() {
        let fake = Fake::default();
        let mut s = CacheStore::new(fake, Rules::default(), 1 << 20);
        assert!(disk_cache(&mut s).is_none());
    }

    /// Upstream: `prompt_cache_status_test.zig:51  test "the snapshot keeps the most recently used entries when more are kept than it holds"`.
    #[test]
    fn the_snapshot_keeps_the_most_recently_used_entries_past_sixty_four() {
        let fake = Fake::default();
        let mut s = CacheStore::new(fake, Rules::default(), 1 << 20);
        for i in 0..100usize {
            s.entries.push(crate::prompt_cache::Entry {
                id: i as u64,
                serial: i as u64,
                tokens: Vec::new(),
                salt: None,
                decode_spans: Vec::new(),
                at: i as u32,
                saved: Box::new(()),
                bytes: 1,
                born: 0,
                used: 0,
                resume_credit: 0,
                last: Vec::new(),
                shared: false,
                seen: crate::prompt_cache::Seen {
                    last_ms: ((i * 37) % 100) as i64,
                    ..crate::prompt_cache::Seen::default()
                },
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
            });
        }
        let c = prompt_cache(&mut s);
        assert_eq!(c.entry_count, 100);
        for (i, e) in c.entries.iter().enumerate() {
            assert_eq!(e.last_access_ms, (99 - i) as i64);
        }
    }

    /// Port-added: the disk tier copy carries sizes, counters, failure ring,
    /// imprint and prefetch fields with the absent tier's defaults omitted.
    #[test]
    fn the_disk_copy_carries_the_rows_tier_fields() {
        let fake = Fake::default();
        let mut s = CacheStore::new(fake, Rules::default(), 1 << 20);
        let mut rows = crate::rows_store::Rows::default();
        rows.cap = 1 << 20;
        rows.daily = 1 << 18;
        rows.read_rate = 12.5;
        rows.file_io.read_ms_last = 2.0;
        rows.file_io.read_ms_ema = 1.5;
        rows.file_io.write_ms_last = 4.0;
        rows.file_io.write_ms_ema = 3.5;
        rows.file_io.last_read_ms = 999;
        rows.file_io.last_write_ms = 1000;
        rows.file_io.read_lat.observe(5.0);
        rows.file_io.read_lat.observe(100.0);
        rows.file_io.write_lat.observe(7.0);
        rows.counts.written = 11;
        rows.counts.read = 12;
        rows.counts.reads = 2;
        rows.counts.writes = 3;
        rows.counts.skipped = 4;
        rows.counts.failed = 5;
        rows.counts.evicted = 6;
        rows.counts.verified = 7;
        rows.counts.differed = 8;
        rows.counts.waited = 9;
        rows.failures.add(crate::rows_write::Failure {
            id: 1,
            generation: 1,
            name: Default::default(),
            at: 0,
            err: "WrongRows".into(),
        });
        rows.admission.set_retry_at(77);
        s.disk = Some(rows);
        let d = disk_cache(&mut s).expect("disk");
        assert_eq!(d.cap_bytes, 1 << 20);
        assert_eq!(d.daily_cap_bytes, 1 << 18);
        assert_eq!(d.read_rate_bps, 12.5);
        assert_eq!(d.read_ms_last, 2.0);
        assert_eq!(d.read_ms_ema, 1.5);
        assert_eq!(d.write_ms_last, 4.0);
        assert_eq!(d.write_ms_ema, 3.5);
        assert_eq!(d.read_ms_p50, 5.0);
        assert_eq!(d.read_ms_p95, 100.0);
        assert_eq!(d.write_ms_p50, 10.0);
        assert_eq!(d.last_read_ms, 999);
        assert_eq!(d.last_write_ms, 1000);
        assert_eq!(d.written_bytes, 11);
        assert_eq!(d.read_bytes, 12);
        assert_eq!((d.reads, d.writes, d.skipped, d.failed), (2, 3, 4, 5));
        assert_eq!((d.evicted, d.verified, d.differed, d.waited), (6, 7, 8, 9));
        assert_eq!(d.failure_count, 1);
        assert_eq!(d.last_error, "WrongRows");
        assert_eq!(d.admission_retry_at, 77);
    }
}
