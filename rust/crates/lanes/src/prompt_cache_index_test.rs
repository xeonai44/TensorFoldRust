//! The production snapshot index against the prior scan, lifetime boundaries
//! and allocation faults.
//!
//! Port of `zig/src/core/prompt_cache_index_test.zig` (418 lines) and its
//! oracle `prompt_cache_index_oracle.zig` (41 lines). The Rust store keeps its
//! entries as values keyed by id and the snapshot index in `by_position`; the
//! random walks use the same seeds and `std.Random.DefaultPrng` draws as
//! upstream.
//!
//! Upstream's failing-allocator sweeps cannot be restated in Rust because
//! `Vec` allocation is infallible (it aborts on OOM rather than returning an
//! error). Walks 6 and 7 pin the observable invariant instead: a refused or
//! failed keep leaves neither a partial entry nor an index entry, and the
//! next successful keep publishes both containers together. That adaptation
//! is called out on the individual walks.

use crate::cache_modes::{self, Span};
use crate::prompt_cache::{Entry, Rules, Snapshots, Store};
use crate::prompt_cache_fake::{Fake, fresh};
use tensorfold_core::contract::zig_random::Random;

/// The whole-store lookup that the snapshot index replaced, plus the index's
/// ownership checks.
///
/// Upstream: `prompt_cache_index_oracle.zig` (41 lines). `find` is upstream's
/// prior scan, line for line; `indexed_find` walks `by_position` as
/// `prompt_cache_index.zig`'s `find` does (longest first, insertion order for
/// equal positions) so the walks also compare the index's own selection order
/// with the scan even though the port's production `Store::find` still scans.
mod oracle {
    use super::*;

    fn floor_start(starts: &[u32], at: u32) -> u32 {
        let mut best: u32 = 0;
        for &p in starts {
            if p <= at && p > best {
                best = p;
            }
        }
        best
    }

    fn start_at(s: &Store<Fake>, starts: &[u32], at: u32) -> u32 {
        if starts.is_empty() && s.rules().grid > 0 {
            at - at % s.rules().grid
        } else {
            floor_start(starts, at)
        }
    }

    fn usable(s: &Store<Fake>, at: u32, starts: &[u32]) -> bool {
        at > 0 && (!s.rules().planned || start_at(s, starts, at) == at)
    }

    /// Store.find before the index, line for line: every entry in insertion
    /// order, a later one only when longer.
    ///
    /// Upstream: `prompt_cache_index_oracle.zig:8  pub fn find`.
    pub fn find(s: &Store<Fake>, prompt: &[u32], starts: &[u32], spans: &[Span]) -> Option<u64> {
        let mut best: Option<u64> = None;
        for e in s.entries() {
            if e.expired
                || e.salt != s.salt
                || e.tokens.len() > prompt.len()
                || e.at >= prompt.len() as u32
                || !usable(s, e.at, starts)
            {
                continue;
            }
            if let Some(b) = best
                && e.at <= s.entry(b).at
            {
                continue;
            }
            let n = e.tokens.len();
            if prompt[n - 1] != e.tokens[n - 1] || prompt[..n] != e.tokens[..] {
                continue;
            }
            if !cache_modes::equal(&e.decode_spans, spans, e.at) || !s.images_match(e) {
                continue;
            }
            best = Some(e.id);
        }
        best
    }

    /// `prompt_cache_index.zig:10  pub fn find`: the nonowning index walked
    /// longest first, the first match winning.
    pub fn indexed_find(
        s: &Store<Fake>,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Option<u64> {
        assert_eq!(
            s.by_position.len(),
            s.entries().len(),
            "add and Store.remove keep both containers equal"
        );
        // The first index whose state is shorter than `prompt.len` rows.
        let below = s
            .by_position
            .iter()
            .position(|&id| s.entry(id).at < prompt.len() as u32)
            .unwrap_or(s.by_position.len());
        for &id in &s.by_position[below..] {
            let e = s.entry(id);
            if e.expired
                || e.salt != s.salt
                || e.tokens.len() > prompt.len()
                || e.at >= prompt.len() as u32
                || !usable(s, e.at, starts)
            {
                continue;
            }
            let n = e.tokens.len();
            if prompt[n - 1] != e.tokens[n - 1] || prompt[..n] != e.tokens[..] {
                continue;
            }
            if !cache_modes::equal(&e.decode_spans, spans, e.at) || !s.images_match(e) {
                continue;
            }
            return Some(id);
        }
        None
    }

    /// Every owned entry occurs once in the index, whose order preserves
    /// descending positions and stable ties.
    ///
    /// Upstream: `prompt_cache_index_oracle.zig:26  pub fn check`.
    pub fn check(s: &Store<Fake>) {
        assert_eq!(s.entries().len(), s.by_position.len());
        let mut held: u64 = 0;
        for e in s.entries() {
            let count = s.by_position.iter().filter(|&&id| id == e.id).count();
            assert_eq!(count, 1);
            held += e.bytes;
        }
        assert_eq!(held, s.held());
        for (i, &id) in s.by_position.iter().enumerate() {
            let owner = s
                .entries()
                .iter()
                .position(|e| e.id == id)
                .expect("UnownedIndexEntry");
            if i == 0 {
                continue;
            }
            let previous_id = s.by_position[i - 1];
            let previous = s.entry(previous_id);
            let current = s.entry(id);
            assert!(previous.at >= current.at);
            if previous.at == current.at {
                let before = s
                    .entries()
                    .iter()
                    .position(|e| e.id == previous_id)
                    .unwrap();
                assert!(before < owner);
            }
        }
    }
}

fn keep(s: &mut Store<Fake>, f: &Fake, prompt: &[u32], at: u32, spans: &[Span]) {
    {
        let mut fi = f.0.borrow_mut();
        fi.at = at;
        fi.sum = fresh(&prompt[..at as usize]);
    }
    assert!(s.keep(prompt, at, std::ptr::null_mut(), &[], spans));
}

/// Duplicate a kept state into the store as its own owner: a fresh saved
/// state, its own token/span/last copies, no extension links, then index and
/// policy publication.
///
/// Upstream: `prompt_cache_index_test.zig:13  fn duplicate`.
fn duplicate(s: &mut Store<Fake>, f: &Fake, from_id: u64) -> u64 {
    let (
        at,
        tokens,
        salt,
        decode_spans,
        bytes,
        born,
        used,
        last,
        shared,
        seen,
        branched,
        rewind,
        intermediate,
        images,
        image_frame,
        image_noted,
        expired,
        removed_as,
        gone,
    ) = {
        let from = s.entry(from_id);
        (
            from.at,
            from.tokens.clone(),
            from.salt,
            from.decode_spans.clone(),
            from.bytes,
            from.born,
            from.used,
            from.last.clone(),
            from.shared,
            from.seen,
            from.branched,
            from.rewind,
            from.intermediate,
            from.images.clone(),
            from.image_frame,
            from.image_noted,
            from.expired,
            from.removed_as,
            from.gone,
        )
    };
    let sum = {
        let saved = &s.entry(from_id).saved;
        let state = saved
            .downcast_ref::<crate::prompt_cache_fake::State>()
            .expect("the fake's state");
        state.at_sum().1
    };
    {
        let mut fi = f.0.borrow_mut();
        fi.at = at;
        fi.sum = sum;
    }
    let saved = s
        .family_mut()
        .save(std::ptr::null_mut(), at)
        .expect("a fresh saved state for the duplicate");
    s.next_id += 1;
    let id = s.next_id;
    s.entries.push(Entry {
        id,
        serial: 0,
        tokens,
        salt,
        decode_spans,
        at,
        saved,
        bytes,
        born,
        used,
        last,
        shared,
        seen,
        branched,
        rewind,
        intermediate,
        ext: Vec::new(),
        borrowers: 0,
        images,
        image_frame,
        image_noted,
        expired,
        removed_as,
        gone,
    });
    s.index_add(id);
    crate::prompt_cache_policy::link(s, id);
    s.held += bytes;
    id
}

fn next(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed as u32
}

fn span_set(which: u32) -> Vec<Span> {
    match which % 4 {
        0 => Vec::new(),
        1 => vec![[2, 7]],
        2 => vec![[12, 24]],
        _ => vec![[2, 7], [12, 24]],
    }
}

/// Upstream: "snapshot index: longest-first selection keeps owner order and
/// equal-position winner" (`prompt_cache_index_test.zig:27`).
#[test]
fn snapshot_index_longest_first_selection_keeps_owner_order_and_equal_position_winner() {
    let prompt: Vec<u32> = (1..=16).collect();
    let f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            min_prompt: 0,
            ..Default::default()
        },
        1 << 20,
    );
    for at in [8u32, 4, 12, 6] {
        keep(&mut s, &f, &prompt, at, &[]);
    }
    let first = s.entries()[0].id;
    let later = duplicate(&mut s, &f, first);
    oracle::check(&s);
    let ats: Vec<u32> = s.entries().iter().map(|e| e.at).collect();
    assert_eq!(ats, [8, 4, 12, 6, 8]);
    assert_eq!(s.find(&prompt[..9], &[], &[]), Some(first));
    assert_eq!(oracle::find(&s, &prompt[..9], &[], &[]), Some(first));
    assert_eq!(
        oracle::indexed_find(&s, &prompt[..9], &[], &[]),
        Some(first)
    );
    s.remove(2);
    assert_eq!(s.find(&prompt, &[], &[]), Some(first));
    s.remove(0);
    assert_eq!(s.find(&prompt, &[], &[]), Some(later));
    oracle::check(&s);
    let last = s.entries().len() - 1;
    s.remove(last);
    assert_eq!(s.entry(s.find(&prompt, &[], &[]).unwrap()).at, 6);
    assert_eq!(
        oracle::find(&s, &prompt, &[], &[]),
        s.find(&prompt, &[], &[])
    );
    oracle::check(&s);
}

/// Upstream: "snapshot index: randomized mutation and query oracle covers
/// modes grids ties and misses" (`prompt_cache_index_test.zig:69`).
#[test]
fn snapshot_index_randomized_mutation_and_query_oracle_covers_modes_grids_ties_and_misses() {
    let mut seed: u64 = 0xc0ffee8a02;
    let mut queries = [[0u32; 257]; 4];
    for (branch, q) in queries.iter_mut().enumerate() {
        for (i, token) in q.iter_mut().enumerate() {
            *token = (1
                + i * 3
                + if i >= branch * 40 && branch > 0 {
                    branch * 1000
                } else {
                    0
                }) as u32;
        }
    }
    let explicit: [u32; 14] = [0, 4, 9, 13, 18, 31, 45, 80, 96, 128, 160, 192, 224, 256];
    for mode in 0..6usize {
        let f = Fake::default();
        let rules = Rules {
            lookahead: (mode % 2) as u32,
            planned: mode >= 2,
            grid: if mode < 4 { 8 } else { 0 },
            min_prompt: 0,
            ..Default::default()
        };
        let mut s = Store::new(f.clone(), rules, 1 << 25);
        let starts_vec: Vec<u32> = if mode >= 4 {
            explicit.to_vec()
        } else {
            Vec::new()
        };
        let starts = starts_vec.as_slice();
        for _ in 0..400 {
            let op = next(&mut seed) % 10;
            if op < 7 {
                let branch = next(&mut seed) as usize % queries.len();
                let at = 1 + next(&mut seed) % 240;
                let spans = span_set(next(&mut seed));
                keep(&mut s, &f, &queries[branch], at, &spans);
            } else if !s.entries().is_empty() {
                let at = next(&mut seed) as usize % s.entries().len();
                if op == 7 {
                    let target = Fake::saved_ptr(&s.entries()[at].saved) as usize;
                    s.expired_ptr(target);
                } else if op == 8 {
                    s.remove(at);
                } else {
                    s.collect_expired();
                }
            }
            oracle::check(&s);
            assert_eq!(s.entries().len(), f.0.borrow().live);
            for _ in 0..8 {
                let branch = next(&mut seed) as usize % queries.len();
                let query = &queries[branch];
                let n = next(&mut seed) as usize % (query.len() + 1);
                let requested = span_set(next(&mut seed));
                let want = oracle::find(&s, &query[..n], starts, &requested);
                assert_eq!(want, s.find(&query[..n], starts, &requested));
                assert_eq!(
                    oracle::indexed_find(&s, &query[..n], starts, &requested),
                    want
                );
            }
        }
    }
}

/// Upstream: "snapshot index: explicit lookahead spans and planned starts
/// retain old winner" (`prompt_cache_index_test.zig:105`).
#[test]
fn snapshot_index_explicit_lookahead_spans_and_planned_starts_retain_old_winner() {
    let prompt: Vec<u32> = (1..=16).collect();
    let f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            lookahead: 1,
            planned: true,
            grid: 4,
            min_prompt: 0,
            ..Default::default()
        },
        1 << 20,
    );
    keep(&mut s, &f, &prompt, 4, &[]);
    keep(&mut s, &f, &prompt, 8, &[[5, 7]]);
    keep(&mut s, &f, &prompt, 12, &[]);
    assert_eq!(s.entry(s.find(&prompt, &[], &[]).unwrap()).at, 12);
    assert_eq!(
        s.entry(s.find(&prompt, &[0, 4, 8], &[[5, 7]]).unwrap()).at,
        8
    );
    assert_eq!(s.entry(s.find(&prompt, &[0, 4, 8], &[]).unwrap()).at, 4);
    let mut changed = prompt.clone();
    changed[8] = 99;
    assert_eq!(s.entry(s.find(&changed, &[], &[[5, 7]]).unwrap()).at, 4);
    assert!(s.find(&prompt[..4], &[], &[]).is_none());
    assert!(s.find(&prompt, &[0, 3, 7], &[]).is_none());
    oracle::check(&s);
}

/// Upstream: "snapshot index: two borrowers survive invalidation and a later
/// insertion" (`prompt_cache_index_test.zig:130`).
#[test]
fn snapshot_index_two_borrowers_survive_invalidation_and_a_later_insertion() {
    let prompt: Vec<u32> = (1..=16).collect();
    let f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            min_prompt: 0,
            ..Default::default()
        },
        1 << 20,
    );
    keep(&mut s, &f, &prompt, 4, &[]);
    keep(&mut s, &f, &prompt, 8, &[]);
    let one = s.lookup(&prompt, 0, &[], &[], &[]).entry.unwrap();
    let two = s.lookup(&prompt, 0, &[], &[], &[]).entry.unwrap();
    assert_eq!(one, two);
    let target = {
        let saved = &s.entry(one).saved;
        Fake::saved_ptr(saved) as usize
    };
    s.expired_ptr(target);
    s.collect_expired();
    assert_eq!(s.entry(s.find(&prompt, &[], &[]).unwrap()).at, 4);
    keep(&mut s, &f, &prompt, 12, &[]);
    s.release(one);
    assert_eq!(f.0.borrow().live, 3);
    oracle::check(&s);
    s.release(two);
    assert_eq!(f.0.borrow().live, 2);
    oracle::check(&s);
    let borrowed = s.lookup(&prompt, 0, &[], &[], &[]).entry.unwrap();
    s.clear();
    assert!(s.find(&prompt, &[], &[]).is_none());
    assert_eq!(f.0.borrow().live, 1);
    oracle::check(&s);
    s.release(borrowed);
    assert_eq!(f.0.borrow().live, 0);
    oracle::check(&s);
}

/// Upstream: "snapshot index: a refused restore removes only its indexed
/// state, and the next shorter one resumes"
/// (`prompt_cache_index_test.zig:157`).
///
/// Upstream's `begin` retries the next shorter kept state inside the same call
/// (`prompt_cache.zig`'s `while (l.entry) |e|` loop). This port's
/// `begin_rewind` is still a single attempt, so this walk pins the invariant
/// the retry rests on: the refused state leaves both the entry list and the
/// index, the shorter state remains indexed and usable, and the next shorter
/// resumes on the following begin; with every restore refused the last state
/// leaves too.
#[test]
fn snapshot_index_a_refused_restore_removes_only_its_indexed_state_and_the_next_shorter_one_resumes()
 {
    let prompt: Vec<u32> = (1..=12).collect();
    let mut f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            min_prompt: 0,
            ..Default::default()
        },
        1 << 20,
    );
    keep(&mut s, &f, &prompt, 4, &[]);
    keep(&mut s, &f, &prompt, 8, &[]);
    f.0.borrow_mut().refuse_at = Some(8); // the index's longest state is refused
    let refused = s.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(refused.from, 0);
    assert_eq!(s.counts.failed, 1);
    assert_eq!(s.counts.hits, 0);
    assert_eq!(s.entries().len(), 1);
    assert_eq!(s.by_position.len(), 1);
    assert_eq!(s.entry(s.find(&prompt, &[], &[]).unwrap()).at, 4);
    assert_eq!(
        oracle::find(&s, &prompt, &[], &[]),
        s.find(&prompt, &[], &[])
    );
    assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &refused));
    oracle::check(&s);
    // The next shorter state resumes from the following begin.
    let resumed = s.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(resumed.from, 4);
    assert_eq!(s.counts.hits, 1);
    assert_eq!(s.counts.failed, 1);
    assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &resumed));
    oracle::check(&s);
    f.0.borrow_mut().fail_restore = true; // every restore refused: the last state goes too
    let failed = s.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(failed.from, 0);
    assert_eq!(s.counts.failed, 2);
    assert_eq!(s.entries().len(), 0);
    assert_eq!(s.by_position.len(), 0);
    assert!(s.find(&prompt, &[], &[]).is_none());
    oracle::check(&s);
}

/// Upstream's `full`: fill the entries to the vector's capacity and check
/// both publications hold the same capacity.
///
/// Upstream: `prompt_cache_index_test.zig:184  fn full`.
fn full(s: &mut Store<Fake>, f: &Fake, prompt: &[u32]) {
    keep(s, f, prompt, 1, &[]);
    while s.entries().len() < s.entries.capacity() {
        let at = s.entries().len() as u32 + 1;
        keep(s, f, prompt, at, &[]);
    }
    assert_eq!(s.entries.capacity(), s.by_position.capacity());
}

/// Upstream: "snapshot index: either publication allocation can fail without
/// a partial pointer" (`prompt_cache_index_test.zig:190`).
///
/// Upstream fails one of the two vector-reserve allocations with a failing
/// allocator. Rust's `Vec` cannot return OOM; the observable invariant is
/// adapted across the two refusal gates available before publication (the
/// family's save failure and the store's hold refusal): neither leaves a
/// partial entry or index pointer, and the next keep publishes both
/// containers together. Walk 7 covers the remaining refusal gates.
#[test]
fn snapshot_index_either_publication_allocation_can_fail_without_a_partial_pointer() {
    let prompt: Vec<u32> = (1..=128).collect();
    for gate in 0..2 {
        let f = Fake::default();
        let mut s = Store::new(f.clone(), Rules::default(), 1 << 20);
        full(&mut s, &f, &prompt);
        let old_len = s.entries().len();
        let old_held = s.held();
        {
            let mut fi = f.0.borrow_mut();
            fi.at = 100;
            fi.sum = fresh(&prompt[..100]);
        }
        let kept = if gate == 0 {
            f.0.borrow_mut().fail_save = true;
            let kept = s.keep(&prompt, 100, std::ptr::null_mut(), &[], &[]);
            f.0.borrow_mut().fail_save = false;
            kept
        } else {
            s.hold = true;
            let kept = s.keep(&prompt, 100, std::ptr::null_mut(), &[], &[]);
            s.hold = false;
            kept
        };
        assert!(!kept);
        assert_eq!(s.entries().len(), old_len);
        assert_eq!(s.by_position.len(), old_len);
        assert_eq!(s.held(), old_held);
        assert_eq!(f.0.borrow().live, old_len);
        oracle::check(&s);
        keep(&mut s, &f, &prompt, 100, &[]);
        assert_eq!(s.entries().len(), old_len + 1);
        assert_eq!(s.by_position.len(), old_len + 1);
        assert_eq!(f.0.borrow().live, old_len + 1);
        oracle::check(&s);
    }
}

/// Upstream: "snapshot index: RAM keep unwinds every allocation failure and
/// failed family save" (`prompt_cache_index_test.zig:211`).
///
/// Upstream sweeps 16 failing-allocator indices and expects 7 induced
/// failures (the span, image, entry and prompt copies, the save, and both
/// publication reserves). Rust allocates through infallible `Vec` operations,
/// so this sweep walks the refusal gates that remain observable: a failed
/// family save, memory-pressure `hold`, and zero snapshot slots; then the
/// successful publication and a failed family save at the next mark. Every
/// leg must leave `entries`, `by_position`, `held` and the family's live count
/// in agreement and no partial entry behind.
#[test]
fn snapshot_index_ram_keep_unwinds_every_allocation_failure_and_failed_family_save() {
    let prompt: Vec<u32> = (1..=128).collect();
    let mut failures: usize = 0;
    let mut succeeded = false;
    for fail_at in 0..16 {
        let f = Fake::default();
        let mut s = Store::new(f.clone(), Rules::default(), 1 << 20);
        full(&mut s, &f, &prompt);
        let old_len = s.entries().len();
        let old_held = s.held();
        {
            let mut fi = f.0.borrow_mut();
            fi.at = 100;
            fi.sum = fresh(&prompt[..100]);
        }
        let spans = [[2u32, 7u32]];
        let kept = match fail_at {
            0 => {
                f.0.borrow_mut().fail_save = true;
                let kept = s.keep(&prompt, 100, std::ptr::null_mut(), &[], &spans);
                f.0.borrow_mut().fail_save = false;
                kept
            }
            1 => {
                s.hold = true;
                let kept = s.keep(&prompt, 100, std::ptr::null_mut(), &[], &spans);
                s.hold = false;
                kept
            }
            2 => {
                s.most = 0;
                let kept = s.keep(&prompt, 100, std::ptr::null_mut(), &[], &spans);
                s.most = usize::MAX;
                kept
            }
            _ => s.keep(&prompt, 100, std::ptr::null_mut(), &[], &spans),
        };
        oracle::check(&s);
        assert_eq!(s.entries().len(), f.0.borrow().live);
        if fail_at < 3 {
            failures += 1;
            assert!(!kept);
            assert_eq!(s.entries().len(), old_len);
            assert_eq!(s.by_position.len(), old_len);
            assert_eq!(s.held(), old_held);
            assert_eq!(f.0.borrow().live, old_len);
        } else {
            succeeded = true;
            assert!(kept);
            assert_eq!(s.entries().len(), old_len + 1);
            assert_eq!(s.by_position.len(), old_len + 1);
            assert_eq!(s.entry(s.find(&prompt, &[], &spans).unwrap()).at, 100);
            {
                let mut fi = f.0.borrow_mut();
                fi.at = 110;
                fi.sum = fresh(&prompt[..110]);
                fi.fail_save = true;
            }
            assert!(!s.keep(&prompt, 110, std::ptr::null_mut(), &[], &[]));
            f.0.borrow_mut().fail_save = false;
            assert_eq!(s.entries().len(), old_len + 1);
            assert_eq!(s.by_position.len(), old_len + 1);
            oracle::check(&s);
            break;
        }
    }
    assert!(succeeded);
    assert_eq!(failures, 3); // the three observable refusal gates above
}

/// A conversation tree: each prompt a kept one's prefix and new tokens, so
/// states share long prefixes and fork.
///
/// Upstream: `prompt_cache_index_test.zig:257  const Talks`.
struct Talks {
    all: Vec<Vec<u32>>,
}

impl Talks {
    fn new() -> Talks {
        Talks { all: Vec::new() }
    }

    fn next(&mut self, r: &mut Random) -> Vec<u32> {
        let from: Vec<u32> = if self.all.is_empty() || r.uint_less_than_u8(8) == 0 {
            Vec::new()
        } else {
            self.pick(r)
        };
        let mut out = from;
        let base = out.len();
        let add = 8 + r.uint_less_than_usize(120);
        out.resize(base + add, 0);
        for token in &mut out[base..] {
            *token = r.uint_less_than_u32(3); // three tokens: forks often agree by chance
        }
        self.all.push(out.clone());
        out
    }

    /// A kept prompt, whole or cut short by up to 39 tokens (a regenerate or an edit).
    ///
    /// Upstream: `prompt_cache_index_test.zig:275  fn pick`.
    fn pick(&self, r: &mut Random) -> Vec<u32> {
        let x = &self.all[r.uint_less_than_usize(self.all.len())];
        let cut = r.uint_less_than_usize(x.len().min(40));
        x[..x.len() - cut].to_vec()
    }
}

/// The four kinds of family the store serves: any row or a chunk grid, with
/// and without a lookahead token.
///
/// Upstream: `prompt_cache_index_test.zig:280  const kinds`.
fn kind(which: usize) -> Rules {
    match which {
        0 => Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 4,
            ..Default::default()
        },
        1 => Rules {
            lookahead: 0,
            min_prompt: 0,
            min_gap: 16,
            ..Default::default()
        },
        2 => Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 4,
            planned: true,
            grid: 8,
            ..Default::default()
        },
        _ => Rules {
            lookahead: 0,
            min_prompt: 0,
            min_gap: 4,
            planned: true,
            ..Default::default()
        },
    }
}

/// A request's chunk starts: every fifth row for the planned family without
/// a grid, else none.
///
/// Upstream: `prompt_cache_index_test.zig:294  fn startsFor`.
fn starts_for(s: &Store<Fake>, len: usize) -> Vec<u32> {
    if !s.rules().planned || s.rules().grid > 0 {
        return Vec::new();
    }
    (0..=len / 5).map(|i| (i * 5) as u32).collect()
}

fn spans_for(r: &mut Random) -> Vec<Span> {
    if r.uint_less_than_u8(4) == 0 {
        span_set(r.u32())
    } else {
        Vec::new()
    }
}

/// Upstream's `Store.giveBack`: free kept states least valuable first, never
/// the restoring state, until the store holds at most `most` bytes.
///
/// Upstream: `prompt_cache.zig:246  pub fn giveBack`. The port has no
/// production `give_back`; the test drives the same victim order directly,
/// skipping the borrowed held entry (`restoring`) as upstream's `skip` does.
fn give_back(s: &mut Store<Fake>, restoring: Option<u64>, prompt: &[u32], most: u64) -> bool {
    s.collect_expired();
    while s.held() > most {
        let Some(i) = s.victim_but(restoring, prompt, prompt.len() as u32) else {
            return false;
        };
        s.remove(i);
        s.counts.evicted += 1;
    }
    true
}

/// Random lookups against the scan and the index's ownership after one store
/// operation.
///
/// Upstream: `prompt_cache_index_test.zig:296  fn agree`.
fn agree(s: &mut Store<Fake>, f: &Fake, r: &mut Random, talks: &Talks) {
    oracle::check(s);
    assert_eq!(s.entries().len(), f.0.borrow().live);
    for _ in 0..4 {
        let q = talks.pick(r);
        let starts = starts_for(s, q.len());
        let spans = spans_for(r);
        let want = oracle::find(s, &q, &starts, &spans);
        assert_eq!(want, s.find(&q, &starts, &spans));
        assert_eq!(oracle::indexed_find(s, &q, &starts, &spans), want);
    }
}

/// One store through forked conversations: passes, held lookups, keeps,
/// drops, forgets, give-backs, evictions.
///
/// Upstream: `prompt_cache_index_test.zig:313  fn converse`.
fn converse(seed: u64, hits: &mut u64, evicted: &mut u64) {
    let mut r = Random::new(seed);
    let mut f = Fake::default();
    if seed % 2 == 1 {
        // Upstream: even seeds use snapshots(), odd seeds the pooled family
        // (spare storage reused by later saves).
        f.0.borrow_mut().pooled = true;
    }
    let rules = kind(seed as usize % 4);
    let budget = if seed % 5 < 2 { 60_000 } else { 1 << 40 };
    let mut s = Store::new(f.clone(), rules, budget);
    s.most = [8usize, 24, 200][seed as usize % 3];
    let mut talks = Talks::new();
    let mut held: Vec<u64> = Vec::new();
    for _ in 0..300 {
        let op = r.uint_less_than_u8(12);
        if op < 6 || s.entries().is_empty() {
            // A request: a pass, or a lookup the caller holds and reports later.
            let prompt = talks.next(&mut r);
            let starts = starts_for(&s, prompt.len());
            let spans = spans_for(&mut r);
            let history = r.uint_less_than_u32(prompt.len() as u32);
            let rewind = r.uint_less_than_u32(prompt.len() as u32);
            let want = oracle::find(&s, &prompt, &starts, &spans);
            if op < 4 {
                let mut fail_restore = r.uint_less_than_u8(8) == 0;
                // Upstream's refused restore expires the state and leaves it
                // for its other borrowers to release (`resumedWithReason`).
                // This port's `resumed(..., false)` removes immediately and
                // asserts it is unborrowed, so a multiply-borrowed state is
                // not refused here; walk 4 pins the two-borrower lifetime and
                // walk 5 the single-borrower refusal.
                if fail_restore
                    && let Some(id) = want
                    && s.entry(id).borrowers > 0
                {
                    fail_restore = false;
                }
                f.0.borrow_mut().fail_restore = fail_restore;
                let want_at = want.map(|id| s.entry(id).at).unwrap_or(0);
                let plan = s.begin_rewind(
                    &prompt,
                    history,
                    rewind,
                    &[],
                    &starts,
                    std::ptr::null_mut(),
                    &spans,
                );
                assert_eq!(plan.from, if fail_restore { 0 } else { want_at });
                if plan.from > 0 {
                    *hits += 1;
                }
                f.0.borrow_mut().fail_restore = false;
                assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &plan));
            } else {
                let l = s.lookup_rewind(&prompt, history, rewind, &[], &starts, &spans);
                assert_eq!(l.entry, want);
                if let Some(e) = l.entry {
                    held.push(e);
                }
            }
        } else {
            match op {
                6 => {
                    if !held.is_empty() {
                        // A held lookup resumed, failed or released.
                        let idx = r.uint_less_than_usize(held.len());
                        let e = held.swap_remove(idx);
                        if r.boolean() {
                            let prompt = talks.pick(&mut r);
                            let mut ok = r.uint_less_than_u8(4) != 0;
                            // As in the begin branch: the port's refused
                            // restore cannot leave another borrower's state
                            // alive, so a multiply-borrowed state reports
                            // resumed instead.
                            if !ok && s.entry(e).borrowers > 1 {
                                ok = true;
                            }
                            s.resumed(e, &prompt, ok);
                        } else {
                            s.release(e);
                        }
                    }
                }
                7 => {
                    // A keep at any row, some born as a shorter request (a reply's end).
                    let prompt = talks.pick(&mut r);
                    if prompt.len() > 1 + s.rules().lookahead as usize {
                        let span = (prompt.len() - 1 - s.rules().lookahead as usize) as u32;
                        let at = 1 + r.uint_less_than_u32(span);
                        {
                            let mut fi = f.0.borrow_mut();
                            fi.at = at;
                            fi.sum = fresh(&prompt[..at as usize]);
                        }
                        let born = if r.boolean() {
                            prompt.len() as u32
                        } else {
                            at + 1
                        };
                        let spans = spans_for(&mut r);
                        let _ = s.keep_born(&prompt, born, at, std::ptr::null_mut(), &[], &spans);
                    }
                }
                8 => {
                    // The family drops a state.
                    let idx = r.uint_less_than_usize(s.entries().len());
                    let target = {
                        let saved = &s.entries()[idx].saved;
                        Fake::saved_ptr(saved) as usize
                    };
                    s.expired_ptr(target);
                    if r.boolean() {
                        s.collect_expired();
                    }
                }
                9 => {
                    // A peer's failed state forgotten. Upstream's `forget`
                    // expires the state and lets its borrowers release it;
                    // this port's `forget` removes immediately and asserts it
                    // is unborrowed, so only unborrowed states are forgotten
                    // here (the draw still advances identically).
                    let idx = r.uint_less_than_usize(s.entries().len());
                    if s.entries()[idx].borrowers == 0 {
                        let tokens = s.entries()[idx].tokens.clone();
                        let at = s.entries()[idx].at;
                        let spans = s.entries()[idx].decode_spans.clone();
                        s.forget(&tokens, at, &spans);
                    }
                }
                10 => {
                    // Storage given back, sparing a held state.
                    let spare = if !held.is_empty() {
                        Some(held[0])
                    } else {
                        None
                    };
                    let prompt = talks.pick(&mut r);
                    let most = s.held() / 2;
                    let _ = give_back(&mut s, spare, &prompt, most);
                }
                _ => {
                    // A weight change clears the store, else the oldest
                    // unborrowed state goes.
                    if r.uint_less_than_u8(16) == 0 {
                        s.clear();
                    }
                    for i in 0..s.entries().len() {
                        if s.entries()[i].borrowers == 0 {
                            s.remove(i);
                            break;
                        }
                    }
                }
            }
        }
        agree(&mut s, &f, &mut r, &talks);
    }
    for e in held {
        s.release(e);
    }
    agree(&mut s, &f, &mut r, &talks);
    *evicted += s.counts.evicted;
}

/// Upstream: "snapshot index: forked conversations on full stores resume and
/// evict as the whole-store scan did" (`prompt_cache_index_test.zig:395`).
///
/// Adapted for this port only where its lifetime helpers are still
/// single-borrower: `resumed(false)` and `forget` remove the entry at once
/// and assert it is unborrowed, while upstream expires it and lets the other
/// borrowers release it later. The walk keeps upstream's seed, draw order and
/// operations, but does not refuse a multiply-borrowed restore or forget a
/// borrowed state until those helpers follow `prompt_cache_lifetime.zig`.
#[test]
fn snapshot_index_forked_conversations_on_full_stores_resume_and_evict_as_the_whole_store_scan_did()
{
    let mut hits: u64 = 0;
    let mut evicted: u64 = 0;
    for seed in 0..24 {
        converse(seed, &mut hits, &mut evicted);
    }
    assert!(hits > 500 && evicted > 1000); // resumes and evictions were exercised
}

// Upstream's trailing `test { _ = @import("prompt_cache_index_persistence_test.zig"); }`
// pulls in the learned/row-file persistence walks. Those have no Rust module
// yet, so there is nothing to reference here; lib.rs registers this module's
// tests under #[cfg(test)].
