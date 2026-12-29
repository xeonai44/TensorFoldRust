//! Token ids of text segments between added tokens: a chat's earlier
//! messages are tokenized once, not each render.
//!
//! Port of `zig/src/core/tokenizer/memo.zig` (164 lines, 2 inline tests) and
//! `zig/src/core/tokenizer/memo_reuse_test.zig` (85 lines, 4 walks). Per
//! ADR-003 the Rust production encode path stays on the `tokenizers` crate;
//! this module is an unwired host helper, matching the Zig memo's bounded
//! LRU accounting, recency and duplicate-save rules.
//!
//! Adaptations (labelled where used):
//! - Zig's explicit `gpa`/`create`/`destroy` ownership becomes Rust's global
//!   allocator plus `Drop`: entries own `Vec<u8>`/`Vec<u32>` copies, and
//!   `Memo::new(cap)` stands for `Memo.create(gpa, cap)`.
//! - The hand-rolled `busy: atomic.Value(bool)` spinlock becomes
//!   `std::sync::Mutex<State>`, which guards the map, recency links, held
//!   bytes and hit count together (successful reads refresh recency under the
//!   same lock as saves and eviction; duplicate saves re-check under the
//!   second lock without replacing the existing copy).
//! - `OVERHEAD` keeps upstream's 64-bit `@sizeOf(Entry) + @sizeOf(u64)` value
//!   (80) so byte accounting matches the Zig cap decisions exactly. Rust's
//!   owned `Vec`-based `Entry` is larger in memory, but the cap is the
//!   upstream cache accounting contract, not a Rust allocation measurement.
//! - Fallible allocations (`Allocator.Error` on `append`/`put`) become plain
//!   infallible `Vec` growth: safe Rust has no allocator-failure channel and
//!   aborts on OOM. The FailingAllocator walk in `memo_reuse_test.zig:46`
//!   adapts accordingly, and `:29` pins storage stability instead of reading
//!   `allocated_bytes`.
//! - Hash collisions use the same `u64` Wyhash key
//!   (`std.hash.Wyhash.hash(@intFromBool(first), text)`) via `crate::wyhash`.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::{Mutex, MutexGuard};

use crate::wyhash::Wyhash;

/// Segments shorter than this are tokenized each time: their lookup would
/// cost about what their encode does (`memo.zig:6  pub const min_bytes`).
pub const MIN_BYTES: usize = 64;

struct Entry {
    text: Vec<u8>,
    first: bool,
    ids: Vec<u32>,
    previous: Option<u64>,
    next: Option<u64>,
}

/// Bytes a kept segment costs beyond its text and ids: its entry and its key
/// in the map (`memo.zig:10  pub const overhead`).
///
/// Upstream's 64-bit layout is 72 bytes for `Entry` plus 8 for the map key:
/// two 16-byte slices, `first` and its padding (8), and two 16-byte optional
/// `u64` links. The port keeps that exact accounting value.
pub const OVERHEAD: usize = 80;

/// A segment's bytes against the cap: its text, its ids and the fixed
/// [`OVERHEAD`]; `None` past `usize` (`memo.zig:13  pub fn bytes`).
#[must_use]
pub fn bytes(text: usize, ids: usize) -> Option<usize> {
    let id_bytes = ids.checked_mul(size_of::<u32>())?;
    let extra = id_bytes.checked_add(OVERHEAD)?;
    text.checked_add(extra)
}

struct State {
    held: usize,
    map: HashMap<u64, Entry>,
    oldest: Option<u64>,
    newest: Option<u64>,
    hits: u64,
}

/// A bounded segment cache; successful reads refresh recency under the same
/// lock as saves and eviction (`memo.zig:19  pub const Memo`).
pub struct Memo {
    cap: usize,
    state: Mutex<State>,
}

impl Memo {
    /// Creates an empty memo with a byte cap (`memo.zig:29  pub fn create`).
    /// Destruction is automatic through `Drop` (`memo.zig:35  pub fn destroy`).
    #[must_use]
    pub fn new(cap: usize) -> Memo {
        Memo {
            cap,
            state: Mutex::new(State {
                held: 0,
                map: HashMap::new(),
                oldest: None,
                newest: None,
                hits: 0,
            }),
        }
    }

    /// The byte cap this memo was created with.
    #[must_use]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes currently accounted to kept entries.
    #[must_use]
    pub fn held(&self) -> usize {
        self.lock().held
    }

    /// Successful kept-segment reads (`memo.zig:27  hits`).
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.lock().hits
    }

    /// Appends `text`'s kept ids to `ids` and returns true, or returns false
    /// when none are kept (`memo.zig:43  pub fn append`).
    ///
    /// A hit refreshes recency and saturatingly bumps `hits` only after the
    /// ids were appended, so a failed append (upstream `error.OutOfMemory`)
    /// never promotes the entry.
    pub fn append(&self, text: &[u8], first: bool, ids: &mut Vec<u32>) -> bool {
        let mut state = self.lock();
        let k = key(text, first);
        let Some(entry) = state.map.get(&k) else {
            return false;
        };
        if entry.first != first || entry.text != text {
            return false;
        }
        ids.extend_from_slice(&entry.ids);
        link_touched(&mut state, k);
        state.hits = state.hits.saturating_add(1);
        true
    }

    /// Copies a completed segment; concurrent duplicate saves retain the
    /// existing copy and refresh its recency (`memo.zig:56  pub fn put`).
    pub fn put(&self, text: &[u8], first: bool, ids: &[u32]) {
        let Some(size) = bytes(text.len(), ids.len()) else {
            return;
        };
        if size > self.cap {
            return;
        }
        let k = key(text, first);
        {
            let mut state = self.lock();
            if same(&state, k, text, first) {
                link_touched(&mut state, k);
                return;
            }
        }
        // Copy outside the lock as upstream does before taking it again for
        // the duplicate re-check and insertion.
        let copy = text.to_vec();
        let id_copy = ids.to_vec();
        let mut state = self.lock();
        if same(&state, k, text, first) {
            link_touched(&mut state, k);
            return;
        }
        if state.map.contains_key(&k) {
            remove(&mut state, k);
        }
        while size > self.cap - state.held {
            let oldest = state
                .oldest
                .expect("a held entry always has an oldest link");
            remove(&mut state, oldest);
        }
        state.map.insert(
            k,
            Entry {
                text: copy,
                first,
                ids: id_copy,
                previous: None,
                next: None,
            },
        );
        link_newest(&mut state, k);
        state.held += size;
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl std::fmt::Debug for Memo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock();
        f.debug_struct("Memo")
            .field("cap", &self.cap)
            .field("held", &state.held)
            .field("entries", &state.map.len())
            .field("hits", &state.hits)
            .finish()
    }
}

/// Whether `k` names an entry with exactly `text` and `first`
/// (`memo.zig:81  fn same`).
fn same(state: &State, k: u64, text: &[u8], first: bool) -> bool {
    state
        .map
        .get(&k)
        .is_some_and(|e| e.first == first && e.text == text)
}

/// Unlinks `k` from the recency list (`memo.zig:86  fn unlink`).
fn unlink(state: &mut State, k: u64) {
    let (previous, next) = {
        let entry = state.map.get(&k).expect("unlink names a kept entry");
        (entry.previous, entry.next)
    };
    match previous {
        Some(p) => {
            state
                .map
                .get_mut(&p)
                .expect("previous link names a kept entry")
                .next = next;
        }
        None => state.oldest = next,
    }
    match next {
        Some(n) => {
            state
                .map
                .get_mut(&n)
                .expect("next link names a kept entry")
                .previous = previous;
        }
        None => state.newest = previous,
    }
}

/// Links `k` as the newest entry (`memo.zig:92  fn linkNewest`).
fn link_newest(state: &mut State, k: u64) {
    let previous = state.newest;
    {
        let entry = state
            .map
            .get_mut(&k)
            .expect("linkNewest names a kept entry");
        entry.previous = previous;
        entry.next = None;
    }
    match previous {
        Some(n) => {
            state
                .map
                .get_mut(&n)
                .expect("newest link names a kept entry")
                .next = Some(k);
        }
        None => state.oldest = Some(k),
    }
    state.newest = Some(k);
}

/// Moves `k` to the newest position unless it already is
/// (`memo.zig:100  fn touch`).
fn link_touched(state: &mut State, k: u64) {
    if state.newest == Some(k) {
        return;
    }
    unlink(state, k);
    link_newest(state, k);
}

/// Evicts `k`, subtracting its accounted bytes (`memo.zig:106  fn remove`).
fn remove(state: &mut State, k: u64) {
    unlink(state, k);
    let entry = state.map.remove(&k).expect("remove names a kept entry");
    let size = bytes(entry.text.len(), entry.ids.len()).expect("kept entry bytes fit");
    state.held = state
        .held
        .checked_sub(size)
        .expect("kept entry bytes are held");
}

/// The map key: Wyhash seeded by the `first` flag
/// (`memo.zig:122  fn key`).
fn key(text: &[u8], first: bool) -> u64 {
    Wyhash::hash(u64::from(first), text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `one` in `memo_reuse_test.zig:5`: a one-byte segment with one id.
    fn one() -> usize {
        bytes(1, 1).unwrap()
    }

    /// `expect` in `memo_reuse_test.zig:8`.
    fn expect(m: &Memo, text: &[u8], first: bool, wanted: Option<&[u32]>) {
        let mut out = Vec::new();
        let found = m.append(text, first, &mut out);
        assert_eq!(wanted.is_some(), found);
        if let Some(ids) = wanted {
            assert_eq!(ids, out.as_slice());
        }
    }

    /// `memo.zig:135`: a kept segment comes back only for the same text and
    /// first flag, and the oldest goes past the cap.
    #[test]
    fn kept_segment_matches_text_and_first_flag_and_oldest_goes_past_cap() {
        let m = Memo::new(60 + OVERHEAD);
        let mut ids = Vec::new();
        m.put(b"abcd", false, &[1, 2]);
        assert!(!m.append(b"abcd", true, &mut ids));
        assert!(m.append(b"abcd", false, &mut ids));
        assert_eq!(ids, [1, 2]);
        // 52 bytes and an overhead: "abcd" goes
        m.put(
            b"0123456789012345678901234567890123456789",
            false,
            &[3, 4, 5],
        );
        assert!(!m.append(b"abcd", false, &mut ids));
        assert_eq!(52 + OVERHEAD, m.held());
    }

    /// `memo.zig:150`: each kept segment counts its entry against the cap, so
    /// short segments cannot outgrow it.
    #[test]
    fn each_kept_segment_counts_its_entry_against_the_cap() {
        let payload = MIN_BYTES + 16 * size_of::<u32>();
        let m = Memo::new(10 * payload);
        let mut text = [b'x'; MIN_BYTES];
        for i in 0..20u32 {
            text[0] = i as u8;
            m.put(&text, false, &[i; 16]);
        }
        // ten segments' text and ids no longer fit: their entries and keys count too
        let count = m.lock().map.len();
        assert!(count < 10);
        assert_eq!(10 * payload / bytes(MIN_BYTES, 16).unwrap(), count);
        assert!(m.held() <= m.cap());
    }

    /// `memo_reuse_test.zig:15`: a successful hit protects the oldest
    /// insertion from eviction.
    #[test]
    fn successful_hit_protects_oldest_insertion_from_eviction() {
        let m = Memo::new(3 * one());
        m.put(b"a", false, &[1]);
        m.put(b"b", false, &[2]);
        m.put(b"c", false, &[3]);
        expect(&m, b"a", false, Some(&[1]));
        m.put(b"d", false, &[4]);
        expect(&m, b"b", false, None);
        expect(&m, b"a", false, Some(&[1]));
        expect(&m, b"c", false, Some(&[3]));
        expect(&m, b"d", false, Some(&[4]));
        assert_eq!(3 * one(), m.held());
    }

    /// `memo_reuse_test.zig:29`: duplicate inserts keep owned ids with no
    /// replacement allocation.
    ///
    /// Labelled adaptation: upstream observes `FailingAllocator.allocated_bytes`
    /// staying flat; safe Rust cannot observe global allocation without a
    /// custom allocator, so this pins the stronger storage fact directly —
    /// the kept entry's text and ids buffers keep their pointers, lengths and
    /// capacities, and duplicate saves do not count as hits.
    #[test]
    fn duplicate_inserts_keep_owned_ids_without_replacement_allocation() {
        let m = Memo::new(2 * one());
        let mut original = [1u32];
        m.put(b"a", true, &original);
        m.put(b"b", true, &[2]);
        let (text_ptr, text_cap, ids_ptr, ids_cap) = {
            let state = m.lock();
            let entry = state.map.get(&key(b"a", true)).unwrap();
            (
                entry.text.as_ptr(),
                entry.text.capacity(),
                entry.ids.as_ptr(),
                entry.ids.capacity(),
            )
        };
        original[0] = 9;
        for _ in 0..1000 {
            m.put(b"a", true, &original);
        }
        {
            let state = m.lock();
            let entry = state.map.get(&key(b"a", true)).unwrap();
            assert_eq!(entry.text.as_ptr(), text_ptr);
            assert_eq!(entry.text.capacity(), text_cap);
            assert_eq!(entry.ids.as_ptr(), ids_ptr);
            assert_eq!(entry.ids.capacity(), ids_cap);
            assert_eq!(state.hits, 0);
        }
        m.put(b"c", true, &[3]);
        expect(&m, b"b", true, None);
        expect(&m, b"a", true, Some(&[1]));
        expect(&m, b"c", true, Some(&[3]));
        assert_eq!(2 * one(), m.held());
    }

    /// `memo_reuse_test.zig:46`: failed reads and mismatched first mode do not
    /// promote an entry.
    ///
    /// Labelled adaptation: the upstream loop's `allocation_fails = true` arm
    /// makes `ids.appendSlice` return `error.OutOfMemory`; Rust `Vec` appends
    /// are infallible (OOM aborts), so that arm has no host-portable analogue.
    /// The mismatched-first arm is mirrored.
    #[test]
    fn mismatched_first_mode_does_not_promote_an_entry() {
        let m = Memo::new(2 * one());
        m.put(b"a", false, &[1]);
        m.put(b"b", false, &[2]);
        let mut ids = Vec::new();
        assert!(!m.append(b"a", true, &mut ids));
        assert_eq!(0, m.hits());
        m.put(b"c", false, &[3]);
        expect(&m, b"a", false, None);
        expect(&m, b"b", false, Some(&[2]));
        expect(&m, b"c", false, Some(&[3]));
    }

    /// `memo_reuse_test.zig:65`: links survive map growth and a thousand cold
    /// arrivals within the payload bound.
    #[test]
    fn links_survive_map_growth_and_thousand_cold_arrivals() {
        let m = Memo::new(76 * one());
        for i in 0..48u32 {
            let text = format!("{i:04}");
            m.put(text.as_bytes(), false, &[i]);
        }
        for i in 48..1048u32 {
            expect(&m, b"0000", false, Some(&[0]));
            let text = format!("{i:04}");
            m.put(text.as_bytes(), false, &[i]);
            assert!(m.held() <= m.cap());
        }
        expect(&m, b"0001", false, None);
        expect(&m, b"0000", false, Some(&[0]));
        expect(&m, b"1047", false, Some(&[1047]));
        let held = m.held();
        let oversized = vec![1u32; 76 * one() / 4];
        m.put(b"an entry that does not fit", false, &oversized);
        assert_eq!(held, m.held());
        expect(&m, b"0000", false, Some(&[0]));
    }

    /// Port-added: `bytes` keeps upstream's fixed accounting overhead and
    /// refuses overflowing text/id sizes.
    #[test]
    fn bytes_accounts_overhead_and_refuses_overflow() {
        assert_eq!(OVERHEAD, 80);
        assert_eq!(bytes(1, 1), Some(85));
        assert_eq!(bytes(64, 16), Some(64 + 16 * 4 + 80));
        assert_eq!(bytes(usize::MAX, 0), None);
        assert_eq!(bytes(0, usize::MAX), None);
        assert_eq!(bytes(1, usize::MAX / 4), None);
    }

    /// Port-added: the memo is shareable across threads and duplicate saves
    /// from several threads still leave one copy with intact ids under the
    /// cap.
    #[test]
    fn concurrent_reads_and_duplicate_puts_keep_one_copy() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Memo>();

        for _ in 0..50 {
            let m = Memo::new(5 * bytes(4, 2).unwrap());
            m.put(b"base", false, &[7, 8]);
            std::thread::scope(|scope| {
                for t in 0..4u32 {
                    let m = &m;
                    scope.spawn(move || {
                        let text = format!("{t:04}");
                        let ids = [t, t + 1];
                        for _ in 0..25 {
                            let mut out = Vec::new();
                            assert!(m.append(b"base", false, &mut out));
                            assert_eq!(out, [7, 8]);
                            m.put(text.as_bytes(), false, &ids);
                        }
                    });
                }
            });
            assert_eq!(m.hits(), 4 * 25);
            assert_eq!(m.held(), 5 * bytes(4, 2).unwrap());
            for t in 0..4u32 {
                let text = format!("{t:04}");
                expect(&m, text.as_bytes(), false, Some(&[t, t + 1]));
            }
        }
    }
}
