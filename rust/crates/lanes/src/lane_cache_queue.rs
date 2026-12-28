//! Reservation-time protection for queued and admitted prompt resumptions,
//! scoped to the host's serial lookup.
//!
//! Port of `zig/src/core/lane_cache_queue.zig` (280 lines). Upstream's raw
//! `*const pc.Entry` snapshots become owned [`EntryMeta`] copies guarded by an
//! id predicate; the store's reservation guard/promise mutate through the
//! `CacheStore` seams. The image-frame request fields are not ported on
//! `Request`, so request images are always empty (entry image identities must
//! be empty, frame 0); the `fail_snapshots` allocation-injection hook has no
//! Rust equivalent.

use std::sync::{Arc, Mutex};

use crate::cache_modes::{self, Span};
use crate::lane_host::{Job, LaneHost};
use crate::prompt_cache::{Entry, EntryMeta, Lookup};
use crate::prompt_cache_reserve::{Guard, Room};
use crate::stream::Stream;
use tensorfold_engine::Request;

/// The request fields a snapshot/keep reads under one short job lock.
#[derive(Clone)]
struct Facts {
    salt: Option<u64>,
    key: Vec<u32>,
    key_is_request: bool,
    born: u32,
    background: bool,
    max_tokens: u32,
    prompt_only: bool,
    untaught: bool,
    started: bool,
    entry: Option<u64>,
    lent: Option<u64>,
    chunks: &'static [u32],
    history_len: u32,
    rewind_len: u32,
    user_end: u32,
    message_starts: &'static [u32],
    shared_prefixes: &'static [u32],
    spans: Vec<Span>,
    marks: Vec<u32>,
    frame: u32,
    images: &'static [tensorfold_engine::Image<'static>],
    request_gen: u64,
    continuation: bool,
    cache_promise: Room,
}

fn facts(h: &LaneHost, job: &Arc<Mutex<Job>>) -> Facts {
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    let r: &Request<'static> = &j.request;
    let spans: Vec<Span> = if h.decoded_rows() {
        r.decode_spans.iter().map(|s| [s.start, s.end]).collect()
    } else {
        Vec::new()
    };
    let key_is_request = j.key.is_empty();
    let key = j.cache_key().to_vec();
    Facts {
        salt: r.cache_salt(),
        key,
        key_is_request,
        born: r.born_len(),
        background: r.background,
        max_tokens: r.max_tokens,
        prompt_only: r.prompt_only(),
        untaught: r.untaught,
        started: j.started,
        entry: j.entry,
        lent: j.lent,
        chunks: r.chunks,
        history_len: r.history_len,
        rewind_len: r.rewind_len,
        user_end: r.user_end,
        message_starts: r.message_starts,
        shared_prefixes: r.shared_prefixes,
        spans,
        marks: j.marks.clone(),
        frame: j.frame,
        images: r.images,
        request_gen: j.request_gen,
        continuation: r.is_warm_continuation(),
        cache_promise: j.cache_promise,
    }
}

struct Snapshot {
    entries: Vec<EntryMeta>,
    promised: Room,
    replacement: Option<u32>,
}

impl Snapshot {
    fn init(h: &Arc<LaneHost>, current: &Arc<Mutex<Job>>, replacement: Option<u32>) -> Snapshot {
        let mut out = Snapshot {
            entries: Vec::new(),
            promised: Room::default(),
            replacement,
        };
        let shared = h.lock();
        for job in &shared.queued {
            out.protect(h, current, job);
        }
        for job in &shared.admitted {
            out.protect(h, current, job);
            if !Arc::ptr_eq(job, current) {
                let j = job.lock().unwrap_or_else(|e| e.into_inner());
                out.promised.bytes = out.promised.bytes.saturating_add(j.cache_promise.bytes);
                out.promised.slots = out.promised.slots.saturating_add(j.cache_promise.slots);
            }
        }
        out
    }

    fn protect(&mut self, h: &LaneHost, current: &Arc<Mutex<Job>>, job: &Arc<Mutex<Job>>) {
        let Some(store) = h.cache_handle() else {
            return;
        };
        let job_facts = facts(h, job);
        let current_facts = if Arc::ptr_eq(current, job) {
            None
        } else {
            Some(facts(h, current))
        };
        if job_facts.lent.is_some() && !Arc::ptr_eq(current, job) {
            let serial = job_facts.lent.unwrap_or(0);
            let s = store.lock().unwrap_or_else(|e| e.into_inner());
            let e = s.entry_meta_by_serial(serial);
            if let Some(e) = e
                && !e.expired
            {
                self.append(e);
                return;
            }
        }
        let metas = {
            let s = store.lock().unwrap_or_else(|e| e.into_inner());
            let mut metas = s.entries_meta();
            // by_position: longest first, equal positions in insertion order.
            metas.sort_by_key(|a| std::cmp::Reverse(a.at));
            metas
        };
        for e in &metas {
            if e.expired {
                continue;
            }
            let usable = {
                let s = store.lock().unwrap_or_else(|e| e.into_inner());
                s.usable_at(e.at, job_facts.chunks)
            };
            if !usable {
                continue;
            }
            let Some(current_facts) = current_facts.as_ref() else {
                continue;
            };
            if !extends_facts(h, current_facts, &job_facts, e) {
                continue;
            }
            if let Some(at) = self.replacement
                && at > e.at
                && takes_prefix(h, current_facts, &job_facts, at)
            {
                continue;
            }
            self.append(e.clone());
            break;
        }
    }

    fn append(&mut self, e: EntryMeta) {
        if !self.entries.iter().any(|x| x.id == e.id) {
            self.entries.push(e);
        }
    }

    fn guard(&self) -> Guard {
        let ids: Arc<Vec<u64>> = Arc::new(self.entries.iter().map(|e| e.id).collect());
        Guard {
            needed: Arc::new(move |e: &Entry| ids.contains(&e.id)),
            exact: true,
            promised: self.promised,
            promise: None,
        }
    }
}

/// Upstream: `lane_cache_queue.zig:61  pub fn lookup`.
pub fn lookup(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> Lookup {
    let Some(store_handle) = h.cache_handle().cloned() else {
        return Lookup::default();
    };
    let snapshot = Snapshot::init(h, job, None);
    let job_facts = facts(h, job);
    let promise = Arc::new(Mutex::new(Room::default()));
    let mut guard = snapshot.guard();
    guard.promise = Some(Arc::clone(&promise));
    let mut store = store_handle.lock().unwrap_or_else(|e| e.into_inner());
    let previous_guard = store.take_reservation_guard();
    store.set_reservation_guard(Some(guard));
    let previous_salt = store.salt_scope();
    store.set_salt_scope(job_facts.salt);
    let previous_messages = store.message_starts_scope();
    store.set_message_starts_scope(job_facts.message_starts);
    let previous_gen = store.request_generation();
    let next_gen = store.mint_request_gen(false);
    store.set_request_generation(next_gen);
    let images = crate::cache_images::from_request(job_facts.images);
    let out = store.lookup_user_frame(
        &job_facts.key,
        job_facts.born,
        job_facts.history_len,
        job_facts.rewind_len,
        job_facts.user_end,
        job_facts.shared_prefixes,
        job_facts.chunks,
        &job_facts.spans,
        &images,
        job_facts.frame,
    );
    store.set_request_generation(previous_gen);
    store.set_message_starts_scope(&previous_messages);
    store.set_salt_scope(previous_salt);
    store.set_reservation_guard(previous_guard);
    let promised = *promise.lock().unwrap_or_else(|e| e.into_inner());
    drop(store);
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.cache_promise = promised;
    if j.request_gen == 0 {
        j.request_gen = next_gen
            | if job_facts.continuation {
                crate::prompt_cache::CONTINUATION_BIT
            } else {
                0
            };
    }
    out
}

/// Complete a promised keep without spending room another admitted pass has
/// already claimed.
///
/// Upstream: `lane_cache_queue.zig:85  pub fn keep`.
pub fn keep(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, stream: *mut Stream<'_>, at: u32) {
    keep_at(h, job, stream, at, false, false);
}

/// A cancelled pass releases its unused promise; a warm pass can also hand its
/// prefix to a queued follow-up.
///
/// Upstream: `lane_cache_queue.zig:90  pub fn interrupted`.
pub fn interrupted(
    h: &Arc<LaneHost>,
    job: &Arc<Mutex<Job>>,
    stream: *mut Stream<'_>,
    at: u32,
) {
    let mut handoff = false;
    let current_facts = facts(h, job);
    if h.info.warm_turns
        && current_facts.background
        && current_facts.max_tokens == 0
    {
        let queued = h.lock().queued.clone();
        for next in queued {
            if takes_prefix(h, &current_facts, &facts(h, &next), at) {
                handoff = true;
                break;
            }
        }
    }
    {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.cache_promise = Room::default();
    }
    keep_at(h, job, stream, at, true, handoff);
}

fn takes_prefix(h: &LaneHost, current: &Facts, next: &Facts, at: u32) -> bool {
    let Some(store) = h.cache_handle() else {
        return false;
    };
    if current.salt != next.salt {
        return false;
    }
    if next.started
        || next.background
        || next.prompt_only
        || next.untaught
        || !store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .usable_at(at, next.chunks)
    {
        return false;
    }
    let mut s = store.lock().unwrap_or_else(|e| e.into_inner());
    let found = s.prefix_find_at(next.salt, &next.key, next.chunks, &next.spans);
    if found > 0 && found >= at {
        return false;
    }
    s.prefix_would_serve(
        &next.key,
        next.chunks,
        &next.spans,
        &current.key,
        &current.spans,
        at,
    )
}

fn keep_at(
    h: &Arc<LaneHost>,
    job: &Arc<Mutex<Job>>,
    stream: *mut Stream<'_>,
    at: u32,
    cancelled: bool,
    handoff: bool,
) {
    let Some(store_handle) = h.cache_handle().cloned() else {
        return;
    };
    let job_facts = facts(h, job);
    let planned = cancelled || handoff || job_facts.marks.contains(&at);
    let mut request_gen = job_facts.request_gen;
    if request_gen == 0 {
        let mut store = store_handle.lock().unwrap_or_else(|e| e.into_inner());
        let previous_salt = store.salt_scope();
        store.set_salt_scope(job_facts.salt);
        request_gen = store.mint_request_gen(job_facts.continuation);
        store.set_salt_scope(previous_salt);
        job.lock().unwrap_or_else(|e| e.into_inner()).request_gen = request_gen;
    }
    let snapshot = Snapshot::init(h, job, if handoff { Some(at) } else { None });
    let mut store = store_handle.lock().unwrap_or_else(|e| e.into_inner());
    let previous_salt = store.salt_scope();
    store.set_salt_scope(job_facts.salt);
    let previous_gen = store.request_generation();
    store.set_request_generation(request_gen);
    let previous_guard = store.take_reservation_guard();
    store.set_reservation_guard(Some(snapshot.guard()));
    let keep_others = store.keep_others_on();
    store.set_keep_others(keep_others || handoff);
    let budget = store.budget_total();
    let outcome = (|| -> Option<(bool, u64, usize, u64, usize)> {
        if cancelled {
            let bytes = store.family_bytes(at);
            let can = store.evictable_room(None, &job_facts.key);
            let spare = if !store.family_has_trim() {
                store.spare_bytes()
            } else {
                0
            };
            let held = store.held_bytes().saturating_add(spare);
            if bytes > budget.saturating_sub(snapshot.promised.bytes)
                || held.saturating_sub(can.bytes).saturating_add(bytes)
                    > budget.saturating_sub(snapshot.promised.bytes)
                || store.entry_count().saturating_sub(can.slots)
                    >= store
                        .most_entries()
                        .saturating_sub(snapshot.promised.slots)
            {
                return None;
            }
        }
        if !planned {
            let bytes = store.family_bytes(at);
            let promised = snapshot.promised;
            let spare = if !store.family_has_trim() {
                store.spare_bytes()
            } else {
                0
            };
            if store
                .held_bytes()
                .saturating_add(spare)
                .saturating_add(bytes)
                .saturating_add(job_facts.cache_promise.bytes)
                > budget.saturating_sub(promised.bytes)
                || store
                    .entry_count()
                    .saturating_add(job_facts.cache_promise.slots)
                    >= store.most_entries().saturating_sub(promised.slots)
            {
                return None;
            }
        }
        let held_before = store.held_bytes();
        let slots_before = store.entry_count();
        let images = crate::cache_images::from_request(job_facts.images);
        let kept = store.keep_born_frame(
            &job_facts.key,
            job_facts.born,
            at,
            stream as *mut core::ffi::c_void,
            job_facts.chunks,
            &job_facts.spans,
            &images,
            job_facts.frame,
        );
        let held_after = store.held_bytes();
        let slots_after = store.entry_count();
        Some((kept, held_before, slots_before, held_after, slots_after))
    })();
    store.set_keep_others(keep_others);
    store.set_reservation_guard(previous_guard);
    store.set_request_generation(previous_gen);
    store.set_salt_scope(previous_salt);
    drop(store);
    let Some((_kept, held_before, slots_before, held_after, slots_after)) = outcome else {
        return;
    };
    if !planned {
        return;
    }
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.cache_promise.bytes = j
        .cache_promise
        .bytes
        .saturating_sub(held_after.saturating_sub(held_before));
    j.cache_promise.slots = j
        .cache_promise
        .slots
        .saturating_sub(slots_after.saturating_sub(slots_before));
    if j.marks.is_empty() || at >= *j.marks.last().unwrap_or(&0) {
        j.cache_promise = Room::default();
    }
}

/// Whether entry `e` extends queued `job`'s prompt: its salt, tokens, spans
/// and frame match through `e.at`.
///
/// Upstream: `lane_cache_queue.zig:167  fn extends`.
fn extends_facts(h: &LaneHost, current: &Facts, job: &Facts, e: &EntryMeta) -> bool {
    if e.salt != job.salt {
        return false;
    }
    let _ = current;
    if job.prompt_only || job.untaught {
        return false;
    }
    if job.started && job.entry.is_none() && job.lent.is_none() {
        return false; // a lent state stays protected
    }
    let key = &job.key;
    if e.at as usize >= key.len() || e.tokens.is_empty() || e.tokens.len() > key.len() {
        return false;
    }
    let images = crate::cache_images::from_request(job.images);
    if !crate::cache_images::equal(&e.images, &images, e.tokens.len() as u32) {
        return false;
    }
    if !cache_modes::equal(&e.decode_spans, &job.spans, e.at) {
        return false;
    }
    // A queued image job has not prepared its frame key yet; compare the same
    // first word without allocating it (lane_cache_queue.zig:177-183).
    let frame = h.frame_of(&images);
    if e.image_frame != frame {
        return false;
    }
    if frame != 0 && job.key_is_request {
        let first = 0x8000_0000
            | ((tensorfold_core::wyhash::Wyhash::hash(
                u64::from(frame),
                &key[0].to_le_bytes(),
            ) & 0x7fff_ffff) as u32);
        return e.tokens[0] == first && e.tokens[1..] == key[1..e.tokens.len()];
    }
    e.tokens[..] == key[..e.tokens.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::prompt_cache::{CacheStore, Rules, Saved, Snapshots, Store, StoreError};
    use crate::stream::Image;
    use crate::backend::FixedClock;
    use std::sync::Mutex as StdMutex;
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

    #[derive(Clone, Default)]
    struct TestSnaps;

    impl Snapshots for TestSnaps {
        fn bytes(&self, at: u32) -> u64 {
            64 + 4 * u64::from(at)
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            Ok(Box::new(at))
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Err(StoreError::CopyFailed)
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }

    struct SharedTest(Arc<StdMutex<Store<TestSnaps>>>);

    impl CacheStore for SharedTest {
        fn lookup_rewind(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
        ) -> Lookup {
            self.0
                .lock()
                .unwrap()
                .lookup_rewind(prompt, history_len, rewind_len, shared, starts, &[])
        }
        fn lookup_rewind_spans(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
            spans: &[Span],
        ) -> Lookup {
            self.0
                .lock()
                .unwrap()
                .lookup_rewind(prompt, history_len, rewind_len, shared, starts, spans)
        }
        fn keep(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
        ) -> bool {
            self.0.lock().unwrap().keep(prompt, at, owner, starts, &[])
        }
        fn keep_spans(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
            spans: &[Span],
        ) -> bool {
            self.0
                .lock()
                .unwrap()
                .keep(prompt, at, owner, starts, spans)
        }
        fn keep_born_frame(
            &mut self,
            prompt: &[u32],
            born: u32,
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
            spans: &[Span],
            images: &[Image<'_>],
            frame: u32,
        ) -> bool {
            self.0.lock().unwrap().keep_born_frame(
                prompt, born, at, owner, starts, spans, images, frame,
            )
        }
        fn rule_lookahead(&self) -> u32 {
            self.0.lock().unwrap().rule_lookahead()
        }
        fn rule_warm_usable(&self) -> bool {
            self.0.lock().unwrap().rule_warm_usable()
        }
        fn usable_at(&self, at: u32, starts: &[u32]) -> bool {
            self.0.lock().unwrap().usable_at(at, starts)
        }
        fn entry_meta(&self, id: u64) -> Option<EntryMeta> {
            self.0.lock().unwrap().entry_meta(id)
        }
        fn entry_meta_by_serial(&self, serial: u64) -> Option<EntryMeta> {
            self.0.lock().unwrap().entry_meta_by_serial(serial)
        }
        fn entries_meta(&self) -> Vec<EntryMeta> {
            self.0.lock().unwrap().entries_meta()
        }
        fn set_reservation_guard(&mut self, guard: Option<Guard>) {
            self.0.lock().unwrap().set_reservation_guard(guard);
        }
        fn take_reservation_guard(&mut self) -> Option<Guard> {
            self.0.lock().unwrap().take_reservation_guard()
        }
        fn set_keep_others(&mut self, on: bool) {
            self.0.lock().unwrap().set_keep_others(on);
        }
        fn keep_others_on(&self) -> bool {
            self.0.lock().unwrap().keep_others_on()
        }
        fn salt_scope(&self) -> Option<u64> {
            self.0.lock().unwrap().salt_scope()
        }
        fn set_salt_scope(&mut self, salt: Option<u64>) {
            self.0.lock().unwrap().set_salt_scope(salt);
        }
        fn request_generation(&self) -> u64 {
            self.0.lock().unwrap().request_generation()
        }
        fn set_request_generation(&mut self, generation: u64) {
            self.0.lock().unwrap().set_request_generation(generation);
        }
        fn mint_request_gen(&mut self, continuation: bool) -> u64 {
            self.0.lock().unwrap().mint_request_gen(continuation)
        }
        fn held_bytes(&self) -> u64 {
            self.0.lock().unwrap().held_bytes()
        }
        fn budget_total(&self) -> u64 {
            self.0.lock().unwrap().budget_total()
        }
        fn most_entries(&self) -> usize {
            self.0.lock().unwrap().most_entries()
        }
        fn entry_count(&self) -> usize {
            self.0.lock().unwrap().entry_count()
        }
        fn family_bytes(&self, at: u32) -> u64 {
            self.0.lock().unwrap().family_bytes(at)
        }
        fn family_has_trim(&self) -> bool {
            self.0.lock().unwrap().family_has_trim()
        }
        fn spare_bytes(&mut self) -> u64 {
            self.0.lock().unwrap().spare_bytes()
        }
        fn evictable_room(&mut self, skip: Option<u64>, prompt: &[u32]) -> Room {
            self.0.lock().unwrap().evictable_room(skip, prompt)
        }
        fn clear(&mut self) {
            self.0.lock().unwrap().clear();
        }
        fn counts_kept(&self) -> u64 {
            self.0.lock().unwrap().counts_kept()
        }
        fn report(&mut self, prompt: usize, from: u32, kept: u64, now: i128) {
            self.0.lock().unwrap().report(prompt, from, kept, now);
        }
        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.lock().unwrap().resumed(id, prompt, ok);
        }
        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let mut g = self.0.lock().unwrap();
            CacheStore::saved_ptr(&mut *g, id)
        }
        fn entry_at(&self, id: u64) -> u32 {
            self.0.lock().unwrap().entry_at(id)
        }
    }

    fn leaked(words: &[u32]) -> &'static [u32] {
        Box::leak(words.to_vec().into_boxed_slice())
    }

    #[test]
    fn queued_cache_one_snapshot_protects_each_jobs_deepest_usable_prefix_including_a_shorter_fork() {
        let store = Arc::new(StdMutex::new(Store::new(
            TestSnaps,
            Rules {
                min_prompt: 0,
                ..Rules::default()
            },
            1000,
        )));
        let words = leaked(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        for at in [8u32, 12] {
            let _ = store
                .lock()
                .unwrap()
                .keep_born(&words[..at as usize], at, at, std::ptr::null_mut(), &[], &[]);
        }
        let host = LaneHost::test_host(2).with_cache(Box::new(SharedTest(Arc::clone(&store))));
        let host = Arc::new(host);
        let request = Box::new(Request {
            prompt: words,
            max_tokens: 1,
            ..Request::default()
        });
        let short = Box::new(Request {
            prompt: &words[..10],
            max_tokens: 1,
            ..Request::default()
        });
        let current = host.test_job(1, request);
        let queued = host.test_job(
            2,
            Box::new(Request {
                prompt: words,
                max_tokens: 1,
                ..Request::default()
            }),
        );
        let fork = host.test_job(3, short);
        let mut snapshot = Snapshot {
            entries: Vec::new(),
            promised: Room::default(),
            replacement: None,
        };
        snapshot.protect(&host, &current, &queued);
        assert_eq!(1, snapshot.entries.len());
        assert_eq!(12, snapshot.entries[0].at);
        snapshot.protect(&host, &current, &fork);
        assert_eq!(2, snapshot.entries.len());
        assert_eq!(8, snapshot.entries[1].at);
    }

    #[test]
    fn queued_cache_a_lent_jobs_own_state_stays_protected_when_a_longer_prefix_is_kept_after_it_lent() {
        let store = Arc::new(StdMutex::new(Store::new(
            TestSnaps,
            Rules {
                min_prompt: 0,
                ..Rules::default()
            },
            1000,
        )));
        let words = leaked(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        {
            let mut s = store.lock().unwrap();
            let _ = s.keep_born(&words[..8], 8, 8, std::ptr::null_mut(), &[], &[]);
        }
        let lent_id = store.lock().unwrap().entries()[0].id;
        let host = LaneHost::test_host(2).with_cache(Box::new(SharedTest(Arc::clone(&store))));
        let host = Arc::new(host);
        let request = Box::new(Request {
            prompt: words,
            max_tokens: 1,
            ..Request::default()
        });
        let current = host.test_job(1, request);
        let waiting = host.test_job(
            2,
            Box::new(Request {
                prompt: words,
                max_tokens: 1,
                ..Request::default()
            }),
        );
        {
            let mut w = waiting.lock().unwrap();
            w.started = true;
            w.lent = Some(lent_id);
        }
        {
            let mut s = store.lock().unwrap();
            let _ = s.keep_born(&words[..12], 12, 12, std::ptr::null_mut(), &[], &[]);
        }
        let mut snapshot = Snapshot {
            entries: Vec::new(),
            promised: Room::default(),
            replacement: None,
        };
        snapshot.protect(&host, &current, &waiting);
        assert_eq!(1, snapshot.entries.len());
        assert_eq!(lent_id, snapshot.entries[0].id);
    }

    #[test]
    fn queued_cache_extends_checks_queued_tokens_and_salt() {
        let words = leaked(&[1, 2, 3, 4, 5, 6]);
        let request = Box::new(Request {
            prompt: words,
            max_tokens: 1,
            ..Request::default()
        });
        let host = LaneHost::test_host(2);
        let current = host.test_job(1, request);
        let queued = host.test_job(
            2,
            Box::new(Request {
                prompt: words,
                max_tokens: 1,
                ..Request::default()
            }),
        );
        let current_facts = facts(&host, &current);
        let queued_facts = facts(&host, &queued);
        let mut e = EntryMeta {
            id: 1,
            serial: 1,
            at: 3,
            expired: false,
            tokens: words[..3].to_vec(),
            salt: None,
            decode_spans: Vec::new(),
            images: Vec::new(),
            image_frame: 0,
            bytes: 1,
        };
        assert!(extends_facts(&host, &current_facts, &queued_facts, &e));
        e.tokens[1] = 99;
        assert!(!extends_facts(&host, &current_facts, &queued_facts, &e));
        e.tokens[1] = 2;
        e.salt = Some(7);
        assert!(!extends_facts(&host, &current_facts, &queued_facts, &e));
    }

    /// A host-level queued cache follow-up walk adapted from
    /// `lane_host_cache_queue_test.zig:133`: one simultaneous follow-up resumes
    /// its kept state and completes with the fake's tokens.
    #[derive(Clone)]
    struct Boxed(Arc<StdMutex<BoxedInner>>);

    #[derive(Default)]
    struct BoxedInner {
        cached: Option<u32>,
        count: usize,
        reason: Option<Reason>,
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Prefilled(at) => g.cached = Some(at),
                Event::Tokens(t) => g.count += t.len(),
                Event::Finished(f) => g.reason = Some(f.reason),
                _ => {}
            }
        }
    }

    #[test]
    fn queued_cache_a_follow_up_resumes_one_kept_state_and_finishes() {
        let store = Arc::new(StdMutex::new(Store::new(
            TestSnaps,
            Rules {
                min_prompt: 0,
                min_gap: 0,
                ..Rules::default()
            },
            100,
        )));
        let words = leaked(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]);
        {
            let mut s = store.lock().unwrap();
            let _ = s.keep_born(&words[..12], 12, 12, std::ptr::null_mut(), &[], &[]);
        }
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        fake.prefill_chunks = 3;
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the test config"),
        ));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake.stepped(), clock);
        let host = LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedTest(Arc::clone(&store))))
        .start();
        let b = Boxed(Arc::new(StdMutex::new(BoxedInner::default())));
        host.submit(
            1,
            Box::new(Request {
                prompt: words,
                max_tokens: 4,
                history_len: 16,
                chunks: &[4, 8, 12, 16],
                ..Request::default()
            }),
            Box::new(b.clone()),
        )
        .unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if b.0.lock().unwrap().reason.is_some() {
                break;
            }
            assert!(std::time::Instant::now() < until, "FollowupTimedOut");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let g = b.0.lock().unwrap();
        assert_eq!(Some(Reason::Length), g.reason);
        assert_eq!(4, g.count);
        drop(g);
        host.stop();
    }
}
