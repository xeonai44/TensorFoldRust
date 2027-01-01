//! Shared lane-host integration test plumbing: a `Send` snapshot family over
//! the fake target and a complete `CacheStore` forwarding wrapper around a
//! real `Store<Snaps>` (upstream tests reach `pc.Store` directly; the port's
//! host holds `dyn CacheStore`, so the test keeps an `Arc<Mutex<Store>>` beside
//! it). Port adaptation, labelled: no raw aliasing beyond the family's
//! `saved_ptr` bridge to the fake backend's `*mut Vec<u32>` restore contract.

use std::cell::UnsafeCell;
use std::sync::{Arc, Mutex};

use crate::cache_modes::Span;
use crate::prompt_cache::{
    CacheStore, EntryMeta, Lookup, Rules, Saved, Snapshots, Store, StoreError,
};
use crate::prompt_cache_reserve::{Guard, Room};
use crate::rows_ask::{Ask, Keys};
use crate::stream::{Image, Stream};

/// A kept state's copy: the prompt prefix tokens the fake target restores.
pub struct SavedTokens {
    pub tokens: UnsafeCell<Vec<u32>>,
}

// Safety: Saved is moved between the cache and the engine thread, but only the
// engine thread reads its tokens (the fake's prompt restore); the test reads
// counters from the shared state, never the cell.
unsafe impl Send for SavedTokens {}

/// The optional bookkeeping the reuse walk's `Snaps` keeps: saves, live
/// snapshots, and the store's hit count seen at each save.
#[derive(Default)]
pub struct SnapState {
    pub hits_at_save: [u64; 4],
    pub saves: usize,
    pub live: usize,
    pub store_hits: u64,
}

/// The fake target's snapshot family (upstream's `Snaps` struct, with the
/// bookkeeping cell the budget walk uses).
#[derive(Clone, Default)]
pub struct Snaps {
    pub state: Option<Arc<Mutex<SnapState>>>,
}

impl Snaps {
    pub fn tracked() -> (Snaps, Arc<Mutex<SnapState>>) {
        let state = Arc::new(Mutex::new(SnapState::default()));
        (
            Snaps {
                state: Some(Arc::clone(&state)),
            },
            state,
        )
    }
}

impl Snapshots for Snaps {
    fn bytes(&self, at: u32) -> u64 {
        64 + 4 * u64::from(at)
    }

    fn save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        if owner.is_null() {
            return Err(StoreError::CopyFailed);
        }
        // Safety: the host's keep hook passes the job's live boxed stream, and
        // the prompt tokens are copied before the hook returns.
        let stream = unsafe { &*(owner as *const Stream<'static>) };
        let n = at as usize;
        if n > stream.prompt().len() {
            return Err(StoreError::CopyFailed);
        }
        if let Some(state) = &self.state {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            let save = s.saves;
            if save < s.hits_at_save.len() {
                s.hits_at_save[save] = s.store_hits;
            }
            s.saves += 1;
            s.live += 1;
        }
        Ok(Box::new(SavedTokens {
            tokens: UnsafeCell::new(stream.prompt()[..n].to_vec()),
        }))
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        // The fake restores itself from saved_ptr (upstream BackendRestores).
        Err(StoreError::CopyFailed)
    }

    fn drop_saved(&mut self, _saved: Saved) {
        if let Some(state) = &self.state {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            s.live = s.live.saturating_sub(1);
        }
    }

    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let s = saved
            .downcast_ref::<SavedTokens>()
            .expect("the test family's saved tokens");
        // The engine thread reads this Vec through the pointer while the
        // saved box is alive (the fake's restore contract); UnsafeCell::get
        // needs no unsafe itself, only the caller's lifetime contract.
        s.tokens.get() as *mut core::ffi::c_void
    }
}

/// A store observer run after a mutating cache call.
pub type StoreObserver<F> = Arc<dyn Fn(&Store<F>) + Send + Sync>;

/// The host's type-erased cache face over a shared real store, with an
/// optional observer run after each mutating call (the reuse walk syncs the
/// store's hit count before the family's next save reads it).
pub struct SharedStore<F: Snapshots + Send + Clone + 'static> {
    pub store: Arc<Mutex<Store<F>>>,
    pub on_change: Option<StoreObserver<F>>,
}

impl<F: Snapshots + Send + Clone + 'static> SharedStore<F> {
    pub fn new(store: Arc<Mutex<Store<F>>>) -> SharedStore<F> {
        SharedStore {
            store,
            on_change: None,
        }
    }

    pub fn with_observer(
        store: Arc<Mutex<Store<F>>>,
        on_change: impl Fn(&Store<F>) + Send + Sync + 'static,
    ) -> SharedStore<F> {
        SharedStore {
            store,
            on_change: Some(Arc::new(on_change)),
        }
    }

    fn sync(&self) {
        if let Some(cb) = &self.on_change {
            let g = self.store.lock().unwrap_or_else(|e| e.into_inner());
            cb(&g);
        }
    }
}

impl<F: Snapshots + Send + Clone + 'static> CacheStore for SharedStore<F> {
    fn lookup_rewind(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
    ) -> Lookup {
        let out = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lookup_rewind(prompt, history_len, rewind_len, shared, starts, &[]);
        self.sync();
        out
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
        let out = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lookup_rewind(prompt, history_len, rewind_len, shared, starts, spans);
        self.sync();
        out
    }
    #[allow(clippy::too_many_arguments)]
    fn lookup_user_frame(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[Image<'_>],
        frame: u32,
    ) -> Lookup {
        let out = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lookup_user_frame(
                prompt, born, history_len, rewind_len, user_end, shared, starts, spans, images,
                frame,
            );
        self.sync();
        out
    }
    fn keep(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
    ) -> bool {
        let out = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keep(prompt, at, owner, starts, &[]);
        self.sync();
        out
    }
    fn keep_spans(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        let out = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keep(prompt, at, owner, starts, spans);
        self.sync();
        out
    }
    #[allow(clippy::too_many_arguments)]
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
        let out = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keep_born_frame(prompt, born, at, owner, starts, spans, images, frame);
        self.sync();
        out
    }
    fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resumed(id, prompt, ok);
        self.sync();
    }
    fn resumed_with_reason(
        &mut self,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resumed_with_reason(id, prompt, failure);
        self.sync();
    }
    fn release_entry(&mut self, id: u64) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(id);
        self.sync();
    }
    fn reborrow(&mut self, serial: u64) -> Option<u64> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reborrow(serial)
    }
    fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
        let mut g = self.store.lock().unwrap_or_else(|e| e.into_inner());
        CacheStore::saved_ptr(&mut *g, id)
    }
    fn entry_at(&self, id: u64) -> u32 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry_at(id)
    }
    fn clear(&mut self) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.sync();
    }
    fn counts_kept(&self) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .counts_kept()
    }
    fn set_hold(&mut self, hold: bool) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_hold(hold);
    }
    fn shed(&mut self, mark: u64) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shed(mark)
    }
    fn budget_bytes(&self) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .budget_bytes()
    }
    fn report(&mut self, prompt: usize, from: u32, kept: u64, now: i128) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .report(prompt, from, kept, now);
    }
    fn prefix_find_at(
        &mut self,
        salt: Option<u64>,
        key: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> u32 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix_find_at(salt, key, starts, spans)
    }
    fn prefix_min_gap(&self) -> u32 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix_min_gap()
    }
    fn prefix_most(&self) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix_most()
    }
    fn prefix_would_serve(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        kept: &[u32],
        kept_spans: &[Span],
        at: u32,
    ) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix_would_serve(prompt, starts, spans, kept, kept_spans, at)
    }
    fn rule_lookahead(&self) -> u32 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rule_lookahead()
    }
    fn rule_warm_usable(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rule_warm_usable()
    }
    fn usable_at(&self, at: u32, starts: &[u32]) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .usable_at(at, starts)
    }
    fn entry_meta(&self, id: u64) -> Option<EntryMeta> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry_meta(id)
    }
    fn entry_meta_by_serial(&self, serial: u64) -> Option<EntryMeta> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry_meta_by_serial(serial)
    }
    fn entries_meta(&self) -> Vec<EntryMeta> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries_meta()
    }
    fn set_reservation_guard(&mut self, guard: Option<Guard>) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_reservation_guard(guard);
    }
    fn take_reservation_guard(&mut self) -> Option<Guard> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_reservation_guard()
    }
    fn set_keep_others(&mut self, on: bool) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_keep_others(on);
    }
    fn keep_others_on(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keep_others_on()
    }
    fn salt_scope(&self) -> Option<u64> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .salt_scope()
    }
    fn set_salt_scope(&mut self, salt: Option<u64>) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_salt_scope(salt);
    }
    fn message_starts_scope(&self) -> Vec<u32> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .message_starts_scope()
    }
    fn set_message_starts_scope(&mut self, starts: &[u32]) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_message_starts_scope(starts);
    }
    fn request_generation(&self) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .request_generation()
    }
    fn set_request_generation(&mut self, generation: u64) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_request_generation(generation);
    }
    fn mint_request_gen(&mut self, continuation: bool) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mint_request_gen(continuation)
    }
    fn held_bytes(&self) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .held_bytes()
    }
    fn budget_total(&self) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .budget_total()
    }
    fn most_entries(&self) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .most_entries()
    }
    fn entry_count(&self) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry_count()
    }
    fn bump_failed(&mut self) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bump_failed();
    }
    fn family_bytes(&self, at: u32) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .family_bytes(at)
    }
    fn family_has_trim(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .family_has_trim()
    }
    fn spare_bytes(&mut self) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .spare_bytes()
    }
    fn evictable_room(&mut self, skip: Option<u64>, prompt: &[u32]) -> Room {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evictable_room(skip, prompt)
    }
    fn fetch_disk_present(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fetch_disk_present()
    }
    fn rows_step(&mut self, budget_ns: i128) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_step(budget_ns)
    }
    fn rows_drain(&mut self, deadline: i128) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_drain(deadline)
    }
    fn rows_prefilled(&mut self, tokens: usize, ns: i128) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_prefilled(tokens, ns);
    }
    fn rows_expiry_due(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_expiry_due()
    }
    fn rows_expire(&mut self, force: bool) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_expire(force);
    }
    fn rows_ready(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_ready()
    }
    fn rows_sync_writes(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_sync_writes()
    }
    fn rows_flush(&mut self, deadline: i128) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rows_flush(deadline)
    }
    fn imprint_answer(&mut self, ask: &mut Ask, keys: Keys, decoded_rows: bool) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .imprint_answer(ask, keys, decoded_rows);
        self.sync();
    }
    fn repeat_note(&mut self, tokens: &[u32]) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .repeat_note(tokens);
    }
    fn repeat_keyed(&self) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .repeat_keyed()
    }
    fn scopes_clear(&mut self) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scopes_clear();
    }
    fn scopes_deinit(&mut self) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scopes_deinit();
    }
    fn scope_count(&self) -> usize {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scope_count()
    }
    fn scoped_slot(&self, scope: u64) -> Option<usize> {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_slot(scope)
    }
    fn scoped_dropped(&self, idx: usize) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_dropped(idx)
    }
    fn scoped_gone(&self, idx: usize) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_gone(idx)
    }
    fn scoped_acquire(&mut self, idx: usize) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_acquire(idx);
    }
    fn scoped_release(&mut self, idx: usize) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_release(idx);
    }
    #[allow(clippy::too_many_arguments)]
    fn scoped_lookup(
        &mut self,
        idx: usize,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        message_starts: &[u32],
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[Image<'_>],
        frame: u32,
    ) -> Lookup {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_lookup(
                idx,
                prompt,
                born,
                history_len,
                rewind_len,
                user_end,
                message_starts,
                shared,
                starts,
                spans,
                images,
                frame,
            )
    }
    fn scoped_saved_ptr(&mut self, idx: usize, id: u64) -> *mut core::ffi::c_void {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_saved_ptr(idx, id)
    }
    fn scoped_entry_at(&self, idx: usize, id: u64) -> u32 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_entry_at(idx, id)
    }
    fn scoped_counts_kept(&self, idx: usize) -> u64 {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_counts_kept(idx)
    }
    fn scoped_resumed(&mut self, idx: usize, id: u64, prompt: &[u32], ok: bool) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_resumed(idx, id, prompt, ok);
    }
    fn scoped_resumed_with_reason(
        &mut self,
        idx: usize,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_resumed_with_reason(idx, id, prompt, failure);
    }
    fn scoped_release_entry(&mut self, idx: usize, id: u64) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_release_entry(idx, id);
    }
    #[allow(clippy::too_many_arguments)]
    fn scoped_keep_born_frame(
        &mut self,
        idx: usize,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[Image<'_>],
        frame: u32,
    ) -> bool {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_keep_born_frame(
                idx, prompt, born, at, owner, starts, spans, images, frame,
            )
    }
    fn scoped_mark_lost(&mut self, idx: usize) {
        self.store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_mark_lost(idx);
    }
}

/// A simple rules set for the host cache walks: no lookahead, keep from 4
/// tokens apart (upstream `.min_gap = 4, .min_prompt = 0`).
pub fn rules() -> Rules {
    Rules {
        min_gap: 4,
        min_prompt: 0,
        ..Rules::default()
    }
}
