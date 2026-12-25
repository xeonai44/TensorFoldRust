//! CUDA Drama 3's reference cache: device copies of a lane's state after a voice's invariant prompt rows, LRU bounded.
//!
//! Port of `zig/src/native/drama_reference.zig` (321 lines): the bounded
//! LRU cache over a [`Lane`] trait, plus the pure `savedRows` boundary rule.

use crate::common::{CtxError, Options};
use crate::kv_state::State;
use crate::reference_cache::{Frame, prefill_rows};

/// Entries kept without TF_DRAMA_REFERENCE_CACHE: none, so the cache is opt-in.
///
/// Upstream: `drama_reference.zig:8  pub const default_entries`.
pub const DEFAULT_ENTRIES: u32 = 0;
/// The most entries TF_DRAMA_REFERENCE_CACHE may ask for.
///
/// Upstream: `drama_reference.zig:10  pub const max_entries`.
pub const MAX_ENTRIES: u32 = 16;

/// The rows a prompt resumes after: Metal's boundary on this lane's chunks, so cached and uncached cuts agree.
///
/// Upstream: `drama_reference.zig:13  pub fn savedRows`.
#[must_use]
pub fn saved_rows(total: usize, reference_rows: usize, o: Options) -> usize {
    prefill_rows(total, reference_rows, o.max_rows)
}

/// One lane's state the reference cache copies (upstream's comptime `Lane`).
pub trait Lane {
    type Saved;

    fn options(&self) -> Options;
    fn start_prompt(&mut self, frames: &[Frame]) -> Result<(), CtxError>;
    fn prompt_chunk(
        &mut self,
        n: usize,
        c0: usize,
        t: usize,
        extra: Option<*const core::ffi::c_void>,
    ) -> Result<(), CtxError>;
    fn reference_bytes(&self, rows: usize) -> usize;
    fn alloc_reference(&mut self, rows: usize) -> Result<Self::Saved, CtxError>;
    fn free_reference(saved: &mut Self::Saved);
    fn save_reference(&mut self, saved: &mut Self::Saved, rows: usize) -> Result<(), CtxError>;
    fn load_reference(&mut self, saved: &mut Self::Saved, rows: usize) -> Result<(), CtxError>;
    /// Duplicate a key; the test seam for an allocation failure on the key copy.
    fn alloc_key(&mut self, frames: &[Frame]) -> Result<Vec<Frame>, CtxError> {
        Ok(frames.to_vec())
    }
    /// `free` for an owned key.
    fn free_key(_key: &mut Vec<Frame>) {}
}

/// Entries shared by every lane, keyed by their saved rows plus the tower's lookahead row; worker-thread only.
///
/// Upstream: `drama_reference.zig:18  pub const Cache`.
pub struct Cache<L: Lane> {
    pub capacity: usize,
    entries: Vec<Entry<L::Saved>>,
    pub clock: u64,
    warned: bool,
}

struct Entry<S> {
    key: Vec<Frame>,
    saved: S,
    used: u64,
}

impl<L: Lane> Default for Cache<L> {
    fn default() -> Self {
        Cache {
            capacity: 0,
            entries: Vec::new(),
            clock: 0,
            warned: false,
        }
    }
}

impl<L: Lane> Cache<L> {
    /// Entries kept at most.
    pub fn entries_len(&self) -> usize {
        self.entries.len()
    }

    /// One prompt round: the first resumes after a cached reference or starts whole; the boundary chunk saves.
    ///
    /// Upstream: `drama_reference.zig:31  pub fn prompt`.
    ///
    /// # Errors
    /// The lane's prompt error.
    pub fn prompt(
        &mut self,
        lane: &mut L,
        frames: &[Frame],
        reference_rows: usize,
        state: &mut State,
    ) -> Result<(), CtxError> {
        let rows = if self.capacity == 0 {
            0
        } else {
            saved_rows(frames.len(), reference_rows, lane.options())
        };
        if !state.started {
            lane.start_prompt(frames)?;
            state.prompt = 0;
            if let Some(i) = self.find(frames, rows) {
                if lane.load_reference(&mut self.entries[i].saved, rows).is_ok() {
                    state.prompt = rows;
                } else {
                    self.drop_entry(i);
                    lane.start_prompt(frames)?;
                }
            }
            state.started = true;
        }
        let from = state.prompt;
        let count = lane.options().prompt_rows(frames.len() - from);
        lane.prompt_chunk(frames.len(), from, count, None)?;
        state.prompt += count;
        if from < rows && state.prompt == rows {
            self.store(lane, frames, rows);
        }
        Ok(())
    }

    /// The entry saved after `rows` rows whose identity is frames[0..rows + 1], marked used.
    ///
    /// Upstream: `drama_reference.zig:61  pub fn find`.
    pub fn find(&mut self, frames: &[Frame], rows: usize) -> Option<usize> {
        if rows == 0 {
            return None;
        }
        assert!(rows < frames.len());
        let identity = &frames[..rows + 1];
        for (i, e) in self.entries.iter_mut().enumerate() {
            if e.key.as_slice() == identity {
                self.clock += 1;
                e.used = self.clock;
                return Some(i);
            }
        }
        None
    }

    /// The lane's state after frames[0..rows] as an entry, evicting the least recently used; never fails a request.
    ///
    /// Upstream: `drama_reference.zig:78  pub fn store`.
    pub fn store(&mut self, lane: &mut L, frames: &[Frame], rows: usize) {
        if self.capacity == 0 || self.find(frames, rows).is_some() {
            return;
        }
        if self.entries.len() >= self.capacity {
            let oldest = self.oldest();
            self.drop_entry(oldest);
        }
        if self.fill(lane, frames, rows).is_err() {
            self.warned = true;
        }
    }

    fn fill(&mut self, lane: &mut L, frames: &[Frame], rows: usize) -> Result<(), CtxError> {
        let mut key = lane.alloc_key(&frames[..rows + 1])?;
        let mut saved = match lane.alloc_reference(lane.reference_bytes(rows)) {
            Ok(s) => s,
            Err(e) => {
                L::free_key(&mut key);
                return Err(e);
            }
        };
        if let Err(e) = lane.save_reference(&mut saved, rows) {
            L::free_reference(&mut saved);
            L::free_key(&mut key);
            return Err(e);
        }
        self.clock += 1;
        self.entries.push(Entry { key, saved, used: self.clock });
        Ok(())
    }

    /// Upstream: `drama_reference.zig:101  pub fn drop`.
    pub fn drop_entry(&mut self, i: usize) {
        let mut e = self.entries.swap_remove(i);
        L::free_reference(&mut e.saved);
        L::free_key(&mut e.key);
    }

    fn oldest(&self) -> usize {
        let mut at = 0usize;
        for (i, e) in self.entries.iter().enumerate() {
            if e.used < self.entries[at].used {
                at = i;
            }
        }
        at
    }

    /// Frees every entry; device copies need the lanes' context current and their streams idle.
    ///
    /// Upstream: `drama_reference.zig:114  pub fn deinit`.
    pub fn deinit(&mut self) {
        while !self.entries.is_empty() {
            let last = self.entries.len() - 1;
            self.drop_entry(last);
        }
        *self = Cache::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::CtxError;
    use tensorfold_core::wyhash::Wyhash;

    #[derive(Debug)]
    enum FakeErr {
        OutOfMemory,
        CudaFailed,
    }
    impl std::fmt::Display for FakeErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                FakeErr::OutOfMemory => f.write_str("OutOfMemory"),
                FakeErr::CudaFailed => f.write_str("CudaFailed"),
            }
        }
    }
    impl std::error::Error for FakeErr {}

    fn err(e: FakeErr) -> CtxError {
        Box::new(e)
    }

    struct FakeLane {
        o: Options,
        acc: u64,
        kv: [u64; 64],
        frames: Vec<Frame>,
        cuts: Vec<usize>,
        fail_alloc: bool,
        fail_save: bool,
        fail_load: bool,
        fail_key: bool,
    }

    impl FakeLane {
        fn new(o: Options) -> FakeLane {
            FakeLane {
                o,
                acc: 0,
                kv: [0; 64],
                frames: Vec::new(),
                cuts: Vec::new(),
                fail_alloc: false,
                fail_save: false,
                fail_load: false,
                fail_key: false,
            }
        }
    }

    impl Lane for FakeLane {
        type Saved = Vec<u64>;

        fn options(&self) -> Options {
            self.o
        }

        fn start_prompt(&mut self, frames: &[Frame]) -> Result<(), CtxError> {
            self.acc = 0;
            self.frames = frames.to_vec();
            self.cuts.clear();
            self.kv = [0xa5; 64];
            Ok(())
        }

        fn prompt_chunk(
            &mut self,
            n: usize,
            c0: usize,
            t: usize,
            _extra: Option<*const core::ffi::c_void>,
        ) -> Result<(), CtxError> {
            self.cuts.push(c0);
            let mut frame_bytes = [0u8; 44];
            for col in 0..11 {
                frame_bytes[col * 4..][..4].copy_from_slice(&self.frames[0][col].to_ne_bytes());
            }
            let _ = frame_bytes;
            for row in c0..c0 + t {
                let next: Frame = if row + 1 < n { self.frames[row + 1] } else { [-1; 11] };
                let mut h = Wyhash::init(self.acc);
                for x in self.frames[row] {
                    h.update(&x.to_ne_bytes());
                }
                for x in next {
                    h.update(&x.to_ne_bytes());
                }
                h.update(&c0.to_ne_bytes());
                h.update(&t.to_ne_bytes());
                for k in &self.kv[..row] {
                    h.update(&k.to_ne_bytes());
                }
                self.acc = h.final_();
                self.kv[row] = self.acc;
            }
            Ok(())
        }

        fn reference_bytes(&self, rows: usize) -> usize {
            rows + 1
        }

        fn alloc_reference(&mut self, rows: usize) -> Result<Vec<u64>, CtxError> {
            if self.fail_alloc {
                return Err(err(FakeErr::OutOfMemory));
            }
            Ok(vec![0u64; rows])
        }

        fn free_reference(_saved: &mut Vec<u64>) {}

        fn save_reference(&mut self, saved: &mut Vec<u64>, rows: usize) -> Result<(), CtxError> {
            if self.fail_save {
                return Err(err(FakeErr::CudaFailed));
            }
            saved[..rows].copy_from_slice(&self.kv[..rows]);
            saved[rows] = self.acc;
            Ok(())
        }

        fn load_reference(&mut self, saved: &mut Vec<u64>, rows: usize) -> Result<(), CtxError> {
            if self.fail_load {
                self.acc ^= 1;
                return Err(err(FakeErr::CudaFailed));
            }
            self.kv[..rows].copy_from_slice(&saved[..rows]);
            self.acc = saved[rows];
            Ok(())
        }

        fn alloc_key(&mut self, frames: &[Frame]) -> Result<Vec<Frame>, CtxError> {
            if self.fail_key {
                return Err(err(FakeErr::OutOfMemory));
            }
            Ok(frames.to_vec())
        }
    }

    fn run(c: &mut Cache<FakeLane>, l: &mut FakeLane, frames: &[Frame], reference_rows: usize) -> u64 {
        let mut state = State::default();
        while state.prompt < frames.len() {
            c.prompt(l, frames, reference_rows, &mut state).unwrap();
        }
        assert_eq!(state.prompt, frames.len());
        l.acc
    }

    fn voice(seed: i32, text: i32) -> [Frame; 40] {
        let mut frames = [[0i32; 11]; 40];
        for (i, f) in frames.iter_mut().enumerate() {
            *f = [seed * 1000 + i as i32; 11];
        }
        for f in &mut frames[30..] {
            f[0] = text;
        }
        frames
    }

    /// Upstream: `drama_reference.zig` "a hit makes the uncached chunk cuts and ends in the uncached state".
    #[test]
    fn a_hit_makes_the_uncached_chunk_cuts_and_ends_in_the_uncached_state() {
        for chunk in [1usize, 4, 8, 16] {
            for reference_rows in [2usize, 9, 17, 30, 39] {
                let o = Options { max_rows: chunk, attn_chunk: chunk, ..Options::default() };
                let mut plain: Cache<FakeLane> = Cache::default();
                let mut l = FakeLane::new(o);
                let a = voice(1, 7);
                let want = run(&mut plain, &mut l, &a, reference_rows);
                let uncached_cuts = l.cuts.clone();
                let mut c: Cache<FakeLane> = Cache { capacity: 2, ..Cache::default() };
                assert_eq!(want, run(&mut c, &mut l, &a, reference_rows));
                assert_eq!(uncached_cuts, l.cuts);
                let rows = saved_rows(a.len(), reference_rows, o);
                assert_eq!(c.entries_len(), usize::from(rows > 0));
                assert_eq!(want, run(&mut c, &mut l, &a, reference_rows));
                let skipped = if rows == 0 { 0 } else { rows / chunk };
                assert_eq!(&uncached_cuts[skipped..], l.cuts.as_slice());
                assert_eq!(rows % chunk, 0);
                if rows > 0 {
                    assert!(rows < reference_rows);
                }
            }
        }
    }

    /// Upstream: `drama_reference.zig` "resuming off a chunk boundary would change the state".
    #[test]
    fn resuming_off_a_chunk_boundary_would_change_the_state() {
        let o = Options { max_rows: 4, attn_chunk: 4, ..Options::default() };
        let mut l = FakeLane::new(o);
        let a = voice(1, 7);
        let mut plain: Cache<FakeLane> = Cache::default();
        let want = run(&mut plain, &mut l, &a, 30);
        l.start_prompt(&a).unwrap();
        let mut at = 0usize;
        while at < a.len() {
            let count = if at < 29 { o.prompt_rows(a.len() - at).min(29 - at) } else { o.prompt_rows(a.len() - at) };
            l.prompt_chunk(a.len(), at, count, None).unwrap();
            at += count;
        }
        assert_ne!(want, l.acc);
    }

    /// Upstream: `drama_reference.zig` "the identity is every saved row and the lookahead row, never the request text".
    #[test]
    fn the_identity_is_every_saved_row_and_the_lookahead_row_never_the_request_text() {
        let o = Options { max_rows: 4, attn_chunk: 4, ..Options::default() };
        let mut l = FakeLane::new(o);
        let mut c: Cache<FakeLane> = Cache { capacity: 4, ..Cache::default() };
        let mut a = voice(1, 7);
        let _ = run(&mut c, &mut l, &a, 30);
        let rows = saved_rows(a.len(), 30, o);
        assert_eq!(rows, 28);
        let mut other = a;
        other[rows + 1][0] = 99;
        assert!(c.find(&other, rows).is_some());
        a[0][0] = 99;
        assert!(c.find(&a, rows).is_none());
        a[0][0] = voice(1, 7)[0][0];
        for row in 0..rows + 1 {
            for col in 0..11 {
                other = a;
                other[row][col] += 1;
                assert!(c.find(&other, rows).is_none());
            }
        }
        assert!(c.find(&a, rows - 4).is_none());
        assert!(c.find(&a, 0).is_none());
    }

    /// Upstream: `drama_reference.zig` "the least recently used entry goes first, and the default 0 entries keep none".
    #[test]
    fn the_least_recently_used_entry_goes_first_and_the_default_0_entries_keep_none() {
        let o = Options { max_rows: 4, attn_chunk: 4, ..Options::default() };
        let mut l = FakeLane::new(o);
        let mut c: Cache<FakeLane> = Cache { capacity: 2, ..Cache::default() };
        let a = voice(1, 7);
        let b = voice(2, 7);
        let v = voice(3, 7);
        for frames in [&a, &b, &a, &v] {
            let _ = run(&mut c, &mut l, frames, 30);
        }
        assert_eq!(c.entries_len(), 2);
        assert!(c.find(&a, 28).is_some());
        assert!(c.find(&v, 28).is_some());
        assert!(c.find(&b, 28).is_none());
        c.store(&mut l, &a, 28);
        assert_eq!(c.entries_len(), 2);
        let mut off: Cache<FakeLane> = Cache { capacity: DEFAULT_ENTRIES as usize, ..Cache::default() };
        let _ = run(&mut off, &mut l, &a, 30);
        let _ = run(&mut off, &mut l, &a, 0);
        assert_eq!(off.entries_len(), 0);
    }

    /// Upstream: `drama_reference.zig` "failed saves keep no entry, a failed restore drops it, and requests still finish".
    #[test]
    fn failed_saves_keep_no_entry_a_failed_restore_drops_it_and_requests_still_finish() {
        let o = Options { max_rows: 4, attn_chunk: 4, ..Options::default() };
        let mut l = FakeLane::new(o);
        let a = voice(1, 7);
        let mut plain: Cache<FakeLane> = Cache::default();
        let want = run(&mut plain, &mut l, &a, 30);
        let mut c: Cache<FakeLane> = Cache { capacity: 2, ..Cache::default() };
        for fault in 0..3 {
            l.fail_alloc = fault == 0;
            l.fail_save = fault == 1;
            l.fail_key = fault == 2;
            assert_eq!(want, run(&mut c, &mut l, &a, 30));
            assert_eq!(c.entries_len(), 0);
        }
        l.fail_alloc = false;
        l.fail_save = false;
        l.fail_key = false;
        assert_eq!(want, run(&mut c, &mut l, &a, 30));
        l.fail_load = true;
        assert_eq!(want, run(&mut c, &mut l, &a, 30));
        assert_eq!(l.cuts.len(), 10); // prefilled whole, from row 0
        assert_eq!(l.cuts[0], 0);
        assert_eq!(c.entries_len(), 1); // that whole pass saved again
    }
}
