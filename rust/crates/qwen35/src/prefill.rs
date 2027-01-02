//! Prompt reuse and capture hooks around the unchanged Qwen3.5 forward: a pass
//! whole, or a chunk a call.
//!
//! Port of `zig/src/families/qwen3_5/prefill.zig` (66 lines): `run` (`:7`),
//! `open` (`:13`), `step` (`:32`) and `chunkEnd` (`:55`).
//!
//! Labelled adaptations: upstream casts `stream.reuse.saved` to `*snapshot.Snap`
//! and restores into the device `state.Cache`; the host port keeps those seams
//! as the [`Saved`] and [`RestoreCache`] traits over an owned [`HostStream`],
//! so no raw pointers are dereferenced. `HostStream` carries the prompt-side
//! fields `prefill.zig` reads and writes on `lanes.Stream` (`prompt`, `chunks`,
//! `reuse.marks`, `cached`, `reuse_error`, `reuse_failed`, `fill_at`, cancel,
//! yield and the reuse hook) plus the `prefill_widths` observation list that
//! the Rust lane `Stream` does not expose on this branch; completed widths go
//! through `lanes::prefill_widths::completed` as upstream does (`:46`). The
//! Metal forward (`advance`) and `snapshot::restore` stay callbacks, so no
//! device buffers are touched.

use tensorfold_lanes::prefill_widths::{self, PrefillStream};

/// Why `step` or `run` refused (upstream's inferred error set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// `stream.isCancelled()` before a chunk (`prefill.zig:35`).
    Cancelled,
    /// `stream.yields()` before a chunk (`prefill.zig:40`).
    Yielded,
    /// The forward callback refused.
    Advance(crate::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Cancelled => f.write_str("Cancelled"),
            Error::Yielded => f.write_str("Yielded"),
            Error::Advance(e) => write!(f, "Advance({e})"),
        }
    }
}

impl std::error::Error for Error {}

/// Why `open` resumed no kept state (upstream `stream.reuse_error`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReuseError {
    /// The saved position lies past the prompt (`prefill.zig:23`).
    QwenSnapshotPosition,
    /// The cache's restore refused (`prefill.zig:22`).
    Restore(crate::Error),
}

impl std::fmt::Display for ReuseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReuseError::QwenSnapshotPosition => f.write_str("QwenSnapshotPosition"),
            ReuseError::Restore(e) => write!(f, "Restore({e})"),
        }
    }
}

impl std::error::Error for ReuseError {}

/// A kept prompt state `open` restores (upstream `snapshot.Snap`; only `at` is
/// read by `prefill.zig:19`).
pub trait Saved {
    fn at(&self) -> usize;
}

/// The host-visible position of a kept state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSnap {
    pub at: usize,
}

impl Saved for HostSnap {
    fn at(&self) -> usize {
        self.at
    }
}

/// Restoring a saved state into a cache (upstream `snapshot.restore`,
/// `prefill.zig:20`).
pub trait RestoreCache<S> {
    /// # Errors
    /// The family error that refused the restore.
    fn restore(&mut self, saved: &S) -> Result<(), crate::Error>;
}

/// One chunk's forward (upstream `advance`, `prefill.zig:45`).
pub trait Advance<C> {
    /// # Errors
    /// The forward's refusal.
    fn advance(&mut self, cache: &mut C, ids: &[u32]) -> Result<(), crate::Error>;
}

/// The prompt-side fields `prefill.zig` reads and writes on `lanes.Stream`,
/// owned on the host.
pub struct HostStream<'a, S = HostSnap> {
    pub prompt: Vec<u32>,
    pub chunks: Vec<u32>,
    pub marks: Vec<u32>,
    pub saved: Option<S>,
    pub cached: usize,
    pub reuse_error: Option<ReuseError>,
    pub reuse_failed: bool,
    pub fill_at: usize,
    pub cancelled: bool,
    pub yielding: bool,
    pub hook: Option<Box<dyn FnMut(u32) + 'a>>,
    pub prefill_widths: Vec<u32>,
    pub prefill_widths_failed: bool,
}

impl<'a, S> Default for HostStream<'a, S> {
    fn default() -> HostStream<'a, S> {
        HostStream {
            prompt: Vec::new(),
            chunks: Vec::new(),
            marks: Vec::new(),
            saved: None,
            cached: 0,
            reuse_error: None,
            reuse_failed: false,
            fill_at: 0,
            cancelled: false,
            yielding: false,
            hook: None,
            prefill_widths: Vec::new(),
            prefill_widths_failed: false,
        }
    }
}

impl<'a, S> HostStream<'a, S> {
    #[must_use]
    pub fn new(prompt: Vec<u32>) -> HostStream<'a, S> {
        HostStream {
            prompt,
            ..HostStream::default()
        }
    }

    /// Upstream `lanes.Stream.keepInterruptedPrefill` (`stream.zig:397`): keep
    /// only a newly completed partial prefix.
    fn keep_interrupted(&mut self, at: usize) {
        if at <= self.cached || at >= self.prompt.len() {
            return;
        }
        if let Some(hook) = self.hook.as_mut() {
            hook(at as u32);
        }
    }
}

impl<S> PrefillStream for HostStream<'_, S> {
    fn prefill_widths(&mut self) -> &mut Vec<u32> {
        &mut self.prefill_widths
    }

    fn prefill_widths_failed(&self) -> bool {
        self.prefill_widths_failed
    }

    fn set_prefill_widths_failed(&mut self, failed: bool) {
        self.prefill_widths_failed = failed;
    }
}

/// A whole pass, a chunk a call, from `open` through the last `step`.
///
/// Upstream: `prefill.zig:7  pub fn run`.
///
/// # Errors
/// [`Error::Cancelled`], [`Error::Yielded`] or the advance callback's refusal.
pub fn run<S: Saved, C: RestoreCache<S>, A: Advance<C>>(
    cache: &mut C,
    stream: &mut HostStream<'_, S>,
    chunk: usize,
    advance: &mut A,
) -> Result<(), Error> {
    let mut at = open(cache, stream);
    while !step(cache, stream, &mut at, chunk, advance)? {}
    Ok(())
}

/// The pass's first row: a kept state of the prompt's prefix restored into
/// `cache`, or 0.
///
/// Upstream: `prefill.zig:13  pub fn open`.
#[must_use]
pub fn open<S: Saved, C: RestoreCache<S>>(cache: &mut C, stream: &mut HostStream<'_, S>) -> usize {
    let len = stream.prompt.len();
    let mut at = 0usize;
    stream.cached = 0;
    // Take the kept state out while restoring so `cache` and the stream's
    // recorded error stay disjoint safe borrows; it goes straight back.
    let saved = stream.saved.take();
    if let Some(saved) = saved.as_ref() {
        if saved.at() <= len {
            match cache.restore(saved) {
                Ok(()) => at = saved.at(),
                Err(err) => stream.reuse_error = Some(ReuseError::Restore(err)),
            }
        } else {
            stream.reuse_error = Some(ReuseError::QwenSnapshotPosition);
        }
        stream.cached = at;
        stream.reuse_failed = at == 0;
    }
    stream.saved = saved;
    stream.fill_at = at;
    at
}

/// One chunk from `at` through `advance`, at the whole pass's cut; true once
/// the prompt is in (at once if it is).
///
/// Upstream: `prefill.zig:32  pub fn step`.
///
/// # Errors
/// [`Error::Cancelled`], [`Error::Yielded`] or the advance callback's refusal.
pub fn step<S, C, A: Advance<C>>(
    cache: &mut C,
    stream: &mut HostStream<'_, S>,
    at: &mut usize,
    chunk: usize,
    advance: &mut A,
) -> Result<bool, Error> {
    let len = stream.prompt.len();
    if *at >= len {
        return Ok(true);
    }
    if stream.cancelled {
        stream.keep_interrupted(*at);
        return Err(Error::Cancelled);
    }
    // A background pass steps aside when real work waits: the kept prefix is
    // what the next pass resumes.
    if stream.yielding {
        stream.keep_interrupted(*at);
        return Err(Error::Yielded);
    }
    let end = chunk_end(len, *at, chunk, &stream.chunks, &stream.marks);
    let start = *at;
    advance
        .advance(cache, &stream.prompt[start..end])
        .map_err(Error::Advance)?;
    prefill_widths::completed(stream, end - start);
    *at = end;
    stream.fill_at = end;
    let marked = u32::try_from(end).is_ok_and(|row| stream.marks.contains(&row));
    if marked {
        if let Some(hook) = stream.hook.as_mut() {
            hook(end as u32);
        }
    }
    Ok(end == len)
}

/// A chunk from `at`: `chunk` rows at most, cut at the next planned chunk
/// start and the next kept mark.
///
/// Upstream: `prefill.zig:55  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(len: usize, at: usize, chunk: usize, chunks: &[u32], marks: &[u32]) -> usize {
    let mut end = len.min(at.saturating_add(chunk));
    for &boundary in chunks {
        let boundary = boundary as usize;
        if boundary > at {
            end = end.min(boundary);
            break;
        }
    }
    // the whole loop carried `mark`; it skipped only marks at or before `at`,
    // so a fresh scan stops there too
    let mut mark: usize = 0;
    while mark < marks.len() && marks[mark] as usize <= at {
        mark += 1;
    }
    if mark < marks.len() {
        end = end.min(marks[mark] as usize);
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct FakeCache {
        restored: Vec<usize>,
        refuse: bool,
    }

    impl FakeCache {
        fn new(refuse: bool) -> FakeCache {
            FakeCache {
                restored: Vec::new(),
                refuse,
            }
        }
    }

    impl RestoreCache<HostSnap> for FakeCache {
        fn restore(&mut self, saved: &HostSnap) -> Result<(), crate::Error> {
            self.restored.push(saved.at);
            if self.refuse {
                Err(crate::Error::InvalidQwenPrompt)
            } else {
                Ok(())
            }
        }
    }

    struct Recorder {
        chunks: Vec<(usize, Vec<u32>)>,
        fail: bool,
        at: usize,
    }

    impl Advance<FakeCache> for Recorder {
        fn advance(&mut self, _cache: &mut FakeCache, ids: &[u32]) -> Result<(), crate::Error> {
            if self.fail {
                return Err(crate::Error::GpuFailed);
            }
            self.chunks.push((self.at, ids.to_vec()));
            self.at += ids.len();
            Ok(())
        }
    }

    fn prompt(len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| i % 97 + 3).collect()
    }

    /// Port-added: the chunk cuts honour the row cap, the next planned chunk
    /// start and the next kept mark (`prefill.zig:55`).
    #[test]
    fn chunk_cuts_hit_the_cap_next_start_and_next_mark() {
        let chunks = [3u32, 20];
        let marks = [11u32];
        assert_eq!(chunk_end(29, 0, 8, &chunks, &marks), 3);
        assert_eq!(chunk_end(29, 3, 8, &chunks, &marks), 11);
        assert_eq!(chunk_end(29, 11, 8, &chunks, &marks), 19);
        assert_eq!(chunk_end(29, 19, 8, &chunks, &marks), 20);
        assert_eq!(chunk_end(29, 20, 8, &chunks, &marks), 28);
        assert_eq!(chunk_end(29, 28, 8, &chunks, &marks), 29);
        // the row cap wins when it comes before the mark or planned start
        assert_eq!(chunk_end(100, 0, 10, &chunks, &[25]), 3);
        assert_eq!(chunk_end(100, 3, 5, &chunks, &[25]), 8);
        assert_eq!(chunk_end(100, 3, 8, &chunks, &[25]), 11);
        // marks at or before `at` are skipped; empty lists cap at len
        assert_eq!(chunk_end(100, 11, 50, &[], &[11, 25]), 25);
        assert_eq!(chunk_end(100, 25, 50, &[], &[25]), 75);
        assert_eq!(chunk_end(40, 30, 50, &[], &[]), 40);
    }

    /// Port-added: `open` restores a kept prefix, records the restore refusal
    /// or a saved position past the prompt, and clears the cached/fill rows on
    /// a miss (`prefill.zig:13`).
    #[test]
    fn open_restores_or_records_why_it_resumed_from_zero() {
        let mut cache = FakeCache::new(false);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(10));
        assert_eq!(open(&mut cache, &mut stream), 0);
        assert!(cache.restored.is_empty());
        assert_eq!(stream.cached, 0);
        assert!(!stream.reuse_failed);
        assert_eq!(stream.reuse_error, None);
        assert_eq!(stream.fill_at, 0);

        let mut cache = FakeCache::new(false);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(10));
        stream.saved = Some(HostSnap { at: 4 });
        assert_eq!(open(&mut cache, &mut stream), 4);
        assert_eq!(cache.restored, [4]);
        assert_eq!(stream.cached, 4);
        assert!(!stream.reuse_failed);
        assert_eq!(stream.reuse_error, None);
        assert_eq!(stream.fill_at, 4);
        assert_eq!(stream.saved.map(|s| s.at), Some(4));

        // a zero-position kept state is restored yet reported as failed
        let mut cache = FakeCache::new(false);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(10));
        stream.saved = Some(HostSnap { at: 0 });
        assert_eq!(open(&mut cache, &mut stream), 0);
        assert_eq!(cache.restored, [0]);
        assert!(stream.reuse_failed);

        let mut cache = FakeCache::new(true);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(10));
        stream.saved = Some(HostSnap { at: 4 });
        assert_eq!(open(&mut cache, &mut stream), 0);
        assert_eq!(cache.restored, [4]);
        assert_eq!(
            stream.reuse_error,
            Some(ReuseError::Restore(crate::Error::InvalidQwenPrompt))
        );
        assert!(stream.reuse_failed);
        assert_eq!(stream.fill_at, 0);

        let mut cache = FakeCache::new(false);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(10));
        stream.saved = Some(HostSnap { at: 11 });
        assert_eq!(open(&mut cache, &mut stream), 0);
        assert!(cache.restored.is_empty());
        assert_eq!(stream.reuse_error, Some(ReuseError::QwenSnapshotPosition));
        assert!(stream.reuse_failed);

        // a saved state at the prompt's end restores exactly to the end
        let mut cache = FakeCache::new(false);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(10));
        stream.saved = Some(HostSnap { at: 10 });
        assert_eq!(open(&mut cache, &mut stream), 10);
        assert!(!stream.reuse_failed);
        assert_eq!(stream.fill_at, 10);
    }

    /// Port-added: `step`/`run` cut the prompt at the whole pass's boundaries,
    /// record widths and `fill_at`, fire the hook on kept marks, and stop at
    /// cancel, yield or forward failure without moving `at` (`prefill.zig:32`,
    /// `:7`).
    #[test]
    fn step_runs_one_chunk_a_call_and_fires_kept_marks() {
        let hook_rows = Rc::new(RefCell::new(Vec::new()));
        let seen = Rc::clone(&hook_rows);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(29));
        stream.chunks = vec![3, 20];
        stream.marks = vec![11];
        stream.hook = Some(Box::new(move |row| seen.borrow_mut().push(row)));
        let mut cache = FakeCache::new(false);
        let mut rec = Recorder {
            chunks: Vec::new(),
            fail: false,
            at: 0,
        };
        let mut at = 0usize;
        let mut dones = Vec::new();
        loop {
            let done = step(&mut cache, &mut stream, &mut at, 8, &mut rec).unwrap();
            dones.push(done);
            if done {
                break;
            }
        }
        let bounds: Vec<(usize, usize)> = rec
            .chunks
            .iter()
            .map(|(start, ids)| (*start, start + ids.len()))
            .collect();
        assert_eq!(
            bounds,
            vec![(0, 3), (3, 11), (11, 19), (19, 20), (20, 28), (28, 29)]
        );
        assert_eq!(rec.chunks[0].1, vec![3, 4, 5]);
        assert_eq!(dones, vec![false, false, false, false, false, true]);
        assert_eq!(stream.prefill_widths, vec![3, 8, 8, 1, 8, 1]);
        assert_eq!(stream.fill_at, 29);
        assert_eq!(*hook_rows.borrow(), vec![11]);
        // once in, step answers true at once and runs nothing
        let before = rec.chunks.len();
        assert!(step(&mut cache, &mut stream, &mut at, 8, &mut rec).unwrap());
        assert_eq!(rec.chunks.len(), before);
        assert_eq!(at, 29);
    }

    /// Port-added: a resumed pass starts at the restored row and runs only the
    /// remaining chunks; cancelled/yielded passes keep the completed prefix and
    /// a failed forward leaves the position untouched.
    #[test]
    fn resumed_cancelled_yielded_and_failed_steps() {
        let hook_rows = Rc::new(RefCell::new(Vec::new()));
        let seen = Rc::clone(&hook_rows);
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(29));
        stream.chunks = vec![3, 20];
        stream.marks = vec![11];
        stream.saved = Some(HostSnap { at: 11 });
        stream.hook = Some(Box::new(move |row| seen.borrow_mut().push(row)));
        let mut cache = FakeCache::new(false);
        let mut rec = Recorder {
            chunks: Vec::new(),
            fail: false,
            at: 11,
        };
        run(&mut cache, &mut stream, 8, &mut rec).unwrap();
        let bounds: Vec<(usize, usize)> = rec
            .chunks
            .iter()
            .map(|(start, ids)| (*start, start + ids.len()))
            .collect();
        assert_eq!(bounds, vec![(11, 19), (19, 20), (20, 28), (28, 29)]);
        assert_eq!(stream.cached, 11);
        assert_eq!(stream.prefill_widths, vec![8, 1, 8, 1]);
        // the hook fires only on a step's end, not on the restored position
        assert!(hook_rows.borrow().is_empty());

        // cancelled at 11 with cached 0: keeps 11; a second cancel at the same
        // position does not hook again once cached reaches it
        hook_rows.borrow_mut().clear();
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(29));
        stream.cancelled = true;
        let seen = Rc::clone(&hook_rows);
        stream.hook = Some(Box::new(move |row| seen.borrow_mut().push(row)));
        let mut cache = FakeCache::new(false);
        let mut rec = Recorder {
            chunks: Vec::new(),
            fail: false,
            at: 0,
        };
        let mut at = 11usize;
        assert_eq!(
            step(&mut cache, &mut stream, &mut at, 8, &mut rec),
            Err(Error::Cancelled)
        );
        assert_eq!(*hook_rows.borrow(), vec![11]);
        assert_eq!(at, 11);
        assert!(rec.chunks.is_empty());
        stream.cached = 11;
        assert_eq!(
            step(&mut cache, &mut stream, &mut at, 8, &mut rec),
            Err(Error::Cancelled)
        );
        assert_eq!(*hook_rows.borrow(), vec![11]);

        // yielded: kept prefix, Yielded refusal, nothing advanced
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(29));
        stream.yielding = true;
        let seen = Rc::clone(&hook_rows);
        stream.hook = Some(Box::new(move |row| seen.borrow_mut().push(row)));
        let mut at = 7usize;
        assert_eq!(
            step(&mut cache, &mut stream, &mut at, 8, &mut rec),
            Err(Error::Yielded)
        );
        assert_eq!(at, 7);
        assert_eq!(*hook_rows.borrow(), vec![11, 7]);

        // a forward failure moves nothing and records no width
        let mut stream: HostStream<'_, HostSnap> = HostStream::new(prompt(29));
        let mut rec = Recorder {
            chunks: Vec::new(),
            fail: true,
            at: 0,
        };
        let mut at = 0usize;
        assert_eq!(
            step(&mut cache, &mut stream, &mut at, 8, &mut rec),
            Err(Error::Advance(crate::Error::GpuFailed))
        );
        assert_eq!(at, 0);
        assert_eq!(stream.fill_at, 0);
        assert!(stream.prefill_widths.is_empty());

        // a failed widths observation records nothing (lanes prefill_widths)
        stream.prefill_widths_failed = true;
        rec.fail = false;
        assert!(!step(&mut cache, &mut stream, &mut at, 8, &mut rec).unwrap());
        assert!(stream.prefill_widths.is_empty());
        assert_eq!(stream.fill_at, 8);
    }

    /// Mirrors `zig/src/qwen35_cache_test.zig:334` "Qwen retained: completed
    /// widths record actual chunks and one pass". Labelled adaptation: the
    /// device `state.Cache` and sentinel Metal forward become a host
    /// `FakeCache` and chunk-counting `Advance` callback (the cache's committed
    /// bytes are not touched).
    #[test]
    fn completed_widths_record_actual_chunks_and_one_pass() {
        for chunked in [false, true] {
            let mut stream: HostStream<'_, HostSnap> = HostStream::new(vec![7u32; 23]);
            stream.chunks = if chunked { vec![5, 18] } else { Vec::new() };
            let mut cache = FakeCache::new(false);
            let mut rec = Recorder {
                chunks: Vec::new(),
                fail: false,
                at: 0,
            };
            run(&mut cache, &mut stream, 128, &mut rec).unwrap();
            let want: &[u32] = if chunked { &[5, 13, 5] } else { &[23] };
            assert_eq!(stream.prefill_widths, want);
            assert_eq!(rec.at, 23);
        }
    }
}
