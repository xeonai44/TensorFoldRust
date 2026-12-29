//! Bounded expert slabs. The owner drains GPU consumers before demand and
//! joins reads before release.
//!
//! Port of `zig/src/core/fsr/arena.zig` (251 lines): the demand path (the slabs
//! and their checks, the cache-backed demand union with its aborted or
//! published reads), the forecast half (a read-ahead worker over the same
//! slabs, its settlement on join), the adaptive `forecast_limit`
//! (arena.zig:29, 112-116) and the conditional join (arena.zig:199-200) that
//! lets demand read beside a forecast it does not need. Labelled safe-Rust
//! adaptations: the source is an `Arc` shared with the worker through `&self`
//! reader methods (replacing Zig's `*Reader` pointer), and the worker reads
//! into owned component buffers that the owner copies into the slab slots on
//! settlement (replacing the worker's direct raw writes into the slabs).

use crate::fsr_cache::{Cache, CacheError, Map, Ticket};
use crate::fsr_read_ahead::{ReadAhead, WorkerJob};
use crate::fsr_reader::{self as reader, Span};
use std::sync::Arc;

/// The stored components of the full expert.
pub const COMPONENTS: usize = 9;
/// The engine threads' stack: glibc refuses a smaller one when the binary's
/// static TLS needs more (EINVAL).
pub const WORKER_STACK_BYTES: usize = 16 << 20;

/// One expert's spans.
pub type Expert<const C: usize> = [Span; C];

/// One read: its ticket and, when it failed, the failure (upstream
/// arena.zig:25 Job). The arena's batch failures are kept on the call path,
/// so the field remains for the plan/size contract.
pub struct Job<E = reader::ReadError> {
    pub ticket: Ticket,
    pub failure: Option<ArenaError<E>>,
}

impl<E> Default for Job<E> {
    fn default() -> Self {
        Job {
            ticket: Ticket::default(),
            failure: None,
        }
    }
}

/// The arena's refusals (the source's own set, the cache's, and the arena's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError<E = reader::ReadError> {
    NoExperts,
    InvalidSlab,
    NoFile,
    InvalidExpert,
    ExpertNotReady,
    InvalidPoolShape,
    /// The file source's own error, including converted reader refusals
    /// (upstream's inferred error set).
    Source(E),
    Cache(CacheError),
}

impl<E: std::fmt::Display> std::fmt::Display for ArenaError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArenaError::Source(e) => write!(f, "{e}"),
            ArenaError::Cache(e) => write!(f, "{e}"),
            other => f.write_str(match other {
                ArenaError::NoExperts => "NoExperts",
                ArenaError::InvalidSlab => "InvalidSlab",
                ArenaError::NoFile => "NoFile",
                ArenaError::InvalidExpert => "InvalidExpert",
                ArenaError::ExpertNotReady => "ExpertNotReady",
                ArenaError::InvalidPoolShape => "InvalidPoolShape",
                _ => unreachable!(),
            }),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for ArenaError<E> {}

impl<E> From<CacheError> for ArenaError<E> {
    fn from(e: CacheError) -> Self {
        ArenaError::Cache(e)
    }
}

/// The bounded expert slabs over a source and a cache (upstream
/// arena.zig:14 ArenaOf).
pub struct Arena<'a, R: reader::FsrReader + Sync, const C: usize> {
    pub source: Arc<R>,
    pub experts: &'a [Expert<C>],
    pub strides: [usize; C],
    pub slabs: [&'a mut [u8]; C],
    pub clock: Cache<'a>,
    pub jobs: Vec<Job<R::Error>>,
    pub job_count: usize,
    pub file_sizes: Vec<u64>,
    pub io: reader::Stats,
    pub demand_misses: u64,
    pub demand_keys: u64,
    pub unique_demand_keys: u64,
    /// A forecast's reads, which its worker takes in turn (upstream
    /// arena.zig:28).
    pub ahead: Vec<Job<R::Error>>,
    pub ahead_count: usize,
    /// Of them, what the worker had when demand stopped it (arena.zig:32).
    pub ahead_taken: usize,
    /// Of them, what the owner has published or given back (arena.zig:33).
    pub ahead_settled: usize,
    /// Adaptive readers cap reservations for the next forecast
    /// (arena.zig:29).
    pub forecast_limit: Option<usize>,
    /// True when no forecast worker is active or after stopAhead
    /// (arena.zig:34).
    pub stopped: bool,
    /// The worker's own file sizes, as it can read beside demand
    /// (arena.zig:38).
    pub ahead_sizes: Vec<u64>,
    pub ahead_io: reader::Stats,
    pub forecast_misses: u64,
    pub cancelled_forecasts: u64,
    pub worker_joins: u64,
    pub read_ahead: Option<ReadAhead<R, C>>,
}

impl<'a, R: reader::FsrReader + Sync, const C: usize> Arena<'a, R, C> {
    /// The arena over the caller's slabs (upstream arena.zig:49 init).
    pub fn init(
        source: R,
        experts: &'a [Expert<C>],
        strides: [usize; C],
        slabs: [&'a mut [u8]; C],
    ) -> Result<Arena<'a, R, C>, ArenaError<R::Error>> {
        let capacity = slabs[0].len() / strides[0].max(1);
        let clock = Cache::new(experts.len(), capacity)?;
        Arena::with_clock(Arc::new(source), experts, strides, slabs, clock)
    }

    /// The arena over a borrowed GPU map (upstream arena.zig:53
    /// initMapped).
    pub fn init_mapped(
        source: R,
        experts: &'a [Expert<C>],
        strides: [usize; C],
        slabs: [&'a mut [u8]; C],
        map: &'a mut [i32],
    ) -> Result<Arena<'a, R, C>, ArenaError<R::Error>> {
        if map.len() != experts.len() {
            return Err(ArenaError::InvalidPoolShape);
        }
        let capacity = slabs[0].len() / strides[0].max(1);
        let clock = Cache::init_map(Map::Borrowed(map), capacity)?;
        Arena::with_clock(Arc::new(source), experts, strides, slabs, clock)
    }

    fn with_clock(
        source: Arc<R>,
        experts: &'a [Expert<C>],
        strides: [usize; C],
        slabs: [&'a mut [u8]; C],
        clock: Cache<'a>,
    ) -> Result<Arena<'a, R, C>, ArenaError<R::Error>> {
        if experts.is_empty() {
            return Err(ArenaError::NoExperts);
        }
        if strides[0] == 0 || slabs[0].len() % strides[0] != 0 {
            return Err(ArenaError::InvalidSlab);
        }
        let capacity = slabs[0].len() / strides[0];
        for (stride, slab) in strides.iter().zip(slabs.iter()) {
            if *stride == 0 || slab.len() != capacity * stride {
                return Err(ArenaError::InvalidSlab);
            }
        }
        let bound = experts.len().saturating_mul(C);
        let mut files: usize = 0;
        for expert in experts {
            for (span, stride) in expert.iter().zip(strides.iter()) {
                if span.length > *stride {
                    return Err(ArenaError::InvalidSlab);
                }
                if span.file >= bound {
                    return Err(ArenaError::NoFile);
                }
                files = files.max(span.file + 1);
            }
        }
        let mut sizes = vec![reader::UNCHECKED; files];
        // The worker's own sizes (arena.zig:69, filled on first read as the
        // owner's are); the reader treats UNCHECKED as "size it".
        let ahead_sizes = vec![reader::UNCHECKED; files];
        for expert in experts {
            for span in expert {
                if sizes[span.file] == reader::UNCHECKED {
                    sizes[span.file] = source
                        .file_size(span.file)
                        .map_err(ArenaError::Source)?;
                }
                reader::validate(*span, sizes[span.file], span.length)
                    .map_err(|e| ArenaError::Source(R::Error::from(e)))?;
            }
        }
        Ok(Arena {
            source,
            experts,
            strides,
            slabs,
            clock,
            jobs: (0..capacity).map(|_| Job::default()).collect(),
            job_count: 0,
            file_sizes: sizes,
            io: reader::Stats::default(),
            demand_misses: 0,
            demand_keys: 0,
            unique_demand_keys: 0,
            ahead: (0..capacity).map(|_| Job::default()).collect(),
            ahead_count: 0,
            ahead_taken: 0,
            ahead_settled: 0,
            forecast_limit: None,
            stopped: true,
            ahead_sizes,
            ahead_io: reader::Stats::default(),
            forecast_misses: 0,
            cancelled_forecasts: 0,
            worker_joins: 0,
            read_ahead: None,
        })
    }

    /// Join any read and release the cache's leases (upstream arena.zig:85
    /// deinit).
    pub fn deinit(mut self) {
        let _ = self.join();
        self.clock.release();
    }

    /// Stops any forecast and settles what it finished; in-progress work is
    /// waited for (upstream arena.zig:107 stopAhead and arena.zig:124
    /// settleAhead without the join half).
    fn stop_ahead(&mut self) -> Result<(), ArenaError<R::Error>> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
        let completed = self
            .read_ahead
            .as_ref()
            .map_or(self.ahead_settled, |w| w.finished());
        if let Some(limit) = self.forecast_limit {
            if completed < self.ahead_count {
                self.forecast_limit = Some(completed + 1);
            } else if completed == limit {
                self.forecast_limit = Some(limit.saturating_add(1));
            }
        }
        let taken = self
            .read_ahead
            .as_ref()
            .map_or(self.ahead_count, |w| w.stop());
        self.ahead_taken = taken.min(self.ahead_count);
        for i in self.ahead_taken..self.ahead_count {
            let ticket = self.ahead[i].ticket;
            self.clock.give_back(ticket)?;
            self.cancelled_forecasts += 1;
        }
        Ok(())
    }

    /// Publication stays on the owner's thread: settle the worker reads that
    /// have finished, copying their buffers into the slab slots, and return
    /// the first failure (upstream arena.zig:124 settleAhead).
    fn settle_ahead(&mut self) -> Result<(), ArenaError<R::Error>> {
        let Some(worker) = self.read_ahead.as_ref() else {
            return Ok(());
        };
        let finished = worker.finished();
        if finished <= self.ahead_settled {
            return Ok(());
        }
        let mut failure: Option<ArenaError<R::Error>> = None;
        while self.ahead_settled < finished {
            let Some(message) = self.read_ahead.as_ref().and_then(|w| w.recv()) else {
                break;
            };
            debug_assert_eq!(message.index, self.ahead_settled);
            let index = message.index.min(self.ahead.len().saturating_sub(1));
            self.ahead_io.calls += message.stats.calls;
            self.ahead_io.bytes += message.stats.bytes;
            self.ahead_io.logical_bytes += message.stats.logical_bytes;
            self.ahead_io.size_checks += message.stats.size_checks;
            let ticket = self.ahead[index].ticket;
            match message.result {
                Ok(buffers) => {
                    // Copy the finished components into their slab slot before
                    // publishing the address-map entry (arena.zig:133).
                    for (part, buffer) in buffers.iter().enumerate() {
                        let start = ticket.slot * self.strides[part];
                        let len = buffer.len();
                        self.slabs[part][start..start + len].copy_from_slice(buffer);
                    }
                    self.ahead[index].failure = None;
                    if let Err(err) = self.clock.publish(ticket) {
                        failure.get_or_insert(ArenaError::Cache(err));
                    }
                }
                Err(err) => {
                    let arena_err = ArenaError::Source(err);
                    if let Err(abort_err) = self.clock.abort(ticket) {
                        failure.get_or_insert(ArenaError::Cache(abort_err));
                    }
                    failure.get_or_insert(arena_err);
                }
            }
            self.ahead_settled = message.index + 1;
        }
        match failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Join the read under way; every reservation is settled on return
    /// (upstream arena.zig:149-163 join, the worker half of
    /// arena.zig:107-122 stopAhead, and arena.zig:124-136 settleAhead).
    pub fn join(&mut self) -> Result<(), ArenaError<R::Error>> {
        self.stop_ahead()?;
        let mut failure = None;
        if let Some(worker) = self.read_ahead.as_mut() {
            worker.join_thread();
        }
        if self.read_ahead.is_some() {
            failure = self.settle_ahead().err();
        }
        if self.read_ahead.take().is_some() {
            self.worker_joins += 1;
            self.io.calls += self.ahead_io.calls;
            self.io.bytes += self.ahead_io.bytes;
            self.io.logical_bytes += self.ahead_io.logical_bytes;
            self.io.size_checks += self.ahead_io.size_checks;
            self.ahead_io = reader::Stats::default();
        }
        match failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Read the queued demand jobs (upstream arena.zig:165 execute).
    fn execute(&mut self) -> Result<(), ArenaError<R::Error>> {
        // the reader queue speaks its own ticket; the arena's carries the
        // cache's generation too
        let jobs: Vec<reader::Job> = self.jobs[..self.job_count]
            .iter()
            .map(|j| reader::Job {
                ticket: reader::Ticket {
                    key: j.ticket.key,
                    slot: j.ticket.slot,
                },
            })
            .collect();
        let experts = self.experts;
        let strides = self.strides;
        reader::batch_of(
            &*self.source,
            &jobs,
            experts,
            strides,
            &mut self.slabs,
            &mut self.file_sizes,
            &mut self.io,
        )
        .map_err(ArenaError::Source)
    }

    /// Publish the demand reads, or abort them all on a failure
    /// (upstream arena.zig:171 finishDemand).
    fn finish_demand(&mut self, failure: Option<ArenaError<R::Error>>) -> Result<(), ArenaError<R::Error>> {
        let mut first = failure;
        for i in 0..self.job_count {
            let ticket = self.jobs[i].ticket;
            if first.is_some() {
                if let Err(err) = self.clock.abort(ticket) {
                    first.get_or_insert(ArenaError::Cache(err));
                }
            } else if let Err(err) = self.clock.publish(ticket) {
                first.get_or_insert(ArenaError::Cache(err));
            }
        }
        self.job_count = 0;
        match first {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Reserve a read for a protected expert (upstream arena.zig:183
    /// reserve).
    fn reserve(&mut self, key: usize) -> Result<(), ArenaError<R::Error>> {
        if let Some(ticket) = self.clock.reserve(key, false)? {
            self.jobs[self.job_count] = Job {
                ticket,
                failure: None,
            };
            self.job_count += 1;
        }
        Ok(())
    }

    /// The expert union made resident: the caller drains every command using
    /// the preceding leases first (upstream arena.zig:191 demand). The union
    /// is released on every error after it is protected (arena.zig:204
    /// errdefer), so a failed demand never leaves the cache leased.
    pub fn demand(&mut self, keys: &[usize]) -> Result<(), ArenaError<R::Error>> {
        for key in keys {
            if *key >= self.experts.len() {
                self.join()?;
                return Err(ArenaError::InvalidExpert);
            }
        }
        // A read this union needs is waited for; any other runs on beside
        // demand's own (arena.zig:195-200).
        self.stop_ahead()?;
        self.settle_ahead()?;
        let running = self.ahead_key();
        if running.is_none() || keys.contains(&running.expect("checked")) {
            self.join()?;
        }
        self.clock.release();
        if keys.is_empty() {
            return Err(ArenaError::NoExperts);
        }
        self.clock.protect(keys)?;
        let result = self.read_union(keys.len());
        if result.is_err() {
            self.clock.release();
        }
        result
    }

    /// The protected union's reads and their publication.
    fn read_union(&mut self, keys: usize) -> Result<(), ArenaError<R::Error>> {
        self.demand_keys += keys as u64;
        self.unique_demand_keys += self.clock.current_count as u64;
        self.clock.current[..self.clock.current_count].sort_unstable();
        let union: Vec<usize> = self.clock.current[..self.clock.current_count].to_vec();
        for key in union {
            if let Err(err) = self.reserve(key) {
                for i in 0..self.job_count {
                    let ticket = self.jobs[i].ticket;
                    self.clock.abort(ticket)?;
                }
                self.job_count = 0;
                return Err(err);
            }
        }
        self.demand_misses += self.job_count as u64;
        let failure = self.execute().err();
        self.finish_demand(failure)?;
        for i in 0..self.clock.current_count {
            let key = self.clock.current[i];
            if self.clock.resident(key)?.is_none() {
                return Err(ArenaError::ExpertNotReady);
            }
        }
        Ok(())
    }

    /// The key of the read a stopped worker is still inside (upstream
    /// arena.zig:139-144 aheadKey).
    fn ahead_key(&self) -> Option<usize> {
        let worker = self.read_ahead.as_ref()?;
        if !self.stopped {
            return None;
        }
        let at = worker.finished();
        if at < self.ahead_taken {
            Some(self.ahead[at].ticket.key)
        } else {
            None
        }
    }

    /// Whether a stopped worker is still inside a read (upstream
    /// arena.zig:147 readingAhead).
    pub fn reading_ahead(&self) -> bool {
        self.ahead_key().is_some()
    }

    /// Predict reads for experts the caller will demand soon; capacity
    /// pressure drops predictions, never demand (upstream arena.zig:219-249
    /// forecast). The caller must not touch the arena until [`Arena::join`].
    ///
    /// # Errors
    /// An unknown expert, a cache refusal other than a full pool, or a
    /// worker that cannot start. A failed start gives its reservations back.
    pub fn forecast(&mut self, keys: &[usize]) -> Result<(), ArenaError<R::Error>>
    where
        R: Send + Sync + 'static,
        R::Error: Send,
    {
        for key in keys {
            if *key >= self.experts.len() {
                return Err(ArenaError::InvalidExpert);
            }
        }
        self.stop_ahead()?;
        if self.reading_ahead() {
            // The last forecast's read is still under way: the disk has
            // enough to do (arena.zig:223).
            return Ok(());
        }
        self.join()?;
        let mut count = 0;
        for key in keys {
            match self.clock.reserve(*key, true) {
                Ok(Some(ticket)) => {
                    self.ahead[count] = Job {
                        ticket,
                        failure: None,
                    };
                    count += 1;
                    if self.forecast_limit == Some(count) {
                        break;
                    }
                }
                Ok(None) => {}
                Err(CacheError::NoEvictableSlot) => break,
                Err(err) => return Err(ArenaError::Cache(err)),
            }
        }
        if count == 0 {
            return Ok(());
        }
        self.forecast_misses += count as u64;
        self.ahead_count = count;
        self.ahead_taken = 0;
        self.ahead_settled = 0;
        self.stopped = false;
        let worker_jobs: Vec<WorkerJob<C>> = (0..count)
            .map(|i| {
                let ticket = self.ahead[i].ticket;
                WorkerJob {
                    ticket: reader::Ticket {
                        key: ticket.key,
                        slot: ticket.slot,
                    },
                    spans: self.experts[ticket.key],
                }
            })
            .collect();
        match ReadAhead::start(
            Arc::clone(&self.source),
            worker_jobs,
            self.strides,
            self.file_sizes.len(),
        )
        .map_err(|_| ArenaError::<R::Error>::InvalidSlab)
        {
            Ok(worker) => {
                self.read_ahead = Some(worker);
                Ok(())
            }
            Err(_) => {
                // A worker that cannot start leaves nothing reserved
                // (arena.zig:243-247).
                for i in 0..count {
                    let ticket = self.ahead[i].ticket;
                    self.clock.give_back(ticket)?;
                }
                self.stopped = true;
                self.ahead_count = 0;
                Err(ArenaError::InvalidSlab)
            }
        }
    }
}

impl<R: reader::FsrReader + Sync, const C: usize> Drop for Arena<'_, R, C> {
    /// The worker must never outlive the slabs it points into: a dropped
    /// arena joins it, as [`Arena::deinit`] does (upstream arena.zig:85-87,
    /// where the caller is required to deinit).
    fn drop(&mut self) {
        let _ = self.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc};

    /// A source over fixed bytes.
    struct Memory(Vec<u8>);

    impl reader::FsrReader for Memory {
        type Error = reader::ReadError;
        fn file_size(&self, _file: usize) -> Result<u64, reader::ReadError> {
            Ok(self.0.len() as u64)
        }
        fn read_at(
            &self,
            _file: usize,
            buf: &mut [u8],
            offset: u64,
        ) -> Result<usize, reader::ReadError> {
            let data = &self.0[offset as usize..];
            let n = buf.len().min(data.len());
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        }
    }

    /// The arena test source's refusal set (upstream's inferred error union).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TestError {
        Read(reader::ReadError),
        ReadFailed,
    }

    impl From<reader::ReadError> for TestError {
        fn from(e: reader::ReadError) -> Self {
            TestError::Read(e)
        }
    }

    impl std::fmt::Display for TestError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                TestError::Read(e) => e.fmt(f),
                TestError::ReadFailed => f.write_str("ReadFailed"),
            }
        }
    }

    /// A source that fails at or past `fail_at` (arena_test.zig:2 Fake).
    struct FailAt {
        data: Vec<u8>,
        fail_at: usize,
    }

    impl reader::FsrReader for FailAt {
        type Error = TestError;
        fn file_size(&self, _file: usize) -> Result<u64, TestError> {
            Ok(self.data.len() as u64)
        }
        fn read_at(
            &self,
            _file: usize,
            buf: &mut [u8],
            offset: u64,
        ) -> Result<usize, TestError> {
            if offset as usize >= self.fail_at {
                return Err(TestError::ReadFailed);
            }
            let at = offset as usize;
            let n = buf.len().min(5).min(self.data.len() - at);
            buf[..n].copy_from_slice(&self.data[at..at + n]);
            Ok(n)
        }
    }

    /// A shared gate source: the first read blocks until released, then
    /// copies whole spans and counts bytes (arena_test.zig:77 Gate).
    struct GateState {
        data: Vec<u8>,
        enabled: AtomicBool,
        entered: AtomicBool,
        release: AtomicBool,
        bytes: AtomicUsize,
    }

    #[derive(Clone)]
    struct Gate {
        state: Arc<GateState>,
    }

    impl Gate {
        fn new() -> Gate {
            Gate {
                state: Arc::new(GateState {
                    data: vec![7u8; 6 * 36],
                    enabled: AtomicBool::new(false),
                    entered: AtomicBool::new(false),
                    release: AtomicBool::new(false),
                    bytes: AtomicUsize::new(0),
                }),
            }
        }
    }

    impl reader::FsrReader for Gate {
        type Error = TestError;
        fn file_size(&self, _file: usize) -> Result<u64, TestError> {
            Ok(self.state.data.len() as u64)
        }
        fn read_at(
            &self,
            _file: usize,
            dst: &mut [u8],
            offset: u64,
        ) -> Result<usize, TestError> {
            if self.state.enabled.load(Ordering::Acquire)
                && !self.state.entered.swap(true, Ordering::AcqRel)
            {
                while !self.state.release.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
            let at = offset as usize;
            dst.copy_from_slice(&self.state.data[at..at + dst.len()]);
            self.state.bytes.fetch_add(dst.len(), Ordering::Relaxed);
            Ok(dst.len())
        }
    }

    /// Six experts of nine components, 4 bytes each, 36 bytes per expert
    /// (arena_test.zig:17 experts).
    fn experts() -> [[Span; 9]; 6] {
        let mut out = [[Span::default(); 9]; 6];
        for (e, expert) in out.iter_mut().enumerate() {
            for (j, span) in expert.iter_mut().enumerate() {
                *span = Span {
                    file: 0,
                    offset: (e * 36 + j * 4) as u64,
                    length: 4,
                };
            }
        }
        out
    }

    fn slabs<const N: usize, const S: usize>(memory: &mut [[u8; S]; N]) -> [&mut [u8]; N] {
        let views: Vec<&mut [u8]> = memory.iter_mut().map(|m| m.as_mut_slice()).collect();
        views.try_into().expect("one slab per component")
    }

    /// Mirrors arena_test.zig:26 "FSR arena forecasts behind demand and
    /// publishes the original nine components".
    #[test]
    fn fsr_arena_forecasts_behind_demand_and_publishes_the_original_nine_components() {
        let data: Vec<u8> = (0..6 * 36).map(|i| i as u8).collect();
        let ex = experts();
        let mut memory = [[0u8; 12]; 9];
        let slabs = slabs(&mut memory);
        let mut s = Arena::init(Memory(data.clone()), &ex, [4; 9], slabs).unwrap();
        assert_eq!(s.forecast(&[1, 6]), Err(ArenaError::InvalidExpert));
        assert_eq!(s.job_count, 0);
        assert_eq!(s.demand(&[]), Err(ArenaError::NoExperts));
        s.demand(&[0, 0]).unwrap();
        let fixed = s.clock.map.as_slice()[0];
        s.forecast(&[1, 2]).unwrap();
        s.join().unwrap();
        assert_eq!(fixed, s.clock.map.as_slice()[0]);
        s.demand(&[1, 2, 1]).unwrap();
        for e in [1usize, 2] {
            let at = s.clock.map.as_slice()[e] as usize;
            for j in 0..9 {
                assert_eq!(
                    &s.slabs[j][at * 4..][..4],
                    &data[e * 36 + j * 4..][..4]
                );
            }
        }
        s.forecast(&[3, 4, 5]).unwrap();
        s.join().unwrap();
        assert!(s.clock.map.as_slice()[1] >= 0 && s.clock.map.as_slice()[2] >= 0);
        s.demand(&[3, 4, 5]).unwrap();
        for e in [3usize, 4, 5] {
            assert!(s.clock.map.as_slice()[e] >= 0);
        }
        s.deinit();
    }

    /// Mirrors arena_test.zig:56 "FSR failed component cannot publish an
    /// expert or overwrite an owned consumer".
    #[test]
    fn fsr_failed_component_cannot_publish_an_expert_or_overwrite_an_owned_consumer() {
        let ex = experts();
        let mut memory = [[0u8; 8]; 9];
        let slabs = slabs(&mut memory);
        let mut s = Arena::init(
            FailAt {
                data: vec![7u8; 6 * 36],
                fail_at: 40,
            },
            &ex,
            [4; 9],
            slabs,
        )
        .unwrap();
        s.demand(&[0]).unwrap();
        assert_eq!(
            s.demand(&[1]),
            Err(ArenaError::Source(TestError::ReadFailed))
        );
        assert_eq!(s.clock.map.as_slice()[1], -1);
        assert!(s.clock.map.as_slice()[0] >= 0);
        assert_eq!(
            s.demand(&[0, 1, 2]),
            Err(ArenaError::Cache(CacheError::ActiveUnionExceedsPool))
        );
        s.deinit();
    }

    /// Mirrors arena_test.zig:91 "FSR demand doesn't wait for a forecast read
    /// it doesn't need, and reads the rest itself".
    #[test]
    fn fsr_demand_doesnt_wait_for_a_forecast_read_it_doesnt_need_and_reads_the_rest_itself() {
        let source = Gate::new();
        let ex = experts();
        let mut memory = [[0u8; 6 * 4]; 9];
        let slabs = slabs(&mut memory);
        let mut s = Arena::init(source.clone(), &ex, [4; 9], slabs).unwrap();
        s.demand(&[0]).unwrap();
        source.state.enabled.store(true, Ordering::Release);
        source.state.bytes.store(0, Ordering::Relaxed);
        s.forecast_limit = Some(5);
        s.forecast(&[1, 2, 3, 4, 5]).unwrap();
        while !source.state.entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // the worker is held inside expert 1's read, and this returns all the same
        s.demand(&[3]).unwrap();
        assert!(s.clock.map.as_slice()[3] >= 0);
        assert!(s.reading_ahead());
        assert_eq!(s.clock.map.as_slice()[1], -1);
        // no second forecast starts on top of the read still under way
        s.forecast(&[4]).unwrap();
        assert!(s.clock.pending(4).is_none() && s.clock.map.as_slice()[4] < 0);
        source.state.release.store(true, Ordering::Release);
        s.join().unwrap();
        assert!(!s.reading_ahead());
        assert!(s.clock.map.as_slice()[1] >= 0 && s.clock.map.as_slice()[3] >= 0);
        assert_eq!(72, source.state.bytes.load(Ordering::Relaxed));
        assert_eq!(4, s.cancelled_forecasts);
        for key in [2usize, 4, 5] {
            assert!(s.clock.map.as_slice()[key] < 0 && s.clock.pending(key).is_none());
        }
        assert_eq!(Some(1), s.forecast_limit);
        s.forecast(&[1, 2, 4, 5]).unwrap();
        assert_eq!(1, s.ahead_count);
        while s.read_ahead.as_ref().map_or(0, |w| w.finished()) == 0 {
            std::thread::yield_now();
        }
        s.join().unwrap();
        assert_eq!(Some(2), s.forecast_limit);
        s.deinit();
    }

    /// Mirrors arena_test.zig:129 "FSR demand waits for the forecast read it
    /// needs".
    #[test]
    fn fsr_demand_waits_for_the_forecast_read_it_needs() {
        let source = Gate::new();
        let ex = experts();
        let mut memory = [[0u8; 6 * 4]; 9];
        let slabs = slabs(&mut memory);
        let mut s = Arena::init(source.clone(), &ex, [4; 9], slabs).unwrap();
        s.demand(&[0]).unwrap();
        source.state.enabled.store(true, Ordering::Release);
        source.state.bytes.store(0, Ordering::Relaxed);
        s.forecast(&[1, 2]).unwrap();
        while !source.state.entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let (tx, rx) = mpsc::channel();
        let (waited, outcome) = std::thread::scope(|scope| {
            let pool = &mut s;
            let gate = source.clone();
            let handle = scope.spawn(move || {
                tx.send(()).unwrap();
                pool.demand(&[1])
            });
            rx.recv().unwrap();
            // Give the demand time to reach stopAhead while the gate holds
            // the forecast worker.
            std::thread::sleep(std::time::Duration::from_millis(20));
            let waited = !handle.is_finished();
            gate.state.release.store(true, Ordering::Release);
            let outcome = handle.join().unwrap();
            (waited, outcome)
        });
        assert!(waited, "demand returned before the forecast read finished");
        assert!(outcome.is_ok());
        assert!(s.clock.map.as_slice()[1] >= 0);
        assert_eq!(36, source.state.bytes.load(Ordering::Relaxed));
        s.deinit();
    }

    /// Mirrors arena_test.zig:165 "FSR demand finds an expert a forecast
    /// displaced, when that forecast's read never started".
    #[test]
    fn fsr_demand_finds_an_expert_a_forecast_displaced_when_that_forecasts_read_never_started() {
        let source = Gate::new();
        let ex = experts();
        let mut memory = [[0u8; 3 * 4]; 9];
        let slabs = slabs(&mut memory);
        let mut s = Arena::init(source.clone(), &ex, [4; 9], slabs).unwrap();
        s.demand(&[0, 1, 2]).unwrap();
        s.clock.release();
        for slot in &mut s.clock.slots {
            slot.uses = 0;
        }
        let slot = s.clock.map.as_slice()[1];
        source.state.enabled.store(true, Ordering::Release);
        source.state.bytes.store(0, Ordering::Relaxed);
        s.forecast(&[3, 4]).unwrap(); // 3's read is held; 4's never starts, and 4 displaced expert 1
        while !source.state.entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert_eq!(s.clock.map.as_slice()[1], -1);
        s.demand(&[1]).unwrap();
        assert_eq!(slot, s.clock.map.as_slice()[1]);
        source.state.release.store(true, Ordering::Release);
        s.join().unwrap();
        assert!(s.clock.map.as_slice()[3] >= 0);
        assert!(s.clock.map.as_slice()[4] < 0 && s.clock.pending(4).is_none());
        assert_eq!(36, source.state.bytes.load(Ordering::Relaxed));
        assert_eq!(1, s.cancelled_forecasts);
        s.deinit();
    }

    #[test]
    fn a_demand_union_reads_its_experts_once_and_publishes_them() {
        let data: Vec<u8> = (0..64).collect();
        // two experts of two components
        let experts = [
            [Span { file: 0, offset: 0, length: 8 }, Span { file: 0, offset: 16, length: 8 }],
            [Span { file: 0, offset: 8, length: 8 }, Span { file: 0, offset: 24, length: 8 }],
        ];
        let (mut s0, mut s1) = ([0u8; 16], [0u8; 16]);
        let mut arena =
            Arena::init(Memory(data.clone()), &experts, [8, 8], [&mut s0, &mut s1]).unwrap();
        arena.demand(&[1, 0]).unwrap();
        assert_eq!(&arena.slabs[0][..16], &data[..16]);
        assert_eq!(&arena.slabs[1][..16], &data[16..32]);
        assert_eq!(arena.demand_keys, 2);
        assert_eq!(arena.unique_demand_keys, 2);
        assert_eq!(arena.demand_misses, 2);
        // a second demand of a resident expert reads nothing
        arena.demand(&[0]).unwrap();
        assert_eq!(arena.demand_misses, 2);
        // an unknown expert is refused
        assert_eq!(arena.demand(&[9]), Err(ArenaError::InvalidExpert));
        // an empty demand refuses after releasing
        assert_eq!(arena.demand(&[]), Err(ArenaError::NoExperts));
        arena.deinit();
    }

    #[test]
    fn a_forecast_reads_ahead_and_a_join_settles_it() {
        let data: Vec<u8> = (0..64).collect();
        // two experts of two components
        let experts = [
            [Span { file: 0, offset: 0, length: 8 }, Span { file: 0, offset: 16, length: 8 }],
            [Span { file: 0, offset: 8, length: 8 }, Span { file: 0, offset: 24, length: 8 }],
        ];
        let (mut s0, mut s1) = ([0u8; 16], [0u8; 16]);
        let mut arena =
            Arena::init(Memory(data.clone()), &experts, [8, 8], [&mut s0, &mut s1]).unwrap();
        // an unknown expert is refused before any reservation (upstream
        // arena_test.zig:36)
        assert_eq!(arena.forecast(&[1, 6]), Err(ArenaError::InvalidExpert));
        arena.forecast(&[1]).unwrap();
        // Upstream readingAhead is true only after stopAhead (arena.zig:139).
        assert!(!arena.reading_ahead());
        // The worker runs beside the owner: wait for its read, so the join
        // settles a finished job rather than racing the stop.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while arena.read_ahead.as_ref().map(|worker| worker.finished()) != Some(1) {
            assert!(
                std::time::Instant::now() < deadline,
                "the read-ahead worker did not finish its read"
            );
            std::thread::yield_now();
        }
        arena.join().unwrap();
        assert!(!arena.reading_ahead());
        assert_eq!(arena.forecast_misses, 1);
        assert_eq!(arena.cancelled_forecasts, 0);
        assert_eq!(arena.clock.peek(1).unwrap(), Some(0));
        assert_eq!(&arena.slabs[0][..8], &data[8..16]);
        assert_eq!(&arena.slabs[1][..8], &data[24..32]);
        arena.deinit();
    }

    /// A source whose first read fails, then reads normally.
    struct FlakyOnce {
        data: Vec<u8>,
        failed: AtomicBool,
    }

    impl reader::FsrReader for FlakyOnce {
        type Error = reader::ReadError;
        fn file_size(&self, _file: usize) -> Result<u64, reader::ReadError> {
            Ok(self.data.len() as u64)
        }
        fn read_at(
            &self,
            _file: usize,
            buf: &mut [u8],
            offset: u64,
        ) -> Result<usize, reader::ReadError> {
            if !self.failed.swap(true, Ordering::AcqRel) {
                return Err(reader::ReadError::ShortRead);
            }
            let data = &self.data[offset as usize..];
            let n = buf.len().min(data.len());
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        }
    }

    /// Upstream's errdefer (arena.zig:204): a failed demand releases its union.
    #[test]
    fn a_failed_demand_releases_its_union() {
        let data: Vec<u8> = (0..64).collect();
        let experts = [
            [Span { file: 0, offset: 0, length: 8 }, Span { file: 0, offset: 16, length: 8 }],
            [Span { file: 0, offset: 8, length: 8 }, Span { file: 0, offset: 24, length: 8 }],
        ];
        let (mut s0, mut s1) = ([0u8; 16], [0u8; 16]);
        let mut arena = Arena::init(
            FlakyOnce {
                data: data.clone(),
                failed: AtomicBool::new(false),
            },
            &experts,
            [8, 8],
            [&mut s0, &mut s1],
        )
        .unwrap();
        assert_eq!(
            arena.demand(&[0]),
            Err(ArenaError::Source(reader::ReadError::ShortRead))
        );
        // upstream arena.zig:204 errdefer: the union is released even though
        // the demand failed, so a direct protect is not refused as leased
        assert_eq!(arena.clock.current_count, 0);
        arena.clock.protect(&[1]).unwrap();
        arena.clock.release();
        arena.demand(&[1]).unwrap();
        let slot = arena
            .clock
            .peek(1)
            .unwrap()
            .expect("the second demand published expert 1");
        assert_eq!(&arena.slabs[0][slot * 8..][..8], &data[8..16]);
        assert_eq!(&arena.slabs[1][slot * 8..][..8], &data[24..32]);
        arena.deinit();
    }

    #[test]
    fn the_slabs_are_checked_at_init() {
        let experts = [[Span { file: 0, offset: 0, length: 8 }]];
        let (mut s0,) = ([0u8; 16],);
        // a stride that does not divide the slab
        assert_eq!(
            Arena::init(Memory(vec![0; 32]), &experts, [7], [&mut s0[..15]]).err(),
            Some(ArenaError::InvalidSlab)
        );
        // an expert span wider than its stride
        let wide = [[Span { file: 0, offset: 0, length: 17 }]];
        let mut big = [0u8; 32];
        assert_eq!(
            Arena::init(Memory(vec![0; 64]), &wide, [16], [&mut big]).err(),
            Some(ArenaError::InvalidSlab)
        );
        // no experts: the cache's key count refuses first, as upstream's
        // allocation order does
        let mut big = [0u8; 32];
        assert_eq!(
            Arena::init(Memory(vec![0; 64]), &[], [16], [&mut big]).err(),
            Some(ArenaError::Cache(CacheError::InvalidPoolCapacity))
        );
    }
}
