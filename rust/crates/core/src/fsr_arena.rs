//! Bounded expert slabs. The owner drains GPU consumers before demand and
//! joins reads before release.
//!
//! Port of `zig/src/core/fsr/arena.zig` (251 lines): the demand path (the slabs
//! and their checks, the cache-backed demand union with its aborted or
//! published reads) and the forecast half (a read-ahead worker over the same
//! slabs, its settlement on join). Two upstream pieces have no port here: the
//! adaptive `forecast_limit` (arena.zig:29, 112-116) and the conditional join
//! (arena.zig:199-200) that lets demand read beside a forecast it does not
//! need. The Rust source is read through `&mut` while the worker holds raw
//! pointers to it, so demand always joins first; the union is still released
//! on every error after protection (arena.zig:204).

use crate::fsr_cache::{Cache, CacheError, Map, Ticket};
use crate::fsr_read_ahead::{ReadAhead, Shared};
use crate::fsr_reader::{self as reader, Span};
use std::sync::atomic::AtomicUsize;

/// The stored components of the full expert.
pub const COMPONENTS: usize = 9;
/// The engine threads' stack: glibc refuses a smaller one when the binary's
/// static TLS needs more (EINVAL).
pub const WORKER_STACK_BYTES: usize = 16 << 20;

/// One expert's spans.
pub type Expert<const C: usize> = [Span; C];

/// One read: its ticket and, when it failed, the failure.
#[derive(Clone, Debug, Default)]
pub struct Job {
    pub ticket: Ticket,
    pub failure: Option<ArenaError>,
}

/// The arena's refusals (the source's own set, the cache's, and the arena's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    NoExperts,
    InvalidSlab,
    NoFile,
    InvalidExpert,
    ExpertNotReady,
    InvalidPoolShape,
    Reader(reader::ReadError),
    Cache(CacheError),
}

impl std::fmt::Display for ArenaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArenaError::Reader(e) => write!(f, "{e}"),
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

impl std::error::Error for ArenaError {}

impl From<reader::ReadError> for ArenaError {
    fn from(e: reader::ReadError) -> Self {
        ArenaError::Reader(e)
    }
}

impl From<CacheError> for ArenaError {
    fn from(e: CacheError) -> Self {
        ArenaError::Cache(e)
    }
}

/// The bounded expert slabs over a source and a cache (upstream
/// arena.zig:14 ArenaOf).
pub struct Arena<'a, R: reader::FsrReader, const C: usize> {
    pub source: R,
    pub experts: &'a [Expert<C>],
    pub strides: [usize; C],
    pub slabs: [&'a mut [u8]; C],
    pub clock: Cache<'a>,
    pub jobs: Vec<Job>,
    pub job_count: usize,
    pub file_sizes: Vec<u64>,
    pub io: reader::Stats,
    pub demand_misses: u64,
    pub demand_keys: u64,
    pub unique_demand_keys: u64,
    /// A forecast's reads, which its worker takes in turn (upstream
    /// arena.zig:28).
    pub ahead: Vec<Job>,
    pub ahead_count: usize,
    /// Of them, what the owner has published or given back (arena.zig:32).
    pub ahead_settled: usize,
    /// The worker's own file sizes, as it can read beside demand
    /// (arena.zig:38).
    pub ahead_sizes: Vec<u64>,
    pub ahead_io: reader::Stats,
    pub forecast_misses: u64,
    pub cancelled_forecasts: u64,
    pub read_ahead: Option<ReadAhead<R, C>>,
}

impl<'a, R: reader::FsrReader, const C: usize> Arena<'a, R, C> {
    /// The arena over the caller's slabs (upstream arena.zig:49 init).
    pub fn init(
        source: R,
        experts: &'a [Expert<C>],
        strides: [usize; C],
        slabs: [&'a mut [u8]; C],
    ) -> Result<Arena<'a, R, C>, ArenaError> {
        let capacity = slabs[0].len() / strides[0].max(1);
        let clock = Cache::new(experts.len(), capacity)?;
        Arena::with_clock(source, experts, strides, slabs, clock)
    }

    /// The arena over a borrowed GPU map (upstream arena.zig:53
    /// initMapped).
    pub fn init_mapped(
        source: R,
        experts: &'a [Expert<C>],
        strides: [usize; C],
        slabs: [&'a mut [u8]; C],
        map: &'a mut [i32],
    ) -> Result<Arena<'a, R, C>, ArenaError> {
        if map.len() != experts.len() {
            return Err(ArenaError::InvalidPoolShape);
        }
        let capacity = slabs[0].len() / strides[0].max(1);
        let clock = Cache::init_map(Map::Borrowed(map), capacity)?;
        Arena::with_clock(source, experts, strides, slabs, clock)
    }

    fn with_clock(
        source: R,
        experts: &'a [Expert<C>],
        strides: [usize; C],
        slabs: [&'a mut [u8]; C],
        clock: Cache<'a>,
    ) -> Result<Arena<'a, R, C>, ArenaError> {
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
        let mut source = source;
        let mut sizes = vec![reader::UNCHECKED; files];
        // The worker's own sizes (arena.zig:69, filled on first read as the
        // owner's are); the reader treats UNCHECKED as "size it".
        let ahead_sizes = vec![reader::UNCHECKED; files];
        for expert in experts {
            for span in expert {
                if sizes[span.file] == reader::UNCHECKED {
                    sizes[span.file] = source
                        .file_size(span.file)
                        .map_err(|_| ArenaError::Reader(reader::ReadError::InvalidTensorSpan))?;
                }
                reader::validate(*span, sizes[span.file], span.length)?;
            }
        }
        Ok(Arena {
            source,
            experts,
            strides,
            slabs,
            clock,
            jobs: vec![Job::default(); capacity],
            job_count: 0,
            file_sizes: sizes,
            io: reader::Stats::default(),
            demand_misses: 0,
            demand_keys: 0,
            unique_demand_keys: 0,
            ahead: vec![Job::default(); capacity],
            ahead_count: 0,
            ahead_settled: 0,
            ahead_sizes,
            ahead_io: reader::Stats::default(),
            forecast_misses: 0,
            cancelled_forecasts: 0,
            read_ahead: None,
        })
    }

    /// Join any read and release the cache's leases (upstream arena.zig:85
    /// deinit).
    pub fn deinit(mut self) {
        let _ = self.join();
        self.clock.release();
    }

    /// Join the read under way; every reservation is settled on return
    /// (upstream arena.zig:149-163 join, the worker half of
    /// arena.zig:107-122 stopAhead, and arena.zig:124-136 settleAhead).
    pub fn join(&mut self) -> Result<(), ArenaError> {
        let (started, finished) = match self.read_ahead.take() {
            Some(worker) => {
                let (started, finished) = worker.join();
                // The worker's reads are the owner's io (arena.zig:156-160).
                self.io.calls += self.ahead_io.calls;
                self.io.bytes += self.ahead_io.bytes;
                self.io.logical_bytes += self.ahead_io.logical_bytes;
                self.io.size_checks += self.ahead_io.size_checks;
                self.ahead_io = reader::Stats::default();
                (started, finished)
            }
            // No worker: nothing was taken beyond what the owner settled.
            None => (self.ahead_count, self.ahead_settled),
        };
        // The reads the worker never started give their slots back
        // (arena.zig:118-121).
        for job in &self.ahead[started..self.ahead_count] {
            self.clock.give_back(job.ticket)?;
            self.cancelled_forecasts += 1;
        }
        // Publication stays on the owner's thread (arena.zig:125-136).
        let mut failure: Option<ArenaError> = None;
        for job in &self.ahead[self.ahead_settled..finished] {
            if let Some(err) = job.failure {
                self.clock.abort(job.ticket)?;
                failure.get_or_insert(err);
            } else {
                self.clock.publish(job.ticket)?;
            }
        }
        self.ahead_settled = finished;
        match failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Read the queued demand jobs (upstream arena.zig:165 execute).
    fn execute(&mut self) -> Result<(), ArenaError> {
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
        match reader::batch_of(
            &mut self.source,
            &jobs,
            experts,
            strides,
            &mut self.slabs,
            &mut self.file_sizes,
            &mut self.io,
        ) {
            Ok(()) => Ok(()),
            Err(_) => {
                for job in &mut self.jobs[..self.job_count] {
                    job.failure = Some(ArenaError::Reader(reader::ReadError::ShortRead));
                }
                Ok(())
            }
        }
    }

    /// Publish the demand reads, or abort them all on a failure
    /// (upstream arena.zig:171 finishDemand).
    fn finish_demand(&mut self) -> Result<(), ArenaError> {
        let mut failure: Option<ArenaError> = None;
        for job in &self.jobs[..self.job_count] {
            if let Some(err) = job.failure {
                self.clock.abort(job.ticket)?;
                failure.get_or_insert(err);
            } else {
                self.clock.publish(job.ticket)?;
            }
        }
        self.job_count = 0;
        match failure {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Reserve a read for a protected expert (upstream arena.zig:183
    /// reserve).
    fn reserve(&mut self, key: usize) -> Result<(), ArenaError> {
        if let Some(ticket) = self.clock.reserve(key, false)? {
            self.jobs[self.job_count] = Job { ticket, failure: None };
            self.job_count += 1;
        }
        Ok(())
    }

    /// The expert union made resident: the caller drains every command using
    /// the preceding leases first (upstream arena.zig:191 demand). The union
    /// is released on every error after it is protected (arena.zig:204
    /// errdefer), so a failed demand never leaves the cache leased.
    pub fn demand(&mut self, keys: &[usize]) -> Result<(), ArenaError> {
        for key in keys {
            if *key >= self.experts.len() {
                self.join()?;
                return Err(ArenaError::InvalidExpert);
            }
        }
        self.join()?;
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
    fn read_union(&mut self, keys: usize) -> Result<(), ArenaError> {
        self.demand_keys += keys as u64;
        self.unique_demand_keys += self.clock.current_count as u64;
        self.clock.current[..self.clock.current_count].sort_unstable();
        let union: Vec<usize> = self.clock.current[..self.clock.current_count].to_vec();
        for key in union {
            if let Err(err) = self.reserve(key) {
                for job in &self.jobs[..self.job_count] {
                    self.clock.abort(job.ticket)?;
                }
                self.job_count = 0;
                return Err(err);
            }
        }
        self.demand_misses += self.job_count as u64;
        self.execute()?;
        self.finish_demand()?;
        for i in 0..self.clock.current_count {
            let key = self.clock.current[i];
            if self.clock.resident(key)?.is_none() {
                return Err(ArenaError::ExpertNotReady);
            }
        }
        Ok(())
    }

    /// Whether a forecast's read is still under way (upstream arena.zig:145
    /// readingAhead, simplified to the live worker).
    pub fn reading_ahead(&self) -> bool {
        self.read_ahead.is_some()
    }

    /// Predict reads for experts the caller will demand soon; capacity
    /// pressure drops predictions, never demand (upstream arena.zig:219-249
    /// forecast). The caller must not touch the arena until [`Arena::join`].
    ///
    /// # Errors
    /// An unknown expert, a cache refusal other than a full pool, or a
    /// worker that cannot start. A failed start gives its reservations back.
    pub fn forecast(&mut self, keys: &[usize]) -> Result<(), ArenaError>
    where
        R: Send + 'static,
    {
        for key in keys {
            if *key >= self.experts.len() {
                return Err(ArenaError::InvalidExpert);
            }
        }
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
        self.ahead_settled = 0;
        let shared = Shared {
            source: std::ptr::from_mut(&mut self.source),
            slabs: std::array::from_fn(|k| self.slabs[k].as_mut_ptr()),
            slab_lens: std::array::from_fn(|k| self.slabs[k].len()),
            experts: self.experts.as_ptr(),
            experts_len: self.experts.len(),
            strides: self.strides,
            ahead: self.ahead.as_mut_ptr(),
            ahead_count: count,
            sizes: self.ahead_sizes.as_mut_ptr(),
            sizes_len: self.ahead_sizes.len(),
            io: std::ptr::from_mut(&mut self.ahead_io),
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
        };
        match ReadAhead::start(shared) {
            Ok(worker) => {
                self.read_ahead = Some(worker);
                Ok(())
            }
            Err(err) => {
                // A worker that cannot start leaves nothing reserved
                // (arena.zig:243-247).
                for job in &self.ahead[..count] {
                    self.clock.give_back(job.ticket)?;
                }
                self.ahead_count = 0;
                Err(err)
            }
        }
    }
}

impl<R: reader::FsrReader, const C: usize> Drop for Arena<'_, R, C> {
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

    /// A source over fixed bytes.
    struct Memory(Vec<u8>);

    impl reader::FsrReader for Memory {
        type Error = reader::ReadError;
        fn file_size(&mut self, _file: usize) -> Result<u64, reader::ReadError> {
            Ok(self.0.len() as u64)
        }
        fn read_at(
            &mut self,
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
        assert!(arena.reading_ahead());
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
        failed: std::cell::Cell<bool>,
    }

    impl reader::FsrReader for FlakyOnce {
        type Error = reader::ReadError;
        fn file_size(&mut self, _file: usize) -> Result<u64, reader::ReadError> {
            Ok(self.data.len() as u64)
        }
        fn read_at(
            &mut self,
            _file: usize,
            buf: &mut [u8],
            offset: u64,
        ) -> Result<usize, reader::ReadError> {
            if !self.failed.replace(true) {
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
                failed: std::cell::Cell::new(false),
            },
            &experts,
            [8, 8],
            [&mut s0, &mut s1],
        )
        .unwrap();
        assert_eq!(
            arena.demand(&[0]),
            Err(ArenaError::Reader(reader::ReadError::ShortRead))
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
