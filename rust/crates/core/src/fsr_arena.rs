//! Bounded expert slabs. The owner drains GPU consumers before demand and
//! joins reads before release.
//!
//! Port of `zig/src/core/fsr/arena.zig` (251 lines) — the demand path: the
//! slabs and their checks, the cache-backed demand union with its aborted or
//! published reads, and the join. The forecast's read-ahead worker (a thread
//! sharing the source and slabs) is the next unit.

use crate::fsr_cache::{Cache, CacheError, Map, Ticket};
use crate::fsr_reader::{self as reader, Span};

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
        })
    }

    /// Join any read and release the cache's leases (upstream arena.zig:85
    /// deinit).
    pub fn deinit(mut self) {
        let _ = self.join();
        self.clock.release();
    }

    /// Join the read under way; every reservation is settled on return
    /// (upstream arena.zig:150 join; the read-ahead worker is the next
    /// unit).
    pub fn join(&mut self) -> Result<(), ArenaError> {
        Ok(())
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
    /// the preceding leases first (upstream arena.zig:191 demand).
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
        self.demand_keys += keys.len() as u64;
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
