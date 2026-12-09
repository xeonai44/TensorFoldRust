//! A read-ahead worker over the expert slabs: it takes a queue of reserved
//! reads in turn while the owner is stopped, then joins.
//!
//! The worker half of `zig/src/core/fsr/arena.zig`'s forecast (the shared
//! state is the erased-pointer pattern the driver and inbox use).

use crate::fsr_arena::{ArenaError, Job};
use crate::fsr_reader::{self as reader};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// What the worker reads: raw pointers to the owner's live state, valid
/// until the join.
pub struct Shared<R: reader::FsrReader, const C: usize> {
    pub source: *mut R,
    pub slabs: [*mut u8; C],
    pub slab_lens: [usize; C],
    pub experts: *const [reader::Span; C],
    pub experts_len: usize,
    pub strides: [usize; C],
    pub ahead: *mut Job,
    pub ahead_count: usize,
    pub sizes: *mut u64,
    pub sizes_len: usize,
    pub io: *mut reader::Stats,
    pub next: AtomicUsize,
    pub finished: AtomicUsize,
}

// SAFETY: the owner keeps every pointed-to value alive until
// `ReadAhead::join`, and the worker runs only while the owner is stopped
// waiting on it.
unsafe impl<R: reader::FsrReader + Send, const C: usize> Send for Shared<R, C> {}
unsafe impl<R: reader::FsrReader + Send, const C: usize> Sync for Shared<R, C> {}

/// The running worker: the shared state and its thread.
pub struct ReadAhead<R: reader::FsrReader, const C: usize> {
    shared: Arc<Shared<R, C>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<R: reader::FsrReader + Send + 'static, const C: usize> ReadAhead<R, C> {
    /// Start the worker over the owner's state (the caller must stay
    /// stopped until `join`).
    pub fn start(shared: Shared<R, C>) -> Result<ReadAhead<R, C>, ArenaError> {
        let shared = Arc::new(shared);
        let thread_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .stack_size(crate::fsr_arena::WORKER_STACK_BYTES)
            .spawn(move || run(thread_shared))
            .map_err(|_| ArenaError::InvalidSlab)?;
        Ok(ReadAhead {
            shared,
            thread: Some(thread),
        })
    }
}

impl<R: reader::FsrReader, const C: usize> ReadAhead<R, C> {
    /// The reads the worker finished.
    pub fn finished(&self) -> usize {
        self.shared.finished.load(Ordering::Acquire)
    }

    /// The reads the worker started (at most the queued count).
    pub fn started(&self) -> usize {
        self.shared
            .next
            .load(Ordering::Acquire)
            .min(self.shared.ahead_count)
    }

    /// Stop taking reads and wait for the one under way; returns the
    /// started and finished counts (upstream arena.zig:107 stopAhead and
    /// arena.zig:150 join's worker half).
    pub fn join(mut self) -> (usize, usize) {
        let started = self
            .shared
            .next
            .swap(self.shared.ahead_count, Ordering::AcqRel)
            .min(self.shared.ahead_count);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        (started, self.shared.finished.load(Ordering::Acquire))
    }
}

/// The worker's walk: take queued reads in turn, each a one-job batch.
fn run<R: reader::FsrReader, const C: usize>(s: Arc<Shared<R, C>>) {
    loop {
        let i = s.next.fetch_add(1, Ordering::AcqRel);
        if i >= s.ahead_count {
            return;
        }
        // SAFETY: the owner is stopped while the worker runs, every pointer
        // lives until the join, and job i belongs to this worker alone.
        let job = unsafe { &mut *s.ahead.add(i) };
        let experts = unsafe { std::slice::from_raw_parts(s.experts, s.experts_len) };
        let mut slabs: [&mut [u8]; C] = std::array::from_fn(|k| unsafe {
            std::slice::from_raw_parts_mut(s.slabs[k], s.slab_lens[k])
        });
        let source = unsafe { &mut *s.source };
        let sizes = unsafe { std::slice::from_raw_parts_mut(s.sizes, s.sizes_len) };
        let io = unsafe { &mut *s.io };
        let jobs = [reader::Job {
            ticket: reader::Ticket {
                key: job.ticket.key,
                slot: job.ticket.slot,
            },
        }];
        if reader::batch_of(source, &jobs, experts, s.strides, &mut slabs, sizes, io).is_err() {
            job.failure = Some(ArenaError::Reader(reader::ReadError::ShortRead));
        }
        s.finished.store(i + 1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsr_cache::Ticket;
    use crate::fsr_reader::Span;

    struct Memory(Vec<u8>);

    impl reader::FsrReader for Memory {
        type Error = reader::ReadError;
        fn file_size(&mut self, _file: usize) -> Result<u64, reader::ReadError> {
            Ok(self.0.len() as u64)
        }
        fn read_at(&mut self, _file: usize, buf: &mut [u8], offset: u64) -> Result<usize, reader::ReadError> {
            let data = &self.0[offset as usize..];
            let n = buf.len().min(data.len());
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        }
    }

    #[test]
    fn the_worker_reads_the_queued_jobs_and_a_join_waits_for_them() {
        let data: Vec<u8> = (0..64).collect();
        let mut source = Memory(data.clone());
        let experts = [
            [Span { file: 0, offset: 0, length: 8 }, Span { file: 0, offset: 16, length: 8 }],
            [Span { file: 0, offset: 8, length: 8 }, Span { file: 0, offset: 24, length: 8 }],
        ];
        let (mut s0, mut s1) = ([0u8; 16], [0u8; 16]);
        let mut sizes = vec![64u64];
        let mut io = reader::Stats::default();
        let mut ahead = [
            Job { ticket: Ticket { key: 1, slot: 0, generation: 1 }, failure: None },
            Job { ticket: Ticket { key: 0, slot: 1, generation: 1 }, failure: None },
        ];
        let worker = ReadAhead::start(Shared {
            source: &mut source,
            slabs: [s0.as_mut_ptr(), s1.as_mut_ptr()],
            slab_lens: [s0.len(), s1.len()],
            experts: experts.as_ptr(),
            experts_len: experts.len(),
            strides: [8, 8],
            ahead: ahead.as_mut_ptr(),
            ahead_count: ahead.len(),
            sizes: sizes.as_mut_ptr(),
            sizes_len: sizes.len(),
            io: &mut io,
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
        })
        .unwrap();
        // the worker runs beside the owner: wait for its reads, then join
        for _ in 0..1000 {
            if worker.finished() == 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(worker.join(), (2, 2));
        assert!(ahead.iter().all(|j| j.failure.is_none()));
        assert_eq!(&s0[..8], &data[8..16]);
        assert_eq!(&s1[..8], &data[24..32]);
        assert_eq!(&s0[8..16], &data[0..8]);
        assert_eq!(&s1[8..16], &data[16..24]);
    }
}
