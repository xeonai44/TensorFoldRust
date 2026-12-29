//! A read-ahead worker over the expert slabs: it takes a queue of reserved
//! reads in turn while the owner is stopped, then joins.
//!
//! The worker half of `zig/src/core/fsr/arena.zig`'s forecast. The worker owns
//! its own per-job component buffers and sends them to the owner on a
//! channel; the owner copies finished bytes into the real slab slots before
//! publication, so the worker and a conditional demand can read at the same
//! time without aliasing the owner's slabs. The source is shared through an
//! `Arc` with `&self` reader methods, replacing upstream's raw `*Reader`
//! pointer (`arena.zig:18`, `arena.zig:92`).

use crate::fsr_reader::{self as reader, Span};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// One queued read the worker performs: its ticket and the expert's spans
/// (upstream `s.ahead[i].ticket` plus `s.experts[job.ticket.key]`).
pub struct WorkerJob<const C: usize> {
    pub ticket: reader::Ticket,
    pub spans: [Span; C],
}

/// One finished worker read: its queue index, reader stats and either the
/// component buffers or the source's error.
pub struct WorkerMessage<E> {
    pub index: usize,
    pub stats: reader::Stats,
    pub result: Result<Vec<Vec<u8>>, E>,
}

/// The worker's shared counters (`arena.zig:37-38` next/finished).
struct Shared {
    next: AtomicUsize,
    finished: AtomicUsize,
    jobs_len: usize,
}

/// The running worker: shared counters, the completed-result channel and its
/// thread.
pub struct ReadAhead<R: reader::FsrReader, const C: usize> {
    shared: Arc<Shared>,
    receiver: Receiver<WorkerMessage<R::Error>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<R: reader::FsrReader + Send + Sync + 'static, const C: usize> ReadAhead<R, C>
where
    R::Error: Send,
{
    /// Start the worker over owned jobs (`arena.zig:237-241` spawn). The
    /// thread needs no raw pointers: the source is an `Arc` and the spans are
    /// copied per job.
    pub fn start(
        source: Arc<R>,
        jobs: Vec<WorkerJob<C>>,
        strides: [usize; C],
        files: usize,
    ) -> Result<ReadAhead<R, C>, std::io::Error> {
        let jobs_len = jobs.len();
        let shared = Arc::new(Shared {
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            jobs_len,
        });
        let thread_shared = Arc::clone(&shared);
        let (sender, receiver) = channel();
        let thread = std::thread::Builder::new()
            .stack_size(crate::fsr_arena::WORKER_STACK_BYTES)
            .spawn(move || run(source, jobs, strides, files, sender, thread_shared))?;
        Ok(ReadAhead {
            shared,
            receiver,
            thread: Some(thread),
        })
    }
}

impl<R: reader::FsrReader, const C: usize> ReadAhead<R, C> {
    /// The reads the worker finished (`arena.zig:38` finished).
    pub fn finished(&self) -> usize {
        self.shared.finished.load(Ordering::Acquire)
    }

    /// Stop taking new reads and report how many were already taken
    /// (`arena.zig:107-110` stopAhead's next.swap; any job fetched before
    /// the swap is included).
    pub fn stop(&self) -> usize {
        self.shared
            .next
            .swap(self.shared.jobs_len, Ordering::AcqRel)
            .min(self.shared.jobs_len)
    }

    /// Join the worker thread (after [`ReadAhead::stop`]); queued messages
    /// stay in the receiver for the owner to settle.
    pub fn join_thread(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    /// The next completed read, if the worker sent it. Called only for the
    /// count already published by [`ReadAhead::finished`].
    pub fn recv(&self) -> Option<WorkerMessage<R::Error>> {
        self.receiver.try_recv().ok()
    }
}

/// The worker's walk: take queued reads in turn, each a one-job batch into
/// owned component buffers (`arena.zig:92-105` readAhead).
fn run<R: reader::FsrReader + Send + Sync + 'static, const C: usize>(

    source: Arc<R>,
    jobs: Vec<WorkerJob<C>>,
    _strides: [usize; C],
    files: usize,
    sender: Sender<WorkerMessage<R::Error>>,
    shared: Arc<Shared>,
)
where
    R::Error: Send,
{
    loop {
        let i = shared.next.fetch_add(1, Ordering::AcqRel);
        if i >= jobs.len() {
            return;
        }
        let job = &jobs[i];
        let mut sizes = vec![reader::UNCHECKED; files];
        let mut stats = reader::Stats::default();
        let mut buffers: Vec<Vec<u8>> = job
            .spans
            .iter()
            .map(|span| vec![0u8; span.length])
            .collect();
        let result = {
            let mut views: Vec<&mut [u8]> =
                buffers.iter_mut().map(|b| b.as_mut_slice()).collect();
            let mut slabs: [&mut [u8]; C] = std::mem::take(&mut views)
                .try_into()
                .expect("one component buffer per span");
            let jobs = [reader::Job {
                ticket: reader::Ticket { key: 0, slot: 0 },
            }];
            let experts = std::slice::from_ref(&job.spans);
            let lengths: [usize; C] = std::array::from_fn(|part| job.spans[part].length);
            reader::batch_of(&*source, &jobs, experts, lengths, &mut slabs, &mut sizes, &mut stats)
        };
        let result = match result {
            Ok(()) => Ok(buffers),
            Err(err) => Err(err),
        };
        let _ = sender.send(WorkerMessage {
            index: i,
            stats,
            result,
        });
        shared.finished.store(i + 1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The worker reads the queued jobs into owned component buffers and a
    /// join waits for them; the owner receives the buffer messages (the
    /// port's replacement for the old raw-pointer slab writes).
    #[test]
    fn the_worker_reads_the_queued_jobs_and_a_join_waits_for_them() {
        let data: Vec<u8> = (0..64).collect();
        let source = Arc::new(Memory(data.clone()));
        let experts = [
            [
                Span { file: 0, offset: 0, length: 8 },
                Span { file: 0, offset: 16, length: 8 },
            ],
            [
                Span { file: 0, offset: 8, length: 8 },
                Span { file: 0, offset: 24, length: 8 },
            ],
        ];
        let jobs = vec![
            WorkerJob {
                ticket: reader::Ticket { key: 1, slot: 0 },
                spans: experts[1],
            },
            WorkerJob {
                ticket: reader::Ticket { key: 0, slot: 1 },
                spans: experts[0],
            },
        ];
        let mut worker = ReadAhead::start(source, jobs, [8, 8], 1).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while worker.finished() < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "the read-ahead worker did not finish its reads"
            );
            std::thread::yield_now();
        }
        worker.join_thread();
        let first = worker.recv().expect("first finished job");
        let second = worker.recv().expect("second finished job");
        assert_eq!(0, first.index);
        assert_eq!(1, second.index);
        let first_buffers = first.result.expect("first job reads");
        let second_buffers = second.result.expect("second job reads");
        assert_eq!(&first_buffers[0], &data[8..16]);
        assert_eq!(&first_buffers[1], &data[24..32]);
        assert_eq!(&second_buffers[0], &data[0..8]);
        assert_eq!(&second_buffers[1], &data[16..24]);
    }
}
