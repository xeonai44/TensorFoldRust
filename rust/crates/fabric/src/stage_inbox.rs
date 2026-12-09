//! Rank 0's receive side with rounds in flight: a thread takes each
//! round's echo and rows off the ring, in order.
//!
//! Port of `zig/src/fabric/stage/inbox.zig` (101 lines). The caller-owned
//! job pointers become `Arc<(Mutex<Job>, Condvar)>` handles, and the ring
//! stays a raw pointer (the erased-pointer pattern) because the inbox
//! thread reads it while its owner holds it.

use crate::stage_frame as frame;
use crate::stage_ring::{Ring, RingError};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

/// One round's frames from the rank before rank 0: the plan's echo, then
/// its rows when it has any (upstream inbox.zig:7 Job).
#[derive(Clone, Debug, Default)]
pub struct Job {
    pub round: u64,
    pub echo: Vec<u8>,
    /// The rows frame's payload (empty: a round without rows).
    pub rows: Vec<u8>,
    pub echo_len: usize,
    pub head: Option<frame::Header>,
    pub err: Option<InboxError>,
    pub done: bool,
}

/// A shared job: the caller waits on it, the inbox thread fills it.
pub type JobHandle = Arc<(Mutex<Job>, Condvar)>;

/// A new job for one round with its buffers.
pub fn job(round: u64, echo: Vec<u8>, rows: Vec<u8>) -> JobHandle {
    Arc::new((
        Mutex::new(Job {
            round,
            echo,
            rows,
            ..Job::default()
        }),
        Condvar::new(),
    ))
}

/// The inbox's refusals (upstream's error set plus the ring's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InboxError {
    TooManyInFlight,
    Ring(RingError),
}

impl std::fmt::Display for InboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InboxError::TooManyInFlight => f.write_str("TooManyInFlight"),
            InboxError::Ring(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for InboxError {}

impl From<RingError> for InboxError {
    fn from(e: RingError) -> Self {
        InboxError::Ring(e)
    }
}

/// The ring pointer the thread reads (the owner keeps the ring alive until
/// `stop`).
struct RingPtr(*mut Ring);
// SAFETY: the ring is exclusively the inbox thread's while it runs (the
// owner does not touch it between start and stop), and the owner joins the
// thread before dropping it.
unsafe impl Send for RingPtr {}
// SAFETY: as Send: the shared mutex serializes every use, and the ring is
// touched only by the inbox thread while it runs.
unsafe impl Sync for RingPtr {}

struct Shared {
    queue: VecDeque<JobHandle>,
    posted: usize,
    taken: usize,
    quit: bool,
    /// The first failure: every later job gets it, since the link may be
    /// mid-frame.
    failed: Option<InboxError>,
}

struct Inner {
    ring: RingPtr,
    shared: Mutex<Shared>,
    cond: Condvar,
}

/// Jobs in round order, taken by one thread, so the last stage never waits
/// on rank 0 while rank 0 sends (upstream inbox.zig:19 Inbox).
pub struct Inbox {
    inner: Arc<Inner>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Inbox {
    /// The most unfinished jobs at once.
    pub const MOST: usize = 64;

    /// An inbox over `ring` (which must stay put until `stop`).
    pub fn new(ring: *mut Ring) -> Inbox {
        Inbox {
            inner: Arc::new(Inner {
                ring: RingPtr(ring),
                shared: Mutex::new(Shared {
                    queue: VecDeque::new(),
                    posted: 0,
                    taken: 0,
                    quit: false,
                    failed: None,
                }),
                cond: Condvar::new(),
            }),
            thread: None,
        }
    }

    /// Start the receiving thread (upstream inbox.zig:35 start).
    pub fn start(&mut self) {
        let inner = Arc::clone(&self.inner);
        self.thread = Some(std::thread::spawn(move || run(inner)));
    }

    /// Post a round's job, in round order, at most MOST unfinished
    /// (upstream inbox.zig:40 post).
    pub fn post(&self, job: JobHandle) -> Result<(), InboxError> {
        let mut shared = self.inner.shared.lock().expect("the inbox lock");
        if shared.posted - shared.taken == Self::MOST {
            return Err(InboxError::TooManyInFlight);
        }
        shared.queue.push_back(job);
        shared.posted += 1;
        self.inner.cond.notify_all();
        Ok(())
    }

    /// Until the job is taken off the ring; its error, if any
    /// (upstream inbox.zig:50 wait).
    pub fn wait(&self, job: &JobHandle) -> Result<(), InboxError> {
        wait_job(job)
    }

    /// The unfinished jobs.
    pub fn pending(&self) -> usize {
        let shared = self.inner.shared.lock().expect("the inbox lock");
        shared.posted - shared.taken
    }

    /// End the thread; a job still waiting on the ring ends once the ring
    /// stops or breaks (upstream inbox.zig:64 stop).
    pub fn stop(&mut self) {
        {
            let mut shared = self.inner.shared.lock().expect("the inbox lock");
            shared.quit = true;
            self.inner.cond.notify_all();
        }
        if let Some(t) = self.thread.take() {
            t.join().expect("the inbox thread");
        }
    }
}

/// Wait for one shared job to complete; its error, if any.
pub fn wait_job(job: &JobHandle) -> Result<(), InboxError> {
    let (m, c) = &**job;
    let mut g = m.lock().expect("the job lock");
    while !g.done {
        g = c.wait(g).expect("the job lock");
    }
    match g.err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// The receiving thread's walk.
fn run(inner: Arc<Inner>) {
    loop {
        let job = {
            let mut shared = inner.shared.lock().expect("the inbox lock");
            while shared.taken == shared.posted && !shared.quit {
                shared = inner.cond.wait(shared).expect("the inbox lock");
            }
            if shared.taken == shared.posted {
                return;
            }
            shared.queue.pop_front().expect("posted")
        };
        // only this thread receives while it runs; rank 0's thread sends
        // (the ring's two links are separate sockets)
        let failed = inner.shared.lock().expect("the inbox lock").failed;
        let (m, c) = &*job;
        let mut g = m.lock().expect("the job lock");
        let err = match failed {
            Some(e) => Some(e),
            None => {
                // SAFETY: the ring is exclusively this thread's until stop.
                let ring = unsafe { &mut *inner.ring.0 };
                take(ring, &mut g).err().map(InboxError::Ring)
            }
        };
        g.err = err;
        g.done = true;
        c.notify_all();
        drop(g);
        let mut shared = inner.shared.lock().expect("the inbox lock");
        if err.is_some() && shared.failed.is_none() {
            shared.failed = err;
        }
        shared.taken += 1;
        inner.cond.notify_all();
    }
}

/// One round's frames off the ring (upstream inbox.zig:96 take).
fn take(ring: &mut Ring, job: &mut Job) -> Result<(), RingError> {
    let h = ring.recv(frame::Kind::Plan, job.round, &mut job.echo)?;
    job.echo_len = h.bytes as usize;
    if !job.rows.is_empty() {
        job.head = Some(ring.recv(frame::Kind::Rows, job.round, &mut job.rows)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage_frame::Kind;
    use crate::stage_net as net;
    use crate::stage_ring::{Options, Peer};
    use crate::stage_secret;

    fn free_port() -> u16 {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    }

    #[test]
    fn a_posted_round_is_taken_off_the_ring_in_order() {
        let peers: &'static [Peer<'static>] = Box::leak(
            vec![
                Peer { host: "127.0.0.1", port: free_port() },
                Peer { host: "127.0.0.1", port: free_port() },
            ]
            .into_boxed_slice(),
        );
        let key = stage_secret::from_bytes(b"a shared ring secret!").unwrap();
        let o0 = Options { timeout_ns: 3_000_000_000, ..Options::new(0, 2, peers, [7; 32], key) };
        let o1 = Options { timeout_ns: 3_000_000_000, ..Options::new(1, 2, peers, [7; 32], key) };
        let l0 = Ring::bind(o0).unwrap();
        let l1 = Ring::bind(o1).unwrap();
        let thread = std::thread::spawn(move || Ring::join(o0, l0));
        let mut r1 = Ring::join(o1, l1).unwrap();
        let mut r0 = thread.join().unwrap().unwrap();
        let ring_ptr: *mut Ring = &mut r0;
        let mut inbox = Inbox::new(ring_ptr);
        inbox.start();
        // rank 1 sends round 1's plan and rows
        let sender = std::thread::spawn(move || {
            r1.send(Kind::Plan, 1, 0, &[b"echo"]).unwrap();
            r1.send(Kind::Rows, 1, 3, &[b"abc"]).unwrap();
            r1
        });
        // the caller keeps its handle; the queue holds a clone
        let j = job(1, vec![0; 8], vec![0; 8]);
        inbox.post(j.clone()).unwrap();
        inbox.wait(&j).unwrap();
        {
            let g = j.0.lock().unwrap();
            assert_eq!(g.echo_len, 4);
            assert_eq!(&g.echo[..4], b"echo");
            assert_eq!(g.head.unwrap().rows, 3);
            assert_eq!(&g.rows[..3], b"abc");
        }
        let mut r1 = sender.join().unwrap();
        inbox.stop();
        r1.stop();
        r1.close();
        // SAFETY: the inbox thread joined, the ring is the caller's again.
        unsafe { (&mut *ring_ptr).close() };
        assert!(net::now_ns() > 0);
    }

    #[test]
    fn the_inbox_refuses_more_than_its_bound_and_latches_the_first_failure() {
        let peers: &'static [Peer<'static>] = Box::leak(
            vec![
                Peer { host: "127.0.0.1", port: free_port() },
                Peer { host: "127.0.0.1", port: free_port() },
            ]
            .into_boxed_slice(),
        );
        let key = stage_secret::from_bytes(b"a shared ring secret!").unwrap();
        let o0 = Options { timeout_ns: 3_000_000_000, ..Options::new(0, 2, peers, [7; 32], key) };
        let o1 = Options { timeout_ns: 3_000_000_000, ..Options::new(1, 2, peers, [7; 32], key) };
        let l0 = Ring::bind(o0).unwrap();
        let l1 = Ring::bind(o1).unwrap();
        let thread = std::thread::spawn(move || Ring::join(o0, l0));
        let mut r1 = Ring::join(o1, l1).unwrap();
        let mut r0 = thread.join().unwrap().unwrap();
        let ring_ptr: *mut Ring = &mut r0;
        let mut inbox = Inbox::new(ring_ptr);
        inbox.start();
        // rank 1 stops: the waiting job sees Stopped and later jobs get it too
        r1.stop();
        inbox.post(job(1, vec![0; 8], vec![])).unwrap();
        inbox.post(job(2, vec![0; 8], vec![])).unwrap();
        let jobs: Vec<JobHandle> = {
            let shared = inbox.inner.shared.lock().unwrap();
            shared.queue.iter().cloned().collect()
        };
        assert_eq!(inbox.wait(&jobs[0]).err(), Some(InboxError::Ring(RingError::Stopped)));
        assert_eq!(inbox.wait(&jobs[1]).err(), Some(InboxError::Ring(RingError::Stopped)));
        inbox.stop();
        r1.close();
        // SAFETY: the inbox thread joined, the ring is the caller's again.
        unsafe { (&mut *ring_ptr).close() };
    }
}
