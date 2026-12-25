//! Both mcdma-rpcd daemons of one link, played over the fake fabric:
//! rank 0 is the connect end, rank 1 the listen end.
//!
//! Port of `zig/src/fabric/link_fake.zig` (99 lines). One link: each
//! rank's window is its mailbox, and `step` moves words and payloads as
//! rpcd_connect.c and rpcd_listen.c do — the request word's payload
//! copied over and signalled, the staged reply passed straight through
//! (direct) or by the ready-word handshake, the done word stored. The
//! windows are the fake cluster's own buffers, so the mailboxes and the
//! endpoint walks share the bytes exactly as upstream's windows do.

use crate::fake;
use crate::layout;
use crate::mailbox::Mailbox;
use crate::rdma::{Rdma, RdmaError};
use crate::words::Native;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// One link: the two windows live in the fake cluster (upstream
/// link_fake.zig:9 Link — the cluster pointer, the halves' sizes, the
/// direct flag, and the daemon-sim's last-seen sequences).
pub struct Link {
    cluster: Arc<fake::Cluster>,
    req: usize,
    /// upstream link_fake.zig:12 keeps the reply half's size beside the
    /// request's; the port's step reads the halves from the windows
    #[allow(dead_code)]
    rep: usize,
    direct: bool,
    /// the windows' stable bases (the port's shape: the fake cluster's
    /// Vec buffers never move; see `window_memory`)
    windows: [*mut u8; 2],
    len: usize,
    generation: u64,
    last_request: u32,
    last_staged: u32,
    last_ready: u32,
}

// SAFETY: the windows are the cluster's own stable buffers and the Arc
// holds the cluster alive; the daemon-sim discipline gives the link one
// worker, as upstream's `*Link` does (run() rides its own thread).
unsafe impl Send for Link {}

impl Link {
    /// Both windows of `req + rep` bytes, the sizes words written as the
    /// daemons make them (upstream link_fake.zig:19 init — the port's
    /// Arc'd cluster; the allocation aborts on OOM where upstream
    /// reports it).
    pub fn init(req: usize, rep: usize, direct: bool, mode: fake::Mode) -> Link {
        let cluster = Arc::new(fake::Cluster::init(2, req + rep, mode, None));
        let mut windows = [std::ptr::null_mut::<u8>(); 2];
        let mut len = 0usize;
        for r in 0..2u32 {
            let (base, wlen) = cluster.window_memory(r);
            windows[r as usize] = base;
            len = wlen;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (req as u64).to_le_bytes().as_ptr(),
                    base.add(layout::SIZES),
                    8,
                );
                std::ptr::copy_nonoverlapping(
                    (rep as u64).to_le_bytes().as_ptr(),
                    base.add(layout::SIZES + 8),
                    8,
                );
            }
        }
        Link {
            cluster,
            req,
            rep,
            direct,
            windows,
            len,
            generation: 0,
            last_request: 0,
            last_staged: 0,
            last_ready: 0,
        }
    }

    /// Rank `rank`'s mailbox over its window (upstream link_fake.zig:32
    /// box — the sizes word is this link's own, so the BadSizes gate
    /// cannot refuse; upstream's `catch unreachable`). The view rides
    /// the cluster's Arc'd buffers.
    pub fn mbox(&self, rank: u32) -> Mailbox {
        let mem =
            unsafe { std::slice::from_raw_parts_mut(self.windows[rank as usize], self.len) };
        Mailbox::from_memory(mem).expect("the fake's sizes word")
    }

    /// A word's atomic cell in rank `rank`'s window (upstream
    /// link_fake.zig:36 word — the raw pointer is the same view).
    fn word(&self, rank: u32, offset: usize) -> &std::sync::atomic::AtomicU64 {
        unsafe { &*(self.windows[rank as usize].add(offset) as *const std::sync::atomic::AtomicU64) }
    }

    fn window_bytes(&self, rank: u32) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.windows[rank as usize], self.len) }
    }

    fn window_bytes_mut(&mut self, rank: u32) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.windows[rank as usize], self.len) }
    }

    /// HELLO and READY's effect: both ends' words cleared, a new
    /// generation, then link up (upstream link_fake.zig:41 up).
    pub fn up(&mut self) {
        for o in [
            layout::REQUEST_WORD,
            self.req + layout::READY_WORD,
            self.req + layout::DONE_WORD,
        ] {
            Native::store(self.word(0, o), 0);
        }
        for o in [layout::REQUEST_WORD, self.req + layout::STAGED_WORD] {
            Native::store(self.word(1, o), 0);
        }
        self.last_request = 0;
        self.last_staged = 0;
        self.last_ready = 0;
        self.generation += 1;
        Native::store(self.word(0, layout::GENERATION), self.generation);
        Native::store(self.word(0, layout::LINK_UP), 1);
    }

    /// The link drops: in-flight calls are lost and the connect end
    /// says so (upstream link_fake.zig:53 down).
    pub fn down(&mut self) {
        Native::store(self.word(0, layout::LINK_UP), 0);
    }

    /// One pass of both daemons' loops; true when anything moved
    /// (upstream link_fake.zig:58 step).
    pub fn step(&mut self) -> Result<bool, RdmaError> {
        if crate::words::load(self.word(0, layout::LINK_UP)) != 1 {
            return Ok(false);
        }
        let mut mac = self.cluster.endpoint(0);
        let mut peer = self.cluster.endpoint(1);
        let mut moved = false;
        let w = crate::words::load(self.word(0, layout::REQUEST_WORD));
        if layout::seq_of(w) != 0 && layout::seq_of(w) != self.last_request {
            self.last_request = layout::seq_of(w);
            let len = layout::len_of(w) as usize;
            mac.write(
                1,
                layout::CTRL,
                &self.window_bytes(0)[layout::CTRL..layout::CTRL + len],
            )?;
            mac.signal(1, layout::REQUEST_WORD, w)?;
            moved = true;
        }
        let s = crate::words::load(self.word(1, self.req + layout::STAGED_WORD));
        if layout::seq_of(s) != 0 && layout::seq_of(s) != self.last_staged {
            self.last_staged = layout::seq_of(s);
            if self.direct {
                peer.write(
                    0,
                    self.req + layout::CTRL,
                    &self.window_bytes(1)
                        [self.req + layout::CTRL..self.req + layout::CTRL + layout::len_of(s) as usize],
                )?;
                peer.signal(0, self.req + layout::DONE_WORD, s)?;
            } else {
                peer.signal(0, self.req + layout::READY_WORD, s)?;
            }
            moved = true;
        }
        let r = crate::words::load(self.word(0, self.req + layout::READY_WORD));
        if !self.direct
            && layout::seq_of(r) != 0
            && layout::seq_of(r) != self.last_ready
        {
            self.last_ready = layout::seq_of(r);
            let at = self.req + layout::CTRL;
            let len = layout::len_of(r) as usize;
            mac.read(1, at, &mut self.window_bytes_mut(0)[at..at + len])?;
            Native::store(self.word(0, self.req + layout::DONE_WORD), r);
            moved = true;
        }
        Ok(moved)
    }

    /// Run both daemons until `stop` is set (upstream link_fake.zig:93
    /// run — a failed pass ends the daemon).
    pub fn run(&mut self, stop: &AtomicBool) {
        while !stop.load(Ordering::Acquire) {
            match self.step() {
                Ok(true) => {}
                Ok(false) => std::thread::yield_now(),
                Err(_) => return,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mailbox::{Client, MailboxError, Service};

    #[test]
    fn a_call_rides_both_daemons_direct() {
        // the full walk: the client publishes, the daemon-sim moves the
        // request over the fake fabric, the service answers, the staged
        // reply comes back through the done word
        let mut link = Link::init(layout::SEGMENT, layout::SEGMENT, true, fake::Mode::Immediate);
        link.up();
        let mut m0 = link.mbox(0);
        let mut m1 = link.mbox(1);
        let stop = Arc::new(AtomicBool::new(false));
        let daemon = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || link.run(&stop))
        };
        let client = std::thread::spawn(move || -> Result<Vec<u8>, MailboxError> {
            let mut c = Client::init(&mut m0, 30_000_000_000)?;
            Ok(c.call(b"hello")?.to_vec())
        });
        let mut s = Service::init(&mut m1);
        let r = s.next(30_000_000_000).unwrap().expect("the request lands");
        assert_eq!(r.seq, 1);
        assert_eq!(r.payload, b"hello");
        s.reply_area()[..5].copy_from_slice(b"world");
        s.publish(r.seq, 5).unwrap();
        let reply = client.join().unwrap().unwrap();
        assert_eq!(reply, b"world");
        stop.store(true, Ordering::Release);
        daemon.join().unwrap();
    }

    #[test]
    fn a_call_rides_the_ready_word_handshake_indirect() {
        // the non-direct path: the staged reply goes by the ready word,
        // the connect end's read lands it and stores the done word
        let mut link = Link::init(layout::SEGMENT, layout::SEGMENT, false, fake::Mode::Immediate);
        link.up();
        let mut m0 = link.mbox(0);
        let mut m1 = link.mbox(1);
        let stop = Arc::new(AtomicBool::new(false));
        let daemon = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || link.run(&stop))
        };
        let client = std::thread::spawn(move || -> Result<Vec<u8>, MailboxError> {
            let mut c = Client::init(&mut m0, 30_000_000_000)?;
            Ok(c.call(b"ping")?.to_vec())
        });
        let mut s = Service::init(&mut m1);
        let r = s.next(30_000_000_000).unwrap().expect("the request lands");
        s.reply_area()[..4].copy_from_slice(b"pong");
        s.publish(r.seq, 4).unwrap();
        let reply = client.join().unwrap().unwrap();
        assert_eq!(reply, b"pong");
        stop.store(true, Ordering::Release);
        daemon.join().unwrap();
    }

    #[test]
    fn a_link_down_refuses_the_client_and_stalls_the_daemons() {
        // no up(): the generation is 0, the client refuses LinkDown;
        // after down(), a live client's call says LinkDown and the step
        // moves nothing
        let mut link = Link::init(layout::SEGMENT, layout::SEGMENT, true, fake::Mode::Immediate);
        let mut m0 = link.mbox(0);
        assert!(matches!(
            Client::init(&mut m0, 1_000_000),
            Err(MailboxError::LinkDown)
        ));
        link.up();
        let mut client = Client::init(&mut m0, 1_000_000).unwrap();
        link.down();
        assert_eq!(client.call(b"late"), Err(MailboxError::LinkDown));
        assert!(!link.step().unwrap());
    }
}
