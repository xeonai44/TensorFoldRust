//! One mcdma-rpcd mailbox (protocol 1): the mapped halves, a client's
//! ordered call and a service's request and reply.
//!
//! Port of `zig/src/fabric/mailbox.zig` (271 lines). The mailbox is a
//! VIEW over the mapped halves (upstream's aligned slice; the caller's
//! memory — the daemon's shm mapping or a fake's allocation — outlives
//! it; the shm_open surface lands with its tranche). The client's call
//! is one ordered publish-and-wait, poisoned for good once a published
//! call fails; the service skips the request an earlier service left
//! and stages its reply word.

use crate::layout;
use crate::words::{self, Native};
use std::sync::atomic::{AtomicU64, Ordering};

/// The mailbox's failures (upstream mailbox.zig:8's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MailboxError {
    InvalidName,
    NoMailbox,
    UnsafeMailbox,
    BadSizes,
    LinkDown,
    LinkLost,
    OrphanedRequest,
    Poisoned,
    TooLarge,
    Refused,
    BadReply,
    Timeout,
    SequenceExhausted,
}

impl std::fmt::Display for MailboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            MailboxError::InvalidName => "InvalidName",
            MailboxError::NoMailbox => "NoMailbox",
            MailboxError::UnsafeMailbox => "UnsafeMailbox",
            MailboxError::BadSizes => "BadSizes",
            MailboxError::LinkDown => "LinkDown",
            MailboxError::LinkLost => "LinkLost",
            MailboxError::OrphanedRequest => "OrphanedRequest",
            MailboxError::Poisoned => "Poisoned",
            MailboxError::TooLarge => "TooLarge",
            MailboxError::Refused => "Refused",
            MailboxError::BadReply => "BadReply",
            MailboxError::Timeout => "Timeout",
            MailboxError::SequenceExhausted => "SequenceExhausted",
        };
        write!(f, "{name}")
    }
}

impl std::error::Error for MailboxError {}

/// The mapped mailbox: a request half of `req` bytes, then a reply half
/// of `rep` bytes (upstream mailbox.zig:27 Mailbox — the port holds the
/// memory's base and length where upstream holds the aligned slice; the
/// Mailbox is a VIEW, the caller's memory outliving it exactly as
/// upstream's slice does — the daemon's shm mapping or the fake's
/// allocation).
pub struct Mailbox {
    ptr: *mut u8,
    len: usize,
    pub(crate) req: usize,
    pub(crate) rep: usize,
}

// SAFETY: the Mailbox is a view over the caller's memory; moving it
// moves the pointer, not the memory. The walks' single-worker contracts
// stay with the caller, as upstream hands `*Mailbox` across threads the
// same way (the client, the service and the daemon-sim each take their
// own end).
unsafe impl Send for Mailbox {}

impl Mailbox {
    /// Adopt memory whose sizes word (request +256) the daemon or a
    /// fake already wrote (upstream mailbox.zig:34 fromMemory — the
    /// caller's slice; the caller's memory must outlive the Mailbox).
    pub fn from_memory(mem: &mut [u8]) -> Result<Mailbox, MailboxError> {
        if mem.len() < layout::SIZES + 16 {
            return Err(MailboxError::BadSizes);
        }
        let req = u64::from_le_bytes(
            mem[layout::SIZES..layout::SIZES + 8]
                .try_into()
                .expect("8 bytes"),
        );
        let rep = u64::from_le_bytes(
            mem[layout::SIZES + 8..layout::SIZES + 16]
                .try_into()
                .expect("8 bytes"),
        );
        if !layout::valid_half(req)
            || !layout::valid_half(rep)
            || req + rep > mem.len() as u64
        {
            return Err(MailboxError::BadSizes);
        }
        Ok(Mailbox {
            ptr: mem.as_mut_ptr(),
            len: mem.len(),
            req: req as usize,
            rep: rep as usize,
        })
    }

    /// Zeroed memory for a fake mailbox, the sizes word written as a
    /// daemon writes it (upstream mailbox.zig:204 allocFake — the
    /// port's Vec stands in for the anonymous mmap and the CALLER owns
    /// it, as upstream's caller munmaps; the Mailbox views it through
    /// from_memory).
    pub fn alloc_fake(req: usize, rep: usize) -> Vec<u8> {
        let mut mem = vec![0u8; req + rep];
        mem[layout::SIZES..layout::SIZES + 8].copy_from_slice(&(req as u64).to_le_bytes());
        mem[layout::SIZES + 8..layout::SIZES + 16].copy_from_slice(&(rep as u64).to_le_bytes());
        mem
    }

    /// The request half's payload area (upstream mailbox.zig:97
    /// requestPayload).
    pub fn request_payload(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.add(layout::CTRL), self.req - layout::CTRL) }
    }

    pub(crate) fn request_payload_mut(&mut self) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.add(layout::CTRL),
                self.req - layout::CTRL,
            )
        }
    }

    /// The reply half's payload area (upstream mailbox.zig:101
    /// replyPayload).
    pub fn reply_payload(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                self.ptr.add(self.req + layout::CTRL),
                self.rep - layout::CTRL,
            )
        }
    }

    pub(crate) fn reply_payload_mut(&mut self) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.add(self.req + layout::CTRL),
                self.rep - layout::CTRL,
            )
        }
    }

    /// A word's atomic cell at the mailbox's absolute offset (upstream
    /// mailbox.zig:93 wordAt — the raw pointer is the same view; the
    /// offset must leave room for the word).
    ///
    /// SAFETY: the mailbox's words are only ever written through these
    /// atomic cells (upstream's release/acquire discipline), so the
    /// shared read is sound; the memory outlives the Mailbox by the
    /// from_memory contract, and the mutable forms run under the
    /// caller's single-worker contract.
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn word_at(&self, offset: usize) -> &AtomicU64 {
        assert!(offset + 8 <= self.len, "the word is inside the memory");
        unsafe { &*(self.ptr.add(offset) as *const AtomicU64) }
    }

    /// The mutable word cell: the dlopen'd Library's Metal wrap tranche
    /// writes through it; the port's walks use the atomic cells.
    #[allow(dead_code, clippy::mut_from_ref)]
    pub(crate) fn word_at_mut(&self, offset: usize) -> &mut AtomicU64 {
        assert!(offset + 8 <= self.len, "the word is inside the memory");
        unsafe { &mut *(self.ptr.add(offset) as *mut AtomicU64) }
    }
}

/// An acquire load on the mailbox's word (the walks' direct reads).
fn load_word(mailbox: &Mailbox, offset: usize) -> u64 {
    mailbox.word_at(offset).load(Ordering::Acquire)
}

/// A release store on the mailbox's word (the tests' direct shape).
#[cfg(test)]
fn store_word(mailbox: &Mailbox, offset: usize, value: u64) {
    mailbox.word_at(offset).store(value, Ordering::Release);
}

/// The connect end's client: one call at a time, poisoned for good once
/// a published call fails (upstream mailbox.zig:107 Client — the port's
/// `&mut Mailbox`: one client per mailbox, and the call writes the
/// request half).
pub struct Client<'m> {
    mailbox: &'m mut Mailbox,
    seq: u32,
    generation: u64,
    pub timeout_ns: u64,
    poisoned: bool,
}

impl<'m> Client<'m> {
    /// The client's init: the link must be up with a generation, and no
    /// request may be orphaned (published but never answered) (upstream
    /// mailbox.zig:114 init).
    pub fn init(mailbox: &'m mut Mailbox, timeout_ns: u64) -> Result<Client<'m>, MailboxError> {
        let generation_now = load_word(mailbox, layout::GENERATION);
        if load_word(mailbox, layout::LINK_UP) != 1 || generation_now == 0 {
            return Err(MailboxError::LinkDown);
        }
        let old = layout::seq_of(load_word(mailbox, layout::REQUEST_WORD));
        let done = layout::seq_of(load_word(mailbox, mailbox.req + layout::DONE_WORD));
        if old != 0 && old != done {
            return Err(MailboxError::OrphanedRequest);
        }
        Ok(Client {
            mailbox,
            seq: old.max(done),
            generation: generation_now,
            timeout_ns,
            poisoned: false,
        })
    }

    fn alive(&self) -> bool {
        load_word(self.mailbox, layout::LINK_UP) == 1
            && load_word(self.mailbox, layout::GENERATION) == self.generation
    }

    /// Stage `payload`, publish its word and wait for the done word; the
    /// reply is valid until the next call (upstream mailbox.zig:127
    /// call — the poison on every failure but the producer's refusal).
    pub fn call(&mut self, payload: &[u8]) -> Result<&[u8], MailboxError> {
        if self.poisoned {
            return Err(MailboxError::Poisoned);
        }
        if payload.is_empty() || payload.len() > self.mailbox.req - layout::CTRL {
            return Err(MailboxError::TooLarge);
        }
        if !self.alive() {
            return Err(MailboxError::LinkDown);
        }
        if self.seq == u32::MAX {
            self.poisoned = true;
            return Err(MailboxError::SequenceExhausted);
        }
        self.seq += 1;
        self.mailbox.request_payload_mut()[..payload.len()].copy_from_slice(payload);
        if !self.alive() {
            return Err(MailboxError::LinkDown);
        }
        Native::store(
            self.mailbox.word_at(layout::REQUEST_WORD),
            layout::word(self.seq, payload.len() as u32),
        );
        match self.await_reply() {
            Ok(reply_len) => Ok(&self.mailbox.reply_payload()[..reply_len]),
            Err(err) => {
                // the producer's REFUSED answer is a clean no; everything
                // else poisons the client for good
                self.poisoned = err != MailboxError::Refused;
                Err(err)
            }
        }
    }

    /// The done word's wait (upstream mailbox.zig:141 awaitReply — the
    /// liveness checks, the deadline, the library's 50 µs spin steps in
    /// 5 ms slices, the refused/over-large replies).
    fn await_reply(&self) -> Result<usize, MailboxError> {
        let deadline = words::now_ns() + self.timeout_ns;
        let done = self.mailbox.req + layout::DONE_WORD;
        loop {
            if !self.alive() {
                return Err(MailboxError::LinkLost);
            }
            let now = words::now_ns();
            if now >= deadline {
                return Err(MailboxError::Timeout);
            }
            let w = Native::wait(
                self.mailbox.word_at(done),
                self.seq,
                true,
                50_000,
                (deadline - now).min(5 * 1_000_000),
            );
            if w == 0 {
                continue;
            }
            if !self.alive() {
                return Err(MailboxError::LinkLost);
            }
            let len = layout::len_of(w);
            if len == 0 {
                return Err(MailboxError::Refused);
            }
            if len as usize > self.mailbox.rep - layout::CTRL {
                return Err(MailboxError::BadReply);
            }
            return Ok(len as usize);
        }
    }
}

/// A request as it landed in the service's request half (upstream
/// mailbox.zig:158 Request — the payload copied out, valid until the
/// service replies).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub seq: u32,
    pub payload: Vec<u8>,
}

/// The listen end's service: requests land in the request half, replies
/// leave from the reply half (upstream mailbox.zig:162 Service — the
/// port's `&mut Mailbox`: one service per mailbox, its writes under the
/// caller's single-service contract).
pub struct Service<'m> {
    mailbox: &'m mut Mailbox,
    last: u32,
}

impl<'m> Service<'m> {
    /// A request left from an earlier service is not for this one
    /// (upstream mailbox.zig:167 init — the last sequence read once).
    pub fn init(mailbox: &'m mut Mailbox) -> Service<'m> {
        let last = layout::seq_of(load_word(mailbox, layout::REQUEST_WORD));
        Service { mailbox, last }
    }

    /// The next request after `last`, or None at the timeout (upstream
    /// mailbox.zig:170 next — the not-equal wait, the size gate).
    pub fn next(&mut self, timeout_ns: u64) -> Result<Option<Request>, MailboxError> {
        let w = Native::wait(
            self.mailbox.word_at(layout::REQUEST_WORD),
            self.last,
            false,
            100_000,
            timeout_ns,
        );
        if w == 0 {
            return Ok(None);
        }
        let len = layout::len_of(w);
        if len as usize > self.mailbox.req - layout::CTRL {
            return Err(MailboxError::TooLarge);
        }
        self.last = layout::seq_of(w);
        // the payload copies out: the request half is rewritten by the
        // client's next call (upstream's contract: the payload is valid
        // until the service replies — the port's copy is its shape)
        Ok(Some(Request {
            seq: self.last,
            payload: self.mailbox.request_payload()[..len as usize].to_vec(),
        }))
    }

    /// The reply area the service fills (upstream mailbox.zig:179
    /// replyArea).
    pub fn reply_area(&mut self) -> &mut [u8] {
        self.mailbox.reply_payload_mut()
    }

    /// Hand the first `len` bytes of the reply area to the daemon as the
    /// answer to `seq` (upstream mailbox.zig:182 publish).
    pub fn publish(&mut self, seq: u32, len: usize) -> Result<(), MailboxError> {
        if len > self.mailbox.rep - layout::CTRL {
            return Err(MailboxError::TooLarge);
        }
        Native::store(
            self.mailbox
                .word_at(self.mailbox.req + layout::STAGED_WORD),
            layout::word(seq, len as u32),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mailbox_reads_its_halves_from_the_sizes_word() {
        // upstream mailbox.zig:230's test
        let mut mem = Mailbox::alloc_fake(layout::SEGMENT, 2 * layout::SEGMENT);
        let mbox = Mailbox::from_memory(&mut mem).unwrap();
        assert_eq!(mbox.req, layout::SEGMENT);
        assert_eq!(mbox.rep, 2 * layout::SEGMENT);
        assert_eq!(mbox.request_payload().len(), layout::SEGMENT - layout::CTRL);
        assert_eq!(mbox.reply_payload().len(), 2 * layout::SEGMENT - layout::CTRL);
        // a sizes word past the memory refuses
        let mut bad_mem = Mailbox::alloc_fake(layout::SEGMENT, 2 * layout::SEGMENT);
        bad_mem[layout::SIZES..layout::SIZES + 8]
            .copy_from_slice(&(3u64 * 1024 * 1024).to_le_bytes());
        assert!(matches!(
            Mailbox::from_memory(&mut bad_mem),
            Err(MailboxError::BadSizes)
        ));
    }

    #[test]
    fn a_client_refuses_a_link_that_is_down_or_has_an_orphaned_request() {
        // upstream mailbox.zig:242's test
        let mut mem = Mailbox::alloc_fake(layout::SEGMENT, layout::SEGMENT);
        let mut mbox = Mailbox::from_memory(&mut mem).unwrap();
        assert!(matches!(
            Client::init(&mut mbox, 1_000_000_000),
            Err(MailboxError::LinkDown)
        ));
        store_word(&mbox, layout::LINK_UP, 1);
        store_word(&mbox, layout::GENERATION, 1);
        store_word(&mbox, layout::REQUEST_WORD, layout::word(4, 10));
        assert!(matches!(
            Client::init(&mut mbox, 1_000_000_000),
            Err(MailboxError::OrphanedRequest)
        ));
        store_word(&mbox, mbox.req + layout::DONE_WORD, layout::word(4, 3));
        let client = Client::init(&mut mbox, 1_000_000_000).unwrap();
        assert_eq!(client.seq, 4);
    }

    #[test]
    fn a_service_skips_the_request_an_earlier_service_left_and_stages_its_reply_word() {
        // upstream mailbox.zig:256's test — the service and the test's
        // writes alias the same mailbox through raw pointers (the
        // single-service discipline)
        let mut mem = Mailbox::alloc_fake(layout::SEGMENT, layout::SEGMENT);
        let mut mbox = Mailbox::from_memory(&mut mem).unwrap();
        store_word(&mbox, layout::REQUEST_WORD, layout::word(3, 4));
        let mbox_ptr: *mut Mailbox = &mut mbox;
        // the earlier service's request: seq 3 is already consumed, the
        // init's `last` skips it
        let mut s = Service::init(unsafe { &mut *mbox_ptr });
        assert_eq!(s.next(1_000_000).unwrap(), None);
        // the next request lands in the request half, the word published
        // through the alias
        unsafe {
            (*mbox_ptr).request_payload_mut()[..5].copy_from_slice(b"hello");
            Native::store(
                (*mbox_ptr).word_at(layout::REQUEST_WORD),
                layout::word(4, 5),
            );
        }
        let r = s.next(1_000_000_000).unwrap().expect("the request lands");
        assert_eq!(r.seq, 4);
        assert_eq!(r.payload, b"hello");
        // the reply: the area filled through the alias, the staged word
        // published through the service
        unsafe {
            (*mbox_ptr).reply_payload_mut()[..5].copy_from_slice(b"world");
        }
        s.publish(r.seq, 5).unwrap();
        assert_eq!(
            load_word(unsafe { &*mbox_ptr }, mbox.req + layout::STAGED_WORD),
            layout::word(4, 5)
        );
    }
}
