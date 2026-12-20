//! The expert-parallel pair's control protocol over a link's window:
//! identities, requests and stop decisions, each acked (port of
//! `zig/src/families/glm/ep_control.zig`, 388 lines).
//!
//! The two Macs' windows carry the protocol's words at fixed offsets:
//! each side writes the peer's window through the Rdma walks and reads
//! its own window where the peer's signals land. Every word is acked by
//! step, so a cancelled request is never overwritten and a skipped one
//! is refused (upstream ep_control.zig:8-21's region layout).

use tensorfold_fabric::rdma::{Rdma, RdmaError};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const PAGE: usize = 16384;
// Words in the control region (this Mac's window; each written by the peer).
const HELLO: usize = 0; // u64: the peer's identity has landed
const CTRL: usize = 8; // u64 by step parity: rank 0's decision at step s, (s << 1) | quit
const CTRL_ACK: usize = 24; // u64, at rank 0: the last step rank 1 has read
const REQ_FLAG: usize = 32; // u64, at rank 1: rank 0's last request
const REQ_ACK: usize = 40; // u64, at rank 0: the last request rank 1 has copied out
const BYE: usize = 48; // u64, at rank 1: rank 0 has closed
const REPLY: usize = 56; // u64, at rank 0: rank 1's result of the last command, (command << 1) | ok
const REPLY_VALUE: usize = 128; // u64 payload published before the command reply signal
const IDENT: usize = 64; // the peer's Identity
const REQ: usize = PAGE; // the request: a 64-byte head, then the prompt's tokens
/// The request region's token capacity (upstream ep_control.zig:18).
pub const REQ_TOKENS: usize = 262144;
/// The request's end-token capacity (upstream ep_control.zig:19).
pub const MAX_EOS: usize = 11;

/// The control region's bytes (page-aligned; upstream ep_control.zig:21 —
/// the request head, then the tokens rounded up to the page).
pub const BYTES: usize = REQ + (64 + 4 * REQ_TOKENS).div_ceil(PAGE) * PAGE;

/// The protocol's errors (upstream's `error.Ep*` set plus the Rdma walks').
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlError {
    /// a local stop or the peer's goodbye ended the wait
    Closed,
    /// the peer runs another layer subset, model or cap (both refuse)
    IdentityMismatch,
    /// a skipped request or step: the peer's flag jumped past the expected count
    OutOfStep,
    /// the request's prompt or eos does not fit the region, or a lane command with kind 0
    RequestTooLarge,
    /// the link's failure bit is set: every wait ends
    LinkFailed,
    /// the peer was silent past the wait's limit
    PeerSilent,
    /// the Rdma walk beneath the protocol failed
    Rdma(RdmaError),
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            ControlError::Closed => "EpClosed",
            ControlError::IdentityMismatch => "EpIdentityMismatch",
            ControlError::OutOfStep => "EpOutOfStep",
            ControlError::RequestTooLarge => "EpRequestTooLarge",
            ControlError::LinkFailed => "EpLinkFailed",
            ControlError::PeerSilent => "EpPeerSilent",
            ControlError::Rdma(e) => return write!(f, "{e}"),
        };
        f.write_str(name)
    }
}

impl std::error::Error for ControlError {}

impl From<RdmaError> for ControlError {
    fn from(e: RdmaError) -> Self {
        ControlError::Rdma(e)
    }
}

pub type Result<T> = std::result::Result<T, ControlError>;

/// What a rank runs; the pair works only when both agree on all but their
/// expert ranges, which must tile [0, experts) (upstream ep_control.zig:24
/// Identity — a 64-byte window record, the magic "GLME" and version 2).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    magic: u32,
    version: u32,
    layers: u32,
    run: u32,
    mtp: u32,
    experts: u32,
    own_lo: u32,
    own_hi: u32,
    cap: u32,
    pad: u32,
    /// the checkpoint's config and weight index, hashed
    model: u64,
    rest: [u8; 16],
}

impl Identity {
    /// The record's defaults (upstream's field defaults: the magic, the
    /// version, and the zero padding; the eight builder args are the
    /// record's own fields).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layers: u32,
        run: u32,
        mtp: u32,
        experts: u32,
        own_lo: u32,
        own_hi: u32,
        cap: u32,
        model: u64,
    ) -> Identity {
        Identity {
            magic: 0x474c4d45, // "GLME"
            version: 2,
            layers,
            run,
            mtp,
            experts,
            own_lo,
            own_hi,
            cap,
            pad: 0,
            model,
            rest: [0; 16],
        }
    }

    /// The half's low end (the Ep's `own` reads it).
    pub fn own_lo(&self) -> u32 {
        self.own_lo
    }

    /// The half's high end.
    pub fn own_hi(&self) -> u32 {
        self.own_hi
    }

    /// The rest bytes' write (the engine's by-rows, tp and learn flags —
    /// upstream engine.zig:203-205's rest[0..3]).
    pub fn set_rest(&mut self, i: usize, v: u8) {
        self.rest[i] = v;
    }

    /// All but the expert ranges must match, and the ranges must tile
    /// [0, experts) with both halves non-empty (upstream
    /// ep_control.zig:38 compatible).
    pub fn compatible(&self, b: &Identity) -> bool {
        let a = self;
        let same = a.magic == b.magic
            && a.version == b.version
            && a.layers == b.layers
            && a.run == b.run
            && a.mtp == b.mtp
            && a.experts == b.experts
            && a.cap == b.cap
            && a.model == b.model
            && a.rest == b.rest;
        let tile = (a.own_lo == 0 && a.own_hi == b.own_lo && b.own_hi == a.experts)
            || (b.own_lo == 0 && b.own_hi == a.own_lo && a.own_hi == a.experts);
        same && tile && a.own_lo < a.own_hi && b.own_lo < b.own_hi
    }

    /// The 64 window bytes (upstream's std.mem.asBytes; the record is
    /// repr(C), size 64, and the window stores it little-endian).
    fn as_bytes(&self) -> &[u8; 64] {
        const _: () = assert!(size_of::<Identity>() == 64);
        unsafe { &*(self as *const Identity as *const [u8; 64]) }
    }
}

/// What rank 0 hands over: a request rank 1 runs in step, or a lane
/// command (its kind, never 0, and its words) (upstream
/// ep_control.zig:54 Command; the port's slices borrow the Control's
/// copy-out buffers instead of upstream's allocator-backed slices).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command<'a> {
    Request(Request<'a>),
    Lanes { kind: u32, words: &'a [u32] },
}

/// A request's head and its tokens (upstream ep_control.zig:51 Request —
/// rank 0 hands it over, rank 1 reads it out of its copy-out buffers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request<'a> {
    pub max_tokens: usize,
    pub depth: usize,
    pub eos: &'a [u32],
    pub prompt: &'a [u32],
}

/// The host clock in mach ticks — Apple CPUs tick at 24 MHz, upstream's
/// `std.c.mach_absolute_time` (the port's engine.rs:162 walks the same
/// call; the non-mac build ticks in nanos since the first call, whose
/// scale only the wait limit's own constant shares).
#[cfg(target_os = "macos")]
pub(crate) fn ticks() -> u64 {
    // Safety: mach_absolute_time is thread-safe (deprecated for the mach2
    // crate; the port keeps the libc symbol upstream calls — the
    // engine.rs:167 walk cites the same).
    #[allow(deprecated)]
    unsafe { libc::mach_absolute_time() }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn ticks() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static T0: OnceLock<Instant> = OnceLock::new();
    // The wait limits count 24 MHz ticks (mach_absolute_time on Apple CPUs):
    // scale nanoseconds to that unit so their durations are the same here.
    (T0.get_or_init(Instant::now).elapsed().as_nanos() * 24 / 1000) as u64
}

/// The pair's control state over one Rdma endpoint (upstream
/// ep_control.zig:60 Control).
pub struct Control {
    rank: u32,
    peer: u32,
    /// the pair's Rdma end (upstream ep_control.zig:63 `rd: Rdma` — a
    /// value aliasing the link, one endpoint shared by the Ep and this
    /// Control; the port's erased pointer keeps that single-endpoint
    /// shape, the owner freeing it)
    rd: *mut dyn Rdma,
    /// the control region's offset in the window
    base: usize,
    /// steps agreed so far (the same count on both Macs)
    step: u64,
    /// requests handed over so far
    req: u64,
    /// rank 1: the request's end tokens, copied out of the window
    eos: [u32; MAX_EOS],
    /// rank 1: the request's prompt, copied out of the window
    prompt: Box<[u32; REQ_TOKENS]>,
    /// a local close: every wait ends
    stop: AtomicBool,
    /// the link's failure bit: every wait ends (upstream holds
    /// `*const std.atomic.Value(bool)` — the bit lives in the link's
    /// owner beside this Control; the pointer is read atomically alone
    /// and stays valid for the Control's life, as upstream's does)
    failed: *const AtomicBool,
    /// ticks a wait for the peer may take (30 s) before the peer counts as silent
    limit: u64,
}

// Safety: the erased Rdma points at the owner's endpoint, alive for the
// Control's life (the Ep's field or the test Pair's boxed end); the
// Control moves between threads only whole (the tests hand rank 1's
// Control to its thread), and the failed pointer targets the owner's
// AtomicBool, alive and read-only through the Control's life.
unsafe impl Send for Control {}

impl Control {
    /// The rank's Control over `rd`'s window at `base` (upstream
    /// ep_control.zig:73 init — the prompt buffer is the port's boxed
    /// array where upstream allocates REQ_TOKENS words; `rd` aliases the
    /// owner's endpoint).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // the erased Rdma aliases the owner's endpoint for the Control's life (the Send note below); upstream's value param is the same alias
    pub fn init(rd: *mut dyn Rdma, base: usize, failed: *const AtomicBool) -> Control {
        let r = unsafe { (*rd).rank() };
        Control {
            rank: r,
            peer: 1 - r,
            rd,
            base,
            step: 0,
            req: 0,
            eos: [0; MAX_EOS],
            prompt: Box::new([0; REQ_TOKENS]),
            stop: AtomicBool::new(false),
            failed,
            limit: 30 * 24_000_000,
        }
    }

    /// This Mac's word at `off`, where the peer's writes land (upstream
    /// ep_control.zig:82 word). SAFETY: the Rdma's window pages are
    /// registered memory, stable and 8-aligned for the endpoint's life
    /// (the fake's Vec never reallocates after init; the MCDMA's
    /// registration holds the pages), and every protocol offset is a
    /// multiple of 8; the loads are atomic (upstream's @atomicLoad
    /// acquire).
    fn word(&self, off: usize) -> &AtomicU64 {
        let w = unsafe { (*self.rd).window() };
        debug_assert_eq!((self.base + off) % 8, 0);
        unsafe { &*(w.as_ptr().add(self.base + off) as *const AtomicU64) }
    }

    /// Wait until this Mac's word at `off` reaches `value`; null when
    /// closed (a local stop, the peer's goodbye) (upstream
    /// ep_control.zig:87 reach — the spin with a 50 µs backoff past
    /// 100_000 spins, the failure bit and the bounded tick limit).
    fn reach(&mut self, off: usize, value: u64, bounded: bool) -> Result<Option<u64>> {
        let t0 = ticks();
        let mut spins: usize = 0;
        loop {
            let v = self.word(off).load(Ordering::Acquire);
            if v >= value {
                return Ok(Some(v));
            }
            if self.stop.load(Ordering::Acquire) {
                return Ok(None);
            }
            if self.rank == 1 && self.word(BYE).load(Ordering::Acquire) != 0 {
                return Ok(None);
            }
            if unsafe { (*self.failed).load(Ordering::Acquire) } {
                return Err(ControlError::LinkFailed);
            }
            if bounded && ticks() - t0 > self.limit {
                return Err(ControlError::PeerSilent);
            }
            spins += 1;
            if spins > 100_000 {
                // a long wait: back off
                std::thread::sleep(std::time::Duration::from_nanos(50_000));
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// Send this Mac's identity, wait for the peer's, and refuse a peer
    /// that runs something else (both Macs refuse) (upstream
    /// ep_control.zig:106 hello).
    pub fn hello(&mut self, me: Identity) -> Result<Identity> {
        unsafe {
            (*self.rd).write2_signal(
                self.peer,
                self.base + IDENT,
                me.as_bytes(),
                &[],
                self.base + HELLO,
                1,
            )
        }?;
        if self.reach(HELLO, 1, true)?.is_none() {
            return Err(ControlError::Closed);
        }
        let w = unsafe { (*self.rd).window() };
        // SAFETY: the region is 8-aligned registered memory (word()'s
        // note); the peer wrote a whole Identity before the HELLO signal.
        let peer: &Identity = unsafe {
            &*(w.as_ptr().add(self.base + IDENT) as *const Identity)
        };
        if !me.compatible(peer) {
            eprintln!(
                "expert parallel: this Mac runs {me:?}, the peer {peer:?}"
            );
            return Err(ControlError::IdentityMismatch);
        }
        Ok(*peer)
    }

    /// A step both Macs take in order: rank 0's stop decision, read and
    /// acknowledged by rank 1 before its parity word is reused (upstream
    /// ep_control.zig:118 agree).
    pub fn agree(&mut self, quit: bool) -> Result<bool> {
        self.step += 1;
        let at = CTRL + 8 * (self.step % 2) as usize;
        if self.rank == 0 {
            if self.step > 2 && self.reach(CTRL_ACK, self.step - 2, true)?.is_none() {
                return Err(ControlError::Closed);
            }
            unsafe {
                (*self.rd).signal(self.peer, self.base + at, (self.step << 1) | quit as u64)
            }?;
            return Ok(quit);
        }
        let v = match self.reach(at, self.step << 1, true)? {
            Some(v) => v,
            None => return Err(ControlError::Closed),
        };
        if v >> 1 != self.step {
            return Err(ControlError::OutOfStep);
        }
        unsafe { (*self.rd).signal(self.peer, self.base + CTRL_ACK, self.step) }?;
        Ok(v & 1 != 0)
    }

    /// Rank 0: the next request, once rank 1 has copied out the one
    /// before (upstream ep_control.zig:133 sendRequest — the 64-byte
    /// head, then the prompt's tokens, then the flag's step).
    pub fn send_request(&mut self, r: &Request<'_>) -> Result<()> {
        if r.prompt.len() > REQ_TOKENS || r.eos.len() > MAX_EOS {
            return Err(ControlError::RequestTooLarge);
        }
        if self.req > 0 && self.reach(REQ_ACK, self.req, true)?.is_none() {
            return Err(ControlError::Closed);
        }
        let mut head = [0u32; 16];
        head[0] = r.max_tokens as u32;
        head[1] = r.depth as u32;
        head[2] = r.prompt.len() as u32;
        head[3] = r.eos.len() as u32;
        head[4..4 + r.eos.len()].copy_from_slice(r.eos);
        self.req += 1;
        let req = self.req;
        let base = self.base;
        unsafe {
            (*self.rd).write2_signal(
                self.peer,
                base + REQ,
                prompt_bytes(&head),
                prompt_bytes(r.prompt),
                base + REQ_FLAG,
                req,
            )
        }?;
        Ok(())
    }

    /// Rank 0: a lane command (kind > 0) in the request region, once
    /// rank 1 has copied out the one before (upstream
    /// ep_control.zig:147 sendCommand — the words ride the tokens'
    /// region; head`[15]` is the kind, head`[2]` the word count).
    pub fn send_command(&mut self, kind: u32, words: &[u32]) -> Result<()> {
        if kind == 0 || words.len() > REQ_TOKENS {
            return Err(ControlError::RequestTooLarge);
        }
        if self.req > 0 && self.reach(REQ_ACK, self.req, true)?.is_none() {
            return Err(ControlError::Closed);
        }
        let mut head = [0u32; 16];
        head[2] = words.len() as u32;
        head[15] = kind;
        self.req += 1;
        let req = self.req;
        let base = self.base;
        unsafe {
            (*self.rd).write2_signal(
                self.peer,
                base + REQ,
                prompt_bytes(&head),
                prompt_bytes(words),
                base + REQ_FLAG,
                req,
            )
        }?;
        Ok(())
    }

    /// Rank 1: rank 0's next request or command, copied out and acked;
    /// null once closed; a skipped one is refused (upstream
    /// ep_control.zig:158 waitCommand — the port's Command borrows this
    /// Control's copy-out buffers, where upstream's slices borrow the
    /// allocator's).
    pub fn wait_command(&mut self) -> Result<Option<Command<'_>>> {
        let v = match self.reach(REQ_FLAG, self.req + 1, false)? {
            Some(v) => v,
            None => return Ok(None),
        };
        if v != self.req + 1 {
            return Err(ControlError::OutOfStep);
        }
        self.req = v;
        let w = unsafe { (*self.rd).window() };
        // SAFETY: the region is 8-aligned registered memory (word()'s
        // note); the head is 64 bytes at REQ, the tokens follow, and the
        // REQ_FLAG signal ordered both before they became visible.
        let (head, tokens): (&[u32; 16], &[u32]) = unsafe {
            let at = w.as_ptr().add(self.base + REQ);
            (
                &*(at as *const [u32; 16]),
                std::slice::from_raw_parts(at.add(64) as *const u32, REQ_TOKENS),
            )
        };
        let n = (head[2] as usize).min(REQ_TOKENS);
        self.prompt[..n].copy_from_slice(&tokens[..n]);
        let out: Command<'_> = if head[15] != 0 {
            Command::Lanes {
                kind: head[15],
                words: &self.prompt[..n],
            }
        } else {
            let n_eos = (head[3] as usize).min(MAX_EOS);
            self.eos[..n_eos].copy_from_slice(&head[4..4 + n_eos]);
            Command::Request(Request {
                max_tokens: head[0] as usize,
                depth: head[1] as usize,
                eos: &self.eos[..n_eos],
                prompt: &self.prompt[..n],
            })
        };
        unsafe { (*self.rd).signal(self.peer, self.base + REQ_ACK, self.req) }?;
        Ok(Some(out))
    }

    /// Rank 1: the result of the command just taken (a learned state
    /// written or read), for rank 0's `wait_reply` (upstream
    /// ep_control.zig:176 reply).
    pub fn reply(&mut self, ok: bool) -> Result<()> {
        unsafe {
            (*self.rd).signal(self.peer, self.base + REPLY, (self.req << 1) | ok as u64)
        }?;
        Ok(())
    }

    /// The command reply's 64-bit payload, published before the REPLY
    /// signal (upstream ep_control.zig:180 replyValue).
    pub fn reply_value(&mut self, value: u64) -> Result<()> {
        unsafe {
            (*self.rd).write2_signal(
                self.peer,
                self.base + REPLY_VALUE,
                &value.to_le_bytes(),
                &[],
                self.base + REPLY,
                (self.req << 1) | 1,
            )
        }?;
        Ok(())
    }

    /// Rank 0: the payload of the reply just due (upstream
    /// ep_control.zig:183 waitReplyValue — a reply that never came is
    /// out of step).
    pub fn wait_reply_value(&mut self) -> Result<u64> {
        match self.wait_reply_optional()? {
            Some(v) => Ok(v),
            None => Err(ControlError::OutOfStep),
        }
    }

    pub fn wait_reply_optional(&mut self) -> Result<Option<u64>> {
        if !self.wait_reply()? {
            return Ok(None);
        }
        Ok(Some(self.word(REPLY_VALUE).load(Ordering::Acquire)))
    }

    /// Rank 0: whether rank 1 carried out the last command sent
    /// (upstream ep_control.zig:192 waitReply).
    pub fn wait_reply(&mut self) -> Result<bool> {
        let v = match self.reach(REPLY, self.req << 1, true)? {
            Some(v) => v,
            None => return Err(ControlError::Closed),
        };
        if v >> 1 != self.req {
            return Err(ControlError::OutOfStep);
        }
        Ok(v & 1 != 0)
    }

    /// Rank 1: rank 0's next request; null once closed; a command in
    /// its place is refused (upstream ep_control.zig:199 waitRequest).
    pub fn wait_request(&mut self) -> Result<Option<Request<'_>>> {
        match self.wait_command()? {
            None => Ok(None),
            Some(Command::Request(r)) => Ok(Some(r)),
            Some(Command::Lanes { .. }) => Err(ControlError::OutOfStep),
        }
    }

    /// Rank 0 closing: rank 1's waits end (upstream ep_control.zig:207
    /// bye — a rank 0 walk failure is swallowed).
    pub fn bye(&mut self) {
        if self.rank == 0 {
            let _ = unsafe { (*self.rd).signal(self.peer, self.base + BYE, 1) };
        }
    }
}

/// The tokens' window bytes (upstream's std.mem.sliceAsBytes of the u32
/// slice — little-endian, as the fake's writes land and the reads take).
fn prompt_bytes(tokens: &[u32]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 4)
    }
}

#[cfg(test)]
mod fake_pair {
// Fake-transport tests: both ranks' Controls on one fabric fake cluster,
// rank 1 held back where the protocol must wait (upstream
// ep_control.zig:212's Pair — the port's rank 1 Control moves into its
// thread whole, where upstream shares it through a pointer).

use crate::ep_control::{Command, Control, ControlError, Identity, Request, Result, BYTES, CTRL, REQ_FLAG};
use tensorfold_fabric::fake::{self as fake_fabric, Mode};
use tensorfold_fabric::rdma::Rdma;
use std::sync::atomic::{AtomicBool, Ordering};

struct Pair {
    cluster: std::sync::Arc<fake_fabric::Cluster>,
    failed: AtomicBool,
    /// the two boxed ends (upstream's Endpoint values; the Controls
    /// alias them through the erased pointers)
    ends: Vec<Box<dyn Rdma>>,
    c: [Option<Control>; 2],
}

impl Pair {
    /// The pair heap-allocated (upstream's `gpa.create(Pair)`): the
    /// failed bit's address must be stable before the Controls take
    /// their pointers to it.
    fn init() -> Box<Pair> {
        let cluster = std::sync::Arc::new(fake_fabric::Cluster::init(
            2,
            BYTES,
            Mode::Immediate,
            None,
        ));
        let mut p = Box::new(Pair {
            cluster,
            failed: AtomicBool::new(false),
            ends: Vec::new(),
            c: [None, None],
        });
        for r in 0..2u32 {
            let mut end: Box<dyn Rdma> = Box::new(p.cluster.endpoint(r));
            let ptr: *mut dyn Rdma = &mut *end;
            p.ends.push(end);
            p.c[r as usize] = Some(Control::init(ptr, 0, &p.failed));
        }
        for c in p.c.iter_mut().flatten() {
            c.limit = 24_000_000; // 1 s in tests
        }
        p
    }
}

fn ident(lo: u32, hi: u32) -> Identity {
    Identity::new(45, 45, 1, 288, lo, hi, 8256, 0x1234)
}

#[test]
fn identities_the_halves_tile_the_experts_and_everything_else_matches() {
    // upstream ep_control.zig:238's test
    assert!(ident(0, 144).compatible(&ident(144, 288)));
    assert!(ident(144, 288).compatible(&ident(0, 144)));
    assert!(!ident(0, 144).compatible(&ident(0, 144)));
    assert!(!ident(0, 144).compatible(&ident(100, 288)));
    let mut other = ident(144, 288);
    other.run = 8;
    assert!(!ident(0, 144).compatible(&other));
    let mut other = ident(144, 288);
    other.cap = 4160;
    assert!(!ident(0, 144).compatible(&other));
}

#[test]
fn hello_refuses_a_peer_that_runs_another_layer_subset_on_both_ranks() {
    // upstream ep_control.zig:251's test
    let mut p = Pair::init();
    let mut one = ident(144, 288);
    one.run = 8;
    let mut c1 = p.c[1].take().unwrap();
    let th = std::thread::spawn(move || c1.hello(one).err());
    let e0 = p.c[0].as_mut().unwrap().hello(ident(0, 144)).err();
    let e1 = th.join().unwrap();
    assert_eq!(e0, Some(ControlError::IdentityMismatch));
    assert_eq!(e1, Some(ControlError::IdentityMismatch));
}

#[test]
fn early_cancels_rank_0_waits_for_rank_1s_acks_nothing_is_overwritten_or_skipped() {
    // upstream ep_control.zig:275's test — three requests cancelled at
    // their first step, then one that runs three steps
    let mut p = Pair::init();
    let prompts: [[u32; 3]; 4] = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]];
    let c0 = p.c[0].take().unwrap();
    let th = std::thread::spawn(move || {
        let mut c = c0;
        for (i, pr) in prompts.iter().enumerate() {
            let r = Request {
                max_tokens: 8,
                depth: 3,
                eos: &[7, 9],
                prompt: pr,
            };
            if let Err(e) = c.send_request(&r) {
                return (c, Some(e));
            }
            let steps = if i < 3 { 1 } else { 3 };
            for s in 0..steps {
                if let Err(e) = c.agree(i < 3 || s == 2) {
                    return (c, Some(e));
                }
            }
        }
        (c, None)
    });
    std::thread::sleep(std::time::Duration::from_millis(200)); // rank 1 held back while rank 0 runs ahead
    for (i, pr) in prompts.iter().enumerate() {
        let r = p.c[1].as_mut().unwrap().wait_request().unwrap().unwrap();
        assert_eq!(r.prompt, &pr[..]);
        assert_eq!(r.eos, &[7, 9]);
        let steps = if i < 3 { 1 } else { 3 };
        for s in 0..steps {
            assert_eq!(i < 3 || s == 2, p.c[1].as_mut().unwrap().agree(false).unwrap());
        }
    }
    let (mut c0, err) = th.join().unwrap();
    assert_eq!(err, None);
    c0.bye();
    assert!(p.c[1].as_mut().unwrap().wait_request().unwrap().is_none()); // the goodbye ends rank 1's wait
}

#[test]
fn lane_commands_and_requests_arrive_in_order_each_word_intact() {
    // upstream ep_control.zig:313's test
    let mut p = Pair::init();
    let c0 = p.c[0].take().unwrap();
    let th = std::thread::spawn(move || {
        let mut c = c0;
        let out = (|| -> Result<()> {
            c.send_command(3, &[7, 8, 9])?;
            c.send_request(&Request {
                max_tokens: 4,
                depth: 2,
                eos: &[5],
                prompt: &[1, 2],
            })?;
            c.send_command(6, &[])?;
            Ok(())
        })();
        (c, out)
    });
    let a = p.c[1].as_mut().unwrap().wait_command().unwrap().unwrap();
    match a {
        Command::Lanes { kind, words } => {
            assert_eq!(kind, 3);
            assert_eq!(words, &[7, 8, 9]);
        }
        _ => panic!("the first handover is the lane command"),
    }
    let r = p.c[1].as_mut().unwrap().wait_command().unwrap().unwrap();
    match r {
        Command::Request(r) => {
            assert_eq!(r.prompt, &[1, 2]);
            assert_eq!(r.eos, &[5]);
        }
        _ => panic!("the second handover is the request"),
    }
    assert!(p.c[1].as_mut().unwrap().wait_request().is_err()); // a command where a request was due
    let (mut c0, out) = th.join().unwrap();
    assert_eq!(out, Ok(()));
    assert_eq!(
        c0.send_command(0, &[]).err(),
        Some(ControlError::RequestTooLarge)
    );
}

#[test]
fn a_skipped_request_or_step_is_refused_and_a_dead_link_ends_a_wait() {
    // upstream ep_control.zig:342's test — the window's words poked
    // where the peer would have written them (SAFETY: the cluster is
    // quiescent; the windows are the stable registered pages the
    // endpoints see, and every offset is 8-aligned)
    let mut p = Pair::init();
    let ep = p.cluster.endpoint(1);
    let at = ep.window().as_ptr() as *mut u8;
    unsafe {
        (at.add(REQ_FLAG) as *mut u64).write_volatile(2); // request 2 landed where 1 was expected
    }
    assert_eq!(
        p.c[1].as_mut().unwrap().wait_request().err(),
        Some(ControlError::OutOfStep)
    );
    unsafe {
        (at.add(CTRL + 8) as *mut u64).write_volatile((3 << 1) | 1); // step 3 in step 1's word
    }
    assert_eq!(
        p.c[1].as_mut().unwrap().agree(false).err(),
        Some(ControlError::OutOfStep)
    );
}

#[test]
fn a_dead_link_or_a_local_close_ends_a_wait_at_once() {
    // upstream ep_control.zig:353's test
    let mut p = Pair::init();
    p.failed.store(true, Ordering::Release);
    assert_eq!(
        p.c[1].as_mut().unwrap().agree(false).err(),
        Some(ControlError::LinkFailed) // step 1 never comes
    );
    p.failed.store(false, Ordering::Release);
    p.c[1].as_mut().unwrap().stop.store(true, Ordering::Release);
    assert!(p.c[1].as_mut().unwrap().wait_request().unwrap().is_none());
}

#[test]
fn disk_replies_publish_their_full_64_bit_value_under_the_matching_command_sequence() {
    // upstream ep_control.zig:364's test
    let mut p = Pair::init();
    let c0 = p.c[0].take().unwrap();
    let th = std::thread::spawn(move || {
        let mut c = c0;
        c.send_command(19, &[1, 2, 3])?;
        let got = c.wait_reply_value()?;
        if got != 0x1234_5678_9abc_def0 {
            return Err(ControlError::PeerSilent); // upstream's error.BadDiskReply stand-in
        }
        Ok(())
    });
    p.c[1].as_mut().unwrap().wait_command().unwrap().unwrap();
    p.c[1].as_mut().unwrap().reply_value(0x1234_5678_9abc_def0).unwrap();
    assert_eq!(th.join().unwrap(), Ok(()));
}
}
