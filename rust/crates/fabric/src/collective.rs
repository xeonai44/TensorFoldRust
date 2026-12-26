//! Lockstep collectives over one-sided writes: per peer one chunk write,
//! then a flag word (`step << 32 | bytes`); no atomics.
//!
//! Port of `zig/src/fabric/collective.zig` (258 lines). The `Channel`
//! serves every rank in lockstep (post then complete), the `Pipe` one
//! direction of a pipeline link (a flag per slot, a credit word the
//! receiver returns, two slots), and the walks ride them: barrier,
//! broadcast, all-reduce (fp32 sums in rank order, the same bits on
//! every rank), all-to-all and gather.

use crate::rdma::{Rdma, RdmaError};
use crate::words;

/// The collectives' failures (upstream collective.zig:7's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveError {
    TooLarge,
    Outstanding,
    PeerTimeout,
    Stale,
    Rdma(RdmaError),
}

impl From<RdmaError> for CollectiveError {
    fn from(e: RdmaError) -> CollectiveError {
        CollectiveError::Rdma(e)
    }
}

impl std::fmt::Display for CollectiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CollectiveError::TooLarge => write!(f, "the chunk is wider than the slot"),
            CollectiveError::Outstanding => write!(f, "the channel's last step is not complete"),
            CollectiveError::PeerTimeout => write!(f, "a peer's flag never landed"),
            CollectiveError::Stale => write!(f, "a stale flag word landed"),
            CollectiveError::Rdma(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CollectiveError {}

/// Most ranks a channel serves (stack scratch for chunk lists) (upstream
/// collective.zig:10 max_ranks).
pub const MAX_RANKS: usize = 64;

/// The flag word: a step over a length (upstream collective.zig:12
/// flagWord — the low 32 bits mask upstream's explicit cast carries).
fn flag_word(step: u64, len: usize) -> u64 {
    ((step & 0xFFFF_FFFF) << 32) | len as u64
}

/// One exchange channel in every rank's window: per step parity, one
/// flag word and one slot for each sender (upstream collective.zig:15
/// Channel).
pub struct Channel<'e, E: Rdma> {
    pub ep: &'e mut E,
    pub base: usize,
    pub slot_bytes: usize,
    step: u64,
    completed: u64,
    own: Vec<u8>,
    pub timeout_ns: u64,
}

impl<'e, E: Rdma> Channel<'e, E> {
    /// Window bytes a channel of `n` ranks with `slot_bytes` slots takes
    /// (a page multiple) (upstream collective.zig:22 bytes).
    pub fn bytes(n: u32, slot_bytes: usize) -> usize {
        (2 * n as usize * (8 + slot_bytes.div_ceil(64) * 64)).div_ceil(crate::rdma::LAYOUT_ALIGN)
            * crate::rdma::LAYOUT_ALIGN
    }

    pub fn init(ep: &'e mut E, base: usize, slot_bytes: usize) -> Channel<'e, E> {
        assert!(ep.size() as usize <= MAX_RANKS && base.is_multiple_of(64));
        Channel {
            ep,
            base,
            slot_bytes: slot_bytes.div_ceil(64) * 64,
            step: 0,
            completed: 0,
            own: Vec::new(),
            timeout_ns: 10 * 1_000_000_000,
        }
    }

    /// The parity's flag word's offset for `sender` (upstream
    /// collective.zig:31 flagAt).
    fn flag_at(&self, parity: u64, sender: u32) -> usize {
        self.base
            + ((parity * self.ep.size() as u64 + sender as u64) * 8) as usize
    }

    /// The parity's slot's offset for `sender` (upstream
    /// collective.zig:34 slotAt).
    fn slot_at(&self, parity: u64, sender: u32) -> usize {
        let n = self.ep.size() as u64;
        self.base
            + (2 * n * 8) as usize
            + ((parity * n + sender as u64) as usize) * self.slot_bytes
    }

    /// Post `chunks[p]` to each rank p (empty allowed); chunks must stay
    /// unchanged until `complete` returns; returns the step (upstream
    /// collective.zig:37 post).
    pub fn post(&mut self, chunks: &[&[u8]]) -> Result<u64, CollectiveError> {
        if self.completed != self.step {
            return Err(CollectiveError::Outstanding);
        }
        let n = self.ep.size() as usize;
        let me = self.ep.rank() as usize;
        assert!(chunks.len() == n);
        for c in chunks {
            if c.len() > self.slot_bytes {
                return Err(CollectiveError::TooLarge);
            }
        }
        self.step += 1;
        let parity = self.step & 1;
        self.own = chunks[me].to_vec();
        for (i, c) in chunks.iter().enumerate() {
            if i == me {
                continue;
            }
            let p = i as u32;
            if !c.is_empty() {
                self.ep.write(p, self.slot_at(parity, me as u32), c)?;
            }
            self.ep.signal(
                p,
                self.flag_at(parity, me as u32),
                flag_word(self.step, c.len()),
            )?;
        }
        Ok(self.step)
    }

    /// Wait for every rank's chunk of `step`; `out[p]` views rank p's
    /// chunk (this rank's own is its posted chunk) (upstream
    /// collective.zig:52 complete).
    pub fn complete(&mut self, step: u64, out: &mut [&[u8]]) -> Result<(), CollectiveError> {
        assert!(step == self.step && out.len() == self.ep.size() as usize);
        let me = self.ep.rank() as usize;
        let parity = step & 1;
        let deadline = words::now_ns() + self.timeout_ns;
        for (i, o) in out.iter_mut().enumerate() {
            let p = i as u32;
            if p as usize == me {
                // the caller's chunks stay unchanged until complete
                // returns; the own copy rides the channel
                *o = unsafe { std::mem::transmute::<&[u8], &'static [u8]>(self.own.as_slice()) };
                continue;
            }
            let mut w = self.ep.local(self.flag_at(parity, p));
            while w >> 32 != step & 0xFFFF_FFFF {
                if words::now_ns() > deadline {
                    return Err(CollectiveError::PeerTimeout);
                }
                std::hint::spin_loop();
                w = self.ep.local(self.flag_at(parity, p));
            }
            let len = (w & 0xFFFF_FFFF) as usize;
            if len > self.slot_bytes {
                return Err(CollectiveError::Stale);
            }
            // Safety: the peer's slot's bytes are the registered window's
            // (stable for the channel's life; the view holds until the
            // next post overwrites the parity)
            *o = unsafe {
                std::slice::from_raw_parts(
                    self.ep.window()[self.slot_at(parity, p)..].as_ptr(),
                    len,
                )
            };
        }
        self.ep.flush()?;
        self.completed = step;
        Ok(())
    }

    /// Post then complete (upstream collective.zig:69 exchange).
    pub fn exchange(&mut self, chunks: &[&[u8]], out: &mut [&[u8]]) -> Result<(), CollectiveError> {
        let step = self.post(chunks)?;
        self.complete(step, out)
    }

    pub fn ranks(&self) -> u32 {
        self.ep.size()
    }

    pub fn my_rank(&self) -> u32 {
        self.ep.rank()
    }
}

/// Every rank waits for all peers through a channel with exchange
/// (upstream collective.zig:77 barrier — the empty chunks' exchange).
pub fn barrier<'e, E: Rdma>(
    ch: &mut Channel<'e, E>,
    scratch: &mut [&'e [u8]],
) -> Result<(), CollectiveError> {
    let empty: [&[u8]; MAX_RANKS] = [&[]; MAX_RANKS];
    ch.exchange(&empty[..ch.ranks() as usize], scratch)
}

/// The leader's round plan to every rank, which is also the round
/// barrier; returns the plan as this rank sees it (upstream
/// collective.zig:81 broadcast).
pub fn broadcast<'e, E: Rdma>(
    ch: &mut Channel<'e, E>,
    root: u32,
    plan: &[u8],
    scratch: &mut [&'e [u8]],
) -> Result<&'e [u8], CollectiveError> {
    let mut chunks: [&[u8]; MAX_RANKS] = [&[]; MAX_RANKS];
    if ch.my_rank() == root {
        for c in &mut chunks[..ch.ranks() as usize] {
            *c = plan;
        }
    }
    ch.exchange(&chunks[..ch.ranks() as usize], scratch)?;
    // Safety: the scratch's views are the registered window's pages,
    // stable until the next exchange (upstream's returned slice)
    Ok(unsafe {
        std::slice::from_raw_parts(scratch[root as usize].as_ptr(), scratch[root as usize].len())
    })
}

/// Element types the reduction takes; sums are fp32 either way (upstream
/// collective.zig:89 Elem).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F32,
    Bf16,
}

impl Elem {
    pub fn size(self) -> usize {
        match self {
            Elem::F32 => 4,
            Elem::Bf16 => 2,
        }
    }
}

/// Sum every rank's partial rows in rank order 0..n-1, each element
/// alone: the same bits on every rank, at any row count (upstream
/// collective.zig:97 allReduce).
pub fn all_reduce(
    ch: &mut Channel<'_, impl Rdma>,
    elem: Elem,
    partial: &[u8],
    out: &mut [u8],
    scratch: &mut [&[u8]],
) -> Result<(), CollectiveError> {
    assert!(partial.len() == out.len() && partial.len().is_multiple_of(elem.size()));
    let mut chunks: [&[u8]; MAX_RANKS] = [&[]; MAX_RANKS];
    for c in &mut chunks[..ch.ranks() as usize] {
        *c = partial;
    }
    ch.exchange(&chunks[..ch.ranks() as usize], scratch)?;
    for s in scratch.iter() {
        if s.len() != partial.len() {
            return Err(CollectiveError::Stale);
        }
    }
    reduce(elem, scratch, out);
    Ok(())
}

/// out = ((p0 + p1) + p2) + … in fp32, rounded once; the order never
/// depends on timing, row count or batch (upstream collective.zig:105
/// reduce).
pub fn reduce(elem: Elem, parts: &[&[u8]], out: &mut [u8]) {
    let count = out.len() / elem.size();
    for i in 0..count {
        let mut acc = load(elem, parts[0], i);
        for p in &parts[1..] {
            acc += load(elem, p, i);
        }
        store(elem, out, i, acc);
    }
}

fn load(elem: Elem, b: &[u8], i: usize) -> f32 {
    match elem {
        Elem::F32 => f32::from_bits(u32::from_le_bytes(
            b[4 * i..4 * i + 4].try_into().expect("4 bytes"),
        )),
        Elem::Bf16 => f32::from_bits(
            (u16::from_le_bytes(b[2 * i..2 * i + 2].try_into().expect("2 bytes")) as u32) << 16,
        ),
    }
}

fn store(elem: Elem, b: &mut [u8], i: usize, v: f32) {
    match elem {
        Elem::F32 => b[4 * i..4 * i + 4].copy_from_slice(&v.to_bits().to_le_bytes()),
        Elem::Bf16 => b[2 * i..2 * i + 2].copy_from_slice(&to_bf16(v).to_le_bytes()),
    }
}

/// fp32 to bf16, round to nearest even; NaN stays a quiet NaN (upstream
/// collective.zig:130 toBf16 — the port's affine4 `as_bf16` rides the
/// same bits).
pub fn to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// Expert-parallel exchange: chunks`[p]` (any row count, maybe none) goes
/// to rank p; out`[p]` is what p sent here (upstream collective.zig:139
/// allToAll).
pub fn all_to_all<E: Rdma>(
    ch: &mut Channel<'_, E>,
    chunks: &[&[u8]],
    out: &mut [&[u8]],
) -> Result<(), CollectiveError> {
    ch.exchange(chunks, out)
}

/// Every rank's chunk to `root`; other ranks get only empty chunks
/// (upstream collective.zig:144 gather).
pub fn gather<E: Rdma>(
    ch: &mut Channel<'_, E>,
    root: u32,
    chunk: &[u8],
    out: &mut [&[u8]],
) -> Result<(), CollectiveError> {
    let mut chunks: [&[u8]; MAX_RANKS] = [&[]; MAX_RANKS];
    chunks[root as usize] = chunk;
    ch.exchange(&chunks[..ch.ranks() as usize], out)
}

/// One direction of a pipeline link: a flag per slot (`step << 32 |
/// bytes`), a credit word the receiver returns, two slots (upstream
/// collective.zig:151 Pipe).
pub struct Pipe<'e, E: Rdma> {
    pub ep: &'e mut E,
    pub base: usize,
    pub slot_bytes: usize,
    pub peer: u32,
    sent: u64,
    received: u64,
    pub timeout_ns: u64,
}

impl<'e, E: Rdma> Pipe<'e, E> {
    /// The window bytes a pipe takes (a page multiple) (upstream
    /// collective.zig:163 bytes).
    pub fn bytes(slot_bytes: usize) -> usize {
        (64 + 2 * slot_bytes.div_ceil(64) * 64).div_ceil(crate::rdma::LAYOUT_ALIGN) * crate::rdma::LAYOUT_ALIGN
    }

    /// Both ends pass the same `base`: the receiver's flags and slots
    /// and the sender's credit word live there (upstream
    /// collective.zig:168 init).
    pub fn init(ep: &'e mut E, base: usize, slot_bytes: usize, peer: u32) -> Pipe<'e, E> {
        Pipe {
            ep,
            base,
            slot_bytes: slot_bytes.div_ceil(64) * 64,
            peer,
            sent: 0,
            received: 0,
            timeout_ns: 10 * 1_000_000_000,
        }
    }

    /// The step's flag word's offset (upstream collective.zig:173
    /// flagAt).
    fn flag_at(&self, step: u64) -> usize {
        self.base + ((step & 1) * 8) as usize
    }

    /// The receiver's credit word's offset (upstream collective.zig:176
    /// creditAt).
    fn credit_at(&self) -> usize {
        self.base + 16
    }

    /// The step's slot's offset (upstream collective.zig:179 slotAt).
    fn slot_at(&self, step: u64) -> usize {
        self.base + 64 + ((step & 1) as usize) * self.slot_bytes
    }

    /// Post one message; waits only while both slots hold messages the
    /// receiver has not released (upstream collective.zig:182 send).
    pub fn send(&mut self, msg: &[u8]) -> Result<(), CollectiveError> {
        if msg.len() > self.slot_bytes {
            return Err(CollectiveError::TooLarge);
        }
        let step = self.sent + 1;
        let deadline = words::now_ns() + self.timeout_ns;
        while step > 2 && self.ep.local(self.credit_at()) < step - 2 {
            if words::now_ns() > deadline {
                return Err(CollectiveError::PeerTimeout);
            }
            std::hint::spin_loop();
        }
        if !msg.is_empty() {
            self.ep.write(self.peer, self.slot_at(step), msg)?;
        }
        self.ep
            .signal(self.peer, self.flag_at(step), flag_word(step, msg.len()))?;
        self.ep.flush()?;
        self.sent = step;
        Ok(())
    }

    /// The next message, valid until `release` (upstream
    /// collective.zig:196 recv — the flag's sequence walk, the stale
    /// gate, the window's view).
    pub fn recv(&self) -> Result<&'e [u8], CollectiveError> {
        let step = self.received + 1;
        let deadline = words::now_ns() + self.timeout_ns;
        let mut w = self.ep.local(self.flag_at(step));
        while w >> 32 != step & 0xFFFF_FFFF {
            if words::now_ns() > deadline {
                return Err(CollectiveError::PeerTimeout);
            }
            std::hint::spin_loop();
            w = self.ep.local(self.flag_at(step));
        }
        let len = (w & 0xFFFF_FFFF) as usize;
        if len > self.slot_bytes {
            return Err(CollectiveError::Stale);
        }
        // Safety: the registered window's slot's bytes are stable for the
        // channel's life; the view holds until release
        Ok(unsafe {
            std::slice::from_raw_parts(
                self.ep.window()[self.slot_at(step)..].as_ptr(),
                len,
            )
        })
    }

    /// Hand the slot back to the sender (upstream collective.zig:206
    /// release).
    pub fn release(&mut self) -> Result<(), CollectiveError> {
        self.received += 1;
        self.ep
            .signal(self.peer, self.credit_at(), self.received)?;
        Ok(())
    }
}

/// Copy `src` into the peer's window at `offset` in pieces of at most
/// `piece` bytes, then store `done` at `flag` (upstream
/// collective.zig:213 bulk).
pub fn bulk<E: Rdma>(
    ep: &mut E,
    peer: u32,
    offset: usize,
    src: &[u8],
    piece: usize,
    flag: usize,
    done: u64,
) -> Result<(), CollectiveError> {
    let mut at: usize = 0;
    while at < src.len() {
        let end = src.len().min(at + piece);
        ep.write(peer, offset + at, &src[at..end])?;
        at = end;
    }
    ep.signal(peer, flag, done)?;
    ep.flush()?;
    Ok(())
}


/// The broadcast's complete half (the test's lockstep shape).
#[cfg(test)]
fn broadcast_complete<'e, E: Rdma>(
    ch: &mut Channel<'e, E>,
    root: u32,
    step: u64,
    scratch: &mut [&'e [u8]],
) -> Result<&'e [u8], CollectiveError> {
    ch.complete(step, scratch)?;
    Ok(unsafe {
        std::slice::from_raw_parts(scratch[root as usize].as_ptr(), scratch[root as usize].len())
    })
}

/// The barrier's complete half (the test's lockstep shape).
#[cfg(test)]
fn barrier_complete<E: Rdma>(
    ch: &mut Channel<'_, E>,
    step: u64,
    scratch: &mut [&[u8]],
) -> Result<(), CollectiveError> {
    ch.complete(step, scratch)
}

/// The all-reduce's complete half (the test's lockstep shape).
#[cfg(test)]
#[allow(dead_code)]
fn all_reduce_complete<E: Rdma>(
    ch: &mut Channel<'_, E>,
    elem: Elem,
    partial: &[u8],
    out: &mut [u8],
    scratch: &mut [&[u8]],
    step: u64,
) -> Result<(), CollectiveError> {
    ch.complete(step, scratch)?;
    for s in scratch.iter() {
        if s.len() != partial.len() {
            return Err(CollectiveError::Stale);
        }
    }
    reduce(elem, scratch, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{Cluster, Mode};
    use std::sync::Arc;

    /// Two ranks' endpoints over one fake fabric (the port's Arc holds
    /// the cluster beside the endpoints).
    struct Pair {
        cluster: Arc<Cluster>,
    }

    impl Pair {
        fn new() -> Pair {
            Pair {
                cluster: Arc::new(Cluster::init(
                    2,
                    16 * 1024,
                    Mode::Immediate,
                    None,
                )),
            }
        }
    }

    #[test]
    fn the_channel_exchanges_chunks_in_lockstep() {
        // two ranks' channels: a's chunks and b's chunks land in each
        // other's windows, the views cut to the flags' lengths
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let mut cb = pair.cluster.endpoint(1);
        let base = 0usize;
        let slot_bytes = 256usize;
        // the views borrow the windows: the scopes keep the borrows apart
        let a_out;
        let b_out;
        {
            let mut ch_a = Channel::init(&mut ca, base, slot_bytes);
            let mut ch_b = Channel::init(&mut cb, base, slot_bytes);
            a_out = ch_a.post(&[b"from-a", b"from-b"]).unwrap();
            b_out = ch_b.post(&[b"from-a", b"from-b"]).unwrap();
            let mut out_a: [&[u8]; 2] = [&[]; 2];
            let mut out_b: [&[u8]; 2] = [&[]; 2];
            ch_a.complete(a_out, &mut out_a).unwrap();
            ch_b.complete(b_out, &mut out_b).unwrap();
            // out[p] is what p sent here: rank 0 sees rank 1's chunks[0],
            // rank 1 sees rank 0's chunks[1]
            assert_eq!(out_a[1], b"from-a");
            assert_eq!(out_b[0], b"from-b");
            assert_eq!(out_a[0], b"from-a"); // this rank's own chunk
        }
        let _ = (a_out, b_out);
    }

    #[test]
    fn broadcast_hands_the_leaders_plan_to_every_rank() {
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let mut cb = pair.cluster.endpoint(1);
        let base = 0usize;
        let slot_bytes = 256usize;
        let mut scratch_a: [&[u8]; 2] = [&[]; 2];
        let mut scratch_b: [&[u8]; 2] = [&[]; 2];
        // the exchange is lockstep: both sides post, then both complete
        // (upstream's rounds run the ranks' broadcasts together)
        let plan = b"the round plan";
        {
            let mut ch_a = Channel::init(&mut ca, base, slot_bytes);
            let mut ch_b = Channel::init(&mut cb, base, slot_bytes);
            let chunks_a: [&[u8]; 2] = [plan, plan];
            let chunks_b: [&[u8]; 2] = [&[], &[]];
            let step_a = ch_a.post(&chunks_a).unwrap();
            let step_b = ch_b.post(&chunks_b).unwrap();
            broadcast_complete(&mut ch_a, 0, step_a, &mut scratch_a).unwrap();
            broadcast_complete(&mut ch_b, 0, step_b, &mut scratch_b).unwrap();
            // the leader's plan arrives as scratch[root]: scratch[p] is
            // what p sent here, so rank 1's scratch[0] is the plan
            assert!(scratch_a[1].is_empty()); // rank 1 sent nothing
            assert_eq!(scratch_b[0], plan);
        }
        let _ = (scratch_a, scratch_b);
    }

    #[test]
    fn the_all_reduce_sums_rank_order_in_fp32_with_the_same_bits() {
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let mut cb = pair.cluster.endpoint(1);
        let base = 0usize;
        let slot_bytes = 256usize;
        // the partials: rank 0's [1.0, 2.0], rank 1's [0.5, -1.0]
        let partial_a: Vec<u8> = [1.0f32, 2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let partial_b: Vec<u8> = [0.5f32, -1.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = [0u8; 8];
        let mut scratch_a: [&[u8]; 2] = [&[]; 2];
        let mut scratch_b: [&[u8]; 2] = [&[]; 2];
        // the exchange in lockstep: both posts, then both completes (the
        // views borrow the windows; each rank's reduce reads its own)
        {
            let mut ch_a = Channel::init(&mut ca, base, slot_bytes);
            let mut ch_b = Channel::init(&mut cb, base, slot_bytes);
            let chunks_a: [&[u8]; 2] = [&partial_a, &partial_a];
            let chunks_b: [&[u8]; 2] = [&partial_b, &partial_b];
            let step_a = ch_a.post(&chunks_a).unwrap();
            let step_b = ch_b.post(&chunks_b).unwrap();
            ch_a.complete(step_a, &mut scratch_a).unwrap();
            ch_b.complete(step_b, &mut scratch_b).unwrap();
            // the same bits on every rank: rank 0's reduce over its views
            reduce(Elem::F32, &scratch_a, &mut out);
            let mut out_b = [0u8; 8];
            reduce(Elem::F32, &scratch_b, &mut out_b);
            assert_eq!(out, out_b);
        }
        assert_eq!(&out[0..4], &1.5f32.to_le_bytes());
        assert_eq!(&out[4..8], &1.0f32.to_le_bytes());
    }

    #[test]
    fn gather_hands_every_ranks_chunk_to_the_root() {
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let mut cb = pair.cluster.endpoint(1);
        let base = 0usize;
        let slot_bytes = 256usize;
        let mut out_a: [&[u8]; 2] = [&[]; 2];
        let mut out_b: [&[u8]; 2] = [&[]; 2];
        // the root gathers: rank 0 posts its chunk to everyone, rank 1
        // posts its chunk to the root alone — both in lockstep
        {
            let mut ch_a = Channel::init(&mut ca, base, slot_bytes);
            let mut ch_b = Channel::init(&mut cb, base, slot_bytes);
            let chunks_a: [&[u8]; 2] = [b"roots-copy", b"roots-copy"];
            let chunks_b: [&[u8]; 2] = [b"ones-chunk", &[]];
            let step_a = ch_a.post(&chunks_a).unwrap();
            let step_b = ch_b.post(&chunks_b).unwrap();
            ch_a.complete(step_a, &mut out_a).unwrap();
            ch_b.complete(step_b, &mut out_b).unwrap();
            // the root sees both chunks
            assert_eq!(out_a[0], b"roots-copy");
            assert_eq!(out_a[1], b"ones-chunk");
            // rank 1 sees rank 0's chunk to it, and its own (empty)
            assert_eq!(out_b[0], b"roots-copy");
            assert!(out_b[1].is_empty());
        }
    }

    #[test]
    fn the_pipe_sends_and_the_receiver_releases_the_slot() {
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let mut cb = pair.cluster.endpoint(1);
        let base = 0usize;
        let slot_bytes = 256usize;
        {
            let mut pipe_a = Pipe::init(&mut ca, base, slot_bytes, 1);
            let mut pipe_b = Pipe::init(&mut cb, base, slot_bytes, 0);
            pipe_a.send(b"row-data").unwrap();
            let view = pipe_b.recv().unwrap();
            assert_eq!(view, b"row-data");
            pipe_b.release().unwrap();
            pipe_a.send(b"second").unwrap();
            let view = pipe_b.recv().unwrap();
            assert_eq!(view, b"second");
            pipe_b.release().unwrap();
        }
    }

    #[test]
    fn the_bulk_walk_writes_pieces_then_the_done_flag() {
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let cb = pair.cluster.endpoint(1);
        let src: Vec<u8> = (0..100).map(|i| i as u8).collect();
        {
            bulk(&mut ca, 1, 0, &src, 30, 4000, 0x1234).unwrap();
        }
        let _ = cb;
        // the copied bytes and the done flag
        let window = cb.window();
        assert_eq!(&window[..100], &src[..]);
        assert_eq!(u64::from_le_bytes(window[4000..4008].try_into().unwrap()), 0x1234);
    }

    #[test]
    fn the_barrier_waits_for_every_peer() {
        let pair = Pair::new();
        let mut ca = pair.cluster.endpoint(0);
        let mut cb = pair.cluster.endpoint(1);
        let base = 0usize;
        let slot_bytes = 256usize;
        let mut scratch_a: [&[u8]; 2] = [&[]; 2];
        let mut scratch_b: [&[u8]; 2] = [&[]; 2];
        // the barrier's exchange in lockstep: both posts, both completes
        {
            let mut ch_a = Channel::init(&mut ca, base, slot_bytes);
            let mut ch_b = Channel::init(&mut cb, base, slot_bytes);
            let chunks_a: [&[u8]; 2] = [&[], &[]];
            let chunks_b: [&[u8]; 2] = [&[], &[]];
            let step_a = ch_a.post(&chunks_a).unwrap();
            let step_b = ch_b.post(&chunks_b).unwrap();
            barrier_complete(&mut ch_a, step_a, &mut scratch_a).unwrap();
            barrier_complete(&mut ch_b, step_b, &mut scratch_b).unwrap();
        }
    }
}
