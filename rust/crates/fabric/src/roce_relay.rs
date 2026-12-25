//! Four-rank ring: two half flags a source, relays posted as each half lands,
//! and two-slot custody.
//!
//! Port of `zig/src/fabric/tp/roce_relay.zig` (132 lines). The shared-memory
//! region is an owned aligned word array whose words are atomic (the flags and
//! lengths are read and written with acquire/release).

use crate::roce_multi_guard as guard;
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};

/// The relay's refusals (upstream `Error`).
///
/// Upstream: `roce_relay.zig:4  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRelay,
    WrongSequence,
    Timeout,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::BadRelay => "BadRelay",
            Error::WrongSequence => "WrongSequence",
            Error::Timeout => "Timeout",
        })
    }
}

impl std::error::Error for Error {}

/// The shared region the flags, lengths and slots live in: 4-byte aligned
/// words so every flag read and write is atomic.
///
/// Upstream: `region: []u8` (`Relay.region`).
#[derive(Debug)]
pub struct Region {
    words: Vec<AtomicU32>,
}

impl Region {
    /// A zeroed region of at least `bytes` bytes.
    pub fn new(bytes: usize) -> Region {
        let words = (0..bytes.div_ceil(4)).map(|_| AtomicU32::new(0)).collect();
        Region { words }
    }

    /// A region holding a copy of `bytes` (the upstream `region` slice).
    pub fn from_bytes(bytes: &[u8]) -> Region {
        let r = Region::new(bytes.len());
        r.store_bytes(0, bytes);
        r
    }

    /// The region's length in bytes.
    pub fn len(&self) -> usize {
        self.words.len() * 4
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The atomic word at byte `offset` (which the layout keeps 4-aligned).
    pub fn word(&self, offset: u64) -> &AtomicU32 {
        &self.words[offset as usize / 4]
    }

    /// Writes `bytes` at `offset`, one word at a time.
    pub fn store_bytes(&self, offset: u64, bytes: &[u8]) {
        let mut at = offset as usize;
        let mut rest = bytes;
        while !rest.is_empty() {
            let wi = at / 4;
            let into = at % 4;
            let take = (4 - into).min(rest.len());
            let mut cur = self.words[wi].load(Ordering::Relaxed).to_le_bytes();
            cur[into..into + take].copy_from_slice(&rest[..take]);
            self.words[wi].store(u32::from_le_bytes(cur), Ordering::Release);
            at += take;
            rest = &rest[take..];
        }
    }

    /// A byte view of the region. The caller holds custody (no concurrent
    /// writer) as upstream's `consume` contract states.
    ///
    /// # Safety
    /// The backing words are aligned and initialized; the view is read-only
    /// and must not overlap a concurrent atomic writer.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `words` is a live Vec<AtomicU32>; its allocation is at
        // least 4-aligned, initialized, and bytes are valid to read as u8.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len()) }
    }
}

/// One half of a padded segment (upstream `Half`).
///
/// Upstream: `roce_relay.zig:5  pub const Half`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Half {
    pub offset: u32,
    pub bytes: u32,
}

/// The first or second half of a padded transfer.
///
/// Upstream: `roce_relay.zig:6  pub fn half`.
pub fn half(padded: u32, direction: u32) -> Result<Half, Error> {
    if padded == 0 || (padded & 15) != 0 || padded > guard::MAX_WRITE || direction > 1 {
        return Err(Error::BadRelay);
    }
    let first = (padded / 16).div_ceil(2) * 16;
    Ok(if direction == 0 {
        Half {
            offset: 0,
            bytes: first,
        }
    } else {
        Half {
            offset: first,
            bytes: padded - first,
        }
    })
}

/// The neighbour rank in a ring direction (0 forward, 1 backward).
///
/// Upstream: `roce_relay.zig:11  pub fn neighbour`.
pub fn neighbour(rank: u32, direction: u32) -> u32 {
    (rank + if direction == 0 { 1 } else { 3 }) % 4
}

/// Serial-number comparison in wrapping u32 arithmetic.
///
/// Upstream: `roce_relay.zig:14  pub fn newer`.
pub fn newer(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) > 0
}

/// A relay segment's description (upstream `Segment`).
///
/// Upstream: `roce_relay.zig:17  pub const Segment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub dst: u32,
    pub source: u32,
    pub seq: u32,
    pub direction: u32,
    pub total: u32,
}

/// The same guards before a shared-memory copy or a verbs post; length lives
/// at flag + 4, before the flag's release.
///
/// Upstream: `roce_relay.zig:19  pub fn plan`.
pub fn plan(l: guard::Layout, me: u32, s: Segment) -> Result<guard::Stripe, Error> {
    if l.world != 4 || me >= 4 || s.source >= 4 || s.dst >= 4 || s.direction > 1 {
        return Err(Error::BadRelay);
    }
    if s.dst != neighbour(me, 0) && s.dst != neighbour(me, 1) {
        return Err(Error::BadRelay);
    }
    if s.source != me
        && (s.source != neighbour(me, 1 - s.direction) || s.dst != neighbour(me, s.direction))
    {
        return Err(Error::BadRelay);
    }
    if l.slot == 0
        || l.slot > u64::from(guard::MAX_WRITE)
        || l != guard::Layout::of(4, l.slot)
        || s.total > l.slot as u32
    {
        return Err(Error::BadRelay);
    }
    let h = half(s.total, s.direction)?;
    let slot = s.seq & 1;
    let base = if s.source == me {
        l.send_at(slot)
    } else {
        l.recv_at(s.source, slot)
    };
    Ok(guard::Stripe {
        local: base + u64::from(h.offset),
        remote: l.recv_at(s.source, slot) + u64::from(h.offset),
        len: h.bytes,
        flag: l.flag_at(s.source, slot, s.direction),
    })
}

/// Where in the relay a fault was seen (upstream anonymous enum).
///
/// Upstream: `roce_relay.zig:32  stage: enum { producer, custody, receive, forwarding }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Producer,
    Custody,
    Receive,
    Forwarding,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Stage::Producer => "producer",
            Stage::Custody => "custody",
            Stage::Receive => "receive",
            Stage::Forwarding => "forwarding",
        })
    }
}

/// A named relay fault: rank, sequence, stage and the value seen.
///
/// Upstream: `roce_relay.zig:28  pub const Fault`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub rank: u32,
    pub sequence: u32,
    pub seen: u32,
    pub stage: Stage,
}

impl Fault {
    /// `"rank {d} sequence {d} ({t}, seen {d})"`, or `"relay failure"` when
    /// `out` is too small.
    ///
    /// Upstream: `roce_relay.zig:33  pub fn describe`.
    pub fn describe<'a>(&self, out: &'a mut [u8]) -> &'a str {
        let text = format!(
            "rank {} sequence {} ({}, seen {})",
            self.rank, self.sequence, self.stage, self.seen
        );
        if text.len() <= out.len() {
            out[..text.len()].copy_from_slice(text.as_bytes());
            std::str::from_utf8(&out[..text.len()]).unwrap_or("relay failure")
        } else {
            "relay failure"
        }
    }
}

/// The wire operations the relay drives, with the caller's error type.
///
/// Upstream: the `wire: anytype` parameter's `reap`, `segment` and `idle`
/// methods.
pub trait Wire {
    type Error;
    fn reap(&mut self) -> Result<(), Self::Error>;
    fn segment(&mut self, seg: Segment) -> Result<(), Self::Error>;
    fn idle(&self) -> bool;
}

/// A relay failure or a wire failure.
///
/// Upstream: `progress`'s `!bool` error set.
#[derive(Debug, PartialEq, Eq)]
pub enum ProgressError<E> {
    Relay(Error),
    Wire(E),
}

impl<E> From<Error> for ProgressError<E> {
    fn from(e: Error) -> Self {
        ProgressError::Relay(e)
    }
}

/// One rank's relay state machine (upstream `Relay`).
///
/// Upstream: `roce_relay.zig:37  pub const Relay`.
#[derive(Debug)]
pub struct Relay {
    pub me: u32,
    pub layout: guard::Layout,
    pub region: Region,
    pub timeout_ns: u64,
    pub last: u32,
    pub started: bool,
    pub sent: [bool; 2],
    pub waiting_at: Option<u64>,
    pub fault: Fault,
}

impl Relay {
    /// Upstream: `roce_relay.zig:48  pub fn init`.
    pub fn init(
        me: u32,
        l: guard::Layout,
        region: Region,
        timeout_ns: u64,
    ) -> Result<Relay, Error> {
        if l.world != 4
            || me >= 4
            || region.len() < l.len as usize
            || l.slot == 0
            || l.slot > u64::from(guard::MAX_WRITE)
            || timeout_ns == 0
        {
            return Err(Error::BadRelay);
        }
        if l != guard::Layout::of(4, l.slot) {
            return Err(Error::BadRelay);
        }
        Ok(Relay {
            me,
            layout: l,
            region,
            timeout_ns,
            last: 0,
            started: false,
            sent: [false; 2],
            waiting_at: None,
            fault: Fault::default(),
        })
    }

    /// Upstream: `roce_relay.zig:54  pub fn word`.
    pub fn word(&self, offset: u64) -> &AtomicU32 {
        self.region.word(offset)
    }

    fn flag(&self, source: u32, seq: u32, direction: u32) -> u32 {
        self.word(self.layout.flag_at(source, seq & 1, direction))
            .load(Ordering::Acquire)
    }

    fn wait(&mut self, now: u64, fault: Fault) -> Result<bool, Error> {
        self.fault = fault;
        if self.waiting_at.is_none() {
            self.waiting_at = Some(now);
        }
        if now.saturating_sub(self.waiting_at.unwrap_or(now)) >= self.timeout_ns {
            return Err(Error::Timeout);
        }
        Ok(false)
    }

    /// Whether every other rank's both halves of `seq` have landed.
    ///
    /// Upstream: `roce_relay.zig:66  pub fn allSeen`.
    pub fn all_seen(&mut self, seq: u32, now: u64) -> Result<bool, Error> {
        for src in 0..4u32 {
            if src == self.me {
                continue;
            }
            for h in 0..2u32 {
                let seen = self.flag(src, seq, h);
                if seen == seq {
                    continue;
                }
                self.fault = Fault {
                    rank: src,
                    sequence: seq,
                    seen,
                    stage: Stage::Receive,
                };
                if newer(seen, seq) {
                    return Err(Error::WrongSequence);
                }
                let f = self.fault;
                return self.wait(now, f);
            }
        }
        Ok(true)
    }

    /// One collective at a time (the CUDA stream contract); a half is
    /// forwarded as it lands, s+1 waits for completions.
    ///
    /// Upstream: `roce_relay.zig:77  pub fn progress`.
    pub fn progress<W: Wire>(
        &mut self,
        wire: &mut W,
        doorbell: u32,
        consumed: u32,
        padded: u32,
        now: u64,
    ) -> Result<bool, ProgressError<W::Error>> {
        self.fault = Fault {
            rank: self.me,
            sequence: self.last,
            stage: Stage::Forwarding,
            ..Fault::default()
        };
        wire.reap().map_err(ProgressError::Wire)?;
        if self.started {
            let mut posted = false;
            let mut pending: Option<Fault> = None;
            for d in 0..2u32 {
                if self.sent[d as usize] {
                    continue;
                }
                let direction = d;
                let source = neighbour(self.me, 1 - direction);
                let seen = self.flag(source, self.last, direction);
                if seen != self.last {
                    pending = Some(Fault {
                        rank: source,
                        sequence: self.last,
                        seen,
                        stage: Stage::Forwarding,
                    });
                    if newer(seen, self.last) {
                        self.fault = pending.unwrap_or_default();
                        return Err(Error::WrongSequence.into());
                    }
                    continue;
                }
                let total = self
                    .word(self.layout.flag_at(source, self.last & 1, direction) + 4)
                    .load(Ordering::Acquire);
                wire.segment(Segment {
                    dst: neighbour(self.me, direction),
                    source,
                    seq: self.last,
                    direction,
                    total,
                })
                .map_err(ProgressError::Wire)?;
                self.sent[d as usize] = true;
                posted = true;
            }
            if posted {
                self.waiting_at = None;
                return Ok(true);
            }
            if let Some(f) = pending {
                return self.wait(now, f).map_err(ProgressError::Relay);
            }
            if !self.all_seen(self.last, now)? {
                return Ok(false);
            }
        }
        if doorbell == self.last {
            self.waiting_at = None;
            return Ok(false);
        }
        let seq = self.last.wrapping_add(1);
        // Rank q's s+2 overwrites a forward's source and needs our forward of
        // s+1, so every post of s completes first.
        if !wire.idle() {
            return self
                .wait(
                    now,
                    Fault {
                        rank: self.me,
                        sequence: self.last,
                        stage: Stage::Forwarding,
                        ..Fault::default()
                    },
                )
                .map_err(ProgressError::Relay);
        }
        self.fault = Fault {
            rank: self.me,
            sequence: seq,
            seen: doorbell,
            stage: Stage::Producer,
        };
        if doorbell.wrapping_sub(self.last) > 2 {
            return Err(Error::WrongSequence.into());
        }
        // A published s-1 proves that producer consumed s-2. Waiting for every
        // s-1 protects all receive-slot readers.
        if self.started && newer(seq.wrapping_sub(2), consumed) {
            return self
                .wait(
                    now,
                    Fault {
                        rank: self.me,
                        sequence: seq.wrapping_sub(2),
                        seen: consumed,
                        stage: Stage::Custody,
                    },
                )
                .map_err(ProgressError::Relay);
        }
        // Neighbour d forwards half d to the opposite rank, the longest path:
        // both of those leave first.
        for pass in 0..2u32 {
            for d in 0..2u32 {
                let dst = neighbour(self.me, d);
                self.fault = Fault {
                    rank: dst,
                    sequence: seq,
                    stage: Stage::Forwarding,
                    ..Fault::default()
                };
                wire.segment(Segment {
                    dst,
                    source: self.me,
                    seq,
                    direction: if pass == 0 { d } else { 1 - d },
                    total: padded,
                })
                .map_err(ProgressError::Wire)?;
            }
        }
        self.last = seq;
        self.started = true;
        self.sent = [false, false];
        self.waiting_at = None;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roce_relay_collectives::{Mode, consume};

    fn layout(slot: u64) -> guard::Layout {
        guard::Layout::of(4, slot)
    }

    /// Upstream: `roce_relay_test.zig:48  test "relay: exhaustive 16-byte segment arithmetic through the engine write cap"`.
    #[test]
    fn exhaustive_16_byte_segment_arithmetic_through_the_engine_write_cap() {
        let l = layout(guard::MAX_WRITE as u64);
        let mut n = 16u32;
        while n <= guard::MAX_WRITE {
            let a = half(n, 0).unwrap();
            let b = half(n, 1).unwrap();
            assert_eq!(0, a.offset);
            assert_eq!(a.bytes, b.offset);
            assert_eq!(n, a.bytes + b.bytes);
            assert!((a.bytes & 15) == 0 && (b.bytes & 15) == 0 && a.bytes >= b.bytes);
            for me in 0..4u32 {
                for d in 0..2u32 {
                    for slot in 0..2u32 {
                        for src in [me, neighbour(me, 1 - d)] {
                            let p = plan(
                                l,
                                me,
                                Segment {
                                    dst: neighbour(me, d),
                                    source: src,
                                    seq: slot,
                                    direction: d,
                                    total: n,
                                },
                            )
                            .unwrap();
                            let base = if src == me {
                                l.send_at(slot)
                            } else {
                                l.recv_at(src, slot)
                            };
                            assert!(
                                p.local >= base
                                    && p.local + u64::from(p.len) <= base + u64::from(n)
                            );
                            let remote = l.recv_at(src, slot);
                            assert!(
                                p.remote >= remote
                                    && p.remote + u64::from(p.len) <= remote + u64::from(n)
                            );
                            assert!(p.flag >= l.flags && p.flag + 8 <= l.send);
                        }
                    }
                }
            }
            n += 16;
        }
        assert_eq!(
            plan(
                l,
                0,
                Segment {
                    dst: 2,
                    source: 0,
                    seq: 1,
                    direction: 0,
                    total: 16
                }
            ),
            Err(Error::BadRelay)
        );
        assert_eq!(half(0, 0), Err(Error::BadRelay));
        assert_eq!(half(17, 0), Err(Error::BadRelay));
        assert_eq!(half(guard::MAX_WRITE + 16, 0), Err(Error::BadRelay));
    }

    /// Upstream: `roce_relay_test.zig:88  test "relay sums: four ranks accumulate fp32 in rank order and round bf16 once"`.
    #[test]
    fn relay_sums_four_ranks_accumulate_fp32_in_rank_order_and_round_bf16_once() {
        let l = layout(16);
        let region = Region::new(l.len as usize);
        let values = [1.0f32, 0.003_906_25, 0.003_906_25, 0.0];
        for me in 0..4u32 {
            for (src, v) in values.iter().enumerate() {
                let at = if src as u32 == me {
                    l.send_at(1)
                } else {
                    l.recv_at(src as u32, 1)
                };
                region.store_bytes(at, &tensorfold_core::bf16_round::bits(*v).to_le_bytes());
            }
            let mut out = [0u8; 4];
            consume(&region, l, me, 1, 4, Mode::SumBf16, &mut out).unwrap();
            assert_eq!(0x3f81, u16::from_le_bytes(out[0..2].try_into().unwrap()));
            let ordered = [2f32.powi(40), -(2f32.powi(40)), 1.0, 2.0];
            for (src, v) in ordered.iter().enumerate() {
                let at = if src as u32 == me {
                    l.send_at(1)
                } else {
                    l.recv_at(src as u32, 1)
                };
                region.store_bytes(at, &v.to_bits().to_le_bytes());
            }
            let mut out = [0u8; 4];
            consume(&region, l, me, 1, 4, Mode::SumF32, &mut out).unwrap();
            assert_eq!(3f32.to_bits(), u32::from_le_bytes(out));
        }
    }

    /// Upstream: `roce_relay_test.zig:213  test "relay eager: half 1 forwards immediately when half 0 has not landed yet"`.
    #[test]
    fn relay_eager_half_1_forwards_immediately_when_half_0_has_not_landed_yet() {
        #[derive(Default)]
        struct FakeWire {
            posted: usize,
        }
        impl Wire for FakeWire {
            type Error = ();
            fn reap(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }
            fn segment(&mut self, _seg: Segment) -> Result<(), Self::Error> {
                self.posted += 1;
                Ok(())
            }
            fn idle(&self) -> bool {
                true
            }
        }
        let l = layout(4096);
        let region = Region::new(l.len as usize);
        let mut relay = Relay::init(0, l, region, 1_000_000_000).unwrap();
        let mut wire = FakeWire::default();
        // Advance rank 0 past staging sequence 1 so both initial neighbour halves are sent.
        assert!(relay.progress(&mut wire, 1, 0, 16, 0).unwrap());
        // Deliver only half 1 from rank 1 (neighbour 0 -> direction 1) while half 0 from rank 3 is still missing.
        let f1 = l.flag_at(1, 1, 1);
        relay.word(f1 + 4).store(16, Ordering::Release);
        relay.word(f1).store(1, Ordering::Release);
        let before = wire.posted;
        assert!(relay.progress(&mut wire, 1, 0, 16, 1).unwrap());
        assert_eq!(before + 1, wire.posted);
        assert!(relay.sent[1]);
        assert!(!relay.sent[0]);
    }

    /// Port-added: the custody wait names rank and sequence and emits no
    /// segment while the prior operation is unconsumed.
    #[test]
    fn relay_custody_wait_names_rank_and_sequence_without_posting() {
        #[derive(Default)]
        struct FakeWire {
            posted: usize,
        }
        impl Wire for FakeWire {
            type Error = ();
            fn reap(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }
            fn segment(&mut self, _seg: Segment) -> Result<(), Self::Error> {
                self.posted += 1;
                Ok(())
            }
            fn idle(&self) -> bool {
                true
            }
        }
        let l = layout(4096);
        let region = Region::new(l.len as usize);
        let mut relay = Relay::init(0, l, region, 100).unwrap();
        let mut wire = FakeWire::default();
        assert!(relay.progress(&mut wire, 1, 0, 16, 0).unwrap());
        // Mark every half of sequence 1 landed, then advance to last=2.
        for src in 0..4u32 {
            for h in 0..2u32 {
                let at = l.flag_at(src, 1, h);
                relay.word(at + 4).store(16, Ordering::Release);
                relay.word(at).store(1, Ordering::Release);
            }
        }
        assert!(relay.progress(&mut wire, 2, 1, 16, 1).unwrap()); // forwards seq 1's two halves
        assert!(relay.progress(&mut wire, 2, 1, 16, 2).unwrap()); // posts seq 2's producer halves
        for src in 0..4u32 {
            for h in 0..2u32 {
                let at = l.flag_at(src, 0, h);
                relay.word(at + 4).store(16, Ordering::Release);
                relay.word(at).store(2, Ordering::Release);
            }
        }
        assert!(relay.progress(&mut wire, 2, 1, 16, 3).unwrap()); // forwards seq 2's two halves
        let posted = wire.posted;
        // Sequence 3's producer waits for sequence 1 to be consumed; consumed=0 is stale.
        assert!(!relay.progress(&mut wire, 3, 0, 16, 4).unwrap());
        assert_eq!(posted, wire.posted);
        assert_eq!(relay.fault.stage, Stage::Custody);
        assert_eq!(relay.fault.sequence, 1);
        assert_eq!(relay.fault.rank, 0);
    }

    /// Port-added: fault description carries rank, sequence, stage and seen.
    #[test]
    fn fault_description_names_rank_sequence_and_stage() {
        let f = Fault {
            rank: 3,
            sequence: 1,
            seen: 0,
            stage: Stage::Receive,
        };
        let mut line = [0u8; 100];
        assert_eq!(f.describe(&mut line), "rank 3 sequence 1 (receive, seen 0)");
        let mut tiny = [0u8; 4];
        assert_eq!(f.describe(&mut tiny), "relay failure");
    }
}
