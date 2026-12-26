//! Flash Next paired serving: split work, exchange exact partials, and own the
//! endpoint until GPU aliases are gone.
//!
//! Port of `zig/src/families/flashnext/tp.zig:1-598`'s host planning: the
//! window layout constants, the flag and slot arithmetic, the wrapping
//! reachability predicates, and a host stand-in for the service loop and
//! hostWait. The Metal/Fabric `Tp2` endpoint, pipelines and service thread's
//! transport relays (`tp.zig:113-526`) are not launched here.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

use crate::tp_host_wait::{self, State, TpError};
use crate::tp_seq::Seqs;

const D: usize = 2560;
const WIDE: usize = 4 * D;
const MAXR: usize = 16;
const LAYERS: usize = 48;
const PMAX: usize = 8192;
/// Upstream: `tp.zig:16-17  CS_ROW`, `SO_ROW`.
pub const CS_ROW: usize = 3 * WIDE * 2;
pub const SO_ROW: usize = 48 * 128 * 128 * 4;
const PAGE: usize = 16384;

#[allow(clippy::manual_div_ceil)] // const fn: usize::div_ceil is not const on the workspace MSRV
const fn pages(n: usize) -> usize {
    (n + PAGE - 1) / PAGE * PAGE
}

/// one layer's expert outputs at the widest window (bf16): 55 pages
/// (tp.zig:22).
const SLOT: usize = MAXR * 11 * D * 2;
/// a DeltaNet layer: conv state row, then recurrent state row (tp.zig:23).
pub const DN_SLOT: usize = pages(CS_ROW + SO_ROW);
/// an attention layer: keys of both heads, values of both, raw keys
/// (tp.zig:24).
pub const ATT_SLOT: usize = 4 * PMAX * 512 + PMAX * 256;
/// one head's keys (or values) at the most rows, inside ATT_SLOT (tp.zig:25).
pub const KV_HEAD: usize = PMAX * 512;
/// one rank's fp32 partial of a split projection, at the widest window
/// (tp.zig:27).
const PART: usize = MAXR * D * 4;
/// the peer's partials, alternating by parity (tp.zig:28).
const REDUCE: usize = 2 * SLOT;
const PREFILL: usize = REDUCE + 2 * PART;
/// the n-gram tail: PLE_TAIL rows of WIDE (tp.zig:31).
pub const TAIL: usize = PREFILL + 36 * DN_SLOT + 12 * ATT_SLOT;
/// the last prompt row's streams, then its first token (tp.zig:32).
pub const LAST: usize = TAIL + pages(9 * WIDE * 2);
/// the MTP head's keys, an attention slot (tp.zig:33).
const MTP: usize = LAST + pages(WIDE * 2 + 16);
const FLAGS: usize = MTP + ATT_SLOT;
const SYNC: usize = FLAGS + PAGE;
/// this rank's packed expert slots, sent from here: two by parity, a page of
/// room before each (tp.zig:36).
const SENDX: usize = SYNC + PAGE;
/// this rank's fp32 partials, sent from here, the same way (tp.zig:37).
const SENDR: usize = SENDX + 2 * (PAGE + SLOT);
/// this rank's head argmax a row (value, index), sent from here the same way
/// (tp.zig:38).
const SENDA: usize = SENDR + 2 * (PAGE + PART);
/// the peer's, alternating by parity (tp.zig:39).
const RECVA: usize = SENDA + 4 * PAGE;
/// a served request's prompt tokens at most (the engine's context)
/// (tp.zig:40).
const REQ_TOKENS: usize = 262_144;
/// served: rank 0's request for rank 1 (a 64-byte head, then the prompt)
/// (tp.zig:41).
const REQ: usize = RECVA + 2 * PAGE;
/// a mark a pair chunk passed: its DeltaNet states (a DN_SLOT a layer), then
/// its n-gram tail (tp.zig:42).
pub const MARK: usize = REQ + pages(64 + 4 * REQ_TOKENS);
/// the window's bytes (tp.zig:43).
pub const WINDOW: usize = MARK + 36 * DN_SLOT + pages(9 * WIDE * 2);

/// Upstream: `tp.zig:44-52  sendX`, `sendR`, `sendA`.
pub fn send_x(slot: u32) -> usize {
    SENDX + (slot % 2) as usize * (PAGE + SLOT) + PAGE
}

pub fn send_r(slot: u32) -> usize {
    SENDR + (slot % 2) as usize * (PAGE + PART) + PAGE
}

pub fn send_a(slot: u32) -> usize {
    SENDA + (slot % 2) as usize * 2 * PAGE + PAGE
}

/// decode: the last sequence whose outputs have landed; tp.zig:53 `FLAG`.
pub const FLAG: usize = FLAGS;
pub const HELLO: usize = FLAGS + 8;
pub const SYNC_MODE: usize = FLAGS + 16;
/// prefill: a word a layer, then the n-gram tail, back, and MTP words
/// (tp.zig:56).
pub const LAYER_FLAG: usize = FLAGS + 64;
pub const TAIL_FLAG: usize = LAYER_FLAG + LAYERS * 8;
pub const BACK_FLAG: usize = TAIL_FLAG + 8;
pub const MTP_FLAG: usize = BACK_FLAG + 8;
const REQ_FLAG: usize = MTP_FLAG + 8;
const CTRL_FLAG: usize = REQ_FLAG + 8;
const ACK_FLAG: usize = CTRL_FLAG + 8;
/// the peer's liveness beat while the pair is idle (tp.zig:63).
pub const LIVE_FLAG: usize = ACK_FLAG + 8;
/// a passed mark's states have landed in MARK (tp.zig:64).
pub const MARK_FLAG: usize = FLAGS + 512;
/// the receiver's MARK is free for that sequence (tp.zig:65).
pub const MARK_READY: usize = MARK_FLAG + 8;
pub const GPU: usize = 1024;
pub const GAVE_UP: usize = 2048;
/// The GPU posts (sequence << 5) | rows in one 32-bit word, so posted
/// sequences wrap at 2^27 (tp.zig:69).
pub const SEQ_BITS: u32 = 27;

/// Whether post word `w` has reached sequence `seq`, modulo 2^27 (the GPU is
/// never 2^26 sequences ahead; tp.zig:71 postReached).
#[must_use]
pub fn post_reached(w: u32, seq: u32) -> bool {
    ((w >> 5).wrapping_sub(seq) & ((1 << SEQ_BITS) - 1)) < 1 << (SEQ_BITS - 1)
}

/// Whether wrapping counter `a` has reached `b` (host sequences and flag
/// values; never 2^31 apart; tp.zig:75 reached).
#[must_use]
pub fn reached(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// The receiving window's slot for layer i's prefill handoff (attention
/// layers are i % 4 == 3; tp.zig:79 layerSlot).
#[must_use]
pub fn layer_slot(i: usize) -> usize {
    let att = i / 4; // attention layers before i (3, 7, ... below it)
    PREFILL + (i - att) * DN_SLOT + att * ATT_SLOT
}

/// The host-visible job kinds the service loop relays (tp_job.zig's Kind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JobKind {
    #[default]
    Exchange,
    Reduce,
    Pick,
    Send,
}

/// A queued host job (tp_job.zig's Job's host fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostJob {
    pub kind: JobKind,
    pub value: u64,
    pub slot: u32,
    pub flag: usize,
    pub bytes: usize,
}

/// The host stand-in for the `Tp2` window and service thread (tp.zig:113).
/// It carries the exact word arithmetic and the local-serve path the two
/// wrap tests walk; the endpoint, pipelines and relays stay with the Metal
/// runner.
pub struct HostTp {
    pub rank: u32,
    pub peer: u32,
    pub local: bool,
    pub trace: bool,
    posted: AtomicU32,
    flag: AtomicU64,
    back: AtomicU64,
    seq: AtomicU32,
    queued: AtomicU32,
    stop: AtomicBool,
    failed: AtomicBool,
    quitting: AtomicBool,
    cause: AtomicU32,
    jobs: Mutex<VecDeque<HostJob>>,
    seqs: Mutex<Seqs>,
    pub last_seq: AtomicU32,
}

impl HostTp {
    /// A host stand-in at `start_seq` whose post word and flag hold the
    /// upstream test's initial values.
    #[must_use]
    pub fn local(start_seq: u32, flag: u64) -> HostTp {
        HostTp {
            rank: 0,
            peer: 1,
            local: true,
            trace: false,
            posted: AtomicU32::new(0),
            flag: AtomicU64::new(flag),
            back: AtomicU64::new(0),
            seq: AtomicU32::new(start_seq),
            queued: AtomicU32::new(start_seq),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            quitting: AtomicBool::new(false),
            cause: AtomicU32::new(0),
            jobs: Mutex::new(VecDeque::from([HostJob::default(); 1024])),
            seqs: Mutex::new(Seqs::default()),
            last_seq: AtomicU32::new(start_seq),
        }
    }

    pub fn word32(&self, off: usize) -> &AtomicU32 {
        assert_eq!(off, SYNC + GPU * 4, "host stand-in carries the post word only");
        &self.posted
    }

    fn word64(&self, off: usize) -> &AtomicU64 {
        match off {
            FLAG => &self.flag,
            BACK_FLAG => &self.back,
            _ => panic!("host stand-in carries FLAG and BACK_FLAG only"),
        }
    }

    /// A new sequence with its job queued for the service loop (tp.zig:329).
    pub fn queue(&self, job: HostJob) -> u32 {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let mut jobs = self.jobs.lock().expect("jobs");
        let len = jobs.len();
        jobs[(seq as usize) % len] = job;
        self.queued.store(seq, Ordering::Release);
        self.last_seq.store(seq, Ordering::Release);
        seq
    }

    /// Whether the local service loop has reached `value` on FLAG.
    #[must_use]
    pub fn flag_low(&self) -> u32 {
        self.flag.load(Ordering::Acquire) as u32
    }

    #[must_use]
    pub fn posted(&self) -> &AtomicU32 {
        &self.posted
    }

    /// The GPU posts `seq` with four rows (the tests' `(seq << 5) | 4`).
    pub fn post(&self, seq: u32) {
        self.posted
            .store(seq.wrapping_shl(5) | 4, Ordering::Release);
    }

    /// A drained exchange: the flag the GPU waits on set here, as if the
    /// peer's message had landed (its bytes stale; tp.zig:507).
    pub fn land(&self, x: u64) {
        if !reached(self.flag.load(Ordering::Acquire) as u32, x as u32) {
            self.flag.store(x, Ordering::Release);
        }
    }

    /// Each posted sequence: decode exchange (send part, wait for peer) or
    /// prefill send; local mode serves every job at once (tp.zig:462).
    pub fn service(&self, first: u32) {
        let mut seq = first;
        loop {
            let mut w = self.posted.load(Ordering::Acquire);
            while !post_reached(w, seq)
                || !reached(self.queued.load(Ordering::Acquire), seq)
            {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                std::hint::spin_loop();
                w = self.posted.load(Ordering::Acquire);
            }
            let job = {
                let jobs = self.jobs.lock().expect("jobs");
                jobs[(seq as usize) % jobs.len()]
            };
            if (self.local && job.kind != JobKind::Send) || self.failed.load(Ordering::Acquire) {
                // a failed link drains: the GPU never hangs
                if job.kind != JobKind::Send {
                    self.land(job.value);
                }
                seq = seq.wrapping_add(1);
                continue;
            }
            seq = seq.wrapping_add(1);
        }
    }

    /// Stop the service loop (tp.zig:308 stopService's flag store).
    pub fn stop_service(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// Upstream: `tp.zig:542` test helper `partNext`'s offset.
    #[must_use]
    pub fn part_next(seqs: Seqs) -> usize {
        send_r(seqs.next_reduce_slot())
    }

    /// The host waits until the window's word at `off` reaches `value`
    /// (tp.zig:416 hostWait).
    ///
    /// # Errors
    /// As [`tp_host_wait::wait`].
    pub fn host_wait(&self, off: usize, value: u64) -> Result<(), TpError> {
        let state = State {
            failed: &self.failed,
            quitting: &self.quitting,
            stop: &self.stop,
            peer: None,
            cause: Some(&self.cause),
        };
        tp_host_wait::wait(self.word64(off), value, &state, 10_000_000_000)
    }

    /// A sequence's state for the partNext walk.
    pub fn set_seqs(&self, seqs: Seqs) {
        *self.seqs.lock().expect("seqs") = seqs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// Mirrors tp.zig:83.
    #[test]
    fn control_words_are_distinct_and_inside_the_flag_page() {
        let mut words = Vec::new();
        for w in [
            FLAG,
            HELLO,
            SYNC_MODE,
            TAIL_FLAG,
            BACK_FLAG,
            MTP_FLAG,
            REQ_FLAG,
            CTRL_FLAG,
            ACK_FLAG,
            LIVE_FLAG,
            MARK_FLAG,
            MARK_READY,
        ] {
            words.push(w);
        }
        for i in 0..LAYERS {
            words.push(LAYER_FLAG + 8 * i);
        }
        for (i, &w) in words.iter().enumerate() {
            assert!(w >= FLAGS && w + 8 <= FLAGS + PAGE && w % 8 == 0, "{w}");
            for &o in &words[..i] {
                assert_ne!(o, w);
            }
        }
    }

    /// Mirrors tp.zig:99.
    #[test]
    fn prefill_slots_tile_the_region_without_overlap() {
        let mut end = PREFILL;
        for i in 0..LAYERS {
            assert_eq!(end, layer_slot(i));
            end += if i % 4 == 3 { ATT_SLOT } else { DN_SLOT };
        }
        assert_eq!(TAIL, end);
    }

    /// Stand-in for tp.zig:528's anonymous `_ = tp_seq` link walk (port-added).
    #[test]
    fn the_decode_message_module_is_linked() {
        let mut s = Seqs::default();
        let m = s.exchange();
        assert_eq!(m.slot, 1);
        assert_eq!(crate::tp_seq::bytes(crate::tp_seq::Kind::Exchange, 0, 2) + crate::tp_seq::bytes(crate::tp_seq::Kind::Exchange, 1, 2), 2 * 2560 * 2);
    }

    /// Mirrors tp.zig:532.
    #[test]
    fn post_words_and_counters_compare_across_their_wraps() {
        let top: u32 = 1 << SEQ_BITS;
        for seq in [1, top - 2, top - 1, top, top + 1, 0xffff_fffe, 0xffff_ffff, 0] {
            let w = seq.wrapping_shl(5) | 7; // the GPU's word: the sequence's low 27 bits
            assert!(post_reached(w, seq));
            assert!(post_reached(w, seq.wrapping_sub(5)));
            assert!(!post_reached(w, seq.wrapping_add(1)));
            assert!(reached(seq, seq));
            assert!(reached(seq.wrapping_add(3), seq));
            assert!(!reached(seq, seq.wrapping_add(1)));
        }
        assert!(!post_reached(0, 1)); // a fresh window: nothing posted
    }

    /// Mirrors tp.zig:542 (port-added host stand-in for the Metal/Fabric
    /// `Tp2`): the host service follows the GPU's posts across the 27-bit
    /// post wrap and the 32-bit counter wrap.
    #[test]
    fn the_host_service_follows_the_gpus_posts_across_the_27_bit_post_wrap_and_the_32_bit_counter_wrap() {
        for (start, start_flag) in [((1u32 << SEQ_BITS) - 4, 7u32), (0xffff_fffc, 0xffff_fffd)] {
            let tp = Arc::new(HostTp::local(start, u64::from(start_flag)));
            tp.post(start);
            let svc = Arc::clone(&tp);
            let th = std::thread::spawn(move || svc.service(start.wrapping_add(1)));
            let mut x = start_flag;
            let mut stuck = None;
            for _ in 0..8 {
                x = x.wrapping_add(1);
                let seq = tp.queue(HostJob {
                    kind: JobKind::Exchange,
                    value: u64::from(x),
                    ..HostJob::default()
                });
                std::thread::sleep(Duration::from_millis(2));
                // not before its post
                assert_ne!(tp.flag_low(), x);
                tp.post(seq);
                let t0 = Instant::now();
                while tp.flag_low() != x {
                    if t0.elapsed() > Duration::from_secs(1) {
                        stuck = Some("ServiceStuck");
                        break;
                    }
                    std::hint::spin_loop();
                }
                if stuck.is_some() {
                    break;
                }
            }
            tp.stop_service();
            th.join().expect("service thread");
            assert_eq!(stuck, None);
        }
    }

    /// Mirrors tp.zig:575 (port-added host stand-in): partNext and hostWait
    /// across the 32-bit wrap.
    #[test]
    fn part_next_and_host_wait_across_the_32_bit_wrap() {
        for x in [0xffff_fffeu32, 0xffff_ffff, 0] {
            // partNext names the slot `plain` sends the next partial from
            let mut seqs = Seqs {
                x: x.wrapping_add(7),
                r: x,
            };
            let at = HostTp::part_next(seqs);
            let m = seqs.reduce();
            assert_eq!(send_r(m.slot), at);
        }
        let tp = Arc::new(HostTp::local(0, 0));
        tp.word64(BACK_FLAG).store(0xffff_fffe, Ordering::Release);
        for call in [0xffff_ffffu64, 0, 1] {
            let peer = Arc::clone(&tp);
            let th = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                peer.word64(BACK_FLAG).store(call, Ordering::Release);
            });
            tp.host_wait(BACK_FLAG, call).unwrap();
            assert_eq!(call, tp.word64(BACK_FLAG).load(Ordering::Acquire));
            th.join().expect("peer thread");
        }
    }
}
