//! Flash Next's prompt states for the prompt cache: cache rows, DeltaNet
//! states and the n-gram tail at a mark.
//!
//! Port of `zig/src/families/flashnext/snapshot.zig`.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Gpu};

use crate::engine::Engine;
use crate::marks::Passed;
use crate::prompt::Prompt;
use crate::replay::{Buf, CS_ROW, PLE_TAIL, SO_ROW, WIDE};
use crate::shape::Shape;

const KEY_ROW: usize = 256 * 2; // a key or value row of one head (bf16)
const RAW_ROW: usize = 128 * 2; // an indexer key row (bf16)
const TAIL: usize = PLE_TAIL * WIDE * 2; // the n-gram conv tail's rows

/// Where a state's DeltaNet rows live: the prompt pass's slot pair, the one
/// layout snapshots are taken in today.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    Slots,
}

/// One kept state: its bytes, its position, the n-gram history there, the
/// layout that wrote it, its buffer's size and pool.
pub struct State {
    pub buf: Buffer,
    pub at: usize,
    pub hist: [i64; 2],
    pub bytes: usize,
    pub layout: Layout,
    pub cap: usize,
    pool: *mut Pool,
}

// Safety: the pool pointer is the engine's leaked one; a state lives in
// the prompt cache's store, which moves to the engine thread once and is
// only touched there (upstream's `*anyopaque` copies ride the same
// single-threaded discipline).
unsafe impl Send for State {}
unsafe impl Sync for State {}

/// A buffer's size for a state of `n` bytes: an eighth more, in 32 MiB
/// steps, so the same conversation's next state fits it.
pub fn capacity(n: usize) -> usize {
    (n + n / 8).next_multiple_of(32 << 20)
}

/// Why a save or restore refused.
#[derive(Debug, PartialEq)]
pub enum SnapshotError {
    /// the pass doesn't stand at `at` (a mark or the position)
    NotAtMark,
    /// the parts' bytes disagree with the layout's math
    Size,
    /// the state's layout isn't the one this engine writes
    Layout,
    Gpu(String),
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SnapshotError::NotAtMark => write!(f, "the pass does not stand at the mark"),
            SnapshotError::Size => write!(f, "the state's parts disagree with its bytes"),
            SnapshotError::Layout => write!(f, "the state's layout is not this engine's"),
            SnapshotError::Gpu(m) => write!(f, "gpu: {m}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Kept states' buffers: a dropped one waits for the next save, and one is
/// readied ahead (its pages touched) while the engine idles.
#[derive(Default)]
pub struct Pool {
    bufs: [Option<Buffer>; 2],
    caps: [usize; 2],
    /// the bytes of the last state saved: the next is about this, a turn or
    /// so longer
    pub last: usize,
    /// the prompt cache's budget: a buffer pads a state only up to it
    pub max: usize,
}

/// What readying gives way to: a request waiting for the engine.
pub type Waiting<'a> = &'a dyn Fn() -> bool;

/// What readying did.
#[derive(Debug, Default, Clone, Copy)]
pub struct Readied {
    pub cap: usize,
    pub touched: usize,
}

impl Pool {
    /// A new buffer's size for a state of `n` bytes: its capacity, but no
    /// more than the budget when the state itself fits.
    pub fn size(&self, n: usize) -> usize {
        if n <= self.max {
            capacity(n).min(self.max)
        } else {
            capacity(n)
        }
    }

    /// The smallest free buffer that holds `n` bytes without wasting half
    /// again.
    fn fitting(&self, n: usize) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, (b, cap)) in self.bufs.iter().zip(self.caps.iter()).enumerate() {
            if b.is_some()
                && *cap >= n
                && *cap <= capacity(n) + capacity(n) / 2
                && (best.is_none() || *cap < self.caps[best.unwrap()])
            {
                best = Some(i);
            }
        }
        best
    }

    /// Whether a state of `n` bytes would take a free buffer (no new
    /// storage).
    pub fn fits(&self, n: usize) -> bool {
        self.fitting(n).is_some()
    }

    /// The free buffers' bytes.
    pub fn spare(&self) -> usize {
        self.bufs
            .iter()
            .zip(self.caps.iter())
            .map(|(b, cap)| if b.is_some() { *cap } else { 0 })
            .sum()
    }

    /// Free buffers go, the largest first, until at most `room` bytes stay
    /// free.
    pub fn trim(&mut self, room: usize) {
        while self.spare() > room {
            // the largest free buffer goes (upstream's own nested ifs,
            // flattened: 0 free → free 1; else the larger cap)
            let i = if self.bufs[1].is_none() || self.caps[0] >= self.caps[1] {
                0
            } else {
                1
            };
            if self.bufs[i].is_some() {
                self.bufs[i] = None;
                self.caps[i] = 0;
            }
        }
    }

    /// A free buffer that holds `n` bytes, else a new one.
    fn take(&mut self, gpu: &Gpu, n: usize) -> (Buffer, usize) {
        if let Some(i) = self.fitting(n) {
            let buf = self.bufs[i].take().expect("fitting found a buffer");
            let cap = self.caps[i];
            self.caps[i] = 0;
            return (buf, cap);
        }
        let cap = self.size(n);
        (gpu.buffer_with_len(cap), cap)
    }

    /// A buffer back: into a free slot, else in place of a smaller one,
    /// else dropped (the port's Buffers drop with the wrapper).
    fn give(&mut self, buf: Buffer, cap: usize) {
        let slot = if self.bufs[1].is_none() {
            1
        } else if self.caps[0] <= self.caps[1] {
            0
        } else {
            1
        };
        if let Some(_old) = &self.bufs[slot] {
            if self.caps[slot] >= cap {
                return; // the buffer drops with `buf`
            }
        }
        self.bufs[slot] = Some(buf);
        self.caps[slot] = cap;
    }

    /// Idle: a free buffer for the next state (the last one's and `more`
    /// bytes) inside `room`, paged in until a request waits.
    pub fn ready(&mut self, gpu: &Gpu, more: usize, waiting: Waiting<'_>, room: usize) -> Readied {
        if self.last == 0 {
            return Readied::default();
        }
        let n = self.last + more;
        for (b, cap) in self.bufs.iter().zip(self.caps.iter()) {
            if b.is_some() && *cap >= n {
                return Readied::default();
            }
        }
        let cap = self.size(n);
        if cap > room || waiting() {
            return Readied::default();
        }
        let buf = gpu.buffer_with_len(cap);
        // the pages page in as the host touches them; a request cuts it short
        let mut done = 0usize;
        {
            let mut b = buf.clone();
            let bytes = b.as_mut_ptr_bytes();
            while done < cap && !waiting() {
                let end = cap.min(done + (64 << 20));
                bytes[done..end].fill(0);
                done = end;
            }
        }
        self.give(buf, cap);
        Readied { cap, touched: done }
    }
}

/// The layout the engine's prompt pass keeps DeltaNet states in (a decode
/// path with in-place states adds its own).
fn layout_of(_e: &Engine) -> Layout {
    Layout::Slots
}

/// A state's buffer layout for the disk: DeltaNet states, each layer's two
/// key and two value heads and indexer keys, a tail (upstream
/// `snapshot.zig:149  ShapeLayout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeLayout {
    pub deltanet: usize,
    pub layers: usize,
    pub key_row: usize,
    pub raw_row: usize,
    pub tail: usize,
}

/// The shape-specific row sizes and layer counts of a state
/// (`snapshot.zig:151  shapeFor`).
#[must_use]
pub fn shape_for(s: Shape, has_mtp: bool) -> ShapeLayout {
    ShapeLayout {
        deltanet: s.linear_layers() * (s.cs_row_bytes() + s.so_row_bytes()),
        layers: s.attention_layer_count(has_mtp),
        key_row: s.head_dim * 2,
        raw_row: s.index_dim * 2,
        tail: PLE_TAIL * s.wide() * 2,
    }
}

/// Bytes of a state after `at` tokens for shape `s`: the DeltaNet states,
/// attention layers' keys, values and indexer keys, the tail
/// (`snapshot.zig:169  bytesFor`).
#[must_use]
pub fn bytes_for(s: Shape, has_mtp: bool, at: usize) -> usize {
    let l = shape_for(s, has_mtp);
    l.deltanet + l.layers * at * (4 * l.key_row + l.raw_row) + l.tail
}

/// Bytes of a state after `at` tokens: 36 DeltaNet states, 13 layers of
/// keys, values and indexer keys, the tail (upstream `snapshot.zig:174
/// bytes`, which delegates to `bytesFor` for the 125B shape with MTP).
pub fn bytes(at: usize) -> usize {
    bytes_for(crate::shape::FLASHNEXT_125B, true, at)
}

/// The pieces in one order: DeltaNet states (from the pass's mark when it
/// ran past), each attention layer's rows [0, at), the head's, the tail
/// (upstream snapshot.zig:126  parts).
fn parts(
    m: &crate::replay::Model,
    at: usize,
    passed: Option<&Passed>,
    out: &mut [Part],
) -> usize {
    let mut n = 0usize;
    let mut li = 0usize;
    for l in &m.layers {
        if l.linear {
            if let Some(ps) = passed {
                let k = m.marks.as_ref().expect("the mark slots");
                out[n] = Part { live: k.cs_at(li, ps.slot), len: CS_ROW };
                out[n + 1] = Part { live: k.so_at(li, ps.slot), len: SO_ROW };
            } else {
                out[n] = Part {
                    live: Buf { b: l.cs[m.state].b.clone(), off: l.cs[m.state].off + m.state_row * CS_ROW },
                    len: CS_ROW,
                };
                out[n + 1] = Part {
                    live: Buf { b: l.so[m.state].b.clone(), off: l.so[m.state].off + m.state_row * SO_ROW },
                    len: SO_ROW,
                };
            }
            n += 2;
            li += 1;
        }
    }
    for l in &m.layers {
        if !l.linear {
            n += rows(&l.keys, &l.vals, &l.raw, at, &mut out[n..]);
        }
    }
    let h = &m.mtp;
    n += rows(&h.keys, &h.vals, &h.raw, at, &mut out[n..]);
    out[n] = Part {
        live: passed.map(|ps| ps.tail.clone()).unwrap_or_else(|| m.ple.cin.clone()),
        len: TAIL,
    };
    n + 1
}

/// One attention layer's (or the head's) five rows (upstream
/// snapshot.zig:150  rows).
fn rows(keys: &Buf, vals: &Buf, raw: &Buf, at: usize, out: &mut [Part]) -> usize {
    for hd in 0..2 {
        out[hd] = Part {
            live: Buf { b: keys.b.clone(), off: keys.off + hd * CAP * KEY_ROW },
            len: at * KEY_ROW,
        };
        out[2 + hd] = Part {
            live: Buf { b: vals.b.clone(), off: vals.off + hd * CAP * KEY_ROW },
            len: at * KEY_ROW,
        };
    }
    out[4] = Part { live: raw.clone(), len: at * RAW_ROW };
    5
}

#[derive(Clone)]
struct Part {
    live: Buf,
    len: usize,
}

const MAX_PARTS: usize = 36 * 2 + 13 * 5 + 1;

use crate::replay::CAP;

/// Copies each part between the live buffers and `buf` (to_buf: save) on
/// the engine's queue, and waits (upstream snapshot.zig:158  copy).
fn copy(
    e: &mut Engine,
    buf: &Buffer,
    at: usize,
    to_buf: bool,
    passed: Option<&Passed>,
) -> Result<(), SnapshotError> {
    // the engine's aliasing seam (the same one generate_from documents)
    let r_raw = e.r as *mut crate::replay::Run;
    let m_raw = e.m as *mut crate::replay::Model;
    let pr_raw = e.pr as *mut Prompt;
    let r: &mut crate::replay::Run = unsafe { &mut *r_raw };
    let m: &crate::replay::Model = unsafe { &*m_raw };
    let pr: &Prompt = unsafe { &*pr_raw };
    let mut list: [Part; MAX_PARTS] =
        std::array::from_fn(|_| Part { live: Buf { b: buf.clone(), off: 0 }, len: 0 });
    let n = parts(m, at, passed, &mut list);
    let pass = r.gpu.command().compute();
    {
        let enc = pass.encoder();
        let mut off = 0usize;
        for p in &list[..n] {
            if p.len == 0 {
                continue;
            }
            let kept = Buf { b: buf.clone(), off };
            if to_buf {
                pr.copy_words(r, &enc, &p.live, &kept, p.len / 4);
            } else {
                pr.copy_words(r, &enc, &kept, &p.live, p.len / 4);
            }
            off += p.len;
        }
    }
    let (start, end) = pass.submit_spanned().map_err(SnapshotError::Gpu)?;
    let m: &mut crate::replay::Model = unsafe { &mut *m_raw };
    m.gpu_seconds += end - start;
    let _ = start;
    if off_total(&list, n) != bytes(at) {
        return Err(SnapshotError::Size);
    }
    Ok(())
}

fn off_total(list: &[Part], n: usize) -> usize {
    list[..n].iter().map(|p| p.len).sum()
}

/// The live state after `at` prompt tokens into a new buffer; the prompt
/// pass stands at `at`, or its last call passed it (upstream
/// snapshot.zig:172  save).
pub fn save(e: &mut Engine, at: usize) -> Result<Box<State>, SnapshotError> {
    let passed: Option<Passed> = match &e.passed {
        Some(ps) if ps.at == at => Some(ps.clone()),
        _ => None,
    };
    let at_mark = at != 0 && (passed.is_some() || e.m.pos == at);
    if !at_mark {
        return Err(SnapshotError::NotAtMark);
    }
    let n = bytes(at);
    let gpu = e.gpu.clone();
    let (buf, cap) = e.snap_pool_mut().take(&gpu, n);
    let copy_res = copy(e, &buf, at, true, passed.as_ref());
    if let Err(err) = copy_res {
        e.snap_pool_mut().give(buf, cap);
        return Err(err);
    }
    let hist = match &passed {
        Some(ps) => ps.hist,
        None => e.m.ple.hist,
    };
    let st = Box::new(State {
        buf,
        at,
        hist,
        bytes: n,
        layout: layout_of(e),
        cap,
        pool: e.snap_pool_ptr(),
    });
    e.snap_pool_mut().last = n;
    Ok(st)
}

/// The live state becomes `st`'s: the next prompt chunk starts at its
/// position (generateFrom with from = st.at; upstream snapshot.zig:188
/// restore).
pub fn restore(e: &mut Engine, st: &State) -> Result<(), SnapshotError> {
    if st.layout != layout_of(e) {
        return Err(SnapshotError::Layout); // the store drops it and the pass starts at 0
    }
    // a clean model if a copy fails; indexer blocks pool again from the
    // restored keys (same kernel, same bits)
    e.host_mode_raw();
    {
        let m = &mut *e.m;
        m.reset();
    }
    copy(e, &st.buf, st.at, false, None)?;
    {
        let m = &mut *e.m;
        m.pos = st.at;
        m.ple.hist = st.hist;
    }
    Ok(())
}

/// A state back: into its pool, else dropped (upstream snapshot.zig:198
/// drop).
pub fn drop_state(st: Box<State>) {
    let pool = st.pool;
    let buf = unsafe { std::ptr::read(&st.buf) };
    let cap = st.cap;
    drop(st);
    unsafe { (*pool).give(buf, cap) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state's parts add up to its bytes (upstream's test).
    #[test]
    fn the_state_bytes_pin() {
        assert_eq!(36 * (CS_ROW + SO_ROW) + 184_320, bytes(0));
        assert_eq!(13 * 2304, bytes(1) - bytes(0));
    }

    /// A new buffer pads a state an eighth, in 32 MiB steps, but never past
    /// the budget a state fits (upstream's test).
    #[test]
    fn the_pool_size_pin() {
        let p = Pool { max: 1 << 30, ..Default::default() };
        assert_eq!(704 << 20, p.size(600 << 20));
        assert_eq!(1 << 30, p.size(1000 << 20));
        assert_eq!(capacity(1100 << 20), p.size(1100 << 20));
    }

    /// The pool's reuse: a fitting free buffer serves, a dropped one comes
    /// back, trim and ready obey the room.
    #[test]
    fn the_pool_round_trips() {
        let Some(gpu) = Gpu::open() else {
            eprintln!("no gpu; the pool test skips");
            return;
        };
        let mut p = Pool { max: 1 << 30, ..Default::default() };
        // a state takes a fresh padded buffer
        let (buf, cap) = p.take(&gpu, 100 << 20);
        assert_eq!(capacity(100 << 20), cap);
        // back into the pool: the next state of the same size fits free
        p.give(buf, cap);
        assert!(p.fits(100 << 20));
        assert_eq!(cap, p.spare());
        // take again: the same buffer serves
        let (_buf2, cap2) = p.take(&gpu, 100 << 20);
        assert_eq!(cap, cap2);
        assert!(p.spare() == 0);
        // ready: a buffer for the next state, touched until the wait fires
        p.last = 100 << 20;
        let checks = std::cell::Cell::new(0u32);
        let waiting = ||
        // a few checks then a wait (the page-in loop checks per 64 MiB step)
        {
            checks.set(checks.get() + 1);
            checks.get() > 3
        };
        let readied = p.ready(&gpu, 1 << 20, &waiting, 1 << 40);
        assert!(readied.cap >= capacity((100 << 20) + (1 << 20)));
        assert!(readied.touched > 0 && readied.touched <= readied.cap);
        // trim down to the room
        p.trim(0);
        assert_eq!(0, p.spare());
    }
}
