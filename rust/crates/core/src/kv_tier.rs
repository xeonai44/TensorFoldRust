//! A host tier for the page pool: logical pages whose canonical rows live in
//! host RAM, cached by device frames.
//!
//! Port of `zig/src/core/kv_tier.zig` (436 lines).
//!
//! Adaptations to Rust:
//! - The host store is an owned `Vec<u8>` rather than a borrowed slice.
//! - Allocator arguments are gone; allocations are infallible `Vec`
//!   operations, so the `OutOfMemory` error and the allocator-capacity
//!   bookkeeping (`ensureUnusedCapacity`/`appendAssumeCapacity`) disappear.
//! - The pool's freed hook is a boxed closure over an `Rc<RefCell<_>>` mapping
//!   state, because Rust has no pointer back to the enclosing `Tier`; the
//!   mapping fields are exposed through accessors instead of public arrays.
//! - The field called `gen` upstream is `generation` (`gen` is reserved in
//!   Rust 2024).

use std::cell::RefCell;
use std::rc::Rc;

use crate::kv_pool::{self as kv, CoverError, Pool, Table};
use crate::wyhash::Wyhash;

/// No frame (for a page) or no page (for a frame) (`kv_tier.zig:7 none`).
pub const NONE: u32 = u32::MAX;

/// What the ranks of one model agree on before they open a tier: the smallest
/// of each (`kv_tier.zig:10 Shape`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub host_pages: usize,
    pub frames: usize,
}

impl Shape {
    /// The smaller of each field, rank agreement (`kv_tier.zig:14 agree`).
    pub fn agree(a: Shape, b: Shape) -> Shape {
        Shape {
            host_pages: a.host_pages.min(b.host_pages),
            frames: a.frames.min(b.frames),
        }
    }
}

/// A deliberate bug a test turns on to show that the check beside it fails
/// without the rule: never set outside tests (`kv_tier.zig:20 Fault`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fault {
    #[default]
    None,
    KeepGeneration,
    IgnorePins,
    IgnoreDirty,
    UnpinnedDirty,
    KeepFailedMiss,
}

/// A page a call pinned: its frame, the frame's generation, and whether the
/// family must copy the page in (`kv_tier.zig:23 Fill`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub page: u32,
    pub frame: u32,
    pub generation: u32,
    pub miss: bool,
}

/// A page's frame as a device table saw it: current while the frame's
/// generation is the same (`kv_tier.zig:26 Ticket`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ticket {
    pub frame: u32,
    pub generation: u32,
}

/// A stream's reservation in both currencies: pages (the pool's lease) and the
/// frames it may pin at once (`kv_tier.zig:29 Lease`).
#[derive(Clone, Debug, Default)]
pub struct Lease {
    pub pages: kv::Lease,
    pub frames: usize,
    /// One entry per pin, a page id.
    pub pins: Vec<u32>,
    /// Frames lent to the stream: mapped to no page, the family's to manage.
    pub lent: Vec<u32>,
}

/// The tier's counts (`kv_tier.zig:36 Census`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub frames: usize,
    pub free: usize,
    pub resident: usize,
    pub pinned: usize,
    pub dirty: usize,
    pub promised: usize,
    pub lent: usize,
}

/// A tier refusal (`kv_tier.zig`'s error names). The allocator's `OutOfMemory`
/// is absent because Rust's `Vec` allocation is infallible here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTierGeometry,
    FrameMemory,
    LaneMemory,
    NotPinned,
    Dirty,
    Unsynced,
    Broken,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTierGeometry => "BadTierGeometry",
            Error::FrameMemory => "FrameMemory",
            Error::LaneMemory => "LaneMemory",
            Error::NotPinned => "NotPinned",
            Error::Dirty => "Dirty",
            Error::Unsynced => "Unsynced",
            Error::Broken => "Broken",
        })
    }
}

impl std::error::Error for Error {}

/// The mapping arrays the pool's freed hook also mutates
/// (`kv_tier.zig:38-54 Tier`'s allocation-backed state).
struct State {
    /// Per page: its frame or `NONE`.
    frame_of: Vec<u32>,
    /// Per page: the frame holds rows the host store lacks.
    dirty: Vec<bool>,
    /// Per frame: its page or `NONE`.
    page_of: Vec<u32>,
    /// Per frame: changes whenever the frame stops holding the page it held.
    generation: Vec<u32>,
    /// Per frame: the LRU clock at its last use.
    stamp: Vec<u64>,
    /// Per frame: calls reading it.
    pinned: Vec<u32>,
    free_frames: Vec<u32>,
    /// Per frame: lent to a lease.
    lent_mark: Vec<bool>,
    nfree: usize,
    /// Frames promised, summed over leases.
    promised: usize,
    /// Frames lent, summed over leases.
    nlent: usize,
    clock: u64,
    fault: Fault,
}

impl State {
    /// `touch` (`kv_tier.zig:252`).
    fn touch(&mut self, id: u32) {
        let f = self.frame_of[id as usize];
        if f == NONE {
            return;
        }
        self.clock += 1;
        self.stamp[f as usize] = self.clock;
    }

    /// `victim` (`kv_tier.zig:399`): the mapped frame with the oldest stamp,
    /// not pinned and with no unflushed rows (lowest index among equals).
    fn victim(&self) -> Option<u32> {
        let mut best: Option<u32> = None;
        for (f, &p) in self.page_of.iter().enumerate() {
            if p == NONE {
                continue;
            }
            if self.pinned[f] > 0 && self.fault != Fault::IgnorePins {
                continue;
            }
            if self.dirty[p as usize] && self.fault != Fault::IgnoreDirty {
                continue;
            }
            if best.is_none_or(|b| self.stamp[f] < self.stamp[b as usize]) {
                best = Some(f as u32);
            }
        }
        best
    }

    /// `unmap` (`kv_tier.zig:411`): the frame stops holding its page; the
    /// generation moves on so a table naming it is stale.
    fn unmap(&mut self, f: u32) {
        let fi = f as usize;
        let p = self.page_of[fi];
        if self.dirty[p as usize] && self.fault != Fault::IgnoreDirty {
            panic!("kv tier: frame {f} dropped with page {p} unflushed");
        }
        self.frame_of[p as usize] = NONE;
        self.dirty[p as usize] = false;
        self.page_of[fi] = NONE;
        if self.fault != Fault::KeepGeneration {
            self.generation[fi] = self.generation[fi].wrapping_add(1);
        }
    }

    /// `takeFrame` (`kv_tier.zig:388`): a free frame, or the least recently
    /// used unpinned one dropped.
    fn take_frame(&mut self) -> Option<u32> {
        if self.nfree > 0 {
            self.nfree -= 1;
            return Some(self.free_frames[self.nfree]);
        }
        let f = self.victim()?;
        self.unmap(f);
        Some(f)
    }

    /// `freed` (`kv_tier.zig:421`): the pool freed `id` (its last holder let
    /// go): its frame is free again.
    fn freed(&mut self, id: u32) {
        let f = self.frame_of[id as usize];
        if f == NONE {
            return;
        }
        if self.pinned[f as usize] != 0 && self.fault == Fault::None {
            panic!("kv tier: page {id} freed while pinned");
        }
        // the page is gone: rows nobody can read need no flush
        self.dirty[id as usize] = false;
        self.unmap(f);
        let nf = self.nfree;
        self.free_frames[nf] = f;
        self.nfree += 1;
    }
}

/// The host tier: logical pages in host RAM and the device frames caching them
/// (`kv_tier.zig:38 Tier`).
pub struct Tier {
    /// Logical pages; the host store holds `pool.total()` of them.
    pub pool: Pool,
    /// Canonical rows, `pool.total() * page_bytes`.
    host: Vec<u8>,
    state: Rc<RefCell<State>>,
}

impl Tier {
    /// In place (the pool's release hook points here): `host.len / page_bytes`
    /// logical pages, `frames` frames (`kv_tier.zig:57 init`).
    ///
    /// # Errors
    /// [`Error::BadTierGeometry`] on zero page bytes, a partial host page,
    /// zero frames or zero pages, before any mapping storage is built.
    pub fn init(host: Vec<u8>, frames: usize, page_bytes: u64) -> Result<Tier, Error> {
        if page_bytes == 0
            || (host.len() as u64) % page_bytes != 0
            || frames == 0
            || host.is_empty()
        {
            return Err(Error::BadTierGeometry);
        }
        let npages = (host.len() as u64 / page_bytes) as usize;
        let pool = Pool::init(npages, page_bytes);
        let mut free_frames = vec![0u32; frames];
        for (i, f) in free_frames.iter_mut().enumerate() {
            *f = (frames - 1 - i) as u32; // frame 0 first
        }
        let state = Rc::new(RefCell::new(State {
            frame_of: vec![NONE; npages],
            dirty: vec![false; npages],
            page_of: vec![NONE; frames],
            generation: vec![0; frames],
            stamp: vec![0; frames],
            pinned: vec![0; frames],
            free_frames,
            lent_mark: vec![false; frames],
            nfree: frames,
            promised: 0,
            nlent: 0,
            clock: 0,
            fault: Fault::None,
        }));
        let hook = Rc::clone(&state);
        let mut tier = Tier { pool, host, state };
        tier.pool.freed = Some(Box::new(move |id| {
            State::freed(&mut hook.borrow_mut(), id);
        }));
        Ok(tier)
    }

    /// Rust's drop releases the pool and arrays; upstream's `deinit` is not
    /// needed. Kept to make explicit teardown readable in ports.
    pub fn deinit(self) {}

    pub fn count(&self) -> usize {
        self.state.borrow().page_of.len()
    }

    pub fn shape(&self) -> Shape {
        Shape {
            host_pages: self.pool.total(),
            frames: self.count(),
        }
    }

    /// Upstream `tier.fault` (tests only).
    pub fn fault(&self) -> Fault {
        self.state.borrow().fault
    }

    /// Upstream `tier.fault = fault` (tests only).
    pub fn set_fault(&mut self, fault: Fault) {
        self.state.borrow_mut().fault = fault;
    }

    /// Upstream `tier.gen[f]` (tests and diagnostics).
    pub fn generation(&self, frame: u32) -> u32 {
        self.state.borrow().generation[frame as usize]
    }

    /// Upstream `tier.page_of[f]`.
    pub fn page_of(&self, frame: u32) -> u32 {
        self.state.borrow().page_of[frame as usize]
    }

    /// Upstream `tier.frame_of[p]`.
    pub fn frame_of(&self, page: u32) -> u32 {
        self.state.borrow().frame_of[page as usize]
    }

    /// Upstream `tier.dirty[p]`.
    pub fn is_dirty(&self, page: u32) -> bool {
        self.state.borrow().dirty[page as usize]
    }

    /// Upstream `tier.nfree`.
    pub fn nfree(&self) -> usize {
        self.state.borrow().nfree
    }

    /// Upstream `tier.promised`.
    pub fn promised(&self) -> usize {
        self.state.borrow().promised
    }

    /// Upstream `tier.nlent`.
    pub fn lent(&self) -> usize {
        self.state.borrow().nlent
    }

    /// Promise `pages` pages and `n` frames to `l`, or neither: `FrameMemory`
    /// or `LaneMemory`, whichever does not fit (`kv_tier.zig:112 reserve`).
    ///
    /// # Errors
    /// [`Error::FrameMemory`] when the frame promise does not fit;
    /// [`Error::LaneMemory`] when the page promise does not fit.
    pub fn reserve(&mut self, l: &mut Lease, pages: usize, n: usize) -> Result<(), Error> {
        {
            let st = self.state.borrow();
            if st.promised + n > st.page_of.len() {
                return Err(Error::FrameMemory);
            }
        }
        self.pool
            .promise(&mut l.pages, pages)
            .map_err(|_| Error::LaneMemory)?;
        self.state.borrow_mut().promised += n;
        l.frames += n;
        Ok(())
    }

    /// Whether `pages` and `n` frames could be promised now (the store's idle
    /// pages counted) (`kv_tier.zig:120 fits`).
    pub fn fits(&self, pages: usize, n: usize) -> bool {
        let st = self.state.borrow();
        st.promised + n <= st.page_of.len() && self.pool.fits(pages)
    }

    /// `l` covers `n` pages, as `Pool.cover` (`kv_tier.zig:125 cover`).
    ///
    /// # Errors
    /// The pool's refusal for a spent promise or the table's write.
    pub fn cover(
        &mut self,
        l: &mut Lease,
        n: usize,
        table: Option<&mut dyn Table>,
    ) -> Result<(), CoverError> {
        self.pool.cover(&mut l.pages, n, table)
    }

    /// The frame of `id`, if it has one (`kv_tier.zig:130 resident`).
    pub fn resident(&self, id: u32) -> Option<Ticket> {
        let st = self.state.borrow();
        let f = st.frame_of[id as usize];
        if f == NONE {
            None
        } else {
            Some(Ticket {
                frame: f,
                generation: st.generation[f as usize],
            })
        }
    }

    /// Whether a table entry written from `tk` still names `id`'s rows
    /// (`kv_tier.zig:136 valid`).
    pub fn valid(&self, id: u32, tk: Ticket) -> bool {
        let st = self.state.borrow();
        st.page_of[tk.frame as usize] == id && st.generation[tk.frame as usize] == tk.generation
    }

    /// Pin `id` in the lease's `frames` until its device work ends: a frame,
    /// or a miss to copy `host_page(id)` in (`kv_tier.zig:141 pin`).
    ///
    /// # Errors
    /// [`Error::FrameMemory`] when the lease's frame promise is full or no
    /// frame can be freed.
    pub fn pin(&mut self, l: &mut Lease, id: u32) -> Result<Fill, Error> {
        if self.pool.refs[id as usize] == 0 {
            panic!("kv tier: page {id} pinned while free");
        }
        if l.pins.len() + l.lent.len() >= l.frames {
            return Err(Error::FrameMemory);
        }
        let mut st = self.state.borrow_mut();
        let mut miss = false;
        if st.frame_of[id as usize] == NONE {
            let Some(f) = st.take_frame() else {
                return Err(Error::FrameMemory);
            };
            st.page_of[f as usize] = id;
            st.frame_of[id as usize] = f;
            miss = true;
        }
        let f = st.frame_of[id as usize];
        st.pinned[f as usize] += 1;
        st.touch(id);
        let generation = st.generation[f as usize];
        drop(st);
        l.pins.push(id);
        Ok(Fill {
            page: id,
            frame: f,
            generation,
            miss,
        })
    }

    /// Pin every page of `ids` into `out`, or none of them (`kv_tier.zig:160
    /// fill`).
    ///
    /// # Errors
    /// The failure of the pin that did not fit; the pins made before it are
    /// undone and a failed batch's misses are unmapped.
    pub fn fill(&mut self, l: &mut Lease, ids: &[u32], out: &mut [Fill]) -> Result<(), Error> {
        assert!(out.len() >= ids.len());
        let mut done = 0usize;
        for (i, &id) in ids.iter().enumerate() {
            match self.pin(l, id) {
                Ok(f) => {
                    out[i] = f;
                    done += 1;
                }
                Err(e) => {
                    for &prev in &ids[..done] {
                        let _ = self.unpin(l, prev);
                    }
                    for o in out[..done].iter().copied() {
                        self.undo(o);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// The frame a failed batch took for a miss goes back unmapped (generation
    /// moved on), unless something pins it (`kv_tier.zig:174 undo`).
    fn undo(&mut self, o: Fill) {
        let mut st = self.state.borrow_mut();
        if st.fault == Fault::KeepFailedMiss
            || !o.miss
            || st.frame_of[o.page as usize] != o.frame
            || st.pinned[o.frame as usize] != 0
        {
            return;
        }
        st.unmap(o.frame);
        let nf = st.nfree;
        st.free_frames[nf] = o.frame;
        st.nfree += 1;
    }

    /// One pin of `id` fewer. Dirty: the last pin of a page whose rows the
    /// host store lacks cannot go (sync it first) (`kv_tier.zig:182 unpin`).
    ///
    /// # Errors
    /// [`Error::NotPinned`] when this lease does not pin `id`;
    /// [`Error::Dirty`] when it holds the last pin of a dirty page.
    pub fn unpin(&mut self, l: &mut Lease, id: u32) -> Result<(), Error> {
        let Some(i) = l.pins.iter().rposition(|&p| p == id) else {
            return Err(Error::NotPinned);
        };
        let st = self.state.borrow();
        let f = st.frame_of[id as usize];
        if st.pinned[f as usize] == 1
            && st.dirty[id as usize]
            && st.fault != Fault::IgnoreDirty
        {
            return Err(Error::Dirty);
        }
        drop(st);
        l.pins.remove(i);
        self.state.borrow_mut().pinned[f as usize] -= 1;
        Ok(())
    }

    /// Lend `n` frames to `l` for its life: mapped to no page, never a victim,
    /// counted in its promise like pins (`kv_tier.zig:193 lend`).
    ///
    /// # Errors
    /// [`Error::FrameMemory`] when the lease's promise or the free frames do
    /// not cover `n`; frames taken before the failure go back.
    pub fn lend(&mut self, l: &mut Lease, n: usize) -> Result<(), Error> {
        if l.pins.len() + l.lent.len() + n > l.frames {
            return Err(Error::FrameMemory);
        }
        let mut taken = 0usize;
        while taken < n {
            let next = self.state.borrow_mut().take_frame();
            let Some(f) = next else {
                let keep = l.lent.len() - taken;
                self.give_back_to(l, keep);
                return Err(Error::FrameMemory);
            };
            {
                let mut st = self.state.borrow_mut();
                let fi = f as usize;
                st.generation[fi] = st.generation[fi].wrapping_add(1);
                st.lent_mark[fi] = true;
                st.nlent += 1;
            }
            l.lent.push(f);
            taken += 1;
        }
        Ok(())
    }

    /// Lend `l` `n` consecutive free frames (a family's state run) for its
    /// life; the first frame, or `FrameMemory` (`kv_tier.zig:208 lendRun`).
    ///
    /// # Errors
    /// [`Error::FrameMemory`] when `n` is zero, past the promise, or no run
    /// of `n` free frames exists.
    pub fn lend_run(&mut self, l: &mut Lease, n: usize) -> Result<u32, Error> {
        if n == 0 || l.pins.len() + l.lent.len() + n > l.frames {
            return Err(Error::FrameMemory);
        }
        let start = {
            let st = self.state.borrow();
            let mut run = 0usize;
            let mut found = None;
            for f in 0..st.page_of.len() {
                if st.page_of[f] == NONE && !st.lent_mark[f] {
                    run += 1;
                } else {
                    run = 0;
                }
                if run == n {
                    found = Some(f + 1 - n);
                    break;
                }
            }
            found.ok_or(Error::FrameMemory)?
        };
        {
            let mut st = self.state.borrow_mut();
            let end = start + n;
            let mut kept = 0usize;
            for i in 0..st.nfree {
                let f = st.free_frames[i] as usize;
                if f < start || f >= end {
                    st.free_frames[kept] = f as u32;
                    kept += 1;
                }
            }
            st.nfree = kept;
            for f in start..end {
                st.generation[f] = st.generation[f].wrapping_add(1);
                st.lent_mark[f] = true;
                st.nlent += 1;
            }
        }
        for f in start..start + n {
            l.lent.push(f as u32);
        }
        Ok(start as u32)
    }

    /// The frames lent to `l` go back to the free frames, their generation
    /// moved on (`kv_tier.zig:236 giveBack`).
    pub fn give_back(&mut self, l: &mut Lease) {
        self.give_back_to(l, 0);
    }

    fn give_back_to(&mut self, l: &mut Lease, keep: usize) {
        let mut st = self.state.borrow_mut();
        while l.lent.len() > keep {
            let f = l.lent.pop().expect("lent keeps its entries");
            let fi = f as usize;
            st.generation[fi] = st.generation[fi].wrapping_add(1);
            st.lent_mark[fi] = false;
            let nf = st.nfree;
            st.free_frames[nf] = f;
            st.nfree += 1;
            st.nlent -= 1;
        }
    }

    /// The LRU clock moves on for `id` (a hit the device saw, or a call that
    /// read it) (`kv_tier.zig:252 touch`).
    pub fn touch(&mut self, id: u32) {
        self.state.borrow_mut().touch(id);
    }

    /// Rows were written into `id`'s frame, which `l` pins: the host store
    /// lacks them until `sync` (`kv_tier.zig:260 markDirty`).
    ///
    /// # Errors
    /// [`Error::NotPinned`] when this lease does not pin `id`.
    pub fn mark_dirty(&mut self, l: &Lease, id: u32) -> Result<(), Error> {
        let mut st = self.state.borrow_mut();
        if st.fault != Fault::UnpinnedDirty && !l.pins.contains(&id) {
            return Err(Error::NotPinned);
        }
        if st.frame_of[id as usize] == NONE {
            panic!("kv tier: page {id} written with no frame");
        }
        st.dirty[id as usize] = true;
        Ok(())
    }

    /// The family copied `id`'s frame to `host_page(id)`: the frame may be
    /// dropped (`kv_tier.zig:267 sync`).
    pub fn sync(&mut self, id: u32) {
        self.state.borrow_mut().dirty[id as usize] = false;
    }

    /// Where a page's canonical rows go (a flush writes here)
    /// (`kv_tier.zig:272 hostPage`).
    pub fn host_page(&mut self, id: u32) -> &mut [u8] {
        let b = self.pool.page_bytes as usize;
        let start = id as usize * b;
        &mut self.host[start..start + b]
    }

    /// The canonical rows of `id` for a snapshot or a fill; `Unsynced` while
    /// its frame holds rows not flushed yet (`kv_tier.zig:278 canonical`).
    ///
    /// # Errors
    /// [`Error::Unsynced`] while the page is dirty.
    pub fn canonical(&self, id: u32) -> Result<&[u8], Error> {
        if self.state.borrow().dirty[id as usize] {
            return Err(Error::Unsynced);
        }
        let b = self.pool.page_bytes as usize;
        let start = id as usize * b;
        Ok(&self.host[start..start + b])
    }

    /// Drop up to `n` unpinned frames, least recently used first; the count
    /// dropped (`kv_tier.zig:285 evict`).
    pub fn evict(&mut self, n: usize) -> usize {
        let mut st = self.state.borrow_mut();
        let mut done = 0usize;
        while done < n {
            let Some(f) = st.victim() else {
                break;
            };
            st.unmap(f);
            let nf = st.nfree;
            st.free_frames[nf] = f;
            st.nfree += 1;
            done += 1;
        }
        done
    }

    /// Whether `l` can end: none of its pinned pages is left dirty and
    /// unpinned (a page only it holds goes with it) (`kv_tier.zig:297
    /// canFinish`).
    pub fn can_finish(&self, l: &Lease) -> bool {
        let st = self.state.borrow();
        if st.fault == Fault::IgnoreDirty {
            return true;
        }
        for &id in &l.pins {
            let i = id as usize;
            if !st.dirty[i] {
                continue;
            }
            let f = st.frame_of[i];
            // this lease's own pins of the page
            let mine = l.pins.iter().filter(|&&q| q == id).count();
            if f != NONE && st.pinned[f as usize] as usize > mine {
                continue; // another stream still pins it
            }
            let own = l.pages.ids.contains(&id);
            if !own || self.pool.refs[i] > 1 {
                return false;
            }
        }
        for &id in &l.pages.ids {
            if id != NONE && st.dirty[id as usize] && self.pool.refs[id as usize] > 1 {
                return false;
            }
        }
        true
    }

    /// The stream ended: its pins, frames, promise and pages go back (a page
    /// nobody else holds loses its frame) (`kv_tier.zig:313 finish`).
    ///
    /// # Panics
    /// When the stream ends with unflushed rows pinned or shared, or a pinned
    /// page lost its frame.
    pub fn finish(&mut self, l: &mut Lease) {
        if self.fault() == Fault::None && !self.can_finish(l) {
            panic!("kv tier: a stream ended with unflushed rows pinned or shared");
        }
        let fault = self.fault();
        {
            let mut st = self.state.borrow_mut();
            for &id in &l.pins {
                let f = st.frame_of[id as usize];
                if f != NONE {
                    st.pinned[f as usize] -= 1;
                } else if fault == Fault::None {
                    panic!("kv tier: pinned page {id} lost its frame");
                }
            }
        }
        l.pins.clear();
        self.give_back(l);
        l.lent.clear();
        self.state.borrow_mut().promised -= l.frames;
        self.pool.finish(&mut l.pages);
        *l = Lease::default();
    }

    /// The tier's counts (`kv_tier.zig:327 census`).
    pub fn census(&self) -> Census {
        let st = self.state.borrow();
        let mut c = Census {
            frames: st.page_of.len(),
            free: st.nfree,
            resident: 0,
            pinned: 0,
            dirty: 0,
            promised: st.promised,
            lent: st.nlent,
        };
        for (f, &p) in st.page_of.iter().enumerate() {
            c.resident += usize::from(p != NONE);
            c.pinned += usize::from(st.pinned[f] > 0);
        }
        for &d in &st.dirty {
            c.dirty += usize::from(d);
        }
        c
    }

    /// Nothing promised, pinned or dirty, and every frame free or holding a
    /// page still held (the store's) (`kv_tier.zig:338 idle`).
    pub fn idle(&self) -> bool {
        let c = self.census();
        self.pool.idle()
            && c.promised == 0
            && c.pinned == 0
            && c.dirty == 0
            && c.lent == 0
            && c.free + c.resident == c.frames
    }

    /// The mapping's own consistency; an error names the broken rule. Tests
    /// call it after every step (`kv_tier.zig:344 audit`).
    ///
    /// # Errors
    /// [`Error::Broken`] when any mapping invariant fails.
    pub fn audit(&self) -> Result<(), Error> {
        let st = self.state.borrow();
        let mut mapped = 0usize;
        for f in 0..st.page_of.len() {
            let p = st.page_of[f];
            if p == NONE {
                if st.pinned[f] != 0 {
                    return Err(Error::Broken); // a pin on an empty frame
                }
                continue;
            }
            mapped += 1;
            if st.frame_of[p as usize] != f as u32 {
                return Err(Error::Broken); // page and frame disagree
            }
            if self.pool.refs[p as usize] == 0 {
                return Err(Error::Broken); // a free page keeps a frame
            }
        }
        if mapped + st.nfree + st.nlent != st.page_of.len() {
            return Err(Error::Broken); // frames neither free, mapped nor lent, or two
        }
        for i in 0..st.nfree {
            let f = st.free_frames[i] as usize;
            if st.page_of[f] != NONE || st.lent_mark[f] {
                return Err(Error::Broken);
            }
        }
        let mut marked = 0usize;
        for f in 0..st.page_of.len() {
            let m = st.lent_mark[f];
            marked += usize::from(m);
            if m && st.page_of[f] != NONE {
                return Err(Error::Broken); // a lent frame holds a page
            }
        }
        if marked != st.nlent {
            return Err(Error::Broken);
        }
        for p in 0..st.frame_of.len() {
            let f = st.frame_of[p];
            if f != NONE && st.page_of[f as usize] != p as u32 {
                return Err(Error::Broken);
            }
            if st.dirty[p] && f == NONE {
                return Err(Error::Broken); // unflushed rows with no frame
            }
        }
        if st.promised > st.page_of.len() {
            return Err(Error::Broken);
        }
        Ok(())
    }

    /// A hash of what two ranks must hold alike: mapping, generations, LRU
    /// order, pins, holders, promises, dirty pages (`kv_tier.zig:371 digest`).
    ///
    /// The byte stream matches Zig's `std.mem.sliceAsBytes` over each array
    /// (native endian, bools as 0/1) through the ported Wyhash.
    pub fn digest(&self) -> u64 {
        fn update_u32(h: &mut Wyhash, values: &[u32]) {
            for v in values {
                h.update(&v.to_ne_bytes());
            }
        }
        fn update_u64(h: &mut Wyhash, values: &[u64]) {
            for v in values {
                h.update(&v.to_ne_bytes());
            }
        }
        let st = self.state.borrow();
        let mut h = Wyhash::init(0);
        update_u32(&mut h, &st.frame_of);
        update_u32(&mut h, &st.page_of);
        update_u32(&mut h, &st.generation);
        update_u64(&mut h, &st.stamp);
        update_u32(&mut h, &st.pinned);
        for d in &st.dirty {
            h.update(&[u8::from(*d)]);
        }
        update_u32(&mut h, &st.free_frames[..st.nfree]);
        update_u32(&mut h, &self.pool.refs);
        update_u32(&mut h, &self.pool.free[..self.pool.nfree]);
        let counts = [st.promised as u64, self.pool.promised as u64, st.clock, st.nlent as u64];
        update_u64(&mut h, &counts);
        h.final_()
    }
}
