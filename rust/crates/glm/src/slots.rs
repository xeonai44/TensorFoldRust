//! Stream slots on one Mac: a stream's caches each; prompt chunks, shared
//! windows, keeps and drafts run on them.
//!
//! Port of `zig/src/families/glm/slots.zig` (568 lines). The slots borrow
//! the engine (`e: &Engine`); each slot owns its state (slot 0 copies the
//! engine's, sharing every cache — upstream's value copy), and the open
//! command buffer's encoder is handed out per call from the stored pass
//! (upstream keeps the pass's encoder around the same way).

use std::collections::HashMap;

use tensorfold_core::wyhash::Wyhash;
use tensorfold_metal::{Command, CommandBuffer, ComputePass, Encoder, Fence};

use crate::engine::Engine;
use crate::forward::{self, Ctx, Seg};
use crate::learned_pair;
use crate::mtp;
use crate::prompt as prompt_mod;
use crate::snapshot;
use crate::state::{self, State, MAX_ROWS};
use crate::weights::Ref;

/// Handles of tokens on the GPU: queued rounds' picks and the host tokens
/// they read, a slot each.
///
/// Upstream: slots.zig:14  ring_len.
pub const RING_LEN: usize = 64;

/// One stream's rows in a shared window: its pending token, then the
/// drafts the slot holds, then host drafts, plus optional grammar masks.
/// Defined in the host-portable `slot_masks` module (which stages the
/// masks) and re-exported here under its upstream path.
///
/// Upstream: slots.zig:17  Win.
pub use crate::slot_masks::Win;

/// One stream's head: it absorbs the prompt's last row or the last
/// window's first rows (a next token each), drafts.
///
/// Upstream: slots.zig:20  Draft.
#[derive(Clone)]
pub struct Draft<'d> {
    pub slot: u32,
    pub prompt: bool,
    pub follow: &'d [u32],
    pub depth: u32,
}

/// Upstream: slots.zig:22  Slot.
pub struct Slot {
    /// SAFETY (the engine's named bridge): the box's address is frozen at
    /// the slots' init; every read and write goes through the accessors.
    state: *mut State<'static>,
    /// u32 [max_rows]: the head's drafts for the next window
    held: Ref<'static>,
    /// bf16 [hidden]: the prompt's last row, the head's first input
    last: Ref<'static>,
    used: bool,
    /// the head follows this stream (it drafts)
    mtp: bool,
    held_n: u32,
    prompt_len: u32,
    /// the last window's first row
    row0: u32,
    /// the last window's rows until a keep settles them (0: settled)
    rows: u32,
    /// the last window's rows
    width: u32,
    /// the window that last ran this slot's rows
    seen: u64,
}

impl Slot {
    fn state(&self) -> &State<'_> {
        unsafe { &*self.state }
    }

    #[allow(dead_code, clippy::unnecessary_cast)] // the cast erases the lifetime
    fn state_mut(&mut self) -> &mut State<'_> {
        unsafe { &mut *(self.state as *mut State<'_>) }
    }
}

/// Upstream: slots.zig:36  Slots.
pub struct Slots<'e> {
    e: &'e Engine,
    slots: Vec<Slot>,
    /// kept prompt states by id (a pair's ranks agree)
    snaps: HashMap<u32, Box<snapshot::Snap>>,
    next_snap: u32,
    pub disk: learned_pair::State,
    /// --learn: this Mac's learned-state directory (rank 1 names its files
    /// in it)
    pub learned: Option<String>,
    /// bf16 [max_rows, hidden]: the rows every stream's head absorbs, gathered
    rows: Ref<'static>,
    /// u32 [max_rows]: their next tokens
    ids: Ref<'static>,
    /// bf16 [max_rows, hidden]: each drafting stream's last absorbed row
    /// (m_x), gathered
    lasts: Ref<'static>,
    /// u32 [max_rows]: a draft level's picks, a stream each
    picks: Ref<'static>,
    /// keeps and drafts encode here; the next window commits them with its
    /// forward
    open: Option<ComputePass<'static>>,
    windows: u64,
    /// GLM_WINDOWS=1: each window's streams, rows, GPU time and the GPU's
    /// idle gap before it
    log: bool,
    last_end: f64,
    /// when the last window's wait returned (host clock ticks)
    last_ret: u64,
    /// the last launch's GPU start and end (0: none)
    ahead: [f64; 2],
    /// keeps and drafts committed ahead: the window after them encodes
    /// while they run
    launched: Option<CommandBuffer>,
    /// the last window's picks hashed: a pair's ranks compare theirs
    pub digest: u64,
    /// u32 [ring_len]: tokens by handle, a queued round's input read from
    /// its slot on the GPU
    ring: Ref<'static>,
    ring_at: u32,
    /// the queued round writing each slot (retained) until read
    ring_cb: [Option<CommandBuffer>; RING_LEN],
    /// orders queued rounds on the GPU
    fence: Option<Fence>,
}

/// `n` u32 words from `src` to `dst` on the GPU.
///
/// Upstream: slots.zig:562  copyWords.
fn copy_words(x: &Ctx<'_>, enc: &Encoder, src: Ref<'_>, dst: Ref<'_>, n: u32) {
    enc.set_pipeline(&x.k.copy_u32);
    enc.set_buffer(src.buf, src.off, 0);
    enc.set_buffer(dst.buf, dst.off, 1);
    enc.set_value(&n, 2);
    enc.dispatch((n as u64, 1, 1), (32, 1, 1));
}

impl<'e> Slots<'e> {
    /// `n` slots: the engine's caches first (no generate while they
    /// serve), the rest sharing its projections.
    ///
    /// Upstream: slots.zig:64  init.
    pub fn init(e: &'e Engine, n: u32) -> Slots<'e> {
        let count = (n as usize).max(1);
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let state = if i == 0 {
                // slot 0 copies the engine's state (upstream's value copy:
                // the refs are handles, so every cache is shared)
                e.s().clone()
            } else {
                // SAFETY: the engine's leaked arena outlives the slots.
                unsafe {
                    // the shared projections: this stream's KDA replays
                    // read the engine's (upstream passes `&e.s`) — read
                    // through the engine's frozen state box
                    #[allow(clippy::unnecessary_cast)] // the cast erases the borrow
                    let engine_state: &State<'static> =
                        &*(e.s() as *const State<'_> as *const State<'static>);
                    let share: Vec<Ref<'static>> = engine_state.kda
                        [..e.c.count_kind(crate::config::Kind::Kda) as usize]
                        .iter()
                        .map(|k| k.proj)
                        .collect();
                    state::init_state(e.arena(), &e.c, e.s().cap, Some(&share))
                }
            };
            let held = e.arena().buffer(MAX_ROWS * 4);
            let last = e.arena().buffer(e.c.hidden as usize * 2);
            slots.push(Slot {
                // the erased lifetime: the box's address is frozen and the
                // slot's state drops with the slots (the named bridge)
                #[allow(clippy::unnecessary_cast)] // the cast erases the borrow
                state: Box::into_raw(Box::new(state)) as *mut State<'static>,
                held,
                last,
                used: false,
                mtp: false,
                held_n: 0,
                prompt_len: 0,
                row0: 0,
                rows: 0,
                width: 0,
                seen: 0,
            });
        }
        let plane = MAX_ROWS * e.c.hidden as usize * 2;
        let log = std::env::var_os("GLM_WINDOWS").is_some();
        let rows = e.arena().buffer(plane);
        let ids = e.arena().buffer(MAX_ROWS * 4);
        let lasts = e.arena().buffer(plane);
        let picks = e.arena().buffer(MAX_ROWS * 4);
        let ring = e.arena().buffer(RING_LEN * 4);
        Slots {
            e,
            slots,
            snaps: HashMap::new(),
            next_snap: 1,
            disk: learned_pair::State::default(),
            learned: None,
            rows,
            ids,
            lasts,
            picks,
            open: None,
            windows: 0,
            log,
            last_end: 0.0,
            last_ret: 0,
            ahead: [0.0, 0.0],
            launched: None,
            digest: 0,
            ring,
            ring_at: 0,
            ring_cb: [const { None }; RING_LEN],
            fence: None,
        }
    }

    /// Upstream: slots.zig:76  deinit — the port drops in Drop; the synced
    /// land happens here.
    pub fn shutdown(&mut self) {
        let _ = self.land();
        self.e.sync();
        self.drop_ring();
        self.fence = None;
        self.snaps.clear();
    }

    /// Prompt states stay resident (their MLA prefixes in their slots)
    /// unless learned ones go to files.
    ///
    /// Upstream: slots.zig:93  resident.
    /// The slots' count (upstream `h.slots.slots.len` in the host).
    pub fn n(&self) -> u32 {
        self.slots.len() as u32
    }

    pub fn resident(&self) -> bool {
        self.learned.is_none()
    }

    fn slot_at(&self, i: u32) -> std::result::Result<&Slot, SlotError> {
        if i as usize >= self.slots.len() || !self.slots[i as usize].used {
            return Err(SlotError::SlotOutOfStep);
        }
        Ok(&self.slots[i as usize])
    }

    /// Keep slot `i`'s prompt state at `at` tokens (its pass stands there)
    /// as snapshot `id` (0: the next); `home`: resident.
    ///
    /// Upstream: slots.zig:98  save.
    pub fn save(&mut self, i: u32, at: u32, id: u32, home: bool) -> std::result::Result<&snapshot::Snap, SlotError> {
        if at == 0 || at != self.slot_at(i)?.state().pos || self.slots[i as usize].rows != 0 || self.snaps.contains_key(&id) {
            return Err(SlotError::SnapshotOutOfStep);
        }
        let n = snapshot::bytes(&self.e.c, at, home);
        let buf = self.e.gpu().buffer_with_options(n, tensorfold_metal::Gpu::shared_untracked());
        let snap = Box::new(snapshot::Snap::new(
            if id != 0 { id } else { self.next_snap },
            at,
            buf,
            n,
        ));
        let snap_id = snap.id;
        self.copy_snap(i, &snap, true)?;
        self.next_snap = self.next_snap.max(snap_id + 1);
        self.snaps.insert(snap_id, snap);
        Ok(self.snaps.get(&snap_id).unwrap())
    }

    /// Slot `i`, just begun, takes snapshot `id`'s state: its prompt pass
    /// goes on from the snapshot's position.
    ///
    /// Upstream: slots.zig:114  restore.
    pub fn restore(&mut self, i: u32, id: u32) -> std::result::Result<(), SlotError> {
        let at = self.snaps.get(&id).ok_or(SlotError::SnapshotOutOfStep)?.at;
        let home = self.snaps.get(&id).unwrap().home;
        let stale = self.snaps.get(&id).unwrap().stale;
        {
            let slot = self.slot_at(i)?;
            if slot.state().pos != 0 || at >= slot.prompt_len || stale {
                return Err(SlotError::SnapshotOutOfStep);
            }
        }
        if let Some(h) = home {
            if h != i {
                self.overwrite(i, 0); // another slot's prefixes copied over every one of this slot's
            }
        }
        // the copy borrows the snap and the slot's state apart
        // the snap's buffer address (the box lives in the map, untouched
        // by the copy below)
        let (buf, at) = {
            let snap = self.snaps.get(&id).unwrap();
            (snap.buf_handle() as *const tensorfold_metal::Buffer, snap.at)
        };
        // SAFETY: the map holds the box; the copy neither adds nor removes.
        let buf = unsafe { &*buf };
        self.copy_snap_ref(i, buf, at, false)
    }

    /// Whether `snap` is still kept and usable (a resident state whose
    /// slot has not written below it).
    ///
    /// Upstream: slots.zig:123  usable.
    pub fn usable(&self, snap: &snapshot::Snap) -> bool {
        self.snaps.get(&snap.id).map(|s| std::ptr::eq(s.as_ref(), snap)).unwrap_or(false) && !snap.stale
    }

    /// Slot `i` writes its MLA rows from `at` on: its resident states past
    /// `at` lose their prefixes.
    ///
    /// Upstream: slots.zig:128  overwrite.
    fn overwrite(&mut self, i: u32, at: u32) {
        for snap in self.snaps.values_mut() {
            if snap.home == Some(i) && snap.at > at {
                snap.stale = true;
            }
        }
    }

    /// A fixed prompt's state through slot 0, hashed: two builds agree
    /// only when their prompt passes give equal bits.
    ///
    /// Upstream: slots.zig:136  probe.
    pub fn probe(&mut self) -> std::result::Result<u64, SlotError> {
        let mut toks = [0u32; 4096 + 40 + 7]; // a full chunk past the sparse index's reach, a middle one, a short one
        for (i, t) in toks.iter_mut().enumerate() {
            *t = (1000 + i * 7919 % 50000) as u32;
        }
        let len = (toks.len() as u32).min(self.e.s().cap.saturating_sub(MAX_ROWS as u32 + 2));
        self.begin(0, &toks[..len as usize], true)?;
        let at_end = {
            let mut at: u32 = 0;
            for end in [4096u32, 4136, len] {
                while at < end.min(len) {
                    let n = self.chunk_rows(at, end.min(len));
                    self.chunk(0, at, n)?;
                    at += n;
                }
            }
            at
        };
        let snap_id = self.save(0, at_end, 0, false)?.id;
        // the digest over the snapshot's bytes (upstream hashes the buffer's
        // contents; the port reads them back through the shared bytes)
        let snap = self.snaps.get(&snap_id).unwrap();
        // Safety: the copy above finished (save's copy_snap waited).
        let bytes = snap.bytes_view();
        let digest = Wyhash::hash(0x70, &bytes[..snap.bytes]);
        self.drop(snap_id);
        self.release(0);
        Ok(digest)
    }

    /// Snapshot `id` to its learned-state file, once the copy into it has
    /// finished.
    ///
    /// Upstream: slots.zig:154  writeSnap.
    pub fn write_snap(&mut self, id: u32, file: &str) -> std::result::Result<(), SlotError> {
        if !self.snaps.contains_key(&id) {
            return Err(SlotError::SnapshotOutOfStep);
        }
        self.flush()?;
        let snap = self.snaps.get(&id).unwrap();
        snapshot::write_file(snap, file).map_err(|_| SlotError::SnapshotOutOfStep)
    }

    /// A learned state of `at` tokens read from `file` as snapshot `id`.
    ///
    /// Upstream: slots.zig:161  readSnap.
    pub fn read_snap(&mut self, id: u32, at: u32, file: &str) -> std::result::Result<(), SlotError> {
        if id == 0 || self.snaps.contains_key(&id) {
            return Err(SlotError::SnapshotOutOfStep);
        }
        let n = snapshot::bytes(&self.e.c, at, false);
        let buf = self.e.gpu().buffer_with_options(n, tensorfold_metal::Gpu::shared_untracked());
        let mut snap = Box::new(snapshot::Snap::new(id, at, buf, n));
        snapshot::read_file(&mut snap, file).map_err(|_| SlotError::SnapshotOutOfStep)?;
        self.next_snap = self.next_snap.max(id + 1);
        self.snaps.insert(id, snap);
        Ok(())
    }

    /// Forget snapshot `id`.
    ///
    /// Upstream: slots.zig:176  drop.
    pub fn drop(&mut self, id: u32) {
        self.snaps.remove(&id);
    }

    /// Upstream: slots.zig:181  copySnap — the snapshot copy as its own
    /// command buffer.
    fn copy_snap(&mut self, i: u32, snap: &snapshot::Snap, into: bool) -> std::result::Result<(), SlotError> {
        let buf = snap.buf_handle();
        let at = snap.at;
        self.copy_snap_ref(i, buf, at, into)
    }

    fn copy_snap_ref(&mut self, i: u32, buf: &tensorfold_metal::Buffer, at: u32, into: bool) -> std::result::Result<(), SlotError> {
        self.flush()?;
        let snap_ref = Ref::whole(buf);
        let (b, enc) = self.e.begin();
        let x = self.ctx(i);
        let restore = snapshot::copy(&x, &enc, self.slot_state(i), snap_ref, at, into, None);
        self.e.finish(b).map_err(|_| SlotError::GpuFailed)?;
        restore.apply(self.slot_state_mut(i));
        Ok(())
    }

    /// A free slot, or none when every slot holds a stream.
    ///
    /// Upstream: slots.zig:192  free.
    pub fn free(&self) -> Option<u32> {
        for (i, s) in self.slots.iter().enumerate() {
            if !s.used {
                return Some(i as u32);
            }
        }
        None
    }

    /// Upstream: slots.zig:197  ctx — the context reading slot `i`'s state
    /// (the slot's frozen state coerces into the engine's borrow).
    fn ctx<'a>(&self, i: u32) -> Ctx<'a>
    where
        'e: 'a,
    {
        let mut x = self.e.ctx();
        x.s = self.slot_state(i);
        x
    }

    /// The engine the slots drive.
    pub(crate) fn engine(&self) -> &'e Engine {
        self.e
    }

    /// The slot count (the model facts' max_streams).
    pub(crate) fn slot_count(&self) -> u32 {
        self.slots.len() as u32
    }

    /// The slot's position (the snapshots' save check).
    pub(crate) fn slot_pos(&self, i: u32) -> u32 {
        self.slots[i as usize].state().pos
    }

    /// The slot's unsettled rows (the snapshots' save check).
    pub(crate) fn slot_rows(&self, i: u32) -> u32 {
        self.slots[i as usize].rows
    }

    /// The slot's held drafts (the verify's read-back).
    pub(crate) fn slot_held(&self, i: u32) -> Ref<'static> {
        self.slots[i as usize].held
    }

    /// The slot's held-draft count (the window's check).
    pub(crate) fn slot_held_n(&self, i: u32) -> u32 {
        self.slots[i as usize].held_n
    }

    /// The snapshot of `id` (the read path's Saved bridge).
    pub(crate) fn snaps_get(&self, id: u32) -> Option<&snapshot::Snap> {
        self.snaps.get(&id).map(|b| b.as_ref())
    }

    /// The next snapshot id (the save/read paths take it before their call).
    pub(crate) fn next_snap(&self) -> u32 {
        self.next_snap
    }

    /// SAFETY (the named bridge): the slot's frozen state box.
    fn slot_state(&self, i: u32) -> &'static State<'static> {
        unsafe { &*self.slots[i as usize].state }
    }

    fn slot_state_mut(&mut self, i: u32) -> &'static mut State<'static> {
        unsafe { &mut *self.slots[i as usize].state }
    }

    /// The open command buffer's encoder; its scope stays open until
    /// `flush` (one thread drives them).
    ///
    /// Upstream: slots.zig:204  encoder.
    fn encoder(&mut self) -> Encoder<'static> {
        if self.open.is_none() {
            let command: Command<'static> = self.e.command();
            if self.launched.is_some() {
                // after the keeps and drafts committed ahead
                let fence = self.fence.as_ref().expect("the slots' fence");
                // the fence wait encodes on the command buffer? No — on the
                // encoder, upstream: `sl.fence.?.wait(b.enc)` before the
                // open buffer's first work. The port encodes it on the
                // pass's encoder right after it opens (nothing encoded
                // yet — the same order).
                let pass = command.compute();
                let enc = pass.encoder();
                fence.wait(&enc);
                self.open = Some(pass);
                return self.open.as_ref().unwrap().encoder();
            }
            self.open = Some(command.compute());
        }
        self.open.as_ref().unwrap().encoder()
    }

    /// Commit the open command buffer and wait for it (and for work
    /// committed ahead of it).
    ///
    /// Upstream: slots.zig:215  flush.
    pub fn flush(&mut self) -> std::result::Result<(), SlotError> {
        self.flush_by(false)
    }

    /// flush; `spin`: the host spins on the buffer's status.
    ///
    /// Upstream: slots.zig:220  flushBy.
    fn flush_by(&mut self, spin: bool) -> std::result::Result<(), SlotError> {
        let Some(open) = self.open.take() else {
            return self.land();
        };
        // end + signal + commit + retain, then wait (the engine's finish
        // shape on the slots' own buffer)
        self.e.ev_bump();
        let ev = self.e.ev_now();
        let cb = open.launch_signaled(self.e.event(), ev);
        self.e.set_committed(crate::engine::mach_now());
        if spin {
            cb.wait_spinning();
        } else {
            cb.wait();
        }
        self.e.set_gpu_span((cb.gpu_start(), cb.gpu_end()));
        if let Some(msg) = cb.failure() {
            self.e.event().set(ev); // a failed buffer may never signal: the next one must not wait on it
            eprintln!("glm: command buffer failed: {msg}");
            return Err(SlotError::GpuFailed);
        }
        self.land()
    }

    /// The open buffer's keeps and drafts committed now, ordered before
    /// the next buffer by the fence.
    ///
    /// Upstream: slots.zig:230  launch.
    fn launch(&mut self) -> std::result::Result<(), SlotError> {
        let Some(open) = self.open.take() else {
            return Ok(());
        };
        self.land()?;
        if self.fence.is_none() {
            self.fence = Some(Fence::init(self.e.device()).map_err(|_| SlotError::GpuFailed)?);
        }
        let ev = self.e.ev_bump();
        let cb = open.launch_signaled(self.e.event(), ev);
        self.launched = Some(cb);
        Ok(())
    }

    /// Work committed ahead, finished: its GPU span kept for the window
    /// log, its failure returned.
    ///
    /// Upstream: slots.zig:243  land.
    fn land(&mut self) -> std::result::Result<(), SlotError> {
        let Some(cb) = self.launched.take() else {
            return Ok(());
        };
        cb.wait();
        self.ahead = [cb.gpu_start(), cb.gpu_end()];
        if let Some(msg) = cb.failure() {
            eprintln!("glm: keeps and drafts committed ahead failed: {msg}");
            return Err(SlotError::GpuFailed);
        }
        Ok(())
    }

    /// Slot `i`'s cache length once its last window settles (a window no
    /// keep has settled keeps every row).
    ///
    /// Upstream: slots.zig:256  length.
    pub fn length(&self, i: u32) -> u32 {
        let slot = &self.slots[i as usize];
        slot.state().pos + slot.rows
    }

    /// A new stream in slot `i`: its prompt into the engine's prompt ids,
    /// its caches cleared.
    ///
    /// Upstream: slots.zig:267  begin.
    pub fn begin(&mut self, i: u32, prompt: &[u32], drafts: bool) -> std::result::Result<(), SlotError> {
        if i as usize >= self.slots.len() || self.slots[i as usize].used {
            return Err(SlotError::SlotOutOfStep);
        }
        if prompt.is_empty() || prompt.len() + MAX_ROWS + 1 > self.e.s().cap as usize {
            return Err(SlotError::ContextFull);
        }
        self.settle_all(); // the prompt pass overwrites the projections a window's keep replays
        self.flush()?;
        self.e.sync();
        self.drop_ring(); // a released stream's last queued round, finished and never read
        let slot = &mut self.slots[i as usize];
        // SAFETY: synced above; the reset happens before any new encode.
        let state = unsafe { &mut *slot.state };
        unsafe { state.reset() };
        slot.used = true;
        slot.mtp = drafts && self.e.has_mtp();
        slot.held_n = 0;
        slot.rows = 0;
        slot.prompt_len = prompt.len() as u32;
        // SAFETY: synced; the engine's prompt ids take the stream's tokens.
        unsafe { self.e.u32s_mut(self.e.prompt_ids(), prompt.len()).copy_from_slice(prompt) };
        Ok(())
    }

    /// The rows the prompt chunk at `at` takes up to `end` (a planned
    /// start or the prompt's end): generate's split.
    ///
    /// Upstream: slots.zig:285  chunkRows.
    pub fn chunk_rows(&self, at: u32, end: u32) -> u32 {
        let left = end - at;
        let chunked = self.e.pr_opt().is_some() && left > MAX_ROWS as u32;
        (if chunked { self.e.chunk_rows } else { MAX_ROWS as u32 }).min(left)
    }

    /// Prompt rows [at, at + n) of slot `i`, the head absorbing each with
    /// its next token; the last pick to `picks`.
    ///
    /// Upstream: slots.zig:292  chunk.
    pub fn chunk(&mut self, i: u32, at: u32, n: u32) -> std::result::Result<(), SlotError> {
        if self.slot_at(i).is_err() {
            return Err(SlotError::SlotOutOfStep);
        }
        let prompt_len = self.slots[i as usize].prompt_len;
        if n == 0 || at != self.slots[i as usize].state().pos || at + n > prompt_len || n > self.e.chunk_rows.max(MAX_ROWS as u32) {
            return Err(SlotError::ChunkOutOfStep);
        }
        self.overwrite(i, at);
        let d = self.e.c.hidden;
        let last = at + n == prompt_len;
        let absorb = if last { n - 1 } else { n };
        self.flush()?;
        let (b, enc) = self.e.begin();
        let ids = self.e.prompt_ids().at(at as usize * 4);
        let next = self.e.prompt_ids().at((at + 1) as usize * 4);
        let slot_last = self.slots[i as usize].last;
        let slot_mtp = self.slots[i as usize].mtp;
        {
            let mut x = self.ctx(i);
            if let Some(pr) = self.e.pr_opt().filter(|_| n > MAX_ROWS as u32) {
                let mut px = x.clone();
                px.sc = &pr.streams;
                prompt_mod::backbone(pr, &mut px, &enc, ids, n, at);
                self.e.flip_kda();
                if last {
                    crate::engine::copy_row(&x, &enc, pr.streams.hidden.at((n - 1) as usize * d as usize * 2), slot_last, d);
                }
                if slot_mtp && absorb > 0 {
                    prompt_mod::mtp(pr, &px, &enc, pr.streams.hidden, next, absorb, at);
                }
            } else {
                forward::backbone(&mut x, &enc, ids, n, at);
                self.e.flip_kda();
                if last {
                    crate::engine::copy_row(&x, &enc, self.e.sc().hidden.at((n - 1) as usize * d as usize * 2), slot_last, d);
                }
                if slot_mtp && absorb > 0 {
                    mtp::absorb(&x, &enc, self.e.sc().hidden, next, absorb, at);
                }
            }
        }
        if slot_mtp && absorb > 0 {
            self.slot_state_mut(i).mtp_pos = at + absorb;
        }
        if last {
            let x = self.ctx(i);
            forward::head(&x, &enc, slot_last, self.e.sc().logits, self.e.sc().picks, 1);
        }
        self.e.finish(b).map_err(|_| SlotError::GpuFailed)?;
        self.slot_state_mut(i).pos = at + n; // the pass stands here: a snapshot of it is this prefix's state
        Ok(())
    }

    /// One forward over every window, each stream's rows against its own
    /// caches; each row's pick into `picks`.
    ///
    /// Upstream: slots.zig:329  window.
    pub fn window(&mut self, wins: &[Win<'_>]) -> std::result::Result<(), SlotError> {
        if wins.is_empty() || wins.len() > MAX_ROWS {
            return Err(SlotError::WindowOutOfStep);
        }
        let t_in = crate::engine::mach_now();
        self.settle_all();
        self.launch()?; // the GPU runs the keeps and drafts while the window encodes
        let mut x = self.e.ctx();
        let enc = self.encoder();
        let mut total: u32 = 0;
        let mut segs: [Seg<'static>; MAX_ROWS] = [Seg { s: self.slot_state(0), row0: 0, rows: 0, pos: 0 }; MAX_ROWS];
        // SAFETY: the keeps settled above (their buffers waited in launch's
        // land); the ids write precedes this window's encode.
        let ids = unsafe { self.e.u32s_mut(self.e.sc().ids, MAX_ROWS) };
        for (wi, w) in wins.iter().enumerate() {
            let slot = self.slot_at(w.slot)?;
            let rows = 1 + w.held + w.tokens.len() as u32;
            for o in &wins[..wi] {
                if o.slot == w.slot {
                    return Err(SlotError::WindowOutOfStep);
                }
            }
            if w.held > self.slots[w.slot as usize].held_n
                || total + rows > MAX_ROWS as u32
                || slot.state().pos + rows + 1 > slot.state().cap
            {
                return Err(SlotError::WindowOutOfStep);
            }
            ids[total as usize] = w.pending;
            ids[total as usize + 1 + w.held as usize..][..w.tokens.len()].copy_from_slice(w.tokens);
            if w.held > 0 {
                copy_words(&x, &enc, self.slots[w.slot as usize].held, self.e.sc().ids.at((total + 1) as usize * 4), w.held);
            }
            segs[wi] = Seg { s: self.slot_state(w.slot), row0: total, rows, pos: slot.state().pos };
            let slot = &mut self.slots[w.slot as usize];
            slot.row0 = total;
            slot.rows = rows;
            slot.width = rows;
            total += rows;
        }
        x.s = segs[0].s;
        x.segs = &segs[..wins.len()];
        forward::backbone(&mut x, &enc, self.e.sc().ids, total, segs[0].pos);
        forward::head(&x, &enc, self.e.sc().hidden, self.e.sc().logits, self.e.sc().picks, total);
        self.ahead = [0.0, 0.0];
        self.flush_by(true)?;
        let ret = crate::engine::mach_now();
        if self.log {
            let span = self.e.gpu_span();
            let first = if self.ahead[1] > 0.0 { self.ahead[0] } else { span.0 };
            eprintln!(
                "glm window: streams {} rows {} gpu {:.2} ms gap {:.2} ms ahead {:.2} join {:.3} host {:.2} encode {:.2} ms",
                wins.len(),
                total,
                (span.1 - span.0) * 1e3,
                (first - self.last_end) * 1e3,
                (self.ahead[1] - self.ahead[0]) * 1e3,
                if self.ahead[1] > 0.0 { (span.0 - self.ahead[1]) * 1e3 } else { 0.0 },
                (t_in.saturating_sub(self.last_ret)) as f64 / 24e3,
                (self.e.committed_now() - t_in) as f64 / 24e3
            );
        }
        self.last_ret = ret;
        self.last_end = self.e.gpu_span().1;
        self.windows += 1;
        for w in wins {
            self.slots[w.slot as usize].seen = self.windows;
        }
        // SAFETY: the flush above waited.
        let picks = unsafe { self.e.u32s(self.e.sc().picks, total as usize) };
        self.digest = Wyhash::hash(self.windows, unsafe {
            std::slice::from_raw_parts(picks.as_ptr().cast::<u8>(), picks.len() * 4)
        });
        Ok(())
    }

    /// A handle for host token `t`: its ring slot.
    ///
    /// Upstream: slots.zig:373  ringPut.
    pub fn ring_put(&mut self, t: u32) -> u32 {
        let h = self.ring_at;
        self.ring_at = (h + 1) % RING_LEN as u32;
        // SAFETY: the host writes the ring between syncs (upstream's own
        // sequencing).
        unsafe { self.e.u32s_mut(self.ring, RING_LEN)[h as usize] = t };
        h
    }

    /// Handle `h`'s token, once the round writing it has finished.
    ///
    /// Upstream: slots.zig:381  ringGet.
    pub fn ring_get(&mut self, h: u32) -> std::result::Result<u32, SlotError> {
        if h as usize >= RING_LEN {
            return Err(SlotError::HandleOutOfStep);
        }
        if let Some(cb) = self.ring_cb[h as usize].take() {
            cb.wait();
            self.e.set_gpu_span((cb.gpu_start(), cb.gpu_end()));
            if let Some(msg) = cb.failure() {
                self.e.event().set(self.e.ev_now()); // a failed buffer may never signal: the next one must not wait on it
                eprintln!("glm: a queued round failed: {msg}");
                return Err(SlotError::GpuFailed);
            }
        }
        // SAFETY: the round above waited.
        Ok(unsafe { self.e.u32s(self.ring, RING_LEN)[h as usize] })
    }

    /// Queued rounds the host will not read (their work done): their
    /// command buffers let go.
    ///
    /// Upstream: slots.zig:398  dropRing.
    fn drop_ring(&mut self) {
        for cb in self.ring_cb.iter_mut() {
            if let Some(c) = cb.take() {
                c.wait();
            }
        }
    }

    /// Slot `i`'s next row queued ahead (its token from handle `from` on
    /// the GPU, its pick a new handle), the row before settled, ordered by
    /// a fence.
    ///
    /// Upstream: slots.zig:407  queueRound.
    pub fn queue_round(&mut self, i: u32, from: u32) -> std::result::Result<u32, SlotError> {
        if self.slot_at(i).is_err() {
            return Err(SlotError::SlotOutOfStep);
        }
        if from as usize >= RING_LEN {
            return Err(SlotError::HandleOutOfStep);
        }
        if self.slots[i as usize].rows > 0 {
            let rows = self.slots[i as usize].rows;
            self.settle(i, rows);
        }
        self.flush()?;
        if self.slot_state(i).pos + 2 > self.slot_state(i).cap {
            return Err(SlotError::ContextFull);
        }
        if self.fence.is_none() {
            self.fence = Some(Fence::init(self.e.device()).map_err(|_| SlotError::GpuFailed)?);
        }
        let to = self.ring_at;
        if self.ring_cb[to as usize].is_some() {
            return Err(SlotError::HandleOutOfStep); // a round 64 handles back is still unread
        }
        self.ring_at = (to + 1) % RING_LEN as u32;
        let command = self.e.command();
        let pass = command.compute();
        let enc = pass.encoder();
        self.fence.as_ref().unwrap().wait(&enc); // after the round queued before it; synchronous work has finished before this is encoded
        let mut x = self.ctx(i);
        copy_words(&x, &enc, self.ring.at(from as usize * 4), self.e.sc().ids, 1);
        forward::backbone(&mut x, &enc, self.e.sc().ids, 1, self.slot_state(i).pos);
        forward::head(&x, &enc, self.e.sc().hidden, self.e.sc().logits, self.ring.at(to as usize * 4), 1);
        self.fence.as_ref().unwrap().update(&enc);
        let ev = self.e.ev_bump();
        let cb = pass.launch_signaled(self.e.event(), ev); // a synchronous window after it waits for this
        self.ring_cb[to as usize] = Some(cb);
        let slot = &mut self.slots[i as usize];
        slot.row0 = 0;
        slot.rows = 1;
        slot.width = 1;
        self.windows += 1;
        slot.seen = self.windows;
        Ok(to)
    }

    /// The last window's first `kept` rows of slot `i` stay in its caches.
    ///
    /// Upstream: slots.zig:443  keep.
    pub fn keep(&mut self, i: u32, kept: u32) -> std::result::Result<(), SlotError> {
        if self.slot_at(i).is_err() {
            return Err(SlotError::SlotOutOfStep);
        }
        let rows = self.slots[i as usize].rows;
        if rows == 0 || kept == 0 || kept > rows {
            return Err(SlotError::KeepOutOfStep);
        }
        self.settle(i, kept);
        Ok(())
    }

    /// A slot's last window settled at its first `kept` rows: rejected
    /// rows replayed out of its KDA states, flipped.
    ///
    /// Upstream: slots.zig:450  settle.
    fn settle(&mut self, i: u32, kept: u32) {
        let rows = self.slots[i as usize].rows;
        let row0 = self.slots[i as usize].row0;
        if kept < rows {
            let x = self.ctx(i);
            forward::keep_kda_at(&x, &self.open_encoder(), row0, rows, kept);
        }
        forward::flip_kda(&self.e.c, self.slot_state_mut(i));
        let slot_state = self.slot_state_mut(i);
        slot_state.pos += kept;
        self.slots[i as usize].rows = 0;
    }

    /// The open buffer's encoder for a settle's replay (opens one when
    /// none is).
    fn open_encoder(&mut self) -> Encoder<'static> {
        self.encoder()
    }

    /// Every window no keep settled kept all its rows.
    ///
    /// Upstream: slots.zig:459  settleAll.
    fn settle_all(&mut self) {
        for i in 0..self.slots.len() as u32 {
            if self.slots[i as usize].used && self.slots[i as usize].rows > 0 {
                let rows = self.slots[i as usize].rows;
                self.settle(i, rows);
            }
        }
    }

    /// Drafts every slot can take now: distinct streams with the head, at
    /// most 16 rows to absorb, each its own.
    ///
    /// Upstream: slots.zig:464  checkDrafts.
    pub fn check_drafts(&self, reqs: &[Draft<'_>]) -> std::result::Result<(), SlotError> {
        let mut total: usize = 0;
        if reqs.is_empty() || reqs.len() > MAX_ROWS {
            return Err(SlotError::DraftOutOfStep);
        }
        for (k, r) in reqs.iter().enumerate() {
            let slot = self.slot_at(r.slot)?;
            let n = r.follow.len();
            if !slot.mtp || n == 0 || r.depth as usize >= MAX_ROWS || (r.prompt && n != 1) {
                return Err(SlotError::DraftOutOfStep);
            }
            if !r.prompt && (slot.seen != self.windows || n as u32 > slot.width) {
                return Err(SlotError::DraftOutOfStep); // this window's
            }
            for o in &reqs[..k] {
                if o.slot == r.slot {
                    return Err(SlotError::DraftOutOfStep);
                }
            }
            total += n;
        }
        if total > MAX_ROWS {
            return Err(SlotError::DraftOutOfStep);
        }
        Ok(())
    }

    /// Every stream's head at once: one absorb over all their rows, then a
    /// chained step a level for those drafting on.
    ///
    /// Upstream: slots.zig:479  draftAll.
    pub fn draft_all(&mut self, reqs: &[Draft<'_>]) -> std::result::Result<(), SlotError> {
        let d = self.e.c.hidden as usize;
        self.check_drafts(reqs)?;
        let mut order = [0u32; MAX_ROWS]; // deepest first: each level's streams are a prefix
        for (k, r) in reqs.iter().enumerate() {
            let mut at = k;
            while at > 0 && reqs[order[at - 1] as usize].depth < r.depth {
                order[at] = order[at - 1];
                at -= 1;
            }
            order[at] = k as u32;
        }
        // SAFETY: the keeps settled at window time; the ids write precedes
        // this draft's encode.
        let ids = unsafe { self.e.u32s_mut(self.ids, MAX_ROWS) };
        let mut segs: [Seg<'static>; MAX_ROWS] = [Seg { s: self.slot_state(0), row0: 0, rows: 0, pos: 0 }; MAX_ROWS];
        let mut x = self.e.ctx();
        let enc = self.encoder();
        let mut row: u32 = 0;
        for (i, &k) in order[..reqs.len()].iter().enumerate() {
            let r = &reqs[k as usize];
            let slot = &self.slots[r.slot as usize];
            let n = r.follow.len() as u32;
            let h = if r.prompt {
                slot.last
            } else {
                self.e.sc().hidden.at(slot.row0 as usize * d * 2)
            };
            copy_words(&x, &enc, h, self.rows.at(row as usize * d * 2), (n * d as u32) / 2);
            ids[row as usize..][..n as usize].copy_from_slice(r.follow);
            segs[i] = Seg { s: self.slot_state(r.slot), row0: row, rows: n, pos: slot.state().mtp_pos };
            row += n;
        }
        x.s = segs[0].s;
        x.segs = &segs[..reqs.len()];
        mtp::absorb(&x, &enc, self.rows, self.ids, row, 0); // every row's cache entries; only last rows go on to draft
        let mut drafting: u32 = 0;
        let mut lasts: [Seg<'static>; MAX_ROWS] = [Seg { s: self.slot_state(0), row0: 0, rows: 0, pos: 0 }; MAX_ROWS];
        for (i, &k) in order[..reqs.len()].iter().enumerate() {
            let r = &reqs[k as usize];
            let g = segs[i];
            self.slot_state_mut(r.slot).mtp_pos += g.rows;
            self.slots[r.slot as usize].held_n = r.depth;
            if r.depth == 0 {
                continue;
            }
            let at = (g.row0 + g.rows - 1) as usize * d * 2;
            copy_words(&x, &enc, self.e.sc().m_x.at(at), self.lasts.at(i * d * 2), (d / 2) as u32);
            copy_words(&x, &enc, self.e.sc().m_xn.at(at), self.rows.at(i * d * 2), (d / 2) as u32);
            lasts[i] = Seg { s: self.slot_state(r.slot), row0: i as u32, rows: 1, pos: self.slot_state(r.slot).mtp_pos - 1 };
            drafting += 1;
        }
        if drafting == 0 {
            return Ok(());
        }
        x.s = lasts[0].s;
        x.segs = &lasts[..drafting as usize];
        mtp::finish(&mut x, &enc, self.lasts, self.rows, drafting, 0, true);
        {
            let y = self.e.ctx();
            mtp::drafts(&y, &enc, self.e.sc().m_x, drafting, self.picks);
        }
        self.hold(&enc, &order[..drafting as usize], reqs, 0);
        let mut level: u32 = 1;
        loop {
            let mut n: u32 = 0; // the streams drafting past this level: a prefix of `order`
            while (n as usize) < drafting as usize && reqs[order[n as usize] as usize].depth > level {
                let slot_i = reqs[order[n as usize] as usize].slot;
                let pos = self.slot_state(slot_i).mtp_pos + level - 1;
                segs[n as usize] = Seg { s: self.slot_state(slot_i), row0: n, rows: 1, pos };
                n += 1;
            }
            if n == 0 {
                break;
            }
            // the segs writes above ended x's previous borrow: a fresh
            // context per level (upstream re-points x.s/x.segs the same way)
            let mut x = self.e.ctx();
            x.s = segs[0].s;
            x.segs = &segs[..n as usize];
            mtp::layer(&mut x, &enc, self.e.sc().m_x, self.picks, n, 0); // the level before's outputs, a prefix
            {
                let y = self.e.ctx();
                mtp::drafts(&y, &enc, self.e.sc().m_x, n, self.picks);
            }
            self.hold(&enc, &order[..n as usize], reqs, level);
            level += 1;
        }
        Ok(())
    }

    /// Level `level`'s picks (one a stream, in `order`) into each stream's
    /// held drafts.
    ///
    /// Upstream: slots.zig:544  hold.
    fn hold(&self, enc: &Encoder, order: &[u32], reqs: &[Draft<'_>], level: u32) {
        let x = self.e.ctx();
        for (i, k) in order.iter().enumerate() {
            let held = self.slots[reqs[*k as usize].slot as usize].held;
            copy_words(&x, enc, self.picks.at(i * 4), held.at(level as usize * 4), 1);
        }
    }

    /// The stream in slot `i` left; once every slot is free, pending work
    /// commits on this thread (its pool's owner).
    ///
    /// Upstream: slots.zig:550  release.
    pub fn release(&mut self, i: u32) {
        if i as usize >= self.slots.len() {
            return;
        }
        let slot = &mut self.slots[i as usize];
        slot.used = false;
        slot.rows = 0;
        slot.held_n = 0;
        if self.slots.iter().any(|s| s.used) {
            return;
        }
        if let Err(err) = self.flush() {
            eprintln!("glm: the slots' last command buffer failed: {err:?}");
        }
    }
}

impl Drop for Slots<'_> {
    fn drop(&mut self) {
        // the slots' states drop (their buffers release); the snapshot
        // boxes too
        self.shutdown();
        for slot in self.slots.drain(..) {
            unsafe { drop(Box::from_raw(slot.state)) };
        }
    }
}

/// Why a slot call was out of step (upstream's error set).
#[derive(Debug)]
pub enum SlotError {
    SlotOutOfStep,
    SnapshotOutOfStep,
    ChunkOutOfStep,
    WindowOutOfStep,
    HandleOutOfStep,
    KeepOutOfStep,
    DraftOutOfStep,
    ContextFull,
    GpuFailed,
}

impl std::fmt::Display for SlotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            SlotError::SlotOutOfStep => "the slot is out of step",
            SlotError::SnapshotOutOfStep => "the snapshot is out of step",
            SlotError::ChunkOutOfStep => "the chunk is out of step",
            SlotError::WindowOutOfStep => "the window is out of step",
            SlotError::HandleOutOfStep => "the handle is out of step",
            SlotError::KeepOutOfStep => "the keep is out of step",
            SlotError::DraftOutOfStep => "the drafts are out of step",
            SlotError::ContextFull => "the context is full",
            SlotError::GpuFailed => "the GPU failed",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for SlotError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::test_checkpoint::{tensors_for, write_checkpoint, write_config};

    /// The port's own live gate: a stream's life through the slots — the
    /// prompt chunks, a shared window, a keep, drafts, and a queued round —
    /// over the real kernels and the synthetic zero checkpoint. Every
    /// out-of-step refusal and every encode runs; the zero weights make
    /// the picks deterministic, so only the machinery is under test.
    #[test]
    fn a_stream_runs_through_the_slots() {
        if tensorfold_metal::Gpu::open().is_none() {
            return;
        }
        let _env = crate::test_checkpoint::env_lock();
        // Safety: the env edits happen on the test's thread before the load.
        unsafe {
            std::env::set_var("GLM_LAYERS", "2");
            std::env::remove_var("GLM_EP");
            std::env::remove_var("GLM_RESIDENCY");
            std::env::remove_var("GLM_DRY");
        }
        tensorfold_core::paced_read::set_wait_limit_ms(0);
        let dir = std::env::temp_dir().join(format!("glm-slots-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let c = Config::default();
        write_checkpoint(&dir, &tensors_for(&c, None, None));
        write_config(&dir, &c);
        let e = Engine::load(dir.to_str().unwrap(), 512).unwrap();
        let mut slots = Slots::init(&e, 2);
        // the prompt: 3 chunks over 20 tokens, the head absorbing each
        let prompt: Vec<u32> = (100..120).collect();
        slots.begin(0, &prompt, true).unwrap();
        let mut at = 0u32;
        while at < prompt.len() as u32 {
            let n = slots.chunk_rows(at, prompt.len() as u32);
            slots.chunk(0, at, n).unwrap();
            at += n;
        }
        // a window over the slot's next row: the pending token is the
        // prompt's last, the pick the window's first
        let pending = prompt[prompt.len() - 1];
        slots
            .window(&[Win {
                slot: 0,
                pending,
                held: 0,
                tokens: &[],
                masks: &[],
            }])
            .unwrap();
        assert!(slots.digest != 0);
        // the window's row stands unsettled: pos (20) + rows (1)
        assert_eq!(prompt.len() as u32 + 1, slots.length(0));
        // the window's row kept: pos advances, rows settle
        slots.keep(0, 1).unwrap();
        assert_eq!(prompt.len() as u32 + 1, slots.length(0));
        // drafts: the head follows the window's first row
        slots
            .draft_all(&[Draft { slot: 0, prompt: false, follow: &[pending], depth: 2 }])
            .unwrap();
        // a queued round: the slot's next row, its pick under a handle
        let from = slots.ring_put(prompt[0]);
        let handle = slots.queue_round(0, from).unwrap();
        let _tok = slots.ring_get(handle).unwrap();
        // and the slot released (the last free slot flushes)
        slots.release(0);
        slots.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
        // Safety: the test's own env edit, undone.
        unsafe {
            std::env::remove_var("GLM_LAYERS");
        }
    }
}
