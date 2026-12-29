//! GLM-5.3-Flash behind the lane core: a stream a slot, each slot operation
//! sent to the peer Mac before it runs.
//!
//! Port of `zig/src/families/glm/backend.zig` (340 lines). The vtables
//! become the port's two traits: [`lanes::Backend`] for the rounds and
//! `[`lanes::Snapshots`]` for the prompt cache. The mirror sends are no-ops
//! here by construction — upstream's `send` returns early when the engine
//! has no peer, and the port's engine never has one (the two-Mac link
//! refuses at load until the fabric tranche), so every `mirror_send` below
//! is upstream's null-ep path.

use std::collections::HashMap;

use tensorfold_lanes as lanes;
use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, Verified, Window};
use tensorfold_lanes::config::{Cost, Model};
use tensorfold_lanes::prompt_cache::{Saved, Snapshots, StoreError};
use tensorfold_lanes::stream::Stream;
use tensorfold_lanes::Error;

use crate::engine::Engine;
use crate::mirror;
use crate::slots::{Draft, Slots, Win, RING_LEN};
use crate::snapshot;
use crate::state::MAX_ROWS;

/// One stream's window and a shared forward's rows, ms on the M5 Ultra pair
/// (each stream's extra cost is learned).
///
/// Upstream: backend.zig:9-19  the cost tables.
const fn cost_table(one: f64, row: f64) -> [Cost; MAX_ROWS] {
    let mut c = [Cost { width: 0, ms: 0.0 }; MAX_ROWS];
    let mut i = 0;
    while i < MAX_ROWS {
        c[i] = Cost { width: (i + 1) as u32, ms: one + row * i as f64 };
        i += 1;
    }
    c
}

// the pair's tables (the fabric tranche's EP paths read them; the single
// Mac runs the ONE_MAC_* pair below)
#[allow(dead_code)]
const WINDOW_COSTS: [Cost; MAX_ROWS] = cost_table(13.1, 3.5);
#[allow(dead_code)]
const SHARED_COSTS: [Cost; MAX_ROWS] = cost_table(8.4 + 3.5, 3.5);
/// The same on one M5 Ultra, where a row's own experts are read on that Mac
/// alone.
const ONE_MAC_WINDOW_COSTS: [Cost; MAX_ROWS] = cost_table(13.0, 4.1);
const ONE_MAC_SHARED_COSTS: [Cost; MAX_ROWS] = cost_table(8.4 + 4.1, 4.1);

/// Upstream: backend.zig:23  Backend.
pub struct GlmBackend<'e> {
    pub sl: Slots<'e>,
    /// the stream pointer → its slot
    by: HashMap<usize, u32>,
    /// the next command's words
    words: Vec<u32>,
}

/// The mirror send (upstream `mirror.send`): the peer command. The port's
/// engine has no peer — upstream's `e.ep orelse return` null-ep path, its
/// only shape here.
fn mirror_send(_e: &Engine, _kind: mirror::Kind, _words: &[u32]) {}

/// The family's saved copy inside the store's box (upstream's `Saved` is
/// the thin *Snap itself; the port's box holds the pointer).
struct SavedSnap(*mut snapshot::Snap);

// Safety: the pointer is the slots' snapshot map's Box target (stable until
// drop_saved removes it); the store moves to the engine thread once, before
// any use.
unsafe impl Send for SavedSnap {}

impl<'e> GlmBackend<'e> {
    /// Upstream: backend.zig:28  the fields' init.
    pub fn new(sl: Slots<'e>) -> GlmBackend<'e> {
        GlmBackend { sl, by: HashMap::new(), words: Vec::new() }
    }

    /// Windows of up to 16 rows (drafted == plain at every width), the MTP
    /// head's chains, every stream in one forward.
    ///
    /// Upstream: backend.zig:33  facts.
    pub fn facts(&self) -> Model<'_> {
        Model {
            exact_width: MAX_ROWS as u32,
            first_copy_rows: 4,
            gpu_tokens: true, // one-token rounds queued ahead, each reading the one before's pick on the GPU
            mtp: self.sl.engine().has_mtp(),
            speculate: true,
            speculate_early: false,
            draft_prior: &[],
            plain_guard: true, // a shared round's draft row costs about what a plain row does: draft where it wins
            drafts: 4,
            window_costs: &ONE_MAC_WINDOW_COSTS,
            mtp_step_ms: 1.3,
            shared_step_ms: None,
            draft_kv: None,
            fixed_draft_block: false,
            allocate_shared_drafts: false,
            limit_shared_drafts: false,
            shared_heads: true,
            copy_first: false,
            hold_costs: &[],
            absorb_ms: 0.0,
            shared_mtp_cap: 0,
            draft_confidence: None,
            granted_depth: false,
            draft_slack: 0,
            copy_match: 0,
            streams_exact: true,
            hidden_rows: true,
            batch_rows: MAX_ROWS as u32,
            max_streams: self.sl.slot_count(),
            shared_costs: &ONE_MAC_SHARED_COSTS,
            draft_probabilities: false,
            draft_streams: true,
            copy_drafts: true,
            lone_copies: true,
            head_trees: false,
            lane_costs: &[],
            timed: true,
            lone_cost_tile: 0,
            ..Model::default()
        }
    }

    /// Upstream: backend.zig:70  slotOf.
    fn slot_of(&self, s: *mut Stream<'_>) -> std::result::Result<u32, lanes::Error> {
        self.by
            .get(&(s as usize))
            .copied()
            .ok_or(Error::Backend("unknown stream".into()))
    }

    /// The Snapshots' owner downcast (upstream's `?*anyopaque` → the slot).
    fn slot_of_owner(&self, owner: *mut core::ffi::c_void) -> std::result::Result<u32, StoreError> {
        self.by
            .get(&(owner as usize))
            .copied()
            .ok_or(StoreError::ReadFailed)
    }

    /// Upstream: backend.zig:84  prefill.
    fn prefill_impl(&mut self, s: *mut Stream<'_>) -> std::result::Result<(), lanes::Error> {
        let e = self.sl.engine();
        // SAFETY: the lane core's stream pointer, live under its invariant.
        let stream: &mut Stream<'_> = unsafe { &mut *s };
        if stream.sampling.map(|p| p.temperature > 0.0).unwrap_or(false) {
            return Err(Error::Backend("the GLM family runs greedy only".into()));
        }
        let prompt: Vec<u32> = stream.prompt().to_vec();
        if prompt.is_empty() {
            return Err(Error::Backend("the prompt is empty".into()));
        }
        if prompt.len() + stream.max_new as usize + MAX_ROWS + 1 > e.s().cap as usize {
            return Err(Error::Backend("the context is full".into()));
        }
        let Some(i) = self.sl.free() else {
            return Err(Error::Backend("no free slot".into()));
        };
        self.by.insert(s as usize, i);
        self.words.clear();
        self.words.extend_from_slice(&[i, u32::from(stream.drafts)]);
        self.words.extend_from_slice(&prompt);
        mirror_send(e, mirror::Kind::Begin, &self.words);
        self.sl.begin(i, &prompt, stream.drafts).map_err(lanes_err)?;
        stream.cached = 0;
        let mut at: u32 = 0;
        if !stream.reuse.saved.is_null() {
            // a kept state of this prompt's prefix: the pass starts there
            // SAFETY: the saved pointer the store kept (this family's
            // SavedSnap, pointing at the slots' map's box).
            let snap = unsafe { &*(stream.reuse.saved as *const snapshot::Snap) };
            if (snap.at as usize) < prompt.len() && self.sl.usable(snap) {
                let id = snap.id;
                let snap_at = snap.at;
                mirror_send(e, mirror::Kind::Restore, &[i, id]);
                self.sl.restore(i, id).map_err(lanes_err)?;
                at = snap_at;
                stream.cached = at;
            } else {
                stream.reuse_failed = true;
            }
        }
        let mut next: usize = 0; // the planned chunk starts: a resumed pass cuts where a fresh one does
        while (at as usize) < prompt.len() {
            if stream.is_cancelled() {
                // the core releases the slot
                return Err(Error::Cancelled);
            }
            while next < stream.chunks.len() && stream.chunks[next] <= at {
                next += 1;
            }
            let end: u32 = if next < stream.chunks.len() { stream.chunks[next] } else { prompt.len() as u32 };
            let n = self.sl.chunk_rows(at, end);
            mirror_send(e, mirror::Kind::Chunk, &[i, at, n]);
            self.sl.chunk(i, at, n).map_err(lanes_err)?;
            at += n;
            if stream.reuse.marks.contains(&at) {
                if let Some(hook) = stream.reuse.hook.as_mut() {
                    hook.at(s, at);
                }
            }
        }
        Ok(())
    }
}

fn lanes_err(e: crate::slots::SlotError) -> lanes::Error {
    Error::Backend(format!("{e}"))
}

impl<'e> Snapshots for GlmBackend<'e> {
    /// Upstream: backend.zig:105  snapBytes.
    fn bytes(&self, at: u32) -> u64 {
        snapshot::bytes(&self.sl.engine().c, at, self.sl.resident()) as u64
    }

    /// Upstream: backend.zig:109  snapSave — a stream's prompt state,
    /// mirrored to the peer by id.
    fn save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> std::result::Result<Saved, StoreError> {
        let i = self.slot_of_owner(owner)?;
        let id = self.sl.next_snap();
        if at != self.sl.slot_pos(i) || self.sl.slot_rows(i) != 0 {
            return Err(StoreError::ReadFailed);
        }
        let snap = self.sl.save(i, at, id, self.sl.resident()).map_err(|_| StoreError::ReadFailed)?;
        Ok(Box::new(SavedSnap(snap as *const snapshot::Snap as *mut snapshot::Snap)))
    }

    /// Upstream: backend.zig:222  snapRestore — the prompt pass restores,
    /// before its first chunk.
    fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &Saved) -> std::result::Result<(), StoreError> {
        Err(StoreError::ReadFailed) // upstream's error.BackendRestores
    }

    /// Upstream: backend.zig:245  snapDrop.
    fn drop_saved(&mut self, saved: Saved) {
        let p = Self::saved_ptr(&saved);
        // SAFETY: the slots' map's box (drop removes it — the pointer's
        // last read).
        let id = unsafe { (*(p as *const snapshot::Snap)).id };
        mirror_send(self.sl.engine(), mirror::Kind::Drop, &[id]);
        self.sl.drop(id);
    }

    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let inner = saved.downcast_ref::<SavedSnap>().expect("the family's saved snap");
        inner.0 as *mut core::ffi::c_void
    }

    /// Upstream: backend.zig:113  snapReclaim — the state file's bytes.
    fn reclaim(&mut self, dir: &str, key: u64) -> Option<std::result::Result<u64, StoreError>> {
        let file = snapshot::path(dir, key, 0);
        Some(
            tensorfold_lanes::learned_dirs::file_bytes(std::path::Path::new(&file))
                .map_err(|_| StoreError::ReadFailed),
        )
    }

    /// Upstream: backend.zig:180  snapWrite — a kept state to its file
    /// here and, on a pair, rank 1's half there.
    fn write(&mut self, saved: &Saved, dir: &str, key: u64) -> Option<std::result::Result<(), StoreError>> {
        // SAFETY: the slots' map's box, alive while the store holds it.
        let p = Self::saved_ptr(saved) as *const snapshot::Snap;
        let id = unsafe { (*p).id };
        let file = snapshot::path(dir, key, 0);
        mirror_send(self.sl.engine(), mirror::Kind::Persist, &[id, key as u32, (key >> 32) as u32]);
        Some(self.sl.write_snap(id, &file).map_err(|_| StoreError::WriteFailed))
    }

    /// Upstream: backend.zig:194  snapRead — learned state read back here
    /// and, on a pair, rank 1's half there.
    fn read(&mut self, dir: &str, key: u64, at: u32) -> Option<std::result::Result<Saved, StoreError>> {
        let file = snapshot::path(dir, key, 0);
        let id = self.sl.next_snap();
        mirror_send(self.sl.engine(), mirror::Kind::Load, &[id, key as u32, (key >> 32) as u32, at]);
        Some(
            self.sl.read_snap(id, at, &file).map(|_| {
                let snap = self.sl.snaps_get(id).expect("the read snap");
                let boxed: Saved = Box::new(SavedSnap(snap as *const snapshot::Snap as *mut snapshot::Snap));
                boxed
            }).map_err(|_| StoreError::ReadFailed),
        )
    }

    /// Upstream: backend.zig:214  snapForgetChecked — the file gone here
    /// and, on a pair, rank 1's half removed.
    fn forget_checked(&mut self, dir: &str, key: u64) -> Option<std::result::Result<(), StoreError>> {
        mirror_send(self.sl.engine(), mirror::Kind::Forget, &[key as u32, (key >> 32) as u32]);
        let file = snapshot::path(dir, key, 0);
        Some(
            tensorfold_lanes::learned_dirs::unlink(std::path::Path::new(&file))
                .map_err(|_| StoreError::DeleteFailed),
        )
    }

    fn writes_learned(&self) -> bool {
        true
    }

    fn reads_learned(&self) -> bool {
        true
    }
}


/// The prompt cache's family face over a leaked backend: the store's
/// `Snapshots` when the backend itself must stay where the lane core's
/// borrow put it (upstream metal.zig:171's vtable holds `&h.back`; the
/// port's raw-pointer wrapper rides the same alias, the engine thread
/// its only taker).
#[derive(Clone, Copy)]
pub struct GlmSnaps<'e> {
    pub b: *mut GlmBackend<'e>,
}

// Safety: the backend is the serve path's leaked one, outliving the
// store; the engine thread is the bridge's only caller.
unsafe impl Send for GlmSnaps<'_> {}
unsafe impl Sync for GlmSnaps<'_> {}

impl<'e> Snapshots for GlmSnaps<'e> {
    fn bytes(&self, at: u32) -> u64 {
        // Safety: the leaked backend, alive for the host's life.
        unsafe { (*self.b).bytes(at) }
    }
    fn save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        // Safety: as `bytes`; the store's save runs between rounds.
        unsafe { (*self.b).save(owner, at) }
    }
    fn restore(&mut self, owner: *mut core::ffi::c_void, saved: &Saved) -> Result<(), StoreError> {
        unsafe { (*self.b).restore(owner, saved) }
    }
    fn drop_saved(&mut self, saved: Saved) {
        unsafe { (*self.b).drop_saved(saved) }
    }
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        GlmBackend::saved_ptr(saved)
    }
    fn reclaim(&mut self, dir: &str, key: u64) -> Option<Result<u64, StoreError>> {
        unsafe { (*self.b).reclaim(dir, key) }
    }
    fn write(&mut self, saved: &Saved, dir: &str, key: u64) -> Option<Result<(), StoreError>> {
        unsafe { (*self.b).write(saved, dir, key) }
    }
    fn read(&mut self, dir: &str, key: u64, at: u32) -> Option<Result<Saved, StoreError>> {
        // the trait's method, through its fully-qualified shape (the
        // std io read on the deref target shadows the plain call)
        Snapshots::read(unsafe { &mut *self.b }, dir, key, at)
    }
    fn forget(&mut self, dir: &str, key: u64) {
        unsafe { (*self.b).forget(dir, key) }
    }
    fn forget_checked(&mut self, dir: &str, key: u64) -> Option<Result<(), StoreError>> {
        unsafe { (*self.b).forget_checked(dir, key) }
    }
    fn writes_learned(&self) -> bool {
        unsafe { (*self.b).writes_learned() }
    }
    fn reads_learned(&self) -> bool {
        unsafe { (*self.b).reads_learned() }
    }
}

impl<'e> Backend for GlmBackend<'e> {
    /// Upstream: backend.zig:84  prefill (through the port's impl above).
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.prefill_impl(s)
    }

    /// Upstream: backend.zig:227  first.
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        let i = self.slot_of(s)?;
        if position != self.sl.length(i) as u64 {
            return Err(Error::PositionMismatch);
        }
        // SAFETY: the last window's flush waited.
        let pick = unsafe { self.sl.engine().u32s(self.sl.engine().sc().picks, 1)[0] };
        Ok(self.sl.ring_put(pick) as u64)
    }

    /// Upstream: backend.zig:231  queue — the next one-token round queued
    /// ahead: its token the handle's (read on the GPU) or the host's, its
    /// pick a handle.
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        let i = self.slot_of(s)?;
        if position != self.sl.length(i) as u64 + 1 {
            return Err(Error::PositionMismatch);
        }
        let from = match feed {
            Feed::Handle(h) => h as u32,
            Feed::Value(v) => self.sl.ring_put(v),
        };
        Ok(self.sl.queue_round(i, from).map_err(lanes_err)? as u64)
    }

    /// Upstream: backend.zig:241  read.
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.sl.ring_get(handle as u32).map_err(lanes_err)
    }

    /// Upstream: backend.zig:244  verify — one forward over every window,
    /// each row drawn at its position.
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        let mut wins: Vec<Win<'_>> = Vec::new();
        let mut total: usize = 0;
        for w in windows {
            if w.parents.is_some() || w.early {
                return Err(Error::Backend("tree windows are not the GLM family's".into()));
            }
            let i = self.slot_of(w.stream)?;
            let at = self.sl.length(i);
            for (r, &p) in w.positions.iter().enumerate() {
                if p != at as u64 + r as u64 + 1 {
                    return Err(Error::PositionMismatch);
                }
            }
            if w.held > self.sl.slot_held_n(i) || at + w.rows() as u32 + 1 > self.sl.engine().s().cap {
                return Err(lanes::Error::Backend("the window is out of step".into()));
            }
            total += w.rows();
            wins.push(Win {
                slot: i,
                pending: w.pending,
                held: w.held,
                tokens: w.tokens,
                masks: w.masks,
            });
        }
        if total > MAX_ROWS {
            return Err(lanes::Error::Backend("the window is out of step".into()));
        }
        let mirror_wins: Vec<mirror::Win<'_>> = wins
            .iter()
            .map(|w| mirror::Win { slot: w.slot, pending: w.pending, held: w.held, tokens: w.tokens })
            .collect();
        mirror::window_words(&mut self.words, self.sl.digest, &mirror_wins);
        mirror_send(self.sl.engine(), mirror::Kind::Window, &self.words);
        self.sl.window(&wins).map_err(lanes_err)?;
        // SAFETY: the window's flush waited.
        let picks = unsafe { self.sl.engine().u32s(self.sl.engine().sc().picks, total) };
        let mut row: usize = 0;
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            let win = &wins[row];
            o.sampled[..w.rows()].copy_from_slice(&picks[row..][..w.rows()]);
            // SAFETY: the held drafts read after the flush.
            let held = unsafe { self.sl.engine().u32s(self.sl.slot_held(win.slot), w.held as usize) };
            o.drafts[..w.held as usize].copy_from_slice(held);
            o.drafts[w.held as usize..].copy_from_slice(w.tokens);
            row += w.rows();
        }
        Ok(())
    }

    /// Upstream: backend.zig:268  keep.
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        for (w, path) in windows.iter().zip(paths.iter()) {
            for (k, &r) in path.iter().enumerate() {
                if r != k as u32 {
                    return Err(Error::Backend("tree windows are not the GLM family's".into()));
                }
            }
            let i = self.slot_of(w.stream)?;
            let kept = path.len() as u32;
            if kept == 0 || kept > self.sl.slot_rows(i) {
                return Err(lanes::Error::Backend("the keep is out of step".into()));
            }
            mirror_send(self.sl.engine(), mirror::Kind::Keep, &[i, kept]);
            self.sl.keep(i, kept).map_err(lanes_err)?;
        }
        Ok(())
    }

    /// Upstream: backend.zig:280  draft.
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        if requests.len() > MAX_ROWS {
            return Err(lanes::Error::Backend("the drafts are out of step".into()));
        }
        // the first tokens owned (a prompt's first token, the one its head
        // absorbs with — upstream's `ones` array, the port's Vec so the
        // drafts' borrows can share one lifetime)
        let mut firsts: Vec<Option<u32>> = Vec::with_capacity(requests.len());
        for r in requests.iter() {
            if r.early || r.lanes.is_some() || r.ranks {
                return Err(Error::Backend("tree drafts are not the GLM family's".into()));
            }
            if let Some(path) = r.rows {
                if path.len() != r.follow.len() {
                    return Err(lanes::Error::Backend("the drafts are out of step".into()));
                }
                for (j, &x) in path.iter().enumerate() {
                    if x != j as u32 {
                        return Err(Error::Backend("tree drafts are not the GLM family's".into()));
                    }
                }
            }
            firsts.push(match r.first {
                Some(Feed::Handle(h)) => Some(self.sl.ring_get(h as u32).map_err(lanes_err)?),
                Some(Feed::Value(v)) => Some(v),
                None => None,
            });
        }
        // the drafts borrow the owned firsts and the requests alike
        let ones: Vec<u32> = firsts.iter().map(|f| f.unwrap_or(0)).collect();
        let mut drafts: Vec<Draft<'_>> = Vec::new();
        for (k, r) in requests.iter().enumerate() {
            let follow: &[u32] = match r.first {
                Some(_) => &ones[k..k + 1],
                None => r.follow,
            };
            let slot = self.slot_of(r.stream)?;
            drafts.push(Draft { slot, prompt: r.rows.is_none(), follow, depth: r.depth });
        }
        self.sl.check_drafts(&drafts).map_err(lanes_err)?; // before rank 1 hears of them: it must never fail where rank 0 did not
        let mirror_drafts: Vec<mirror::Draft<'_>> = drafts
            .iter()
            .map(|d| mirror::Draft { slot: d.slot, prompt: d.prompt, depth: d.depth, follow: d.follow })
            .collect();
        mirror::draft_words(&mut self.words, &mirror_drafts);
        mirror_send(self.sl.engine(), mirror::Kind::Draft, &self.words);
        self.sl.draft_all(&drafts).map_err(lanes_err)?;
        Ok(())
    }

    /// Upstream: backend.zig:305  release.
    fn release(&mut self, s: *mut Stream<'_>) {
        if let Some(i) = self.by.remove(&(s as usize)) {
            self.sl.release(i);
        }
    }
}

impl Drop for GlmBackend<'_> {
    fn drop(&mut self) {
        // the slots drop with the backend (their states' boxes in the
        // Slots' own Drop)
    }
}

/// The family's ring length re-exported for the server's handle math
/// (upstream reads slots' ring_len through the backend).
pub const BACKEND_RING: usize = RING_LEN;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::test_checkpoint::{tensors_for, write_checkpoint, write_config};
    use tensorfold_lanes::stream::Spec;

    /// The port's own live gate: a stream driven through the lanes'
    /// Backend trait — prefill, the first token, a shared window's verify,
    /// a keep, and drafts — over the real kernels and the synthetic zero
    /// checkpoint. The trait's contract (positions, handles, the verify's
    /// read-back shape) is what the round loop builds on.
    #[test]
    fn a_stream_drives_through_the_backend_trait() {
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
        let dir = std::env::temp_dir().join(format!("glm-backend-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let c = Config::default();
        write_checkpoint(&dir, &tensors_for(&c, None, None));
        write_config(&dir, &c);
        let e = Engine::load(dir.to_str().unwrap(), 512).unwrap();
        let mut b = GlmBackend::new(Slots::init(&e, 1));

        // the model facts: the pinned shape's surface
        let facts = b.facts();
        assert_eq!(MAX_ROWS as u32, facts.exact_width);
        assert!(facts.mtp);
        assert!(facts.gpu_tokens);

        // the stream, boxed like the lane core's (the locals the window
        // borrows live before it: the Box's lifetime param unifies with
        // theirs through the raw stream pointer's type)
        let prompt: Vec<u32> = (200..220).collect();
        let positions = [prompt.len() as u64 + 1];
        let mut stream = Box::new(Stream::init(Spec::new("s0", &prompt, 8)));
        let s: *mut Stream<'_> = &mut *stream;

        // prefill: the prompt in chunks, the head absorbing each row
        b.prefill(s).unwrap();
        // SAFETY: the boxed stream, alive through the test.
        let stream_ref = unsafe { &mut *s };
        assert_eq!(0, stream_ref.cached);
        assert!(!stream_ref.reuse_failed);

        // the first token at the prompt's end: a handle
        let handle = b.first(s, prompt.len() as u64).unwrap();
        let first = Backend::read(&mut b, handle).unwrap();

        // a shared window over the stream: the pending row is the prompt's
        // last, drawn at position prompt.len() + 1
        let at = prompt.len() as u64 + 1;
        let win = Window {
            masks: &[],
            stream: s,
            pending: first,
            held: 0,
            tokens: &[],
            parents: None,
            positions: &positions,
            early: false,
        };
        let mut sampled = [0u32; 1];
        let mut drafts = [0u32; 0]; // the lanes core's shape: rows - 1
        let mut rows = <[tensorfold_lanes::LogprobRow; 1]>::default();
        {
            let mut out = Verified { sampled: &mut sampled, drafts: &mut drafts, rows: &mut rows };
            b.verify(std::slice::from_ref(&win), std::slice::from_mut(&mut out)).unwrap();
        }
        // the keep: the window's row stays
        b.keep(std::slice::from_ref(&win), &[&[0]]).unwrap();

        // drafts: the head absorbs the kept row and holds two
        b.draft(&[DraftRequest::new(s, &[sampled[0]], at, at + 1, 2)]).unwrap();

        // a queued round: the next one-token row ahead of the verify
        let q = b.queue(s, Feed::Value(first), at + 1).unwrap();
        let _next = Backend::read(&mut b, q).unwrap();

        // and the release
        b.release(s);
        assert!(b.sl.free().is_some());
        b.sl.shutdown();

        // the learned states: a save through the Snapshots trait, its file
        // written, read back as a new snapshot, and the files forgotten
        use tensorfold_lanes::prompt_cache::Snapshots as _;
        let dir_learn = std::env::temp_dir().join(format!("glm-learn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_learn);
        std::fs::create_dir_all(&dir_learn).unwrap();
        let e2 = Engine::load(dir.to_str().unwrap(), 512).unwrap();
        let mut b2 = GlmBackend::new(Slots::init(&e2, 1));
        // --learn: the learned paths' snapshots are non-resident (their
        // files carry the MLA prefixes too, readSnap's size)
        b2.sl.learned = Some(dir_learn.to_str().unwrap().to_string());
        let mut stream2 = Box::new(Stream::init(Spec::new("s0", &prompt, 4)));
        let s2: *mut Stream<'_> = &mut *stream2;
        b2.prefill(s2).unwrap();
        // Safety: the boxed stream, alive through the test.
        let owner = s2 as *mut core::ffi::c_void;
        let saved = b2.save(owner, prompt.len() as u32).unwrap();
        let key = 0x1234_5678_9abc_def0u64;
        b2.write(&saved, dir_learn.to_str().unwrap(), key).unwrap().unwrap();
        assert!(tensorfold_lanes::learned_dirs::file_bytes(std::path::Path::new(
            &snapshot::path(dir_learn.to_str().unwrap(), key, 0)
        ))
        .is_ok());
        let read_back = Snapshots::read(&mut b2, dir_learn.to_str().unwrap(), key, prompt.len() as u32).unwrap().unwrap();
        // the read-back's snapshot stands at the saved position
        // SAFETY: the family's saved bridge.
        let p = GlmBackend::saved_ptr(&read_back) as *const snapshot::Snap;
        assert_eq!(prompt.len() as u32, unsafe { (*p).at });
        assert_eq!(prompt.len() as u32, unsafe { (*p).at });
        let forget_file = snapshot::path(dir_learn.to_str().unwrap(), key, 0);
        assert!(std::path::Path::new(&forget_file).exists(), "the written file");
        b2.forget_checked(dir_learn.to_str().unwrap(), key).unwrap().unwrap();
        assert!(
            !std::path::Path::new(&forget_file).exists(),
            "the learned file forgotten"
        );
        let _ = std::fs::remove_dir_all(&dir_learn);
        let _ = std::fs::remove_dir_all(&dir);
        // Safety: the test's own env edit, undone.
        unsafe {
            std::env::remove_var("GLM_LAYERS");
        }
    }
}
