//! The lane core's Metal backend for Nemotron: streams' rows in one
//! forward a round, drawn tokens in GPU slots.
//!
//! Port of `zig/src/families/nemotron/backend.zig` (559 lines), with
//! its timing (timing.zig) and prompt-state snapshots (snapshot.zig)
//! beside it. The model rides a borrow (`Metal<'m>`, upstream's
//! `*Model`); the pool and scratch are the backend's own and the head
//! reads the pool through the upstream pointer. macOS-gated.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::sync::Arc;

use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, Verified, Window};
use tensorfold_lanes::stream::Stream;
use tensorfold_metal::sync::CommandBuffer;
use tensorfold_metal::Buffer;

use crate::error::Error;
use crate::forward::{self, Draw, Enc, Forward, Seg, Store};
use tensorfold_metal::Fence;
use crate::head_block;
use crate::model::Model;
use crate::head_tree;
use crate::mtp;
use crate::prefill;
use crate::snapshot;
use crate::state::{Cache, Pool, Scratch, MAX_ROWS};
use crate::timing::{Costs, Kind, Timing};

/// Rounds in the token ring (upstream backend.zig:20 ring).
const RING: u64 = 1 << 16;

/// A lone stream's window rows at most, and a shared round's (upstream
/// backend.zig:23 max_window).
pub const MAX_WINDOW: usize = 16;

/// A stream's tree window's rows at most (its lanes) (upstream
/// backend.zig:26 max_lanes).
pub const MAX_LANES: usize = 64;

/// Prompt chunks this short take the decode kernels, longer ones the
/// prefill kernels (Python's fused_rows) (upstream backend.zig:29
/// fused_rows).
pub const FUSED_ROWS: usize = 16;

/// One command buffer in flight: the token slots below `end` are
/// written when it lands (upstream backend.zig:33 Flight).
pub struct Flight {
    end: u64,
    cb: CommandBuffer,
    kind: Kind,
}

/// A window's host rows in the token ring: the pending token at
/// `stage`, then `n` tokens after its `held` drafts (upstream
/// backend.zig:36 Fill).
#[derive(Clone, Copy)]
struct Fill {
    stage: u64,
    held: usize,
    n: usize,
}

/// The backend's options (upstream backend.zig:38 Options).
#[derive(Clone)]
pub struct Options {
    /// a stream's prompt + reply + a window, in rows
    pub capacity: usize,
    /// prompt rows a forward (the lane engine's PrefillPlan step)
    pub chunk: usize,
    /// load the MTP head
    pub drafts: bool,
    /// streams at once
    pub streams: usize,
    /// a shared round's rows at most
    pub batch_rows: usize,
    /// the head drafts greedy chains in one pass with these placeholder rows
    pub block: Option<Arc<head_block::Weights>>,
}

impl Default for Options {
    /// (upstream's struct-literal defaults)
    fn default() -> Options {
        Options {
            capacity: 0,
            chunk: 2048,
            drafts: true,
            streams: 8,
            batch_rows: 32,
            block: None,
        }
    }
}

/// The lane core's Metal backend (upstream backend.zig:47 Metal).
pub struct Metal<'m> {
    /// the model, upstream's `m: *Model` — the port's raw pointer (the
    /// owner holds it; the trainer's sites attach reborrows the
    /// weights through `model_mut`)
    pub m: *mut Model,
    pub o: Options,
    pub pool: Pool,
    pub scratch: Scratch,
    /// prompt chunks over fused_rows
    pub wide: Option<prefill::Prefill<'m>>,
    pub head: Option<mtp::Head<'m>>,
    /// each stream's cache, keyed by its pointer (the qwen35
    /// backend.rs discipline; the snapshot's save reads it)
    pub(crate) caches: HashMap<usize, Box<Cache>>,
    /// u32 `[ring]`: drawn tokens and host-fed ones
    pub tokens: Buffer,
    /// u32 `[capacity]`
    pub prompt: Buffer,
    pub fence: Fence,
    pub next: u64,
    /// slots below this are written and visible to the host
    pub landed: u64,
    /// the command buffers in flight (the GPU round's loop reads the
    /// count to keep `ahead` submitted)
    pub flights: Vec<Flight>,
    pub timing: Timing,
    pub costs: Costs,
    /// routed experts' kernel geometry (bit-identical)
    pub geometry: usize,
    /// routed experts' member rows a pass (bit-identical; 3: tf_experts_w; one at a time for one row)
    pub members: usize,
    /// the head keeps every chained level's best tokens, asked or not (shared rounds' grafts)
    pub ranks_always: bool,
    /// concurrent encoders with barriers on data flow (false: serial
    /// encoders) — the port models upstream's encoder kind through the
    /// Enc's barrier flag; the underlying MTL encoder stays the
    /// device's default
    pub concurrent: bool,
    /// GPU ms of every command buffer landed so far
    pub gpu_ms: f64,
    /// and of the last one
    pub last_ms: f64,
}

/// The round loop's setup facts from the host-side fields alone.
///
/// Labelled host adaptation: upstream's `zero_budget_test.zig:102` builds a
/// `Metal` with `undefined` buffers and reads `facts`; factoring the pure
/// field reads out lets the host walk run without device allocations.
/// Upstream: `backend.zig:151  pub fn facts`.
pub(crate) fn facts_from<'a>(
    drafting: bool,
    costs: &'a Costs,
    o: &Options,
) -> tensorfold_lanes::config::Model<'a> {
    tensorfold_lanes::config::Model {
        exact_width: if drafting { MAX_WINDOW as u32 } else { 1 },
        gpu_tokens: true,
        mtp: drafting,
        allocate_shared_drafts: drafting,
        limit_shared_drafts: drafting,
        speculate: drafting,
        speculate_early: false,
        draft_prior: &crate::config::DRAFT_PRIOR,
        drafts: 4,
        window_costs: &costs.window[..costs.windows.min(MAX_WINDOW)],
        mtp_step_ms: costs.head_ms,
        hidden_rows: true,
        plain_share: true,
        batch_rows: o.batch_rows as u32,
        max_streams: o.streams as u32,
        shared_costs: &costs.shared[..costs.shareds],
        head_trees: drafting,
        lane_costs: &costs.window[..costs.windows],
        ..tensorfold_lanes::config::Model::default()
    }
}

impl<'m> Metal<'m> {
    /// The model (upstream's `m.` reads through the pointer; the owner
    /// holds it for the backend's lifetime).
    pub fn model(&self) -> &Model {
        unsafe { &*self.m }
    }

    /// The model mutably (the trainer's sites attach reborrows the
    /// weights).
    ///
    /// # Safety
    ///
    /// The caller must hold the backend's exclusive use.
    pub unsafe fn model_mut(&mut self) -> &mut Model {
        unsafe { &mut *self.m }
    }

    /// (upstream backend.zig:71 init — the model through the owner's
    /// pointer)
    pub fn init(m: *mut Model, mut o: Options) -> Result<Metal<'m>, Error> {
        if o.batch_rows > MAX_ROWS {
            return Err(Error::BatchTooWide); // verify and draft hold st.max_rows streams
        }
        // SAFETY: the owner's model, alive through the init.
        let m: &Model = unsafe { &*m };
        let device = m.gpu.device();
        let (capacity, chunk, streams, batch_rows) = (o.capacity, o.chunk, o.streams, o.batch_rows);
        let rows = batch_rows.max(MAX_LANES);
        let pool = Pool::init(device, &m.config, rows + streams + 1, streams + 4)
            .map_err(|e| Error::Lanes(e.to_string()))?;
        let mut head = m.weights.mtp.as_ref().map(|mtp| {
            mtp::Head::init(
                device,
                &m.config,
                &m.kernels,
                &m.weights,
                mtp,
                &pool,
                MAX_LANES,
                capacity,
            )
        });
        if let Some(h) = &mut head {
            h.block = o.block.take();
        }
        let wide = if chunk > FUSED_ROWS {
            Some(prefill::Prefill::init(&m.gpu, m, chunk.min(capacity))?)
        } else {
            None
        };
        let scratch = Scratch::init(device, &m.config, rows, capacity);
        Ok(Metal {
            wide,
            m: m as *const Model as *mut Model,
            o,
            pool,
            scratch,
            head,
            caches: HashMap::new(),
            tokens: device.buffer_with_options((RING * 4) as usize, crate::state::options()),
            prompt: device.buffer_with_options((capacity.max(16)) * 4, crate::state::options()),
            fence: Fence::init(device).map_err(Error::LanesFence)?,
            next: 0,
            landed: 0,
            flights: Vec::new(),
            timing: Timing::default(),
            costs: Costs::default(),
            geometry: 0,
            members: 3,
            ranks_always: false,
            concurrent: true,
            gpu_ms: 0.0,
            last_ms: 0.0,
        })
    }

    /// The facts the round loop reads at setup (Python's NemotronH
    /// attributes), with this engine's own timings (upstream
    /// backend.zig:151 facts).
    pub fn facts(&self) -> tensorfold_lanes::config::Model<'_> {
        facts_from(self.head.is_some(), &self.costs, &self.o)
    }

    /// The pass over the backend's scratch (upstream backend.zig:149
    /// forward) — through the upstream pointers: the model and pool
    /// outlive the pass, and the scratch rides Forward's own raw
    /// pointer, so the pass frees the backend's other borrows.
    pub fn forward(&mut self) -> Forward<'m> {
        // SAFETY: the pool is the backend's own field, alive as long as
        // the backend the pass runs against.
        let pool: &'m Pool = unsafe { &*(&self.pool as *const Pool) };
        // Safety: the scratch the backend holds, alive for the pass
        // (the pass's writes cite their sites); the mutable reborrow
        // from `&mut self` extends through the raw cast.
        let scratch: &'m mut Scratch = unsafe { &mut *(&mut self.scratch as *mut Scratch) };
        // Safety: the model the owner holds; the pass reads it.
        let m: &'m Model = unsafe { &*self.m };
        let mut f = Forward::new(
            m.config.clone(),
            &m.kernels,
            &m.weights,
            scratch,
            pool,
        );
        f.geometry = self.geometry;
        f.members = self.members;
        f
    }

    /// The cache a stream holds (upstream backend.zig:153 cacheOf).
    pub fn cache_of(&mut self, s: *mut Stream<'_>) -> Result<&mut Cache, tensorfold_lanes::Error> {
        self.caches
            .get_mut(&(s as usize))
            .map(|c| &mut **c)
            .ok_or_else(|| {
                tensorfold_lanes::Error::Backend("the backend does not hold this stream".into())
            })
    }

    /// One command buffer after the fence; `end`: the token slots below
    /// it are written when it completes (upstream backend.zig:158
    /// submit — the port's body a closure over a reborrow of the
    /// backend, the job's data captured by the caller).
    pub fn submit(
        &mut self,
        kind: Kind,
        end: u64,
        body: &mut dyn FnMut(&mut Metal<'m>, &mut Enc) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let t0 = std::time::Instant::now();
        // the autorelease pool upstream wraps every encode in; the
        // port's encode scopes run on threads without pool pops (the
        // device.rs note). The gpu through the raw model pointer (the
        // owner holds it; the body's reborrow of self ends before the
        // pass lands).
        let gpu = unsafe { &(*self.m).gpu };
        let pass = gpu.command().compute();
        let mut e = Enc::new(pass.encoder());
        if self.concurrent {
            e = e.concurrent();
        }
        self.fence.wait(&e.e);
        body(self, &mut e)?;
        self.fence.update(&e.e);
        let cb = pass.launch();
        self.timing.encode_ms[kind as usize] += t0.elapsed().as_secs_f64() * 1e3;
        self.flights.push(Flight { end, cb, kind });
        Ok(())
    }

    /// Wait for the oldest command buffer in flight and record its GPU
    /// time (upstream backend.zig:176 land).
    pub fn land(&mut self) -> Result<(), Error> {
        let f = self.flights.remove(0);
        f.cb.wait();
        if let Some(text) = f.cb.failure() {
            eprintln!("command buffer failed: {text}");
            return Err(Error::GpuFailed);
        }
        self.landed = self.landed.max(f.end);
        self.last_ms = f.cb.gpu_seconds() * 1e3;
        self.gpu_ms += self.last_ms;
        self.timing.ms[f.kind as usize] += self.last_ms;
        self.timing.count[f.kind as usize] += 1;
        Ok(())
    }

    pub fn drain(&mut self) -> Result<(), Error> {
        while !self.flights.is_empty() {
            self.land()?;
        }
        Ok(())
    }

    fn wait(&mut self, handle: u64) -> Result<(), Error> {
        while handle >= self.landed {
            if self.flights.is_empty() {
                return Err(Error::NoSuchToken);
            }
            self.land()?;
        }
        Ok(())
    }

    /// A handle's slot in the token ring (upstream backend.zig:202
    /// slot).
    pub fn slot(h: u64) -> usize {
        (h % RING * 4) as usize
    }

    /// A host token into a fresh ring slot (no command in flight reads
    /// a fresh slot) (upstream backend.zig:332 feedSlot).
    pub fn feed_slot(&mut self, feed: Feed) -> u64 {
        match feed {
            Feed::Handle(h) => h,
            Feed::Value(v) => {
                let h = self.take(1);
                let at = Metal::slot(h);
                self.tokens.bytes_mut()[at..at + 4].copy_from_slice(&v.to_le_bytes());
                h
            }
        }
    }

    /// `n` consecutive token slots (never wrapping the ring) (upstream
    /// backend.zig:207 take).
    pub fn take(&mut self, n: u64) -> u64 {
        if self.next % RING + n > RING {
            self.next += RING - self.next % RING;
        }
        let h = self.next;
        self.next += n;
        h
    }

    /// Commit a verify whose rows all stayed (the round loop calls
    /// keep() only when it drops rows) (upstream backend.zig:215
    /// settle).
    fn settle(&mut self, s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
        let pending = self
            .caches
            .get_mut(&(s as usize))
            .and_then(|c| c.pending.take());
        if let Some(p) = pending {
            // Safety: the registered Box's cache; the map borrow ends at
            // the raw pointer.
            let c: *mut Cache = self.caches.get_mut(&(s as usize)).expect("held").as_mut() as *mut Cache;
            let c = unsafe { &mut *c };
            c.commit(&mut self.pool, p.rows);
        }
        Ok(())
    }

    /// A stream's draw at `position`: argmax, or its keyed sampler
    /// (rows after it at the next positions) (upstream backend.zig:220
    /// drawOf).
    fn draw_of(s: *mut Stream<'_>, position: u64) -> Draw {
        // Safety: the stream's sampling.
        match unsafe { (*s).sampling } {
            Some(t) => Draw::Sampled(forward::Sampled {
                sampling: t,
                position,
            }),
            None => Draw::Greedy,
        }
    }

    /// The fresh state slot a segment stores to: always after all its
    /// rows, after its replayed rows if it has any (upstream
    /// backend.zig:225 slotFor).
    pub fn slot_for(&mut self, c: &Cache, store: Store) -> Result<i32, Error> {
        if store == Store::Full || c.replay > 0 {
            Ok(self.pool.take().map_err(|e| Error::Lanes(e.to_string()))? as i32)
        } else {
            Ok(-1)
        }
    }

    /// Hold a forward's Mamba outcome for the round loop's keep (its
    /// rows' inputs went to the other parity) (upstream backend.zig:230
    /// hold).
    pub fn hold(c: &mut Cache, rows: usize, store: Store, state: i32) {
        c.pending = Some(crate::state::Pending {
            rows,
            slot: if state >= 0 { Some(state as u32) } else { None },
            parity: 1 - c.parity,
            full: store == Store::Full,
        });
    }

    /// Move a kept tree path's key and value rows into place before
    /// anything reads the stream's caches (upstream backend.zig:463
    /// compactNow).
    pub fn compact_now(f: &Forward, e: &mut Enc, c: &mut Cache) {
        let Some(k) = c.compact.take() else {
            return;
        };
        for (a, kv) in c.kv.iter().enumerate().take(c.attentions) {
            if a > 0 {
                e.alongside();
            }
            crate::tree::compact(f, e, &kv.clone(), k.len, &k.path[..k.n]);
        }
    }
}

/// The vtable (upstream backend.zig:113 backend + the fns at :236-558).
impl Backend for Metal<'_> {
    /// (upstream backend.zig:236 prefillFn)
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
        type PromptState = (Vec<u32>, usize, Vec<u32>, *mut core::ffi::c_void);
        // Safety: the stream's fields (the prompt, the chunk plan, the
        // reuse state).
        let (ids, max_new, chunks, saved): PromptState = unsafe {
            let stream = &mut *s;
            (
                stream.prompt().to_vec(),
                stream.max_new as usize,
                stream.chunks.to_vec(),
                stream.reuse.saved,
            )
        };
        if ids.is_empty() || ids.len() + max_new + MAX_WINDOW > self.o.capacity {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::PromptTooLong.to_string(),
            ));
        }
        // Safety: the stream's cancelled flag.
        if unsafe { (*s).is_cancelled() } {
            return Err(tensorfold_lanes::Error::Cancelled);
        }
        let rows_needed = self
            .o
            .capacity
            .min(ids.len() + max_new + MAX_LANES + 1); // the reply and a widest window past it
        self.drain().map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        if self.caches.remove(&(s as usize)).is_some() {
            // the old cache's buffers free on drop (upstream's deinit)
        }
        let head = self.head.is_some();
        let mut c = Box::new(Cache::init(
            self.model().gpu.device(),
            &self.model().config,
            rows_needed,
            head,
        ));
        c.rid = self.pool.take_rid().map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        self.caches.insert(s as usize, c);
        let c_ptr: *mut Cache = &mut **self.caches.get_mut(&(s as usize)).expect("just inserted");
        // Safety: the Box in the map outlives the pass (the backend
        // drops it at the release); the pass's use and the hook's
        // between-chunk reads do not overlap.
        let c = unsafe { &mut *c_ptr };
        {
            let words: &[u8] = unsafe {
                std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4)
            };
            self.prompt.bytes_mut()[..ids.len() * 4].copy_from_slice(words);
        }
        let mut at: usize = 0;
        if !saved.is_null() {
            // a kept state of this prompt's prefix: the pass starts there
            // Safety: the store's Snap, alive while the entry is.
            let snap = unsafe { &*(saved as *const snapshot::Snap) };
            if (snap.at as usize) < ids.len()
                && snapshot::restore(self, c, snap).is_ok()
            {
                at = snap.at as usize;
            }
            // Safety: the stream's cached/reuse_failed.
            unsafe {
                (*s).cached = at as u32;
                (*s).reuse_failed = at == 0;
            }
        }
        // a command buffer a chunk, each committed before the one ahead
        // of it is waited on, so the GPU keeps a chunk queued
        let mut k = 0usize;
        while at < ids.len() {
            while k < chunks.len() && chunks[k] as usize <= at {
                k += 1;
            }
            let end = if k < chunks.len() {
                (chunks[k] as usize).min(ids.len())
            } else {
                ids.len()
            };
            let rows = self.o.chunk.min(end - at);
            // Safety: the stream's cancelled flag; release() waits for
            // the chunk still in flight.
            if unsafe { (*s).is_cancelled() } {
                return Err(tensorfold_lanes::Error::Cancelled);
            }
            let end_slot = self.next;
            let prompt_b = self.prompt.clone();
            let mut body = |b: &mut Metal<'_>, e: &mut Enc| -> Result<(), Error> {
                let d = b.model().config.hidden * 2;
                let fresh = b.pool.take().map_err(|e| Error::Lanes(e.to_string()))?;
                let prompt_b = prompt_b.clone();
                let mut out = b.scratch.x.clone(); // the chunk's final-normed rows
                {
                    // Safety: the registered Box's cache.
                    let cc = unsafe { &mut *c_ptr };
                    let f = b.forward();
                    if rows <= FUSED_ROWS {
                        let segs = [Seg {
                            rows,
                            cache: cc,
                            store: Store::Full,
                            slot: fresh as i32,
                            slots: &[],
                            parents: None,
                            draw: Draw::Greedy,
                            gpu: None,
                            gpu_tree: None,
                        }];
                        f.body(e, &segs, &prompt_b, at * 4);
                    } else {
                        let w = b.wide.as_mut().expect("the wide prefill");
                        // SAFETY: the erased pointer's read (the chunk's encoder).
                        #[allow(clippy::unnecessary_cast)]
                        w.chunk(e as *mut Enc<'_> as *mut Enc<'static>, f, cc, &prompt_b, at * 4, rows, fresh);
                        out = w.s.x.clone();
                    }
                    cc.advance(&mut b.pool, rows, fresh);
                }
                // the head's cache takes each row whose next token the
                // prompt holds, as many rows a call as a window
                let absorbed = (at + rows).min(ids.len() - 1) - at;
                if let Some(h) = &mut b.head {
                    let mut r = 0usize;
                    while r < absorbed {
                        let cc = unsafe { &mut *c_ptr };
                        h.absorb(
                            e,
                            cc,
                            (MAX_WINDOW).min(absorbed - r),
                            &out,
                            r * d,
                            &prompt_b,
                            (at + 1 + r) * 4,
                        );
                        r += MAX_WINDOW;
                    }
                }
                let cc = unsafe { &mut *c_ptr };
                cc.start = 0;
                cc.rows = rows;
                if rows > FUSED_ROWS {
                    // the last row where the first draw and the head read it
                    e.pipe(b.model().kernels.get("tf_copy_rows"));
                    e.buf(&out, (rows - 1) * d, 0);
                    e.buf(&b.scratch.x, 0, 1);
                    e.run([d / 2, 1, 1], [256, 1, 1]);
                    cc.rows = 1;
                }
                Ok(())
            };
            self.submit(Kind::Prefill, end_slot, &mut body)
                .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
            while self.flights.len() > 1 {
                self.land().map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
            }
            at += rows;
            // Safety: the stream's reuse hook and marks.
            unsafe {
                if let Some(mut hk) = (*s).reuse.hook.take() {
                    if (*s).reuse.marks.contains(&(at as u32)) {
                        hk.at(s, at as u32);
                    }
                    (*s).reuse.hook = Some(hk);
                }
            }
        }
        Ok(())
    }

    /// (upstream backend.zig:314 firstFn)
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, tensorfold_lanes::Error> {
        let h = self.take(1);
        let how = Self::draw_of(s, position);
        let c_ptr: *mut Cache = self.cache_of(s)? as *mut Cache;
        let end = h + 1;
        let mut body = |b: &mut Metal<'_>, e: &mut Enc| -> Result<(), Error> {
            // Safety: the registered Box's cache.
            let cc = unsafe { &mut *c_ptr };
            let segs = [Seg {
                rows: cc.rows,
                cache: cc,
                store: Store::Full,
                slot: -1,
                slots: &[],
                parents: None,
                draw: how,
                gpu: None,
                gpu_tree: None,
            }];
            b.forward().draw(e, &segs, forward::Head::Last, &b.tokens, Metal::slot(h));
            Ok(())
        };
        self.submit(Kind::Prefill, end, &mut body)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        Ok(h)
    }

    /// (upstream backend.zig:343 queueFn)
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, tensorfold_lanes::Error> {
        self.settle(s)?;
        let input = self.feed_slot(feed);
        let out = self.take(1);
        let c_ptr: *mut Cache = self.cache_of(s)? as *mut Cache;
        let state = self
            .slot_for(unsafe { &*c_ptr }, Store::Full)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        let how = Self::draw_of(s, position);
        // Safety: the cache's capacity.
        let (len, cap) = unsafe {
            let c = &*c_ptr;
            (c.len, c.kv[0].capacity)
        };
        if len + 1 > cap {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::ContextFull.to_string(),
            ));
        }
        let end = out + 1;
        let tokens_b = self.tokens.clone();
        let mut body = |b: &mut Metal<'_>, e: &mut Enc| -> Result<(), Error> {
            // Safety: the registered Box's cache.
            let cc = unsafe { &mut *c_ptr };
            let f = b.forward();
            Metal::compact_now(&f, e, cc);
            let segs = [Seg {
                rows: 1,
                cache: cc,
                store: Store::Full,
                slot: state,
                slots: &[],
                parents: None,
                draw: how,
                gpu: None,
                gpu_tree: None,
            }];
            f.body(e, &segs, &tokens_b, Metal::slot(input));
            f.draw(e, &segs, forward::Head::All, &tokens_b, Metal::slot(out));
            Ok(())
        };
        self.submit(Kind::Step, end, &mut body)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        let cc = unsafe { &mut *c_ptr };
        Metal::hold(cc, 1, Store::Full, state);
        cc.commit(&mut self.pool, 1);
        cc.start = 0;
        cc.rows = 1;
        Ok(out)
    }

    /// (upstream backend.zig:373 readFn)
    fn read(&mut self, handle: u64) -> Result<u32, tensorfold_lanes::Error> {
        self.wait(handle).map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        let at = Metal::slot(handle);
        Ok(u32::from_le_bytes(
            self.tokens.bytes()[at..at + 4].try_into().unwrap(),
        ))
    }

    /// Every stream's window (pending token, then drafts) in one
    /// forward, each row drawn at its own position (upstream
    /// backend.zig:380 verifyFn).
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), tensorfold_lanes::Error> {
        type Plan<'w> = (usize, i32, Option<&'w [i32]>, Draw, *mut Cache);
        let mut segs: Vec<Seg> = Vec::with_capacity(windows.len());
        let mut fills: Vec<Fill> = Vec::with_capacity(windows.len());
        let mut plans: Vec<Plan<'_>> = Vec::with_capacity(windows.len());
        if windows.len() > MAX_ROWS {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::WindowTooWide.to_string(),
            ));
        }
        let mut total = 0usize;
        for w in windows.iter() {
            self.settle(w.stream)?;
            let rows = w.rows();
            // Safety: the cache's capacity and shape.
            let (capacity, len) = {
                let c = self.cache_of(w.stream)?;
                (c.kv[0].capacity, c.len)
            };
            if rows > MAX_LANES || len + rows > capacity {
                return Err(tensorfold_lanes::Error::Backend(
                    crate::error::Error::WindowTooWide.to_string(),
                ));
            }
            if w.parents.is_none() {
                for (r, &p) in w.positions.iter().enumerate() {
                    if p != w.positions[0] + r as u64 {
                        return Err(tensorfold_lanes::Error::Backend(
                            crate::error::Error::PositionsNotAChain.to_string(),
                        ));
                    }
                }
            } else if windows.len() > 1 {
                return Err(tensorfold_lanes::Error::Backend(
                    crate::error::Error::SharedTreesNotBuilt.to_string(),
                ));
            } else if unsafe { (*w.stream).sampling.is_some() } {
                return Err(tensorfold_lanes::Error::Backend(
                    crate::error::Error::SampledTreesNotBuilt.to_string(),
                ));
            }
            // the host's rows go to fresh ring slots and the verify
            // copies them in: a draft still in flight writes this window
            let stage = self.take(1 + w.tokens.len() as u64);
            let staged_at = Metal::slot(stage);
            self.tokens.bytes_mut()[staged_at..staged_at + 4]
                .copy_from_slice(&w.pending.to_le_bytes());
            for (r, &t) in w.tokens.iter().enumerate() {
                let at = Metal::slot(stage + 1 + r as u64);
                self.tokens.bytes_mut()[at..at + 4].copy_from_slice(&t.to_le_bytes());
            }
            fills.push(Fill {
                stage,
                held: w.held as usize,
                n: w.tokens.len(),
            });
            // Safety: the registered Box's cache.
            let c_ptr: *mut Cache = self.cache_of(w.stream)? as *mut Cache;
            let c = unsafe { &mut *c_ptr };
            let slot = self
                .slot_for(c, Store::Lag)
                .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
            let draw = Self::draw_of(w.stream, w.positions[0]);
            c.start = total;
            c.rows = rows;
            plans.push((rows, slot, w.parents, draw, c_ptr));
            total += rows;
        }
        // the segments: the caches' fields settled above
        for (rows, slot, parents, draw, c_ptr) in plans {
            // Safety: the registered Box's cache, its fields settled.
            let c = unsafe { &mut *c_ptr };
            segs.push(Seg {
                rows,
                cache: c,
                store: Store::Lag,
                slot,
                slots: &[],
                parents,
                draw,
                gpu: None,
                gpu_tree: None,
            });
        }
        if total > self.scratch.rows {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::WindowTooWide.to_string(),
            ));
        }
        let mut replayed = 0usize;
        for g in &segs {
            replayed += g.cache.replay;
        }
        if total + replayed > 2 * self.scratch.rows {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::WindowTooWide.to_string(),
            ));
        }
        let first = self.take(total as u64);
        let mut seg_ptrs: Vec<*mut Cache> = segs.iter().map(|g| g.cache as *const Cache as *mut Cache).collect();
        let n_windows = windows.len();
        // Safety: each pointer a distinct stream's cache, untouched by
        // the forward's other arguments (the engine never verifies a
        // stream twice in one round) — the shared &Cache in the Seg and
        // the mutable walk here read the same rows.
        fn seg_raw(g: &Seg) -> *mut Cache {
            g.cache as *const Cache as *mut Cache
        }
        let tokens_b = self.tokens.clone();
        let ids_b = self.scratch.ids.clone();
        let mut body = |b: &mut Metal<'_>, e: &mut Enc| -> Result<(), Error> {
            let f = b.forward();
            for (g, x) in segs.iter().zip(fills.iter()) {
                // Safety: the registered Box's cache, untouched by the
                // forward's other arguments.
                let cc = unsafe { &mut *seg_raw(g) };
                let win = cc.windows[cc.wcur as usize].clone();
                f.copy_ids(e, &tokens_b, Metal::slot(x.stage), &win, 0, 1);
                if x.n > 0 {
                    f.copy_ids(e, &tokens_b, Metal::slot(x.stage + 1), &win, (1 + x.held) * 4, x.n);
                }
            }
            for g in segs.iter() {
                // Safety: the registered Box's cache.
                let cc = unsafe { &mut *seg_raw(g) };
                Metal::compact_now(&f, e, cc);
            }
            if n_windows == 1 {
                // Safety: the registered Box's cache.
                let cc = unsafe { &mut *seg_ptrs[0] };
                let win = cc.windows[cc.wcur as usize].clone();
                f.body(e, &segs, &win, 0);
            } else {
                for g in segs.iter() {
                    // Safety: the registered Box's cache.
                    let cc = unsafe { &mut *seg_raw(g) };
                    let win = cc.windows[cc.wcur as usize].clone();
                    f.copy_ids(e, &win, 0, &ids_b, g.cache.start * 4, g.rows);
                }
                f.body(e, &segs, &ids_b, 0);
            }
            f.draw(e, &segs, forward::Head::All, &tokens_b, Metal::slot(first));
            Ok(())
        };
        self.submit(Kind::Verify, first + total as u64, &mut body)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        self.wait(first + total as u64 - 1)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        for (i, w) in windows.iter().enumerate() {
            // Safety: the registered Box's cache.
            let c = unsafe { &mut *seg_ptrs[i] };
            let o = &mut out[i];
            for (r, t) in o.sampled.iter_mut().enumerate() {
                let at = Metal::slot(first + (c.start + r) as u64);
                *t = u32::from_le_bytes(self.tokens.bytes()[at..at + 4].try_into().unwrap());
            }
            let win = c.windows[c.wcur as usize].clone();
            let win = win.bytes();
            for (r, t) in o.drafts.iter_mut().enumerate() {
                *t = u32::from_le_bytes(win[(1 + r) * 4..(2 + r) * 4].try_into().unwrap());
            }
            Metal::hold(c, w.rows(), Store::Lag, segs[i].slot);
            c.wcur = 1 - c.wcur;
        }
        Ok(())
    }

    /// Keep each stream's accepted rows: a prefix, or a tree's path
    /// (its cache rows move with the next command buffer) (upstream
    /// backend.zig:446 keepFn).
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), tensorfold_lanes::Error> {
        for (w, path) in windows.iter().zip(paths.iter()) {
            let c_ptr: *mut Cache = self.cache_of(w.stream)? as *mut Cache;
            // Safety: the registered Box's cache.
            let c = unsafe { &mut *c_ptr };
            if c.pending.is_none() || path.is_empty() || path[0] != 0 {
                return Err(tensorfold_lanes::Error::Backend(
                    crate::error::Error::NothingToKeep.to_string(),
                ));
            }
            let mut prefix = true;
            for (i, &r) in path.iter().enumerate() {
                prefix = prefix && r == i as u32;
            }
            if !prefix {
                let mut compact = crate::state::Compaction {
                    len: c.len,
                    n: path.len(),
                    path: [0; crate::state::REPLAY_ROWS],
                };
                compact.path[..path.len()].copy_from_slice(path);
                c.compact = Some(compact);
            }
            // Safety: the map borrow ended at the raw pointer.
            let c2: *mut Cache = self.caches.get_mut(&(w.stream as usize)).expect("held").as_mut() as *mut Cache;
            unsafe { &mut *c2 }.commit(&mut self.pool, path.len());
            let c3 = unsafe { &mut *c_ptr };
            for (i, &r) in path.iter().enumerate() {
                c3.replay_map[i] = r as u8;
            }
        }
        Ok(())
    }

    /// Absorb each stream's kept rows into its head cache, then hold
    /// `depth` drafts in its next window (upstream backend.zig:473
    /// draftFn).
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
        if self.head.is_none() {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::NoDraftHead.to_string(),
            ));
        }
        struct Draft {
            c: *mut Cache,
            /// kept rows of the stream's last window (0: the prompt's last row)
            kept: usize,
            depth: usize,
            how: Draw,
            /// the ring slot of the first token, after the prompt's last row
            token: u64,
            /// the kept rows (a tree's path: not a prefix)
            path: Vec<u32>,
            /// a tree of drafts to hold
            lanes: Option<*const tensorfold_lanes::shape::Shape>,
            /// keep each chained level's best tokens
            ranks: bool,
        }
        if requests.len() > MAX_ROWS {
            return Err(tensorfold_lanes::Error::Backend(
                crate::error::Error::WindowTooWide.to_string(),
            ));
        }
        let mut jobs: Vec<Draft> = Vec::with_capacity(requests.len());
        for r in requests {
            // Safety: the registered Box's cache.
            let c_ptr: *mut Cache = self.cache_of(r.stream)? as *mut Cache;
            let lanes_ok = r.lanes.is_none();
            if lanes_ok && r.depth as usize + 1 > MAX_WINDOW {
                return Err(tensorfold_lanes::Error::Backend(
                    crate::error::Error::WindowTooWide.to_string(),
                ));
            }
            if let Some(l) = r.lanes {
                if l.parents.len() + 1 > MAX_LANES || unsafe { (*r.stream).sampling.is_some() } {
                    return Err(tensorfold_lanes::Error::Backend(
                        crate::error::Error::WindowTooWide.to_string(),
                    ));
                }
            }
            jobs.push(Draft {
                c: c_ptr,
                kept: 0,
                depth: r.depth as usize,
                how: Self::draw_of(r.stream, r.position),
                token: 0,
                path: Vec::new(),
                lanes: r.lanes.map(|l| l as *const _),
                ranks: r.ranks || self.ranks_always,
            });
            if let Some(rows) = r.rows {
                let j = jobs.last_mut().expect("just pushed");
                j.kept = rows.len();
                j.path = rows.to_vec();
                let c = unsafe { &mut *c_ptr };
                c.follow.bytes_mut()[..rows.len() * 4]
                    .copy_from_slice(crate::forward::bytes_of(&r.follow[..rows.len()]));
            } else {
                let first = r.first.ok_or(tensorfold_lanes::Error::Backend(
                    crate::error::Error::NoFirstToken.to_string(),
                ))?;
                let j = jobs.last_mut().expect("just pushed");
                j.token = self.feed_slot(first);
            }
        }
        let end = self.next;
        let mut body = |b: &mut Metal<'_>, e: &mut Enc| -> Result<(), Error> {
            let d = b.model().config.hidden * 2;
            for j in &jobs {
                // Safety: the registered Box's cache.
                let c = unsafe { &mut *j.c };
                let window = c.windows[c.wcur as usize].clone();
                {
                    let f = b.forward();
                    Metal::compact_now(&f, e, c);
                }
                // a tree's kept rows, gathered into path order
                let mut prefix = true;
                for (i, &r) in j.path.iter().enumerate() {
                    prefix = prefix && r == i as u32;
                }
                let mut hidden = b.scratch.x.clone();
                let mut start = c.start;
                if !prefix {
                    {
                        let f = b.forward();
                        crate::tree::gather(&f, e, &b.scratch.x, c.start, &j.path, &b.scratch.kept);
                    }
                    hidden = b.scratch.kept.clone();
                    start = 0;
                }
                let follow_b = c.follow.clone();
                let head = b.head.as_mut().expect("the draft head checked above");
                if j.kept > 1 {
                    let kept_rows = j.kept - 1;
                    head.absorb(e, c, kept_rows, &hidden, start * d, &follow_b, 0);
                }
                let last = start + if j.kept > 0 { j.kept } else { c.rows } - 1;
                let tok: Buffer = if j.kept > 0 {
                    c.follow.clone()
                } else {
                    b.tokens.clone()
                };
                let tok_off = if j.kept > 0 {
                    (j.kept - 1) * 4
                } else {
                    Metal::slot(j.token)
                };
                if let Some(l) = j.lanes {
                    // Safety: the Shape the caller keeps until the next draft.
                    let shape = unsafe { &*l };
                    head_tree::draft(head, e, c, shape, &hidden, last * d, &tok, tok_off, &window, 4);
                } else {
                    head.topk = j.ranks;
                    head.chain(
                        e,
                        c,
                        j.depth,
                        &hidden,
                        last * d,
                        &tok,
                        tok_off,
                        j.how,
                        &window,
                        4,
                    );
                }
            }
            Ok(())
        };
        self.submit(Kind::Draft, end, &mut body)
            .map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))
    }

    /// The head's best 4 tokens and probabilities at each level of the
    /// stream's held drafts (after they land) (upstream backend.zig:537
    /// alternativesFn).
    fn alternatives(&mut self, s: *mut Stream<'_>, out: &mut [tensorfold_lanes::backend::Alternative]) -> Result<usize, tensorfold_lanes::Error> {
        self.drain().map_err(|e| tensorfold_lanes::Error::Backend(e.to_string()))?;
        let c = self.cache_of(s)?;
        let n = c.levels.min(out.len());
        let ids = c.topk.bytes();
        for (a, &l) in out.iter_mut().zip(c.trunk.iter()).take(n) {
            for r in 0..4 {
                let at = (l as usize) * 16 + r * 4;
                a.tokens[r] = u32::from_le_bytes(ids[at..at + 4].try_into().unwrap());
                let pat = crate::state::MAX_LEVELS * 16 + (l as usize) * 16 + r * 4;
                a.probs[r] = f32::from_le_bytes(ids[pat..pat + 4].try_into().unwrap()) as f64;
            }
        }
        Ok(n)
    }

    /// (upstream backend.zig:551 releaseFn)
    fn release(&mut self, s: *mut Stream<'_>) {
        let _ = self.drain();
        self.caches.remove(&(s as usize));
    }
}
