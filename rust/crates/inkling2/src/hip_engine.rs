//! Inkling 2 Mini's per-stream state and prompt snapshots on one HIP rank: loop_engine.zig's Model without the forward.
//!
//! Port of `zig/src/families/inkling2/hip_engine.zig` (389 lines). The HIP
//! runtime is a small host trait ([`Runtime`]) whose recording test fake
//! supplies the same call log and optional backed host bytes as upstream's
//! `Fake`.

use crate::config::{self, Config, Text};
use crate::hip_attention as attention;
use crate::hip_snapshot as snapshot;
use crate::plan::Plan;
use crate::r#loop as loop_mod;
use crate::r#loop::CacheLayout;

pub const PROMPT_ROWS: usize = 2048;
pub const WINDOW_ROWS: usize = 16;
/// A shared forward's rows at most: several streams' windows in one pass (loop_round.zig).
pub const ROUND_ROWS: usize = 128;
pub const MAX_SLOTS: usize = 16;

/// conv.hip's RewindSite (ops.cu's on CUDA): a site's state address, its rows' byte offsets in hist and backup.
/// (hip_engine.zig:17 RewindSite).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewindSite {
    pub state: u64,
    pub hist: i64,
    pub backup: i64,
    pub c: i32,
    pub pad: i32,
}

/// The forward's buffers every stream shares, one device address each (loop_engine.zig's Scratch).
/// (hip_engine.zig:22 Scratch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub ids: u64,
    pub pos: u64,
    pub seg_of: u64,
    pub segs: u64,
    pub tiles: u64,
    pub blocks: [u64; config::MAX_BLOCKS],
    pub partial_a: u64,
    pub partial_b: u64,
    pub prelude: u64,
    pub bank0: u64,
    pub bank1: u64,
    pub raw: u64, // three FP32 AR/gate rows per token
    pub zeta: u64, // a gate's bottleneck values per token, between its down and up halves
    pub messages: u64, // four FP32 message rows per token
    pub normalized: u64, // three BF16 rows per token
    pub t: u64,
    pub q_raw: u64,
    pub rel_raw: u64,
    pub sink: u64,
    pub gate: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub k_conv: u64,
    pub v_conv: u64,
    pub k_dynamic: u64,
    pub v_dynamic: u64,
    pub q_prepared: u64,
    pub rel_prepared: u64,
    pub rel_table: u64,
    pub part_o: u64,
    pub part_ml: u64,
    pub attn_heads: u64,
    pub attn_out: u64,
    pub route_scores: u64,
    pub route_pick: u64,
    pub route_weights: u64,
    pub moe_out: u64,
    pub moe_act: u64, // each route's activations, [rows * topk][expert_inter] bf16
    pub moe_down: u64, // each route's down rows, [rows * topk][hidden] bf16
    pub hidden: u64,
    pub logits: u64,
}

impl Scratch {
    /// Every buffer field's byte size in field order, `blocks` expanded in order (48 values).
    fn sizes_vec(s: &Scratch) -> Vec<u64> {
        vec![
            s.ids, s.pos, s.seg_of, s.segs, s.tiles, s.blocks[0], s.blocks[1], s.blocks[2],
            s.blocks[3], s.blocks[4], s.blocks[5], s.blocks[6], s.blocks[7], s.partial_a,
            s.partial_b, s.prelude, s.bank0, s.bank1, s.raw, s.zeta, s.messages, s.normalized,
            s.t, s.q_raw, s.rel_raw, s.sink, s.gate, s.k_raw, s.v_raw, s.k_conv, s.v_conv,
            s.k_dynamic, s.v_dynamic, s.q_prepared, s.rel_prepared, s.rel_table, s.part_o,
            s.part_ml, s.attn_heads, s.attn_out, s.route_scores, s.route_pick, s.route_weights,
            s.moe_out, s.moe_act, s.moe_down, s.hidden, s.logits,
        ]
    }

    fn set_pointers(&mut self, p: &[u64; 48]) {
        let mut i = 0usize;
        macro_rules! put {
            ($($f:expr),* $(,)?) => {
                $(
                    *$f = p[i];
                    i += 1;
                )*
            };
        }
        put!(
            &mut self.ids,
            &mut self.pos,
            &mut self.seg_of,
            &mut self.segs,
            &mut self.tiles,
            &mut self.blocks[0],
            &mut self.blocks[1],
            &mut self.blocks[2],
            &mut self.blocks[3],
            &mut self.blocks[4],
            &mut self.blocks[5],
            &mut self.blocks[6],
            &mut self.blocks[7],
            &mut self.partial_a,
            &mut self.partial_b,
            &mut self.prelude,
            &mut self.bank0,
            &mut self.bank1,
            &mut self.raw,
            &mut self.zeta,
            &mut self.messages,
            &mut self.normalized,
            &mut self.t,
            &mut self.q_raw,
            &mut self.rel_raw,
            &mut self.sink,
            &mut self.gate,
            &mut self.k_raw,
            &mut self.v_raw,
            &mut self.k_conv,
            &mut self.v_conv,
            &mut self.k_dynamic,
            &mut self.v_dynamic,
            &mut self.q_prepared,
            &mut self.rel_prepared,
            &mut self.rel_table,
            &mut self.part_o,
            &mut self.part_ml,
            &mut self.attn_heads,
            &mut self.attn_out,
            &mut self.route_scores,
            &mut self.route_pick,
            &mut self.route_weights,
            &mut self.moe_out,
            &mut self.moe_act,
            &mut self.moe_down,
            &mut self.hidden,
            &mut self.logits,
        );
    }
}

/// Each scratch buffer's bytes at `context`, sized as on CUDA with hip_attention.zig's partials.
///
/// Upstream: `hip_engine.zig:65  pub fn scratchSizes`.
pub fn scratch_sizes(c: &Text, context: usize) -> Scratch {
    let rows = PROMPT_ROWS as u64;
    let h = u64::from(c.hidden);
    let q = u64::from(c.global.q) * u64::from(c.global.dim);
    let kv = u64::from(c.local.kv) * u64::from(c.local.dim);
    let rank = c.loop_.map_or(0, |lp| u64::from(lp.gate_rank));
    let local = attention::Layer::sliding(c.window, PROMPT_ROWS.min(context) as u32);
    let global = attention::Layer::global(context as u32);
    let part_slots = (rows * u64::from(c.local.q) * u64::from(attention::slots_for(local, context)))
        .max(rows * u64::from(c.global.q) * u64::from(attention::slots_for(global, context)));
    let seg = std::mem::size_of::<attention::Seg>() as u64;
    let tile = std::mem::size_of::<attention::Tile>() as u64;
    let block = rows * h * 2;
    Scratch {
        ids: rows * 4,
        pos: rows * 4,
        seg_of: rows * 4,
        segs: MAX_SLOTS as u64 * seg,
        tiles: MAX_SLOTS as u64 * 2 * 128 * tile,
        blocks: [block; config::MAX_BLOCKS],
        partial_a: rows * h * 2,
        partial_b: rows * h * 2,
        prelude: rows * h * 2,
        bank0: rows * h * 2,
        bank1: rows * h * 2,
        raw: 3 * rows * h * 4,
        zeta: rows * rank * 2,
        messages: 4 * rows * h * 4,
        normalized: 3 * rows * h * 2,
        t: rows * h * 4,
        q_raw: rows * q * 2,
        rel_raw: rows * u64::from(c.global.q) * u64::from(c.d_rel) * 2,
        sink: rows * u64::from(c.global.q) * 2,
        gate: rows * q * 2,
        k_raw: rows * kv * 2,
        v_raw: rows * kv * 2,
        k_conv: rows * kv * 2,
        v_conv: rows * kv * 2,
        k_dynamic: rows * u64::from(c.global.kv) * u64::from(config::CONV_TAPS) * 4,
        v_dynamic: rows * u64::from(c.global.kv) * u64::from(config::CONV_TAPS) * 4,
        q_prepared: rows * q * 2,
        rel_prepared: rows * u64::from(c.global.q) * u64::from(c.d_rel) * 2,
        rel_table: attention::table_bytes(PROMPT_ROWS, c.global.q) as u64,
        part_o: part_slots * u64::from(attention::HEAD_DIM) * 4,
        part_ml: part_slots * 8,
        attn_heads: rows * q * 2,
        attn_out: rows * h * 2,
        route_scores: rows * u64::from(c.experts) * 4,
        route_pick: rows * u64::from(c.experts) * 4,
        route_weights: rows * u64::from(c.experts) * 4,
        moe_out: rows * h * 2,
        moe_act: rows * u64::from(c.topk) * u64::from(c.expert_inter) * 2,
        moe_down: rows * u64::from(c.topk) * h * 2,
        hidden: rows * h * 2,
        logits: ROUND_ROWS as u64 * u64::from(c.unpadded_vocab) * 4,
    }
}

/// The device bytes the scratch takes: each buffer at least 256 bytes, as `Model.alloc` asks.
///
/// Upstream: `hip_engine.zig:121  pub fn scratchBytes`.
pub fn scratch_bytes(c: &Text, context: usize) -> u64 {
    Scratch::sizes_vec(&scratch_sizes(c, context))
        .into_iter()
        .map(|x| x.max(256))
        .sum()
}

/// A device buffer: its address and requested length (bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Buffer {
    pub ptr: u64,
    pub len: usize,
}

/// A stream's state: every visit's K/V rows and conv states, its rewind sites, window backup and history, last logits.
/// (hip_engine.zig:132 Slot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub cache: Buffer,
    pub sites: Buffer,
    pub backup: Buffer,
    pub hist: Buffer,
    pub last: Buffer,
}

/// A slot's sizes: cache layout, four rewind sites a visit, window backup and history, last prompt row's FP32 logits.
///
/// Upstream: `hip_engine.zig:136  pub fn slotAllocs`.
pub fn slot_allocs(layout: &CacheLayout, c: &Text, visits: usize) -> [usize; 5] {
    let kv = c.local.kv as usize * c.local.dim as usize;
    [
        layout.bytes as usize,
        visits * 4 * std::mem::size_of::<RewindSite>(),
        (layout.bytes - layout.at(0).conv_offset) as usize,
        visits * (2 * kv + 2 * c.hidden as usize) * WINDOW_ROWS * 4,
        c.unpadded_vocab as usize * 4,
    ]
}

/// The checkpoint fields this state needs: its config and visit plan.
pub struct Weights {
    pub c: Config,
    pub p: Plan,
}

/// The device bytes each served stream holds: its slot's five allocations.
///
/// Upstream: `hip_engine.zig:147  pub fn streamBytes`.
pub fn stream_bytes(m: &Model<impl Runtime>) -> u64 {
    slot_allocs(&m.layout, &m.w.c.text, m.w.p.n_visits as usize)
        .iter()
        .map(|&x| x as u64)
        .sum()
}

/// The engine's refusals (hip_engine.zig's error set plus loop's admission errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2ContextOutOfRange,
    Inkling2LoopRequired,
    UnsupportedLoopGateRank,
    UnsupportedInkling2KvWidths,
    Inkling2TooManyStreams,
    StateOfAnotherModel,
    BadLoopSnapshot,
    NotAtMark,
    HipFailed,
    BadLoopCache,
    UnsupportedQuant,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2ContextOutOfRange => "Inkling2ContextOutOfRange",
            Error::Inkling2LoopRequired => "Inkling2LoopRequired",
            Error::UnsupportedLoopGateRank => "UnsupportedLoopGateRank",
            Error::UnsupportedInkling2KvWidths => "UnsupportedInkling2KvWidths",
            Error::Inkling2TooManyStreams => "Inkling2TooManyStreams",
            Error::StateOfAnotherModel => "StateOfAnotherModel",
            Error::BadLoopSnapshot => "BadLoopSnapshot",
            Error::NotAtMark => "NotAtMark",
            Error::HipFailed => "HipFailed",
            Error::BadLoopCache => "BadLoopCache",
            Error::UnsupportedQuant => "UnsupportedQuant",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<loop_mod::Error> for Error {
    fn from(e: loop_mod::Error) -> Error {
        match e {
            loop_mod::Error::Inkling2LoopRequired => Error::Inkling2LoopRequired,
            loop_mod::Error::UnsupportedLoopGateRank => Error::UnsupportedLoopGateRank,
            loop_mod::Error::BadLoopCache => Error::BadLoopCache,
            loop_mod::Error::Overflow => Error::Overflow,
            loop_mod::Error::UnsupportedQuant => Error::UnsupportedQuant,
            loop_mod::Error::Inkling2LoopOneRankOnly
            | loop_mod::Error::Inkling2LoopTextOnly
            | loop_mod::Error::BadLoopSnapshot => Error::BadLoopSnapshot,
        }
    }
}

/// What this state refuses before any allocation: an unlooped config, other gates or KV widths, a context out of range.
///
/// Upstream: `hip_engine.zig:150  pub fn admit`.
pub fn admit(c: &Config, context: usize) -> Result<(), Error> {
    loop_mod::validate_load(c, 1, false)?;
    // loop.CacheLayout sizes every visit's k and v conv states by the sliding layers' key/value width
    if c.text.global.kv * c.text.global.dim != c.text.local.kv * c.text.local.dim {
        return Err(Error::UnsupportedInkling2KvWidths);
    }
    if context == 0 || context > c.text.max_context as usize {
        return Err(Error::Inkling2ContextOutOfRange);
    }
    Ok(())
}

/// The serve log's line for a refusal this file names, null for any other error.
///
/// Upstream: `hip_engine.zig:157  pub fn explain`.
pub fn explain(e: Error) -> Option<&'static str> {
    match e {
        Error::Inkling2ContextOutOfRange => Some("inkling2_loop: --context must be at least 1 and at most config.json's text_config.model_max_length; serve with a --context in that range"),
        Error::Inkling2LoopRequired => Some("inkling2_loop: the HIP engine serves looped checkpoints only (text_config.loop_config); this config has no loop"),
        Error::UnsupportedLoopGateRank => Some("inkling2_loop: the loop's gates have rank 64 (loop_config.gate_rank); this config names another"),
        Error::UnsupportedInkling2KvWidths => Some("inkling2_loop: every visit's k and v convolutions take the sliding layers' key/value width; this config's global layers have another"),
        Error::Inkling2TooManyStreams => Some("inkling2_loop: the HIP engine holds at most 16 streams; lower --parallel"),
        Error::StateOfAnotherModel => Some("inkling2_loop: a saved prompt state belongs to another model and was not restored"),
        Error::BadLoopSnapshot => Some("inkling2_loop: a saved prompt state does not fit this stream's context or size and was not restored"),
        Error::NotAtMark => Some("inkling2_loop: a prompt state is saved only at a position from 1 to the stream's context"),
        _ => None,
    }
}

/// The host HIP runtime calls this state makes (a production wrapper over
/// HIP; the tests' recording fake without a device).
pub trait Runtime {
    /// Allocates `n` bytes; returns their device address as a [`Buffer`].
    fn alloc(&self, n: usize) -> Result<Buffer, Error>;
    fn free(&self, buf: Buffer);
    /// Copies host `src` to device `dst`.
    fn upload(&self, dst: u64, src: &[u8]) -> Result<(), Error>;
    /// Copies `n` device bytes from `src` to `dst` on `stream`.
    fn copy(&self, dst: u64, src: u64, n: usize, stream: u64) -> Result<(), Error>;
    /// Fills `n` bytes at `dst` with `value` on `stream`.
    fn fill(&self, dst: u64, value: u8, n: usize, stream: u64) -> Result<(), Error>;
    /// Waits for `stream`.
    fn synchronize(&self, stream: u64) -> Result<(), Error>;
}

impl Runtime for &dyn Runtime {
    fn alloc(&self, n: usize) -> Result<Buffer, Error> {
        (**self).alloc(n)
    }
    fn free(&self, buf: Buffer) {
        (**self).free(buf)
    }
    fn upload(&self, dst: u64, src: &[u8]) -> Result<(), Error> {
        (**self).upload(dst, src)
    }
    fn copy(&self, dst: u64, src: u64, n: usize, stream: u64) -> Result<(), Error> {
        (**self).copy(dst, src, n, stream)
    }
    fn fill(&self, dst: u64, value: u8, n: usize, stream: u64) -> Result<(), Error> {
        (**self).fill(dst, value, n, stream)
    }
    fn synchronize(&self, stream: u64) -> Result<(), Error> {
        (**self).synchronize(stream)
    }
}

/// One saved stream state (hip_engine.zig:305 Saved).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Saved {
    pub at: u32,
    pub visits: u32,
    pub passes: u32,
    pub hidden: u32,
    pub buf: Buffer,
}

/// The HIP-engine state of up to 16 streams (hip_engine.zig:177 Model).
pub struct Model<'a, R: Runtime> {
    r: &'a R,
    w: &'a Weights,
    pub context: usize,
    pub layout: CacheLayout,
    pub slots: [Slot; MAX_SLOTS],
    pub n_slots: usize,
    pub slot: usize, // the slot snapshots and resets use; forwards share the scratch
    pub s: Scratch,
    buffers: Vec<Buffer>,
}

impl<'a, R: Runtime> Model<'a, R> {
    /// Refuses what `admit` refuses, then allocates the scratch and the first stream's slot.
    ///
    /// Upstream: `hip_engine.zig:183  pub fn init`.
    pub fn init(
        r: &'a R,
        stream: u64,
        w: &'a Weights,
        context: usize,
    ) -> Result<Model<'a, R>, Error> {
        admit(&w.c, context)?;
        let layout = CacheLayout::init(&w.c.text, &w.p, context as u32)?;
        let mut m = Model {
            r,
            w,
            context,
            layout,
            slots: [Slot::default(); MAX_SLOTS],
            n_slots: 0,
            slot: 0,
            s: Scratch::default(),
            buffers: Vec::new(),
        };
        let sizes = Scratch::sizes_vec(&scratch_sizes(&w.c.text, context));
        let mut ptrs = [0u64; 48];
        for (i, size) in sizes.into_iter().enumerate() {
            match m.alloc(size) {
                Ok(addr) => ptrs[i] = addr,
                Err(e) => {
                    m.deinit();
                    return Err(e);
                }
            }
        }
        m.s.set_pointers(&ptrs);
        if let Err(e) = m.add_slots(stream, 1) {
            m.deinit();
            return Err(e);
        }
        Ok(m)
    }

    pub fn deinit(&mut self) {
        for b in self.buffers.drain(..) {
            self.r.free(b);
        }
        for slot in &self.slots[..self.n_slots] {
            free_slot(self.r, slot);
        }
        self.n_slots = 0;
    }

    fn alloc(&mut self, bytes: u64) -> Result<u64, Error> {
        let b = self.r.alloc(bytes.max(256) as usize)?;
        let ptr = b.ptr;
        self.buffers.push(b);
        Ok(ptr)
    }

    fn new_slot(&self) -> Result<Slot, Error> {
        let sizes = slot_allocs(&self.layout, &self.w.c.text, self.w.p.n_visits as usize);
        let cache = self.r.alloc(sizes[0])?;
        let sites = match self.r.alloc(sizes[1]) {
            Ok(b) => b,
            Err(e) => {
                self.r.free(cache);
                return Err(e);
            }
        };
        let backup = match self.r.alloc(sizes[2]) {
            Ok(b) => b,
            Err(e) => {
                self.r.free(cache);
                self.r.free(sites);
                return Err(e);
            }
        };
        let hist = match self.r.alloc(sizes[3]) {
            Ok(b) => b,
            Err(e) => {
                self.r.free(cache);
                self.r.free(sites);
                self.r.free(backup);
                return Err(e);
            }
        };
        let last = match self.r.alloc(sizes[4]) {
            Ok(b) => b,
            Err(e) => {
                self.r.free(cache);
                self.r.free(sites);
                self.r.free(backup);
                self.r.free(hist);
                return Err(e);
            }
        };
        Ok(Slot {
            cache,
            sites,
            backup,
            hist,
            last,
        })
    }

    /// Allocates slots until `n` exist, each with its own rewind sites and zeroed conv states.
    ///
    /// Upstream: `hip_engine.zig:241  pub fn addSlots`.
    pub fn add_slots(&mut self, stream: u64, mut n: usize) -> Result<(), Error> {
        if n > MAX_SLOTS {
            return Err(Error::Inkling2TooManyStreams);
        }
        let keep = self.slot;
        while self.n_slots < n {
            let slot = match self.new_slot() {
                Ok(s) => s,
                Err(e) => {
                    self.slot = keep;
                    return Err(e);
                }
            };
            let idx = self.n_slots;
            self.slots[idx] = slot;
            self.slot = idx;
            let mut sites = [RewindSite::default(); config::MAX_VISITS * 4];
            let table = self.site_table(&mut sites);
            let bytes: Vec<u8> = table
                .iter()
                .flat_map(|s| {
                    let mut v = Vec::with_capacity(32);
                    v.extend_from_slice(&s.state.to_le_bytes());
                    v.extend_from_slice(&s.hist.to_le_bytes());
                    v.extend_from_slice(&s.backup.to_le_bytes());
                    v.extend_from_slice(&s.c.to_le_bytes());
                    v.extend_from_slice(&s.pad.to_le_bytes());
                    v
                })
                .collect();
            if let Err(e) = self.r.upload(self.slots[idx].sites.ptr, &bytes) {
                free_slot(self.r, &self.slots[idx]);
                self.slot = keep;
                return Err(e);
            }
            if let Err(e) = self.reset(stream) {
                free_slot(self.r, &self.slots[idx]);
                self.slot = keep;
                return Err(e);
            }
            if let Err(e) = self.r.synchronize(stream) {
                free_slot(self.r, &self.slots[idx]);
                self.slot = keep;
                return Err(e);
            }
            self.n_slots += 1;
        }
        self.slot = keep;
        let _ = &mut n;
        Ok(())
    }

    /// The current slot's rewind sites, four a visit: k, v, the attention residual's and the MLP's conv states.
    fn site_table<'s>(&self, out: &'s mut [RewindSite]) -> &'s [RewindSite] {
        let c = &self.w.c.text;
        let kv = c.local.kv as usize * c.local.dim as usize;
        let conv0 = self.slot_base() + self.layout.at(0).conv_offset;
        let hist0 = self.slots[self.slot].hist.ptr;
        let widths = self.widths();
        let n_visits = self.w.p.n_visits as usize;
        for v in 0..n_visits {
            for site in 0..4usize {
                let state = self.conv_of(v as u32, site);
                let hist = self.hist_of(v as u32, site);
                out[v * 4 + site] = RewindSite {
                    state,
                    hist: (hist - hist0) as i64,
                    backup: (state - conv0) as i64,
                    c: (if site < 2 { kv } else { c.hidden as usize }) as i32,
                    pad: 0,
                };
            }
        }
        let _ = widths;
        &out[..n_visits * 4]
    }

    pub fn slot_base(&self) -> u64 {
        self.slots[self.slot].cache.ptr
    }

    /// A visit's K and V rings in the current slot, as hip_attention's launches take them.
    ///
    /// Upstream: `hip_engine.zig:280  pub fn cacheOf`.
    pub fn cache_of(&self, visit: u32) -> attention::Cache {
        let slot = self.layout.at(visit);
        let base = self.slot_base() + slot.kv_offset;
        attention::Cache {
            k: base,
            v: base + slot.kv_bytes / 2,
        }
    }

    fn widths(&self) -> [usize; 4] {
        let c = &self.w.c.text;
        let kv = c.local.kv as usize * c.local.dim as usize;
        [kv, kv, c.hidden as usize, c.hidden as usize]
    }

    /// A visit's conv state `site` in the current slot: three FP32 rows of its width.
    ///
    /// Upstream: `hip_engine.zig:291  pub fn convOf`.
    pub fn conv_of(&self, visit: u32, site: usize) -> u64 {
        let w = self.widths();
        let mut at = self.slot_base() + self.layout.at(visit).conv_offset;
        for &width in w.iter().take(site) {
            at += 3 * width as u64 * 4;
        }
        at
    }

    /// A visit's history rows of conv `site` in the current slot: a window's FP32 inputs of its width.
    ///
    /// Upstream: `hip_engine.zig:299  pub fn histOf`.
    pub fn hist_of(&self, visit: u32, site: usize) -> u64 {
        let w = self.widths();
        let mut at = self.slots[self.slot].hist.ptr
            + visit as u64 * WINDOW_ROWS as u64 * (w[0] + w[1] + w[2] + w[3]) as u64 * 4;
        for &width in w.iter().take(site) {
            at += WINDOW_ROWS as u64 * width as u64 * 4;
        }
        at
    }

    fn copy(&self, stream: u64, dst: u64, src: u64, n: usize) -> Result<(), Error> {
        self.r.copy(dst, src, n, stream)
    }

    /// Zeroes the current slot's conv states; its K/V rows are read only at positions a forward wrote.
    ///
    /// Upstream: `hip_engine.zig:308  pub fn reset`.
    pub fn reset(&self, stream: u64) -> Result<(), Error> {
        let conv = self.layout.at(0).conv_offset;
        self.r.fill(
            self.slot_base() + conv,
            0,
            (self.layout.bytes - conv) as usize,
            stream,
        )
    }

    /// Compact bytes for all kept K/V rows and every conv state of all visits (hip_snapshot.zig).
    ///
    /// Upstream: `hip_engine.zig:315  pub fn snapshotBytes`.
    pub fn snapshot_bytes(&self, at: usize) -> u64 {
        snapshot::bytes(&self.w.c.text, &self.w.p, &self.layout, at as u64)
    }

    fn copy_state(
        &self,
        stream: u64,
        saved: &Saved,
        out: bool,
    ) -> Result<(), Error> {
        let slot_base = self.slot_base();
        let saved_base = saved.buf.ptr;
        snapshot::walk(
            &self.w.c.text,
            &self.w.p,
            &self.layout,
            u64::from(saved.at),
            &mut |p| -> Result<(), Error> {
                let dev = slot_base + p.slot;
                let buf = saved_base + p.saved;
                if out {
                    self.copy(stream, buf, dev, p.len as usize)
                } else {
                    self.copy(stream, dev, buf, p.len as usize)
                }
            },
        )
        .map(|_| ())
    }

    /// The current slot's state at `at` into a new device buffer, queued on `s`.
    ///
    /// Upstream: `hip_engine.zig:335  pub fn save`.
    pub fn save(&self, stream: u64, at: u32) -> Result<Box<Saved>, Error> {
        if at == 0 || at as usize > self.context {
            return Err(Error::NotAtMark);
        }
        let lp = self.w.c.text.loop_.ok_or(Error::Inkling2LoopRequired)?;
        let len = self.snapshot_bytes(at as usize).max(256) as usize;
        let buf = self.r.alloc(len)?;
        let saved = Box::new(Saved {
            at,
            visits: self.w.p.n_visits,
            passes: lp.passes,
            hidden: self.w.c.text.hidden,
            buf,
        });
        if let Err(e) = self.copy_state(stream, &saved, true) {
            let _ = self.r.synchronize(stream);
            self.r.free(saved.buf);
            return Err(e);
        }
        Ok(saved)
    }

    /// `saved` into the current slot, queued on `s`; any capacity that holds its position takes it.
    ///
    /// Upstream: `hip_engine.zig:344  pub fn restore`.
    pub fn restore(&self, stream: u64, saved: &Saved) -> Result<(), Error> {
        let lp = self.w.c.text.loop_.ok_or(Error::Inkling2LoopRequired)?;
        if saved.visits != self.w.p.n_visits
            || saved.passes != lp.passes
            || saved.hidden != self.w.c.text.hidden
        {
            return Err(Error::StateOfAnotherModel);
        }
        if saved.at == 0
            || saved.at as usize > self.context
            || saved.buf.len < self.snapshot_bytes(saved.at as usize) as usize
        {
            return Err(Error::BadLoopSnapshot);
        }
        self.copy_state(stream, saved, false)
    }

    /// Waits for `s`, then frees the snapshot.
    ///
    /// Upstream: `hip_engine.zig:353  pub fn drop`.
    pub fn drop_saved(&self, stream: u64, saved: Saved) {
        let _ = self.r.synchronize(stream);
        self.r.free(saved.buf);
    }
}

fn free_slot<R: Runtime>(r: &R, slot: &Slot) {
    for b in [slot.last, slot.hist, slot.backup, slot.sites, slot.cache] {
        r.free(b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use crate::plan::{self, Precision};
    use std::cell::RefCell;

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    const REAL: &[u8] = include_bytes!("../tests/fixtures/config.json");
    const STREAM_HANDLE: u64 = 0x5000;

    #[derive(Clone, Debug, PartialEq)]
    enum Call {
        Alloc(usize),
        Free(u64),
        Upload { dst: u64, n: usize },
        Copy { dst: u64, src: u64, n: usize, stream: u64 },
        Fill { dst: u64, value: u8, n: usize, stream: u64 },
        Sync(u64),
    }

    #[derive(Default)]
    struct FakeState {
        calls: Vec<Call>,
        backed: bool,
        next: u64,
        live: std::collections::HashMap<u64, Vec<u8>>,
        fail_alloc: Option<usize>,
        n_allocs: usize,
        fail_copy: Option<usize>,
        n_copies: usize,
    }

    struct Fake {
        state: RefCell<FakeState>,
    }

    impl Fake {
        fn new(backed: bool) -> Fake {
            Fake {
                state: RefCell::new(FakeState {
                    backed,
                    next: 1u64 << 40,
                    ..FakeState::default()
                }),
            }
        }

        fn calls(&self) -> Vec<Call> {
            self.state.borrow().calls.clone()
        }

        fn count<F: Fn(&Call) -> bool>(&self, f: F) -> usize {
            self.state.borrow().calls.iter().filter(|c| f(c)).count()
        }

        fn bytes(&self, addr: u64, n: usize) -> Vec<u8> {
            let st = self.state.borrow();
            for (base, mem) in &st.live {
                if addr >= *base && addr + n as u64 <= base + mem.len() as u64 {
                    let at = (addr - base) as usize;
                    return mem[at..at + n].to_vec();
                }
            }
            panic!("no backed allocation at {addr:#x} for {n}");
        }

        fn bytes_mut<R>(&self, addr: u64, n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
            let mut st = self.state.borrow_mut();
            for (base, mem) in &mut st.live {
                if addr >= *base && addr + n as u64 <= base + mem.len() as u64 {
                    let at = (addr - base) as usize;
                    return f(&mut mem[at..at + n]);
                }
            }
            panic!("no backed allocation at {addr:#x} for {n}");
        }
    }

    impl Runtime for Fake {
        fn alloc(&self, n: usize) -> Result<Buffer, Error> {
            let mut st = self.state.borrow_mut();
            let idx = st.n_allocs;
            st.n_allocs += 1;
            if st.fail_alloc == Some(idx) {
                return Err(Error::HipFailed);
            }
            st.calls.push(Call::Alloc(n));
            let ptr = st.next;
            st.next += (n as u64).div_ceil(1 << 21) * (1 << 21);
            if st.backed {
                st.live.insert(ptr, vec![0u8; n]);
            }
            Ok(Buffer { ptr, len: n })
        }

        fn free(&self, buf: Buffer) {
            let mut st = self.state.borrow_mut();
            st.calls.push(Call::Free(buf.ptr));
            st.live.remove(&buf.ptr);
        }

        fn upload(&self, dst: u64, src: &[u8]) -> Result<(), Error> {
            let mut st = self.state.borrow_mut();
            st.calls.push(Call::Upload {
                dst,
                n: src.len(),
            });
            if st.backed {
                for (base, mem) in &mut st.live {
                    if dst >= *base && dst + src.len() as u64 <= base + mem.len() as u64 {
                        let at = (dst - *base) as usize;
                        mem[at..at + src.len()].copy_from_slice(src);
                    }
                }
            }
            Ok(())
        }

        fn copy(&self, dst: u64, src: u64, n: usize, stream: u64) -> Result<(), Error> {
            let mut st = self.state.borrow_mut();
            let idx = st.n_copies;
            st.n_copies += 1;
            if st.fail_copy == Some(idx) {
                return Err(Error::HipFailed);
            }
            st.calls.push(Call::Copy {
                dst,
                src,
                n,
                stream,
            });
            if st.backed {
                let mut tmp = Vec::new();
                for (base, mem) in &st.live {
                    if src >= *base && src + n as u64 <= base + mem.len() as u64 {
                        let at = (src - *base) as usize;
                        tmp = mem[at..at + n].to_vec();
                    }
                }
                for (base, mem) in &mut st.live {
                    if dst >= *base && dst + n as u64 <= base + mem.len() as u64 {
                        let at = (dst - *base) as usize;
                        mem[at..at + n].copy_from_slice(&tmp);
                    }
                }
            }
            Ok(())
        }

        fn fill(&self, dst: u64, value: u8, n: usize, stream: u64) -> Result<(), Error> {
            let mut st = self.state.borrow_mut();
            st.calls.push(Call::Fill {
                dst,
                value,
                n,
                stream,
            });
            if st.backed {
                for (base, mem) in &mut st.live {
                    if dst >= *base && dst + n as u64 <= base + mem.len() as u64 {
                        let at = (dst - *base) as usize;
                        mem[at..at + n].fill(value);
                    }
                }
            }
            Ok(())
        }

        fn synchronize(&self, stream: u64) -> Result<(), Error> {
            self.state.borrow_mut().calls.push(Call::Sync(stream));
            Ok(())
        }
    }

    fn shape(json: &[u8]) -> Weights {
        let mut why = Why::default();
        let c = config::parse(json, &mut why).unwrap();
        let prec = vec![Precision::Nvfp4; c.text.layers as usize];
        let p = plan::build(&c.text, &prec).unwrap();
        Weights { c, p }
    }

    fn pattern(out: &mut [u8], seed: u64) {
        let n = out.len() / 8 * 8;
        for i in 0..n / 8 {
            let mut z = seed
                .wrapping_add(((i as u64) + 1).wrapping_mul(0x9e3779b97f4a7c15));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let w = z ^ (z >> 31);
            out[i * 8..i * 8 + 8].copy_from_slice(&w.to_ne_bytes());
        }
        for (i, b) in out[n..].iter_mut().enumerate() {
            *b = (seed + i as u64) as u8;
        }
    }

    fn restored_reference(
        c: &Text,
        p: &Plan,
        from_layout: &CacheLayout,
        from: &[u8],
        to_layout: &CacheLayout,
        out: &mut [u8],
        at: u64,
    ) {
        for visit in &p.visits[..p.n_visits as usize] {
            let layer = p.at(visit.layer);
            let rb = u64::from(layer.heads.dim) * 2;
            let kv = u64::from(layer.heads.kv);
            let src = from_layout.at(visit.cache_slot);
            let dst = to_layout.at(visit.cache_slot);
            let ring_src = src.kv_bytes / (2 * kv * rb);
            let ring_dst = dst.kv_bytes / (2 * kv * rb);
            let keep: u64 = if layer.kind == plan::Kind::Global {
                at
            } else {
                at.min(u64::from(c.window - 1))
            };
            for half in 0..2u64 {
                for head in 0..kv {
                    let mut pos = at - keep;
                    while pos < at {
                        let s = (src.kv_offset
                            + half * src.kv_bytes / 2
                            + (head * ring_src + pos % ring_src) * rb) as usize;
                        let d = (dst.kv_offset
                            + half * dst.kv_bytes / 2
                            + (head * ring_dst + pos % ring_dst) * rb)
                            as usize;
                        out[d..d + rb as usize].copy_from_slice(&from[s..s + rb as usize]);
                        pos += 1;
                    }
                }
            }
        }
        let conv = from_layout.at(0).conv_offset as usize;
        let to_conv = to_layout.at(0).conv_offset as usize;
        out[to_conv..to_layout.bytes as usize]
            .copy_from_slice(&from[conv..from_layout.bytes as usize]);
    }

    #[test]
    fn rewind_site_entry_is_32_bytes_as_u4_and_ops_cu_lay_it_out() {
        // upstream hip_engine_test.zig:228
        assert_eq!(32, std::mem::size_of::<RewindSite>());
        assert_eq!(0, std::mem::offset_of!(RewindSite, state));
        assert_eq!(8, std::mem::offset_of!(RewindSite, hist));
        assert_eq!(16, std::mem::offset_of!(RewindSite, backup));
        assert_eq!(24, std::mem::offset_of!(RewindSite, c));
        assert_eq!(28, std::mem::offset_of!(RewindSite, pad));
    }

    #[test]
    fn streams_bytes_on_mini_and_tiny_inkling2_mini_at_8k_32k_128k_and_1m() {
        // upstream hip_engine_test.zig:150
        let contexts = [8192usize, 32768, 131072, 1_048_576];
        let layouts = [
            [
                775_585_792u64,
                1_580_892_160,
                4_802_117_632,
                34_866_888_704,
            ],
            [98_017_280, 223_846_400, 727_162_880, 5_424_783_360],
        ];
        let past = [
            [6_144u64, 3_833_856, 20_447_232, 800_232],
            [3_840, 368_640, 1_966_080, 800_232],
        ];
        let streams = [
            [
                800_673_256u64,
                1_605_979_624,
                4_827_205_096,
                34_891_976_168,
            ],
            [101_156_072, 226_985_192, 730_301_672, 5_427_922_152],
        ];
        for (i, json) in [MINI, TINY_MINI].into_iter().enumerate() {
            let w = shape(json);
            for (j, context) in contexts.into_iter().enumerate() {
                let fake = Fake::new(false);
                let mut m = Model::init(&fake, STREAM_HANDLE, &w, context).unwrap();
                assert_eq!(layouts[i][j], m.layout.bytes);
                assert_eq!(streams[i][j], stream_bytes(&m));
                let before = fake.calls().len();
                m.add_slots(STREAM_HANDLE, 2).unwrap();
                let sizes: Vec<usize> = fake.calls()[before..]
                    .iter()
                    .filter_map(|c| match c {
                        Call::Alloc(n) => Some(*n),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    vec![
                        layouts[i][j] as usize,
                        past[i][0] as usize,
                        past[i][1] as usize,
                        past[i][2] as usize,
                        past[i][3] as usize
                    ],
                    sizes
                );
                let sum: u64 = sizes.iter().map(|&x| x as u64).sum();
                assert_eq!(stream_bytes(&m), sum);
                assert_eq!(2, m.n_slots);
                m.deinit();
            }
        }
    }

    #[test]
    fn the_forwards_shared_scratch_is_allocated_once_at_init() {
        // upstream hip_engine_test.zig:186
        let contexts = [8192usize, 32768, 131072, 1_048_576];
        let want = [
            [
                848_778_624u64,
                848_778_624,
                925_455_744,
                2_356_761_984,
            ],
            [186_783_104, 186_783_104, 212_342_144, 450_893_184],
        ];
        for (i, json) in [MINI, TINY_MINI].into_iter().enumerate() {
            let w = shape(json);
            for (context, want_bytes) in contexts.into_iter().zip(want[i]) {
                let fake = Fake::new(false);
                let mut m = Model::init(&fake, STREAM_HANDLE, &w, context).unwrap();
                assert_eq!(want_bytes, scratch_bytes(&w.c.text, context));
                // 48 scratch buffers, then the first stream's five
                assert_eq!(48 + 5, fake.count(|c| matches!(c, Call::Alloc(_))));
                let mut sum = 0u64;
                for c in &fake.calls()[..48] {
                    if let Call::Alloc(n) = c {
                        sum += *n as u64;
                    }
                }
                assert_eq!(want_bytes, sum);
                assert_eq!(48, m.buffers.len());
                m.deinit();
            }
        }
    }

    #[test]
    fn add_slots_reset_and_drop_keep_their_counts_and_touch_only_their_slot() {
        // upstream hip_engine_test.zig:238
        let w = shape(TINY_MINI);
        let fake = Fake::new(true);
        let mut m = Model::init(&fake, STREAM_HANDLE, &w, 4096).unwrap();
        let allocs_init = fake.count(|c| matches!(c, Call::Alloc(_)));
        assert_eq!(1, m.n_slots);
        let conv0 = m.layout.at(0).conv_offset;
        let conv_bytes = (m.layout.bytes - conv0) as usize;
        let mut at = fake.calls().len();
        m.add_slots(STREAM_HANDLE, 3).unwrap();
        assert_eq!(3, m.n_slots);
        assert_eq!(allocs_init + 10, fake.count(|c| matches!(c, Call::Alloc(_))));
        for slot in &m.slots[1..3] {
            let mut seen = [false; 3];
            for c in &fake.calls()[at..] {
                match c {
                    Call::Upload { dst, n } if *dst == slot.sites.ptr => {
                        assert_eq!(30 * 4 * 32, *n);
                        seen[0] = true;
                    }
                    Call::Fill {
                        dst,
                        value,
                        n,
                        stream,
                    } if *dst == slot.cache.ptr + conv0 => {
                        assert_eq!(
                            &Call::Fill {
                                dst: *dst,
                                value: 0,
                                n: conv_bytes,
                                stream: STREAM_HANDLE
                            },
                            c
                        );
                        assert_eq!(*value, 0);
                        assert_eq!(STREAM_HANDLE, *stream);
                        seen[1] = true;
                    }
                    Call::Sync(h) => seen[2] = seen[2] || *h == STREAM_HANDLE,
                    _ => {}
                }
            }
            assert_eq!([true, true, true], seen);
        }
        assert_eq!(0, m.slot);
        at = fake.calls().len();
        m.add_slots(STREAM_HANDLE, 2).unwrap();
        assert_eq!(at, fake.calls().len());
        assert_eq!(
            Err(Error::Inkling2TooManyStreams),
            m.add_slots(STREAM_HANDLE, 17)
        );
        assert_eq!(at, fake.calls().len());
        assert_eq!(3, m.n_slots);
        assert_eq!(
            "inkling2_loop: the HIP engine holds at most 16 streams; lower --parallel",
            explain(Error::Inkling2TooManyStreams).unwrap()
        );
        // reset zeroes the current slot's conv states and nothing else
        m.slot = 2;
        let cache2_ptr = m.slots[2].cache.ptr;
        let cache_len = m.layout.bytes as usize;
        fake.bytes_mut(cache2_ptr, cache_len, |b| pattern(b, 7));
        at = fake.calls().len();
        m.reset(STREAM_HANDLE).unwrap();
        assert_eq!(1, fake.calls().len() - at);
        assert_eq!(
            Call::Fill {
                dst: cache2_ptr + conv0,
                value: 0,
                n: conv_bytes,
                stream: STREAM_HANDLE
            },
            fake.calls()[at]
        );
        let mut want = vec![0u8; cache_len];
        pattern(&mut want, 7);
        want[conv0 as usize..].fill(0);
        assert_eq!(want, fake.bytes(cache2_ptr, cache_len));
        // a snapshot is one allocation; drop waits for the stream, then frees it
        let saved = m.save(STREAM_HANDLE, 100).unwrap();
        assert_eq!(allocs_init + 11, fake.count(|c| matches!(c, Call::Alloc(_))));
        assert_eq!(m.snapshot_bytes(100) as usize, saved.buf.len);
        let frees = fake.count(|c| matches!(c, Call::Free(_)));
        at = fake.calls().len();
        let buf = saved.buf.ptr;
        m.drop_saved(STREAM_HANDLE, *saved);
        assert_eq!(
            Call::Sync(STREAM_HANDLE),
            fake.calls()[at]
        );
        assert_eq!(Call::Free(buf), fake.calls()[at + 1]);
        assert_eq!(frees + 1, fake.count(|c| matches!(c, Call::Free(_))));
        // deinit frees every buffer the model holds: scratch and three slots of five
        m.deinit();
        assert_eq!(
            fake.count(|c| matches!(c, Call::Alloc(_))),
            fake.count(|c| matches!(c, Call::Free(_)))
        );
    }

    #[test]
    fn a_slots_rewind_sites_name_its_own_conv_states_history_and_backup() {
        // upstream hip_engine_test.zig:289
        let w = shape(MINI);
        let fake = Fake::new(true);
        let mut m = Model::init(&fake, STREAM_HANDLE, &w, 64).unwrap();
        m.add_slots(STREAM_HANDLE, 2).unwrap();
        let kv: u64 = 8 * 128;
        let h: u64 = 2304;
        let widths = [kv, kv, h, h];
        for i in 0..2usize {
            let raw = fake.bytes(m.slots[i].sites.ptr, 48 * 4 * 32);
            let table: Vec<RewindSite> = raw
                .chunks_exact(32)
                .map(|c| RewindSite {
                    state: u64::from_le_bytes(c[0..8].try_into().unwrap()),
                    hist: i64::from_le_bytes(c[8..16].try_into().unwrap()),
                    backup: i64::from_le_bytes(c[16..24].try_into().unwrap()),
                    c: i32::from_le_bytes(c[24..28].try_into().unwrap()),
                    pad: i32::from_le_bytes(c[28..32].try_into().unwrap()),
                })
                .collect();
            for v in 0..48usize {
                let mut state = m.slots[i].cache.ptr + m.layout.at(v as u32).conv_offset;
                let mut hist: u64 = v as u64 * 16 * (2 * kv + 2 * h) * 4;
                for site in 0..4usize {
                    let e = table[v * 4 + site];
                    assert_eq!(state, e.state);
                    assert_eq!(hist as i64, e.hist);
                    assert_eq!(
                        (state as i64)
                            - (m.slots[i].cache.ptr + m.layout.at(0).conv_offset) as i64,
                        e.backup
                    );
                    assert_eq!(widths[site] as i32, e.c);
                    assert_eq!(0, e.pad);
                    state += 3 * widths[site] * 4;
                    hist += 16 * widths[site] * 4;
                }
            }
            let last = table[48 * 4 - 1];
            assert_eq!(
                (m.slots[i].backup.len - 3 * h as usize * 4) as i64,
                last.backup
            );
            assert_eq!(
                (m.slots[i].hist.len - 16 * h as usize * 4) as i64,
                last.hist
            );
        }
        m.deinit();
    }

    #[test]
    fn snapshot_bytes_is_the_cache_layouts_conv_bytes_plus_kept_rows() {
        // upstream hip_engine_test.zig:325
        let w = shape(MINI);
        let fake = Fake::new(false);
        let m = Model::init(&fake, STREAM_HANDLE, &w, 1_048_576).unwrap();
        assert_eq!(34_866_888_704u64, loop_mod::snapshot_bytes(&m.layout));
        assert_eq!(
            loop_mod::snapshot_bytes(&m.layout) as usize,
            m.slots[0].cache.len
        );
        for at in [1u32, 1023, 1024, 4096, 1_048_576] {
            assert_eq!(
                snapshot::bytes(&w.c.text, &w.p, &m.layout, u64::from(at)),
                m.snapshot_bytes(at as usize)
            );
            let want = 3_833_856u64
                + 40 * 2 * u64::from(at.min(1023)) * 2048
                + 8 * 2 * u64::from(at) * 2048;
            assert_eq!(want, m.snapshot_bytes(at as usize));
        }
    }

    #[test]
    fn save_and_restore_copy_the_walks_pieces_on_the_stream_split_at_the_ring_wrap() {
        // upstream hip_engine_test.zig:349
        let w = shape(TINY_MINI);
        let fake = Fake::new(false);
        let m = Model::init(&fake, STREAM_HANDLE, &w, 8192).unwrap();
        let at: u32 = 2176 + 50;
        let mut walked = Vec::new();
        snapshot::walk(&w.c.text, &w.p, &m.layout, u64::from(at), &mut |p| {
            walked.push(p);
            Ok::<(), ()>(())
        })
        .unwrap();
        let cache = m.slots[0].cache.ptr;
        let mut mark = fake.calls().len();
        let saved = m.save(STREAM_HANDLE, at).unwrap();
        assert_eq!(
            Call::Alloc(m.snapshot_bytes(at as usize) as usize),
            fake.calls()[mark]
        );
        let calls = fake.calls();
        let copies = &calls[mark + 1..];
        assert_eq!(walked.len(), copies.len());
        for (p, c) in walked.iter().zip(copies) {
            assert_eq!(
                &Call::Copy {
                    dst: saved.buf.ptr + p.saved,
                    src: cache + p.slot,
                    n: p.len as usize,
                    stream: STREAM_HANDLE
                },
                c
            );
        }
        // the first visit slides: 77 rows to the ring's end, then 50 from its start
        let copy_n = |c: &Call| match c {
            Call::Copy { n, .. } => *n,
            _ => 0,
        };
        assert_eq!(77 * 256, copy_n(&copies[0]));
        assert_eq!(50 * 256, copy_n(&copies[1]));
        if let Call::Copy { src, .. } = copies[1] {
            assert_eq!(cache, src);
        }
        // restore runs the same pieces the other way, into the current slot
        let mut m = m;
        m.add_slots(STREAM_HANDLE, 2).unwrap();
        m.slot = 1;
        mark = fake.calls().len();
        m.restore(STREAM_HANDLE, &saved).unwrap();
        let calls = fake.calls();
        let back = &calls[mark..];
        assert_eq!(walked.len(), back.len());
        for (p, c) in walked.iter().zip(back) {
            assert_eq!(
                &Call::Copy {
                    dst: m.slots[1].cache.ptr + p.slot,
                    src: saved.buf.ptr + p.saved,
                    n: p.len as usize,
                    stream: STREAM_HANDLE
                },
                c
            );
        }
        m.drop_saved(STREAM_HANDLE, *saved);
        m.deinit();
    }

    #[test]
    fn restored_state_equals_saved_one_byte_for_byte_in_its_slot_and_at_another_capacity() {
        // upstream hip_engine_test.zig:386
        let w = shape(TINY_MINI);
        let fake = Fake::new(true);
        let mut a = Model::init(&fake, STREAM_HANDLE, &w, 4096).unwrap();
        let mut b = Model::init(&fake, STREAM_HANDLE, &w, 2300).unwrap();
        let n = a.layout.bytes as usize;
        let cache_ptr = a.slots[0].cache.ptr;
        fake.bytes_mut(cache_ptr, n, |v| pattern(v, 0x1151));
        let original = fake.bytes(cache_ptr, n);
        for at in [1u32, 127, 2176 + 50, 4096] {
            let saved = a.save(STREAM_HANDLE, at).unwrap();
            fake.bytes_mut(cache_ptr, n, |v| v.fill(0xa5));
            a.restore(STREAM_HANDLE, &saved).unwrap();
            let mut want = vec![0xa5u8; n];
            restored_reference(
                &w.c.text,
                &w.p,
                &a.layout,
                &original,
                &a.layout,
                &mut want,
                u64::from(at),
            );
            assert_eq!(want, fake.bytes(cache_ptr, n));
            fake.bytes_mut(cache_ptr, n, |v| v.copy_from_slice(&original));
            if at as usize > b.context {
                assert_eq!(Err(Error::BadLoopSnapshot), b.restore(STREAM_HANDLE, &saved));
                a.drop_saved(STREAM_HANDLE, *saved);
                continue;
            }
            let b_ptr = b.slots[0].cache.ptr;
            let b_len = b.layout.bytes as usize;
            fake.bytes_mut(b_ptr, b_len, |v| pattern(v, 0x5b));
            let before = fake.bytes(b_ptr, b_len);
            let mut want_b = before.clone();
            b.restore(STREAM_HANDLE, &saved).unwrap();
            restored_reference(
                &w.c.text,
                &w.p,
                &a.layout,
                &original,
                &b.layout,
                &mut want_b,
                u64::from(at),
            );
            assert_eq!(want_b, fake.bytes(b_ptr, b_len));
            a.drop_saved(STREAM_HANDLE, *saved);
        }
        a.deinit();
        b.deinit();
    }

    #[test]
    fn snapshot_of_another_model_past_context_or_too_short_is_refused_by_name() {
        // upstream hip_engine_test.zig:427
        let mini = shape(MINI);
        let tiny = shape(TINY_MINI);
        let fake = Fake::new(false);
        let mut a = Model::init(&fake, STREAM_HANDLE, &tiny, 4096).unwrap();
        let mut b = Model::init(&fake, STREAM_HANDLE, &mini, 4096).unwrap();
        let mut saved = *a.save(STREAM_HANDLE, 300).unwrap();
        let mark = fake.calls().len();
        assert_eq!(
            Err(Error::StateOfAnotherModel),
            b.restore(STREAM_HANDLE, &saved)
        );
        assert_eq!(Err(Error::NotAtMark), a.save(STREAM_HANDLE, 0));
        assert_eq!(Err(Error::NotAtMark), a.save(STREAM_HANDLE, 4097));
        let short = saved.buf.len;
        saved.buf.len = a.snapshot_bytes(300) as usize - 1;
        assert_eq!(Err(Error::BadLoopSnapshot), a.restore(STREAM_HANDLE, &saved));
        saved.buf.len = short;
        saved.at = 4097;
        assert_eq!(Err(Error::BadLoopSnapshot), a.restore(STREAM_HANDLE, &saved));
        saved.at = 300;
        assert_eq!(mark, fake.calls().len());
        assert_eq!(
            "inkling2_loop: a saved prompt state belongs to another model and was not restored",
            explain(Error::StateOfAnotherModel).unwrap()
        );
        assert_eq!(
            "inkling2_loop: a saved prompt state does not fit this stream's context or size and was not restored",
            explain(Error::BadLoopSnapshot).unwrap()
        );
        assert_eq!(
            "inkling2_loop: a prompt state is saved only at a position from 1 to the stream's context",
            explain(Error::NotAtMark).unwrap()
        );
        a.drop_saved(STREAM_HANDLE, saved);
        a.deinit();
        b.deinit();
    }

    #[test]
    fn context_past_model_max_length_or_none_is_refused_before_any_allocation() {
        // upstream hip_engine_test.zig:461
        for json in [MINI, TINY_MINI] {
            let w = shape(json);
            assert_eq!(1_048_576, w.c.text.max_context);
            for context in [0usize, 1_048_577, 1usize << 33] {
                let fake = Fake::new(false);
                let e = match Model::init(&fake, STREAM_HANDLE, &w, context) {
                    Ok(mut m) => {
                        m.deinit();
                        None
                    }
                    Err(e) => Some(e),
                };
                assert_eq!(Some(Error::Inkling2ContextOutOfRange), e);
                assert_eq!(0, fake.calls().len());
            }
            let fake = Fake::new(false);
            let mut m = Model::init(&fake, STREAM_HANDLE, &w, 1_048_576).unwrap();
            m.deinit();
        }
        assert_eq!(
            "inkling2_loop: --context must be at least 1 and at most config.json's text_config.model_max_length; serve with a --context in that range",
            explain(Error::Inkling2ContextOutOfRange).unwrap()
        );
    }

    #[test]
    fn configs_the_state_cannot_follow_are_refused_by_name_before_any_allocation() {
        // upstream hip_engine_test.zig:482
        let mini_s = std::str::from_utf8(MINI).unwrap();
        let gate = mini_s.replace("\"gate_rank\": 64", "\"gate_rank\": 32");
        assert_ne!(gate, mini_s);
        let tiny_s = std::str::from_utf8(TINY_MINI).unwrap();
        let kv = tiny_s.replace("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4");
        assert_ne!(kv, tiny_s);
        let cases = [
            (
                shape(REAL),
                Error::Inkling2LoopRequired,
                "inkling2_loop: the HIP engine serves looped checkpoints only (text_config.loop_config); this config has no loop",
            ),
            (
                shape(gate.as_bytes()),
                Error::UnsupportedLoopGateRank,
                "inkling2_loop: the loop's gates have rank 64 (loop_config.gate_rank); this config names another",
            ),
            (
                shape(kv.as_bytes()),
                Error::UnsupportedInkling2KvWidths,
                "inkling2_loop: every visit's k and v convolutions take the sliding layers' key/value width; this config's global layers have another",
            ),
        ];
        for (w, err, says) in cases {
            let fake = Fake::new(false);
            let got = match Model::init(&fake, STREAM_HANDLE, &w, 4096) {
                Ok(mut m) => {
                    m.deinit();
                    None
                }
                Err(e) => Some(e),
            };
            assert_eq!(Some(err), got);
            assert_eq!(0, fake.calls().len());
            assert_eq!(says, explain(err).unwrap());
        }
        assert_eq!(None, explain(Error::HipFailed));
    }

    #[test]
    fn a_failed_allocation_frees_what_init_already_holds() {
        // upstream hip_engine_test.zig:514
        let w = shape(TINY_MINI);
        for fail in [0usize, 47, 48, 52] {
            let fake = Fake::new(false);
            fake.state.borrow_mut().fail_alloc = Some(fail);
            let got = Model::init(&fake, STREAM_HANDLE, &w, 4096);
            assert!(matches!(got, Err(Error::HipFailed)));
            assert_eq!(
                fake.count(|c| matches!(c, Call::Alloc(_))),
                fake.count(|c| matches!(c, Call::Free(_)))
            );
        }
    }

    #[test]
    fn a_save_whose_copy_fails_waits_for_the_stream_then_frees_its_buffer() {
        // upstream hip_engine_test.zig:529
        let w = shape(TINY_MINI);
        let fake = Fake::new(false);
        let mut m = Model::init(&fake, STREAM_HANDLE, &w, 4096).unwrap();
        assert_eq!(0, fake.count(|c| matches!(c, Call::Copy { .. })));
        fake.state.borrow_mut().fail_copy = Some(5);
        let mark = fake.calls().len();
        assert!(matches!(
            m.save(STREAM_HANDLE, 300),
            Err(Error::HipFailed)
        ));
        let calls = fake.calls();
        let tail = &calls[mark..];
        assert_eq!(1 + 5 + 2, tail.len());
        assert_eq!(
            Call::Alloc(m.snapshot_bytes(300) as usize),
            tail[0]
        );
        for c in &tail[1..6] {
            assert!(matches!(c, Call::Copy { .. }));
        }
        assert_eq!(Call::Sync(STREAM_HANDLE), tail[6]);
        if let Call::Copy { dst, .. } = tail[1] {
            assert_eq!(Call::Free(dst), tail[7]);
        }
        m.deinit();
        assert_eq!(
            fake.count(|c| matches!(c, Call::Alloc(_))),
            fake.count(|c| matches!(c, Call::Free(_)))
        );
    }
}
