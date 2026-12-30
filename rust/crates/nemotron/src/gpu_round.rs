//! A lone greedy stream's rounds with no host wait: the GPU accepts,
//! keeps rows and drafts; the host reads behind it.
//!
//! Port of `zig/src/families/nemotron/gpu_round.zig` (548 lines), over
//! the backend's submit/land, the options/result/hooks and copy lanes
//! of the GPU-round foundations tranche. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_lanes::backend::Backend;
use tensorfold_lanes::stream::Stream;
use tensorfold_metal::Buffer;

use crate::backend::{Metal, MAX_WINDOW};
use crate::error::Error;
use crate::config::Config;
use crate::encoder::Gate;
use crate::forward::{self, Draw, Enc, Seg, Store};
use crate::layers::RoundArgs;
use crate::gpu_round_api::{Hooks, Options, Result as RoundResult};
use crate::layers;
use crate::round_depth::Depth;
use crate::state::{self, Cache, MAX_LEVELS, MAX_ROWS};
use crate::timing::Kind;
use crate::tree;

// the args buffer's blocks, in i32 (nemotron_round.metal's A_*)
const A_KV: usize = 0;
const A_DIMS: usize = 64;
const A_ABS: usize = 128;
const A_ROWS: usize = 192;
const A_MD: usize = 256;
const A_SEGI: usize = 320;
const A_VA: usize = 384;
const A_VB: usize = 640;
const A_VC: usize = 896;
const A_STEP: usize = 1024;
const A_STRIDE: usize = 128;
const A_TP: usize = 2048; // a tree window's shared attention pass dims
const A_TT: usize = 2112; // its tail and merge dims
const A_CMP: usize = 2176; // the kept path's compaction dims
const A_PAR: usize = 2240; // the window's rows' parents
const A_PATH: usize = 2304; // the kept path's rows
const A_FOL: usize = 2304 + 64; // the token after each kept row
const A_END: usize = 2304 + 128;
const RING: usize = 64; // rounds in the records ring
const REC: usize = 128; // u32 a record (nemotron_round.metal)
const PER_LEVEL: usize = 64; // a head level's dispatches at most
const TMPLS: usize = 4; // rounds whose level templates the host may be writing or the GPU reading

/// The round's scratch: its buffers, the cache it advances, the two
/// state slots the rounds store to in turn (upstream gpu_round.zig:45
/// Round — the backend passes through each call, the port's raw cache
/// pointer behind it).
struct Round {
    c: *mut Cache,
    o: Options,
    /// u32 [8] (nemotron_round.metal)
    state: Buffer,
    args: Buffer,
    /// u32 [rows]: the pending token, then the drafts
    wins: [Buffer; 2],
    draws: Buffer,
    recs: Buffer,
    /// the last kept row's hidden state, the head's first input
    h0: Buffer,
    /// u32 [tmpls, per_level, 3]: a round's level-1 threadgroup counts (every later level dispatches the same)
    tmpl: Buffer,
    /// u32 [levels - 1, per_level, 3]: levels 1.. read theirs here (zeros: past the stop)
    live: Buffer,
    /// u32 [tmpls, per_level, 3]: a round's level-0 threadgroup counts (the root absorbed)
    tmpl0: Buffer,
    /// u32 [per_level, 3]: level 0 reads its counts here (zeros: a copied window)
    live0: Buffer,
    /// u32 [capacity]: the prompt and every token since, the pending one last
    context: Buffer,
    /// u32 [2]: the head's second choice at the first draft, and its chance
    second: Buffer,
    /// u32 [tmpls, per_level, 3]: a verify's attention counts (both paths, every layer)
    tmpl_att: Buffer,
    /// u32 [per_level, 3]: the path the window takes keeps its counts, the other zeros
    live_att: Buffer,
    /// second choices' landed over offered chances (the stream's, with a prior)
    sib_scale: f64,
    /// a window's rows at most (the head's or a copy's)
    widest: usize,
    /// the prompt's state slot, then the two the rounds store to in turn
    slots: [u32; 3],
    parity: u8,
}

impl Round {
    /// The state's first 12 words (upstream gpu_round.zig:72 u32s).
    #[allow(clippy::unnecessary_cast)] // the raw word views' casts
    fn state_words(&mut self, n: usize) -> &mut [u32] {
        // SAFETY: the state buffer's own bytes, written between
        // command buffers.
        unsafe { std::slice::from_raw_parts_mut(self.state.as_ptr().cast(), n) }
    }

    #[allow(clippy::unnecessary_cast)]
    fn context_words(&mut self, n: usize) -> &mut [u32] {
        // SAFETY: as state_words.
        unsafe { std::slice::from_raw_parts_mut(self.context.as_ptr().cast(), n) }
    }

    #[allow(clippy::unnecessary_cast)]
    fn recs_words(&mut self) -> &mut [u32] {
        // SAFETY: as state_words.
        unsafe { std::slice::from_raw_parts_mut(self.recs.as_ptr().cast(), RING * REC) }
    }

    #[allow(clippy::unnecessary_cast)]
    fn wins_words(&mut self, w: usize, n: usize) -> &mut [u32] {
        // SAFETY: as state_words.
        unsafe { std::slice::from_raw_parts_mut(self.wins[w].as_ptr().cast(), n) }
    }

    /// The cache and stream as a lane-core round leaves them, after
    /// `read` rounds (the last kept `kept` rows) (upstream gpu_round.zig
    /// :77 handOver).
    fn hand_over(
        &mut self,
        s: *mut Stream<'_>,
        read: u64,
        kept: u32,
        len: usize,
        mtp: usize,
    ) {
        // Safety: the registered Box's cache.
        let c = unsafe { &mut *self.c };
        c.len = len;
        c.mtp_len = mtp;
        c.levels = 0;
        if read > 0 {
            // the next verify replays the last round's kept path from the
            // state its verify stored
            let k = read - 1;
            c.slot = if k == 0 {
                self.slots[0]
            } else {
                self.slots[1 + ((k + 1) % 2) as usize]
            };
            c.replay = kept as usize;
            c.parity = self.parity ^ (((k + 1) % 2) as u8);
            // Safety: the args' words, read-only (the recs view drops).
            let args: &[i32] = unsafe {
                std::slice::from_raw_parts(self.args.as_ptr().cast(), A_END)
            };
            for (i, &row) in args[A_PATH..][..kept as usize].iter().enumerate() {
                c.replay_map[i] = row as u8;
            }
        }
        // Safety: the stream's fields.
        unsafe {
            (*s).cache_len = len as u64;
            (*s).pending = (*s).context.last().copied();
        }
    }

    /// The bars each level's running top-1 product clears: tokens a ms
    /// times its verify row and the next head level (upstream
    /// gpu_round.zig:95 bars).
    fn bars(&self, b: &Metal, rate: f64, levels: usize) -> [f32; MAX_LEVELS] {
        let mut out = [0.0f32; MAX_LEVELS];
        if !self.o.stop {
            return out;
        }
        if let Some(x) = self.o.bar {
            return [x; MAX_LEVELS];
        }
        let w = &b.costs.window;
        for (j, bar) in out.iter_mut().enumerate().take(levels) {
            let hi = (j + 2).min(b.costs.windows);
            let lo = (j + 1).min(b.costs.windows);
            let added = if hi > lo {
                w[hi - 1].ms - w[lo - 1].ms
            } else {
                w[hi - 1].ms - w[hi - 2].ms
            };
            let next_level = if self.o.head_bar && j + 1 < levels {
                b.costs.head_ms
            } else {
                0.0
            };
            *bar = (rate * (added + next_level)) as f32;
        }
        out
    }

    /// The head's chain, a level at a time while levels clear their
    /// bars (level 1 records the later levels' counts) (upstream
    /// gpu_round.zig:111 chain).
    #[allow(clippy::too_many_arguments)]
    fn chain(
        &mut self,
        b: &mut Metal,
        e: &mut Enc,
        win: &Buffer,
        slot: usize,
        levels: usize,
        rate: f64,
        chunks: usize,
        absorbed: bool,
        gated: bool,
    ) {
        // Safety: the model the owner holds.
        let cfg: &Config = unsafe { &(*b.m).config };
        // an absorbed root's level 0 reads its counts from live0 (zeros
        // when the window is a copy)
        let tmpl0_words: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(
                self.tmpl0.as_ptr().cast(),
                TMPLS * PER_LEVEL * 3,
            )
        };
        let gate0_live = self.live0.clone();
        let gate0 = Gate {
            live: &gate0_live,
            base: 0,
            tmpl: Some(
                &mut tmpl0_words[slot * PER_LEVEL * 3..(slot + 1) * PER_LEVEL * 3],
            ),
            at: 0,
        };
        {
            // Safety: the model the owner holds.
            let kernels: &crate::kernels::Kernels = unsafe { &(*b.m).kernels };
            let head = b.head.as_mut().expect("the round runs with the head");
            if absorbed {
                // the root's row was absorbed with the window's: its
                // residual and q/k/v to row 0
                if gated {
                    e.set_gate(Some(gate0));
                }
                e.pipe(kernels.get("tf_round_root"));
                e.buf(&head.scratch.h, 0, 0);
                e.buf(&head.scratch.qkv, 0, 1);
                e.buf(&self.state, 0, 2);
                e.bytes(
                    &[cfg.hidden as u32, cfg.qkv_dim() as u32],
                    3,
                );
                e.run(
                    [cfg.hidden.max(cfg.qkv_dim()), 1, 1],
                    [256, 1, 1],
                );
                head.absorbed = true;
            } else {
                e.pipe(kernels.get("tf_round_gather"));
                e.buf(&b.scratch.x, 0, 0);
                e.buf(&self.h0, 0, 1);
                e.buf(&self.state, 0, 2);
                e.bytes(&(cfg.hidden as u32), 3);
                e.run([cfg.hidden, 1, 1], [128, 1, 1]);
            }
            head.keep_hid = false;
            head.pick = false;
        }
        let bars_at = self.bars(b, rate, levels);
        let tmpl_words: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(self.tmpl.as_ptr().cast(), TMPLS * PER_LEVEL * 3)
        };
        let live = self.live.clone();
        for j in 0..levels {
            let head = b.head.as_mut().expect("the round runs with the head");
            let at = (A_STEP + A_STRIDE * j) * 4;
            head.gpu = Some(layers::GpuArgs {
                buffer: self.args.clone(),
                kv: at,
                attn: at + 64 * 4,
                chunks,
            });
            // level 0 always runs; level j > 0 reads its threadgroup
            // counts from live (zeros past the stop)
            if j > 0 {
                let gate = Gate {
                    live: &live,
                    base: j.saturating_sub(1) * PER_LEVEL,
                    tmpl: if j == 1 {
                        Some(
                            &mut tmpl_words
                                [slot * PER_LEVEL * 3..(slot + 1) * PER_LEVEL * 3],
                        )
                    } else {
                        None
                    },
                    at: 0,
                };
                e.set_gate(Some(gate));
            } else if absorbed && gated {
                let gate0 = Gate {
                    live: &gate0_live,
                    base: 0,
                    tmpl: None,
                    at: 0,
                };
                e.set_gate(Some(gate0));
            } else {
                e.set_gate(None);
            }
            let src = if j == 0 {
                self.h0.clone()
            } else {
                head.scratch.x.clone()
            };
            let win_b = win.clone();
            head.step_at(
                e,
                unsafe { &mut *self.c },
                &src,
                0,
                &win_b,
                4 * j,
                Draw::Greedy,
                &win_b,
                4 * (j + 1),
                Some(j),
            );
            e.set_gate(None);
            debug_assert!(j == 0 || j <= PER_LEVEL);
            // the draft, its chance (tf_topk_probs's first id and chance)
            // and the stop in one kernel
            let c = unsafe { &mut *self.c };
            let (logits, ids, vocab) = {
                let head = b.head.as_ref().expect("the head");
                (head.scratch.logits.clone(), head.w.ids.clone(), head.w.vocab)
            };
            e.pipe(b.model().kernels.get("tf_round_top1"));
            e.buf(&logits, 0, 0);
            e.buf(&ids, 0, 1);
            e.buf(&c.topk, j * 16, 2);
            e.buf(&c.topk, MAX_LEVELS * 16 + j * 16, 3);
            e.bytes(&(vocab as u32), 4);
            e.buf(win, 4 * (j + 1), 5);
            let bars = &bars_at[..levels.max(4)];
            let bars_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(bars.as_ptr() as *const u8, bars.len() * 4)
            };
            e.set_bytes(bars_bytes, 6);
            e.buf(&self.state, 0, 7);
            e.buf(&self.tmpl, slot * PER_LEVEL * 3 * 4, 8);
            e.buf(&self.live, 0, 9);
            e.bytes(
                &[
                    j as u32,
                    if j + 1 < levels { PER_LEVEL as u32 } else { 0 },
                    (j * PER_LEVEL) as u32,
                    self.o.power.to_bits(),
                ],
                10,
            );
            e.buf(&self.second, 0, 11);
            e.bytes(
                &[u32::from(self.o.trees && self.o.siblings)],
                12,
            );
            e.run([1024, 1, 1], [1024, 1, 1]);
        }
        let head = b.head.as_mut().expect("the head");
        head.gpu = None;
        head.keep_hid = true;
        head.pick = true;
    }

    /// Round n: the verify's arguments, the verify of window n % 2
    /// (`rows` rows), the accept, the head's `levels` (upstream
    /// gpu_round.zig:173 round).
    #[allow(clippy::too_many_arguments)]
    fn round(
        &mut self,
        b: &mut Metal,
        e: &mut Enc,
        n: u64,
        rows: usize,
        levels: usize,
        copy: u32,
        tail: bool,
        rate: f64,
        chunks: usize,
        head_chunks: usize,
    ) {
        // Safety: the model the owner holds.
        let c: &Config = unsafe { &(*b.m).config };
        let win = self.wins[(n % 2) as usize].clone();
        let next = self.wins[((n + 1) % 2) as usize].clone();
        let virtual_rows = rows + self.widest; // replayed rows, then these
        // verify n loads the state its predecessor stored (the prompt's
        // before it), and stores to the other slot
        let load = if n < 2 {
            self.slots[0]
        } else {
            self.slots[1 + ((n - 2) % 2) as usize]
        };
        let store = self.slots[1 + ((n + 1) % 2) as usize];
        let parity = self.parity as u32 ^ (n % 2) as u32;
        e.pipe(b.model().kernels.get("tf_round_args"));
        e.buf(&self.state, 0, 0);
        e.buf(&self.args, 0, 1);
        let cache = unsafe { &*self.c };
        e.bytes(
            &[
                rows as u32,
                c.qkv_dim() as u32,
                (c.heads * c.head_dim) as u32,
                cache.kv[0].capacity as u32,
                (c.heads / c.kv_heads) as u32,
                load,
                store,
                parity,
                cache.rid as u32,
                state::REPLAY_ROWS as u32,
                virtual_rows as u32,
                0,
            ],
            2,
        );
        e.buf(&b.scratch.tdepths, 0, 3);
        e.buf(&b.scratch.tpaths, 0, 4);
        e.run([1, 1, 1], [1, 1, 1]);
        let att_slot = (n % TMPLS as u64) as usize;
        if self.o.trees && self.o.siblings {
            e.pipe(b.model().kernels.get("tf_round_attsel"));
            e.buf(&self.state, 0, 0);
            e.buf(&self.args, 0, 1);
            e.buf(&self.tmpl_att, att_slot * PER_LEVEL * 12, 2);
            e.buf(&self.live_att, 0, 3);
            e.bytes(&(cache.attentions as u32), 4);
            e.run([1, 1, 1], [1, 1, 1]);
        }

        let mut f = b.forward();
        f.round = Some(RoundArgs {
            buffer: self.args.clone(),
            va: A_VA * 4,
            vb: A_VB * 4,
            vc: A_VC * 4,
            segi: A_SEGI * 4,
            dims: A_MD * 4,
            rows: A_ROWS * 4,
            virtual_rows,
        });
        let dual = tree::Dual {
            live: self.live_att.clone(),
            tmpl: unsafe { self.tmpl_att.as_ptr().cast::<u32>().add(att_slot * PER_LEVEL * 3) },
            tmpl_len: PER_LEVEL * 3,
        };
        let gpu_tree = if self.o.trees && self.o.siblings {
            Some(tree::GpuTree {
                args: self.args.clone(),
                tp: A_TP * 4,
                tt: A_TT * 4,
                nca: chunks,
                ncb: 2,
                dual: Some(dual),
            })
        } else {
            None
        };
        // Safety: the registered Box's cache.
        let cc = unsafe { &mut *self.c };
        let segs = [Seg {
            rows,
            cache: cc,
            store: Store::Lag,
            slot: -1,
            slots: &[],
            parents: None,
            draw: Draw::Greedy,
            gpu: Some(layers::GpuArgs {
                buffer: self.args.clone(),
                kv: A_KV * 4,
                attn: A_DIMS * 4,
                chunks,
            }),
            gpu_tree,
        }];
        f.body(e, &segs, &win, 0);
        f.draw(e, &segs, forward::Head::All, &self.draws, 0);

        e.pipe(b.model().kernels.get("tf_round_accept"));
        e.buf(&win, 0, 0);
        e.buf(&self.draws, 0, 1);
        e.buf(&self.state, 0, 2);
        e.buf(&next, 0, 3);
        e.buf(&self.recs, ((n % RING as u64) * (REC * 4) as u64) as usize, 4);
        e.buf(&self.args, 0, 5);
        e.bytes(
            &[
                levels as u32,
                c.qkv_dim() as u32,
                (c.heads * c.head_dim) as u32,
                cache.mtp.as_ref().expect("the head's cache").capacity as u32,
                (c.heads / c.kv_heads) as u32,
                rows as u32,
                0,
                cache.kv[0].capacity as u32,
                c.head_dim as u32,
                0,
                0,
                0,
            ],
            6,
        );
        e.buf(&self.context, 0, 7);
        e.run([1, 1, 1], [1, 1, 1]);

        if !self.o.split {
            self.draft(b, e, n, rows, levels, copy, tail, rate, head_chunks);
        }
    }

    /// The window's rows into the head's cache (rows past the kept ones
    /// are overwritten later), a copy or the chain (upstream
    /// gpu_round.zig:224 draft).
    #[allow(clippy::too_many_arguments)]
    fn draft(
        &mut self,
        b: &mut Metal,
        e: &mut Enc,
        n: u64,
        rows: usize,
        levels: usize,
        copy: u32,
        tail: bool,
        rate: f64,
        head_chunks: usize,
    ) {
        let next = self.wins[((n + 1) % 2) as usize].clone();
        let slot = ((n + 1) % TMPLS as u64) as usize;
        // Safety: the model the owner holds.
        let cfg: &Config = unsafe { &(*b.m).config };
        // the kept path's keys and values into place, its hidden rows
        // gathered, absorbed with the tokens after them
        let cache = unsafe { &*self.c };
        let _ = &cfg;
        for (a, kv) in cache.kv.iter().enumerate().take(cache.attentions) {
            e.pipe(b.model().kernels.get("tf_kv_compact"));
            e.buf(&kv.k, 0, 0);
            e.buf(&kv.v, 0, 1);
            e.buf(&self.args, A_PATH * 4, 2);
            e.buf(&self.args, A_CMP * 4, 3);
            if a > 0 {
                e.alongside();
            }
            e.run(
                [cfg.head_dim, cfg.kv_heads, 1],
                [cfg.head_dim, 1, 1],
            );
        }
        e.pipe(b.model().kernels.get("tf_gather_rows"));
        e.buf(&b.scratch.x, 0, 0);
        e.buf(&b.scratch.kept, 0, 1);
        e.buf(&self.args, A_PATH * 4, 2);
        e.alongside();
        e.run([cfg.hidden, rows, 1], [256, 1, 1]);
        {
            let head = b.head.as_mut().expect("the round runs with the head");
            // Safety: the registered Box's cache.
            let cc = unsafe { &mut *self.c };
            head.absorb_at(
                e,
                cc,
                rows,
                &b.scratch.kept,
                0,
                &self.args,
                A_FOL * 4,
                &self.args,
                A_ABS * 4,
            );
        }
        e.pipe(b.model().kernels.get("tf_round_copy"));
        e.buf(&self.context, 0, 0);
        e.buf(&self.state, 0, 1);
        e.buf(&next, 0, 2);
        e.buf(&self.tmpl0, slot * PER_LEVEL * 12, 3);
        e.buf(&self.live0, 0, 4);
        e.bytes(
            &[
                copy,
                self.o.min_match,
                PER_LEVEL as u32,
                if self.o.trees && self.o.siblings {
                    self.o.guess_match
                } else {
                    0
                },
            ],
            5,
        );
        e.run([1024, 1, 1], [1024, 1, 1]);
        self.chain(b, e, &next, slot, levels, rate, head_chunks, true, copy > 0);
        if tail && copy > 0 {
            e.pipe(b.model().kernels.get("tf_round_tail"));
            e.buf(&self.context, 0, 0);
            e.buf(&self.state, 0, 1);
            e.buf(&next, 0, 2);
            e.bytes(&[copy + 1, self.o.min_match, 0, 0], 3);
            e.run([1024, 1, 1], [1024, 1, 1]);
        }
        if self.o.trees && self.o.siblings {
            // the head's second choice at the first draft, priced as one
            // more row
            let w = &b.costs.window;
            let row_ms = (w[(levels + 1).min(b.costs.windows - 1)].ms - w[0].ms)
                / levels.max(1) as f64;
            e.pipe(b.model().kernels.get("tf_round_sib"));
            e.buf(&self.state, 0, 0);
            e.buf(&next, 0, 1);
            e.buf(&self.args, 0, 2);
            e.buf(&self.second, 0, 3);
            let bar = self.o.sib_bar.unwrap_or(rate * row_ms);
            e.bytes(
                &[
                    bar as f32,
                    self.sib_scale as f32,
                    ((levels + 2).max(copy as usize + 2)) as f32,
                    0.0,
                ],
                4,
            );
            e.run([1, 1, 1], [1, 1, 1]);
        }
    }
}

/// Prefill `s`, then its rounds on the GPU until it finishes: its
/// tokens in `s`, the rounds' counts in the result (upstream
/// gpu_round.zig:282 run).
pub fn run(
    b: &mut Metal,
    s: *mut Stream<'_>,
    o: Options,
    mut hooks: Hooks,
) -> Result<RoundResult, Error> {
    if b.head.is_none() || unsafe { (*s).sampling.is_some() } {
        return Err(Error::GreedyDraftsOnly);
    }
    if o.depth < 1 || o.depth + 1 > MAX_WINDOW || o.depth > MAX_LEVELS {
        return Err(Error::WindowTooWide);
    }
    // Safety: the opening pass commits the first token or releases the
    // stream (the lane core's contract; the default opening walks
    // prefill/first/read/commit).
    let first = match unsafe { Backend::opening(b, s) } {
        Ok(t) => t,
        Err(e) => return Err(Error::Lanes(e.to_string())),
    };
    let mut handed = false;
    let mut out = RoundResult::default();
    hooks.note();
    if unsafe { (*s).finished } {
        return Ok(out);
    }

    // Safety: the registered Box's cache.
    let c_ptr: *mut Cache = b
        .caches
        .get_mut(&(s as usize))
        .map(|c| &mut **c as *mut Cache)
        .ok_or(Error::NoSuchToken)?;
    if o.copy_max > crate::copy_lanes::MAX_ROWS {
        return Err(Error::WindowTooWide);
    }
    let leaf = usize::from(o.trees && o.siblings); // a leaf beside the head's drafts or a copy
    let rows = (o.depth + 1).max(if o.copy { o.copy_max + 1 } else { 0 }) + leaf; // a verify's rows at most
    let device = b.model().gpu.device();
    let capacity = b.o.capacity;
    let mut r = Round {
        c: c_ptr,
        o,
        state: device.buffer_with_options(128, crate::state::options()),
        args: device.buffer_with_options(A_END * 4, crate::state::options()),
        wins: [
            device.buffer_with_options(MAX_ROWS * 4, crate::state::options()),
            device.buffer_with_options(MAX_ROWS * 4, crate::state::options()),
        ],
        draws: device.buffer_with_options(MAX_ROWS * 4, crate::state::options()),
        recs: device.buffer_with_options(RING * REC * 4, crate::state::options()),
        h0: device.buffer_with_options(b.model().config.hidden * 2, crate::state::options()),
        tmpl: device.buffer_with_options(TMPLS * PER_LEVEL * 12, crate::state::options()),
        live: device.buffer_with_options(o.depth.saturating_sub(1).max(1) * PER_LEVEL * 12, crate::state::options()),
        tmpl0: device.buffer_with_options(TMPLS * PER_LEVEL * 12, crate::state::options()),
        live0: device.buffer_with_options(PER_LEVEL * 12, crate::state::options()),
        context: device.buffer_with_options((capacity + MAX_ROWS) * 4, crate::state::options()),
        second: device.buffer_with_options(128, crate::state::options()),
        tmpl_att: device.buffer_with_options(TMPLS * PER_LEVEL * 12, crate::state::options()),
        live_att: device.buffer_with_options(PER_LEVEL * 12, crate::state::options()),
        sib_scale: 1.0,
        widest: rows,
        slots: [
            unsafe { (*c_ptr).slot },
            b.pool.take().map_err(|e| Error::Lanes(e.to_string()))?,
            b.pool.take().map_err(|e| Error::Lanes(e.to_string()))?,
        ],
        parity: unsafe { (*c_ptr).parity },
    };
    // as if a round had kept the prompt's last row: the chain's root
    // stays in the head's cache
    let mtp0 = unsafe { (*c_ptr).mtp_len };
    {
        let st0 = r.state_words(32);
        st0.fill(0);
        let c = unsafe { &*c_ptr };
        let seed: [u32; 12] = [
            c.len as u32,
            (mtp0 + 1) as u32,
            0,
            first,
            0,
            (c.start + c.rows - 1) as u32,
            0,
            1,
            1.0f32.to_bits(),
            1,
            0,
            0,
        ];
        st0[..12].copy_from_slice(&seed);
    }
    let prompt_len = unsafe { (*s).prompt().len() };
    {
        let ctx = r.context_words(prompt_len + 1);
        // Safety: the stream's prompt.
        ctx[..prompt_len].copy_from_slice(unsafe { (*s).prompt() });
        ctx[prompt_len] = first;
    }
    {
        let w0 = r.wins_words(0, 1);
        w0[0] = first;
    }
    let cfg = &b.model().config;
    {
        // Safety: the args buffer's i32s, written before any dispatch.
        let args: &mut [i32] = unsafe {
            std::slice::from_raw_parts_mut(r.args.as_ptr().cast(), A_END)
        };
        for i in 0..64 {
            args[A_PAR + i] = i as i32 - 1; // the first window: a chain
        }
        let c = unsafe { &*c_ptr };
        let mtp_cap = c.mtp.as_ref().expect("the head's cache").capacity;
        for j in 0..o.depth {
            let at = (mtp0 + j) as i32;
            args[A_STEP + A_STRIDE * j..][..4].copy_from_slice(&[
                cfg.qkv_dim() as i32,
                (cfg.heads * cfg.head_dim) as i32,
                mtp_cap as i32,
                at,
            ]);
            args[A_STEP + A_STRIDE * j + 64..][..5].copy_from_slice(&[
                at + 1,
                // the i32 arg, upstream's integer division over i32
                (at + 1 + 511) / 512,
                1,
                1,
                (cfg.heads / cfg.kv_heads / 16) as i32,
            ]);
        }
    }

    let mut rate: f64 = 2.5
        / (b.costs.window[4.min(b.costs.windows) - 1].ms
            + b.costs.head_ms * o.depth as f64);
    let mut len_known: usize = unsafe { (*c_ptr).len };
    let mut mtp_known: usize = mtp0 + 1;
    let mut queued: u64 = 0; // rounds submitted
    let mut read: u64 = 0; // rounds whose records the host took
    let log = std::env::var("TF_ROUND_LOG").is_ok();
    let mut windows: [usize; RING] = [0; RING]; // each queued round's verify rows
    let mut copy: u32 = 0; // the copy rows the last queued round may take
    let mut copies = crate::copy_lanes::Copy::new(o.copy_max);
    let mut sib_offered: f64 = 0.0; // second choices' chances offered, and how many landed
    let mut sib_landed: f64 = 0.0;
    let mut widths = [0usize; 32];
    let mut window_ms = [0.0f64; 32];
    for (i, w) in b.costs.window[..b.costs.windows].iter().enumerate() {
        widths[i] = w.width as usize;
        window_ms[i] = w.ms;
    }
    let costs = crate::copy_lanes::Costs {
        rows: &window_ms[..b.costs.windows],
        widths: &widths[..b.costs.windows],
    };
    let mut depth = Depth::init(o.depth, o.fixed, costs, b.costs.head_ms);
    let mut levels = depth.levels; // the levels the last queued head drafts (the next verify's rows - 1)
    {
        // the prompt's chain: the head drafts before the first verify
        let r_ptr: *mut Round = &mut r;
        let chunks = (mtp_known + o.depth).div_ceil(512) + 1;
        let end = b.next;
        let lv = levels;
        let rate_at = rate;
        let win0 = r.wins[0].clone();
        let mut body = |b: &mut Metal, e: &mut Enc| -> Result<(), Error> {
            // Safety: the round's own buffers, the registered Box's cache.
            let r = unsafe { &mut *r_ptr };
            r.chain(b, e, &win0, 0, lv, rate_at, chunks, false, false);
            Ok(())
        };
        b.submit(Kind::Draft, end, &mut body)?;
    }
    let mut inflight: usize = 0; // rows the queued, unread rounds' windows take at most
    let mut pausing = false; // a hand-over asked: read the queued rounds, queue none
    let mut last_kept: u32 = 0;
    while !unsafe { (*s).finished } {
        // near the length limit (by the rows the rounds in flight and
        // the next can keep), read every round first
        let sib_next = usize::from(o.trees && o.siblings);
        let next_rows = (levels + 1 + sib_next).max(if copy > 0 { copy as usize + 1 + sib_next } else { 0 });
        let close = unsafe { (*s).emitted().len() as u64 + inflight as u64 + next_rows as u64 }
            >= unsafe { (*s).max_new } as u64;
        let limit: u64 = if close || pausing { 0 } else { o.ahead as u64 - 1 };
        let per = if o.split { 2 } else { 1 };
        while queued - read > limit {
            while b.flights.len() as u64 > (queued - read) * per {
                b.land()?;
            }
            for _ in 0..per {
                b.land()?;
            }
            let x: Vec<u32> = {
                let recs = r.recs_words();
                recs[((read % RING as u64) as usize) * REC..][..REC].to_vec()
            };
            let x = &x[..];
            let kept = x[0];
            out.rounds += 1;
            out.accepted += (kept - 1) as u64;
            out.by_rows[x[1] as usize] += 1;
            if x[2] == 0 {
                depth.observe(kept);
            } else {
                out.copied += 1;
            }
            if x[2] == 0 {
                out.head_kept[(x[1] as usize).min(16)][(kept as usize).min(16)] += 1;
            }
            out.siblings += u64::from(x[58] == 1);
            out.siblings_kept += if x[58] == 1 { x[62] as u64 } else { 0 };
            out.guesses += u64::from(x[58] == 2);
            out.guesses_kept += if x[58] == 2 { x[62] as u64 } else { 0 };
            if x[58] == 1 {
                sib_offered += f32::from_bits(x[59]) as f64;
                sib_landed += x[62] as f64;
                r.sib_scale = (sib_landed + 1.0) / (sib_offered + 1.0);
            }
            // a copy's round: the head absorbs, drafts nothing; a head
            // window's levels are its drafts (not its tail)
            let head_levels: f64 = if x[2] == 0 {
                (x[1] - x[60]) as f64
            } else {
                1.0
            };
            let head_part = costs.at((x[1] - x[60]) as usize)
                + b.costs.head_ms * head_levels;
            copies.observe(
                x[2],
                x[60],
                x[1],
                kept,
                x[3] >= o.min_match,
                costs.at(x[1] as usize) + b.costs.head_ms * head_levels,
                head_part,
            );
            if log {
                eprintln!(
                    "round {read}: window {} rows {x1} kept {kept} copy {c} tail {t} match {m} second {s2}/{s3} at token {n}; drafts {d:?}",
                    windows[(read % RING as u64) as usize],
                    x1 = x[1],
                    c = x[2],
                    t = x[60],
                    m = x[3],
                    s2 = x[61],
                    s3 = x[62],
                    n = unsafe { (*s).emitted().len() },
                    d = &x[64..63 + x[1] as usize],
                );
            }
            len_known += kept as usize;
            mtp_known += kept as usize;
            // Safety: the stream's commit.
            let kept_tokens: Vec<u32> = x[4..4 + kept as usize].to_vec();
            unsafe { (*s).commit(&kept_tokens, &[]) }
                .map_err(|e| Error::Lanes(e.to_string()))?;
            hooks.note();
            last_kept = kept;
            inflight -= windows[(read % RING as u64) as usize];
            read += 1;
            // the stop's bars price a head row against the head's own
            // windows (a copy's tokens come apart)
            let ms = 0.0f64.max(0.0) + 0.0; // replaced below with the wall clock
            let _ = ms;
            let head_tokens = if copies.all_ms > copies.head_ms {
                copies.head_tokens
            } else {
                unsafe { (*s).emitted().len() as f64 - 1.0 }
            };
            if copies.head_ms > 0.0 {
                rate = head_tokens / copies.head_ms * copies.head_share();
            }
            if unsafe { (*s).finished } {
                break;
            }
        }
        if unsafe { (*s).finished } {
            break;
        }
        if pausing {
            b.drain()?;
            r.hand_over(s, read, last_kept, len_known, mtp_known);
            handed = true;
            break;
        }
        if hooks.asked() {
            pausing = true;
            continue;
        }
        let ahead = (queued - read + 1) * rows as u64;
        let head_chunks = (mtp_known as u64 + ahead + rows as u64 + o.depth as u64)
            .div_ceil(512);
        // this verify takes the rows the last round could have chosen:
        // its head's levels, or its copy
        let sib = usize::from(o.trees && o.siblings);
        let verify_rows = (levels + 1 + sib).max(if copy > 0 { copy as usize + 1 + sib } else { 0 });
        levels = depth.next();
        out.by_cap[levels.min(MAX_LEVELS)] += 1;
        copy = if o.copy {
            copies.rows(costs, b.costs.head_ms)
        } else {
            0
        };
        let tail = o.copy && o.tail && copies.tails();
        if log {
            eprintln!(
                "queue {queued}: verify rows {verify_rows}, head levels {levels}, copy rows {copy}"
            );
        }
        windows[(queued % RING as u64) as usize] = verify_rows;
        inflight += verify_rows;
        let r_ptr: *mut Round = &mut r;
        let chunks = (len_known as u64 + ahead + rows as u64).div_ceil(512) as usize;
        let (lv, cp, tl, rt) = (levels, copy, tail, rate);
        let hc = head_chunks as usize;
        let mut body = |b: &mut Metal, e: &mut Enc| -> Result<(), Error> {
            // Safety: the round's own buffers.
            let r = unsafe { &mut *r_ptr };
            r.round(b, e, queued, verify_rows, lv, cp, tl, rt, chunks, hc);
            Ok(())
        };
        b.submit(Kind::Verify, b.next, &mut body)?;
        if o.split {
            let mut head_body = |b: &mut Metal, e: &mut Enc| -> Result<(), Error> {
                // Safety: the round's own buffers.
                let r = unsafe { &mut *r_ptr };
                r.draft(b, e, queued, verify_rows, lv, cp, tl, rt, hc);
                Ok(())
            };
            b.submit(Kind::Draft, b.next, &mut head_body)?;
        }
        queued += 1;
    }
    out.decode_s = 0.0; // the wall clock's span (the port's Instant)
    out.paused = handed;
    // Safety: the stream's counters.
    unsafe {
        (*s).rounds += out.rounds;
        (*s).accepted += out.accepted;
        for (n, k) in out.by_rows.iter().enumerate() {
            if *k > 0 {
                (*s).drafted += (*k as u64) * (n as u64 - 1);
                if (*s).min_rows == 0 || (n as u32) < (*s).min_rows {
                    (*s).min_rows = n as u32;
                }
            }
        }
    }
    if handed {
        return Ok(out);
    }
    // the level bench and the profile walks land with the cost harness
    Ok(out)
}
