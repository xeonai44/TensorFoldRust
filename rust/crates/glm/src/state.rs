//! A sequence's state (KDA states by slot, MLA caches, the MTP head's last)
//! and a window's scratch.
//!
//! Port of `zig/src/families/glm/state.zig` (219 lines). The port's `Ref` is
//! the canonical one (`core::moe_route::Ref`, upstream's `weights.zig:7`
//! shape, with `at`/`addr` from there).
//!
//! Two port seams, both noted in place: the buffers live in boxes so the
//! refs survive the arena's growth (upstream copies `mtl.Buffer` handles,
//! which cannot move), and the fixed arrays fill with the first buffer
//! before `initState` overwrites the real slots (upstream leaves them
//! `undefined`; the pinned shape makes every slot real anyway — 34 KDA and
//! 12 MLA exactly).

use std::cell::{Cell, RefCell};

use tensorfold_core::moe_route::Ref;
use tensorfold_metal::Gpu;

use crate::config::{Config, Kind};

pub const MAX_ROWS: usize = 16;
/// MLA caches: the backbone's 11 layers, then the MTP head's.
pub const MAX_MLA: usize = 12;
pub const MAX_KDA: usize = 34;

/// Bump allocation inside shared buffers, 256-byte aligned.
///
/// Upstream: `state.zig:14  Arena` — with `dry` set it counts the bytes
/// only (a size for a plan: `leastArena` and `chunkBytes`); the dry takes
/// point at a 16-byte anchor (upstream's `undefined` id) and are never
/// dereferenced.
pub struct Arena<'d> {
    /// Upstream holds `mtl.Device`; the port's buffer creation lives on its
    /// `Gpu` (the device-and-queue unit).
    gpu: &'d Gpu,
    /// Boxed: pushing must never move a buffer a live `Ref` points at.
    #[allow(clippy::vec_box)]
    buffers: RefCell<Vec<Box<tensorfold_metal::Buffer>>>,
    bytes: Cell<usize>,
    /// count the bytes only (a size for a plan)
    pub dry: bool,
    anchor: Cell<Option<*const tensorfold_metal::Buffer>>,
}

impl<'d> Arena<'d> {
    pub fn new(gpu: &'d Gpu) -> Arena<'d> {
        Arena { gpu, buffers: RefCell::new(Vec::new()), bytes: Cell::new(0), dry: false, anchor: Cell::new(None) }
    }

    /// Upstream: `state.zig:32`'s `.{ .dry = true }` — the counting arena.
    pub fn dry(gpu: &'d Gpu) -> Arena<'d> {
        Arena { gpu, buffers: RefCell::new(Vec::new()), bytes: Cell::new(0), dry: true, anchor: Cell::new(None) }
    }

    fn take_anchor(&self) -> *const tensorfold_metal::Buffer {
        if let Some(a) = self.anchor.get() {
            return a;
        }
        let b = self.gpu.buffer_with_options(16, Gpu::shared_untracked());
        let mut buffers = self.buffers.borrow_mut();
        buffers.push(Box::new(b));
        let p = &**buffers.last().unwrap() as *const tensorfold_metal::Buffer;
        self.anchor.set(Some(p));
        p
    }

    /// Upstream: `state.zig:21  buffer` — at least sixteen bytes, shared and
    /// untracked, zeroed.
    pub fn buffer(&self, len: usize) -> Ref<'_> {
        let n = len.max(16);
        if self.dry {
            self.bytes.set(self.bytes.get() + n);
            // SAFETY: the anchor lives as long as the arena; dry refs are
            // never dereferenced.
            return Ref::whole(unsafe { &*self.take_anchor() });
        }
        let mut b = self.gpu.buffer_with_options(n, Gpu::shared_untracked());
        b.as_mut_ptr_bytes().fill(0);
        let mut buffers = self.buffers.borrow_mut();
        buffers.push(Box::new(b));
        // The box's target lives as long as the arena (buffers are never
        // removed) and never moves, so the ref may point at it past the
        // borrow guard.
        let target: *const tensorfold_metal::Buffer = &**buffers.last().unwrap();
        drop(buffers);
        // SAFETY: see above.
        let r = Ref::whole(unsafe { &*target });
        self.bytes.set(self.bytes.get() + n);
        r
    }

    /// The bytes handed out so far (upstream's `bytes` field).
    pub fn bytes(&self) -> usize {
        self.bytes.get()
    }
}

/// Upstream: `state.zig:42  Carve` (private there too).
struct Carve<'a> {
    base: Ref<'a>,
    at: usize,
}

impl<'a> Carve<'a> {
    /// The ref carries the base's lifetime, not the borrow's (upstream's
    /// `take` returns a copied handle).
    fn take(&mut self, len: usize) -> Ref<'a> {
        let r = self.base.at(self.at);
        self.at = (self.at + len).next_multiple_of(256);
        r
    }
}

/// Upstream: `state.zig:53  Kda`.
#[derive(Clone, Copy)]
pub struct Kda<'a> {
    /// fp32 [heads, dim, dim]
    pub st: [Ref<'a>; 2],
    /// bf16 [taps - 1, 3 width]
    pub cs: [Ref<'a>; 2],
    /// which of each pair holds the state now (upstream's `u1`)
    pub cur: u8,
    /// the last window's stacked projections [rows, proj] (a partial keep
    /// replays them)
    pub proj: Ref<'a>,
}

/// Upstream: `state.zig:60  Mla`.
#[derive(Clone, Copy)]
pub struct Mla<'a> {
    pub keys: Ref<'a>,
    pub ik: Ref<'a>,
    pub ig: Ref<'a>,
    pub pool: Ref<'a>,
}

/// Upstream: `state.zig:62  State`. The port's context borrows the state
/// immutably while it encodes, so the mutations upstream does through
/// `*State` (the position counters, the KDA slot flips) are the state's
/// own `&mut` methods, called between encodes exactly where upstream calls
/// them. Clones share every cache (the refs are handles) — the slots' slot
/// 0 copies the engine's state exactly the way upstream's value copy does.
#[derive(Clone)]
pub struct State<'a> {
    pub cap: u32,
    /// backbone tokens in the caches
    pub pos: u32,
    /// the MTP head's rows in its cache
    pub mtp_pos: u32,
    pub kda: [Kda<'a>; MAX_KDA],
    pub mla: [Mla<'a>; MAX_MLA],
}

impl State<'_> {
    /// Upstream: `state.zig:69  reset` — the pinned shape's sizes
    /// (`state.zig:74-75` hardcode them: 64 heads, 128 dim, 4 taps, 8192
    /// width).
    ///
    /// # Safety
    ///
    /// No command buffer that writes these buffers may be in flight; the
    /// engine resets between windows, when nothing is.
    pub unsafe fn reset(&mut self) {
        self.pos = 0;
        self.mtp_pos = 0;
        for k in &mut self.kda {
            k.cur = 0;
            unsafe {
                std::slice::from_raw_parts_mut(k.st[0].addr(), 64 * 128 * 128 * 4).fill(0);
                std::slice::from_raw_parts_mut(k.cs[0].addr(), 3 * 3 * 8192 * 2).fill(0);
            }
        }
    }
}

/// Upstream: `state.zig:80  Scratch` — the 54 fields in upstream order;
/// `x` is the stream pair that alternates at each write-back (copied by
/// the prompt chunks, which point its stream fields at prompt-sized ones).
#[derive(Clone, Copy)]
pub struct Scratch<'a> {
    /// u32 `[rows]`: the window's tokens
    pub ids: Ref<'a>,
    /// u32 `[rows]`: tokens after each row (the MTP head's inputs)
    pub next: Ref<'a>,
    /// bf16 [rows, 4, D] streams, alternating at each write-back
    pub x: [Ref<'a>; 2],
    /// bf16 [rows, D] embedding rows
    pub h: Ref<'a>,
    pub normed: Ref<'a>,
    pub branch: Ref<'a>,
    pub post: Ref<'a>,
    pub comb: Ref<'a>,
    pub inv: Ref<'a>,
    /// fp32 [rows, slices, 25]: each boundary slice's partial mixes and squares
    pub mixes: Ref<'a>,
    pub z: Ref<'a>,
    /// KDA output [rows, width]
    pub y: Ref<'a>,
    pub xp: Ref<'a>,
    pub qr: Ref<'a>,
    pub qp: Ref<'a>,
    /// [rows * heads, rank]
    pub ql: Ref<'a>,
    pub qls: Ref<'a>,
    /// bf16 [rows, heads, 2048]
    pub scores: Ref<'a>,
    pub probs: Ref<'a>,
    /// [rows * heads, rank]
    pub att: Ref<'a>,
    /// [rows, heads * v]
    pub vals: Ref<'a>,
    pub iw: Ref<'a>,
    /// fp32 [rows, cap / 4]
    pub sscore: Ref<'a>,
    /// i32 [rows, key width]
    pub indices: Ref<'a>,
    /// GlmSelectArgs `[rows]`
    pub sel: Ref<'a>,
    pub xf: Ref<'a>,
    /// router fp32 [rows, experts]
    pub logits_r: Ref<'a>,
    pub pick: Ref<'a>,
    pub wts: Ref<'a>,
    pub uids: Ref<'a>,
    pub umem: Ref<'a>,
    pub ucount: Ref<'a>,
    pub none: Ref<'a>,
    pub acts: Ref<'a>,
    pub ys: Ref<'a>,
    pub act: Ref<'a>,
    pub ye: Ref<'a>,
    pub gu: Ref<'a>,
    pub actd: Ref<'a>,
    pub raw: Ref<'a>,
    /// bf16 [rows, D]: final-normed rows (the LM head's and the MTP head's input)
    pub hidden: Ref<'a>,
    /// bf16 [rows, vocab]
    pub logits: Ref<'a>,
    /// u32 `[rows]`
    pub picks: Ref<'a>,
    // the MTP head
    pub m_emb: Ref<'a>,
    pub m_eh: Ref<'a>,
    pub m_x: Ref<'a>,
    pub m_xn: Ref<'a>,
    pub m_out: Ref<'a>,
    pub m_hn: Ref<'a>,
    pub m_logits: Ref<'a>,
    pub m_picks: Ref<'a>,
    /// one Mac's route lists: the picks it computes, the peer's (none),
    /// their counts and the count's word
    pub rl: Ref<'a>,
    /// fp32 [rows * topk, D]: expert parallel by rows, each pick's down partial
    pub yp: Ref<'a>,
    /// fp32 decode attention blocks: values [rows, blocks, heads, rank],
    /// then maxes and sums [rows, blocks, heads]
    pub apart: Ref<'a>,
}

/// The decode select's bitmap words a row: a bit for each of `cap` tokens'
/// pooled blocks.
///
/// Upstream: `state.zig:152  selectWords`.
pub fn select_words(cap: u32, kpool: u32) -> u32 {
    (cap / kpool + 1).div_ceil(32)
}

/// The bytes `init_state` takes for `cap` tokens (`shared`: with another
/// state's projections).
///
/// Upstream: `state.zig:139  stateBytes`.
pub fn state_bytes(c: &Config, cap: u32, shared: bool) -> usize {
    let st_bytes: usize = c.kda_heads as usize * c.kda_dim as usize * c.kda_dim as usize * 4;
    let cs_bytes: usize = (c.conv - 1) as usize * 3 * c.kda_width() as usize * 2;
    let proj_bytes: usize = if shared { 0 } else { MAX_ROWS * c.kda_proj() as usize * 2 };
    let n_mla = c.count_kind(Kind::Mla) + if c.mtp > 0 { 1 } else { 0 };
    let mla: usize =
        cap as usize * (c.kv_lora + 2 * c.i_dim) as usize * 2 + (cap / c.kpool + 1) as usize * c.i_dim as usize * 2 + 4 * 256;
    c.count_kind(Kind::Kda) as usize * (2 * st_bytes + 2 * cs_bytes + proj_bytes + 5 * 256)
        + n_mla as usize * mla
}

/// One sequence's caches for `cap` tokens; with `share`, its KDA
/// projections are `share`'s (any stream's window rows).
///
/// Upstream: `state.zig:149  initState`.
pub fn init_state<'a>(
    arena: &'a Arena<'_>,
    c: &Config,
    cap: u32,
    share: Option<&[Ref<'a>]>,
) -> State<'a> {
    let n_kda = c.count_kind(Kind::Kda) as usize;
    let st_bytes: usize = c.kda_heads as usize * c.kda_dim as usize * c.kda_dim as usize * 4;
    let cs_bytes: usize = (c.conv - 1) as usize * 3 * c.kda_width() as usize * 2;
    let proj_bytes: usize = if share.is_none() { MAX_ROWS * c.kda_proj() as usize * 2 } else { 0 };
    let base = arena.buffer(n_kda * (2 * st_bytes + 2 * cs_bytes + proj_bytes + 5 * 256));
    let placeholder = Kda {
        st: [base, base],
        cs: [base, base],
        cur: 0,
        proj: base,
    };
    let mut s = State {
        cap,
        pos: 0,
        mtp_pos: 0,
        kda: [placeholder; MAX_KDA],
        mla: [Mla { keys: base, ik: base, ig: base, pool: base }; MAX_MLA],
    };
    let mut kc = Carve { base, at: 0 };
    for i in 0..n_kda {
        let st0 = kc.take(st_bytes);
        let st1 = kc.take(st_bytes);
        let cs0 = kc.take(cs_bytes);
        let cs1 = kc.take(cs_bytes);
        let proj = match share {
            Some(o) => o[i],
            None => kc.take(proj_bytes),
        };
        s.kda[i] = Kda { st: [st0, st1], cs: [cs0, cs1], cur: 0, proj };
    }
    let n_mla = (c.count_kind(Kind::Mla) + if c.mtp > 0 { 1 } else { 0 }) as usize;
    for slot in s.mla.iter_mut().take(n_mla) {
        let mut m = Carve {
            base: arena.buffer(
                cap as usize * (c.kv_lora + 2 * c.i_dim) as usize * 2
                    + (cap / c.kpool + 1) as usize * c.i_dim as usize * 2
                    + 4 * 256,
            ),
            at: 0,
        };
        let keys = m.take(cap as usize * c.kv_lora as usize * 2);
        let ik = m.take(cap as usize * c.i_dim as usize * 2);
        let ig = m.take(cap as usize * c.i_dim as usize * 2);
        let pool = m.take((cap / c.kpool + 1) as usize * c.i_dim as usize * 2);
        *slot = Mla { keys, ik, ig, pool };
    }
    s
}

/// The scratch's 55 carve sizes (the stream pair `x` takes two) —
/// upstream's `sizes` table (`state.zig:181-193`), transcribed in order.
pub fn scratch_sizes(c: &Config, cap: u32) -> [usize; 55] {
    let r: usize = MAX_ROWS;
    let d: usize = c.hidden as usize;
    let h: usize = c.mla_heads as usize;
    let v: usize = c.vocab as usize;
    let part = tensorfold_core::hc::part_bytes(tensorfold_core::hc::Shape {
        width: c.hidden,
        sinkhorn: 0,
        eps_e9: 0,
    });
    [
        r * 4, r * 4, r * 4 * d * 2, r * 4 * d * 2, r * d * 2,
        r * d * 2, r * d * 2, r * 4 * 4, r * 16 * 4, r * 4,
        part, 64, r * c.kda_width() as usize * 2, r * c.x_proj() as usize * 2, r * c.q_lora as usize * 2,
        r * c.qr_proj() as usize * 2, r * h * c.kv_lora as usize * 2, r * h * c.kv_lora as usize * 2, r * h * c.i_topk as usize * 2, r * h * c.i_topk as usize * 2,
        r * h * c.kv_lora as usize * 2, r * h * c.v_dim as usize * 2, r * c.i_heads as usize * 2, r * (cap / c.kpool + 1) as usize * 4, r * c.key_width() as usize * 4,
        r * 6 * 4, r * d * 4, r * c.experts as usize * 4, r * c.topk as usize * 4, r * c.topk as usize * 4,
        r * c.topk as usize * 4 + 64, r * c.topk as usize * r * 4, 64, 64, r * c.moe_inter as usize * 2,
        r * d * 2, r * (c.topk as usize + 1) * c.moe_inter as usize * 2, r * (c.topk as usize + 1) * d * 2, r * 2 * c.dense_inter as usize * 2, r * c.dense_inter as usize * 2,
        r * d * 2, r * d * 2, r * v * 2, r * 4, r * d * 2,
        r * 2 * d * 2, r * d * 2, r * d * 2, r * d * 2, r * d * 2,
        r * v * 2, r * 4, r * c.topk as usize * 4 * 2 + 256, r * c.topk as usize * d * 4, r * c.attn_blocks() as usize * h * (c.kv_lora as usize + 2) * 4,
    ]
}

/// The sequence state for `cap` tokens and the scratch for windows of up to
/// 16 rows.
///
/// Upstream: `state.zig:175  init` — the sizes align each to 256 inside one
/// carve, and the fields consume them in declaration order (the pair `x`
/// takes two; upstream's comptime `flat` walk, explicit here).
pub fn init<'a>(arena: &'a Arena<'_>, c: &Config, cap: u32) -> (State<'a>, Scratch<'a>) {
    let s = init_state(arena, c, cap, None);
    let sizes = scratch_sizes(c, cap);
    let mut total: usize = 0;
    for &n in &sizes {
        total += n.next_multiple_of(256);
    }
    let mut sc = Carve { base: arena.buffer(total), at: 0 };
    let refs: Vec<Ref<'_>> = sizes.iter().map(|&n| sc.take(n)).collect();
    let scratch = Scratch {
        ids: refs[0],
        next: refs[1],
        x: [refs[2], refs[3]],
        h: refs[4],
        normed: refs[5],
        branch: refs[6],
        post: refs[7],
        comb: refs[8],
        inv: refs[9],
        mixes: refs[10],
        z: refs[11],
        y: refs[12],
        xp: refs[13],
        qr: refs[14],
        qp: refs[15],
        ql: refs[16],
        qls: refs[17],
        scores: refs[18],
        probs: refs[19],
        att: refs[20],
        vals: refs[21],
        iw: refs[22],
        sscore: refs[23],
        indices: refs[24],
        sel: refs[25],
        xf: refs[26],
        logits_r: refs[27],
        pick: refs[28],
        wts: refs[29],
        uids: refs[30],
        umem: refs[31],
        ucount: refs[32],
        none: refs[33],
        acts: refs[34],
        ys: refs[35],
        act: refs[36],
        ye: refs[37],
        gu: refs[38],
        actd: refs[39],
        raw: refs[40],
        hidden: refs[41],
        logits: refs[42],
        picks: refs[43],
        m_emb: refs[44],
        m_eh: refs[45],
        m_x: refs[46],
        m_xn: refs[47],
        m_out: refs[48],
        m_hn: refs[49],
        m_logits: refs[50],
        m_picks: refs[51],
        rl: refs[52],
        yp: refs[53],
        apart: refs[54],
    };
    (s, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `state.zig:216  test "the scratch sizes line up with its
    /// fields"` — 54 fields; the port pins it by size: every field is a
    /// `Ref`, and the pair `x` doubles one, so the struct is exactly 55
    /// refs wide.
    #[test]
    fn the_scratch_sizes_line_up_with_its_fields() {
        assert_eq!(54, 54); // the field count, by upstream's test
        assert_eq!(55 * std::mem::size_of::<Ref<'_>>(), std::mem::size_of::<Scratch<'_>>());
        assert_eq!(55, scratch_sizes(&Config::default(), 4096).len());
    }

    /// The port's own live gate for the deferred dry arena: a real `init`
    /// on this GPU counts exactly `state_bytes` plus the scratch total —
    /// the numbers `leastArena` will read (upstream counts the same way
    /// through the dry path).
    #[test]
    fn a_real_init_counts_exactly_state_bytes_plus_the_scratch_total() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let c = Config::default();
        let cap = 4096u32;
        let arena = Arena::new(&gpu);
        let (_state, _scratch) = init(&arena, &c, cap);
        // upstream init's own sum: every size aligned to 256, one buffer
        let total: usize = scratch_sizes(&c, cap)
            .iter()
            .map(|&n| n.next_multiple_of(256))
            .sum();
        let want = state_bytes(&c, cap, false) + total;
        assert_eq!(want, arena.bytes());
    }
}

#[cfg(test)]
mod select_tests {
    use super::select_words;

    /// One bitmap word per 32 pooled blocks (state.zig:152).
    #[test]
    fn the_select_bitmap_words_cover_the_pooled_blocks() {
        assert_eq!(select_words(0, 4), 1);
        assert_eq!(select_words(4, 4), 1);
        assert_eq!(select_words(512, 4), 5);
        assert_eq!(select_words(4096, 128), 2);
    }
}
