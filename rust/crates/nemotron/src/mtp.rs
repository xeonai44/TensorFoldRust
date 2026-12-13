//! The MTP draft head on Metal: kept rows absorbed into a stream's head
//! cache, then one-row steps chained into drafts.
//!
//! Port of `zig/src/families/nemotron/mtp.zig` (223 lines), over the
//! forward/layers/tree cluster of the last tranche and the head's fused
//! one-row kernels. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device};

use crate::config::Config;
use crate::forward::{Draw, Enc, Forward, Sampled};
use crate::head_block;
use crate::kernels::Kernels;
use crate::layers;
use crate::state::{iota, options, Cache, Kv, Pool, Scratch, MAX_LEVELS};
use crate::weights::{Mtp, Weights};

/// Token i + 2's draft from hidden row i and token i + 1: drafts never
/// change verified tokens, only their rounds (upstream mtp.zig:16
/// Head).
pub struct Head<'a> {
    pub w: &'a Mtp,
    pub scratch: Scratch,
    /// [rows, 2D]: enorm(embedding) | hnorm(hidden)
    pub cat: Buffer,
    /// [2D / 64, MP]
    pub cat_xs: Buffer,
    /// [1, D]: the last step's output, the next chained step's hidden row
    pub hid: Buffer,
    /// [1 + rows, D]: a tree's step outputs (the root's, then each stepped lane's)
    #[allow(dead_code)] // head_tree.zig:60-107's depth walks (a later tranche)
    pub hids: Buffer,
    /// [rows, D]: a tree depth's hidden inputs
    #[allow(dead_code)] // head_tree.zig:87-102's depth walks (a later tranche)
    pub pass_h: Buffer,
    /// u32 `[rows]`: stepped lanes' tokens
    #[allow(dead_code)] // head_tree.zig:74's depth walks (a later tranche)
    pub pass_ids: Buffer,
    pub c: Config,
    pub k: &'a Kernels,
    pub weights: &'a Weights,
    /// the pass's slot pool, through the upstream pointer (the owning
    /// backend holds it; the pass reads it while it builds the pass)
    pub pool: *const Pool,
    /// each drafted level's best 4 and their probabilities into the stream's top-k
    pub topk: bool,
    /// the next step's kv write and attention dims, written on the GPU (a GPU-side round)
    pub gpu: Option<layers::GpuArgs>,
    /// copy each step's output row to `hid` (false: the next step reads scratch.x)
    pub keep_hid: bool,
    /// prep through the fused one-row kernels (nemotron_head.metal)
    pub fused: bool,
    /// the routed experts' kernel geometry (bit-identical): 1 = (2, 2), the fastest at one row
    pub geometry: usize,
    /// the next step's row was prepped and written by absorb() (its h and q/k/v gathered to row 0)
    pub(crate) absorbed: bool,
    /// false: a step stops at its draft logits (scratch.logits), its caller drafts from them
    pub pick: bool,
    /// greedy chains drafted in one pass (row 0 the stock first level)
    pub block: Option<std::sync::Arc<head_block::Weights>>,
}

impl<'a> Head<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        device: &Device,
        c: &Config,
        k: &'a Kernels,
        weights: &'a Weights,
        mtp: &'a Mtp,
        pool: *const Pool,
        rows: usize,
        capacity: usize,
    ) -> Head<'a> {
        let mp = Forward::mp(rows); // upstream mtp.zig:39 duplicates mp's formula
        Head {
            w: mtp,
            scratch: Scratch::init(device, c, rows, capacity),
            cat: device.buffer_with_options(rows * 2 * c.hidden * 2, options()),
            cat_xs: device.buffer_with_options(2 * c.hidden / 64 * mp * 4, options()),
            hid: device.buffer_with_options(c.hidden * 2, options()),
            hids: device.buffer_with_options((rows + 1) * c.hidden * 2, options()),
            pass_h: device.buffer_with_options(rows * c.hidden * 2, options()),
            pass_ids: device.buffer_with_options(rows.max(8) * 4, options()),
            c: c.clone(),
            k,
            weights,
            pool,
            topk: false,
            gpu: None,
            keep_hid: true,
            fused: k.rows.is_none(),
            geometry: 1,
            absorbed: false,
            pick: true,
            block: None,
        }
    }

    /// The pass over this head's scratch (upstream mtp.zig:67 forward —
    /// the scratch through the upstream pointer, as every pass builder
    /// hands it over).
    pub fn forward(&self) -> Forward<'a> {
        // SAFETY: the pool pointer is the owning backend's; the pass
        // reads it while the backend stands.
        Forward {
            c: self.c.clone(),
            k: self.k,
            w: self.weights,
            s: &self.scratch as *const Scratch as *mut Scratch,
            pool: unsafe { &*self.pool },
            geometry: self.geometry,
            members: 0,
            round: None,
        }
    }

    /// x = eh_proj([enorm(embedding(ids)), hnorm(h)]) into scratch.h,
    /// then the attention input norm and its sums (upstream mtp.zig:72
    /// prep).
    #[allow(clippy::too_many_arguments)]
    pub fn prep(
        &self,
        e: &mut Enc,
        rows: usize,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
    ) {
        let f = self.forward();
        let d = self.c.hidden;
        let s = &self.scratch;
        let sk = f.splits_at("eh", &self.w.eh, rows);
        if self.fused && sk > 0 {
            // embedding, both input norms and their sums in one kernel;
            // eh's K slices; their sum, the norm and its sums
            let t = d / 4;
            e.pipe(self.k.get("tf_head_prep"));
            e.buf(ids, ids_off, 0);
            for (i, embed) in self.weights.embed.iter().enumerate().take(3) {
                e.buf(&embed.buffer, embed.offset, 1 + i);
            }
            e.buf(&self.w.enorm.buffer, self.w.enorm.offset, 4);
            e.buf(&self.w.hnorm.buffer, self.w.hnorm.offset, 5);
            e.buf(h, h_off, 6);
            e.buf(&self.cat, 0, 7);
            e.buf(&self.cat_xs, 0, 8);
            e.bytes(&self.c.eps, 9);
            e.bytes(&[d as u32, Forward::mp(rows) as u32], 10);
            e.run([t * rows, 1, 1], [t, 1, 1]);
            f.coop_parts(e, "eh", &self.w.eh, &self.cat, 0, &self.cat_xs, rows, sk);
            e.pipe(self.k.get("tf_head_norm"));
            e.buf(&s.part, 0, 0);
            e.buf(&self.w.norm.buffer, self.w.norm.offset, 1);
            e.buf(&s.h, 0, 2);
            e.buf(&s.x, 0, 3);
            e.buf(&s.xs, 0, 4);
            e.bytes(&self.c.eps, 5);
            e.bytes(&[d as u32, Forward::mp(rows) as u32, sk as u32, 0], 6);
            e.run([t * rows, 1, 1], [t, 1, 1]);
            return;
        }
        f.embed(e, rows, ids, ids_off, &s.delta);
        f.rms(e, rows, &s.delta, 0, d, &self.w.enorm, &self.cat, 0, 2 * d);
        f.rms(e, rows, h, h_off, d, &self.w.hnorm, &self.cat, d * 2, 2 * d);
        f.xsum(e, "xsum_5376", 2 * d, &self.cat, 0, &self.cat_xs, rows);
        f.coop(e, "eh", &self.w.eh, &self.cat, 0, &self.cat_xs, &s.h, rows);
        f.rms(e, rows, &s.h, 0, d, &self.w.norm, &s.x, 0, d);
        f.xsum(e, "xsum_2688", d, &s.x, 0, &s.xs, rows);
    }

    /// Rows' keys and values into the stream's head cache (hidden rows
    /// at `h` + `h_off`, next tokens at `ids`) (upstream mtp.zig:113
    /// absorb).
    #[allow(clippy::too_many_arguments)]
    pub fn absorb(
        &self,
        e: &mut Enc,
        cache: &mut Cache,
        rows: usize,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
    ) {
        if rows == 0 {
            return;
        }
        let f = self.forward();
        self.prep(e, rows, h, h_off, ids, ids_off);
        f.coop(
            e,
            "qkv",
            &self.w.attention.qkv,
            &self.scratch.x,
            0,
            &self.scratch.xs,
            &self.scratch.qkv,
            rows,
        );
        let kv = cache.mtp.as_ref().unwrap();
        layers::kv_write(&f, e, kv, cache.mtp_len, 0, rows);
        cache.mtp_len += rows;
    }

    /// absorb() with the cache row it writes from read on the GPU (a kv
    /// write's 4 u32 at `args_off` in `args`) (upstream mtp.zig:123
    /// absorbAt).
    #[allow(clippy::too_many_arguments)]
    pub fn absorb_at(
        &self,
        e: &mut Enc,
        cache: &Cache,
        rows: usize,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
        args: &Buffer,
        args_off: usize,
    ) {
        let f = self.forward();
        self.prep(e, rows, h, h_off, ids, ids_off);
        f.coop(
            e,
            "qkv",
            &self.w.attention.qkv,
            &self.scratch.x,
            0,
            &self.scratch.xs,
            &self.scratch.qkv,
            rows,
        );
        layers::kv_write_at(&f, e, cache.mtp.as_ref().unwrap(), args, args_off, 0, rows);
    }

    /// One row through the whole head at the cache's length, its draft
    /// token into `out` at `out_off` (upstream mtp.zig:131 step).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        e: &mut Enc,
        cache: &Cache,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
        how: Draw,
        out: &Buffer,
        out_off: usize,
    ) {
        self.step_at(e, cache, h, h_off, ids, ids_off, how, out, out_off, None);
    }

    /// step(), and with `level` the draft logits' best 4 and their
    /// probabilities into the stream's top-k at that level (upstream
    /// mtp.zig:136 stepAt).
    #[allow(clippy::too_many_arguments)]
    pub fn step_at(
        &mut self,
        e: &mut Enc,
        cache: &Cache,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
        how: Draw,
        out: &Buffer,
        out_off: usize,
        level: Option<usize>,
    ) {
        let f = self.forward();
        let s = &self.scratch;
        let eps = self.c.eps;
        let kvs = [head_kvs(
            cache.mtp.clone().unwrap(),
            cache.mtp_len,
            1,
            self.gpu.clone(),
        )];
        if self.absorbed {
            self.absorbed = false;
            layers::attend(&f, e, &self.w.attention, &kvs, 1);
        } else {
            self.prep(e, 1, h, h_off, ids, ids_off);
            layers::attention(&f, e, &self.w.attention, &kvs, 1);
        }
        f.norm(e, &s.delta, &self.w.norm2, 1, eps);
        layers::moe(&f, e, &self.w.moe, &self.w.final_, 1, eps);
        if self.keep_hid {
            e.pipe(self.k.get("tf_copy_rows"));
            e.buf(&s.x, 0, 0);
            e.buf(&self.hid, 0, 1);
            e.run([self.c.hidden, 1, 1], [256, 1, 1]);
        }
        f.coop(e, "draft", &self.w.draft, &s.x, 0, &s.xs, &s.logits, 1);
        if !self.pick {
            return;
        }
        f.pick(e, 1, self.w.vocab, Some(&self.w.ids), how, out, out_off);
        if let Some(l) = level {
            e.alongside();
            self.top_rows(e, cache, 1, l);
        }
    }

    /// The draft logits' best 4 and their chances for `rows` rows into
    /// the stream's top-k from slot `slot` (upstream mtp.zig:166
    /// topRows).
    pub fn top_rows(&self, e: &mut Enc, cache: &Cache, rows: usize, slot: usize) {
        e.pipe(self.k.get("tf_topk_probs"));
        e.buf(&self.scratch.logits, 0, 0);
        e.buf(&self.w.ids, 0, 1);
        e.buf(&cache.topk, slot * 16, 2);
        e.buf(&cache.topk, MAX_LEVELS * 16 + slot * 16, 3);
        e.bytes(&(self.w.vocab as u32), 4);
        e.run([1024 * rows, 1, 1], [1024, 1, 1]);
    }

    /// `depth` drafts into `out`: the first step's cache row stays, the
    /// chained steps' rows go after the chain (upstream mtp.zig:177
    /// chain).
    #[allow(clippy::too_many_arguments)]
    pub fn chain(
        &mut self,
        e: &mut Enc,
        cache: &mut Cache,
        depth: usize,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
        how: Draw,
        out: &Buffer,
        out_off: usize,
    ) {
        cache.levels = 0;
        if depth == 0 {
            return self.absorb(e, cache, 1, h, h_off, ids, ids_off);
        }
        if let Some(bw) = self.block.as_deref() {
            if matches!(how, Draw::Greedy) && depth > 1 {
                return self.block_pass(
                    e,
                    cache,
                    depth.min(bw.lanes + 1),
                    bw,
                    h,
                    h_off,
                    ids,
                    ids_off,
                    out,
                    out_off,
                );
            }
        }
        let kept = cache.mtp_len + 1;
        let top = self.topk && depth <= MAX_LEVELS;
        let hid = self.hid.clone(); // a handle copy, upstream's value copy
        self.step_at(
            e,
            cache,
            h,
            h_off,
            ids,
            ids_off,
            at(how, 0),
            out,
            out_off,
            if top { Some(0) } else { None },
        );
        for j in 1..depth {
            cache.mtp_len += 1;
            self.step_at(
                e,
                cache,
                &hid,
                0,
                out,
                out_off + (j - 1) * 4,
                at(how, j),
                out,
                out_off + j * 4,
                if top { Some(j) } else { None },
            );
        }
        cache.levels = if top { depth } else { 0 };
        cache.trunk = iota();
        cache.mtp_len = kept;
    }

    /// `rows` drafts in one pass: row 0 is level 0's row (same kernels,
    /// row-exact), rows 1.. the block's placeholder lanes (upstream
    /// mtp.zig:194 blockPass).
    #[allow(clippy::too_many_arguments)]
    pub fn block_pass(
        &self,
        e: &mut Enc,
        cache: &mut Cache,
        rows: usize,
        bw: &head_block::Weights,
        h: &Buffer,
        h_off: usize,
        ids: &Buffer,
        ids_off: usize,
        out: &Buffer,
        out_off: usize,
    ) {
        let f = self.forward();
        let s = &self.scratch;
        let d = self.c.hidden;
        let kept = cache.mtp_len + 1;
        self.prep(e, 1, h, h_off, ids, ids_off);
        e.pipe(self.k.get("tf_copy_rows"));
        e.buf(&bw.rows, 0, 0);
        e.buf(&s.h, d * 2, 1);
        e.run([d, rows - 1, 1], [256, 1, 1]);
        f.rms(e, rows, &s.h, 0, d, &self.w.norm, &s.x, 0, d);
        f.xsum(e, "xsum_2688", d, &s.x, 0, &s.xs, rows);
        let kvs = [head_kvs(cache.mtp.clone().unwrap(), cache.mtp_len, rows, None)];
        layers::attention(&f, e, &self.w.attention, &kvs, rows);
        f.norm(e, &s.delta, &self.w.norm2, rows, self.c.eps);
        layers::moe(&f, e, &self.w.moe, &self.w.final_, rows, self.c.eps);
        f.coop(e, "draft", &self.w.draft, &s.x, 0, &s.xs, &s.logits, rows);
        f.pick(e, rows, self.w.vocab, Some(&self.w.ids), Draw::Greedy, out, out_off);
        cache.trunk = iota();
        // row 0 is the next position's row; the placeholder rows' keys and values drop
        cache.mtp_len = kept;
    }
}

/// Draft j's draw: the stream's sampler keyed at the chain's first
/// position + j (upstream mtp.zig:216 at).
fn at(how: Draw, j: usize) -> Draw {
    match how {
        Draw::Greedy => Draw::Greedy,
        Draw::Sampled(d) => Draw::Sampled(Sampled {
            sampling: d.sampling,
            position: d.position + j as u64,
        }),
    }
}

/// The head's one segment: its cache at `len` (upstream's struct-literal
/// defaults for the walk's other fields).
fn head_kvs(kv: Kv, len: usize, rows: usize, gpu: Option<layers::GpuArgs>) -> layers::Kvs {
    layers::Kvs {
        kv,
        len,
        rows,
        tree: false,
        deepest: 0,
        write: None,
        tables: 0,
        gpu,
        gpu_tree: None,
        layer: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::{at, Draw, Sampled};
    use tensorfold_lanes::Sampling;

    /// Draft j's draw is keyed at the chain's first position + j (upstream
    /// mtp.zig:216 at).
    #[test]
    fn the_draw_positions_chain() {
        assert!(matches!(at(Draw::Greedy, 3), Draw::Greedy));
        let sampled = Draw::Sampled(Sampled {
            sampling: Sampling::default(),
            position: 10,
        });
        match at(sampled, 4) {
            Draw::Greedy => panic!("a sampled draw stays sampled"),
            Draw::Sampled(d) => assert_eq!(d.position, 14),
        }
    }

    /// The head's every kernel key resolves against a full live load —
    /// the fused prep pair, the copy, the top-k (upstream's comptime
    /// index was the compile-time gate).
    #[test]
    fn the_head_s_kernel_keys_resolve() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the kernel-key test skips");
            return;
        };
        let k = crate::kernels::load(gpu.device()).expect("the kernels load");
        for key in [
            "tf_head_prep",
            "tf_head_norm",
            "tf_copy_rows",
            "tf_topk_probs",
        ] {
            let _ = k.get(key);
        }
    }
}
