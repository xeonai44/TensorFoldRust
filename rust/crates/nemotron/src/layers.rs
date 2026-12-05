//! Nemotron-H's three layer kinds over a forward's rows: Mamba
//! (per-stream states), MoE, attention (per-stream KV).
//!
//! Port of `zig/src/families/nemotron/layers.zig` (482 lines) — one
//! tranche beside its mutuals forward.rs and tree.rs (T145). macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Pipeline};

use crate::forward::{bytes_of, ints8, split_k, Enc, Forward};
use crate::kernels::{GEOMETRIES, Kernels};
use crate::state::{Kv, MAX_ROWS, REPLAY_ROWS, TREE_SAVES};
use crate::tree;
use crate::weights::{Adapter, Attention, CkTensor, Linear, Mamba, Moe};

/// Mamba tables: each virtual row (a segment's replayed rows, then its
/// rows) by segment, place, parent and ancestors (upstream layers.zig:16
/// Tables — the port renames `virtual` to `virtual_rows`, a Rust
/// keyword; the port zero-fills the arrays upstream leaves undefined).
pub struct Tables {
    /// segment, place, state slot to store (-1), parent place (-1: slot
    /// state)
    va: [[i32; 4]; 2 * MAX_ROWS],
    /// ancestors 3, 2, 1 back (negative: the conv state), replayed input
    /// row
    vb: [[i32; 4]; 2 * MAX_ROWS],
    /// tree-state slot for a branch parent (-1: none)
    vc: [i32; 2 * MAX_ROWS],
    segi: [i32; 8 * MAX_ROWS],
    virtual_rows: usize,
    segs: usize,
    saves: usize,
}

impl Tables {
    /// (upstream layers.zig:25 of)
    pub fn of(segs: &[crate::forward::Seg]) -> Tables {
        let mut t = Tables {
            va: [[0; 4]; 2 * MAX_ROWS],
            vb: [[0; 4]; 2 * MAX_ROWS],
            vc: [-1; 2 * MAX_ROWS],
            segi: [0; 8 * MAX_ROWS],
            virtual_rows: 0,
            segs: segs.len(),
            saves: 0,
        };
        let mut real = 0usize;
        for (s, g) in segs.iter().enumerate() {
            let c = g.cache;
            let k = c.replay as i32;
            let n = c.replay + g.rows;
            let save = c.rid >= 0 && g.rows <= REPLAY_ROWS;
            let v0 = t.virtual_rows;
            let row8 = [
                real as i32,
                k,
                c.slot as i32,
                if save { c.rid } else { 0 },
                c.parity as i32,
                i32::from(save),
                v0 as i32,
                0,
            ];
            t.segi[8 * s..8 * s + 8].copy_from_slice(&row8);
            for l in 0..n {
                let loc = l as i32;
                let par = parent_of(g, k, loc);
                let anc2 = parent_of(g, k, par);
                let store: i32 = match g.store {
                    crate::forward::Store::Full => {
                        if l == n - 1 {
                            g.slot
                        } else {
                            -1
                        }
                    }
                    crate::forward::Store::Lag => {
                        if loc == k - 1 {
                            g.slot
                        } else {
                            -1
                        }
                    }
                    crate::forward::Store::All => {
                        if loc >= k {
                            g.slots[l - c.replay]
                        } else {
                            -1
                        }
                    }
                };
                t.va[v0 + l] = [s as i32, loc, store, par];
                t.vb[v0 + l] = [
                    parent_of(g, k, anc2),
                    anc2,
                    par,
                    if loc < k {
                        c.replay_map[l] as i32
                    } else {
                        0
                    },
                ];
                // a parent whose child is not its next row keeps its state
                // for the scan to reload
                if par >= 0 && par != loc - 1 && t.vc[v0 + par as usize] < 0 {
                    assert!(t.saves < TREE_SAVES, "a window's branch parents");
                    t.vc[v0 + par as usize] = t.saves as i32;
                    t.saves += 1;
                }
            }
            t.virtual_rows += n;
            real += g.rows;
        }
        t
    }

    /// The first max(n, 8) entries' bytes of a 4-wide table row (upstream
    /// layers.zig:67-69 bytes — the tables pad to 8 entries).
    fn bytes_x4(table: &[[i32; 4]], n: usize) -> &[u8] {
        bytes_of(table[..n.max(8)].as_flattened())
    }

    /// The same over a flat table (upstream layers.zig:67-69).
    fn bytes_x1(table: &[i32], n: usize) -> &[u8] {
        bytes_of(&table[..n.max(8)])
    }

    // private accessors for the pass's setBytes (the tables' bytes ride
    // the kernels' uniform buffers)
    fn va_bytes(&self, n: usize) -> &[u8] {
        Self::bytes_x4(&self.va, n)
    }

    fn vb_bytes(&self, n: usize) -> &[u8] {
        Self::bytes_x4(&self.vb, n)
    }

    fn vc_bytes(&self, n: usize) -> &[u8] {
        Self::bytes_x1(&self.vc, n)
    }

    fn segi_bytes(&self, n: usize) -> &[u8] {
        Self::bytes_x1(&self.segi, n)
    }
}

/// A place's parent: the previous place in a chain or replay; a tree
/// row's parent (its root after the replayed rows) (upstream
/// layers.zig:60 parentOf).
fn parent_of(g: &crate::forward::Seg, k: i32, loc: i32) -> i32 {
    if loc < k {
        return loc - 1;
    }
    let Some(p) = g.parents else {
        return loc - 1;
    };
    let q = p[(loc - k) as usize];
    if q >= 0 {
        k + q
    } else {
        k - 1
    }
}

/// A GPU-side round's Mamba tables and dims (one segment), its routed
/// rows, at byte offsets in one buffer (upstream layers.zig:73 — the
/// port renames `virtual` to `virtual_rows`, a Rust keyword).
#[derive(Clone)]
pub struct RoundArgs {
    pub buffer: Buffer,
    pub va: usize,
    pub vb: usize,
    pub vc: usize,
    pub segi: usize,
    pub dims: usize,
    pub rows: usize,
    pub virtual_rows: usize,
}

/// A Mamba layer over the forward's rows (upstream layers.zig:75 mamba).
pub fn mamba(f: &Forward, e: &mut Enc, m: &Mamba, index: usize, t: &Tables, rows: usize) {
    let c = &f.c;
    let s = f.scratch();
    f.coop(e, "in", &m.in_proj, &s.x, 0, &s.xs, &s.proj, rows);
    let dims = [t.virtual_rows as i32, REPLAY_ROWS as i32];
    let virtual_rows = f.round.as_ref().map_or(t.virtual_rows, |r| r.virtual_rows);

    e.pipe(f.k.get("tf_tree_conv"));
    e.buf(&s.proj, 0, 0);
    e.buf(&f.pool.conv[index], 0, 1);
    e.buf(&m.conv_w, 0, 2);
    e.buf(&m.conv_b, 0, 3);
    if let Some(r) = f.round.as_ref() {
        for (i, off) in [r.va, r.vb, r.segi, r.dims].into_iter().enumerate() {
            e.buf(&r.buffer, off, 4 + i);
        }
    } else {
        e.e.set_bytes(4, t.va_bytes(t.virtual_rows));
        e.e.set_bytes(5, t.vb_bytes(t.virtual_rows));
        e.e.set_bytes(6, t.segi_bytes(8 * t.segs));
        e.bytes(&dims, 7);
    }
    e.buf(&f.pool.raw[index], 0, 8);
    e.buf(&s.xbc, 0, 9);
    e.buf(&f.pool.conv[index], 0, 10);
    e.run([c.conv_dim(), virtual_rows, 1], [256, 1, 1]);

    e.pipe(f.k.get("tf_tree_scan"));
    e.buf(&s.proj, 0, 0);
    e.buf(&s.xbc, 0, 1);
    e.buf(&f.pool.ssm[index], 0, 2);
    e.buf(&m.a_log, 0, 3);
    e.buf(&m.d_skip, 0, 4);
    e.buf(&m.dt_bias, 0, 5);
    e.bytes(&[0.0f32, f32::INFINITY], 6);
    if let Some(r) = f.round.as_ref() {
        for (i, off) in [r.dims, r.va, r.vb, r.vc, r.segi].into_iter().enumerate() {
            e.buf(&r.buffer, off, 7 + i);
        }
    } else {
        e.bytes(&dims, 7);
        e.e.set_bytes(8, t.va_bytes(t.virtual_rows));
        e.e.set_bytes(9, t.vb_bytes(t.virtual_rows));
        e.e.set_bytes(10, t.vc_bytes(t.virtual_rows));
        e.e.set_bytes(11, t.segi_bytes(8 * t.segs));
    }
    e.buf(&f.pool.dtraw[index], 0, 12);
    e.buf(&s.y, 0, 13);
    e.buf(&f.pool.ssm[index], 0, 14);
    e.buf(&f.pool.tree, 0, 15);
    e.run([32, c.mamba_head_dim, c.mamba_heads], [32, 8, 1]);

    let group = c.inner() / c.groups;
    e.pipe(group_norm(f, rows));
    e.buf(&s.y, 0, 0);
    e.buf(&m.norm.buffer, m.norm.offset, 1);
    e.bytes(&c.eps, 2);
    e.bytes(&Forward::mdims(rows), 3);
    e.buf(&s.yn, 0, 4);
    e.buf(&s.ys, 0, 5);
    e.run(
        [group / 4 * c.groups, Forward::mp(rows), 1],
        [group / 4, 1, 1],
    );

    f.coop(e, "out", &m.out_proj, &s.yn, 0, &s.ys, &s.delta, rows);
    if let Some(r) = &m.slide {
        rest(f, e, r, &s.yn, &s.delta, rows, f.c.inner());
    }
    if let Some(ad) = &m.adapter {
        adapt(f, e, ad, &s.yn, &s.delta, rows);
    }
}

/// The gated group norm whose MP is a kernel variant (upstream
/// layers.zig:138 groupNorm).
fn group_norm<'a>(f: &Forward<'a>, rows: usize) -> &'a Pipeline {
    match Forward::mp(rows) {
        16 => f.k.get("group_norm_xs_16"),
        32 => f.k.get("group_norm_xs_32"),
        48 => f.k.get("group_norm_xs_48"),
        64 => f.k.get("group_norm_xs_64"),
        80 => f.k.get("group_norm_xs_80"),
        96 => f.k.get("group_norm_xs_96"),
        112 => f.k.get("group_norm_xs_112"),
        _ => f.k.get("group_norm_xs_128"),
    }
}

/// The MoE layer over the forward's rows: the router, the shared
/// expert's up and down, the routed experts, the combine and the next
/// input norm (upstream layers.zig:151 moe).
pub fn moe(f: &Forward, e: &mut Enc, m: &Moe, next: &CkTensor, rows: usize, eps: f32) {
    let c = &f.c;
    let s = f.scratch();
    let pairs = rows * c.top_k;

    e.pipe(f.k.get("router"));
    e.buf(&s.x, 0, 0);
    e.buf(&m.gate.buffer, m.gate.offset, 1);
    e.bytes(&(rows as i32), 2);
    e.buf(&s.logits_e, 0, 3);
    e.run([256, c.experts, rows.div_ceil(16)], [256, 1, 1]);

    // the shared expert's up + relu2 (+ its down input sums) beside the
    // router: both read only x and xs
    e.alongside();
    up_relu2(f, e, &m.shared_up, rows);

    let scaling: f32 = c.routed_scaling;
    let mut groups = pairs;
    if rows == 1 {
        // a group a pair, the route kernel's ids as UIDS (tables padded
        // to 8 elements)
        e.pipe(f.k.get("route"));
        e.buf(&s.logits_e, 0, 0);
        e.buf(&m.gate_bias.buffer, m.gate_bias.offset, 1);
        e.bytes(&scaling, 2);
        e.buf(&s.idx, 0, 3);
        e.buf(&s.wt, 0, 4);
        e.run([32 * rows, 1, 1], [32, 1, 1]);
    } else {
        e.pipe(f.k.get("route_group"));
        e.buf(&s.logits_e, 0, 0);
        e.buf(&m.gate_bias.buffer, m.gate_bias.offset, 1);
        e.bytes(&scaling, 2);
        if let Some(r) = f.round.as_ref() {
            e.buf(&r.buffer, r.rows, 3);
        } else {
            e.bytes(&(rows as i32), 3);
        }
        e.buf(&s.idx, 0, 4);
        e.buf(&s.wt, 0, 5);
        e.buf(&s.uids, 0, 6);
        e.buf(&s.start, 0, 7);
        e.buf(&s.count, 0, 8);
        e.buf(&s.members, 0, 9);
        e.buf(&s.ucount, 0, 10);
        e.run([512, 1, 1], [512, 1, 1]);
        groups = pairs.min(c.experts);
    }
    if let Some(log) = &s.route_log {
        f.copy_ids(e, &s.idx, 0, log, s.route_at.get() * pairs * 4, pairs);
        // the probe's next MoE layer (upstream layers.zig:196, through
        // the pass's scratch pointer; the port's Cell)
        s.route_at.set(s.route_at.get() + 1);
    }

    // the shared expert's down projection first, the routed experts' up
    // projection beside it
    f.coop(e, "down", &m.shared_down, &s.sh_act, 0, &s.sh_xs, &s.sh, rows);
    if let Some(r) = &m.slide {
        rest(f, e, r, &s.sh_act, &s.sh, rows, f.c.shared_width);
    }
    if let Some(ad) = &m.adapter {
        adapt(f, e, ad, &s.sh_act, &s.sh, rows);
    }
    for j in 0..2 {
        if j == 0 {
            e.alongside();
        }
        let fc = if j == 0 { &m.fc1 } else { &m.fc2 };
        let many = rows > 1 && f.members > 0;
        let geo: [usize; 2] = if f.geometry > 0 && !many {
            GEOMETRIES[f.geometry - 1]
        } else if many && f.members == 3 {
            [4, 4]
        } else {
            [4, 2]
        };
        let pipe = if many {
            expert_rows(f, j, f.members)
        } else if f.geometry > 0 {
            expert_geo(f, j, f.geometry - 1)
        } else {
            f.k.get(if j == 0 { "expert_up" } else { "expert_down" })
        };
        e.pipe(pipe);
        e.buf(if j == 0 { &s.x } else { &s.act }, 0, 0);
        if rows == 1 {
            e.buf(&s.idx, 0, 1);
            e.bytes(&ints8(&[0, 1, 2, 3, 4, 5]), 2);
            e.bytes(&ints8(&[1, 1, 1, 1, 1, 1]), 3);
            e.bytes(&ints8(&[0, 1, 2, 3, 4, 5]), 4);
            e.bytes(&(pairs as i32), 5);
        } else {
            e.buf(&s.uids, 0, 1);
            e.buf(&s.start, 0, 2);
            e.buf(&s.count, 0, 3);
            e.buf(&s.members, 0, 4);
            e.buf(&s.ucount, 0, 5);
        }
        e.buf(&fc[0].buffer, fc[0].offset, 6);
        e.buf(&fc[1].buffer, fc[1].offset, 7);
        e.buf(&fc[2].buffer, fc[2].offset, 8);
        e.buf(if j == 0 { &s.act } else { &s.ey }, 0, 9);
        let n = if j == 0 { c.expert_width } else { c.hidden };
        e.run(
            [32 * geo[1], n / (geo[0] * geo[1]), groups],
            [32 * geo[1], 1, 1],
        );
    }

    // combine (routed in route order) + shared + residual, then the next
    // input norm and its sums
    e.pipe(f.k.get("add_norm_moe_xs"));
    e.buf(&s.h, 0, 0);
    e.buf(&s.ey, 0, 1);
    e.buf(&s.wt, 0, 2);
    e.buf(&s.sh, 0, 3);
    e.buf(&next.buffer, next.offset, 4);
    e.bytes(&eps, 5);
    e.bytes(&Forward::mdims(rows), 6);
    e.buf(&s.h, 0, 7);
    e.buf(&s.x, 0, 8);
    e.buf(&s.xs, 0, 9);
    e.run([896 * Forward::mp(rows), 1, 1], [896, 1, 1]);
}

/// y [rows, D] += x [rows, width] times a projection's bf16 residual [D,
/// width], its weight beyond its 4-bit codes (upstream layers.zig:247
/// rest).
pub fn rest(f: &Forward, e: &mut Enc, r: &Buffer, x: &Buffer, y: &Buffer, rows: usize, width: usize) {
    e.pipe(f.k.get("tf_residual"));
    e.buf(x, 0, 0);
    e.buf(r, 0, 1);
    e.buf(y, 0, 2);
    e.bytes(&[rows as u32, f.c.hidden as u32, width as u32], 3);
    e.run([32 * f.c.hidden, rows.div_ceil(8), 1], [256, 1, 1]);
}

/// y [rows, out] += scale (x a^T) b over the blocks open on each row: a
/// layer's learned change after its projection (upstream layers.zig:257
/// adapt).
pub fn adapt(f: &Forward, e: &mut Enc, ad: &Adapter, x: &Buffer, y: &Buffer, rows: usize) {
    project(f.k, e, ad, x, rows);
    e.pipe(f.k.get("tf_train_lora_out"));
    e.buf(&ad.xa, 0, 0);
    e.buf(&ad.b, 0, 1);
    e.buf(y, 0, 2);
    e.bytes(&[rows as u32, ad.out as u32, ad.rank as u32, 0], 3);
    e.bytes(&ad.scale, 4);
    e.run([ad.out, rows, 1], [256, 1, 1]);
}

/// xa = x a^T over every block, each row's closed blocks zeroed (their
/// gates 0) (upstream layers.zig:269 project).
pub fn project(k: &Kernels, e: &mut Enc, ad: &Adapter, x: &Buffer, rows: usize) {
    e.pipe(k.get("tf_train_lora_in"));
    e.buf(x, 0, 0);
    e.buf(&ad.a, 0, 1);
    e.buf(&ad.xa, 0, 2);
    e.bytes(&[rows as u32, ad.in_ as u32, ad.rank as u32, 0], 3);
    e.buf(&ad.xn, 0, 4);
    e.run([32 * ad.rank, rows, 1], [256, 1, 1]);
    e.pipe(k.get("tf_train_gate"));
    e.buf(&ad.xa, 0, 0);
    e.buf(&ad.xn, 0, 1);
    e.buf(&ad.tau, 0, 2);
    e.buf(&ad.gates, 0, 3);
    e.bytes(&[rows as u32, ad.rank as u32, (ad.rank / 16) as u32, 0], 4);
    e.bytes(&ad.unit, 5);
    e.run([ad.rank / 16, rows, 1], [ad.rank / 16, 1, 1]);
}

/// The routed-expert kernel (j 0: up, 1: down) taking `mb` member rows a
/// pass (3: tf_experts_w, four simdgroups) (upstream layers.zig:288).
fn expert_rows<'a>(f: &Forward<'a>, j: usize, mb: usize) -> &'a Pipeline {
    if mb == 3 {
        return f.k.get(if j == 0 { "tf_xup_w3" } else { "tf_xdown_w3" });
    }
    if mb >= 4 {
        return f
            .k
            .get(if j == 0 { "tf_xup_rows4" } else { "tf_xdown_rows4" });
    }
    f.k.get(if j == 0 { "tf_xup_rows2" } else { "tf_xdown_rows2" })
}

/// A routed-expert kernel (j 0: up, 1: down) at geometry `g`
/// (kernels.geometries) (upstream layers.zig:295 expertGeo — upstream's
/// unreachable on a bad geometry is the port's panic).
fn expert_geo<'a>(f: &Forward<'a>, j: usize, g: usize) -> &'a Pipeline {
    assert!(g < GEOMETRIES.len(), "the experts' geometry {g}");
    let geo = GEOMETRIES[g];
    f.k.get(&format!(
        "tf_x{}_{}_{}",
        if j == 0 { "up" } else { "down" },
        geo[0],
        geo[1]
    ))
}

/// The shared expert's up projection + relu2 + the down projection's
/// input sums (lane_fused.up_relu2) (upstream layers.zig:303 upRelu2).
fn up_relu2(f: &Forward, e: &mut Enc, lin: &Linear, rows: usize) {
    let s = f.scratch();
    if f.row_call(e, lin, &s.x, 0, &s.sh_act, 0, rows, true) {
        return;
    }
    let sk = split_k(lin.n, lin.k);
    let mpr = Forward::mp(rows);
    let block = if mpr <= 32 { mpr } else { 32 };
    let tmr = block / 16;
    let edge = mpr % block != 0;
    e.pipe(if tmr == 1 {
        f.k.get("up_relu2_1_0")
    } else if !edge {
        f.k.get("up_relu2_2_0")
    } else {
        f.k.get("up_relu2_2_1")
    });
    e.buf(&s.x, 0, 0);
    e.buf(&s.xs, 0, 1);
    e.buf(&lin.w, 0, 2);
    e.buf(&lin.sbt, 0, 3);
    e.bytes(&Forward::mdims(rows), 4);
    e.buf(&s.sh_act, 0, 5);
    e.buf(&s.sh_xs, 0, 6);
    e.run(
        [lin.n / 64 * 64 * sk, mpr.div_ceil(block), 1],
        [64 * sk, 1, 1],
    );
}

/// A segment's cache: `len` rows before it, its rows written at `write`
/// (default `len`), a tree's depth and tables row (upstream layers.zig:323
/// Kvs — the port's Kv is a handle clone, upstream's value copy).
#[derive(Clone)]
pub struct Kvs {
    pub kv: Kv,
    pub len: usize,
    pub rows: usize,
    pub tree: bool,
    pub deepest: usize,
    pub write: Option<usize>,
    pub tables: usize,
    pub gpu: Option<GpuArgs>,
    pub gpu_tree: Option<tree::GpuTree>,
    pub layer: usize,
}

/// A round's kv write (4 u32) and attention dims (5 i32) written on the
/// GPU, and the chunks to dispatch at most (upstream layers.zig:326).
#[derive(Clone)]
pub struct GpuArgs {
    pub buffer: Buffer,
    pub kv: usize,
    pub attn: usize,
    pub chunks: usize,
}

/// q/k/v for all rows, each segment's new rows into its cache, its rows
/// attending to its cache, then o_proj (upstream layers.zig:329
/// attention).
pub fn attention(f: &Forward, e: &mut Enc, a: &Attention, segs: &[Kvs], rows: usize) {
    let s = f.scratch();
    f.coop(e, "qkv", &a.qkv, &s.x, 0, &s.xs, &s.qkv, rows);
    let mut r0 = 0usize;
    for sg in segs {
        if let Some(ga) = &sg.gpu {
            kv_write_at(f, e, &sg.kv, &ga.buffer, ga.kv, r0, sg.rows);
        } else {
            kv_write(f, e, &sg.kv, sg.write.unwrap_or(sg.len), r0, sg.rows);
        }
        r0 += sg.rows;
    }
    attend(f, e, a, segs, rows);
}

/// attention() after its q/k/v rows are in scratch.qkv and the new keys
/// and values in the caches (upstream layers.zig:340 attend).
pub fn attend(f: &Forward, e: &mut Enc, a: &Attention, segs: &[Kvs], rows: usize) {
    let c = &f.c;
    let s = f.scratch();
    let g = c.heads / c.kv_heads;
    let hd = c.head_dim;
    let qkv_n = c.qkv_dim();
    // at one row in one segment, the stacked output's q columns are Qp
    // and the output is o_proj's row
    let lone = segs.len() == 1 && rows == 1 && !segs[0].tree;
    let mut r0 = 0usize;
    for sg in segs {
        let t = sg.rows;
        let mut qp: &Buffer = &s.qkv;
        let mut qp_off = 0usize;
        if !lone {
            e.pipe(f.k.get("tf_attn_q"));
            e.buf(&s.qkv, r0 * qkv_n * 2, 0);
            e.buf(&s.qp, 0, 1);
            e.bytes(&[qkv_n as u32, g as u32], 2);
            e.run([hd, g * t, c.kv_heads], [hd, 1, 1]);
            qp = &s.qp;
            qp_off = 0;
        }
        if sg.tree {
            if let Some(gt) = &sg.gpu_tree {
                if let Some(d) = gt.dual.as_ref() {
                    // the window's chain path or its tree path: the GPU
                    // zeroes the other's threadgroup counts
                    e.set_gate(Some(d.gate(sg.layer, 0)));
                    chain_attend(f, e, sg, qp, qp_off);
                    e.set_gate(Some(d.gate(sg.layer, 1)));
                    tree::attention_gpu(f, e, &sg.kv, t, partial(f, t.min(16)), gt);
                    e.set_gate(None);
                } else {
                    tree::attention_gpu(f, e, &sg.kv, t, partial(f, t.min(16)), gt);
                }
            } else {
                tree::attention(
                    f, e, &sg.kv, sg.len, t, sg.deepest, partial(f, t.min(16)), sg.tables,
                );
            }
            e.pipe(f.k.get("tf_attn_out"));
            e.buf(&s.att, 0, 0);
            e.buf(&s.ax, r0 * c.heads * hd * 2, 1);
            e.run([hd, c.heads, t], [hd, 1, 1]);
            r0 += t;
            continue;
        }
        let keys = sg.len + t;
        let chunks = keys.div_ceil(512);
        let sga = g * t / 16;
        let tiles = sga.min(16);
        let dims = [keys as i32, chunks as i32, t as i32, 1, sga as i32];
        let grid_chunks = sg.gpu.as_ref().map_or(chunks, |ga| ga.chunks);
        let strides = [
            (c.kv_heads * sg.kv.capacity * hd) as i64,
            (sg.kv.capacity * hd) as i64,
            hd as i64,
            1,
        ];
        e.pipe(partial(f, tiles));
        e.buf(qp, qp_off, 0);
        e.buf(&sg.kv.k, 0, 1);
        e.bytes(&strides, 2);
        e.buf(&sg.kv.v, 0, 3);
        e.bytes(&strides, 4);
        e.bytes(&((1.0 / (hd as f64).sqrt()) as f32), 5);
        if let Some(ga) = &sg.gpu {
            e.buf(&ga.buffer, ga.attn, 6);
        } else {
            e.bytes(&dims, 6);
        }
        e.buf(&s.po, 0, 7);
        e.buf(&s.pm, 0, 8);
        e.buf(&s.pl, 0, 9);
        e.run(
            [c.kv_heads * 32 * tiles, grid_chunks, sga.div_ceil(tiles)],
            [32 * tiles, 1, 1],
        );

        e.pipe(f.k.get("attn_merge"));
        e.buf(&s.po, 0, 0);
        e.buf(&s.pm, 0, 1);
        e.buf(&s.pl, 0, 2);
        if let Some(ga) = &sg.gpu {
            e.buf(&ga.buffer, ga.attn, 3);
        } else {
            e.bytes(&dims, 3);
        }
        e.buf(&s.att, 0, 4);
        e.run([c.kv_heads * 32, g * t, 1], [32, 1, 1]);
        if !lone {
            e.pipe(f.k.get("tf_attn_out"));
            e.buf(&s.att, 0, 0);
            e.buf(&s.ax, r0 * c.heads * hd * 2, 1);
            e.run([hd, c.heads, t], [hd, 1, 1]);
        }
        r0 += t;
    }
    let o_in = if lone { &s.att } else { &s.ax };
    f.xsum(e, "xsum_4096", c.heads * hd, o_in, 0, &s.axs, rows);
    f.coop(e, "out", &a.o_proj, o_in, 0, &s.axs, &s.delta, rows);
    if let Some(r) = &a.slide {
        rest(f, e, r, o_in, &s.delta, rows, f.c.heads * f.c.head_dim);
    }
    if let Some(ad) = &a.adapter {
        adapt(f, e, ad, o_in, &s.delta, rows);
    }
}

/// A GPU round's chain attention over its window (dims written on the
/// GPU), into scratch.att (upstream layers.zig:425 chainAttend).
fn chain_attend(f: &Forward, e: &mut Enc, sg: &Kvs, qp: &Buffer, qp_off: usize) {
    let c = &f.c;
    let s = f.scratch();
    let g = c.heads / c.kv_heads;
    let hd = c.head_dim;
    let t = sg.rows;
    let ga = sg.gpu.as_ref().expect("a chain attend's round");
    let sga = g * t / 16;
    let tiles = sga.min(16);
    let strides = [
        (c.kv_heads * sg.kv.capacity * hd) as i64,
        (sg.kv.capacity * hd) as i64,
        hd as i64,
        1,
    ];
    e.pipe(partial(f, tiles));
    e.buf(qp, qp_off, 0);
    e.buf(&sg.kv.k, 0, 1);
    e.bytes(&strides, 2);
    e.buf(&sg.kv.v, 0, 3);
    e.bytes(&strides, 4);
    e.bytes(&((1.0 / (hd as f64).sqrt()) as f32), 5);
    e.buf(&ga.buffer, ga.attn, 6);
    e.buf(&s.po, 0, 7);
    e.buf(&s.pm, 0, 8);
    e.buf(&s.pl, 0, 9);
    e.run(
        [c.kv_heads * 32 * tiles, ga.chunks, sga.div_ceil(tiles)],
        [32 * tiles, 1, 1],
    );
    e.pipe(f.k.get("attn_merge"));
    e.buf(&s.po, 0, 0);
    e.buf(&s.pm, 0, 1);
    e.buf(&s.pl, 0, 2);
    e.buf(&ga.buffer, ga.attn, 3);
    e.buf(&s.att, 0, 4);
    e.run([c.kv_heads * 32, g * t, 1], [32, 1, 1]);
}

/// kvWrite with its (QKV, KOFF, capacity, start) read from a GPU buffer
/// at `at` (upstream layers.zig:457 kvWriteAt).
pub fn kv_write_at(
    f: &Forward,
    e: &mut Enc,
    kv: &Kv,
    args: &Buffer,
    at: usize,
    row0: usize,
    rows: usize,
) {
    let c = &f.c;
    e.pipe(f.k.get("tf_kv_write"));
    e.buf(&f.scratch().qkv, row0 * c.qkv_dim() * 2, 0);
    e.buf(&kv.k, 0, 1);
    e.buf(&kv.v, 0, 2);
    e.buf(args, at, 3);
    e.run([c.head_dim, c.kv_heads, rows], [c.head_dim, 1, 1]);
}

/// The stacked q/k/v rows from `row0` (their keys and values) into a
/// cache after its `len` rows (upstream layers.zig:468 kvWrite).
pub fn kv_write(f: &Forward, e: &mut Enc, kv: &Kv, len: usize, row0: usize, rows: usize) {
    let c = &f.c;
    e.pipe(f.k.get("tf_kv_write"));
    e.buf(&f.scratch().qkv, row0 * c.qkv_dim() * 2, 0);
    e.buf(&kv.k, 0, 1);
    e.buf(&kv.v, 0, 2);
    e.bytes(
        &[
            c.qkv_dim() as u32,
            (c.heads * c.head_dim) as u32,
            kv.capacity as u32,
            len as u32,
        ],
        3,
    );
    e.run([c.head_dim, c.kv_heads, rows], [c.head_dim, 1, 1]);
}

/// The attention partial whose tile count is a kernel variant (upstream
/// layers.zig:478 partial — upstream's unreachable on a bad tile count is
/// the port's panic in get).
fn partial<'a>(f: &Forward<'a>, tiles: usize) -> &'a Pipeline {
    f.k.get(&format!("attn_partial_{tiles}"))
}
