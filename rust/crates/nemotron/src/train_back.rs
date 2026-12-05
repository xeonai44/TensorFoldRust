//! Each kind of layer undone for one sequence: the gradient at its
//! output, through its mixer, to its normed input.
//!
//! Port of `zig/src/families/nemotron/train_back.zig` (167 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device};

use crate::adapters;
use crate::config::Config;
use crate::error::Error;
use crate::prefill::{self, At};
use crate::prefill_launch::Launch;
use crate::state::options;
use crate::train_ops::{self as ops, Ops, Shape};
use crate::weights::{self, Weights};

/// The f32 gradients a backward works in, sized for `rows` rows of the
/// model (attention reads at most 256) (upstream train_back.zig:10
/// Bufs).
pub struct Bufs {
    /// [rows, D]: the residual's gradient
    pub g: Buffer,
    /// [rows, D]: the gradient at a mixer's normed input
    pub dx: Buffer,
    pub dxa: Buffer,
    pub d_upr: Buffer,
    pub du: Buffer,
    pub dyp: Buffer,
    pub dxp: Buffer,
    pub d_y1r: Buffer,
    pub du1: Buffer,
    /// upstream's `dyn` (a Rust keyword)
    pub dyn_: Buffer,
    pub ytot: Buffer,
    pub dytot: Buffer,
    pub dt: Buffer,
    pub ddt: Buffer,
    pub dact: Buffer,
    pub dproj: Buffer,
    /// [heads, rows / 16 + 1, dh * n]
    pub ckpt: Buffer,
    /// [heads, 16, dh * n]
    pub states: Buffer,
    pub dbp: Buffer,
    pub dcp: Buffer,
    /// bf16 [rows, heads * hd]
    pub q: Buffer,
    /// bf16 [rows, kv * hd]
    pub k: Buffer,
    /// bf16 [rows, kv * hd]
    pub v: Buffer,
    pub d_o: Buffer,
    pub dq: Buffer,
    pub dk: Buffer,
    pub dv: Buffer,
    /// [heads, rows, rows]
    pub probs: Buffer,
    /// [heads, rows, rows]
    pub dscores: Buffer,
}

impl Bufs {
    /// (upstream train_back.zig:44 Bufs.init — the port's owns handle
    /// Buffer; the sizes' order the fields')
    pub fn init(device: &Device, c: &Config, rows: usize) -> Result<Bufs, Error> {
        let d = c.hidden;
        let pairs = rows * c.top_k;
        let qw = c.heads * c.head_dim;
        let kw = c.kv_heads * c.head_dim;
        let state = c.mamba_head_dim * c.state;
        let bytes: [usize; 29] = [
            rows * d * 4,
            rows * d * 4,
            rows * adapters::MAX_RANK * 4,
            rows * c.shared_width * 4,
            rows * c.shared_width * 4,
            pairs * d * 4,
            pairs * d * 4,
            pairs * c.expert_width * 4,
            pairs * c.expert_width * 4,
            rows * c.inner() * 4,
            rows * c.inner() * 4,
            rows * c.inner() * 4,
            rows * c.mamba_heads * 4,
            rows * c.mamba_heads * 4,
            rows * c.conv_dim() * 4,
            rows * c.proj_dim() * 4,
            c.mamba_heads * (rows / 16 + 1) * state * 4,
            c.mamba_heads * 16 * state * 4,
            rows * c.mamba_heads * c.state * 4,
            rows * c.mamba_heads * c.state * 4,
            rows * qw * 2,
            rows * kw * 2,
            rows * kw * 2,
            rows * qw * 4,
            rows * qw * 4,
            rows * kw * 4,
            rows * kw * 4,
            c.heads * rows * rows * 4,
            c.heads * rows * rows * 4,
        ];
        let b = |n: usize| device.buffer_with_options(n.max(16), options());
        Ok(Bufs {
            g: b(bytes[0]),
            dx: b(bytes[1]),
            dxa: b(bytes[2]),
            d_upr: b(bytes[3]),
            du: b(bytes[4]),
            dyp: b(bytes[5]),
            dxp: b(bytes[6]),
            d_y1r: b(bytes[7]),
            du1: b(bytes[8]),
            dyn_: b(bytes[9]),
            ytot: b(bytes[10]),
            dytot: b(bytes[11]),
            dt: b(bytes[12]),
            ddt: b(bytes[13]),
            dact: b(bytes[14]),
            dproj: b(bytes[15]),
            ckpt: b(bytes[16]),
            states: b(bytes[17]),
            dbp: b(bytes[18]),
            dcp: b(bytes[19]),
            q: b(bytes[20]),
            k: b(bytes[21]),
            v: b(bytes[22]),
            d_o: b(bytes[23]),
            dq: b(bytes[24]),
            dk: b(bytes[25]),
            dv: b(bytes[26]),
            probs: b(bytes[27]),
            dscores: b(bytes[28]),
        })
    }
}

/// What a layer's backward reads: its forward's scratch, the model, its
/// change and where the open block starts (upstream train_back.zig:75
/// Layer — the ops bundle passed per walk).
pub struct Layer<'a, 'm> {
    pub o: Ops<'a>,
    pub c: &'a Config,
    pub s: &'a prefill::Scratch,
    pub p: &'a prefill::Prefill<'m>,
    pub w: &'a Weights,
    pub ad: weights::Adapter,
    pub gb: Buffer,
    pub first: usize,
    pub rows: usize,
}

/// (upstream train_back.zig:88 raw — the checkpoint tensors' Ats)
fn raw(t: &[crate::weights::CkTensor; 3]) -> [At; 3] {
    [
        prefill::tensor_at(&t[0]),
        prefill::tensor_at(&t[1]),
        prefill::tensor_at(&t[2]),
    ]
}

/// The MoE layer: the shared expert and its change, then the routed
/// experts on their frozen routes (upstream train_back.zig:92 moe).
pub fn moe(x: &mut Layer, b: &mut Bufs, i: usize) {
    let c = x.c;
    let rows = x.rows;
    let m = match &x.p.layers[i] {
        prefill::Layer::Moe(m) => m,
        _ => unreachable!("the layer kinds agree"),
    };
    let w = match &x.w.layers[i] {
        weights::Layer::Moe(w) => w,
        _ => unreachable!("the layer kinds agree"),
    };
    let f = c.shared_width;
    let s_g = b.g.clone();
    x.o
        .product(&s_g, [&m.down[0], &m.down[1], &m.down[2]], &b.d_upr, rows, c.hidden, f, false);
    if let Some(r) = &w.slide {
        x.o.rest_back(&s_g, r, &b.d_upr, rows, c.hidden, f);
    }
    if x.ad.rank > 0 {
        let s_upr = x.p.s.upr.clone();
        x.o.adapter_back(&x.ad, &x.gb, x.first, &b.dxa, &s_upr, &b.g, &b.d_upr, rows);
    }
    let s_up = x.p.s.up.clone();
    x.o.relu2_back(&At::of(s_up), &b.d_upr, &b.du, rows * f);
    let du = b.du.clone();
    x.o
        .product(&du, [&m.up[0], &m.up[1], &m.up[2]], &b.dx, rows, f, c.hidden, false);
    let pairs = rows * c.top_k;
    let (s_order, s_wt) = (x.p.s.order.clone(), x.p.s.wt.clone());
    x.o.pairs_in(&s_order, &s_wt, &b.g, &b.dyp, pairs, c.hidden, c.top_k);
    let fc2 = raw(&w.fc2);
    let s_offsets = x.p.s.offsets.clone();
    let dyp = b.dyp.clone();
    x.o.experts(&dyp, [&fc2[0], &fc2[1], &fc2[2]], &s_offsets, &b.d_y1r, pairs, c.hidden, c.expert_width, c.experts);
    let s_y1 = x.p.s.y1.clone();
    x.o.relu2_back(&At::of(s_y1), &b.d_y1r, &b.du1, pairs * c.expert_width);
    let fc1 = raw(&w.fc1);
    let du1 = b.du1.clone();
    let s_offsets = x.p.s.offsets.clone();
    x.o.experts(&du1, [&fc1[0], &fc1[1], &fc1[2]], &s_offsets, &b.dxp, pairs, c.expert_width, c.hidden, c.experts);
    let s_inv = x.p.s.inv.clone();
    let dxp = b.dxp.clone();
    x.o.pairs_out(&s_inv, &dxp, &b.dx, rows, c.hidden, c.top_k);
    let (s_logits, s_ids, s_xr) = (
        x.p.s.logits.clone(),
        x.p.s.ids.clone(),
        x.p.s.xr.clone(),
    );
    let gate = prefill::tensor_at(&w.gate);
    x.o.route_back(&s_logits, &s_ids, &s_xr, &b.g, &gate, &b.dx, rows, c.experts, c.top_k, c.hidden, c.routed_scaling);
}

/// The Mamba-2 layer: out_proj and its change, the gated norm, the
/// scan, dt, the conv, in_proj (upstream train_back.zig:116 mamba).
pub fn mamba(x: &mut Layer, b: &mut Bufs, i: usize) {
    let c = x.c;
    let rows = x.rows;
    let m = match &x.p.layers[i] {
        prefill::Layer::Mamba(m) => m,
        _ => unreachable!("the layer kinds agree"),
    };
    let lin = match &x.w.layers[i] {
        weights::Layer::Mamba(l) => l,
        _ => unreachable!("the layer kinds agree"),
    };
    let norm = prefill::tensor_at(&lin.norm);
    let shape = Shape {
        rows: rows as u32,
        heads: c.mamba_heads as u32,
        dh: c.mamba_head_dim as u32,
        groups: c.groups as u32,
        n: c.state as u32,
        inner: c.inner() as u32,
        conv: c.conv_dim() as u32,
        proj: c.proj_dim() as u32,
    };
    let h = c.mamba_heads;
    let (s_g, dyn_) = (b.g.clone(), b.dyn_.clone());
    x.o
        .product(&s_g, [&m.out_proj[0], &m.out_proj[1], &m.out_proj[2]], &dyn_, rows, c.hidden, c.inner(), false);
    if let Some(r) = &lin.slide {
        x.o.rest_back(&s_g, r, &dyn_, rows, c.hidden, c.inner());
    }
    if x.ad.rank > 0 {
        let s_ya = x.p.s.ya.clone();
        x.o.adapter_back(&x.ad, &x.gb, x.first, &b.dxa, &s_ya, &b.g, &dyn_, rows);
    }
    let (s_proj, s_act) = (x.p.s.proj.clone(), x.p.s.act.clone());
    {
        let o = &mut x.o;
        o.mixer(
            "tf_train_dt",
            &[At::of(s_proj.clone()), m.dt_bias.clone(), At::of(b.dt.clone())],
            &shape,
            [h, rows, 1],
            [64, 1, 1],
        );
        o.mixer(
            "tf_train_ssm_fwd",
            &[
                At::of(s_act.clone()),
                At::of(b.dt.clone()),
                m.a.clone(),
                m.d.clone(),
                At::of(b.ytot.clone()),
                At::of(b.ckpt.clone()),
            ],
            &shape,
            [1024 * h, 1, 1],
            [1024, 1, 1],
        );
        o.mixer2(
            "tf_train_gate_back",
            &[
                At::of(b.ytot.clone()),
                At::of(s_proj.clone()),
                norm.clone(),
                At::of(b.dyn_.clone()),
                At::of(b.dytot.clone()),
                At::of(b.dproj.clone()),
            ],
            &shape,
            &c.eps,
            [256 * c.groups, rows, 1],
            [256, 1, 1],
        );
        o.mixer(
            "tf_train_ssm_back",
            &[
                At::of(s_act.clone()),
                At::of(b.dt.clone()),
                m.a.clone(),
                m.d.clone(),
                At::of(b.dytot.clone()),
                At::of(b.ckpt.clone()),
                At::of(b.states.clone()),
                At::of(b.dact.clone()),
                At::of(b.dbp.clone()),
                At::of(b.dcp.clone()),
                At::of(b.ddt.clone()),
            ],
            &shape,
            [1024 * h, 1, 1],
            [1024, 1, 1],
        );
        o.mixer(
            "tf_train_ssm_bc",
            &[
                At::of(b.dbp.clone()),
                At::of(b.dcp.clone()),
                At::of(b.dact.clone()),
            ],
            &shape,
            [c.state, c.groups, rows],
            [128, 1, 1],
        );
        o.mixer2(
            "tf_train_conv_back",
            &[
                At::of(b.dact.clone()),
                At::of(x.p.s.conv.clone()),
                m.conv_w.clone(),
                m.conv_b.clone(),
                At::of(b.dproj.clone()),
            ],
            &shape,
            &(c.conv_kernel as u32),
            [c.conv_dim(), rows, 1],
            [256, 1, 1],
        );
        o.mixer(
            "tf_train_dt_back",
            &[
                At::of(s_proj.clone()),
                m.dt_bias.clone(),
                At::of(b.ddt.clone()),
                At::of(b.dproj.clone()),
            ],
            &shape,
            [h, rows, 1],
            [64, 1, 1],
        );
    }
    let s_proj_b = x.p.s.proj.clone();
    x.o.product(&b.dproj, [&m.in_proj[0], &m.in_proj[1], &m.in_proj[2]], &b.dx, rows, c.proj_dim(), c.hidden, false);
    let _ = s_proj_b;
}

/// The attention layer: o_proj and its change, causal softmax attention
/// with shared kv heads, q, k and v (upstream train_back.zig:145
/// attention).
pub fn attention(x: &mut Layer, b: &mut Bufs, i: usize) {
    let c = x.c;
    let rows = x.rows;
    let a = match &x.p.layers[i] {
        prefill::Layer::Attention(a) => a,
        _ => unreachable!("the layer kinds agree"),
    };
    let lin = match &x.w.layers[i] {
        weights::Layer::Attention(l) => l,
        _ => unreachable!("the layer kinds agree"),
    };
    let qw = c.heads * c.head_dim;
    let kw = c.kv_heads * c.head_dim;
    let s_x = x.p.s.x.clone();
    let s_parts = x.p.s.parts.clone();
    {
        let (bq, bk, bv) = (At::of(b.q.clone()), At::of(b.k.clone()), At::of(b.v.clone()));
        let x_at = At::of(s_x.clone());
        let parts_at = At::of(s_parts.clone());
        // upstream: `const l: pl.Launch = .{ .k = x.p.k, .e = o.e }` —
        // the ops' encoder through the raw pointer (the ops alive
        // through the walk).
        let mut l = Launch {
            k: x.p.k,
            e: x.o.enc(),
        };
        l.qmm(&x_at, [&a.q[0], &a.q[1], &a.q[2]], &bq, &parts_at, rows, qw, c.hidden);
        l.qmm(&x_at, [&a.k[0], &a.k[1], &a.k[2]], &bk, &parts_at, rows, kw, c.hidden);
        l.qmm(&x_at, [&a.v[0], &a.v[1], &a.v[2]], &bv, &parts_at, rows, kw, c.hidden);
    }
    let s_g = b.g.clone();
    x.o
        .product(&s_g, [&a.o[0], &a.o[1], &a.o[2]], &b.d_o, rows, c.hidden, qw, false);
    if let Some(r) = &lin.slide {
        x.o.rest_back(&s_g, r, &b.d_o, rows, c.hidden, qw);
    }
    if x.ad.rank > 0 {
        let s_ya = x.p.s.ya.clone();
        x.o.adapter_back(&x.ad, &x.gb, x.first, &b.dxa, &s_ya, &b.g, &b.d_o, rows);
    }
    let heads = ops::Heads {
        rows: rows as u32,
        heads: c.heads as u32,
        kv_heads: c.kv_heads as u32,
        dim: c.head_dim as u32,
        scale: (1.0 / (c.head_dim as f64).sqrt()) as f32,
    };
    {
        let o = &mut x.o;
        o.mixer(
            "tf_train_attn_q",
            &[
                At::of(b.q.clone()),
                At::of(b.k.clone()),
                At::of(b.v.clone()),
                At::of(b.d_o.clone()),
                At::of(b.probs.clone()),
                At::of(b.dscores.clone()),
                At::of(b.dq.clone()),
            ],
            &heads,
            [256 * c.heads, rows, 1],
            [256, 1, 1],
        );
        o.mixer(
            "tf_train_attn_kv",
            &[
                At::of(b.q.clone()),
                At::of(b.d_o.clone()),
                At::of(b.probs.clone()),
                At::of(b.dscores.clone()),
                At::of(b.dk.clone()),
                At::of(b.dv.clone()),
            ],
            &heads,
            [c.head_dim * c.kv_heads, rows, 1],
            [c.head_dim, 1, 1],
        );
    }
    x.o
        .product(&b.dq, [&a.q[0], &a.q[1], &a.q[2]], &b.dx, rows, qw, c.hidden, false);
    x.o
        .product(&b.dk, [&a.k[0], &a.k[1], &a.k[2]], &b.dx, rows, kw, c.hidden, true);
    x.o
        .product(&b.dv, [&a.v[0], &a.v[1], &a.v[2]], &b.dx, rows, kw, c.hidden, true);
}

// the launch form the Ops carries (the port's Ops holds the encoder;
// the launches ride it per batch)

