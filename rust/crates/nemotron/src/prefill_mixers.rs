//! A prompt chunk's Mamba, attention and MoE mixers:
//! prefill_forward.py's launches, states and KV rows written in place.
//!
//! Port of `zig/src/families/nemotron/prefill_mixers.zig` (200 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::Buffer;

use crate::layers;
use crate::prefill::{self, At, Chunk};
use crate::weights::{Attention as WAttention, Mamba as WMamba, Moe as WMoe};

/// mlx_lm's Mamba2 mixer over the chunk's normed rows (s.x) into s.out;
/// conv and SSM states into the fresh slot (upstream prefill_mixers.zig
/// :13 mamba).
pub fn mamba(x: &mut Chunk, m: &prefill::Mamba, lin: &WMamba, index: usize) {
    let c = &x.p.c;
    let l_rows = x.rows;
    let h = c.mamba_heads;
    let dh = c.mamba_head_dim;
    let g = c.groups;
    let n = c.state;
    let inner = h * dh;
    let cc = c.conv_dim();
    let p_dim = c.proj_dim();
    let taps = c.conv_kernel;
    let conv_bytes = (taps - 1) * cc * 2;
    let ssm_bytes = h * dh * n * 4;
    // the chunk's shared handles, copied out before the encoder reborrows
    let carries = x.carries();
    let slot = x.cache.slot as usize;
    let fresh = x.fresh;
    let pool_conv = x.pool.conv[index].clone();
    let pool_ssm = x.pool.ssm[index].clone();
    let s_x = x.p.s.x.clone();
    let s_proj_b = x.p.s.proj.clone();
    let proj = At::of(s_proj_b.clone());
    let act = At::of(x.p.s.act.clone());
    let dta = At::of(x.p.s.dta.clone());
    let dtx = At::of(x.p.s.dtx.clone());
    let ya = At::of(x.p.s.ya.clone());
    let yb = At::of(x.p.s.yb.clone());
    x.linear("in", "xsum_2688", &lin.in_proj, &m.in_proj, &s_x, &s_proj_b);
    let conv_in = At::of(pool_conv.clone()).plus(slot * conv_bytes);
    {
        let pad_at = At::of(x.p.s.pad.clone());
        let conv_at = At::of(x.p.s.conv.clone());
        let dt_at = At::of(x.p.s.dt.clone());
        let mut l = x.launch();
        l.glue(
            "conv_pack_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[proj, conv_in],
            &[l_rows, cc, p_dim, inner, usize::from(carries)],
            std::slice::from_ref(&pad_at),
            [cc, l_rows + taps - 1, 1],
            [256, 1, 1],
        );
        l.conv(&pad_at, &m.conv_w, &conv_at, l_rows, cc, taps);
        l.glue(
            "conv_act_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[conv_at, m.conv_b.clone()],
            &[l_rows * cc, cc],
            std::slice::from_ref(&act),
            [l_rows * cc, 1, 1],
            [256, 1, 1],
        );
        l.glue(
            "conv_keep_bfloat16_t_int32_t_bfloat16_t",
            &[pad_at],
            &[l_rows, cc],
            &[At::of(pool_conv).plus((fresh as usize) * conv_bytes)],
            [cc, taps - 1, 1],
            [256, 1, 1],
        );
        l.glue(
            "mamba_dt_bfloat16_t_bfloat16_t_float_bfloat16_t_int32_t_float_float_float",
            &[
                At::of(s_proj_b.clone()),
                m.dt_bias.clone(),
                m.a.clone(),
                act.clone(),
            ],
            &[l_rows, p_dim, inner + cc, cc, h, dh],
            &[dt_at, dta.clone(), dtx.clone()],
            [h * dh, l_rows, 1],
            [256, 1, 1],
        );
    }

    // SSD steps of 256 rows; a state carries into a step after the
    // stream's earlier rows or this chunk's earlier steps
    let mut old: Option<At> = if carries {
        Some(At::of(pool_ssm.clone()).plus(slot * ssm_bytes))
    } else {
        None
    };
    let mut at = 0usize;
    let mut flip = false;
    {
        let segin = At::of(x.p.s.segin.clone());
        let seg = At::of(x.p.s.seg.clone());
        let sur2 = At::of(x.p.s.sur.clone());
        let cs = At::of(x.p.s.cs.clone());
        let e_buf = At::of(x.p.s.e.clone());
        let cf = At::of(x.p.s.cf.clone());
        let nxt = At::of(x.p.s.nxt.clone());
        let prev_buf = At::of(x.p.s.prev.clone());
        let ssm_a = At::of(x.p.s.ssm_a.clone());
        let ssm_b = At::of(x.p.s.ssm_b.clone());
        let cb0 = At::of(x.p.s.cb.clone());
        let sur0 = At::of(x.p.s.sur.clone());
        let last0 = At::of(x.p.s.last.clone());
        let y = At::of(x.p.s.y.clone());
        let bh0 = At::of(x.p.s.bh.clone());
        let dd0 = At::of(x.p.s.dd.clone());
        let act_b = act.b.clone();
        let mut l = x.launch();
        while at < l_rows {
            let r = prefill::SSD_STEP.min(l_rows - at);
            let state = if at + r == l_rows {
                At::of(pool_ssm.clone()).plus((fresh as usize) * ssm_bytes)
            } else if flip {
                ssm_b.clone()
            } else {
                ssm_a.clone()
            };
            flip = !flip;
            let cb = cb0.clone();
            let sur = sur0.clone();
            let last = last0.clone();
            let bh = bh0.clone();
            let dd = dd0.clone();
            l.gemm(
                false, &act, &act, &cb, r, r, n, cc, cc, false, true, g, [n, n],
                [at * cc + inner + g * n, at * cc + inner],
            );
            l.glue(
                "segsum_in_float_int32_t_float",
                std::slice::from_ref(&dta),
                &[at, r, h],
                std::slice::from_ref(&segin),
                [r, r, h],
                [32, 8, 1],
            );
            l.scan(&segin, &seg, h, r, r, 0);
            l.glue(
                "ssd_decay_float_bfloat16_t_int32_t_float_float",
                &[seg.clone(), cb],
                &[r, h, g],
                &[sur2.clone(), last.clone()],
                [r, r, h],
                [32, 8, 1],
            );
            l.gemm(
                true, &sur, &dtx, &y, r, dh, r, r, h * dh, false, false, h, [r * r, dh],
                [0, at * h * dh],
            );
            l.glue(
                "ssd_b_heads_bfloat16_t_int32_t_float",
                std::slice::from_ref(&At::of(act_b.clone())),
                &[at, r, cc, inner, h, g, n],
                std::slice::from_ref(&bh),
                [r, n, h],
                [32, 8, 1],
            );
            l.glue(
                "ssd_dtx_decay_float_float_int32_t_float",
                &[dtx.clone(), last],
                &[at, r, h, dh],
                std::slice::from_ref(&dd),
                [h * dh, r, 1],
                [256, 1, 1],
            );
            let dst = if old.is_some() {
                nxt.clone()
            } else {
                state.clone()
            };
            l.gemm(
                true,
                &dd.clone(),
                &bh.clone(),
                &dst,
                dh,
                n,
                r,
                h * dh,
                r,
                true,
                true,
                h,
                [dh, n * r],
                [0, 0],
            );
            let mut e = y.clone();
            let mut prev = y.clone();
            if let Some(o) = &old {
                e = e_buf.clone();
                prev = prev_buf.clone();
                l.scan(&dta, &cs, 1, r, h, at * h);
                l.glue(
                    "exp_f32_float_int32_t_float",
                    std::slice::from_ref(&cs),
                    &[r * h],
                    std::slice::from_ref(&e),
                    [r * h, 1, 1],
                    [256, 1, 1],
                );
                l.glue(
                    "ssd_c_f32_bfloat16_t_int32_t_float",
                    std::slice::from_ref(&At::of(act_b.clone())),
                    &[at, r, cc, inner + g * n, g * n],
                    std::slice::from_ref(&cf),
                    [g * n, r, 1],
                    [256, 1, 1],
                );
                l.gemv(o, &cf, &prev, r, g, h, dh, n);
                l.glue(
                    "ssd_state_carry_float_float_float_int32_t_float",
                    &[nxt.clone(), e.clone(), o.clone()],
                    &[r, h, dh * n],
                    std::slice::from_ref(&state),
                    [h * dh * n, 1, 1],
                    [256, 1, 1],
                );
            }
            l.glue(
                "ssd_y_out_float_float_float_bfloat16_t_int32_t_bfloat16_t",
                &[y.clone(), e, prev, At::of(s_proj_b.clone())],
                &[at, r, h, dh, usize::from(old.is_some()), l_rows, 0],
                std::slice::from_ref(&ya),
                [inner, r, 1],
                [256, 1, 1],
            );
            old = Some(state);
            at += prefill::SSD_STEP;
        }
    }

    let ya_b = ya.b.clone();
    let yb_b = yb.b.clone();
    {
        let mut l = x.launch();
        l.glue(
            "mamba_skip_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[ya.clone(), act.clone(), m.d.clone()],
            &[l_rows, cc, h, dh],
            std::slice::from_ref(&yb),
            [inner, l_rows, 1],
            [256, 1, 1],
        );
        l.glue(
            "mamba_gate_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[At::of(s_proj_b.clone()), yb],
            &[l_rows, inner, p_dim],
            std::slice::from_ref(&ya),
            [inner, l_rows, 1],
            [256, 1, 1],
        );
    }
    let ones = x.p.ones.clone();
    x.rms(&ya_b, &At::of(ones), inner / g, l_rows * g, &yb_b);
    {
        let mut l = x.launch();
        l.glue(
            "scale_cols_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            &[At::of(yb_b.clone()), crate::prefill::tensor_at(&lin.norm)],
            &[l_rows * inner, inner],
            std::slice::from_ref(&ya),
            [l_rows * inner, 1, 1],
            [256, 1, 1],
        );
    }
    let s_out = x.p.s.out.clone();
    x.linear("out", "xsum_4096", &lin.out_proj, &m.out_proj, &ya_b, &s_out);
    if let Some(r) = &lin.slide {
        layers::rest(&x.f, unsafe { &mut *x.e }, r, &ya_b, &s_out, l_rows, inner);
    }
    if let Some(ad) = &lin.adapter {
        layers::adapt(&x.f, unsafe { &mut *x.e }, ad, &ya_b, &s_out, l_rows);
    }
}

/// Causal attention of the chunk's rows on the stream's KV rows (the
/// chunk's own written first) into s.out (upstream prefill_mixers.zig
/// :90 attention).
pub fn attention(x: &mut Chunk, a: &prefill::Attention, lin: &WAttention, index: usize) {
    let c = &x.p.c;
    let l_rows = x.rows;
    let d = c.head_dim;
    let row = c.heads * d;
    // the chunk's shared handles, copied out before the encoder reborrows
    let kv = x.cache.kv[index].clone();
    let cap = kv.capacity;
    let carries_len = x.cache.len;
    let qkv = At::of(x.p.s.qkv.clone());
    let s_x = x.p.s.x.clone();
    let s_qkv_b = x.p.s.qkv.clone();
    let mut q_row = row;
    if l_rows <= prefill::LANE_ROWS {
        // lane_qmm's q, k and v columns stacked in one call: a column's
        // bits follow only K and its K slices
        let xs = x.p.s.xs.clone();
        x.f.xsum(unsafe { &mut *x.e }, "xsum_2688", c.hidden, &s_x, 0, &xs, l_rows);
        x.f.coop(unsafe { &mut *x.e }, "qkv", &lin.qkv, &s_x, 0, &xs, &s_qkv_b, l_rows);
        let e = &mut *unsafe { &mut *x.e };
        e.pipe(x.f.k.get("tf_kv_write"));
        e.buf(&s_qkv_b, 0, 0);
        e.buf(&kv.k, 0, 1);
        e.buf(&kv.v, 0, 2);
        e.bytes(
            &[c.qkv_dim() as u32, row as u32, cap as u32, carries_len as u32],
            3,
        );
        e.run([d, c.kv_heads, l_rows], [d, 1, 1]);
        q_row = c.qkv_dim();
    } else {
        let kv_row = c.kv_heads * d;
        let k_at = qkv.plus(l_rows * row * 2);
        let v_at = k_at.plus(l_rows * kv_row * 2);
        let parts = At::of(x.p.s.parts.clone());
        let mut l = x.launch();
        l.qmm(&At::of(s_x.clone()), [&a.q[0], &a.q[1], &a.q[2]], &qkv, &parts, l_rows, row, c.hidden);
        l.qmm(&At::of(s_x.clone()), [&a.k[0], &a.k[1], &a.k[2]], &k_at, &parts, l_rows, kv_row, c.hidden);
        l.qmm(&At::of(s_x.clone()), [&a.v[0], &a.v[1], &a.v[2]], &v_at, &parts, l_rows, kv_row, c.hidden);
        for (src, dst) in [(&k_at, At::of(kv.k.clone())), (&v_at, At::of(kv.v.clone()))] {
            l.glue(
                "kv_put_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
                &[src.clone(), src.clone()],
                &[l_rows, c.kv_heads, d, cap, carries_len, cap, 0],
                &[dst],
                [d, l_rows, c.kv_heads],
                [128, 2, 1],
            );
        }
    }
    let kvh = c.kv_heads * cap * d;
    let strides = [
        l_rows * q_row, d, q_row, kvh, cap * d, d, kvh, cap * d, d, l_rows * row, d, row,
    ];
    let scale: f32 = (d as f64).powf(-0.5) as f32;
    {
        let qkv_at = At::of(qkv.b.clone());
        let k_at = At::of(kv.k.clone());
        let v_at2 = At::of(kv.v.clone());
        let ya_at = At::of(x.p.s.ya.clone());
        let mut l = x.launch();
        l.attention(
            &qkv_at,
            &k_at,
            &v_at2,
            &ya_at,
            l_rows,
            carries_len + l_rows,
            c.heads,
            c.kv_heads,
            strides,
            scale,
        );
    }
    let s_ya = x.p.s.ya.clone();
    let s_out = x.p.s.out.clone();
    x.linear("out", "xsum_4096", &lin.o_proj, &a.o, &s_ya, &s_out);
    if let Some(r) = &lin.slide {
        layers::rest(&x.f, unsafe { &mut *x.e }, r, &s_ya, &s_out, l_rows, row);
    }
    if let Some(ad) = &lin.adapter {
        layers::adapt(&x.f, unsafe { &mut *x.e }, ad, &s_ya, &s_out, l_rows);
    }
}

/// The routed experts (a counting sort by expert, then MLX's gather
/// matmuls) plus the shared expert, into s.out (upstream
/// prefill_mixers.zig:134 moe).
pub fn moe(x: &mut Chunk, m: &prefill::Moe, w: &WMoe) {
    let c = &x.p.c;
    let l_rows = x.rows;
    let d = c.hidden;
    let k = c.top_k;
    let experts = c.experts;
    let width = c.expert_width;
    let n = l_rows * k;
    // the chunk's shared handles, copied out before the encoder reborrows
    let order = At::of(x.p.s.order.clone());
    let s_x = x.p.s.x.clone();
    let s_logits = x.p.s.logits.clone();
    let s_parts = At::of(x.p.s.parts.clone());
    let gate_bias = crate::prefill::tensor_at(&w.gate_bias);
    let fc1 = [
        crate::prefill::tensor_at(&w.fc1[0]),
        crate::prefill::tensor_at(&w.fc1[1]),
        crate::prefill::tensor_at(&w.fc1[2]),
    ];
    let fc2 = [
        crate::prefill::tensor_at(&w.fc2[0]),
        crate::prefill::tensor_at(&w.fc2[1]),
        crate::prefill::tensor_at(&w.fc2[2]),
    ];
    {
        let mut l = x.launch();
        l.matmul_nt(
            &At::of(s_x.clone()),
            &crate::prefill::tensor_at(&w.gate),
            &s_parts,
            &At::of(s_logits.clone()),
            l_rows,
            experts,
            d,
        );
    }
    {
        let e = &mut *unsafe { &mut *x.e };
        e.pipe(x.p.k.get("tf_route_topk"));
        e.buf(&s_logits, 0, 0);
        e.buf(&gate_bias.b, gate_bias.off, 1);
        e.bytes(&[1e-20f32, c.routed_scaling], 2);
        e.bytes(&[experts as i32, k as i32], 3);
        e.buf(&x.p.s.ids, 0, 4);
        e.buf(&x.p.s.wt, 0, 5);
        e.run([128, l_rows, 1], [128, 1, 1]);
    }
    let blocks = n.div_ceil(256);
    // the scratch handles the batches read, hoisted before each launch
    let ids_at = At::of(x.p.s.ids.clone());
    let counts_at = At::of(x.p.s.counts.clone());
    let starts_at = At::of(x.p.s.starts.clone());
    let offsets_at = At::of(x.p.s.offsets.clone());
    let sorted_at = At::of(x.p.s.sorted.clone());
    let xr_at = At::of(x.p.s.xr.clone());
    let y1_at = At::of(x.p.s.y1.clone());
    let y1r_at = At::of(x.p.s.y1r.clone());
    let y2_at = At::of(x.p.s.y2.clone());
    let xids_at = At::of(x.p.s.xids.clone());
    let rowids_at = At::of(x.p.s.rowids.clone());
    let inv_at = At::of(x.p.s.inv.clone());
    if n >= 16 && n / experts >= 4 {
        {
            let mut l = x.launch();
            l.glue(
                "sort_count_uint32_t_int32_t_int32_t",
                std::slice::from_ref(&ids_at),
                &[n, experts],
                std::slice::from_ref(&counts_at),
                [blocks * 256, 1, 1],
                [256, 1, 1],
            );
            l.glue(
                "sort_starts_int32_t_int32_t_int32_t_int32_t",
                std::slice::from_ref(&counts_at),
                &[n, experts],
                &[starts_at.clone(), offsets_at.clone()],
                [experts, 1, 1],
                [experts, 1, 1],
            );
            l.glue(
                "sort_place_uint32_t_int32_t_int32_t_uint32_t_uint32_t",
                &[ids_at.clone(), starts_at.clone()],
                &[n, experts],
                &[order.clone(), sorted_at.clone()],
                [blocks * 256, 1, 1],
                [256, 1, 1],
            );
            l.glue(
                "rows_take_bfloat16_t_uint32_t_int32_t_bfloat16_t",
                &[At::of(s_x.clone()), order.clone()],
                &[n, d, k],
                std::slice::from_ref(&xr_at),
                [d, n, 1],
                [256, 1, 1],
            );
            l.gather_qmm(
                &xr_at.clone(),
                [&fc1[0], &fc1[1], &fc1[2]],
                &offsets_at.clone(),
                &y1_at.clone(),
                n,
                width,
                d,
                experts,
            );
        }
        x.relu2(&x.p.s.y1, n * width, &x.p.s.y1r);
        {
            let mut l = x.launch();
            l.gather_qmm(
                &y1r_at.clone(),
                [&fc2[0], &fc2[1], &fc2[2]],
                &offsets_at.clone(),
                &y2_at.clone(),
                n,
                d,
                width,
                experts,
            );
        }
    } else {
        {
            let mut l = x.launch();
            l.glue(
                "rows_of_uint32_t_int32_t_uint32_t",
                std::slice::from_ref(&order),
                &[n, k],
                std::slice::from_ref(&xids_at),
                [n, 1, 1],
                [256, 1, 1],
            );
            l.glue(
                "rows_of_uint32_t_int32_t_uint32_t",
                std::slice::from_ref(&order),
                &[n, 0],
                std::slice::from_ref(&rowids_at),
                [n, 1, 1],
                [256, 1, 1],
            );
        }
        gather_qmv(x, &fc1, &s_x, &x.p.s.xids, d, width, n, &x.p.s.y1);
        x.relu2(&x.p.s.y1, n * width, &x.p.s.y1r);
        gather_qmv(x, &fc2, &x.p.s.y1r, &x.p.s.rowids, width, d, n, &x.p.s.y2);
    }
    {
        let mut l = x.launch();
        l.glue(
            "sort_inverse_uint32_t_int32_t_uint32_t",
            std::slice::from_ref(&order),
            &[n],
            std::slice::from_ref(&inv_at),
            [n, 1, 1],
            [256, 1, 1],
        );
        l.glue(
            "rows_take_bfloat16_t_uint32_t_int32_t_bfloat16_t",
            &[y2_at.clone(), inv_at.clone()],
            &[n, d, 1],
            std::slice::from_ref(&xr_at),
            [d, n, 1],
            [256, 1, 1],
        );
    }
    {
        let e = &mut *unsafe { &mut *x.e };
        e.pipe(x.p.k.get("tf_moe_combine_rows"));
        e.buf(&x.p.s.xr, 0, 0);
        e.buf(&x.p.s.wt, 0, 1);
        e.bytes(&[k as i32, d as i32], 2);
        e.buf(&x.p.s.out, 0, 3);
        e.run([d, l_rows, 1], [256, 1, 1]);
    }
    let s_up = x.p.s.up.clone();
    x.linear("up", "xsum_2688", &w.shared_up, &m.up, &s_x, &s_up);
    x.relu2(&s_up, l_rows * c.shared_width, &x.p.s.upr);
    let s_sh = x.p.s.sh.clone();
    x.linear(
        "down",
        "xsum_3712",
        &w.shared_down,
        &m.down,
        &x.p.s.upr,
        &s_sh,
    );
    if let Some(r) = &w.slide {
        layers::rest(&x.f, unsafe { &mut *x.e }, r, &x.p.s.upr, &s_sh, l_rows, c.shared_width);
    }
    if let Some(ad) = &w.adapter {
        layers::adapt(&x.f, unsafe { &mut *x.e }, ad, &x.p.s.upr, &s_sh, l_rows);
    }
    x.add(&x.p.s.out, &s_sh, l_rows * d, &x.p.s.out);
}

/// Each sorted pair's row of `rows` (by `xids`) times its expert's
/// 4-bit W^T: tf_gather_qmv_b4_g64 into y [n, N] (upstream
/// prefill_mixers.zig:190 gatherQmv).
#[allow(clippy::too_many_arguments)]
fn gather_qmv(
    x: &mut Chunk,
    fc: &[At; 3],
    rows: &Buffer,
    xids: &Buffer,
    k: usize,
    n_out: usize,
    n: usize,
    y: &Buffer,
) {
    let e = &mut *unsafe { &mut *x.e };
    e.pipe(x.p.k.get("tf_gather_qmv_b4_g64"));
    for (i, t) in fc.iter().enumerate() {
        e.buf(&t.b, t.off, i);
    }
    e.buf(rows, 0, 3);
    e.buf(&x.p.s.sorted, 0, 4);
    e.buf(xids, 0, 5);
    e.bytes(&[k as i32, n_out as i32], 6);
    e.buf(y, 0, 7);
    e.run([32, n_out / 8 * 2, n], [32, 2, 1]);
}
