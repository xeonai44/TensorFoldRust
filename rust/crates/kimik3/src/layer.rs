//! One decoder layer on a round: attention residual + norm, KDA or MLA,
//! attention residual + norm, dense or MoE.
//!
//! Port of `zig/src/families/kimi_k3/layer.zig` (129 lines) — the layer's
//! walks over the round scratch. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::Encoder;

use crate::config::Config;
use crate::experts::Experts;
use crate::kernels;
use crate::round::Scratch;
use crate::state::State;
use crate::store::Ref;
use crate::weights::{Dense, Head, Kda, Layer, Mla, Moe};

/// The layer walk's context (upstream layer.zig:11  Ctx).
pub struct Ctx<'a> {
    pub k: &'a crate::kernels::Kernels,
    pub c: &'a Config,
    pub sc: &'a mut Scratch,
    pub st: &'a State,
    pub experts: &'a mut dyn Experts,
}

#[allow(clippy::too_many_arguments)] // upstream rows' own shape
fn rows(
    x: &mut Ctx<'_>,
    e: &Encoder<'_>,
    in_: &Ref,
    w: &Ref,
    out: &Ref,
    k: u32,
    n: u32,
    x_stride: u32,
    y_stride: u32,
) {
    x.k.rows(
        e,
        in_,
        w,
        out,
        &x.sc.ref_of(&x.sc.part),
        false,
        &kernels::RowsArgs {
            k,
            n,
            rows: x.sc.rows,
            x_stride,
            y_stride,
            ..kernels::RowsArgs::default()
        },
    );
}

/// The residual step before attention (`pre`) or before the MLP, ending in
/// that sublayer's normed input (xin) (upstream layer.zig:19  residual).
pub fn residual(x: &mut Ctx<'_>, e: &Encoder<'_>, i: u32, w: &Layer, pre: bool) {
    let c = x.c;
    let boundary = i % c.block == 0;
    let mut flags: u32 = kernels::RES_DELTA | kernels::RES_PREFIX;
    if pre && i == 0 {
        flags = kernels::RES_PREFIX;
    }
    if pre && boundary {
        flags |= kernels::RES_APPEND;
    }
    if !pre && boundary {
        flags = kernels::RES_DELTA;
    }
    let blocks = if pre { c.blocks_before(i) } else { i / c.block + 1 };
    let nw = if pre { &w.sa_res_norm } else { &w.mlp_res_norm };
    let pw = if pre { &w.sa_res_proj } else { &w.mlp_res_proj };
    let norm = if pre { &w.in_norm } else { &w.post_norm };
    x.k.res_norm(
        e,
        &x.sc.ref_of(&x.sc.prefix),
        &x.sc.ref_of(&x.sc.delta),
        &x.sc.ref_of(&x.sc.blocks),
        &nw.ref_,
        &pw.ref_,
        &norm.ref_,
        &x.sc.ref_of(&x.sc.xin),
        &kernels::ResArgs {
            d: c.hidden,
            rows: x.sc.rows,
            blocks,
            flags,
            eps: c.eps,
        },
    );
}

/// The KDA walk (upstream layer.zig:32  kda).
pub fn kda(x: &mut Ctx<'_>, e: &Encoder<'_>, i: u32, w: &Kda) {
    let c = x.c;
    let h = c.hidden;
    let width = c.kda_width();
    let xin = x.sc.ref_of(&x.sc.xin);
    for (j, t) in [&w.q, &w.k, &w.v].into_iter().enumerate() {
        rows(
            x,
            e,
            &xin,
            &t.ref_,
            &x.sc.ref_of(&x.sc.proj).at(j * width as usize * 2),
            h,
            width,
            h,
            3 * width,
        );
    }
    rows(
        x,
        e,
        &xin,
        &w.fa.ref_,
        &x.sc.ref_of(&x.sc.fa),
        h,
        c.kda_dim,
        h,
        c.kda_dim,
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.fa),
        &w.fb.ref_,
        &x.sc.ref_of(&x.sc.f),
        c.kda_dim,
        width,
        c.kda_dim,
        width,
    );
    rows(
        x,
        e,
        &xin,
        &w.b.ref_,
        &x.sc.ref_of(&x.sc.braw),
        h,
        c.kda_heads,
        h,
        c.kda_heads,
    );
    rows(x, e, &xin, &w.g.ref_, &x.sc.ref_of(&x.sc.g2), h, width, h, width);
    let kw = kernels::KdaWeights {
        conv_q: kernels::addr(&w.conv_q.ref_),
        conv_k: kernels::addr(&w.conv_k.ref_),
        conv_v: kernels::addr(&w.conv_v.ref_),
        a_log: kernels::addr(&w.a_log.ref_),
        dt_bias: kernels::addr(&w.dt_bias.ref_),
        o_norm: kernels::addr(&w.o_norm.ref_),
    };
    x.k.kda_round(
        e,
        &x.sc.ref_of(&x.sc.proj),
        &x.sc.ref_of(&x.sc.f),
        &x.sc.ref_of(&x.sc.braw),
        &x.sc.ref_of(&x.sc.g2),
        &x.sc.ref_of(&x.sc.y),
        &x.sc.ref_of(&x.sc.kseg),
        x.sc.nseg,
        &x.st.kda_state(i),
        &kw,
        &kernels::KdaArgs {
            heads: c.kda_heads,
            head0: 0,
            proj_stride: 3 * width,
            gate_stride: width,
            out_stride: width,
            log_rows: x.st.limits.log_rows,
            lower_bound: c.lower_bound,
            eps: c.eps,
        },
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.y),
        &w.o.ref_,
        &x.sc.ref_of(&x.sc.delta),
        width,
        h,
        width,
        h,
    );
}

/// The MLA walks' args (upstream layer.zig:54  mlaArgs).
pub fn mla_args(x: &Ctx<'_>, i: u32) -> kernels::MlaArgs {
    let c = x.c;
    kernels::MlaArgs {
        cache: x.st.mla_cache(i),
        slot_keys: x.st.limits.max_ctx,
        heads: c.mla_heads,
        head0: 0,
        rows: x.sc.rows,
        q_stride: c.mla_heads * c.q_head(),
        kv_stride: c.kv_lora + c.rope,
        gate_stride: c.mla_heads * c.v_dim,
        out_stride: c.mla_heads * c.v_dim,
        eps: c.eps,
        scale: 1.0 / (c.q_head() as f32).sqrt(),
    }
}

/// The MLA walk (upstream layer.zig:62  mla).
pub fn mla(x: &mut Ctx<'_>, e: &Encoder<'_>, i: u32, w: &Mla) {
    let c = x.c;
    let h = c.hidden;
    let xin = x.sc.ref_of(&x.sc.xin);
    let a = mla_args(x, i);
    let qw = c.mla_heads * c.q_head();
    let ow = c.mla_heads * c.v_dim;
    rows(
        x,
        e,
        &xin,
        &w.qa.ref_,
        &x.sc.ref_of(&x.sc.qa),
        h,
        c.q_lora,
        h,
        c.q_lora,
    );
    x.k.rms_norm(
        e,
        &x.sc.ref_of(&x.sc.qa),
        &w.qa_norm.ref_,
        &x.sc.ref_of(&x.sc.qan),
        x.sc.rows,
        &kernels::NormArgs {
            d: c.q_lora,
            x_stride: c.q_lora,
            y_stride: c.q_lora,
            eps: c.eps,
        },
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.qan),
        &w.qb.ref_,
        &x.sc.ref_of(&x.sc.q),
        c.q_lora,
        qw,
        c.q_lora,
        qw,
    );
    rows(
        x,
        e,
        &xin,
        &w.kva.ref_,
        &x.sc.ref_of(&x.sc.kv),
        h,
        c.kv_lora + c.rope,
        h,
        c.kv_lora + c.rope,
    );
    x.k.mla_cache(e, &x.sc.ref_of(&x.sc.kv), &w.kva_norm.ref_, &x.sc.ref_of(&x.sc.mrows), &a);
    x.k.mla_qlat(e, &x.sc.ref_of(&x.sc.q), &w.kvb.ref_, &x.sc.ref_of(&x.sc.qlat), &a);
    x.k.mla_attend(e, &x.sc.ref_of(&x.sc.q), &x.sc.ref_of(&x.sc.qlat), &x.sc.ref_of(&x.sc.mrows), &x.sc.ref_of(&x.sc.partial), &a);
    x.k.mla_merge(e, &x.sc.ref_of(&x.sc.partial), &x.sc.ref_of(&x.sc.mrows), &x.sc.ref_of(&x.sc.olat), &a);
    rows(x, e, &xin, &w.g.ref_, &x.sc.ref_of(&x.sc.g2), h, ow, h, ow);
    x.k.mla_uv(
        e,
        &x.sc.ref_of(&x.sc.olat),
        &w.kvb.ref_,
        &x.sc.ref_of(&x.sc.g2),
        &x.sc.ref_of(&x.sc.y),
        &a,
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.y),
        &w.o.ref_,
        &x.sc.ref_of(&x.sc.delta),
        ow,
        h,
        ow,
        h,
    );
}

/// The dense MLP (upstream layer.zig:83  dense).
pub fn dense(x: &mut Ctx<'_>, e: &Encoder<'_>, w: &Dense) {
    let c = x.c;
    x.k.glu(
        e,
        &x.sc.ref_of(&x.sc.xin),
        &w.gate.ref_,
        &w.up.ref_,
        &x.sc.ref_of(&x.sc.dact),
        &x.sc.ref_of(&x.sc.part),
        &kernels::RowsArgs {
            k: c.hidden,
            n: c.dense_inter,
            rows: x.sc.rows,
            x_stride: c.hidden,
            y_stride: c.dense_inter,
            beta: c.situ_beta,
            lin: c.situ_linear,
            ..kernels::RowsArgs::default()
        },
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.dact),
        &w.down.ref_,
        &x.sc.ref_of(&x.sc.delta),
        c.dense_inter,
        c.hidden,
        c.dense_inter,
        c.hidden,
    );
}

/// Latent MoE: router, the routed experts through `x.experts` (local or
/// remote), norm and up-projection, shared GLU (upstream layer.zig:89
/// moe).
pub fn moe(x: &mut Ctx<'_>, e: &Encoder<'_>, w: &Moe) -> Result<(), crate::store::Error> {
    let c = x.c;
    let h = c.hidden;
    let xin = x.sc.ref_of(&x.sc.xin);
    x.k.rows(
        e,
        &xin,
        &w.router.ref_,
        &x.sc.ref_of(&x.sc.rlogits),
        &x.sc.ref_of(&x.sc.part),
        true,
        &kernels::RowsArgs {
            k: h,
            n: c.experts,
            rows: x.sc.rows,
            x_stride: h,
            y_stride: c.experts,
            ..kernels::RowsArgs::default()
        },
    );
    x.k.route_topk(
        e,
        &x.sc.ref_of(&x.sc.rlogits),
        &w.bias.ref_,
        &x.sc.ref_of(&x.sc.tids),
        &x.sc.ref_of(&x.sc.tw),
        x.sc.rows,
        &kernels::RouteArgs {
            experts: c.experts,
            topk: c.topk,
        },
    );
    rows(
        x,
        e,
        &xin,
        &w.down.ref_,
        &x.sc.ref_of(&x.sc.lat),
        h,
        c.latent,
        h,
        c.latent,
    );
    x.experts.run(e, &w.table, x.sc)?;
    x.k.rms_norm(
        e,
        &x.sc.ref_of(&x.sc.ysum),
        &w.norm.ref_,
        &x.sc.ref_of(&x.sc.ynorm),
        x.sc.rows,
        &kernels::NormArgs {
            d: c.latent,
            x_stride: c.latent,
            y_stride: c.latent,
            eps: c.eps,
        },
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.ynorm),
        &w.up.ref_,
        &x.sc.ref_of(&x.sc.up),
        c.latent,
        h,
        c.latent,
        h,
    );
    x.k.glu(
        e,
        &xin,
        &w.sh_gate.ref_,
        &w.sh_up.ref_,
        &x.sc.ref_of(&x.sc.sact),
        &x.sc.ref_of(&x.sc.part),
        &kernels::RowsArgs {
            k: h,
            n: c.shared_inter,
            rows: x.sc.rows,
            x_stride: h,
            y_stride: c.shared_inter,
            beta: c.situ_beta,
            lin: c.situ_linear,
            ..kernels::RowsArgs::default()
        },
    );
    rows(
        x,
        e,
        &x.sc.ref_of(&x.sc.sact),
        &w.sh_down.ref_,
        &x.sc.ref_of(&x.sc.sh),
        c.shared_inter,
        h,
        c.shared_inter,
        h,
    );
    x.k.add(
        e,
        &x.sc.ref_of(&x.sc.up),
        &x.sc.ref_of(&x.sc.sh),
        &x.sc.ref_of(&x.sc.delta),
        x.sc.rows * h,
    );
    Ok(())
}

/// Layer i on the round: prefix, blocks and delta in the scratch carry the
/// residual stream between layers (upstream layer.zig:112  encode).
pub fn encode(x: &mut Ctx<'_>, e: &Encoder<'_>, i: u32, w: &Layer) -> Result<(), crate::store::Error> {
    residual(x, e, i, w, true);
    match &w.attn {
        crate::weights::Attn::Kda(a) => kda(x, e, i, a),
        crate::weights::Attn::Mla(a) => mla(x, e, i, a),
    }
    residual(x, e, i, w, false);
    match &w.mlp {
        crate::weights::Mlp::Dense(d) => dense(x, e, d),
        crate::weights::Mlp::Moe(m) => moe(x, e, m)?,
    }
    Ok(())
}

/// After the last layer: the output attention residual, the final norm and
/// the LM head's bf16 logits (upstream layer.zig:121  head).
pub fn head(x: &mut Ctx<'_>, e: &Encoder<'_>, h: &Head, layers: u32) {
    let c = x.c;
    x.k.res_norm(
        e,
        &x.sc.ref_of(&x.sc.prefix),
        &x.sc.ref_of(&x.sc.delta),
        &x.sc.ref_of(&x.sc.blocks),
        &h.res_norm.ref_,
        &h.res_proj.ref_,
        &h.norm.ref_,
        &x.sc.ref_of(&x.sc.xin),
        &kernels::ResArgs {
            d: c.hidden,
            rows: x.sc.rows,
            blocks: (layers - 1) / c.block + 1,
            flags: kernels::RES_DELTA | kernels::RES_PREFIX,
            eps: c.eps,
        },
    );
    x.k.rows(
        e,
        &x.sc.ref_of(&x.sc.xin),
        &h.lm_head.ref_,
        &x.sc.ref_of(&x.sc.logits),
        &x.sc.ref_of(&x.sc.part),
        false,
        &kernels::RowsArgs {
            k: c.hidden,
            n: c.vocab,
            rows: x.sc.rows,
            x_stride: c.hidden,
            y_stride: c.vocab,
            ..kernels::RowsArgs::default()
        },
    );
}
