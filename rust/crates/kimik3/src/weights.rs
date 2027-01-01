//! Kimi K3's weights by layer, resolved by checkpoint name with the dtype
//! and shape the config implies.
//!
//! Port of `zig/src/families/kimi_k3/weights.zig` (174 lines) — the specs,
//! the fetches, and the per-layer resolution over the shards. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Device, MTLResourceOptions};

use crate::config::{Config, Kind};
use crate::kernels::{addr, ExpertPtrs};
use crate::store::{DType, Error, Source, Tensor};

/// A KDA layer's tensors (upstream weights.zig:7  Kda).
#[derive(Clone)]
pub struct Kda {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub g: Tensor,
    pub o: Tensor,
    pub fa: Tensor,
    pub fb: Tensor,
    pub b: Tensor,
    pub conv_q: Tensor,
    pub conv_k: Tensor,
    pub conv_v: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub o_norm: Tensor,
}

/// An MLA layer's tensors (upstream weights.zig:8  Mla).
#[derive(Clone)]
pub struct Mla {
    pub qa: Tensor,
    pub qa_norm: Tensor,
    pub qb: Tensor,
    pub kva: Tensor,
    pub kva_norm: Tensor,
    pub kvb: Tensor,
    pub g: Tensor,
    pub o: Tensor,
}

/// A dense MLP's tensors (upstream weights.zig:9  Dense).
#[derive(Clone)]
pub struct Dense {
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

/// A latent MoE's tensors with the expert pointer table (upstream
/// weights.zig:10  Moe).
pub struct Moe {
    pub router: Tensor,
    pub bias: Tensor,
    pub down: Tensor,
    pub norm: Tensor,
    pub up: Tensor,
    pub sh_gate: Tensor,
    pub sh_up: Tensor,
    pub sh_down: Tensor,
    /// experts [first, last) by address
    pub table: tensorfold_metal::Buffer,
}

/// A layer's tensors (upstream weights.zig:12  Layer).
pub struct Layer {
    pub in_norm: Tensor,
    pub post_norm: Tensor,
    pub sa_res_norm: Tensor,
    pub sa_res_proj: Tensor,
    pub mlp_res_norm: Tensor,
    pub mlp_res_proj: Tensor,
    pub attn: Attn,
    pub mlp: Mlp,
}

/// The layer's mixer (upstream weights.zig:17  attn union; boxed — the
/// variants' tensor records differ by hundreds of bytes, upstream's
/// union storage matches).
pub enum Attn {
    Kda(Box<Kda>),
    Mla(Box<Mla>),
}

/// The layer's MLP (upstream weights.zig:18  mlp union).
pub enum Mlp {
    Dense(Box<Dense>),
    Moe(Box<Moe>),
}

/// The head's tensors (upstream weights.zig:20  Head).
#[derive(Clone)]
pub struct Head {
    pub embed: Tensor,
    pub lm_head: Tensor,
    pub norm: Tensor,
    pub res_norm: Tensor,
    pub res_proj: Tensor,
}

/// One tensor the checkpoint must hold, as the config predicts it
/// (upstream weights.zig:23  Spec).
#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub dtype: DType,
    pub shape: [u32; 3],
    pub rank: u8,
}

fn spec(buf: &mut Vec<Spec>, name: String, dtype: DType, shape: &[u32]) {
    let mut s = Spec {
        name,
        dtype,
        shape: [1, 1, 1],
        rank: shape.len() as u8,
    };
    s.shape[..shape.len()].copy_from_slice(shape);
    buf.push(s);
}

/// Every tensor of layer i (routed experts excluded: `expert_specs`),
/// named as the checkpoint names them (upstream weights.zig:28
/// layerSpecs).
pub fn layer_specs(c: &Config, i: u32, out: &mut Vec<Spec>) {
    let h = c.hidden;
    let p = format!("layers.{i}.");
    for w in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attention_res_norm.weight",
        "mlp_res_norm.weight",
    ] {
        spec(out, format!("{p}{w}"), DType::Bf16, &[h]);
    }
    for w in ["self_attention_res_proj.weight", "mlp_res_proj.weight"] {
        spec(out, format!("{p}{w}"), DType::Bf16, &[1, h]);
    }
    let w = c.kda_width();
    if c.kind(i) == Kind::Kda {
        for name in ["q", "k", "v", "g"] {
            spec(
                out,
                format!("{p}self_attn.{name}_proj.weight"),
                DType::Bf16,
                &[w, h],
            );
        }
        spec(out, format!("{p}self_attn.o_proj.weight"), DType::Bf16, &[h, w]);
        spec(
            out,
            format!("{p}self_attn.f_a_proj.weight"),
            DType::Bf16,
            &[c.kda_dim, h],
        );
        spec(
            out,
            format!("{p}self_attn.f_b_proj.weight"),
            DType::Bf16,
            &[w, c.kda_dim],
        );
        spec(
            out,
            format!("{p}self_attn.b_proj.weight"),
            DType::Bf16,
            &[c.kda_heads, h],
        );
        for name in ["q", "k", "v"] {
            spec(
                out,
                format!("{p}self_attn.{name}_conv1d.weight"),
                DType::F32,
                &[w, 1, c.conv],
            );
        }
        spec(out, format!("{p}self_attn.A_log"), DType::F32, &[]);
        spec(out, format!("{p}self_attn.dt_bias"), DType::F32, &[w]);
        spec(
            out,
            format!("{p}self_attn.o_norm.weight"),
            DType::F32,
            &[c.kda_dim],
        );
    } else {
        let heads = c.mla_heads;
        spec(
            out,
            format!("{p}self_attn.q_a_proj.weight"),
            DType::Bf16,
            &[c.q_lora, h],
        );
        spec(
            out,
            format!("{p}self_attn.q_a_layernorm.weight"),
            DType::Bf16,
            &[c.q_lora],
        );
        spec(
            out,
            format!("{p}self_attn.q_b_proj.weight"),
            DType::Bf16,
            &[heads * c.q_head(), c.q_lora],
        );
        spec(
            out,
            format!("{p}self_attn.kv_a_proj_with_mqa.weight"),
            DType::Bf16,
            &[c.kv_lora + c.rope, h],
        );
        spec(
            out,
            format!("{p}self_attn.kv_a_layernorm.weight"),
            DType::Bf16,
            &[c.kv_lora],
        );
        spec(
            out,
            format!("{p}self_attn.kv_b_proj.weight"),
            DType::Bf16,
            &[heads * (c.nope + c.v_dim), c.kv_lora],
        );
        spec(
            out,
            format!("{p}self_attn.g_proj.weight"),
            DType::Bf16,
            &[heads * c.v_dim, h],
        );
        spec(
            out,
            format!("{p}self_attn.o_proj.weight"),
            DType::Bf16,
            &[h, heads * c.v_dim],
        );
        // K3.1's indexer: five BF16 tensors on every MLA layer
        // (upstream weights.zig:79).
        if let Some(d) = c.dsa {
            spec(
                out,
                format!("{p}self_attn.indexer.wq_b.weight"),
                DType::Bf16,
                &[d.heads * d.dim, c.q_lora],
            );
            spec(
                out,
                format!("{p}self_attn.indexer.wk.weight"),
                DType::Bf16,
                &[d.dim, h],
            );
            spec(
                out,
                format!("{p}self_attn.indexer.k_norm.weight"),
                DType::Bf16,
                &[d.dim],
            );
            spec(
                out,
                format!("{p}self_attn.indexer.k_norm.bias"),
                DType::Bf16,
                &[d.dim],
            );
            spec(
                out,
                format!("{p}self_attn.indexer.weights_proj.weight"),
                DType::Bf16,
                &[d.heads, h],
            );
        }
    }
    if !c.is_moe(i) {
        for name in ["gate", "up"] {
            spec(
                out,
                format!("{p}mlp.{name}_proj.weight"),
                DType::Bf16,
                &[c.dense_inter, h],
            );
        }
        spec(
            out,
            format!("{p}mlp.down_proj.weight"),
            DType::Bf16,
            &[h, c.dense_inter],
        );
        return;
    }
    let m = format!("{p}block_sparse_moe.");
    spec(out, format!("{m}gate.weight"), DType::Bf16, &[c.experts, h]);
    spec(
        out,
        format!("{m}gate.e_score_correction_bias"),
        DType::F32,
        &[c.experts],
    );
    spec(
        out,
        format!("{m}routed_expert_down_proj.weight"),
        DType::Bf16,
        &[c.latent, h],
    );
    spec(
        out,
        format!("{m}routed_expert_norm.weight"),
        DType::Bf16,
        &[c.latent],
    );
    spec(
        out,
        format!("{m}routed_expert_up_proj.weight"),
        DType::Bf16,
        &[h, c.latent],
    );
    for name in ["gate", "up"] {
        spec(
            out,
            format!("{m}shared_experts.{name}_proj.weight"),
            DType::Bf16,
            &[c.shared_inter, h],
        );
    }
    spec(
        out,
        format!("{m}shared_experts.down_proj.weight"),
        DType::Bf16,
        &[h, c.shared_inter],
    );
}

/// The six MXFP4 tensors of routed expert e of layer i: w1 and w3
/// [inter, latent], w2 [latent, inter] (upstream weights.zig:95
/// expertSpecs).
pub fn expert_specs(c: &Config, i: u32, e: u32, out: &mut Vec<Spec>) {
    for w in ["w1", "w3", "w2"] {
        let (rows, cols) = if w.ends_with('2') {
            (c.latent, c.moe_inter)
        } else {
            (c.moe_inter, c.latent)
        };
        let p = format!("layers.{i}.block_sparse_moe.experts.{e}.{w}.");
        spec(
            out,
            format!("{p}weight_packed"),
            DType::U8,
            &[rows, cols / 2],
        );
        spec(
            out,
            format!("{p}weight_scale"),
            DType::U8,
            &[rows, cols / 32],
        );
    }
}

pub fn head_specs(c: &Config, out: &mut Vec<Spec>) {
    spec(out, "embed_tokens.weight".into(), DType::Bf16, &[c.vocab, c.hidden]);
    spec(out, "lm_head.weight".into(), DType::Bf16, &[c.vocab, c.hidden]);
    spec(out, "norm.weight".into(), DType::Bf16, &[c.hidden]);
    spec(out, "output_attn_res_norm.weight".into(), DType::Bf16, &[c.hidden]);
    spec(
        out,
        "output_attn_res_proj.weight".into(),
        DType::Bf16,
        &[1, c.hidden],
    );
}

/// The spec whose name ends with `name_suffix` (upstream weights.zig:102
/// fetch).
fn fetch(src: &mut dyn Source, specs: &[Spec], name_suffix: &str) -> Result<Tensor, Error> {
    for s in specs {
        if s.name.ends_with(name_suffix) {
            return src.get(&s.name, s.dtype, &s.shape[..s.rank as usize]);
        }
    }
    Err(Error::TensorShape)
}

/// Layer i's tensors; a MoE layer also gets its expert pointer table
/// (experts [first, last) by address) (upstream weights.zig:108  layer).
pub fn layer(
    c: &Config,
    i: u32,
    src: &mut dyn Source,
    device: &Device,
    first: u32,
    last: u32,
) -> Result<Layer, Error> {
    let mut specs: Vec<Spec> = Vec::new();
    layer_specs(c, i, &mut specs);
    let mut in_norm = None;
    let mut post_norm = None;
    let mut sa_res_norm = None;
    let mut sa_res_proj = None;
    let mut mlp_res_norm = None;
    let mut mlp_res_proj = None;
    for (name, suffix) in [
        ("in_norm", ".input_layernorm.weight"),
        ("post_norm", "post_attention_layernorm.weight"),
        ("sa_res_norm", "self_attention_res_norm.weight"),
        ("sa_res_proj", "self_attention_res_proj.weight"),
        ("mlp_res_norm", "mlp_res_norm.weight"),
        ("mlp_res_proj", "mlp_res_proj.weight"),
    ] {
        let t = fetch(src, &specs, suffix)?;
        match name {
            "in_norm" => in_norm = Some(t),
            "post_norm" => post_norm = Some(t),
            "sa_res_norm" => sa_res_norm = Some(t),
            "sa_res_proj" => sa_res_proj = Some(t),
            "mlp_res_norm" => mlp_res_norm = Some(t),
            "mlp_res_proj" => mlp_res_proj = Some(t),
            _ => unreachable!("the pairs name every field"),
        }
    }
    let attn = if c.kind(i) == Kind::Kda {
        let mut k = KdaFields::default();
        for j in 0..KDA_FIELDS.len() {
            let t = fetch(src, &specs, KDA_SUFFIXES[j])?;
            k.set(KDA_FIELDS[j], t);
        }
        if k.a_log.as_ref().unwrap().count() < c.kda_heads as usize {
            return Err(Error::TensorShape);
        }
        Attn::Kda(Box::new(k.into()))
    } else {
        let mut m = MlaFields::default();
        for (name, suffix) in MLA_FIELDS {
            let t = fetch(src, &specs, suffix)?;
            m.set(name, t);
        }
        Attn::Mla(Box::new(m.into()))
    };
    let mlp = if !c.is_moe(i) {
        Mlp::Dense(Box::new(Dense {
            gate: fetch(src, &specs, "mlp.gate_proj.weight")?,
            up: fetch(src, &specs, "mlp.up_proj.weight")?,
            down: fetch(src, &specs, "mlp.down_proj.weight")?,
        }))
    } else {
        let mut m = MoeFields::default();
        for (name, suffix) in MOE_FIELDS {
            let t = fetch(src, &specs, suffix)?;
            m.set(name, t);
        }
        let mut table = device.buffer_with_options(
            c.experts as usize * std::mem::size_of::<ExpertPtrs>(),
            MTLResourceOptions::StorageModeShared,
        );
        table.bytes_mut().fill(0);
        for e in first..last {
            specs.clear();
            expert_specs(c, i, e, &mut specs);
            let mut t: Vec<Tensor> = Vec::with_capacity(6);
            for s in &specs {
                t.push(src.get(&s.name, s.dtype, &s.shape[..s.rank as usize])?);
            }
            let t: [Tensor; 6] = t.try_into().unwrap_or_else(|_| unreachable!("six specs"));
            let entry = ExpertPtrs {
                w1p: addr(&t[0].ref_),
                w1s: addr(&t[1].ref_),
                w3p: addr(&t[2].ref_),
                w3s: addr(&t[3].ref_),
                w2p: addr(&t[4].ref_),
                w2s: addr(&t[5].ref_),
            };
            let table: &mut [ExpertPtrs] = unsafe {
                std::slice::from_raw_parts_mut(
                    table.bytes_mut().as_mut_ptr() as *mut ExpertPtrs,
                    c.experts as usize,
                )
            };
            table[e as usize] = entry;
        }
        let _ = &mut table;
        Mlp::Moe(Box::new(m.into_with_table(table)))
    };
    Ok(Layer {
        in_norm: in_norm.unwrap(),
        post_norm: post_norm.unwrap(),
        sa_res_norm: sa_res_norm.unwrap(),
        sa_res_proj: sa_res_proj.unwrap(),
        mlp_res_norm: mlp_res_norm.unwrap(),
        mlp_res_proj: mlp_res_proj.unwrap(),
        attn,
        mlp,
    })
}

/// The head's tensors (upstream weights.zig:160  head).
pub fn head(c: &Config, src: &mut dyn Source) -> Result<Head, Error> {
    let mut specs: Vec<Spec> = Vec::new();
    head_specs(c, &mut specs);
    let mut h = HeadFields::default();
    for (j, name) in ["embed", "lm_head", "norm", "res_norm", "res_proj"]
        .into_iter()
        .enumerate()
    {
        let s = &specs[j];
        let t = src.get(&s.name, s.dtype, &s.shape[..s.rank as usize])?;
        h.set(name, t);
    }
    Ok(h.into())
}

/// Bytes a token reads from layer i's weights, and the per-expert MXFP4
/// bytes (both from the specs) (upstream weights.zig:170  layerBytes).
pub fn layer_bytes(c: &Config, i: u32) -> Result<(u64, u64), Error> {
    let mut specs: Vec<Spec> = Vec::new();
    layer_specs(c, i, &mut specs);
    let mut dense = 0u64;
    for s in &specs {
        dense += (s.shape[0] as u64)
            * s.shape[1] as u64
            * s.shape[2] as u64
            * s.dtype.size() as u64;
    }
    specs.clear();
    expert_specs(c, i, 0, &mut specs);
    let mut expert = 0u64;
    for s in &specs {
        expert += s.shape[0] as u64 * s.shape[1] as u64;
    }
    Ok((dense, expert))
}

// the field bags (upstream's comptime struct walks)
#[derive(Default)]
struct KdaFields {
    q: Option<Tensor>,
    k: Option<Tensor>,
    v: Option<Tensor>,
    g: Option<Tensor>,
    o: Option<Tensor>,
    fa: Option<Tensor>,
    fb: Option<Tensor>,
    b: Option<Tensor>,
    conv_q: Option<Tensor>,
    conv_k: Option<Tensor>,
    conv_v: Option<Tensor>,
    a_log: Option<Tensor>,
    dt_bias: Option<Tensor>,
    o_norm: Option<Tensor>,
}

const KDA_FIELDS: [&str; 14] = [
    "q",
    "k",
    "v",
    "g",
    "o",
    "fa",
    "fb",
    "b",
    "conv_q",
    "conv_k",
    "conv_v",
    "A_log",
    "dt_bias",
    "o_norm",
];
const KDA_SUFFIXES: [&str; 14] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.g_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.f_a_proj.weight",
    "self_attn.f_b_proj.weight",
    "self_attn.b_proj.weight",
    "self_attn.q_conv1d.weight",
    "self_attn.k_conv1d.weight",
    "self_attn.v_conv1d.weight",
    "self_attn.A_log",
    "self_attn.dt_bias",
    "self_attn.o_norm.weight",
];

impl KdaFields {
    fn set(&mut self, name: &str, t: Tensor) {
        match name {
            "q" => self.q = Some(t),
            "k" => self.k = Some(t),
            "v" => self.v = Some(t),
            "g" => self.g = Some(t),
            "o" => self.o = Some(t),
            "fa" => self.fa = Some(t),
            "fb" => self.fb = Some(t),
            "b" => self.b = Some(t),
            "conv_q" => self.conv_q = Some(t),
            "conv_k" => self.conv_k = Some(t),
            "conv_v" => self.conv_v = Some(t),
            "A_log" => self.a_log = Some(t),
            "dt_bias" => self.dt_bias = Some(t),
            "o_norm" => self.o_norm = Some(t),
            _ => unreachable!("the names list is whole"),
        }
    }
}

impl From<KdaFields> for Kda {
    fn from(f: KdaFields) -> Kda {
        Kda {
            q: f.q.unwrap(),
            k: f.k.unwrap(),
            v: f.v.unwrap(),
            g: f.g.unwrap(),
            o: f.o.unwrap(),
            fa: f.fa.unwrap(),
            fb: f.fb.unwrap(),
            b: f.b.unwrap(),
            conv_q: f.conv_q.unwrap(),
            conv_k: f.conv_k.unwrap(),
            conv_v: f.conv_v.unwrap(),
            a_log: f.a_log.unwrap(),
            dt_bias: f.dt_bias.unwrap(),
            o_norm: f.o_norm.unwrap(),
        }
    }
}

#[derive(Default)]
struct MlaFields {
    qa: Option<Tensor>,
    qa_norm: Option<Tensor>,
    qb: Option<Tensor>,
    kva: Option<Tensor>,
    kva_norm: Option<Tensor>,
    kvb: Option<Tensor>,
    g: Option<Tensor>,
    o: Option<Tensor>,
}

const MLA_FIELDS: [(&str, &str); 8] = [
    ("qa", "self_attn.q_a_proj.weight"),
    ("qa_norm", "self_attn.q_a_layernorm.weight"),
    ("qb", "self_attn.q_b_proj.weight"),
    ("kva", "self_attn.kv_a_proj_with_mqa.weight"),
    ("kva_norm", "self_attn.kv_a_layernorm.weight"),
    ("kvb", "self_attn.kv_b_proj.weight"),
    ("g", "self_attn.g_proj.weight"),
    ("o", "self_attn.o_proj.weight"),
];

impl MlaFields {
    fn set(&mut self, name: &str, t: Tensor) {
        match name {
            "qa" => self.qa = Some(t),
            "qa_norm" => self.qa_norm = Some(t),
            "qb" => self.qb = Some(t),
            "kva" => self.kva = Some(t),
            "kva_norm" => self.kva_norm = Some(t),
            "kvb" => self.kvb = Some(t),
            "g" => self.g = Some(t),
            "o" => self.o = Some(t),
            _ => unreachable!("the names list is whole"),
        }
    }
}

impl From<MlaFields> for Mla {
    fn from(f: MlaFields) -> Mla {
        Mla {
            qa: f.qa.unwrap(),
            qa_norm: f.qa_norm.unwrap(),
            qb: f.qb.unwrap(),
            kva: f.kva.unwrap(),
            kva_norm: f.kva_norm.unwrap(),
            kvb: f.kvb.unwrap(),
            g: f.g.unwrap(),
            o: f.o.unwrap(),
        }
    }
}

#[derive(Default)]
struct MoeFields {
    router: Option<Tensor>,
    bias: Option<Tensor>,
    down: Option<Tensor>,
    norm: Option<Tensor>,
    up: Option<Tensor>,
    sh_gate: Option<Tensor>,
    sh_up: Option<Tensor>,
    sh_down: Option<Tensor>,
}

const MOE_FIELDS: [(&str, &str); 8] = [
    ("router", "moe.gate.weight"),
    ("bias", "moe.gate.e_score_correction_bias"),
    ("down", "moe.routed_expert_down_proj.weight"),
    ("norm", "moe.routed_expert_norm.weight"),
    ("up", "moe.routed_expert_up_proj.weight"),
    ("sh_gate", "shared_experts.gate_proj.weight"),
    ("sh_up", "shared_experts.up_proj.weight"),
    ("sh_down", "shared_experts.down_proj.weight"),
];

impl MoeFields {
    fn set(&mut self, name: &str, t: Tensor) {
        match name {
            "router" => self.router = Some(t),
            "bias" => self.bias = Some(t),
            "down" => self.down = Some(t),
            "norm" => self.norm = Some(t),
            "up" => self.up = Some(t),
            "sh_gate" => self.sh_gate = Some(t),
            "sh_up" => self.sh_up = Some(t),
            "sh_down" => self.sh_down = Some(t),
            _ => unreachable!("the names list is whole"),
        }
    }
}

impl MoeFields {
    fn into_with_table(self, table: tensorfold_metal::Buffer) -> Moe {
        Moe {
            router: self.router.unwrap(),
            bias: self.bias.unwrap(),
            down: self.down.unwrap(),
            norm: self.norm.unwrap(),
            up: self.up.unwrap(),
            sh_gate: self.sh_gate.unwrap(),
            sh_up: self.sh_up.unwrap(),
            sh_down: self.sh_down.unwrap(),
            table,
        }
    }
}

#[derive(Default)]
struct HeadFields {
    embed: Option<Tensor>,
    lm_head: Option<Tensor>,
    norm: Option<Tensor>,
    res_norm: Option<Tensor>,
    res_proj: Option<Tensor>,
}

impl HeadFields {
    fn set(&mut self, name: &str, t: Tensor) {
        match name {
            "embed" => self.embed = Some(t),
            "lm_head" => self.lm_head = Some(t),
            "norm" => self.norm = Some(t),
            "res_norm" => self.res_norm = Some(t),
            "res_proj" => self.res_proj = Some(t),
            _ => unreachable!("the names list is whole"),
        }
    }
}

impl From<HeadFields> for Head {
    fn from(f: HeadFields) -> Head {
        Head {
            embed: f.embed.unwrap(),
            lm_head: f.lm_head.unwrap(),
            norm: f.norm.unwrap(),
            res_norm: f.res_norm.unwrap(),
            res_proj: f.res_proj.unwrap(),
        }
    }
}
