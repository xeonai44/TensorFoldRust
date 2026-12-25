//! GigaChat 4's weight map: every tensor the config implies, with dtype and
//! shape, checked against safetensors headers.
//!
//! Port of `zig/src/families/gigachat4/names.zig` (233 lines).

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

use crate::config::{Config, Storage};
use crate::norms;
use crate::plan::{self, Ffn, Mixer};

/// The side of the 128x128 blocks one F32 `weight_scale_inv` entry covers.
pub const FP8_BLOCK: u64 = 128;
/// The most expected tensors a report may hold (the 708B release has 95,616).
const MAX_EXPECTED: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    WeightReportTooLarge,
    DuplicateName,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::WeightReportTooLarge => "WeightReportTooLarge",
            Error::DuplicateName => "DuplicateName",
        })
    }
}

impl std::error::Error for Error {}

/// A header entry as the map checks it: dtype and dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub shape: Vec<u64>,
}

fn blocks(n: u64) -> u64 {
    n.div_ceil(FP8_BLOCK)
}

fn put(
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    name: String,
    dtype: DType,
    dims: &[u64],
) -> Result<(), Error> {
    sink(name, dtype, dims)
}

fn proj(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    stem: String,
    rows: u64,
    cols: u64,
) -> Result<(), Error> {
    match c.storage {
        Storage::Fp8 => {
            put(sink, format!("{stem}.weight"), DType::F8E4M3, &[rows, cols])?;
            put(
                sink,
                format!("{stem}.weight_scale_inv"),
                DType::F32,
                &[blocks(rows), blocks(cols)],
            )?;
        }
        Storage::Bf16 => put(sink, format!("{stem}.weight"), DType::BF16, &[rows, cols])?,
    }
    Ok(())
}

fn bf(
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    name: String,
    dims: &[u64],
) -> Result<(), Error> {
    put(sink, name, DType::BF16, dims)
}

fn gated(
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    stem: String,
    n: u64,
) -> Result<(), Error> {
    bf(sink, format!("{stem}.weight"), &[n])?;
    bf(
        sink,
        format!("{stem}.gate_up_projection.weight"),
        &[u64::from(norms::GATE_RANK), n],
    )?;
    bf(
        sink,
        format!("{stem}.gate_down_projection.weight"),
        &[n, u64::from(norms::GATE_RANK)],
    )
}

const LAYER: &str = "model.layers";

fn block(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    i: u64,
) -> Result<(), Error> {
    for n in [
        "input_layernorm",
        "post_self_attn_layernorm",
        "post_attention_layernorm",
        "post_feedforward_layernorm",
    ] {
        gated(sink, format!("{LAYER}.{i}.{n}"), u64::from(c.hidden))?;
    }
    Ok(())
}

fn deltanet(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    i: u64,
) -> Result<(), Error> {
    let d = c.delta;
    let h = u64::from(c.hidden);
    let keys = u64::from(d.key_heads) * u64::from(d.key_dim);
    let values = u64::from(d.value_heads) * u64::from(d.value_dim);
    let a = format!("{LAYER}.{i}.self_attn");
    proj(c, sink, format!("{a}.in_proj_qkvz"), 2 * keys + 2 * values, h)?;
    bf(sink, format!("{a}.in_proj_ba.weight"), &[2 * u64::from(d.value_heads), h])?;
    bf(
        sink,
        format!("{a}.conv1d.weight"),
        &[2 * keys + values, 1, u64::from(d.conv)],
    )?;
    bf(sink, format!("{a}.A_log"), &[u64::from(d.value_heads)])?;
    bf(sink, format!("{a}.dt_bias"), &[u64::from(d.value_heads)])?;
    bf(sink, format!("{a}.norm.weight"), &[u64::from(d.value_dim)])?;
    proj(c, sink, format!("{a}.out_proj"), h, values)
}

fn mla(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    i: u64,
    indexer: bool,
) -> Result<(), Error> {
    let m = c.mla;
    let h = u64::from(c.hidden);
    let heads = u64::from(m.heads);
    let a = format!("{LAYER}.{i}.self_attn");
    proj(c, sink, format!("{a}.q_a_proj"), u64::from(m.q_lora), h)?;
    gated(sink, format!("{a}.q_a_layernorm"), u64::from(m.q_lora))?;
    proj(
        c,
        sink,
        format!("{a}.q_b_proj"),
        heads * (u64::from(m.nope) + u64::from(m.rope)),
        u64::from(m.q_lora),
    )?;
    proj(
        c,
        sink,
        format!("{a}.kv_a_proj_with_mqa"),
        u64::from(m.kv_lora) + u64::from(m.rope),
        h,
    )?;
    gated(sink, format!("{a}.kv_a_layernorm"), u64::from(m.kv_lora))?;
    proj(
        c,
        sink,
        format!("{a}.kv_b_proj"),
        heads * (u64::from(m.nope) + u64::from(m.value)),
        u64::from(m.kv_lora),
    )?;
    proj(c, sink, format!("{a}.o_proj"), h, heads * u64::from(m.value))?;
    bf(
        sink,
        format!("{a}.gate_proj.weight"),
        &[heads * u64::from(m.value), h],
    )?;
    if !indexer {
        return Ok(());
    }
    let x = c.index;
    proj(
        c,
        sink,
        format!("{a}.indexer.wq_b"),
        u64::from(x.heads) * u64::from(x.dim),
        u64::from(m.q_lora),
    )?;
    bf(sink, format!("{a}.indexer.wk.weight"), &[u64::from(x.dim), h])?;
    bf(sink, format!("{a}.indexer.k_norm.weight"), &[u64::from(x.dim)])?;
    bf(sink, format!("{a}.indexer.weights_proj.weight"), &[u64::from(x.heads), h])
}

fn dense(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    i: u64,
) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let w = u64::from(c.moe.dense_inter);
    let p = format!("{LAYER}.{i}.mlp");
    bf(sink, format!("{p}.gate_proj.weight"), &[w, h])?;
    bf(sink, format!("{p}.up_proj.weight"), &[w, h])?;
    bf(sink, format!("{p}.down_proj.weight"), &[h, w])
}

fn moe(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
    i: u64,
) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let m = c.moe;
    let shared = u64::from(m.inter) * u64::from(m.shared);
    let p = format!("{LAYER}.{i}.mlp");
    bf(sink, format!("{p}.gate.weight"), &[u64::from(m.experts), h])?;
    bf(
        sink,
        format!("{p}.gate.e_score_correction_bias"),
        &[u64::from(m.experts)],
    )?;
    bf(sink, format!("{p}.shared_experts.gate_proj.weight"), &[shared, h])?;
    bf(sink, format!("{p}.shared_experts.up_proj.weight"), &[shared, h])?;
    bf(sink, format!("{p}.shared_experts.down_proj.weight"), &[h, shared])?;
    for e in 0..m.experts {
        let ep = format!("{p}.experts.{e}");
        proj(c, sink, format!("{ep}.gate_proj"), u64::from(m.inter), h)?;
        proj(c, sink, format!("{ep}.up_proj"), u64::from(m.inter), h)?;
        proj(c, sink, format!("{ep}.down_proj"), h, u64::from(m.inter))?;
    }
    Ok(())
}

/// The embeddings, final GatedNorm, LM head and every decoder layer.
///
/// Upstream: `names.zig  pub fn backbone`.
pub fn backbone(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
) -> Result<(), Error> {
    let p = plan::build(c);
    let moe_layers = p
        .layers
        .iter()
        .filter(|l| l.ffn == Ffn::Moe)
        .count() as u64;
    if moe_layers * u64::from(c.moe.experts) * 6 > MAX_EXPECTED as u64 {
        return Err(Error::WeightReportTooLarge);
    }
    let h = u64::from(c.hidden);
    bf(sink, "model.embed_tokens.weight".to_string(), &[u64::from(c.vocab), h])?;
    bf(sink, "lm_head.weight".to_string(), &[u64::from(c.vocab), h])?;
    gated(sink, "model.norm".to_string(), h)?;
    for (i, l) in p.layers.iter().enumerate() {
        let i = i as u64;
        block(c, sink, i)?;
        match l.mixer {
            Mixer::GatedDeltanet => deltanet(c, sink, i)?,
            Mixer::MlaDsa => mla(c, sink, i, true)?,
            Mixer::MlaDense => mla(c, sink, i, false)?,
        }
        match l.ffn {
            Ffn::Dense => dense(c, sink, i)?,
            Ffn::Moe => moe(c, sink, i)?,
        }
    }
    Ok(())
}

/// The MTP layer.
///
/// Upstream: `names.zig  pub fn mtp`.
pub fn mtp(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
) -> Result<(), Error> {
    let i = u64::from(plan::build(c).mtp.index);
    let h = u64::from(c.hidden);
    block(c, sink, i)?;
    mla(c, sink, i, true)?;
    dense(c, sink, i)?;
    bf(sink, format!("{LAYER}.{i}.eh_proj.weight"), &[h, 2 * h])?;
    gated(sink, format!("{LAYER}.{i}.enorm"), h)?;
    gated(sink, format!("{LAYER}.{i}.hnorm"), h)?;
    bf(sink, format!("{LAYER}.{i}.embed_tokens.weight"), &[u64::from(c.vocab), h])?;
    gated(sink, format!("{LAYER}.{i}.shared_head.norm"), h)?;
    bf(
        sink,
        format!("{LAYER}.{i}.shared_head.head.weight"),
        &[u64::from(c.vocab), h],
    )
}

/// Every tensor of the release's model shards.
///
/// Upstream: `names.zig  pub fn all`.
pub fn all(
    c: &Config,
    sink: &mut impl FnMut(String, DType, &[u64]) -> Result<(), Error>,
) -> Result<(), Error> {
    backbone(c, sink)?;
    mtp(c, sink)
}

/// Every tensor of `from` added to `into`; a name in both is refused.
///
/// Upstream: `names.zig  pub fn merge`.
pub fn merge(
    into: &mut BTreeMap<String, Entry>,
    from: &BTreeMap<String, Entry>,
) -> Result<(), Error> {
    for (n, e) in from {
        if into.contains_key(n) {
            return Err(Error::DuplicateName);
        }
        into.insert(n.clone(), e.clone());
    }
    Ok(())
}

/// The map against a header.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub expected: usize,
    pub missing: Vec<String>,
    pub wrong: Vec<String>,
    pub unknown: Vec<String>,
}

impl Report {
    /// Upstream: `names.zig  pub fn clean`.
    #[must_use]
    pub fn clean(&self) -> bool {
        self.missing.len() + self.wrong.len() + self.unknown.len() == 0
    }
}

/// `entries` against the map; the unknown sorted.
///
/// Upstream: `names.zig  pub fn check`.
pub fn check(
    c: &Config,
    entries: &BTreeMap<String, Entry>,
) -> Result<Report, Error> {
    let mut seen = BTreeMap::new();
    for k in entries.keys() {
        seen.insert(k.clone(), false);
    }
    let mut r = Report::default();
    {
        let mut sink = |n: String, dtype: DType, dims: &[u64]| -> Result<(), Error> {
            if r.expected >= MAX_EXPECTED {
                return Err(Error::WeightReportTooLarge);
            }
            r.expected += 1;
            let Some(e) = entries.get(&n) else {
                r.missing.push(n);
                return Ok(());
            };
            let slot = seen.get_mut(&n).expect("seen built from entries");
            if *slot {
                return Err(Error::DuplicateName);
            }
            *slot = true;
            if e.dtype != dtype || e.shape.as_slice() != dims {
                r.wrong.push(n);
            }
            Ok(())
        };
        all(c, &mut sink)?;
    }
    let mut unknown: Vec<String> = seen
        .into_iter()
        .filter(|(_, was)| !was)
        .map(|(n, _)| n)
        .collect();
    unknown.sort();
    r.unknown = unknown;
    Ok(r)
}

/// The map's stored bytes, summed as sink.put sees them.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizer {
    pub bytes: u64,
    pub tensors: u64,
}

impl Sizer {
    pub(crate) fn put(&mut self, _: String, dtype: DType, dims: &[u64]) -> Result<(), Error> {
        let mut n = dtype.size() as u64;
        for d in dims {
            n = n.checked_mul(*d).ok_or(Error::WeightReportTooLarge)?;
        }
        self.bytes = self.bytes.checked_add(n).ok_or(Error::WeightReportTooLarge)?;
        self.tensors += 1;
        Ok(())
    }
}

/// Runs the map into a [`Sizer`].
pub fn size_all(c: &Config, s: &mut Sizer) -> Result<(), Error> {
    all(c, &mut |n, d, dims| s.put(n, d, dims))
}
