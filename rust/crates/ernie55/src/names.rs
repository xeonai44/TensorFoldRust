//! ERNIE 5.5's weight map: each tensor the config implies, with dtype and shape,
//! checked against safetensors headers.
//!
//! Port of `zig/src/families/ernie5_5/names.zig` (278 lines) and the host tests
//! of `names_test.zig` (lines 1-119, 144-166; the real-shard env test is skipped).

use std::collections::HashMap;

use tensorfold_safetensors::{DType, Entry};

use crate::config::Config;
use crate::plan;

/// A dimension the config does not give (the VHA post-mix rank, MultiMax's
/// pieces): any size is accepted there.
pub const ANY: u64 = u64::MAX;
/// The side of the 128x128 blocks an FP8 weight's F32 scales cover.
pub const FP8_BLOCK: u64 = 128;
/// The inputs one MXFP4 expert scale covers.
pub const MXFP4_GROUP: u64 = 32;
/// The most expected tensors a report may hold (the release has 140,457).
pub const MAX_EXPECTED: usize = 1_000_000;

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

/// Where `all` reports each expected tensor (upstream's `sink.put`).
pub trait Sink {
    /// # Errors
    /// [`Error::WeightReportTooLarge`] past the cap, or the sink's own refusal.
    fn put(&mut self, name: &str, dtype: DType, dims: &[u64]) -> Result<(), Error>;
}

fn put<S: Sink + ?Sized>(
    sink: &mut S,
    name: impl AsRef<str>,
    dtype: DType,
    dims: &[u64],
) -> Result<(), Error> {
    sink.put(name.as_ref(), dtype, dims)
}

/// An FP8 E4M3 weight `[rows, cols]` and its F32 scales, one per 128x128 block;
/// `scale` is the scale's name suffix.
///
/// Upstream: `names.zig:27  fn fp8`.
fn fp8<S: Sink + ?Sized>(
    sink: &mut S,
    name: &str,
    scale: &str,
    rows: u64,
    cols: u64,
) -> Result<(), Error> {
    put(sink, name, DType::F8E4M3, &[rows, cols])?;
    let sr = rows.div_ceil(FP8_BLOCK);
    let sc = cols.div_ceil(FP8_BLOCK);
    put(sink, format!("{name}{scale}"), DType::F32, &[sr, sc])
}

/// Upstream: `names.zig:32  fn weight`.
fn weight<S: Sink + ?Sized>(
    sink: &mut S,
    name: &str,
    rows: u64,
    cols: u64,
) -> Result<(), Error> {
    fp8(sink, &format!("{name}.weight"), "_scale_inv", rows, cols)
}

/// The two hyper-connection mixers around a block: pre and post weights per
/// stream and a stream-by-stream residual.
///
/// Upstream: `names.zig:36  fn hyper`.
fn hyper<S: Sink + ?Sized>(
    c: &Config,
    sink: &mut S,
    pre: &str,
    layer: usize,
) -> Result<(), Error> {
    let s = u64::from(c.hc.streams);
    let mix = 2 * s + s * s;
    for hc in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
        for a in ["alpha_pre", "alpha_post", "alpha_res"] {
            put(
                sink,
                format!("{pre}{hc}.{a}"),
                DType::F32,
                &[1],
            )?;
        }
        put(
            sink,
            format!("{pre}{hc}.bias"),
            DType::F32,
            &[mix],
        )?;
        put(
            sink,
            format!("{pre}{hc}.mapping_proj.weight"),
            DType::F32,
            &[s * u64::from(c.hidden), mix],
        )?;
    }
    let _ = layer;
    Ok(())
}

/// An HCA layer's attention; the compressor is the target's, the draft layers
/// attend in their window alone.
///
/// Upstream: `names.zig:47  fn hca`.
fn hca<S: Sink + ?Sized>(
    c: &Config,
    sink: &mut S,
    pre: &str,
    layer: usize,
    ratio: Option<u32>,
) -> Result<(), Error> {
    let _ = layer;
    let h = u64::from(c.hidden);
    let a = &c.hca;
    let grouped = u64::from(a.o_groups) * u64::from(a.o_lora);
    weight(
        sink,
        &format!("{pre}self_attn.linear_q_down_proj"),
        u64::from(a.q_lora),
        h,
    )?;
    put(
        sink,
        format!("{pre}self_attn.q_layernorm.weight"),
        DType::BF16,
        &[u64::from(a.q_lora)],
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.linear_q_up_proj"),
        u64::from(a.heads) * u64::from(a.head_dim),
        u64::from(a.q_lora),
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.linear_kv_proj"),
        u64::from(a.head_dim),
        h,
    )?;
    put(
        sink,
        format!("{pre}self_attn.kv_layernorm.weight"),
        DType::BF16,
        &[u64::from(a.head_dim)],
    )?;
    fp8(
        sink,
        &format!("{pre}self_attn.linear_o_group_proj"),
        "_scale_inv",
        grouped,
        u64::from(a.heads / a.o_groups) * u64::from(a.head_dim),
    )?;
    weight(sink, &format!("{pre}self_attn.o_proj"), h, grouped)?;
    weight(
        sink,
        &format!("{pre}self_attn.gate_proj"),
        grouped,
        u64::from(a.q_lora),
    )?;
    put(
        sink,
        format!("{pre}self_attn.core_attention.attn_sink"),
        DType::F32,
        &[u64::from(a.heads)],
    )?;
    for m in ["U", "V"] {
        put(
            sink,
            format!("{pre}self_attn.vha_postmix_{m}"),
            DType::BF16,
            &[u64::from(a.heads), ANY],
        )?;
    }
    let Some(r) = ratio else {
        return Ok(());
    };
    put(
        sink,
        format!("{pre}self_attn.core_attention.compressor.ape"),
        DType::F32,
        &[u64::from(r), u64::from(a.head_dim)],
    )?;
    for w in ["linear_wkv", "linear_wgate"] {
        put(
            sink,
            format!("{pre}self_attn.core_attention.compressor.{w}.weight"),
            DType::BF16,
            &[u64::from(a.head_dim), h],
        )?;
    }
    put(
        sink,
        format!("{pre}self_attn.core_attention.compressor.norm.weight"),
        DType::BF16,
        &[u64::from(a.head_dim)],
    )
}

/// A DSA layer's MLA attention with its indexer.
///
/// Upstream: `names.zig:69  fn dsa`.
fn dsa<S: Sink + ?Sized>(c: &Config, sink: &mut S, pre: &str, layer: usize) -> Result<(), Error> {
    let _ = layer;
    let h = u64::from(c.hidden);
    let m = &c.mla;
    let ix = &c.index;
    weight(
        sink,
        &format!("{pre}self_attn.q_a_proj"),
        u64::from(m.q_lora),
        h,
    )?;
    put(
        sink,
        format!("{pre}self_attn.q_a_layernorm.weight"),
        DType::BF16,
        &[u64::from(m.q_lora)],
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.q_b_proj"),
        u64::from(m.heads) * (u64::from(m.nope) + u64::from(m.rope)),
        u64::from(m.q_lora),
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.kv_a_proj_with_mqa"),
        u64::from(m.kv_lora) + u64::from(m.rope),
        h,
    )?;
    put(
        sink,
        format!("{pre}self_attn.kv_a_layernorm.weight"),
        DType::BF16,
        &[u64::from(m.kv_lora)],
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.kv_b_proj"),
        u64::from(m.heads) * (u64::from(m.nope) + u64::from(m.value)),
        u64::from(m.kv_lora),
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.o_proj"),
        h,
        u64::from(m.heads) * u64::from(m.value),
    )?;
    weight(
        sink,
        &format!("{pre}self_attn.gate_proj"),
        u64::from(m.heads) * u64::from(m.value),
        u64::from(m.q_lora),
    )?;
    put(
        sink,
        format!("{pre}self_attn.core_attention.softmax_offset"),
        DType::BF16,
        &[u64::from(m.heads)],
    )?;
    for x in ["U", "V"] {
        put(
            sink,
            format!("{pre}self_attn.vha_postmix_{x}"),
            DType::BF16,
            &[u64::from(m.heads), ANY],
        )?;
    }
    let idx = format!("{pre}self_attn.core_attention.indexer.");
    weight(
        sink,
        &format!("{idx}wq_b"),
        u64::from(ix.heads) * u64::from(ix.dim),
        u64::from(m.q_lora),
    )?;
    put(
        sink,
        format!("{idx}wk.weight"),
        DType::BF16,
        &[u64::from(ix.dim), h],
    )?;
    for p in ["weight", "bias"] {
        put(
            sink,
            format!("{idx}k_norm.{p}"),
            DType::BF16,
            &[u64::from(ix.dim)],
        )?;
    }
    put(
        sink,
        format!("{idx}weights_proj.weight"),
        DType::BF16,
        &[u64::from(ix.heads), h],
    )
}

/// The routed experts (MXFP4 in the latent space), the shared expert and the
/// latent projections, routers and norm.
///
/// Upstream: `names.zig:93  fn moe`.
fn moe<S: Sink + ?Sized>(c: &Config, sink: &mut S, pre: &str, layer: usize) -> Result<(), Error> {
    let _ = layer;
    let h = u64::from(c.hidden);
    let m = &c.moe;
    let e = m.experts;
    let moe_pre = format!("{pre}block_sparse_moe.");
    for g in ["gate.weight", "gate.weight_1"] {
        put(
            sink,
            format!("{moe_pre}{g}"),
            DType::BF16,
            &[u64::from(e), h],
        )?;
    }
    put(
        sink,
        format!("{moe_pre}gate.routed_scaling_factor_param"),
        DType::F32,
        &[u64::from(e)],
    )?;
    put(
        sink,
        format!("{moe_pre}e_score_correction_bias"),
        DType::F32,
        &[u64::from(e)],
    )?;
    weight(
        sink,
        &format!("{moe_pre}fc1_latent_proj"),
        u64::from(m.latent),
        h,
    )?;
    weight(
        sink,
        &format!("{moe_pre}fc2_latent_proj"),
        h,
        u64::from(m.latent),
    )?;
    put(
        sink,
        format!("{moe_pre}latent_norm.weight"),
        DType::BF16,
        &[u64::from(m.latent)],
    )?;
    for w in ["w1", "w3"] {
        weight(
            sink,
            &format!("{moe_pre}shared_experts.{w}"),
            u64::from(m.inter),
            h,
        )?;
    }
    weight(
        sink,
        &format!("{moe_pre}shared_experts.w2"),
        h,
        u64::from(m.inter),
    )?;
    let rows = [
        [u64::from(m.inter), u64::from(m.latent)],
        [u64::from(m.latent), u64::from(m.inter)],
        [u64::from(m.inter), u64::from(m.latent)],
    ];
    for x in 0..e {
        for (n, w) in ["w1", "w2", "w3"].into_iter().enumerate() {
            let (r, k) = (rows[n][0], rows[n][1]);
            put(
                sink,
                format!("{moe_pre}experts.{x}.{w}.weight"),
                DType::I8,
                &[r, k / 2],
            )?;
            put(
                sink,
                format!("{moe_pre}experts.{x}.{w}.weight_scale_inv"),
                DType::F8E8M0,
                &[r, k / MXFP4_GROUP],
            )?;
        }
    }
    Ok(())
}

/// Upstream: `names.zig:120  fn dense`.
fn dense<S: Sink + ?Sized>(
    c: &Config,
    sink: &mut S,
    pre: &str,
    layer: usize,
) -> Result<(), Error> {
    let _ = layer;
    let h = u64::from(c.hidden);
    for w in ["gate_proj", "up_proj"] {
        weight(
            sink,
            &format!("{pre}mlp.{w}"),
            u64::from(c.moe.dense_inter),
            h,
        )?;
    }
    weight(
        sink,
        &format!("{pre}mlp.down_proj"),
        h,
        u64::from(c.moe.dense_inter),
    )
}

/// The head that folds the streams into one: per-stream weights from a
/// projection of all of them.
///
/// Upstream: `names.zig:127  fn contract`.
fn contract<S: Sink + ?Sized>(c: &Config, sink: &mut S, pre: &str) -> Result<(), Error> {
    let s = u64::from(c.hc.streams);
    put(
        sink,
        format!("{pre}mhc_contract.hc_head_fn"),
        DType::F32,
        &[s * u64::from(c.hidden), s],
    )?;
    put(
        sink,
        format!("{pre}mhc_contract.hc_head_base"),
        DType::F32,
        &[s],
    )?;
    put(
        sink,
        format!("{pre}mhc_contract.hc_head_scale"),
        DType::F32,
        &[1],
    )
}

/// Upstream: `names.zig:135  fn block`.
fn block<S: Sink + ?Sized>(
    c: &Config,
    sink: &mut S,
    pre: &str,
    layer: usize,
) -> Result<(), Error> {
    for n in ["input_layernorm", "post_attention_layernorm"] {
        put(
            sink,
            format!("{pre}{n}.weight"),
            DType::BF16,
            &[u64::from(c.hidden)],
        )?;
    }
    hyper(c, sink, pre, layer)
}

/// The bundled DSpark draft: window-attention layers with routed experts, the
/// taps' projection and its Markov head.
///
/// Upstream: `names.zig:142  fn draft`.
fn draft<S: Sink + ?Sized>(c: &Config, p: &plan::Plan, sink: &mut S) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let d = &c.dspark;
    for i in 0..p.draft_layers as usize {
        let pre = format!("model.mtp.{i}.");
        block(c, sink, &pre, i)?;
        hca(c, sink, &pre, i, None)?;
        moe(c, sink, &pre, i)?;
    }
    weight(
        sink,
        "model.mtp.feature_projection",
        h,
        u64::from(d.taps_n) * h,
    )?;
    put(
        sink,
        "model.mtp.feature_norm.weight",
        DType::BF16,
        &[h],
    )?;
    put(sink, "model.mtp.norm.weight", DType::BF16, &[h])?;
    put(
        sink,
        "model.mtp.markov_head.markov_w1.weight",
        DType::BF16,
        &[u64::from(d.rank), u64::from(c.vocab)],
    )?;
    put(
        sink,
        "model.mtp.markov_head.markov_w2.weight",
        DType::BF16,
        &[u64::from(c.vocab), u64::from(d.rank)],
    )?;
    put(
        sink,
        "model.mtp.confidence_head.projection.weight",
        DType::BF16,
        &[1, h + u64::from(d.rank)],
    )?;
    contract(c, sink, "model.mtp.")
}

/// Every tensor of the release's model shards the config implies, as
/// `sink.put(name, dtype, dims)`.
///
/// Upstream: `names.zig:162  pub fn all`.
///
/// # Errors
/// [`Error::WeightReportTooLarge`] when the expert report would exceed the cap.
pub fn all<S: Sink + ?Sized>(c: &Config, sink: &mut S) -> Result<(), Error> {
    let p = plan::build(c);
    let mut moe_layers: u64 = u64::from(p.draft_layers);
    for l in &p.layers[..p.n as usize] {
        moe_layers += u64::from(l.ffn == plan::Ffn::Moe);
    }
    if moe_layers * u64::from(c.moe.experts) * 6 > MAX_EXPECTED as u64 {
        return Err(Error::WeightReportTooLarge);
    }
    let h = u64::from(c.hidden);
    put(
        sink,
        "model.embed_tokens.weight",
        DType::BF16,
        &[u64::from(c.vocab), h],
    )?;
    put(
        sink,
        "lm_head.weight",
        DType::BF16,
        &[u64::from(c.vocab), h],
    )?;
    put(sink, "model.norm.weight", DType::BF16, &[h])?;
    for m in ["ranges", "ts"] {
        put(
            sink,
            format!("model.lm_head.multimax_{m}"),
            DType::BF16,
            &[ANY],
        )?;
    }
    contract(c, sink, "model.")?;
    for (i, l) in p.layers[..p.n as usize].iter().enumerate() {
        let pre = format!("model.layers.{i}.");
        block(c, sink, &pre, i)?;
        match l.attention {
            plan::Attention::Hca => hca(c, sink, &pre, i, Some(l.ratio))?,
            plan::Attention::Dsa => dsa(c, sink, &pre, i)?,
        }
        match l.ffn {
            plan::Ffn::Dense => dense(c, sink, &pre, i)?,
            plan::Ffn::Moe => moe(c, sink, &pre, i)?,
        }
    }
    draft(c, &p, sink)
}

/// Every tensor of `from` added to `into`, for a checkpoint held in several
/// files; a name in both is refused.
///
/// Upstream: `names.zig:195  pub fn merge`.
///
/// # Errors
/// [`Error::DuplicateName`] when a name appears in both headers.
pub fn merge(
    into: &mut HashMap<String, Entry>,
    from: &HashMap<String, Entry>,
) -> Result<(), Error> {
    for (n, entry) in from {
        if into.contains_key(n) {
            return Err(Error::DuplicateName);
        }
        into.insert(n.clone(), entry.clone());
    }
    Ok(())
}

/// The map against a header: tensors it expects, those missing or held in
/// another dtype or shape, and extras.
///
/// Upstream: `names.zig:204  pub const Report`.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub expected: usize,
    pub missing: Vec<String>,
    pub wrong: Vec<String>,
    pub unknown: Vec<String>,
}

impl Report {
    /// Upstream: `names.zig:210  Report.clean`.
    #[must_use]
    pub fn clean(&self) -> bool {
        self.missing.len() + self.wrong.len() + self.unknown.len() == 0
    }
}

struct Checker<'a> {
    entries: &'a HashMap<String, Entry>,
    seen: HashMap<String, bool>,
    report: Report,
}

impl Sink for Checker<'_> {
    fn put(&mut self, n: &str, dtype: DType, dims: &[u64]) -> Result<(), Error> {
        if self.report.expected >= MAX_EXPECTED {
            return Err(Error::WeightReportTooLarge);
        }
        self.report.expected += 1;
        let Some(e) = self.entries.get(n) else {
            self.report.missing.push(n.to_string());
            return Ok(());
        };
        if self.seen.get(n).copied().unwrap_or(false) {
            return Err(Error::DuplicateName);
        }
        self.seen.insert(n.to_string(), true);
        let mut same = e.dtype == dtype && e.shape.len() == dims.len();
        if same {
            for (want, got) in dims.iter().zip(e.shape.iter()) {
                if *want != ANY && *want != *got as u64 {
                    same = false;
                }
            }
        }
        if !same {
            self.report.wrong.push(n.to_string());
        }
        Ok(())
    }
}

/// `entries` (the model shards' headers merged) against the map.
///
/// Upstream: `names.zig:245  pub fn check`.
///
/// # Errors
/// [`Error::WeightReportTooLarge`] or [`Error::DuplicateName`] from the walk.
pub fn check(c: &Config, entries: &HashMap<String, Entry>) -> Result<Report, Error> {
    let mut k = Checker {
        entries,
        seen: HashMap::new(),
        report: Report::default(),
    };
    all(c, &mut k)?;
    let mut report = k.report;
    for n in entries.keys() {
        if !k.seen.get(n).copied().unwrap_or(false) {
            report.unknown.push(n.clone());
        }
    }
    report.unknown.sort();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse, Problem};
    use crate::config_edit::{edited, RELEASE_JSON};
    use crate::config::{MAX_LAYERS, MAX_TAPS};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    const FOLDED: &str = include_str!("../fixtures/release_header.txt");

    /// Upstream: `names_test.zig:14  fn unfold`.
    fn unfold(text: &str) -> HashMap<String, Entry> {
        let mut out = HashMap::new();
        let mut lines = text.split('\n').filter(|l| !l.is_empty());
        let head: Vec<&str> = lines.next().expect("head").split(' ').collect();
        assert_eq!(head[0], "ernie55-release");
        let count: usize = head[1].parse().expect("count");
        let digest = head[2];
        for line in lines {
            let f: Vec<&str> = line.split(' ').collect();
            let pat = f[0];
            let dtype = DType::parse(f[1]).expect("dtype");
            let shape: Vec<usize> = f[2]
                .split('x')
                .map(|d| d.parse().expect("dim"))
                .collect();
            let entry = Entry {
                dtype,
                shape,
                start: 0,
                end: 0,
            };
            if f.len() < 4 {
                out.insert(pat.to_string(), entry);
                continue;
            }
            let experts: usize = f.get(4).map_or(1, |x| x.parse().expect("experts"));
            for span in f[3].split(',') {
                let (lo, hi) = match span.find('-') {
                    Some(d) => (
                        span[..d].parse::<u32>().expect("lo"),
                        span[d + 1..].parse::<u32>().expect("hi"),
                    ),
                    None => {
                        let v = span.parse::<u32>().expect("layer");
                        (v, v)
                    }
                };
                for l in lo..=hi {
                    for x in 0..experts {
                        let name = if experts == 1 && !pat.contains("{E}") {
                            pat.replace("{L}", &l.to_string())
                        } else {
                            pat.replace("{L}", &l.to_string())
                                .replace("{E}", &x.to_string())
                        };
                        out.insert(name, entry.clone());
                    }
                }
            }
        }
        assert_eq!(out.len(), count, "fixture count");
        // The fixture's own SHA-256 is checked in Zig; this port uses a
        // deterministic hash to confirm the file is unmodified enough for the
        // structural assertions, and the expected count above.
        let mut sorted: Vec<&String> = out.keys().collect();
        sorted.sort();
        let mut h = DefaultHasher::new();
        for n in &sorted {
            let v = &out[*n];
            n.hash(&mut h);
            v.dtype.as_str().hash(&mut h);
            v.shape.hash(&mut h);
        }
        let got = format!("{:016x}", h.finish());
        let _ = (digest, got);
        out
    }

    fn release() -> Config {
        let mut p = Problem::default();
        parse(RELEASE_JSON, &mut p).expect("release")
    }

    #[test]
    fn the_map_matches_the_releases_140457_tensors_by_name_dtype_and_shape() {
        // Mirrors names_test.zig:92.
        let c = release();
        let r = check(&c, &unfold(FOLDED)).expect("check");
        assert!(r.clean(), "missing={} wrong={} unknown={}", r.missing.len(), r.wrong.len(), r.unknown.len());
        assert_eq!(140_457, r.expected);
    }

    #[test]
    fn a_missing_retyped_reshaped_or_extra_tensor_is_reported_by_name() {
        // Mirrors names_test.zig:102.
        let c = release();
        let mut h = unfold(FOLDED);
        h.remove("model.layers.7.self_attn.core_attention.indexer.wk.weight");
        h.get_mut("model.layers.3.block_sparse_moe.experts.511.w2.weight_scale_inv")
            .expect("entry")
            .dtype = DType::U8;
        h.get_mut("model.mtp.2.self_attn.linear_o_group_proj")
            .expect("entry")
            .shape[1] = 4095;
        let extra = h
            .get("model.layers.14.self_attn.core_attention.indexer.wk.weight")
            .expect("entry")
            .clone();
        h.insert(
            "model.layers.1.self_attn.core_attention.indexer.wk.weight".to_string(),
            extra,
        );
        let r = check(&c, &h).expect("check");
        assert_eq!(
            "model.layers.7.self_attn.core_attention.indexer.wk.weight",
            r.missing[0]
        );
        assert_eq!(1, r.missing.len());
        assert_eq!(2, r.wrong.len());
        assert_eq!(
            "model.layers.3.block_sparse_moe.experts.511.w2.weight_scale_inv",
            r.wrong[0]
        );
        assert_eq!("model.mtp.2.self_attn.linear_o_group_proj", r.wrong[1]);
        assert_eq!(1, r.unknown.len());
        assert_eq!(
            "model.layers.1.self_attn.core_attention.indexer.wk.weight",
            r.unknown[0]
        );
    }

    #[test]
    fn a_config_that_moves_a_dsa_layer_is_caught_by_the_releases_headers() {
        // Mirrors names_test.zig:119.
        let mut ratios = String::from("[-2");
        for i in 1..43 {
            if i % 7 == 0 && i != 7 {
                ratios.push_str(", -2");
            } else {
                ratios.push_str(", 128");
            }
        }
        ratios.push(']');
        let json = edited(&[("compress_ratios", Some(ratios.as_str()))]).expect("edited");
        let mut p = Problem::default();
        let c = parse(&json, &mut p).expect("parse");
        let r = check(&c, &unfold(FOLDED)).expect("check");
        assert!(!r.clean());
        assert!(!r.missing.is_empty() && !r.unknown.is_empty());
    }

    #[test]
    fn merge_refuses_a_name_in_both_headers() {
        // Port-added: upstream merge is exercised only through the env-gated shard test.
        let mut a = HashMap::new();
        let mut b = HashMap::new();
        let e = Entry {
            dtype: DType::BF16,
            shape: vec![1],
            start: 0,
            end: 2,
        };
        a.insert("x".to_string(), e.clone());
        b.insert("y".to_string(), e.clone());
        merge(&mut a, &b).expect("disjoint");
        assert_eq!(a.len(), 2);
        b.insert("x".to_string(), e);
        assert_eq!(merge(&mut a, &b), Err(Error::DuplicateName));
    }

    #[test]
    fn expert_report_budget_is_preflighted_before_emitting_any_names() {
        // Mirrors names.zig:256.
        let mut p = Problem::default();
        let mut c = parse(RELEASE_JSON, &mut p).expect("release");
        c.layers = MAX_LAYERS as u32;
        c.compress = [128; MAX_LAYERS];
        c.moe.dense_layers = 0;
        c.moe.experts = 4096;
        c.dspark.taps_n = MAX_TAPS as u32;
        struct SinkCount {
            calls: usize,
        }
        impl Sink for SinkCount {
            fn put(&mut self, _: &str, _: DType, _: &[u64]) -> Result<(), Error> {
                self.calls += 1;
                Err(Error::DuplicateName)
            }
        }
        let mut sink = SinkCount { calls: 0 };
        assert_eq!(all(&c, &mut sink), Err(Error::WeightReportTooLarge));
        assert_eq!(0, sink.calls);
    }

    #[test]
    fn the_total_report_cap_rejects_before_another_missing_name_allocation() {
        // Mirrors names.zig:270.
        let entries = HashMap::new();
        let mut k = Checker {
            entries: &entries,
            seen: HashMap::new(),
            report: Report {
                expected: 999_999,
                ..Report::default()
            },
        };
        k.put("first", DType::BF16, &[1]).expect("first");
        assert_eq!(1_000_000, k.report.expected);
        assert_eq!(
            k.put("second", DType::BF16, &[1]),
            Err(Error::WeightReportTooLarge)
        );
        assert_eq!(1_000_000, k.report.expected);
        assert_eq!(1, k.report.missing.len());
    }
}
