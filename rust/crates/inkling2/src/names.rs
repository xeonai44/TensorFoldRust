//! Inkling 2 weight maps: each tensor the config implies, with dtype and shape, checked against headers.
//!
//! Port of `zig/src/families/inkling2/names.zig` (342 lines). The family
//! crate keeps local safetensors dtype/header shapes (as `nvfp4_dense.rs`
//! does), and directory-aware precision detection uses `std::fs` instead of
//! an `std.Io` handle. Merging/checking is pure host code.

use std::collections::BTreeMap;
use std::path::Path;

use crate::config::{self, Config, Text};
use crate::nvfp4_dense::{DType, HeaderEntry};
use crate::plan::Precision;

/// A tensor header map (upstream `core.safetensors.Header`).
pub type Header = BTreeMap<String, HeaderEntry>;

/// A dimension the map does not derive from the config: any size is accepted there.
pub const ANY: u64 = u64::MAX;

/// A safetensors dtype's element width, for the dtypes the folded header
/// fixtures hold. Upstream: `core.safetensors.DType.size`.
#[must_use]
pub fn dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::U8 | DType::F8E4M3 => 1,
        DType::BF16 | DType::F16 | DType::I16 => 2,
        DType::F32 | DType::I32 => 4,
    }
}

fn dtype_tag(dtype: DType) -> &'static str {
    match dtype {
        DType::U8 => "U8",
        DType::F8E4M3 => "F8_E4M3",
        DType::BF16 => "BF16",
        DType::F16 => "F16",
        DType::I16 => "I16",
        DType::F32 => "F32",
        DType::I32 => "I32",
    }
}

/// Expands a folded header fixture: `{L}` lines over their layer ranges; the
/// header line holds the tag, tensor count and SHA-256 digest of the sorted
/// lines.
///
/// Upstream: `names_test.zig:33  pub fn unfold`.
///
/// # Errors
/// `BadFixture` for a wrong tag, malformed line, count mismatch or digest
/// mismatch.
pub fn unfold(text: &str, tag: &str) -> Result<Header, &'static str> {
    use sha2::{Digest, Sha256};

    let mut lines = text.lines();
    let head = lines.next().ok_or("BadFixture")?;
    let mut h = head.split(' ');
    if h.next() != Some(tag) {
        return Err("BadFixture");
    }
    let count: usize = h.next().ok_or("BadFixture")?.parse().map_err(|_| "BadFixture")?;
    let digest = h.next().ok_or("BadFixture")?;
    let mut out = Header::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let mut f = line.split(' ');
        let pat = f.next().ok_or("BadFixture")?;
        let dtype = DType::parse(f.next().ok_or("BadFixture")?).ok_or("BadFixture")?;
        let shape: Vec<usize> = f
            .next()
            .ok_or("BadFixture")?
            .split('x')
            .map(|d| d.parse().map_err(|_| "BadFixture"))
            .collect::<Result<_, _>>()?;
        let entry = HeaderEntry {
            dtype,
            rank: shape.len(),
            shape,
            begin: 0,
            end: 0,
        };
        let Some(layers) = f.next() else {
            out.insert(pat.to_owned(), entry);
            continue;
        };
        for span in layers.split(',') {
            let (lo, hi) = match span.split_once('-') {
                Some((lo, hi)) => (
                    lo.parse::<u32>().map_err(|_| "BadFixture")?,
                    hi.parse::<u32>().map_err(|_| "BadFixture")?,
                ),
                None => {
                    let l = span.parse::<u32>().map_err(|_| "BadFixture")?;
                    (l, l)
                }
            };
            for l in lo..=hi {
                out.insert(pat.replace("{L}", &l.to_string()), entry.clone());
            }
        }
    }
    if out.len() != count {
        return Err("BadFixture");
    }
    let mut hash = Sha256::new();
    for (i, (name, entry)) in out.iter().enumerate() {
        if i > 0 {
            hash.update(b"\n");
        }
        let shape = entry
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        hash.update(format!("{name} {} {shape}", dtype_tag(entry.dtype)).as_bytes());
    }
    let got = hash.finalize();
    let got_hex = got
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if got_hex != digest {
        return Err("BadFixture");
    }
    Ok(out)
}

/// Which file's tensors: full checkpoint (model), text-only dense pack (dense_text), or draft head (mtp).
///
/// Upstream: `names.zig:12  pub const File`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum File {
    Model,
    DenseText,
    Mtp,
}

/// The weight-map refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoDraftHead,
    PrecisionCount,
    NoExperts,
    ExpertFormat,
    MissingTfq5Tables,
    MissingTfq3Tables,
    DuplicateName,
    BadDtype,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoDraftHead => "NoDraftHead",
            Error::PrecisionCount => "PrecisionCount",
            Error::NoExperts => "NoExperts",
            Error::ExpertFormat => "ExpertFormat",
            Error::MissingTfq5Tables => "MissingTfq5Tables",
            Error::MissingTfq3Tables => "MissingTfq3Tables",
            Error::DuplicateName => "DuplicateName",
            Error::BadDtype => "BadDtype",
        })
    }
}

impl std::error::Error for Error {}

/// A header sink for [`all`] (upstream's `anytype sink` with `put`).
pub trait Sink {
    fn put(&mut self, name: &str, dtype: DType, dims: &[u64]) -> Result<(), Error>;
}

fn put(
    sink: &mut impl Sink,
    name: String,
    dtype: DType,
    dims: &[u64],
) -> Result<(), Error> {
    sink.put(&name, dtype, dims)
}

fn attention(c: &Text, i: u32, sink: &mut impl Sink) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let hd = c.heads(i);
    let q = u64::from(hd.q) * u64::from(hd.dim);
    let kv = u64::from(hd.kv) * u64::from(hd.dim);
    let k = u64::from(config::CONV_TAPS);
    let p = format!("model.llm.layers.{i}");
    let bf = DType::BF16;
    put(sink, format!("{p}.attn.wq_du.weight"), bf, &[q, h])?;
    put(sink, format!("{p}.attn.wk_dv.weight"), bf, &[kv, h])?;
    put(sink, format!("{p}.attn.wv_dv.weight"), bf, &[kv, h])?;
    put(
        sink,
        format!("{p}.attn.wr_du.weight"),
        bf,
        &[u64::from(hd.q) * u64::from(c.d_rel), h],
    )?;
    put(sink, format!("{p}.attn.wo_ud.weight"), bf, &[h, q])?;
    put(sink, format!("{p}.attn.gate_attn.weight"), bf, &[q, h])?;
    put(
        sink,
        format!("{p}.attn.attn_sink_proj.weight"),
        bf,
        &[u64::from(hd.q), h],
    )?;
    put(
        sink,
        format!("{p}.attn.q_l2_clip.scale"),
        bf,
        &[u64::from(hd.q), u64::from(hd.dim)],
    )?;
    put(
        sink,
        format!("{p}.attn.rel_l2_clip.scale"),
        bf,
        &[u64::from(hd.q), u64::from(c.d_rel)],
    )?;
    put(
        sink,
        format!("{p}.attn.rel_logits_proj.proj"),
        bf,
        &[u64::from(c.d_rel), u64::from(c.extent(i))],
    )?;
    for kind in ["k", "v"] {
        if config::is_global(i) {
            put(sink, format!("{p}.attn.{kind}_sconv.static_w"), bf, &[k, kv])?;
            put(
                sink,
                format!("{p}.attn.{kind}_sconv.weight_proj"),
                bf,
                &[u64::from(hd.kv) * k, h],
            )?;
        } else {
            put(sink, format!("{p}.attn.{kind}_sconv.weight"), bf, &[kv, 1, k])?;
        }
    }
    if config::is_global(i) {
        for kind in ["q", "k", "v"] {
            put(sink, format!("{p}.{kind}_input_norm.weight"), bf, &[h])?;
        }
    } else {
        put(sink, format!("{p}.attn_norm.weight"), bf, &[h])?;
    }
    Ok(())
}

fn router(c: &Text, i: u32, sink: &mut impl Sink) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let e = u64::from(c.experts);
    let p = format!("model.llm.layers.{i}");
    put(sink, format!("{p}.mlp.gate.weight"), DType::BF16, &[e, h])?;
    put(sink, format!("{p}.mlp.gate.bias"), DType::F32, &[e])
}

fn experts(
    c: &Text,
    i: u32,
    prec: Precision,
    sink: &mut impl Sink,
) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let m = u64::from(c.expert_inter);
    let e = u64::from(c.experts);
    let p = format!("model.llm.layers.{i}.mlp.experts");
    // gate and up are one tensor, w13: 2 * intermediate rows
    let rows = [(2 * m, h), (h, m)];
    for (w, (r, k)) in ["w13", "w2"].into_iter().zip(rows) {
        match prec {
            Precision::Exl3 | Precision::Tfq3 | Precision::Tfq5 => {}
            Precision::Nvfp4 => {
                put(
                    sink,
                    format!("{p}.{w}_weight"),
                    DType::U8,
                    &[e, r, k / 2],
                )?;
                put(
                    sink,
                    format!("{p}.{w}_weight_scale"),
                    DType::F8E4M3,
                    &[e, r, k / 16],
                )?;
                put(
                    sink,
                    format!("{p}.{w}_weight_amax"),
                    DType::F32,
                    &[e],
                )?;
                put(
                    sink,
                    format!("{p}.{w}_weight_outer_scale_denominator"),
                    DType::F32,
                    &[1],
                )?;
            }
            Precision::Mxfp8 => {
                put(
                    sink,
                    format!("{p}.{w}_weight"),
                    DType::F8E4M3,
                    &[e, r, k],
                )?;
                put(
                    sink,
                    format!("{p}.{w}_weight_scale"),
                    DType::U8,
                    &[e, r, k / 32],
                )?;
            }
        }
    }
    Ok(())
}

fn controllers(c: &Text, i: u32, sink: &mut impl Sink) -> Result<(), Error> {
    let Some(loop_cfg) = c.loop_ else {
        return Ok(());
    };
    if i < loop_cfg.core_start || i >= loop_cfg.core_end {
        return Ok(());
    }
    let rank = u64::from(loop_cfg.gate_rank);
    let h = u64::from(c.hidden);
    let p = format!("model.llm.layers.{i}");
    for kind in ["attn", "k", "mlp", "v"] {
        put(
            sink,
            format!("{p}.controllers.{kind}.down_weight"),
            DType::BF16,
            &[rank, 2 * h],
        )?;
        put(
            sink,
            format!("{p}.controllers.{kind}.forget_weight"),
            DType::BF16,
            &[h, rank],
        )?;
        put(
            sink,
            format!("{p}.controllers.{kind}.gain_weight"),
            DType::BF16,
            &[h, rank],
        )?;
    }
    Ok(())
}

fn backbone(c: &Text, prec: Option<&[Precision]>, sink: &mut impl Sink) -> Result<(), Error> {
    let h = u64::from(c.hidden);
    let bf = DType::BF16;
    put(sink, "model.llm.embed.weight".into(), bf, &[u64::from(c.vocab), h])?;
    put(sink, "model.llm.embed_norm.weight".into(), bf, &[h])?;
    put(sink, "model.llm.norm.weight".into(), bf, &[h])?;
    put(sink, "model.llm.unembed.weight".into(), bf, &[u64::from(c.vocab), h])?;
    put(
        sink,
        "model.llm.attn_res.output_query".into(),
        DType::F32,
        &[h],
    )?;
    if let Some(lp) = c.loop_ {
        let rows = 2 * u64::from(lp.core_end - lp.core_start);
        put(
            sink,
            "model.llm.middle_cycle_cross_pass_queries".into(),
            DType::F32,
            &[rows, h],
        )?;
        put(
            sink,
            "model.llm.middle_cycle_cross_pass_kv_queries".into(),
            DType::F32,
            &[rows, h],
        )?;
    }
    for k in 0..c.layers {
        let i = k;
        put(
            sink,
            format!("model.llm.attn_res.mlp_queries.{i}"),
            DType::F32,
            &[h],
        )?;
        // queries.j feeds the attention input of layer j + 1: layer 0 reads the embedding alone
        if i + 1 < c.layers {
            if config::is_global(i + 1) {
                put(
                    sink,
                    format!("model.llm.attn_res.attn_queries.{i}"),
                    DType::F32,
                    &[3, h],
                )?;
            } else {
                put(
                    sink,
                    format!("model.llm.attn_res.attn_queries.{i}"),
                    DType::F32,
                    &[h],
                )?;
            }
        }
        attention(c, i, sink)?;
        controllers(c, i, sink)?;
        put(
            sink,
            format!("model.llm.layers.{i}.attn_sconv.weight"),
            bf,
            &[h, 1, u64::from(config::CONV_TAPS)],
        )?;
        put(
            sink,
            format!("model.llm.layers.{i}.mlp_norm.weight"),
            bf,
            &[h],
        )?;
        put(
            sink,
            format!("model.llm.layers.{i}.mlp_sconv.weight"),
            bf,
            &[h, 1, u64::from(config::CONV_TAPS)],
        )?;
        router(c, i, sink)?;
        if let Some(ps) = prec {
            experts(c, i, ps[i as usize], sink)?;
        }
    }
    Ok(())
}

fn vision(v: config::Vision, sink: &mut impl Sink) -> Result<(), Error> {
    let h = u64::from(v.hidden);
    let ff = h * u64::from(v.mlp_ratio);
    let bf = DType::BF16;
    let pre = "model.visual.backbone";
    put(
        sink,
        format!("{pre}.embeddings.class_embedding"),
        bf,
        &[h],
    )?;
    put(
        sink,
        format!("{pre}.embeddings.cls_position_embedding"),
        bf,
        &[h],
    )?;
    put(
        sink,
        format!("{pre}.embeddings.patch_embedding.weight"),
        bf,
        &[h, 3 * u64::from(v.patch) * u64::from(v.patch)],
    )?;
    put(
        sink,
        format!("{pre}.embeddings.position_embedding"),
        bf,
        &[u64::from(v.grid) * u64::from(v.grid), h],
    )?;
    for p in ["weight", "bias"] {
        put(sink, format!("{pre}.ln_pre.{p}"), bf, &[h])?;
    }
    for k in 0..v.layers {
        let lpre = format!("{pre}.layers.{k}");
        for n in ["ln_1", "ln_2"] {
            for p in ["weight", "bias"] {
                put(sink, format!("{lpre}.{n}.{p}"), bf, &[h])?;
            }
        }
        for n in ["ls_1", "ls_2"] {
            put(sink, format!("{lpre}.{n}.gamma"), bf, &[h])?;
        }
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            put(
                sink,
                format!("{lpre}.self_attn.{n}.weight"),
                bf,
                &[h, h],
            )?;
            put(
                sink,
                format!("{lpre}.self_attn.{n}.bias"),
                bf,
                &[h],
            )?;
        }
        put(sink, format!("{lpre}.mlp.c_fc.weight"), bf, &[ff, h])?;
        put(sink, format!("{lpre}.mlp.c_fc.bias"), bf, &[ff])?;
        put(sink, format!("{lpre}.mlp.c_proj.weight"), bf, &[h, ff])?;
        put(sink, format!("{lpre}.mlp.c_proj.bias"), bf, &[h])?;
    }
    put(
        sink,
        "model.visual.proj_in.weight".into(),
        bf,
        &[
            u64::from(v.proj_hidden),
            h * u64::from(v.merge) * u64::from(v.merge),
        ],
    )?;
    put(
        sink,
        "model.visual.proj_out.weight".into(),
        bf,
        &[u64::from(v.text_hidden), u64::from(v.proj_hidden)],
    )
}

fn draft(m: config::Mtp, text: &Text, sink: &mut impl Sink) -> Result<(), Error> {
    let h = u64::from(text.hidden);
    let q = u64::from(m.q_heads) * u64::from(m.head_dim);
    let kv = u64::from(m.kv_heads) * u64::from(m.head_dim);
    let rank = u64::from(m.rank);
    let bf = DType::BF16;
    // One fusion row per draft layer plus the Markov head, one column per target visit tap.
    put(
        sink,
        "fuse_weight".into(),
        bf,
        &[u64::from(m.layers) + 1, u64::from(m.taps_n)],
    )?;
    put(sink, "mask_embed".into(), bf, &[h])?;
    put(sink, "norm.weight".into(), bf, &[h])?;
    put(sink, "markov_head.dflare_norm.weight".into(), bf, &[h])?;
    put(sink, "markov_head.hidden_out.bias".into(), bf, &[h])?;
    put(
        sink,
        "markov_head.hidden_out.weight".into(),
        bf,
        &[h, rank],
    )?;
    put(
        sink,
        "markov_head.markov_w1.weight".into(),
        bf,
        &[u64::from(text.vocab), rank],
    )?;
    put(
        sink,
        "markov_head.rnn_proj.bias".into(),
        bf,
        &[3 * rank],
    )?;
    put(
        sink,
        "markov_head.rnn_proj.weight".into(),
        bf,
        &[3 * rank, 2 * h + 2 * rank],
    )?;
    for k in 0..m.layers {
        let pre = format!("layers.{k}");
        for n in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
            put(sink, format!("{pre}.{n}.weight"), bf, &[h])?;
        }
        let hd = u64::from(m.head_dim);
        for n in ["k_norm", "k_norm_ctx", "q_norm"] {
            put(sink, format!("{pre}.self_attn.{n}.weight"), bf, &[hd])?;
        }
        for n in ["k_proj", "k_proj_ctx", "v_proj", "v_proj_ctx"] {
            put(sink, format!("{pre}.self_attn.{n}.weight"), bf, &[kv, h])?;
        }
        put(
            sink,
            format!("{pre}.self_attn.q_proj.weight"),
            bf,
            &[q, h],
        )?;
        put(
            sink,
            format!("{pre}.self_attn.o_proj.weight"),
            bf,
            &[h, q],
        )?;
        let inter = u64::from(m.inter);
        put(sink, format!("{pre}.mlp.gate_proj.weight"), bf, &[inter, h])?;
        put(sink, format!("{pre}.mlp.up_proj.weight"), bf, &[inter, h])?;
        put(sink, format!("{pre}.mlp.down_proj.weight"), bf, &[h, inter])?;
    }
    Ok(())
}

/// Every tensor of `file` the config implies, as sink.put(name, dtype, dims); `prec` is one precision per layer.
///
/// Upstream: `names.zig:148  pub fn all`.
pub fn all(
    c: &Config,
    prec: &[Precision],
    file: File,
    sink: &mut impl Sink,
) -> Result<(), Error> {
    match file {
        File::Model => {
            backbone(&c.text, Some(prec), sink)?;
            vision(c.vision, sink)
        }
        File::DenseText => backbone(&c.text, None, sink),
        File::Mtp => {
            let m = c.mtp.ok_or(Error::NoDraftHead)?;
            draft(m, &c.text, sink)
        }
    }
}

/// Each layer's expert precision from its w13 tensor: packed U8 is NVFP4, FP8 is MXFP8, anything else is refused.
///
/// Upstream: `names.zig:161  pub fn precisions`.
pub fn precisions(entries: &Header, layers: u32, out: &mut [Precision]) -> Result<(), Error> {
    if out.len() < layers as usize {
        return Err(Error::PrecisionCount);
    }
    for i in 0..layers {
        let name = format!("model.llm.layers.{i}.mlp.experts.w13_weight");
        let hit = entries.get(&name).ok_or(Error::NoExperts)?;
        if hit.dtype != DType::U8 && hit.dtype != DType::F8E4M3 {
            return Err(Error::ExpertFormat);
        }
        out[i as usize] = if hit.dtype == DType::U8 {
            Precision::Nvfp4
        } else {
            Precision::Mxfp8
        };
    }
    Ok(())
}

fn has_any_tables_file(dir: &Path) -> bool {
    ["pw_v3_tables.bin", "pw_v4_e8p_tables.bin"]
        .iter()
        .any(|f| dir.join(f).exists())
}

fn read_le_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn has_layer_tfpw(dir: &Path, layer: usize) -> bool {
    let fname = format!("layer_{layer:0>2}.tffpw");
    let Ok(bytes) = std::fs::read(dir.join(fname)) else {
        return false;
    };
    if bytes.len() < 16 {
        return false;
    }
    read_le_u32(&bytes, 0) == 0x5750_4654 // "TFPW"
        && read_le_u32(&bytes, 4) == 3
        && read_le_u32(&bytes, 12) != 0
}

fn has_tfq5_tables(dir: &Path) -> bool {
    dir.join("pw_v5_tables.bin").exists()
}

fn has_layer_tfp5(dir: &Path, layer: usize) -> bool {
    let fname = format!("moe_L{layer:0>2}.tffp5");
    let Ok(bytes) = std::fs::read(dir.join(fname)) else {
        return false;
    };
    if bytes.len() < 8 {
        return false;
    }
    read_le_u32(&bytes, 0) == 0x3550_4654 && read_le_u32(&bytes, 4) == 5
}

/// Directory-aware expert precision detection: w13_weight (NVFP4/MXFP8), TFQ5 (`moe_L*.tffp5`), or TFQ3 TFPW.
///
/// Upstream: `names.zig:259  pub fn precisionsWithDir`.
pub fn precisions_with_dir(
    entries: &Header,
    layers: u32,
    dir: &Path,
    out: &mut [Precision],
) -> Result<(), Error> {
    if out.len() < layers as usize {
        return Err(Error::PrecisionCount);
    }
    let mut any_tfq3 = false;
    let mut any_tfq5 = false;
    for i in 0..layers {
        let name = format!("model.llm.layers.{i}.mlp.experts.w13_weight");
        if let Some(hit) = entries.get(&name) {
            if hit.dtype != DType::U8 && hit.dtype != DType::F8E4M3 {
                return Err(Error::ExpertFormat);
            }
            out[i as usize] = if hit.dtype == DType::U8 {
                Precision::Nvfp4
            } else {
                Precision::Mxfp8
            };
        } else if has_layer_tfp5(dir, i as usize) {
            out[i as usize] = Precision::Tfq5;
            any_tfq5 = true;
        } else if has_layer_tfpw(dir, i as usize) {
            out[i as usize] = Precision::Tfq3;
            any_tfq3 = true;
        } else {
            return Err(Error::NoExperts);
        }
    }
    if any_tfq5 && !has_tfq5_tables(dir) {
        return Err(Error::MissingTfq5Tables);
    }
    if any_tfq3 && !has_any_tables_file(dir) {
        return Err(Error::MissingTfq3Tables);
    }
    Ok(())
}

/// Every tensor of `from` added to `into`, for a checkpoint held in several files; a name in both is refused.
///
/// Upstream: `names.zig:285  pub fn merge`.
pub fn merge(into: &mut Header, from: &Header) -> Result<(), Error> {
    for (name, entry) in from {
        if into.contains_key(name) {
            return Err(Error::DuplicateName);
        }
        into.insert(name.clone(), entry.clone());
    }
    Ok(())
}

/// The map against a header: tensors it expects, those missing or held in another dtype or shape, and extras.
///
/// Upstream: `names.zig:296  pub const Report`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub expected: usize,
    pub missing: Vec<String>,
    pub wrong: Vec<String>,
    pub unknown: Vec<String>,
}

impl Report {
    pub fn clean(&self) -> bool {
        self.missing.len() + self.wrong.len() + self.unknown.len() == 0
    }
}

struct Checker<'a> {
    entries: &'a Header,
    seen: BTreeMap<String, bool>,
    report: Report,
}

impl Sink for Checker<'_> {
    fn put(&mut self, name: &str, dtype: DType, dims: &[u64]) -> Result<(), Error> {
        self.report.expected += 1;
        let Some(entry) = self.entries.get(name) else {
            self.report.missing.push(name.to_owned());
            return Ok(());
        };
        if *self.seen.get(name).unwrap_or(&false) {
            return Err(Error::DuplicateName);
        }
        self.seen.insert(name.to_owned(), true);
        let mut same = entry.dtype == dtype && entry.rank == dims.len();
        if same {
            for (want, got) in dims.iter().zip(entry.shape.iter()) {
                if *want != ANY && *want != *got as u64 {
                    same = false;
                }
            }
        }
        if !same {
            self.report.wrong.push(name.to_owned());
        }
        Ok(())
    }
}

/// `entries` against the map of `file`; expert precisions come from the entries themselves.
///
/// Upstream: `names.zig:346  pub fn check`.
pub fn check(c: &Config, entries: &Header, file: File) -> Result<Report, Error> {
    let mut prec = vec![Precision::Nvfp4; c.text.layers as usize];
    if file == File::Model {
        precisions(entries, c.text.layers, &mut prec)?;
    }
    let mut checker = Checker {
        entries,
        seen: entries.keys().map(|k| (k.clone(), false)).collect(),
        report: Report::default(),
    };
    all(c, &prec, file, &mut checker)?;
    let mut report = checker.report;
    for (name, was) in &checker.seen {
        if !was {
            report.unknown.push(name.clone());
        }
    }
    report.unknown.sort();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use crate::plan::{self, Precision};

    const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny_config.json");
    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    const TINY_MODEL: &str = include_str!("../tests/fixtures/tiny_model_header.txt");
    const TINY_MTP: &str = include_str!("../tests/fixtures/tiny_mtp_header.txt");
    const MINI_MODEL: &str = include_str!("../tests/fixtures/mini_model_header.txt");
    const MINI_MTP: &str = include_str!("../tests/fixtures/mini_mtp_header.txt");
    const TINY_MINI_MODEL: &str = include_str!("../tests/fixtures/tiny_mini_model_header.txt");

    fn dtype_from_tag(tag: &str) -> DType {
        match tag {
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            "F8_E4M3" => DType::F8E4M3,
            "U8" => DType::U8,
            "F16" => DType::F16,
            "I16" => DType::I16,
            "I32" => DType::I32,
            other => panic!("unexpected dtype tag {other}"),
        }
    }

    /// Each `{L}` line over its layer ranges; the header line holds the tag and count (the
    /// upstream digest is not checked here: the port has no sha2 dependency).
    fn unfold(text: &str, tag: &str) -> Result<Header, &'static str> {
        let mut lines = text.lines();
        let head = lines.next().ok_or("BadFixture")?;
        let mut h = head.split(' ');
        if h.next() != Some(tag) {
            return Err("BadFixture");
        }
        let count: usize = h.next().ok_or("BadFixture")?.parse().map_err(|_| "BadFixture")?;
        let mut out = Header::new();
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let mut f = line.split(' ');
            let pat = f.next().ok_or("BadFixture")?;
            let dtype = dtype_from_tag(f.next().ok_or("BadFixture")?);
            let dims_text = f.next().ok_or("BadFixture")?;
            let shape: Vec<usize> = dims_text
                .split('x')
                .map(|d| d.parse().map_err(|_| "BadFixture"))
                .collect::<Result<_, _>>()?;
            let entry = HeaderEntry {
                dtype,
                rank: shape.len(),
                shape,
                begin: 0,
                end: 0,
            };
            let Some(layers) = f.next() else {
                out.insert(pat.to_owned(), entry);
                continue;
            };
            for span in layers.split(',') {
                let (lo, hi) = match span.split_once('-') {
                    Some((lo, hi)) => (
                        lo.parse::<u32>().map_err(|_| "BadFixture")?,
                        hi.parse::<u32>().map_err(|_| "BadFixture")?,
                    ),
                    None => {
                        let l = span.parse::<u32>().map_err(|_| "BadFixture")?;
                        (l, l)
                    }
                };
                for l in lo..=hi {
                    out.insert(pat.replace("{L}", &l.to_string()), entry.clone());
                }
            }
        }
        if out.len() != count {
            return Err("BadFixture");
        }
        Ok(out)
    }

    fn load(json: &[u8]) -> Config {
        let mut why = Why::default();
        config::parse(json, &mut why).unwrap()
    }

    #[test]
    fn folded_fixtures_unfold_to_the_expected_tensors() {
        // upstream names_test.zig:114/120
        assert_eq!(404, unfold(TINY_MODEL, "inkling2-tiny-model").unwrap().len());
        assert_eq!(84, unfold(TINY_MTP, "inkling2-tiny-mtp").unwrap().len());
        assert_eq!(1244, unfold(MINI_MODEL, "inkling2-mini-model").unwrap().len());
        assert_eq!(54, unfold(MINI_MTP, "inkling2-mini-mtp").unwrap().len());
        assert_eq!(622, unfold(TINY_MINI_MODEL, "inkling2-tiny-mini-model").unwrap().len());
    }

    #[test]
    fn the_map_names_exactly_tinys_backbone_vision_and_draft_tensors() {
        // upstream names_test.zig:126/139
        let c = load(TINY);
        let r = check(&c, &unfold(TINY_MODEL, "inkling2-tiny-model").unwrap(), File::Model).unwrap();
        assert_eq!(404, r.expected);
        assert!(r.clean(), "{r:?}");
        let r = check(&c, &unfold(TINY_MTP, "inkling2-tiny-mtp").unwrap(), File::Mtp).unwrap();
        assert_eq!(84, r.expected);
        assert!(r.clean());
    }

    #[test]
    fn minis_config_parses_and_the_map_names_exactly_its_model_and_draft_tensors() {
        // upstream names_test.zig:148
        let c = load(MINI);
        let model = check(&c, &unfold(MINI_MODEL, "inkling2-mini-model").unwrap(), File::Model).unwrap();
        assert_eq!(1244, model.expected);
        assert!(model.clean(), "{model:?}");
        let mtp = check(&c, &unfold(MINI_MTP, "inkling2-mini-mtp").unwrap(), File::Mtp).unwrap();
        assert_eq!(54, mtp.expected);
        assert!(mtp.clean());
    }

    #[test]
    fn tiny_inkling2_minis_map_names_exactly_its_622_model_tensors() {
        // upstream names_test.zig:264
        let c = load(TINY_MINI);
        let entries = unfold(TINY_MINI_MODEL, "inkling2-tiny-mini-model").unwrap();
        assert_eq!(622, entries.len());
        let model = check(&c, &entries, File::Model).unwrap();
        assert_eq!(622, model.expected);
        assert!(model.clean(), "{model:?}");
    }

    #[test]
    fn missing_wrong_shape_wrong_dtype_and_unknown_are_reported_by_name() {
        // upstream names_test.zig:157
        let c = load(TINY);
        let all = unfold(TINY_MODEL, "inkling2-tiny-model").unwrap();
        let mut kept = Header::new();
        for (name, e) in &all {
            if name == "model.llm.layers.3.attn.wq_du.weight" {
                continue;
            }
            let mut x = e.clone();
            if name == "model.llm.layers.4.attn.wk_dv.weight" {
                x.shape[0] += 1;
            }
            if name == "model.llm.layers.2.mlp.gate.bias" {
                x.dtype = DType::BF16;
            }
            kept.insert(name.clone(), x);
        }
        kept.insert(
            "model.llm.layers.0.attn.rope_freqs".into(),
            kept.values().next().unwrap().clone(),
        );
        let r = check(&c, &kept, File::Model).unwrap();
        assert_eq!(vec!["model.llm.layers.3.attn.wq_du.weight".to_string()], r.missing);
        assert_eq!(
            vec![
                "model.llm.layers.2.mlp.gate.bias".to_string(),
                "model.llm.layers.4.attn.wk_dv.weight".to_string()
            ],
            r.wrong
        );
        assert_eq!(vec!["model.llm.layers.0.attn.rope_freqs".to_string()], r.unknown);
        assert!(!r.clean());
    }

    fn parse_header_json(json: &str) -> Header {
        let mut out = Header::new();
        let doc: serde_json::Value = serde_json::from_str(json).unwrap();
        for (name, v) in doc.as_object().unwrap() {
            if name == "__metadata__" {
                continue;
            }
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let offs = v["data_offsets"].as_array().unwrap();
            out.insert(
                name.clone(),
                HeaderEntry {
                    dtype: dtype_from_tag(v["dtype"].as_str().unwrap()),
                    rank: shape.len(),
                    shape,
                    begin: offs[0].as_u64().unwrap(),
                    end: offs[1].as_u64().unwrap(),
                },
            );
        }
        out
    }

    #[test]
    fn core_reader_feeds_the_map_wrong_dtype_rank_and_extra_are_reported() {
        // upstream names_test.zig:180
        let c = load(TINY);
        let json = r#"{"__metadata__":{"format":"pt"},"mask_embed":{"dtype":"F16","shape":[128],"data_offsets":[0,256]},"norm.weight":{"dtype":"BF16","shape":[128,1],"data_offsets":[256,512]},"extra":{"dtype":"U8","shape":[],"data_offsets":[512,513]}}"#;
        let r = check(&c, &parse_header_json(json), File::Mtp).unwrap();
        assert_eq!(84, r.expected);
        assert_eq!(82, r.missing.len());
        assert_eq!(vec!["mask_embed", "norm.weight"], r.wrong);
        assert_eq!(vec!["extra"], r.unknown);
    }

    #[test]
    fn merging_headers_keeps_every_tensor_and_refuses_a_name_held_twice() {
        // upstream names_test.zig:194
        let one = parse_header_json(r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#);
        let two = parse_header_json(r#"{"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#);
        let mut all = Header::new();
        merge(&mut all, &one).unwrap();
        merge(&mut all, &two).unwrap();
        assert_eq!(2, all.len());
        assert_eq!(Err(Error::DuplicateName), merge(&mut all, &one));
    }

    #[test]
    fn expert_precision_follows_each_layers_tensors_through_the_fixtures() {
        // upstream names_test.zig:207/219/279
        let entries = unfold(TINY_MODEL, "inkling2-tiny-model").unwrap();
        let mut prec = [Precision::Nvfp4; 12];
        precisions(&entries, 12, &mut prec).unwrap();
        for (i, p) in prec.iter().enumerate() {
            assert_eq!(if i < 6 { Precision::Nvfp4 } else { Precision::Mxfp8 }, *p);
        }
        let mut bad = entries.clone();
        bad.get_mut("model.llm.layers.7.mlp.experts.w13_weight").unwrap().dtype = DType::BF16;
        assert_eq!(Err(Error::ExpertFormat), precisions(&bad, 12, &mut prec));
        let entries = unfold(MINI_MODEL, "inkling2-mini-model").unwrap();
        let mut prec = [Precision::Nvfp4; 24];
        precisions(&entries, 24, &mut prec).unwrap();
        for (i, p) in prec.iter().enumerate() {
            assert_eq!(if i < 20 { Precision::Nvfp4 } else { Precision::Mxfp8 }, *p);
        }
        let entries = unfold(TINY_MINI_MODEL, "inkling2-tiny-mini-model").unwrap();
        let mut prec = [Precision::Nvfp4; 18];
        precisions(&entries, 18, &mut prec).unwrap();
        for (i, p) in prec.iter().enumerate() {
            assert_eq!(if i < 14 { Precision::Nvfp4 } else { Precision::Mxfp8 }, *p);
        }
    }

    struct Counter {
        n: usize,
        experts: usize,
        routers: usize,
    }
    impl Sink for Counter {
        fn put(&mut self, name: &str, _: DType, _: &[u64]) -> Result<(), Error> {
            self.n += 1;
            if name.contains(".mlp.experts.") {
                self.experts += 1;
            }
            if name.ends_with(".mlp.gate.weight") {
                self.routers += 1;
            }
            Ok(())
        }
    }

    #[test]
    fn dense_text_names_smalls_non_expert_text_tensors_and_rejects_vision() {
        // upstream names_test.zig:325
        let tiny = load(TINY);
        let full = unfold(TINY_MODEL, "inkling2-tiny-model").unwrap();
        let mut dense = Header::new();
        for (name, e) in &full {
            if !name.starts_with("model.llm.") || name.contains(".mlp.experts.") {
                continue;
            }
            dense.insert(name.clone(), e.clone());
        }
        let clean = check(&tiny, &dense, File::DenseText).unwrap();
        assert!(clean.clean(), "{clean:?}");
        dense.insert(
            "model.visual.backbone.ln_pre.weight".into(),
            full.get("model.visual.backbone.ln_pre.weight").unwrap().clone(),
        );
        let dirty = check(&tiny, &dense, File::DenseText).unwrap();
        assert!(!dirty.clean());
        assert_eq!(1, dirty.unknown.len());
        // all() over the real Small config has 996 non-expert text tensors.
        let mut why = Why::default();
        let small = config::parse(include_bytes!("../tests/fixtures/config.json"), &mut why).unwrap();
        let mut c = Counter { n: 0, experts: 0, routers: 0 };
        all(&small, &[], File::DenseText, &mut c).unwrap();
        assert_eq!(996, c.n);
    }

    #[test]
    fn precisions_with_dir_detects_tfpw_v3_shards_and_requires_tables() {
        // upstream names_test.zig:370
        let root = std::env::temp_dir().join(format!("tf-inkling2-names-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&0x5750_4654u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&3u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&128u32.to_le_bytes());
        std::fs::write(root.join("layer_00.tffpw"), hdr).unwrap();
        std::fs::write(root.join("layer_01.tffpw"), hdr).unwrap();
        let empty = Header::new();
        let mut prec = [Precision::Nvfp4; 2];
        assert_eq!(
            Err(Error::MissingTfq3Tables),
            precisions_with_dir(&empty, 2, &root, &mut prec)
        );
        std::fs::write(root.join("pw_v3_tables.bin"), b"PWV3").unwrap();
        precisions_with_dir(&empty, 2, &root, &mut prec).unwrap();
        assert_eq!([Precision::Tfq3, Precision::Tfq3], prec);
        std::fs::remove_file(root.join("pw_v3_tables.bin")).unwrap();
        std::fs::write(root.join("pw_v4_e8p_tables.bin"), b"PWV4").unwrap();
        precisions_with_dir(&empty, 2, &root, &mut prec).unwrap();
        assert_eq!([Precision::Tfq3, Precision::Tfq3], prec);
        hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        std::fs::write(root.join("layer_01.tffpw"), hdr).unwrap();
        assert_eq!(
            Err(Error::NoExperts),
            precisions_with_dir(&empty, 2, &root, &mut prec)
        );
        let _ = std::fs::remove_dir_all(&root);
        let mini = load(MINI);
        let tfq3_precs = vec![Precision::Tfq3; mini.text.layers as usize];
        let mut cnt = Counter { n: 0, experts: 0, routers: 0 };
        all(&mini, &tfq3_precs, File::Model, &mut cnt).unwrap();
        assert_eq!(0, cnt.experts);
        assert_eq!(24, cnt.routers);
    }

    #[test]
    fn xp8_row_defaults_and_precision_count() {
        // upstream names_test.zig:291 plan build through the map
        let c = load(TINY);
        let entries = unfold(TINY_MODEL, "inkling2-tiny-model").unwrap();
        let mut prec = [Precision::Nvfp4; 12];
        precisions(&entries, 12, &mut prec).unwrap();
        let p = plan::build(&c.text, &prec).unwrap();
        assert_eq!(12, p.n_visits);
        assert_eq!(2, p.count(crate::plan::Kind::Global));
        let got = plan::build(&c.text, &prec[..11]);
        assert!(got.is_err());
    }
}
