//! GLM-5.3's MLX pack as a weight map: every tensor the config implies,
//! checked against safetensors headers.
//!
//! Port of `zig/src/families/glm_ax/map.zig` (189 lines).

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

pub use crate::affine;
use crate::affine::{View, Want};
use crate::config::{self, Config};

/// The MTP head's names start here.
pub const HEAD: &str = "mtp.";
/// The tensor whose presence says the folder holds the head.
pub const HEAD_MARK: &str = "mtp.eh_proj.weight";
pub const SUFFIXES: [&str; 3] = [".weight", ".scales", ".biases"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

fn proj(
    sink: &mut impl Sink,
    p: &str,
    module: &str,
    stack: usize,
    n: usize,
    k: usize,
) -> Result<(), Error> {
    sink.affine(
        &format!("{p}{module}"),
        Want::new(stack, n, k),
    )
}

fn plain(
    sink: &mut impl Sink,
    p: &str,
    name: &str,
    dtypes: &[DType],
    dims: &[usize],
) -> Result<(), Error> {
    sink.plain(&format!("{p}{name}"), dtypes, dims)
}

fn norm(sink: &mut impl Sink, p: &str, name: &str, n: usize) -> Result<(), Error> {
    plain(sink, p, name, &[DType::BF16], &[n])
}

fn mlp(
    sink: &mut impl Sink,
    p: &str,
    at: &str,
    stack: usize,
    hidden: usize,
    inter: usize,
) -> Result<(), Error> {
    proj(sink, p, &format!("{at}gate_proj"), stack, inter, hidden)?;
    proj(sink, p, &format!("{at}up_proj"), stack, inter, hidden)?;
    proj(sink, p, &format!("{at}down_proj"), stack, hidden, inter)
}

/// One layer under `p`.
///
/// Upstream: `map.zig  pub fn layer`.
pub fn layer(
    c: &Config,
    sink: &mut impl Sink,
    p: &str,
    full: bool,
    moe: bool,
) -> Result<(), Error> {
    let h = c.hidden as usize;
    let heads = c.heads as usize;
    norm(sink, p, "input_layernorm.weight", h)?;
    norm(sink, p, "post_attention_layernorm.weight", h)?;
    let a = "self_attn.";
    proj(sink, p, &format!("{a}q_a_proj"), 1, c.q_lora as usize, h)?;
    norm(sink, p, &format!("{a}q_a_layernorm.weight"), c.q_lora as usize)?;
    proj(
        sink,
        p,
        &format!("{a}q_b_proj"),
        1,
        heads * c.q_head() as usize,
        c.q_lora as usize,
    )?;
    proj(
        sink,
        p,
        &format!("{a}kv_a_proj_with_mqa"),
        1,
        (c.kv_lora + c.rope) as usize,
        h,
    )?;
    norm(sink, p, &format!("{a}kv_a_layernorm.weight"), c.kv_lora as usize)?;
    proj(sink, p, &format!("{a}embed_q"), heads, c.kv_lora as usize, c.nope as usize)?;
    proj(
        sink,
        p,
        &format!("{a}unembed_out"),
        heads,
        c.v_dim as usize,
        c.kv_lora as usize,
    )?;
    proj(sink, p, &format!("{a}o_proj"), 1, h, heads * c.v_dim as usize)?;
    if full {
        let x = format!("{a}indexer.");
        proj(
            sink,
            p,
            &format!("{x}wq_b"),
            1,
            c.i_heads as usize * c.i_dim as usize,
            c.q_lora as usize,
        )?;
        proj(sink, p, &format!("{x}wk"), 1, c.i_dim as usize, h)?;
        proj(sink, p, &format!("{x}weights_proj"), 1, c.i_heads as usize, h)?;
        norm(sink, p, &format!("{x}k_norm.weight"), c.i_dim as usize)?;
        norm(sink, p, &format!("{x}k_norm.bias"), c.i_dim as usize)?;
    }
    if !moe {
        return mlp(sink, p, "mlp.", 1, h, c.dense_inter as usize);
    }
    plain(
        sink,
        p,
        "mlp.gate.weight",
        &[DType::BF16],
        &[c.experts as usize, h],
    )?;
    plain(
        sink,
        p,
        "mlp.gate.e_score_correction_bias",
        &[DType::F32, DType::BF16],
        &[c.experts as usize],
    )?;
    mlp(sink, p, "mlp.switch_mlp.", c.experts as usize, h, c.moe_inter as usize)?;
    mlp(sink, p, "mlp.shared_experts.", 1, h, c.moe_inter as usize)
}

/// The embeddings, every layer, the final norm and the LM head; with
/// `with_head`, the MTP layer and its three norms.
///
/// Upstream: `map.zig  pub fn all`.
pub fn all(c: &Config, sink: &mut impl Sink, with_head: bool) -> Result<(), Error> {
    let h = c.hidden as usize;
    proj(sink, "model.", "embed_tokens", 1, c.vocab as usize, h)?;
    for i in 0..c.layers as usize {
        let p = format!("model.layers.{i}.");
        layer(c, sink, &p, c.full[i], c.is_moe(i as u32))?;
    }
    norm(sink, "model.", "norm.weight", h)?;
    proj(sink, "", "lm_head", 1, c.vocab as usize, h)?;
    if !with_head {
        return Ok(());
    }
    layer(c, sink, HEAD, true, true)?;
    proj(sink, HEAD, "eh_proj", 1, h, 2 * h)?;
    for n in ["enorm.weight", "hnorm.weight", "shared_head_norm.weight"] {
        norm(sink, HEAD, n, h)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub drafts: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { drafts: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    UnsupportedGlmQuantization,
    MissingGlmTensor,
    UnexpectedGlmTensor,
    UnknownGlmTensor,
    GlmMtpHeadMissing,
}

impl Refusal {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Refusal::UnsupportedGlmQuantization => "UnsupportedGlmQuantization",
            Refusal::MissingGlmTensor => "MissingGlmTensor",
            Refusal::UnexpectedGlmTensor => "UnexpectedGlmTensor",
            Refusal::UnknownGlmTensor => "UnknownGlmTensor",
            Refusal::GlmMtpHeadMissing => "GlmMtpHeadMissing",
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Refusal {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    DuplicateName,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub expected: usize,
    pub bytes: u64,
    pub head: bool,
    pub width: Vec<String>,
    pub missing: Vec<String>,
    pub wrong: Vec<String>,
    pub unknown: Vec<String>,
}

impl Report {
    /// Upstream: `map.zig  pub fn refusal`.
    #[must_use]
    pub fn refusal(&self, o: Options) -> Option<Refusal> {
        if !self.width.is_empty() {
            return Some(Refusal::UnsupportedGlmQuantization);
        }
        if !self.missing.is_empty() {
            return Some(Refusal::MissingGlmTensor);
        }
        if !self.wrong.is_empty() {
            return Some(Refusal::UnexpectedGlmTensor);
        }
        if !self.unknown.is_empty() {
            return Some(Refusal::UnknownGlmTensor);
        }
        if o.drafts && !self.head {
            return Some(Refusal::GlmMtpHeadMissing);
        }
        None
    }

    /// Upstream: `map.zig  pub fn names`.
    #[must_use]
    pub fn names(&self, e: Refusal) -> &[String] {
        match e {
            Refusal::UnsupportedGlmQuantization => &self.width,
            Refusal::MissingGlmTensor => &self.missing,
            Refusal::UnexpectedGlmTensor => &self.wrong,
            Refusal::UnknownGlmTensor => &self.unknown,
            Refusal::GlmMtpHeadMissing => &[],
        }
    }
}

/// A sink the map writes expected tensors into.
pub trait Sink {
    fn affine(&mut self, module: &str, want: Want) -> Result<(), Error>;
    fn plain(&mut self, name: &str, dtypes: &[DType], dims: &[usize]) -> Result<(), Error>;
}

struct Checker<'a> {
    entries: &'a BTreeMap<String, Entry>,
    seen: BTreeMap<String, bool>,
    report: Report,
}

impl Checker<'_> {
    fn take(&mut self, name: &str) -> Result<Option<View>, Error> {
        self.report.expected += 1;
        let Some(e) = self.entries.get(name) else {
            self.report.missing.push(name.to_string());
            return Ok(None);
        };
        let slot = self.seen.get_mut(name).expect("seen built from entries");
        if *slot {
            return Err(Error::DuplicateName);
        }
        *slot = true;
        Ok(Some(View {
            dtype: e.dtype,
            shape: e.shape.clone(),
            bytes: e.bytes,
        }))
    }

    fn take_owned(&mut self, name: String) -> Result<Option<View>, Error> {
        self.report.expected += 1;
        let Some(e) = self.entries.get(&name) else {
            self.report.missing.push(name);
            return Ok(None);
        };
        let slot = self.seen.get_mut(&name).expect("seen built from entries");
        if *slot {
            return Err(Error::DuplicateName);
        }
        *slot = true;
        Ok(Some(View {
            dtype: e.dtype,
            shape: e.shape.clone(),
            bytes: e.bytes,
        }))
    }
}

impl Sink for Checker<'_> {
    fn affine(&mut self, module: &str, want: Want) -> Result<(), Error> {
        let mut parts: [Option<View>; 3] = [None, None, None];
        for (i, suffix) in SUFFIXES.iter().enumerate() {
            parts[i] = self.take_owned(format!("{module}{suffix}"))?;
        }
        let (Some(w), Some(s), Some(z)) = (parts[0].take(), parts[1].take(), parts[2].take()) else {
            return Ok(());
        };
        let Ok((bits, group)) = affine::check(&w, &s, &z, want) else {
            self.report.wrong.push(module.to_string());
            return Ok(());
        };
        if u32::from(bits) != config::BITS || group as u32 != config::GROUP {
            self.report.width.push(format!(
                "{module} ({bits}-bit, groups of {group})"
            ));
            return Ok(());
        }
        self.report.bytes += (w.bytes + s.bytes + z.bytes) as u64;
        Ok(())
    }

    fn plain(&mut self, name: &str, dtypes: &[DType], dims: &[usize]) -> Result<(), Error> {
        let Some(t) = self.take(name)? else {
            return Ok(());
        };
        for dtype in dtypes {
            if affine::require(&t, *dtype, dims).is_ok() {
                self.report.bytes += t.bytes as u64;
                return Ok(());
            }
        }
        self.report.wrong.push(name.to_string());
        Ok(())
    }
}

/// `entries` against the map; the unknown names sorted.
///
/// Upstream: `map.zig  pub fn check`.
pub fn check(
    c: &Config,
    entries: &BTreeMap<String, Entry>,
    o: Options,
) -> Result<Report, Error> {
    let seen = entries.keys().map(|k| (k.clone(), false)).collect();
    let report = Report {
        head: o.drafts && entries.contains_key(HEAD_MARK),
        ..Report::default()
    };
    let mut k = Checker {
        entries,
        seen,
        report,
    };
    let with_head = k.report.head;
    all(c, &mut k, with_head)?;
    let mut report = k.report;
    let unknown: Vec<String> = k
        .seen
        .into_iter()
        .filter(|(n, was)| {
            !was && !(!o.drafts && n.starts_with(HEAD))
        })
        .map(|(n, _)| n)
        .collect();
    let mut unknown = unknown;
    unknown.sort();
    report.unknown = unknown;
    Ok(report)
}
