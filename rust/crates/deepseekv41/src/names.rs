//! The pack's tensor names, each one's TP split and expected shape, plus the
//! names the text engine leaves unread.
//!
//! Port of `zig/src/families/deepseek_v41/names.zig` (308 lines) and its two
//! host tests. Fixed buffers become owned `String`s and the fixed `List`
//! keeps its upstream capacity.

use tensorfold_core::exl3_layout::Split;
use tensorfold_core::DType;

use crate::config::{Config, ConfigError, List};

/// Why a name lookup or split was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ConfigListTooLong,
    SplitNotOnBlocks,
    SplitNotOnGroups,
    NoExpert,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ConfigListTooLong => "ConfigListTooLong",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::SplitNotOnGroups => "SplitNotOnGroups",
            Error::NoExpert => "NoExpert",
        })
    }
}

impl std::error::Error for Error {}

impl From<ConfigError> for Error {
    fn from(e: ConfigError) -> Self {
        match e {
            ConfigError::ConfigListTooLong => Error::ConfigListTooLong,
            _ => Error::NoExpert,
        }
    }
}

impl From<crate::partition::Error> for Error {
    fn from(e: crate::partition::Error) -> Self {
        match e {
            crate::partition::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            crate::partition::Error::SplitNotOnGroups => Error::SplitNotOnGroups,
        }
    }
}

/// `layers.L` for the backbone, `mtp.i` for DSpark block i (`layer = layers + i`).
///
/// Upstream: `names.zig:9  pub fn blockPrefix`.
#[must_use]
pub fn block_prefix(c: &Config, layer: u32) -> String {
    if c.is_backbone(layer) {
        format!("layers.{layer}")
    } else {
        format!("mtp.{}", layer - c.layers)
    }
}

/// An EXL3 projection of a block, by the forward's name for it.
///
/// Upstream: `names.zig:14  pub const Proj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    WqA,
    Wkv,
    WqB,
    WoA,
    WoB,
    CompWkv,
    CompWgate,
    IxWqB,
    IxWk,
    SharedW1,
    SharedW2,
    SharedW3,
    EngramWkv,
}

/// A projection of a block in the release's own format, by the forward's
/// name for it.
///
/// Upstream: `names.zig:22  pub const ReleaseProj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseProj {
    WqA,
    Wkv,
    WqB,
    WoA,
    WoB,
    CompWkv,
    CompWgate,
    IxWqB,
    IxWk,
    SharedW1,
    SharedW2,
    SharedW3,
    EngramWkv,
    EngramEmbed,
}

/// The release's own name for a projection: the block prefix, then the
/// forward's suffix, then `.weight`.
///
/// Upstream: `names.zig:28  pub fn releaseName`.
#[must_use]
pub fn release_name(block: &str, suffix: &str) -> String {
    format!("{block}.{suffix}.weight")
}

/// The release's routed experts' names:
/// `layers.L.ffn.experts.E.wN.weight`.
///
/// Upstream: `names.zig:33  pub fn releaseExpertName`.
#[must_use]
pub fn release_expert_name(block: &str, e: u32, p: ExpertProj) -> String {
    format!("{block}.ffn.experts.{e}.{}.weight", p.name())
}

/// A block's EXL3 group: its name under the block prefix, how ranks split
/// it, and its K x N (0: not checked).
///
/// Upstream: `names.zig:38  pub const GroupSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupSpec {
    pub proj: Proj,
    pub suffix: &'static str,
    /// wo_a: the global group index this slice is
    pub slice: u32,
    pub split: Split,
    pub k: u32,
    pub n: u32,
}

pub type Groups = List<GroupSpec, 32>;

fn push_group(g: &mut Groups, spec: GroupSpec) -> Result<(), Error> {
    g.push(spec).map_err(Error::from)
}

/// The block's EXL3 groups this rank loads, in the loader's order (wo_a:
/// only this rank's groups).
///
/// Upstream: `names.zig:54  pub fn blockGroups`.
///
/// # Errors
/// The fixed list capacity or the output-group split refusal.
pub fn block_groups(
    c: &Config,
    layer: u32,
    rank: u32,
    world: u32,
    has_shared: bool,
) -> Result<Groups, Error> {
    let mut g = Groups::default();
    let per_group_k = c.heads / c.o_groups * c.head_dim;
    push_group(
        &mut g,
        GroupSpec {
            proj: Proj::WqA,
            suffix: "attn.wq_a",
            slice: 0,
            split: Split::Whole,
            k: c.hidden,
            n: c.q_lora,
        },
    )?;
    push_group(
        &mut g,
        GroupSpec {
            proj: Proj::Wkv,
            suffix: "attn.wkv",
            slice: 0,
            split: Split::Whole,
            k: c.hidden,
            n: c.head_dim,
        },
    )?;
    push_group(
        &mut g,
        GroupSpec {
            proj: Proj::WqB,
            suffix: "attn.wq_b",
            slice: 0,
            split: Split::Col,
            k: c.q_lora,
            n: c.heads * c.head_dim,
        },
    )?;
    let own = crate::partition::output_groups(c.o_groups, rank as usize, world as usize)?;
    let mut s = own.lo;
    while s < own.lo + own.len {
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::WoA,
                suffix: "attn.wo_a.slice",
                slice: s,
                split: Split::Whole,
                k: per_group_k,
                n: c.o_lora,
            },
        )?;
        s += 1;
    }
    push_group(
        &mut g,
        GroupSpec {
            proj: Proj::WoB,
            suffix: "attn.wo_b",
            slice: 0,
            split: Split::Row,
            k: c.o_groups * c.o_lora,
            n: c.hidden,
        },
    )?;
    if c.is_backbone(layer) && c.is_kv_source(layer) {
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::CompWkv,
                suffix: "attn.compressor.wkv",
                slice: 0,
                split: Split::Whole,
                k: c.hidden,
                n: c.head_dim,
            },
        )?;
        if c.compress_ratio(layer) > 1 {
            push_group(
                &mut g,
                GroupSpec {
                    proj: Proj::CompWgate,
                    suffix: "attn.compressor.wgate",
                    slice: 0,
                    split: Split::Whole,
                    k: c.hidden,
                    n: c.head_dim,
                },
            )?;
        }
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::IxWk,
                suffix: "attn.indexer.wk",
                slice: 0,
                split: Split::Whole,
                k: c.head_dim,
                n: c.index_dim,
            },
        )?;
    }
    if c.is_backbone(layer) && c.is_index_source(layer) {
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::IxWqB,
                suffix: "attn.indexer.wq_b",
                slice: 0,
                split: Split::Whole,
                k: c.q_lora,
                n: c.index_heads * c.index_dim,
            },
        )?;
    }
    if has_shared {
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::SharedW1,
                suffix: "ffn.shared_experts.w1",
                slice: 0,
                split: Split::Col,
                k: c.hidden,
                n: c.expert_width,
            },
        )?;
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::SharedW2,
                suffix: "ffn.shared_experts.w2",
                slice: 0,
                split: Split::Row,
                k: c.expert_width,
                n: c.hidden,
            },
        )?;
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::SharedW3,
                suffix: "ffn.shared_experts.w3",
                slice: 0,
                split: Split::Col,
                k: c.hidden,
                n: c.expert_width,
            },
        )?;
    }
    if c.is_engram(layer) {
        push_group(
            &mut g,
            GroupSpec {
                proj: Proj::EngramWkv,
                suffix: "engram.wkv",
                slice: 0,
                split: Split::Whole,
                k: c.hash_cols() * c.engram_head_dim,
                n: (c.engram_max_ngram + 1) * c.hidden,
            },
        )?;
    }
    Ok(g)
}

/// The group's full name under `block`.
///
/// Upstream: `names.zig:95  pub fn groupName`.
#[must_use]
pub fn group_name(spec: GroupSpec, block: &str) -> String {
    if spec.proj == Proj::WoA {
        format!("{block}.{}.{}", spec.suffix, spec.slice)
    } else {
        format!("{block}.{}", spec.suffix)
    }
}

/// TF_DSV41_FLOAT_LINEAR: the float matrix a pack may keep for a whole
/// projection in place of its EXL3 group.
///
/// Upstream: `names.zig:102  pub fn plainOf`.
#[must_use]
pub fn plain_of(spec: GroupSpec) -> Option<NativeSpec> {
    if spec.split != Split::Whole {
        return None;
    }
    let suffix = match spec.proj {
        Proj::WqA => "attn.wq_a.weight",
        Proj::CompWkv => "attn.compressor.wkv.weight",
        Proj::CompWgate => "attn.compressor.wgate.weight",
        Proj::IxWk => "attn.indexer.wk.weight",
        Proj::IxWqB => "attn.indexer.wq_b.weight",
        _ => return None,
    };
    // `.half` is the indexer weights_proj's own storage rule: bf16 or fp16 in
    // the pack, bf16 values in the forward
    Some(NativeSpec::m(suffix, Store::Half, spec.n, spec.k))
}

/// The release's own projections of a block: whole matrices, each with a
/// `.scale` beside it.
///
/// Upstream: `names.zig:120  pub const ReleaseSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseSpec {
    pub proj: ReleaseProj,
    pub suffix: &'static str,
    pub k: u32,
    pub n: u32,
}

pub type Releases = List<ReleaseSpec, 32>;

fn push_release(r: &mut Releases, spec: ReleaseSpec) -> Result<(), Error> {
    r.push(spec).map_err(Error::from)
}

/// The release's projections of a block, in the forward's order; wo_a is
/// whole and the Engram table is a row.
///
/// Upstream: `names.zig:134  pub fn releaseBlocks`.
///
/// # Errors
/// The fixed list capacity refusal.
pub fn release_blocks(c: &Config, layer: u32, has_shared: bool) -> Result<Releases, Error> {
    let mut r = Releases::default();
    let per_group_k = c.heads / c.o_groups * c.head_dim;
    push_release(
        &mut r,
        ReleaseSpec {
            proj: ReleaseProj::WqA,
            suffix: "attn.wq_a",
            k: c.hidden,
            n: c.q_lora,
        },
    )?;
    push_release(
        &mut r,
        ReleaseSpec {
            proj: ReleaseProj::Wkv,
            suffix: "attn.wkv",
            k: c.hidden,
            n: c.head_dim,
        },
    )?;
    push_release(
        &mut r,
        ReleaseSpec {
            proj: ReleaseProj::WqB,
            suffix: "attn.wq_b",
            k: c.q_lora,
            n: c.heads * c.head_dim,
        },
    )?;
    push_release(
        &mut r,
        ReleaseSpec {
            proj: ReleaseProj::WoA,
            suffix: "attn.wo_a",
            k: per_group_k,
            n: c.o_lora,
        },
    )?;
    push_release(
        &mut r,
        ReleaseSpec {
            proj: ReleaseProj::WoB,
            suffix: "attn.wo_b",
            k: c.o_groups * c.o_lora,
            n: c.hidden,
        },
    )?;
    if c.is_backbone(layer) && c.is_kv_source(layer) {
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::CompWkv,
                suffix: "attn.compressor.wkv",
                k: c.hidden,
                n: c.head_dim,
            },
        )?;
        if c.compress_ratio(layer) > 1 {
            push_release(
                &mut r,
                ReleaseSpec {
                    proj: ReleaseProj::CompWgate,
                    suffix: "attn.compressor.wgate",
                    k: c.hidden,
                    n: c.head_dim,
                },
            )?;
        }
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::IxWk,
                suffix: "attn.indexer.wk",
                k: c.head_dim,
                n: c.index_dim,
            },
        )?;
    }
    if c.is_backbone(layer) && c.is_index_source(layer) {
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::IxWqB,
                suffix: "attn.indexer.wq_b",
                k: c.q_lora,
                n: c.index_heads * c.index_dim,
            },
        )?;
    }
    if has_shared {
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::SharedW1,
                suffix: "ffn.shared_experts.w1",
                k: c.hidden,
                n: c.expert_width,
            },
        )?;
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::SharedW2,
                suffix: "ffn.shared_experts.w2",
                k: c.expert_width,
                n: c.hidden,
            },
        )?;
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::SharedW3,
                suffix: "ffn.shared_experts.w3",
                k: c.hidden,
                n: c.expert_width,
            },
        )?;
    }
    if c.is_engram(layer) {
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::EngramWkv,
                suffix: "engram.wkv",
                k: 0,
                n: 0,
            },
        )?;
        push_release(
            &mut r,
            ReleaseSpec {
                proj: ReleaseProj::EngramEmbed,
                suffix: "engram.embed",
                k: 0,
                n: 0,
            },
        )?;
    }
    Ok(r)
}

/// Routed experts' projections: gate (w1) and up (w3) split by columns,
/// down (w2) by rows.
///
/// Upstream: `names.zig:178  pub const ExpertProj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertProj {
    W1,
    W2,
    W3,
}

impl ExpertProj {
    /// Upstream: `names.zig:183  pub fn split`.
    #[must_use]
    pub fn split(self) -> Split {
        if self == ExpertProj::W2 {
            Split::Row
        } else {
            Split::Col
        }
    }

    /// (K, N) of one expert's full matrix.
    ///
    /// Upstream: `names.zig:188  pub fn kn`.
    #[must_use]
    pub fn kn(self, c: &Config) -> [u32; 2] {
        if self == ExpertProj::W2 {
            [c.expert_width, c.hidden]
        } else {
            [c.hidden, c.expert_width]
        }
    }

    fn name(self) -> &'static str {
        match self {
            ExpertProj::W1 => "w1",
            ExpertProj::W2 => "w2",
            ExpertProj::W3 => "w3",
        }
    }
}

/// Upstream: `names.zig:192  pub fn expertName`.
#[must_use]
pub fn expert_name(block: &str, e: u32, p: ExpertProj) -> String {
    format!("{block}.ffn.experts.{e}.{}", p.name())
}

/// Which dtypes a native tensor may be stored in; the loader converts to
/// what the forward holds.
///
/// Upstream: `names.zig:198  pub const Store`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Param,
    Norm,
    F32,
    Bias,
    Half,
}

impl Store {
    /// Upstream: `names.zig:212  pub fn accepts`.
    #[must_use]
    pub fn accepts(self, d: DType) -> bool {
        match self {
            Store::Param => matches!(d, DType::BF16 | DType::F32 | DType::F16),
            Store::Norm => matches!(d, DType::BF16 | DType::F32),
            Store::F32 => d == DType::F32,
            Store::Bias => matches!(d, DType::F32 | DType::F16 | DType::BF16),
            Store::Half => matches!(d, DType::BF16 | DType::F16),
        }
    }
}

/// How a rank holds a native tensor.
///
/// Upstream: `names.zig:222  pub const Slice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slice {
    Whole,
    Heads,
    VocabRows,
}

/// Upstream: `names.zig:224  pub const NativeSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeSpec {
    pub suffix: &'static str,
    pub store: Store,
    pub shape: [u32; 2],
    pub rank: u8,
    pub slice: Slice,
}

impl NativeSpec {
    fn v(suffix: &'static str, store: Store, n: u32) -> NativeSpec {
        NativeSpec {
            suffix,
            store,
            shape: [n, 0],
            rank: 1,
            slice: Slice::Whole,
        }
    }

    fn m(suffix: &'static str, store: Store, r: u32, cols: u32) -> NativeSpec {
        NativeSpec {
            suffix,
            store,
            shape: [r, cols],
            rank: 2,
            slice: Slice::Whole,
        }
    }

    /// Upstream: `names.zig:240  pub fn dims`.
    #[must_use]
    pub fn dims(&self) -> &[u32] {
        &self.shape[..self.rank as usize]
    }
}

pub type Natives = List<NativeSpec, 24>;

fn push_native(n: &mut Natives, spec: NativeSpec) -> Result<(), Error> {
    n.push(spec).map_err(Error::from)
}

/// A block's native tensors: norms, mHC mixers, the sink, compressor /
/// indexer pieces, the router, Engram's q.k.
///
/// Upstream: `names.zig:247  pub fn blockNatives`.
///
/// # Errors
/// The fixed list capacity refusal.
pub fn block_natives(c: &Config, layer: u32) -> Result<Natives, Error> {
    let mut n = Natives::default();
    let hc = c.hc_mult;
    let mix = (2 + hc) * hc; // pre (hc), post (hc) and the hc x hc residual mix
    push_native(&mut n, NativeSpec::v("attn_norm.weight", Store::Norm, c.hidden))?;
    push_native(&mut n, NativeSpec::v("ffn_norm.weight", Store::Norm, c.hidden))?;
    for w in ["attn", "ffn"] {
        let fn_suffix: &'static str = if w == "attn" { "hc_attn_fn" } else { "hc_ffn_fn" };
        let base_suffix: &'static str = if w == "attn" {
            "hc_attn_base"
        } else {
            "hc_ffn_base"
        };
        let scale_suffix: &'static str = if w == "attn" {
            "hc_attn_scale"
        } else {
            "hc_ffn_scale"
        };
        push_native(&mut n, NativeSpec::m(fn_suffix, Store::F32, mix, hc * c.hidden))?;
        push_native(&mut n, NativeSpec::v(base_suffix, Store::F32, mix))?;
        push_native(&mut n, NativeSpec::v(scale_suffix, Store::F32, 3))?;
    }
    push_native(&mut n, NativeSpec::v("attn.q_norm.weight", Store::Norm, c.q_lora))?;
    push_native(&mut n, NativeSpec::v("attn.kv_norm.weight", Store::Norm, c.head_dim))?;
    let mut sink = NativeSpec::v("attn.attn_sink", Store::F32, c.heads);
    sink.slice = Slice::Heads;
    push_native(&mut n, sink)?;
    if c.is_backbone(layer) && c.is_kv_source(layer) {
        push_native(
            &mut n,
            NativeSpec::v("attn.compressor.norm.weight", Store::Norm, c.head_dim),
        )?;
        push_native(
            &mut n,
            NativeSpec::v("attn.indexer.k_norm.weight", Store::Norm, c.index_dim),
        )?;
    }
    if c.is_backbone(layer) && c.is_index_source(layer) {
        push_native(
            &mut n,
            NativeSpec::m(
                "attn.indexer.weights_proj.weight",
                Store::Half,
                c.index_heads,
                c.hidden,
            ),
        )?;
    }
    let (ex, _) = c.experts_of(layer);
    push_native(&mut n, NativeSpec::m("ffn.gate.weight", Store::Half, ex, c.hidden))?;
    push_native(&mut n, NativeSpec::v("ffn.gate.bias", Store::Bias, ex))?;
    if c.is_engram(layer) {
        push_native(&mut n, NativeSpec::m("engram.q_weight", Store::Param, hc, c.hidden))?;
        push_native(&mut n, NativeSpec::m("engram.k_weight", Store::Param, hc, c.hidden))?;
    }
    Ok(n)
}

/// Model-level tensors outside the blocks: this rank's vocabulary rows, the
/// final norm (the head is an EXL3 group).
///
/// Upstream: `names.zig:281  pub fn topNatives`.
///
/// # Errors
/// The fixed list capacity refusal.
pub fn top_natives(c: &Config) -> Result<Natives, Error> {
    let mut n = Natives::default();
    let mut embed = NativeSpec::m("embed.weight", Store::Half, c.vocab, c.hidden);
    embed.slice = Slice::VocabRows;
    push_native(&mut n, embed)?;
    push_native(&mut n, NativeSpec::v("norm.weight", Store::Norm, c.hidden))?;
    Ok(n)
}

/// The head's group spec.
///
/// Upstream: `names.zig:290  pub const head`.
pub const HEAD: GroupSpec = GroupSpec {
    proj: Proj::WqA,
    suffix: "head",
    slice: 0,
    split: Split::Col,
    k: 0,
    n: 0,
};

/// DSpark's heads beside its blocks (the latest mtp.i that has each).
///
/// Upstream: `names.zig:293  pub fn dsparkNatives`.
///
/// # Errors
/// The fixed list capacity refusal.
pub fn dspark_natives(c: &Config) -> Result<Natives, Error> {
    let mut n = Natives::default();
    push_native(&mut n, NativeSpec::v("main_norm.weight", Store::Norm, c.hidden))?;
    push_native(&mut n, NativeSpec::v("norm.weight", Store::Norm, c.hidden))?;
    push_native(
        &mut n,
        NativeSpec::m(
            "markov_head.embed.weight",
            Store::Half,
            c.vocab,
            c.dspark_markov_rank,
        ),
    )?;
    push_native(
        &mut n,
        NativeSpec::m(
            "markov_head.head.weight",
            Store::Half,
            c.vocab,
            c.dspark_markov_rank,
        ),
    )?;
    Ok(n)
}

/// The optional confidence head: [D + r] values in any shape, fp32 or fp16 /
/// bf16 widened exactly to fp32.
///
/// Upstream: `names.zig:306  pub const dspark_confidence`.
pub const DSPARK_CONFIDENCE: &str = "confidence_head.proj.weight";
/// Upstream: `names.zig:307  pub const dspark_main_proj`.
pub const DSPARK_MAIN_PROJ: &str = "main_proj";

/// Names the text engine never reads: vision tower, image markers, image
/// routing bias, bf16 copies of EXL3 groups.
///
/// Upstream: `names.zig:310  pub fn ignored`.
pub fn ignored(name: &str, has: impl Fn(&str) -> bool) -> bool {
    for p in ["vision.", "aligner.", "image_"] {
        if name.starts_with(p) {
            return true;
        }
    }
    if name.ends_with(".ffn.gate.bias_vl") {
        return true;
    }
    if let Some(base) = name.strip_suffix(".weight") {
        let sib = format!("{base}.trellis");
        return has(&sib);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `names.zig:269  test "the release's block 2: a ratio-2 KV and index source with its compressor gate"`.
    #[test]
    fn the_releases_block_2_is_a_ratio_2_kv_and_index_source_with_compressor_gate() {
        let c = Config::default();
        assert_eq!("mtp.1", block_prefix(&c, 41));
        let g = block_groups(&c, 2, 1, 2, true).unwrap();
        let names: Vec<String> = g
            .items()
            .iter()
            .map(|s| group_name(*s, "layers.2"))
            .collect();
        // wo_a: rank 1 of 2 holds groups 4..7
        assert_eq!("layers.2.attn.wo_a.slice.4", names[3]);
        assert_eq!(3 + 4 + 1 + 3 + 1 + 3, g.len());
        assert_eq!(4096, g.items()[3].k);
        assert_eq!(8192, g.items()[7].k);
        // layer 20: ratio 1, no compressor gate; layer 24: reindex (own wq_b only);
        // layer 30: reuse; DSpark blocks: neither
        let g20 = block_groups(&c, 20, 0, 2, true).unwrap();
        for s in g20.items() {
            assert_ne!(Proj::CompWgate, s.proj);
        }
        assert_eq!(
            3 + 4 + 1 + 1,
            block_groups(&c, 24, 0, 2, false).unwrap().len()
        );
        assert_eq!(
            3 + 4 + 1,
            block_groups(&c, 30, 0, 2, false).unwrap().len()
        );
        assert_eq!(
            3 + 4 + 1 + 3,
            block_groups(&c, 41, 0, 2, true).unwrap().len()
        );
        assert_eq!(
            Proj::EngramWkv,
            block_groups(&c, 14, 0, 2, true).unwrap().items()[15].proj
        );
        assert_eq!(
            "layers.3.ffn.experts.17.w2",
            expert_name("layers.3", 17, ExpertProj::W2)
        );
    }

    /// Mirrors `names.zig:292  test "natives and the ignore list"`.
    #[test]
    fn natives_and_the_ignore_list() {
        let c = Config::default();
        let n = block_natives(&c, 41).unwrap();
        for s in n.items() {
            if s.suffix == "ffn.gate.weight" {
                assert_eq!(128, s.shape[0]);
            }
        }
        assert_eq!(24, block_natives(&c, 0).unwrap().items()[2].shape[0]);
        let has = |name: &str| name == "layers.2.attn.indexer.wk.trellis";
        assert!(ignored("layers.2.attn.indexer.wk.weight", has));
        assert!(!ignored("layers.2.attn.kv_norm.weight", has));
        assert!(ignored("vision.blocks.3.mlp.w1.weight", has));
        assert!(ignored("layers.9.ffn.gate.bias_vl", has));
        assert!(Store::Half.accepts(DType::F16) && !Store::F32.accepts(DType::BF16));
        assert!(
            Store::Bias.accepts(DType::F16)
                && Store::Bias.accepts(DType::BF16)
                && !Store::F32.accepts(DType::F16)
        );
    }

    /// Port-added: `plainOf`, `releaseBlocks` and `dsparkNatives` cover the
    /// remaining declarations (the upstream file's two tests do not reach them).
    #[test]
    fn port_added_plain_release_and_dspark_names() {
        let c = Config::default();
        let g = block_groups(&c, 2, 0, 1, false).unwrap();
        let wq_a = g.items()[0];
        let plain = plain_of(wq_a).unwrap();
        assert_eq!("attn.wq_a.weight", plain.suffix);
        assert_eq!(Store::Half, plain.store);
        assert_eq!(&[wq_a.n, wq_a.k], plain.dims());
        let wo_b = *g.items().iter().find(|s| s.proj == Proj::WoB).unwrap();
        assert!(plain_of(wo_b).is_none());
        let r = release_blocks(&c, 14, true).unwrap();
        assert!(r.items().iter().any(|s| s.proj == ReleaseProj::EngramEmbed));
        assert_eq!(
            "layers.2.attn.wq_b.weight",
            release_name("layers.2", "attn.wq_b")
        );
        let d = dspark_natives(&c).unwrap();
        assert_eq!(4, d.len());
        assert_eq!(DSPARK_CONFIDENCE, "confidence_head.proj.weight");
        assert_eq!(DSPARK_MAIN_PROJ, "main_proj");
    }
}
