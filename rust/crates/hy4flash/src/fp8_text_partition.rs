//! W8A16 tensor-parallel partitioning (world 1/2/4 on 128-row FP8 blocks)
//! and per-rank memory floor for Hy4-flash over the top-level `config.Text`.
//!
//! Port of `zig/src/families/hy4_flash/fp8_partition.zig` (225 lines). The
//! `fp8/partition.zig`/`memory.zig` pairing over `fp8/config.Config` is
//! already `fp8_partition.rs`/`fp8_memory.rs`; this module is the distinct
//! top-level `config.Text` geometry used by `fp8_weights.zig`.
//!
//! Labelled adaptations: tracked geometry errors use [`Error`]; `why` is the
//! core `modelopt::Why`.

use tensorfold_core::modelopt;
use tensorfold_core::quant::fp8;

use crate::config::{Attention, FeedForward, Text};
use crate::engram;

pub const MAX_WORLD: usize = 4;
pub const BLOCK: usize = fp8::BLOCK;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedWorld,
    SplitNotOnBlocks,
    BadEngramGeometry,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedWorld => "UnsupportedWorld",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::BadEngramGeometry => "BadEngramGeometry",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `fp8_partition.zig:10  pub const Share`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub lo: usize,
    pub len: usize,
}

impl Share {
    /// Upstream: `fp8_partition.zig:14  Share.scaled`.
    #[must_use]
    pub fn scaled(self, by: usize) -> Share {
        Share {
            lo: self.lo * by,
            len: self.len * by,
        }
    }
}

/// Partition `count` items into `world` (1, 2 or 4) equal shares aligned to `unit`.
///
/// Upstream: `fp8_partition.zig:22  pub fn even`.
///
/// # Errors
/// [`Error::UnsupportedWorld`] for worlds other than 1/2/4 or a rank past
/// world; [`Error::SplitNotOnBlocks`] for a zero unit or an uneven split.
pub fn even(count: usize, unit: usize, rank: usize, world: usize) -> Result<Share, Error> {
    if (world != 1 && world != 2 && world != 4) || rank >= world {
        return Err(Error::UnsupportedWorld);
    }
    if unit == 0 || count % (world * unit) != 0 {
        return Err(Error::SplitNotOnBlocks);
    }
    let len = count / world;
    Ok(Share {
        lo: rank * len,
        len,
    })
}

/// Upstream: `fp8_partition.zig:34  pub const Attn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attn {
    pub heads: Share,
    pub q_rows: Share,
    pub gate_rows: Share,
    pub kv_rows: Share,
    pub o_cols: Share,
}

impl Attn {
    /// Upstream: `fp8_partition.zig:41  Attn.of`.
    ///
    /// # Errors
    /// [`Error::UnsupportedWorld`], [`Error::SplitNotOnBlocks`].
    pub fn of(text: &Text, layer: usize, rank: usize, world: usize) -> Result<Attn, Error> {
        let h = text.head_shape(layer as u32);
        let heads = even(h.heads as usize, 1, rank, world)?;
        let a = Attn {
            heads,
            q_rows: heads.scaled((h.non_rotary + h.rotary) as usize),
            gate_rows: heads.scaled(h.value as usize),
            kv_rows: heads.scaled((h.non_rotary + h.value) as usize),
            o_cols: heads.scaled(h.value as usize),
        };
        for s in [a.q_rows, a.gate_rows, a.o_cols] {
            if s.lo % BLOCK != 0 || s.len % BLOCK != 0 {
                return Err(Error::SplitNotOnBlocks);
            }
        }
        Ok(a)
    }
}

/// Upstream: `fp8_partition.zig:59  pub fn ffn`.
///
/// # Errors
/// Propagates [`even`]'s refusals.
pub fn ffn(width: usize, rank: usize, world: usize) -> Result<Share, Error> {
    even(width, BLOCK, rank, world)
}

/// Upstream: `fp8_partition.zig:64  pub fn expert`.
///
/// # Errors
/// Propagates [`ffn`]'s refusals.
pub fn expert(text: &Text, rank: usize, world: usize) -> Result<Share, Error> {
    ffn(text.moe_intermediate_size as usize, rank, world)
}

/// Upstream: `fp8_partition.zig:69  pub const Engram`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engram {
    pub heads: Share,
    pub cols: Share,
    pub bias: bool,
}

impl Engram {
    /// Upstream: `fp8_partition.zig:74  Engram.of`.
    ///
    /// # Errors
    /// [`Error::UnsupportedWorld`], [`Error::SplitNotOnBlocks`].
    pub fn of(text: &Text, rank: usize, world: usize) -> Result<Engram, Error> {
        let heads = even(engram::COLUMNS, 1, rank, world)?;
        let head_dim = (text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram) as usize;
        Ok(Engram {
            heads,
            cols: heads.scaled(head_dim),
            bias: rank == 0,
        })
    }

    /// Contiguous table rows owned by this rank's heads in one-based Engram
    /// `layer_id`.
    ///
    /// Upstream: `fp8_partition.zig:83  Engram.rows`.
    ///
    /// # Errors
    /// [`Error::BadEngramGeometry`] for a missing or malformed layer map.
    pub fn rows(self, text: &Text, layer_id: u32) -> Result<Share, Error> {
        let groups = text
            .engram_layer_head_vocab_sizes
            .get(&layer_id.to_string())
            .ok_or(Error::BadEngramGeometry)?;
        let mut flat = [0usize; engram::COLUMNS];
        let mut at = 0usize;
        for g in groups {
            for &prime in g {
                if at >= flat.len() {
                    return Err(Error::BadEngramGeometry);
                }
                flat[at] = prime as usize;
                at += 1;
            }
        }
        if at != flat.len() {
            return Err(Error::BadEngramGeometry);
        }
        let lo: usize = flat[..self.heads.lo].iter().sum();
        let len: usize = flat[self.heads.lo..self.heads.lo + self.heads.len]
            .iter()
            .sum();
        Ok(Share { lo, len })
    }
}

/// Upstream: `fp8_partition.zig:105  pub fn vocab`.
///
/// # Errors
/// Propagates [`even`]'s refusals.
pub fn vocab(text: &Text, rank: usize, world: usize) -> Result<Share, Error> {
    even(text.vocab_size as usize, 1, rank, world)
}

/// Validate every TP split required at `world` across all ranks and layers.
///
/// Upstream: `fp8_partition.zig:110  pub fn check`.
///
/// # Errors
/// The first split refusal, with `why` naming it.
pub fn check(text: &Text, world: usize, why: &mut modelopt::Why) -> Result<(), Error> {
    if world != 1 && world != 2 && world != 4 {
        why.set(format!(
            "world {world} is not supported (expected 1, 2 or 4)"
        ));
        return Err(Error::UnsupportedWorld);
    }
    let shared_w = text.moe_intermediate_size as usize * text.n_shared_experts as usize;
    for r in 0..world {
        for l in 0..text.num_hidden_layers as usize {
            if let Err(e) = Attn::of(text, l, r, world) {
                why.set(format!(
                    "layer {l}: {} heads do not split over {world} ranks on {BLOCK}-row blocks",
                    text.head_shape(l as u32).heads
                ));
                return Err(e);
            }
        }
        if let Err(e) = expert(text, r, world) {
            refuse(
                why,
                "routed expert width",
                text.moe_intermediate_size as usize,
                world,
            );
            return Err(e);
        }
        if let Err(e) = ffn(shared_w, r, world) {
            refuse(why, "shared expert width", shared_w, world);
            return Err(e);
        }
        if let Err(e) = ffn(text.intermediate_size as usize, r, world) {
            refuse(
                why,
                "dense FFN width",
                text.intermediate_size as usize,
                world,
            );
            return Err(e);
        }
        if let Err(e) = Engram::of(text, r, world) {
            refuse(why, "Engram heads", engram::COLUMNS, world);
            return Err(e);
        }
        if let Err(e) = vocab(text, r, world) {
            refuse(why, "vocabulary", text.vocab_size as usize, world);
            return Err(e);
        }
    }
    Ok(())
}

fn refuse(why: &mut modelopt::Why, what: &str, n: usize, world: usize) {
    why.set(format!("{what} {n} does not split over {world} ranks"));
}

/// Upstream: `fp8_partition.zig:133  pub const Scale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    Stored = 2,
    Packed = 4,
}

impl Scale {
    #[must_use]
    pub fn bytes(self) -> usize {
        self as usize
    }
}

/// Upstream: `fp8_partition.zig:134  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bf16,
    Fp8,
}

/// Upstream: `fp8_partition.zig:137  pub fn projBytes`.
#[must_use]
pub fn proj_bytes(f: Format, n: usize, k: usize, scale: Scale) -> usize {
    match f {
        Format::Bf16 => n * k * 2,
        Format::Fp8 => n * k + fp8::blocks(n) * fp8::blocks(k) * scale.bytes(),
    }
}

fn attn_bytes(
    text: &Text,
    layer: usize,
    rank: usize,
    world: usize,
    scale: Scale,
) -> Result<usize, Error> {
    let d = text.hidden_size as usize;
    let h = text.head_shape(layer as u32);
    let a = Attn::of(text, layer, rank, world)?;
    let f = if layer == 0 {
        Format::Bf16
    } else {
        Format::Fp8
    };
    let q_lora = text.q_lora_rank as usize;
    let kv_lora = text.kv_lora_rank as usize;
    let mut n = 2 * (q_lora * d + q_lora + (kv_lora + h.rotary as usize) * d + kv_lora + d);
    n += 2 * a.kv_rows.len * kv_lora + 4 * a.heads.len;
    n += proj_bytes(f, a.q_rows.len, q_lora, scale)
        + proj_bytes(f, a.gate_rows.len, d, scale)
        + proj_bytes(f, d, a.o_cols.len, scale);
    if text.layer_types[layer] == Attention::DeepseekSparseAttention {
        let t = text.compressed_indexer_head_dim as usize;
        let ih = text.compressed_indexer_num_attention_heads as usize;
        n += 2 * (ih * d + ih * t * q_lora + t + t * d)
            + 4 * (text.compressed_indexer_compress_ratio as usize * t + 2 * t * t + t);
    }
    Ok(n)
}

fn ffn_bytes(
    text: &Text,
    layer: usize,
    rank: usize,
    world: usize,
    scale: Scale,
) -> Result<usize, Error> {
    let d = text.hidden_size as usize;
    if text.mlp_layer_types[layer] == FeedForward::Dense {
        return Ok(2 * 3 * ffn(text.intermediate_size as usize, rank, world)?.len * d + 2 * d);
    }
    let w = expert(text, rank, world)?.len;
    let l = text.routed_expert_hidden_size as usize;
    let shared_w = text.moe_intermediate_size as usize * text.n_shared_experts as usize;
    let mut n =
        2 * text.n_routed_experts as usize * d + 4 * text.n_routed_experts as usize + 2 * 2 * l * d;
    n += 2 * 3 * ffn(shared_w, rank, world)?.len * d + 2 * d;
    Ok(n + text.n_routed_experts as usize
        * (proj_bytes(Format::Fp8, 2 * w, l, scale) + proj_bytes(Format::Fp8, l, w, scale)))
}

fn engram_bytes(text: &Text, rank: usize, world: usize) -> Result<usize, Error> {
    let d = text.hidden_size as usize;
    let head_dim = (text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram) as usize;
    let e = Engram::of(text, rank, world)?;
    let projections = 1 + text.hc_mult as usize;
    Ok(4 * text.engram_lookup_table_size as usize
        + 2 * e.heads.len * head_dim
        + projections * 2 * (d * e.cols.len + d)
        + 2 * d * (3 * text.hc_mult as usize + 1))
}

/// One decoder layer's weight bytes on a rank, excluding the large Engram
/// embedding table.
///
/// Upstream: `fp8_partition.zig:176  pub fn layerBytes`.
///
/// # Errors
/// The split refusals.
pub fn layer_bytes(
    text: &Text,
    layer: usize,
    rank: usize,
    world: usize,
    scale: Scale,
) -> Result<usize, Error> {
    let d = text.hidden_size as usize;
    let hc = text.hc_mult as usize;
    let mut n = 2 * 2 * d + 2 * (4 * 2 * hc * hc * d + 4 * 2 * hc + 4 * 2);
    n += attn_bytes(text, layer, rank, world, scale)? + ffn_bytes(text, layer, rank, world, scale)?;
    if text.engram_layer_ids.contains(&(layer as u32 + 1)) {
        n += engram_bytes(text, rank, world)?;
    }
    Ok(n)
}

/// Top-level weights on a rank: replicated embeddings, vocabulary-split
/// lm_head, final norm and hc_head.
///
/// Upstream: `fp8_partition.zig:190  pub fn topBytes`.
///
/// # Errors
/// The vocabulary split's refusal.
pub fn top_bytes(text: &Text, rank: usize, world: usize) -> Result<usize, Error> {
    let d = text.hidden_size as usize;
    let hc = text.hc_mult as usize;
    Ok(2 * text.vocab_size as usize * d
        + 2 * vocab(text, rank, world)?.len * d
        + 2 * d
        + 4 * (hc * hc * d + hc + 1))
}

/// Total GPU-resident backbone weight bytes on a rank (excluding Engram
/// tables, DFly2 and vision).
///
/// Upstream: `fp8_partition.zig:193  pub fn weightBytes`.
///
/// # Errors
/// The split refusals from every layer.
pub fn weight_bytes(text: &Text, rank: usize, world: usize, scale: Scale) -> Result<usize, Error> {
    let mut n = top_bytes(text, rank, world)?;
    for l in 0..text.num_hidden_layers as usize {
        n += layer_bytes(text, l, rank, world, scale)?;
    }
    Ok(n)
}

/// A rank's Engram table bytes across all Engram layers: bf16 as stored
/// (192 B/row) or packed FP8 (100 B/row).
///
/// Upstream: `fp8_partition.zig:200  pub fn engramTableBytes`.
///
/// # Errors
/// The Engram split or layer-map refusal.
pub fn engram_table_bytes(
    text: &Text,
    rank: usize,
    world: usize,
    packed: bool,
) -> Result<usize, Error> {
    let e = Engram::of(text, rank, world)?;
    let head_dim = (text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram) as usize;
    let per_row = if packed { head_dim + 4 } else { 2 * head_dim };
    let mut n = 0usize;
    for &layer_id in &text.engram_layer_ids {
        n += e.rows(text, layer_id)?.len * per_row;
    }
    Ok(n)
}

/// BF16 KV cache bytes per token on each rank across all sparse-indexed layers.
///
/// Upstream: `fp8_partition.zig:210  pub fn tokenBytes`.
#[must_use]
pub fn token_bytes(text: &Text) -> usize {
    let mut n = 0usize;
    for &k in &text.layer_types {
        if k == Attention::DeepseekSparseAttention {
            n += 2
                * (text.kv_lora_rank as usize
                    + text.qk_rope_head_dim as usize
                    + text.compressed_indexer_head_dim as usize);
        }
    }
    n
}

/// Per-stream BF16 sliding-window ring bytes across all sliding attention layers.
///
/// Upstream: `fp8_partition.zig:219  pub fn ringBytes`.
#[must_use]
pub fn ring_bytes(text: &Text) -> usize {
    let mut for_each = 0usize;
    for &k in &text.layer_types {
        if k == Attention::SlidingAttention {
            for_each += 2
                * (text.kv_lora_rank as usize + text.swa_qk_rope_head_dim as usize)
                * text.sliding_window as usize;
        }
    }
    for_each
}
