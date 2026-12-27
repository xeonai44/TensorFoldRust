//! Flash Next's bytes on one HIP rank: the weights as tensor parallelism
//! splits them, a token's keys, a stream's state.
//!
//! Port of `zig/src/families/flashnext/hip/plan.zig` (177 lines) and its two
//! tests. Only the byte plan is ported; device allocation stays on the HIP
//! engine.

use crate::affine::Spec;
use crate::config::{self, Config, Kind};

const BF16: u64 = 2;

/// Why a rank plan refused.
#[derive(Debug, PartialEq)]
pub enum PlanError {
    UnevenSplit,
    Config(config::Error),
}

impl From<config::Error> for PlanError {
    fn from(e: config::Error) -> Self {
        PlanError::Config(e)
    }
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::UnevenSplit => f.write_str("UnevenSplit"),
            PlanError::Config(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Where a checkpoint's text weights live on a rank of `world`.
///
/// Upstream: `plan.zig:8  pub const Weights`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    /// On every rank: hyper-connections, routers, the embedding, indexers, the PLE projections, norms.
    pub replicated: u64,
    /// This rank's share: routed experts by rank, heads and value heads, the vocabulary rows of the head.
    pub split: u64,
    /// Rank 0 alone: the shared experts.
    pub shared: u64,
    /// The n-gram tables, read from host memory a few rows a token.
    pub host: u64,
}

impl Weights {
    /// Upstream: `plan.zig:18  pub fn device`.
    #[must_use]
    pub fn device(self, rank: u32) -> u64 {
        self.replicated + self.split + if rank == 0 { self.shared } else { 0 }
    }

    /// Upstream: `plan.zig:22  pub fn total`.
    #[must_use]
    pub fn total(self, world: u32) -> u64 {
        self.replicated + self.split * u64::from(world) + self.shared + self.host
    }
}

/// Bytes of an MLX affine matrix: packed codes, then a bf16 scale and bias a group.
fn affine(s: Spec, n: u64, k: u64) -> u64 {
    n * k * u64::from(s.bits) / 8 + 4 * n * (k / s.group as u64)
}

fn even(n: u64, world: u32) -> Result<u64, PlanError> {
    if n % u64::from(world) != 0 {
        return Err(PlanError::UnevenSplit);
    }
    Ok(n / u64::from(world))
}

/// One decoder layer's bytes; `kind` names its mixer, as the config's layer
/// types do.
fn layer(c: &Config, s: Spec, kind: Kind, world: u32, w: &mut Weights) -> Result<(), PlanError> {
    let d = c.hidden as u64;
    let wide = c.wide()? as u64;
    for _ in 0..2 {
        w.replicated +=
            2 * affine(s, c.hc_lowrank as u64, wide) + affine(s, c.hc_count as u64, wide)
                + wide * BF16;
    }
    w.replicated += c.experts as u64 * d * BF16; // the router is stored in bf16
    w.shared += 3 * affine(s, c.shared_width as u64, d) + affine(s, 1, d);
    w.split += even(c.experts as u64, world)? * 3 * affine(s, c.expert_width as u64, d);
    if kind == Kind::LinearAttention {
        let keys = c.key_width()? as u64;
        let values = c.value_width()? as u64;
        let wd = u64::from(world);
        let heads = even(c.value_heads as u64, world)?;
        let _ = even(c.key_heads as u64, world)?;
        let conv = (2 * keys + values) / wd;
        w.split += affine(s, conv, d)
            + affine(s, values / wd, d)
            + 2 * affine(s, heads, d)
            + affine(s, d, values / wd);
        w.split += conv * c.conv as u64 * BF16 + 2 * heads * BF16;
        w.replicated += c.value_dim as u64 * BF16;
    } else {
        let hd = c.head_dim as u64;
        let heads = even(c.heads as u64, world)?;
        let kv = c.kv_heads as u64 / u64::from(world.min(c.kv_heads as u32));
        w.split += affine(s, 2 * heads * hd, d)
            + affine(s, d, heads * hd)
            + 2 * affine(s, kv * hd, d);
        w.replicated += affine(
            s,
            (c.index_heads + c.index_kv_heads) as u64 * c.index_dim as u64,
            d,
        ) + 2 * hd * BF16
            + 2 * c.index_dim as u64 * BF16;
    }
    Ok(())
}

/// The weights of `c` with every matrix at `s` on one rank of `world` (none
/// of the vision tower).
///
/// Upstream: `plan.zig:66  pub fn weights`.
pub fn weights(c: &Config, s: Spec, world: u32) -> Result<Weights, PlanError> {
    let mut w = Weights::default();
    let d = c.hidden as u64;
    let wide = c.wide()? as u64;
    w.replicated +=
        affine(s, c.vocab as u64, d) + 2 * affine(s, c.hc_lowrank as u64, wide) + wide * BF16;
    w.split += affine(s, even(c.vocab as u64, world)?, d);
    for i in 0..c.layers {
        layer(c, s, c.kind(i)?, world, &mut w)?;
        if !c.ple[i] {
            continue;
        }
        let heads = c.ngram_head_count()? as u64;
        w.replicated += affine(s, wide, c.ple_dim as u64)
            + affine(s, d, c.ple_dim as u64)
            + 3 * wide * BF16
            + wide * c.ple_conv as u64 * BF16
            + (3 + 2 * heads) * 8;
        let rows = table_rows(c)?;
        let shards = c.ngram_shards as u64;
        let base = rows / shards;
        let extra = rows % shards;
        let ple_width = c.ple_dim as u64 / heads;
        w.host += (shards - extra) * affine(s, base, ple_width)
            + extra * affine(s, base + 1, ple_width);
    }
    if c.mtp.layers > 0 {
        w.replicated += 2 * affine(s, d, d)
            + (d + wide) * BF16
            + 2 * affine(s, c.hc_lowrank as u64, wide)
            + wide * BF16;
        for &kind in &c.mtp.kinds[0..c.mtp.layers] {
            layer(c, s, kind, world, &mut w)?;
        }
    }
    Ok(w)
}

/// Rows of the n-gram tables: the heads' prime table sizes together, rounded
/// up to the vocabulary divisor.
///
/// Upstream: `plan.zig:90  pub fn tableRows`.
pub fn table_rows(c: &Config) -> Result<u64, PlanError> {
    let reference = config::ple_ref(c)?;
    let mut rows: u64 = 0;
    for &n in &reference.sizes {
        rows += n as u64;
    }
    let divisor = c.ngram_divisor as u64;
    Ok(rows.div_ceil(divisor) * divisor)
}

/// A position's cache bytes on one rank: keys and values (kv_dtype bytes),
/// the indexer's raw and pooled keys (bf16).
///
/// Upstream: `plan.zig:98  pub fn tokenBytes`.
pub fn token_bytes(c: &Config, world: u32, kv_dtype: u64) -> Result<u64, PlanError> {
    let mut layers = c.mtp.layers as u64;
    for i in 0..c.layers {
        if c.kind(i)? == Kind::SparseAttention {
            layers += 1;
        }
    }
    let kv = c.kv_heads as u64 / u64::from(world.min(c.kv_heads as u32));
    let index = c.index_kv_heads as u64 * c.index_dim as u64 * BF16;
    Ok(layers
        * (2 * kv * c.head_dim as u64 * kv_dtype + index + index / c.index_ratio as u64))
}

/// A stream's state on one rank: the DeltaNet recurrences (fp32) and conv
/// tails, the PLE conv tail and history.
///
/// Upstream: `plan.zig:107  pub fn streamBytes`.
pub fn stream_bytes(c: &Config, world: u32) -> Result<u64, PlanError> {
    let mut linear = 0u64;
    for i in 0..c.layers {
        if c.kind(i)? == Kind::LinearAttention {
            linear += 1;
        }
    }
    let heads = even(c.value_heads as u64, world)?;
    let conv = c.conv_width()? as u64 / u64::from(world);
    let ple = c.ple_count as u64
        * c.ngram as u64
        * (c.ple_conv as u64 - 1)
        * c.wide()? as u64
        * BF16;
    Ok(linear
        * (heads * c.key_dim as u64 * c.value_dim as u64 * 4
            + (c.conv as u64 - 1) * conv * BF16)
        + ple)
}

/// What a rank needs at `window` positions for `streams` streams, past its
/// weights and `scratch`, against `room`.
///
/// Upstream: `plan.zig:117  pub const Fit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub weights: u64,
    pub lanes: u64,
    pub room: u64,
}

impl Fit {
    /// Upstream: `plan.zig:122  pub fn fits`.
    #[must_use]
    pub fn fits(self) -> bool {
        self.weights + self.lanes <= self.room
    }

    /// Positions one stream may hold in what the weights and `scratch` leave
    /// of `room`, or 0.
    ///
    /// Upstream: `plan.zig:127  pub fn window`.
    #[must_use]
    pub fn window(room: u64, weights_bytes: u64, scratch: u64, token: u64, stream: u64) -> u64 {
        let fixed = weights_bytes + scratch + stream;
        if fixed >= room {
            0
        } else {
            (room - fixed) / token
        }
    }
}

/// Upstream: `plan.zig:133  pub fn fit`.
#[allow(clippy::too_many_arguments)]
pub fn fit(
    c: &Config,
    s: Spec,
    world: u32,
    rank: u32,
    window: u64,
    streams: u64,
    scratch: u64,
    room: u64,
) -> Result<Fit, PlanError> {
    let w = weights(c, s, world)?;
    let lanes = streams * (window * token_bytes(c, world, BF16)? + stream_bytes(c, world)?) + scratch;
    Ok(Fit {
        weights: w.device(rank),
        lanes,
        room,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    /// Mirrors `plan.zig:139  test "the plan counts every text byte of the 3-, 4- and 6-bit checkpoints, and splits them without loss"`.
    #[test]
    fn plan_counts_every_text_byte_and_splits_without_loss() {
        let fixture = std::str::from_utf8(FIXTURE).unwrap();
        // the published checkpoints' safetensors headers, less the vision tower
        let totals = [
            ("6", 157_182_349_016u64),
            ("4", 112_311_293_016),
            ("3", 89_875_765_016),
        ];
        for (bits, bytes) in totals {
            let text = fixture.replace("\"bits\": 6", &format!("\"bits\": {bits}"));
            let c = config::parse(text.as_bytes()).unwrap();
            let one = weights(&c, c.global_affine, 1).unwrap();
            assert_eq!(bytes, one.total(1));
            for world in [2u32, 4] {
                let w = weights(&c, c.global_affine, world).unwrap();
                assert_eq!(one.host, w.host);
                assert_eq!(one.shared, w.shared);
                assert!(w.total(world) >= one.total(1)); // replicated parts add, nothing is lost
            }
        }
    }

    /// Mirrors `plan.zig:160  test "a 4-bit checkpoint fits four 30 GiB cards at the model's window; 4-bit on two 45 GiB cards leaves a shorter one"`.
    #[test]
    fn fit_cards_and_token_bytes() {
        let c = config::parse(FIXTURE).unwrap();
        let q4 = Spec::init(4, 32).unwrap();
        let q3 = Spec::init(3, 32).unwrap();
        let gib: u64 = 1 << 30;
        let v620: u64 = 28 * gib; // a V620's free memory less its reserve, near enough
        let w7800: u64 = 43 * gib;
        assert!(fit(&c, q4, 4, 0, 262144, 1, 2 * gib, v620).unwrap().fits());
        assert!(!fit(&c, q4, 1, 0, 4096, 1, 2 * gib, v620).unwrap().fits());
        assert!(!fit(&c, q4, 2, 0, 262144, 1, 2 * gib, w7800).unwrap().fits());
        assert!(fit(&c, q4, 2, 0, 65536, 1, 2 * gib, w7800).unwrap().fits());
        assert!(fit(&c, q3, 2, 0, 262144, 1, 2 * gib, w7800).unwrap().fits());
        assert_eq!(weights(&c, q4, 3).unwrap_err(), PlanError::UnevenSplit);
        // the KV and indexer bytes of a position: 13 attention layers (12 and the MTP head's), one kv head a rank past one
        assert_eq!(13 * (2 * 2 * 256 * 2 + 256 + 64), token_bytes(&c, 1, 2).unwrap());
        assert_eq!(13 * (2 * 256 * 2 + 256 + 64), token_bytes(&c, 4, 2).unwrap());
    }
}
