//! Two-Mac uneven split (176/80 experts) and split-invariant canonical
//! reduction for Ergo (#5951).
//!
//! Port of `zig/src/families/ergo/parallel.zig` (172 lines).

use tensorfold_cluster::canon::{self, Part, Range};

use crate::config::Config;

pub const MAX_COVER: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadErgoConfig,
    BadErgoHidden,
    BadErgoGeometry,
    BadErgoHeads,
    BadErgoHeadDim,
    BadErgoWindow,
    BadErgoExperts,
    BadErgoTopk,
    BadErgoIntermediate,
    BadErgoDenseBlocks,
    BadErgoHyperparams,
    BadErgoPairWeights,
    EmptyExpertShare,
    NoHostsAvailable,
    ErgoRequiresPair,
    InsufficientPairMemory,
    InvalidCanonicalTiling,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadErgoConfig => "BadErgoConfig",
            Error::BadErgoHidden => "BadErgoHidden",
            Error::BadErgoGeometry => "BadErgoGeometry",
            Error::BadErgoHeads => "BadErgoHeads",
            Error::BadErgoHeadDim => "BadErgoHeadDim",
            Error::BadErgoWindow => "BadErgoWindow",
            Error::BadErgoExperts => "BadErgoExperts",
            Error::BadErgoTopk => "BadErgoTopk",
            Error::BadErgoIntermediate => "BadErgoIntermediate",
            Error::BadErgoDenseBlocks => "BadErgoDenseBlocks",
            Error::BadErgoHyperparams => "BadErgoHyperparams",
            Error::BadErgoPairWeights => "BadErgoPairWeights",
            Error::EmptyExpertShare => "EmptyExpertShare",
            Error::NoHostsAvailable => "NoHostsAvailable",
            Error::ErgoRequiresPair => "ErgoRequiresPair",
            Error::InsufficientPairMemory => "InsufficientPairMemory",
            Error::InvalidCanonicalTiling => "InvalidCanonicalTiling",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn validate(c: &Config) -> Result<(), Error> {
    c.validate().map_err(|e| match e {
        crate::config::Error::BadErgoHidden => Error::BadErgoHidden,
        crate::config::Error::BadErgoGeometry => Error::BadErgoGeometry,
        crate::config::Error::BadErgoHeads => Error::BadErgoHeads,
        crate::config::Error::BadErgoHeadDim => Error::BadErgoHeadDim,
        crate::config::Error::BadErgoWindow => Error::BadErgoWindow,
        crate::config::Error::BadErgoExperts => Error::BadErgoExperts,
        crate::config::Error::BadErgoTopk => Error::BadErgoTopk,
        crate::config::Error::BadErgoIntermediate => Error::BadErgoIntermediate,
        crate::config::Error::BadErgoDenseBlocks => Error::BadErgoDenseBlocks,
        crate::config::Error::BadErgoHyperparams => Error::BadErgoHyperparams,
        crate::config::Error::BadErgoConfig
        | crate::config::Error::UnsupportedModelType => Error::BadErgoConfig,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankShare {
    pub rank: u32,
    pub q_heads: Range,
    pub kv_heads: Range,
    pub experts: Range,
    pub expert_cover: [Range; MAX_COVER],
    pub expert_cover_len: usize,
}

impl RankShare {
    #[must_use]
    pub fn expert_intervals(&self) -> &[Range] {
        &self.expert_cover[..self.expert_cover_len]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairPlan {
    pub weights: [u64; 2],
    pub ranks: [RankShare; 2],
}

impl PairPlan {
    /// Upstream: `parallel.zig  pub fn init`.
    pub fn init(cfg: Config, weights: [u64; 2]) -> Result<PairPlan, Error> {
        validate(&cfg)?;
        if weights[0] == 0 || weights[1] == 0 {
            return Err(Error::BadErgoPairWeights);
        }
        if cfg.heads % 2 != 0 || cfg.kv_heads % 2 != 0 {
            return Err(Error::BadErgoHeads);
        }
        let mut exp_ranges = [Range::default(); 2];
        canon::partition(cfg.experts, &weights, &mut exp_ranges);
        if exp_ranges[0].is_empty() || exp_ranges[1].is_empty() {
            return Err(Error::EmptyExpertShare);
        }
        let mut ranks = [RankShare {
            rank: 0,
            q_heads: Range::default(),
            kv_heads: Range::default(),
            experts: Range::default(),
            expert_cover: [Range::default(); MAX_COVER],
            expert_cover_len: 0,
        }; 2];
        let q_half = cfg.heads / 2;
        let kv_half = cfg.kv_heads / 2;
        for r in 0..2 {
            let mut cov = [Range::default(); MAX_COVER];
            let n = canon::cover(exp_ranges[r], &mut cov);
            ranks[r] = RankShare {
                rank: r as u32,
                q_heads: Range {
                    begin: (r as u32) * q_half,
                    end: ((r + 1) as u32) * q_half,
                },
                kv_heads: Range {
                    begin: (r as u32) * kv_half,
                    end: ((r + 1) as u32) * kv_half,
                },
                experts: exp_ranges[r],
                expert_cover: cov,
                expert_cover_len: n,
            };
        }
        Ok(PairPlan { weights, ranks })
    }

    /// Upstream: `parallel.zig  pub fn totalExpertIntervals`.
    #[must_use]
    pub fn total_expert_intervals(&self) -> usize {
        self.ranks[0].expert_cover_len + self.ranks[1].expert_cover_len
    }
}

/// Synthetic-only admission guard: the sample geometry's estimate refuses one
/// host by name.
///
/// Upstream: `parallel.zig  pub fn checkAdmission`.
pub fn check_admission(cfg: Config, host_ram_bytes: &[u64]) -> Result<(), Error> {
    validate(&cfg)?;
    if host_ram_bytes.is_empty() {
        return Err(Error::NoHostsAvailable);
    }
    let need = cfg.estimated_weight_bytes();
    let mut total_usable: u128 = 0;
    for ram in host_ram_bytes {
        total_usable += (u128::from(*ram) * 3) / 4;
    }
    if host_ram_bytes.len() == 1 && total_usable < u128::from(need) {
        return Err(Error::ErgoRequiresPair);
    }
    if total_usable < u128::from(need) {
        return Err(Error::InsufficientPairMemory);
    }
    Ok(())
}

/// Whether `parts` tile `[0, units)` with aligned power-of-two intervals.
fn tiles(units: u32, parts: &[Part<'_>]) -> bool {
    let mut covered: u64 = 0;
    for (i, p) in parts.iter().enumerate() {
        let r = p.range;
        if r.begin >= r.end || r.end > units {
            return false;
        }
        let size = r.end - r.begin;
        if !size.is_power_of_two() || r.begin % size != 0 {
            return false;
        }
        for q in &parts[..i] {
            if r.begin < q.range.end && q.range.begin < r.end {
                return false;
            }
        }
        covered += u64::from(size);
    }
    covered == u64::from(units)
}

/// Reduces per-expert weighted outputs across arbitrary rank splits in
/// canonical binary-tree order over [0, experts).
///
/// Upstream: `parallel.zig  pub fn reduceExpertsCanonical`.
pub fn reduce_experts_canonical(
    experts: u32,
    expert_outputs: &[&[f32]],
    weights: &[u64],
    out: &mut [f32],
) -> Result<(), Error> {
    if !experts.is_power_of_two() || expert_outputs.len() != experts as usize {
        return Err(Error::BadErgoExperts);
    }
    let world = weights.len();
    let mut ranges = vec![Range::default(); world];
    canon::partition(experts, weights, &mut ranges);
    let mut backed: Vec<(Range, Vec<f32>)> = Vec::new();
    let mut cov = [Range::default(); MAX_COVER];
    for r in 0..world {
        let n = canon::cover(ranges[r], &mut cov);
        for iv in &cov[..n] {
            let mut buf = vec![0.0f32; out.len()];
            for (col, dst) in buf.iter_mut().enumerate() {
                *dst = canon::subtree(
                    &expert_outputs[ranges[r].begin as usize..ranges[r].end as usize],
                    ranges[r].begin,
                    iv.begin,
                    iv.end,
                    col,
                );
            }
            backed.push((*iv, buf));
        }
    }
    let parts: Vec<Part<'_>> = backed
        .iter()
        .map(|(range, data)| Part {
            range: *range,
            data: data.as_slice(),
        })
        .collect();
    if !tiles(experts, &parts) {
        return Err(Error::InvalidCanonicalTiling);
    }
    canon::reduce(experts, &parts, out);
    Ok(())
}
