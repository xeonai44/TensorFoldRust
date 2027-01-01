//! Two-Mac uneven TP and draft/loop policy for GLM-5.3 MLX 4-bit via dyadic
//! `canon.reduce`.
//!
//! Port of `zig/src/cluster/glm_pair_plan.zig` (198 lines). The pair plan
//! (weighted intermediate cuts and their exact dyadic covers), the host
//! canonical reduction over arbitrary uneven ranks and the pair serve policy
//! validation are ported. Device pair transport and sessions stay unported.

use crate::canon;
use crate::mesh_shard::{self, Decl, Kind, MAX_WORLD, Range, Rule};
use tensorfold_fabric::mesh::tensor_group;

/// The GLM-5.3 pair's dimensions (`zig/src/cluster/glm_pair_plan.zig:8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlmDims {
    pub heads: u32,
    pub routed_inter: u32,
    pub shared_inter: u32,
    pub dense_inter: u32,
    pub unit: u32,
}

impl Default for GlmDims {
    fn default() -> GlmDims {
        GlmDims {
            heads: 64,
            routed_inter: 2048,
            shared_inter: 2048,
            dense_inter: 12288,
            unit: 64,
        }
    }
}

/// Most dyadic intervals a rank's routed cover may hold (upstream `:17 max_cover`).
pub const MAX_COVER: usize = 16;

/// One rank's weighted cuts and the exact dyadic cover of its routed share
/// (upstream `:19 RankPlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankPlan {
    pub rank: u32,
    pub heads: Range,
    pub routed_inter: Range,
    pub shared_inter: Range,
    pub dense_inter: Range,
    pub routed_cover: [canon::Range; MAX_COVER],
    pub routed_cover_len: usize,
}

impl RankPlan {
    /// The covered routed intervals (upstream `routedIntervals` `:28`).
    pub fn routed_intervals(&self) -> &[canon::Range] {
        &self.routed_cover[..self.routed_cover_len]
    }
}

/// A two-Mac pair plan (upstream `:31 PairPlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairPlan {
    pub dims: GlmDims,
    pub weights: [u64; 2],
    pub ranks: [RankPlan; 2],
}

impl PairPlan {
    /// Plans 2-Mac even heads (32/32) and weighted intermediate channels with
    /// dyadic canon intervals.
    ///
    /// Upstream: `glm_pair_plan.zig:37  pub fn init`. The upstream error set is
    /// `shard.WeightsError`; the port's `mesh_shard::Error` keeps the same
    /// names (the flat error set already used across `mesh_shard`).
    pub fn init(weights: [u64; 2], dims: GlmDims) -> Result<PairPlan, mesh_shard::Error> {
        let head_decl = Decl {
            kind: Kind::Column,
            unit: 1,
            rule: Rule::Even,
            ..Decl::default()
        };
        let inter_decl = Decl {
            kind: Kind::Row,
            unit: u64::from(dims.unit),
            ..Decl::default()
        };
        let mut ranks = [RankPlan {
            rank: 0,
            heads: Range { lo: 0, hi: 0 },
            routed_inter: Range { lo: 0, hi: 0 },
            shared_inter: Range { lo: 0, hi: 0 },
            dense_inter: Range { lo: 0, hi: 0 },
            routed_cover: [canon::Range::default(); MAX_COVER],
            routed_cover_len: 0,
        }; 2];
        for (r, slot) in ranks.iter_mut().enumerate() {
            let g = tensor_group(r as u32, 2);
            let heads = mesh_shard::range(head_decl, u64::from(dims.heads), g)?;
            let routed =
                mesh_shard::range_weighted(inter_decl, u64::from(dims.routed_inter), g, &weights)?;
            let shared =
                mesh_shard::range_weighted(inter_decl, u64::from(dims.shared_inter), g, &weights)?;
            let dense =
                mesh_shard::range_weighted(inter_decl, u64::from(dims.dense_inter), g, &weights)?;
            let mut cov = [canon::Range::default(); MAX_COVER];
            let n = mesh_shard::cover_weighted(
                inter_decl,
                u64::from(dims.routed_inter),
                g,
                &weights,
                &mut cov,
            )?;
            *slot = RankPlan {
                rank: r as u32,
                heads,
                routed_inter: routed,
                shared_inter: shared,
                dense_inter: dense,
                routed_cover: cov,
                routed_cover_len: n,
            };
        }
        Ok(PairPlan {
            dims,
            weights,
            ranks,
        })
    }

    /// Total dyadic intervals both ranks exchange (upstream `:62`).
    pub fn total_exchanged_intervals(&self) -> usize {
        self.ranks[0].routed_cover_len + self.ranks[1].routed_cover_len
    }
}

/// Draft mode of the pair serve policy (upstream `:67 DraftMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftMode {
    None,
    #[default]
    Mtp,
    DsparkMtp,
}

/// Refusals of the pair serve policy (upstream `:70 PolicyError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    NonCanonicalRankSum,
    LoopedInferenceUnsupported,
    PairDraftBatchingRequired,
    PairDraftPrefixReuseRequired,
    PairDraftLogprobsRequired,
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PolicyError::NonCanonicalRankSum => "NonCanonicalRankSum",
            PolicyError::LoopedInferenceUnsupported => "LoopedInferenceUnsupported",
            PolicyError::PairDraftBatchingRequired => "PairDraftBatchingRequired",
            PolicyError::PairDraftPrefixReuseRequired => "PairDraftPrefixReuseRequired",
            PolicyError::PairDraftLogprobsRequired => "PairDraftLogprobsRequired",
        })
    }
}

impl std::error::Error for PolicyError {}

/// Pair serve policy (upstream `:77 PairServePolicy`). The optional looped
/// adapter name is owned in the port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairServePolicy {
    pub draft: DraftMode,
    pub rank_order_sum: bool,
    pub looped_adapter: Option<String>,
    pub batch_streams: u32,
    pub prefix_reuse: bool,
    pub logprobs_supported: bool,
}

impl Default for PairServePolicy {
    fn default() -> PairServePolicy {
        PairServePolicy {
            draft: DraftMode::Mtp,
            rank_order_sum: false,
            looped_adapter: None,
            batch_streams: 4,
            prefix_reuse: true,
            logprobs_supported: true,
        }
    }
}

/// Enforces the pair policy: canonical reductions, MTP default or opt-in
/// DSpark+MTP, LoopCD+ refusal.
///
/// Upstream: `glm_pair_plan.zig:87  pub fn validatePolicy`.
pub fn validate_policy(p: &PairServePolicy) -> Result<(), PolicyError> {
    if p.rank_order_sum {
        return Err(PolicyError::NonCanonicalRankSum);
    }
    if p.looped_adapter.is_some() {
        return Err(PolicyError::LoopedInferenceUnsupported);
    }
    if p.draft == DraftMode::DsparkMtp {
        if p.batch_streams < 4 {
            return Err(PolicyError::PairDraftBatchingRequired);
        }
        if !p.prefix_reuse {
            return Err(PolicyError::PairDraftPrefixReuseRequired);
        }
        if !p.logprobs_supported {
            return Err(PolicyError::PairDraftLogprobsRequired);
        }
    }
    Ok(())
}

/// Refusals of the host canonical reduction. Upstream returns any error (the
/// allocator's or `InvalidCanonicalTiling`); the port has no allocator and
/// refuses malformed shapes with `InvalidCanonicalTiling`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceError {
    InvalidCanonicalTiling,
}

impl std::fmt::Display for ReduceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidCanonicalTiling")
    }
}

impl std::error::Error for ReduceError {}

/// Evaluates canonical reduction across arbitrary uneven ranks from per-unit
/// partials.
///
/// Upstream: `glm_pair_plan.zig:98  fn reduceFromUnits`. Labelled adaptation:
/// owned part buffers replace the allocator; out-of-range shapes return
/// `InvalidCanonicalTiling` instead of trapping.
pub fn reduce_from_units(
    units: u32,
    unit_partials: &[&[f32]],
    weights: &[u64],
    out: &mut [f32],
) -> Result<(), ReduceError> {
    let world = weights.len();
    if world == 0
        || world > MAX_WORLD
        || units == 0
        || !units.is_power_of_two()
        || units as usize > unit_partials.len()
        || unit_partials[..units as usize]
            .iter()
            .any(|s| s.len() < out.len())
    {
        return Err(ReduceError::InvalidCanonicalTiling);
    }
    let mut ranges = [canon::Range::default(); MAX_WORLD];
    canon::partition(units, weights, &mut ranges[..world]);
    let mut covers: Vec<canon::Range> = Vec::new();
    let mut ranges_for_cover: Vec<(usize, canon::Range)> = Vec::new();
    for (r, range) in ranges[..world].iter().enumerate() {
        // `canon::cover` writes one entry per dyadic interval; a u32 range
        // decomposes into at most 62, so 64 slots never overflow.
        let mut cov = [canon::Range::default(); 64];
        let n = canon::cover(*range, &mut cov);
        for iv in &cov[..n] {
            covers.push(*iv);
            ranges_for_cover.push((r, *range));
        }
    }
    let mut buffers: Vec<Vec<f32>> = Vec::with_capacity(covers.len());
    let mut part_meta: Vec<(usize, canon::Range)> = Vec::with_capacity(covers.len());
    for (i, iv) in covers.iter().enumerate() {
        let (_, range) = ranges_for_cover[i];
        let row = &unit_partials[range.begin as usize..range.end as usize];
        let mut buf = vec![0f32; out.len()];
        for (col, dst) in buf.iter_mut().enumerate() {
            *dst = canon::subtree(row, range.begin, iv.begin, iv.end, col);
        }
        part_meta.push((buffers.len(), *iv));
        buffers.push(buf);
    }
    let parts: Vec<canon::Part<'_>> = part_meta
        .iter()
        .map(|(i, iv)| canon::Part {
            range: *iv,
            data: &buffers[*i],
        })
        .collect();
    if !canon::tiles(units, &parts) {
        return Err(ReduceError::InvalidCanonicalTiling);
    }
    canon::reduce(units, &parts, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `glm_pair_plan.zig:128` (the Zig test's PRNG is replaced by a
    /// deterministic splitmix64 stand-in over [-2, 2)).
    #[test]
    fn glm_ax_pair_1152_896_uneven_split_produces_5_dyadic_intervals_and_bit_exact_reduction() {
        let plan = PairPlan::init([9, 7], GlmDims::default()).expect("plan");
        assert_eq!(plan.ranks[0].heads, Range { lo: 0, hi: 32 });
        assert_eq!(plan.ranks[1].heads, Range { lo: 32, hi: 64 });
        assert_eq!(plan.ranks[0].routed_inter, Range { lo: 0, hi: 1152 });
        assert_eq!(plan.ranks[1].routed_inter, Range { lo: 1152, hi: 2048 });
        assert_eq!(plan.total_exchanged_intervals(), 5);

        const UNITS: usize = 32;
        const WIDTH: usize = 16;
        let mut state: u64 = 5921;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
        };
        let mut backing = [[0f32; WIDTH]; UNITS];
        for (u, row) in backing.iter_mut().enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                *value = match u {
                    0 => 16_777_216.0,
                    17 => -16_777_216.0,
                    18 => 0.125 * (c + 1) as f32,
                    _ => (next() - 0.5) * 4.0,
                };
            }
        }
        let slices: Vec<&[f32]> = backing.iter().map(|row| row.as_slice()).collect();

        let mut solo = [0f32; WIDTH];
        reduce_from_units(UNITS as u32, &slices, &[1], &mut solo).expect("solo");

        let weight_sets: [&[u64]; 4] = [&[9, 7], &[2, 1], &[1, 1], &[5, 3, 2, 2]];
        for weights in weight_sets {
            let mut got = [0f32; WIDTH];
            reduce_from_units(UNITS as u32, &slices, weights, &mut got).expect("split");
            for (want_v, got_v) in solo.iter().zip(&got) {
                assert_eq!(want_v.to_bits(), got_v.to_bits(), "weights {weights:?}");
            }
        }

        // Planted control: naive rank-order (sum rank 0 then add rank 1) on
        // 1152/896 drifts from solo.
        let mut naive = [0f32; WIDTH];
        for (c, out) in naive.iter_mut().enumerate() {
            let mut r0 = 0f32;
            for row in &backing[..18] {
                r0 += row[c];
            }
            let mut r1 = 0f32;
            for row in &backing[18..] {
                r1 += row[c];
            }
            *out = r0 + r1;
        }
        let diffs = solo
            .iter()
            .zip(&naive)
            .filter(|(want, bad)| want.to_bits() != bad.to_bits())
            .count();
        assert!(diffs > 0);
    }

    /// Upstream: `glm_pair_plan.zig:190  test "glm_ax pair policy: MTP default,
    /// validated DSpark+MTP opt-in, and named LoopCD+ refusal"`.
    #[test]
    fn glm_ax_pair_policy_mtp_default_validated_dspark_opt_in_and_named_loopcd_refusal() {
        assert_eq!(validate_policy(&PairServePolicy::default()), Ok(()));
        assert_eq!(
            validate_policy(&PairServePolicy {
                draft: DraftMode::DsparkMtp,
                batch_streams: 4,
                prefix_reuse: true,
                logprobs_supported: true,
                ..PairServePolicy::default()
            }),
            Ok(())
        );
        assert_eq!(
            validate_policy(&PairServePolicy {
                rank_order_sum: true,
                ..Default::default()
            }),
            Err(PolicyError::NonCanonicalRankSum)
        );
        assert_eq!(
            validate_policy(&PairServePolicy {
                looped_adapter: Some("loopcd.safetensors".to_string()),
                ..Default::default()
            }),
            Err(PolicyError::LoopedInferenceUnsupported)
        );
        assert_eq!(
            validate_policy(&PairServePolicy {
                draft: DraftMode::DsparkMtp,
                batch_streams: 2,
                ..Default::default()
            }),
            Err(PolicyError::PairDraftBatchingRequired)
        );
        assert_eq!(
            validate_policy(&PairServePolicy {
                draft: DraftMode::DsparkMtp,
                prefix_reuse: false,
                ..Default::default()
            }),
            Err(PolicyError::PairDraftPrefixReuseRequired)
        );
        assert_eq!(
            validate_policy(&PairServePolicy {
                draft: DraftMode::DsparkMtp,
                logprobs_supported: false,
                ..Default::default()
            }),
            Err(PolicyError::PairDraftLogprobsRequired)
        );
    }

    /// Port-added: weighted covers tile each ranked axis with aligned dyadic
    /// intervals, the shared/dense cuts stay whole, bad weights refuse, and
    /// `reduce_from_units` refuses malformed shapes without trapping.
    #[test]
    fn weighted_plan_covers_are_aligned_and_malformed_reduction_refuses() {
        let plan = PairPlan::init([2, 1], GlmDims::default()).expect("2:1 plan");
        for rank in &plan.ranks {
            assert_eq!(rank.heads.len(), 32);
            assert_eq!(
                rank.shared_inter.len(),
                if rank.rank == 0 { 1344 } else { 704 }
            );
            assert_eq!(
                rank.dense_inter.len(),
                if rank.rank == 0 { 8192 } else { 4096 }
            );
            let intervals = rank.routed_intervals();
            assert!(!intervals.is_empty());
            assert_eq!(
                intervals[0].begin,
                (rank.routed_inter.lo / u64::from(plan.dims.unit)) as u32
            );
            assert_eq!(
                intervals[intervals.len() - 1].end,
                (rank.routed_inter.hi / u64::from(plan.dims.unit)) as u32
            );
            let mut at = intervals[0].begin;
            for iv in intervals {
                assert_eq!(iv.begin, at);
                let size = iv.end - iv.begin;
                assert!(size.is_power_of_two());
                assert_eq!(iv.begin % size, 0);
                at = iv.end;
            }
            assert_eq!(
                at,
                (rank.routed_inter.hi / u64::from(plan.dims.unit)) as u32
            );
        }
        assert_eq!(plan.ranks[0].routed_inter, Range { lo: 0, hi: 1344 });
        assert_eq!(plan.ranks[1].routed_inter, Range { lo: 1344, hi: 2048 });
        assert_eq!(
            PairPlan::init([0, 0], GlmDims::default()),
            Err(mesh_shard::Error::BadWeights)
        );
        let tiny: [&[f32]; 2] = [&[1.0, 2.0], &[3.0]];
        let mut out = [0f32; 2];
        assert_eq!(
            reduce_from_units(2, &tiny, &[1], &mut out),
            Err(ReduceError::InvalidCanonicalTiling)
        );
        assert_eq!(
            reduce_from_units(0, &tiny, &[1], &mut out),
            Err(ReduceError::InvalidCanonicalTiling)
        );
        assert_eq!(
            reduce_from_units(2, &tiny, &[], &mut out),
            Err(ReduceError::InvalidCanonicalTiling)
        );
        // 3 units is not a power of two: canon.reduce has no tree for it.
        let three: [&[f32]; 3] = [&[1.0], &[2.0], &[3.0]];
        assert_eq!(
            reduce_from_units(3, &three, &[1], &mut out[..1]),
            Err(ReduceError::InvalidCanonicalTiling)
        );
    }
}
