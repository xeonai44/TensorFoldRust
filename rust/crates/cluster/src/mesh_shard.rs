//! A tensor's share of a group, declared once: what is cut, in which units, by
//! which rule (cluster/canon.zig's).
//!
//! Port of `zig/src/fabric/mesh/shard.zig` (207 lines). It lives in the cluster
//! crate because it cuts by [`crate::canon`], which cluster owns, and cluster
//! already depends on fabric's mesh types -- fabric depending on cluster would
//! cycle.

use crate::canon;
use tensorfold_fabric::mesh::Group;

/// What is cut: a column split's output rows, a row split's input columns, a
/// whole copy, or the head's vocabulary.
///
/// Upstream: `shard.zig:7  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Column,
    Row,
    Replicated,
    Vocab,
}

/// `Canon`: canon.partition at equal weights (largest remainder, ties to the
/// lower rank); `Even`: refuse uneven.
///
/// Upstream: `shard.zig:10  pub const Rule`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rule {
    #[default]
    Canon,
    Even,
}

/// When an empty share refuses: only on the rank left empty, or on every rank
/// once units are below world.
///
/// Upstream: `shard.zig:13  pub const Empty`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Empty {
    #[default]
    Rank,
    Any,
}

/// How one tensor is cut (upstream `shard.zig:15 Decl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decl<'a> {
    pub kind: Kind,
    /// Elements per indivisible unit (1 head, 64 columns, 128 EXL3 tiles, one
    /// head's width).
    pub unit: u64,
    pub rule: Rule,
    pub empty: Empty,
    /// Widths of the segments of a packed output (q | k | v), each cut by the
    /// same rule; empty: one segment.
    pub segments: &'a [u64],
    /// Fewer units than ranks: each unit kept whole by world / units
    /// consecutive ranks (KV heads).
    pub replicate: bool,
}

impl Default for Decl<'_> {
    fn default() -> Self {
        Decl {
            kind: Kind::Column,
            unit: 0,
            rule: Rule::Canon,
            empty: Empty::Rank,
            segments: &[],
            replicate: false,
        }
    }
}

/// A rank's [lo, hi) of a tensor (upstream `shard.zig:27 Range`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub lo: u64,
    pub hi: u64,
}

impl Range {
    pub fn len(&self) -> u64 {
        self.hi - self.lo
    }

    pub fn is_empty(&self) -> bool {
        self.hi == self.lo
    }
}

/// A shard's refusal (upstream's two error sets, flat).
///
/// Upstream: `shard.zig:36  pub const Error` and `WeightsError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGroup,
    NotOnUnits,
    EmptyShare,
    Uneven,
    ReplicaMismatch,
    BadWeights,
    NotPowerOfTwo,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGroup => "BadGroup",
            Error::NotOnUnits => "NotOnUnits",
            Error::EmptyShare => "EmptyShare",
            Error::Uneven => "Uneven",
            Error::ReplicaMismatch => "ReplicaMismatch",
            Error::BadWeights => "BadWeights",
            Error::NotPowerOfTwo => "NotPowerOfTwo",
        })
    }
}

impl std::error::Error for Error {}

pub const MAX_WORLD: usize = 256;

/// The rank's range of `extent` elements, or the first of BadGroup,
/// NotOnUnits, ReplicaMismatch, Uneven, EmptyShare.
///
/// Upstream: `shard.zig:42  pub fn range`.
///
/// # Errors
/// As [`range_weighted`], the weight refusals as [`Error::BadGroup`].
pub fn range(d: Decl<'_>, extent: u64, g: Group) -> Result<Range, Error> {
    let ones = [1u64; MAX_WORLD];
    let weights = &ones[..(g.world as usize).min(MAX_WORLD)];
    range_weighted(d, extent, g, weights).map_err(|e| match e {
        Error::BadWeights | Error::NotPowerOfTwo => Error::BadGroup,
        other => other,
    })
}

/// The rank's range under per-rank capacity weights (e.g. uneven 512 GB + 256 GB
/// pairs).
///
/// Upstream: `shard.zig:51  pub fn rangeWeighted`.
///
/// # Errors
/// [`Error::BadGroup`] for a zero or oversized world or a rank past it,
/// [`Error::BadWeights`] for wrong or all-zero weights (or a zero weight under
/// `Any`), [`Error::NotOnUnits`] when the extent is not whole units,
/// [`Error::ReplicaMismatch`], [`Error::Uneven`] or [`Error::EmptyShare`].
pub fn range_weighted(
    d: Decl<'_>,
    extent: u64,
    g: Group,
    weights: &[u64],
) -> Result<Range, Error> {
    if g.world == 0 || g.world as usize > MAX_WORLD || g.rank >= g.world {
        return Err(Error::BadGroup);
    }
    if weights.len() != g.world as usize {
        return Err(Error::BadWeights);
    }
    let mut total_w: u128 = 0;
    for w in weights {
        if *w == 0 && d.empty == Empty::Any {
            return Err(Error::BadWeights);
        }
        total_w += u128::from(*w);
    }
    if total_w == 0 {
        return Err(Error::BadWeights);
    }
    if d.unit == 0 || extent % d.unit != 0 || extent / d.unit > u64::from(u32::MAX) {
        return Err(Error::NotOnUnits);
    }
    if d.kind == Kind::Replicated {
        return Ok(Range { lo: 0, hi: extent });
    }
    let units = (extent / d.unit) as u32;
    if d.replicate && units < g.world {
        if units == 0 || g.world % units != 0 {
            return Err(Error::ReplicaMismatch);
        }
        let head = g.rank / (g.world / units);
        return Ok(Range { lo: u64::from(head) * d.unit, hi: u64::from(head + 1) * d.unit });
    }
    if d.rule == Rule::Even && units % g.world != 0 {
        return Err(Error::Uneven);
    }
    if d.empty == Empty::Any && units < g.world {
        return Err(Error::EmptyShare);
    }
    let mut out = [canon::Range::default(); MAX_WORLD];
    let world = g.world as usize;
    canon::partition(units, weights, &mut out[..world]);
    if d.rule == Rule::Even {
        let want = units / g.world;
        if out[..world].iter().any(|part| part.len() != want) {
            return Err(Error::Uneven);
        }
    }
    if d.empty == Empty::Any && out[..world].iter().any(|part| part.is_empty()) {
        return Err(Error::EmptyShare);
    }
    let r = out[g.rank as usize];
    if r.is_empty() {
        return Err(Error::EmptyShare);
    }
    Ok(Range { lo: u64::from(r.begin) * d.unit, hi: u64::from(r.end) * d.unit })
}

/// Packed segment ranges under per-rank capacity weights.
///
/// Upstream: `shard.zig:85  pub fn rangesWeighted`.
///
/// # Errors
/// As [`range_weighted`], and [`Error::NotOnUnits`] when the segments do not
/// sum to the extent.
pub fn ranges_weighted<'o>(
    d: Decl<'_>,
    extent: u64,
    g: Group,
    weights: &[u64],
    out: &'o mut [Range],
) -> Result<&'o [Range], Error> {
    if d.segments.is_empty() {
        out[0] = range_weighted(d, extent, g, weights)?;
        return Ok(&out[..1]);
    }
    let mut base: u64 = 0;
    for (i, w) in d.segments.iter().enumerate() {
        let one = range_weighted(d, *w, g, weights)?;
        let end = base.checked_add(*w).ok_or(Error::NotOnUnits)?;
        if end > extent {
            return Err(Error::NotOnUnits);
        }
        out[i] = Range { lo: base + one.lo, hi: base + one.hi };
        base = end;
    }
    if base != extent {
        return Err(Error::NotOnUnits);
    }
    Ok(&out[..d.segments.len()])
}

/// Maximal aligned dyadic intervals covering rank `g.rank`'s weighted share for
/// exact canon.reduce.
///
/// Upstream: `shard.zig:103  pub fn coverWeighted`.
///
/// # Errors
/// As [`range_weighted`], and [`Error::NotPowerOfTwo`] when the units are not
/// a power of two.
pub fn cover_weighted(
    d: Decl<'_>,
    extent: u64,
    g: Group,
    weights: &[u64],
    out: &mut [canon::Range],
) -> Result<usize, Error> {
    let r = range_weighted(d, extent, g, weights)?;
    let units = (extent / d.unit) as u32;
    if !units.is_power_of_two() {
        return Err(Error::NotPowerOfTwo);
    }
    let unit_range = canon::Range { begin: (r.lo / d.unit) as u32, end: (r.hi / d.unit) as u32 };
    Ok(canon::cover(unit_range, out))
}

/// One range per segment of a packed output, each offset by the segments before
/// it (`extent` is their sum).
///
/// Upstream: `shard.zig:112  pub fn ranges`.
///
/// # Errors
/// As [`range`], and [`Error::NotOnUnits`] when the segments do not sum to the
/// extent.
pub fn ranges<'o>(
    d: Decl<'_>,
    extent: u64,
    g: Group,
    out: &'o mut [Range],
) -> Result<&'o [Range], Error> {
    if d.segments.is_empty() {
        out[0] = range(d, extent, g)?;
        return Ok(&out[..1]);
    }
    let mut base: u64 = 0;
    for (i, w) in d.segments.iter().enumerate() {
        let one = range(d, *w, g)?;
        let end = base.checked_add(*w).ok_or(Error::NotOnUnits)?;
        if end > extent {
            return Err(Error::NotOnUnits);
        }
        out[i] = Range { lo: base + one.lo, hi: base + one.hi };
        base = end;
    }
    if base != extent {
        return Err(Error::NotOnUnits);
    }
    Ok(&out[..d.segments.len()])
}

/// A range derived from `r`, num / den units for each of its units (MiniMax's
/// query heads from its key heads).
///
/// Upstream: `shard.zig:130  pub fn derived`.
pub fn derived(r: Range, num: u64, den: u64) -> Range {
    let g = num / den;
    Range { lo: r.lo * g, hi: r.hi * g }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_fabric::mesh::tensor_group;

    /// Mirrors `shard.zig:138`: canon cuts whole units, the first ranks one
    /// more, and refuses only the empty rank.
    #[test]
    fn canon_cuts_whole_units_and_refuses_only_the_empty_rank() {
        let d = Decl { kind: Kind::Column, unit: 64, ..Decl::default() };
        assert_eq!(range(d, 320, tensor_group(0, 2)), Ok(Range { lo: 0, hi: 192 }));
        assert_eq!(range(d, 320, tensor_group(1, 2)), Ok(Range { lo: 192, hi: 320 }));
        // 4 units over 5 ranks: ranks 0-3 one unit each, rank 4 none
        assert_eq!(range(d, 256, tensor_group(0, 5)), Ok(Range { lo: 0, hi: 64 }));
        assert_eq!(range(d, 256, tensor_group(4, 5)), Err(Error::EmptyShare));
        let any = Decl { empty: Empty::Any, ..d };
        assert_eq!(range(any, 256, tensor_group(0, 5)), Err(Error::EmptyShare));
    }

    /// Mirrors `shard.zig:150`: even refuses uneven splits, and replication
    /// keeps a unit on world / units ranks.
    #[test]
    fn even_refuses_uneven_and_replication_keeps_a_unit_per_head() {
        let even = Decl { kind: Kind::Column, unit: 1, rule: Rule::Even, ..Decl::default() };
        assert_eq!(range(even, 3, tensor_group(0, 4)), Err(Error::Uneven));
        assert_eq!(range(even, 8, tensor_group(1, 4)), Ok(Range { lo: 2, hi: 4 }));
        let kv = Decl { kind: Kind::Column, unit: 128, rule: Rule::Even, replicate: true, ..Decl::default() };
        assert_eq!(range(kv, 6 * 128, tensor_group(0, 4)), Err(Error::Uneven));
        assert_eq!(range(kv, 2 * 128, tensor_group(2, 4)), Ok(Range { lo: 128, hi: 256 }));
        assert_eq!(range(kv, 3 * 128, tensor_group(0, 4)), Err(Error::ReplicaMismatch));
    }

    /// Mirrors `shard.zig:160`: a replicated tensor is whole on every rank.
    #[test]
    fn a_replicated_tensor_is_whole_on_every_rank() {
        let d = Decl { kind: Kind::Replicated, unit: 1, ..Decl::default() };
        assert_eq!(range(d, 8, tensor_group(0, 2)), Ok(Range { lo: 0, hi: 8 }));
        assert_eq!(range(d, 8, tensor_group(1, 2)), Ok(Range { lo: 0, hi: 8 }));
    }

    /// Mirrors `shard.zig:166`: the group is checked first, then units.
    #[test]
    fn the_group_is_checked_first_then_units() {
        let d = Decl { kind: Kind::Column, unit: 64, rule: Rule::Even, ..Decl::default() };
        assert_eq!(range(d, 100, tensor_group(0, 0)), Err(Error::BadGroup));
        assert_eq!(range(d, 100, tensor_group(2, 2)), Err(Error::BadGroup));
        assert_eq!(range(d, 64 * 257, tensor_group(0, 257)), Err(Error::BadGroup));
        assert_eq!(range(d, 100, tensor_group(0, 3)), Err(Error::NotOnUnits));
    }

    /// Mirrors `shard.zig:174`: segments cut each part and keep their offsets.
    #[test]
    fn segments_cut_each_part_and_keep_their_offsets() {
        let d = Decl {
            kind: Kind::Column,
            unit: 1,
            rule: Rule::Even,
            segments: &[8, 4, 4],
            ..Decl::default()
        };
        let mut out = [Range { lo: 0, hi: 0 }; 3];
        let got = ranges(d, 16, tensor_group(1, 2), &mut out).unwrap();
        assert_eq!(
            got,
            [
                Range { lo: 4, hi: 8 },
                Range { lo: 10, hi: 12 },
                Range { lo: 14, hi: 16 }
            ]
        );
        assert_eq!(ranges(d, 15, tensor_group(1, 2), &mut out).err(), Some(Error::NotOnUnits));
        let big = Decl {
            kind: Kind::Column,
            unit: 1 << 31,
            segments: &[1 << 63, 1 << 63],
            ..Decl::default()
        };
        assert_eq!(ranges(big, 0, tensor_group(0, 1), &mut out).err(), Some(Error::NotOnUnits));
    }

    /// Mirrors `shard.zig:184`: weighted uneven cuts and the canonical dyadic
    /// cover preserve the exact tiling across ranks.
    #[test]
    fn weighted_cuts_and_the_dyadic_cover_tile_exactly() {
        let d = Decl { kind: Kind::Row, unit: 64, ..Decl::default() };
        // GLM-5.3 2048 intermediate split 1152 / 896 across a 512 GB + 256 GB pair (weights 9 : 7)
        assert_eq!(
            range_weighted(d, 2048, tensor_group(0, 2), &[9, 7]),
            Ok(Range { lo: 0, hi: 1152 })
        );
        assert_eq!(
            range_weighted(d, 2048, tensor_group(1, 2), &[9, 7]),
            Ok(Range { lo: 1152, hi: 2048 })
        );
        // the even rule refuses uneven weights
        let even = Decl { kind: Kind::Column, unit: 1, rule: Rule::Even, ..Decl::default() };
        assert_eq!(range_weighted(even, 64, tensor_group(0, 2), &[9, 7]), Err(Error::Uneven));
        assert_eq!(range_weighted(d, 2048, tensor_group(0, 2), &[0, 0]), Err(Error::BadWeights));
        assert_eq!(range_weighted(d, 2048, tensor_group(0, 2), &[1]), Err(Error::BadWeights));
        // the dyadic cover of [0, 18) and [18, 32): five aligned intervals tiling [0, 32)
        let mut c0 = [canon::Range::default(); 16];
        let mut c1 = [canon::Range::default(); 16];
        let n0 = cover_weighted(d, 2048, tensor_group(0, 2), &[9, 7], &mut c0).unwrap();
        let n1 = cover_weighted(d, 2048, tensor_group(1, 2), &[9, 7], &mut c1).unwrap();
        assert_eq!(n0, 2);
        assert_eq!(n1, 3);
        assert_eq!(c0[0], canon::Range { begin: 0, end: 16 });
        assert_eq!(c0[1], canon::Range { begin: 16, end: 18 });
        assert_eq!(c1[0], canon::Range { begin: 18, end: 20 });
        assert_eq!(c1[1], canon::Range { begin: 20, end: 24 });
        assert_eq!(c1[2], canon::Range { begin: 24, end: 32 });
        assert_eq!(
            cover_weighted(d, 192 * 64, tensor_group(0, 2), &[9, 7], &mut c0).err(),
            Some(Error::NotPowerOfTwo)
        );
    }
}
