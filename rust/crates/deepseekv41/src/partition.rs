//! A rank's weight partition by 128-value blocks, or by output groups.
//!
//! Port of `zig/src/families/deepseek_v41/partition.zig` (57 lines). The
//! upstream `canon.partition` call is inlined here for equal weights (the
//! same largest-remainder rule as `tensorfold_cluster::canon::partition`,
//! `canon.zig:15`), avoiding a build dependency on the cluster crate.

use tensorfold_core::exl3_layout::{self, Group, Part, Split};

/// Why a split was refused (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SplitNotOnBlocks,
    SplitNotOnGroups,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::SplitNotOnGroups => "SplitNotOnGroups",
        })
    }
}

impl std::error::Error for Error {}

impl From<exl3_layout::Error> for Error {
    fn from(e: exl3_layout::Error) -> Self {
        match e {
            exl3_layout::Error::SplitNotOnBlocks => Error::SplitNotOnBlocks,
            _ => Error::SplitNotOnGroups,
        }
    }
}

/// A rank's contiguous share: `lo` and `len` in elements
/// (upstream `partition.zig:4  pub const Share`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub lo: u32,
    pub len: u32,
}

/// A rank's slice of `width` elements, on whole 128-value blocks
/// (upstream `partition.zig:6  pub fn share`).
///
/// # Errors
/// [`Error::SplitNotOnBlocks`] for an impossible world/rank or a width that
/// does not divide into at least `world` blocks.
pub fn share(width: u32, rank: usize, world: usize) -> Result<Share, Error> {
    if world == 0 || rank >= world || width % 128 != 0 || ((width / 128) as usize) < world {
        return Err(Error::SplitNotOnBlocks);
    }
    let blocks = (width / 128) as usize;
    let base = blocks / world;
    let extra = blocks % world;
    Ok(Share {
        lo: ((rank * base + rank.min(extra)) * 128) as u32,
        len: ((base + usize::from(rank < extra)) * 128) as u32,
    })
}

/// Equal-weight contiguous partition of `groups` over `world` ranks, as
/// `canon.partition(groups, ones[0..world], ranges[0..world])` returns it
/// (`canon.zig:15  pub fn partition`). Returns `(begin, len)` per rank.
fn equal_groups(groups: u32, world: usize) -> Vec<(u32, u32)> {
    let weights = vec![1u64; world];
    let mut total: u128 = 0;
    for w in &weights {
        total += u128::from(*w);
    }
    let mut share = vec![0u32; world];
    let mut rest = vec![0u128; world];
    let mut given = 0u32;
    for (i, w) in weights.iter().enumerate() {
        if total == 0 {
            break;
        }
        let exact = u128::from(groups) * u128::from(*w);
        share[i] = (exact / total) as u32;
        rest[i] = exact % total;
        given += share[i];
    }
    while given < groups {
        let mut best = 0usize;
        for i in 0..weights.len() {
            if total == 0
                || rest[i] > rest[best]
                || (rest[best] == 0 && weights[best] == 0 && weights[i] > 0)
            {
                best = i;
            }
        }
        share[best] += 1;
        rest[best] = 0;
        given += 1;
    }
    let mut out = Vec::with_capacity(world);
    let mut at = 0u32;
    for s in share {
        out.push((at, s));
        at += s;
    }
    out
}

/// A rank's whole output groups by canon's rule: heads, `wq_b` columns and
/// `wo_b` rows all follow them.
///
/// Upstream: `partition.zig:13  pub fn outputGroups`.
///
/// # Errors
/// [`Error::SplitNotOnGroups`] for an impossible world/rank or fewer groups
/// than ranks.
pub fn output_groups(groups: u32, rank: usize, world: usize) -> Result<Share, Error> {
    if world == 0 || world > 256 || rank >= world || groups < world as u32 {
        return Err(Error::SplitNotOnGroups);
    }
    let ranges = equal_groups(groups, world);
    let (lo, len) = ranges[rank];
    Ok(Share { lo, len })
}

/// A rank's slice of `width` elements laid out by output group.
///
/// Upstream: `partition.zig:22  pub fn outputShare`.
///
/// # Errors
/// [`Error::SplitNotOnGroups`] when `groups` is zero or does not divide
/// `width`, or the group partition is refused.
pub fn output_share(width: u32, groups: u32, rank: usize, world: usize) -> Result<Share, Error> {
    if groups == 0 || width % groups != 0 {
        return Err(Error::SplitNotOnGroups);
    }
    let g = output_groups(groups, rank, world)?;
    let unit = width / groups;
    Ok(Share {
        lo: g.lo * unit,
        len: g.len * unit,
    })
}

/// A rank's slice of an EXL3 group by `split`.
///
/// Upstream: `partition.zig:28  pub fn group`.
///
/// # Errors
/// [`Error::SplitNotOnBlocks`] for a split that does not land on 128-value
/// blocks.
pub fn group(g: Group, split: Split, rank: u32, world: u32) -> Result<Part, Error> {
    if split == Split::Whole {
        return Ok(g.part(split, rank, world)?);
    }
    let width = if split == Split::Row { g.k() } else { g.n() };
    slice(g, split, share(width, rank as usize, world as usize)?, rank, world)
}

/// `group`, with the split following whole output groups and still on whole
/// blocks.
///
/// Upstream: `partition.zig:34  pub fn outputGroup`.
///
/// # Errors
/// [`Error::SplitNotOnBlocks`] or [`Error::SplitNotOnGroups`].
pub fn output_group(
    g: Group,
    split: Split,
    groups: u32,
    rank: u32,
    world: u32,
) -> Result<Part, Error> {
    if split == Split::Whole {
        return Ok(g.part(split, rank, world)?);
    }
    let width = if split == Split::Row { g.k() } else { g.n() };
    let s = output_share(width, groups, rank as usize, world as usize)?;
    if s.lo % 128 != 0 || s.len % 128 != 0 {
        return Err(Error::SplitNotOnBlocks);
    }
    slice(g, split, s, rank, world)
}

/// `slice` (`partition.zig:46`).
fn slice(g: Group, split: Split, s: Share, rank: u32, world: u32) -> Result<Part, Error> {
    let mut p = g.part(Split::Whole, rank, world)?;
    let tiles = s.len / 16;
    let lo = u64::from(s.lo);
    let len = u64::from(s.len);
    if split == Split::Row {
        p.group.k_tiles = tiles;
        let row = u64::from(g.n_tiles) * g.tile_bytes();
        p.trellis = exl3_layout::Span {
            offset: (lo / 16) * row,
            len: u64::from(tiles) * row,
            ..Default::default()
        };
        p.suh = exl3_layout::Span {
            offset: 2 * lo,
            len: 2 * len,
            ..Default::default()
        };
    } else {
        p.group.n_tiles = tiles;
        p.trellis = exl3_layout::Span {
            offset: (lo / 16) * g.tile_bytes(),
            len: u64::from(tiles) * g.tile_bytes(),
            stride: u64::from(g.n_tiles) * g.tile_bytes(),
            count: u64::from(g.k_tiles),
        };
        p.svh = exl3_layout::Span {
            offset: 2 * lo,
            len: 2 * len,
            ..Default::default()
        };
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `share`, `outputGroups` and `outputShare` arithmetic
    /// (the upstream file has no tests).
    #[test]
    fn port_added_shares_land_on_blocks_and_groups() {
        assert_eq!(
            Ok(Share { lo: 0, len: 128 }),
            share(384, 0, 3)
        );
        assert_eq!(
            Ok(Share { lo: 256, len: 128 }),
            share(384, 2, 3)
        );
        assert_eq!(Err(Error::SplitNotOnBlocks), share(128, 0, 2));
        assert_eq!(Err(Error::SplitNotOnBlocks), share(384, 3, 3));
        // 8 output groups over 2 ranks: 4 each
        assert_eq!(Ok(Share { lo: 4, len: 4 }), output_groups(8, 1, 2));
        // 5 groups over 2 ranks: the lower rank takes the extra group
        assert_eq!(Ok(Share { lo: 3, len: 2 }), output_groups(5, 1, 2));
        assert_eq!(Ok(Share { lo: 0, len: 3 }), output_groups(5, 0, 2));
        assert_eq!(
            Ok(Share { lo: 128, len: 128 }),
            output_share(384, 6, 1, 3)
        );
        assert_eq!(
            Err(Error::SplitNotOnGroups),
            output_share(384, 5, 0, 2)
        );
    }
}
