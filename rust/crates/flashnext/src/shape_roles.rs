//! Dispatch grids and threadgroups of the recorded Flash Next roles at another
//! shape; the recorded table is 125B's.
//!
//! Port of `zig/src/families/flashnext/shape_roles.zig` (78 lines).

use crate::roles_gen::Entry;
use crate::shape::{Id, Shape};
use crate::shape_sources::{self, Kind};

/// `e` as launched at shape `s`: the recorded entry for 125B, else its
/// role's grid and threadgroup from the shape.
///
/// Upstream: `shape_roles.zig:11  pub fn entryFor`.
#[must_use]
pub fn entry_for(s: Shape, e: Entry) -> Entry {
    if s.id == Id::Flashnext125b {
        return e;
    }
    derived(s, e)
}

/// A site's row count (the width after its last bar) and whether it is the
/// final hyper-connection mix.
struct Site {
    rows: usize,
    mix: bool,
}

impl Site {
    fn of(site: &str) -> Site {
        let bar = site.rfind('|').expect("site bar");
        Site {
            rows: site[bar + 1..].parse().expect("site rows"),
            mix: site[..bar].ends_with("mix"),
        }
    }
}

fn up(n: usize, per: usize) -> usize {
    n.div_ceil(per)
}

fn put(out: &mut Entry, grid: [usize; 3], tg: [usize; 3]) {
    for i in 0..3 {
        out.grid[i] = grid[i] as u32;
        out.tg[i] = tg[i] as u32;
    }
}

/// The grid and threadgroup shape `s` gives the role of `e`, for any shape;
/// roles that read no shape keep theirs.
///
/// Upstream: `shape_roles.zig:49  pub fn derived`.
#[must_use]
pub fn derived(s: Shape, e: Entry) -> Entry {
    let Some(kind) = shape_sources::role_kind(e.file) else {
        return e;
    };
    if matches!(kind, Kind::Independent | Kind::RmsRows) {
        return e;
    }
    let site = Site::of(e.site);
    let r = site.rows;
    let wide = s.wide();
    let tiles = wide / 1024;
    let down = if site.mix { s.hc_lowrank } else { s.hc_down_width() };
    let mut out = e;
    match kind {
        Kind::Embed | Kind::HcNormNone | Kind::HcNormPlain | Kind::HcNormGrouped => {
            put(&mut out, [s.hidden, r, 1], [256, 1, 1]);
        }
        Kind::PleLookup => put(
            &mut out,
            [s.ngram_row_dim(), s.ngram_total_heads(), r],
            [s.ngram_row_dim(), 1, 1],
        ),
        Kind::PleGate => put(&mut out, [s.hc_count * 256, r, 1], [256, 1, 1]),
        Kind::PleConv => put(&mut out, [wide, r, 1], [256, 1, 1]),
        Kind::HcDownRow => put(
            &mut out,
            [up(down, 32) * 1024, tiles, r],
            [1024, 1, 1],
        ),
        Kind::HcDownMma => put(
            &mut out,
            [up(down, 8) * 256, tiles, up(r, 8)],
            [256, 1, 1],
        ),
        Kind::HcUpRow => put(
            &mut out,
            [s.hidden / 8 * s.hc_lowrank, 1, r],
            [s.hc_lowrank, 1, 1],
        ),
        Kind::HcUpMma => put(
            &mut out,
            [
                s.hidden / if r <= 4 { 8 } else { 16 } * 128,
                up(r, 8),
                1,
            ],
            [128, 1, 1],
        ),
        Kind::Gdn => put(&mut out, [s.value_heads * 1024, 1, 1], [1024, 1, 1]),
        Kind::AttnPrep => put(
            &mut out,
            [256, s.heads + s.kv_heads + s.index_heads, r],
            [256, 1, 1],
        ),
        Kind::AttnParts => put(&mut out, [s.heads * 256, r, 16], [256, 1, 1]),
        Kind::AttnMerge => put(&mut out, [256, s.heads, r], [256, 1, 1]),
        Kind::Router => put(&mut out, [up(s.router_rows(), 8) * 256, 1, 1], [256, 1, 1]),
        Kind::ExpertGateup => put(
            &mut out,
            [64, s.expert_width / 8, r * s.expert_slots()],
            [64, 1, 1],
        ),
        Kind::ExpertDown => put(
            &mut out,
            [64, s.hidden / 8, up(r * s.expert_slots(), 2)],
            [64, 1, 1],
        ),
        Kind::Independent | Kind::RmsRows => unreachable!(),
    }
    out
}
