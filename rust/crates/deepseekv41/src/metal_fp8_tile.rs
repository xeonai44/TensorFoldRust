//! Host shape and split selection for DeepSeek V4.1 release FP8 dense rows
//! on the Metal simdgroup-MMA tile.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/fp8_tile.zig`
//! (`Out`, `Call`, `Batch`, `max_rows`, `max_lanes`, `Form`, `padded`,
//! `formOf`, `formFor`, `valid`, `fits`, `minRows`, `takes`; inline walk
//! `:108`). Metal pipelines, encoders and dispatches stay device gaps.

/// Output element type (`fp8_tile.zig:7  pub const Out`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Out {
    #[default]
    F32,
    Bf16,
}

/// A dense row call (`fp8_tile.zig:8  pub const Call`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Call {
    pub k: u32,
    pub n: u32,
    pub rows: u32,
    pub out: Out,
}

/// Launches of one call shape in grid y (`fp8_tile.zig:10  pub const Batch`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    pub n: u32,
    pub xs: i64,
    pub ws: i64,
    pub ss: i64,
    pub ys: i64,
}

/// Most rows one tile launch takes (`fp8_tile.zig:13  pub const max_rows`).
pub const MAX_ROWS: u32 = 16;

/// Simdgroups a threadgroup's K split takes at most, times its 8-column
/// blocks (`fp8_tile.zig:15  pub const max_lanes`).
pub const MAX_LANES: u32 = 16;

const MAX_PER: u32 = 512;

/// How a launch is cut: 8-column blocks a threadgroup (1 or 2) and
/// simdgroups splitting K (a power of two) (`fp8_tile.zig:21  pub const Form`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Form {
    pub nj: u32,
    pub sgs: u32,
}

fn padded(groups: u32) -> u32 {
    groups.next_power_of_two().max(1)
}

/// A shape's form: 16 columns for the widest N, each simdgroup an aligned
/// run of at least 8 groups; bits never change
/// (`fp8_tile.zig:56  pub fn formOf`).
#[must_use]
pub fn form_of(k: u32, n: u32) -> Form {
    form_for(k, n, 1)
}

/// `formOf` for a batch: 16 columns once its launches hold 2048 or more
/// columns between them (`fp8_tile.zig:62  pub fn formFor`).
#[must_use]
pub fn form_for(k: u32, n: u32, launches: u32) -> Form {
    let nj = if n.saturating_mul(launches) >= 2048 && n % 16 == 0 {
        2
    } else {
        1
    };
    let groups = padded(k / 32);
    let sgs = (groups / 8).clamp(1, MAX_LANES / nj);
    Form { nj, sgs }
}

/// Whether `f` is a valid split for `c` (`fp8_tile.zig:68  fn valid`).
#[must_use]
pub fn valid(c: Call, f: Form) -> bool {
    if f.nj != 1 && f.nj != 2 {
        return false;
    }
    if f.sgs == 0
        || f.sgs * f.nj > MAX_LANES
        || !f.sgs.is_power_of_two()
        || f.sgs > padded(c.k / 32)
    {
        return false;
    }
    c.n % (8 * f.nj) == 0 && padded(c.k / 32) / f.sgs <= MAX_PER
}

/// Whether the tile can run a call: 1-16 rows, whole 32x32 blocks, its
/// slices within the tree it holds (`fp8_tile.zig:74  pub fn fits`).
#[must_use]
pub fn fits(c: Call) -> bool {
    if c.rows == 0 || c.rows > MAX_ROWS || c.k == 0 || c.k % 32 != 0 || c.n == 0 || c.n % 32 != 0 {
        return false;
    }
    valid(c, form_of(c.k, c.n))
}

/// Rows the decode forward takes this tile from for `launches` launches
/// of a call (above max_rows: never) (`fp8_tile.zig:81  pub fn minRows`).
#[must_use]
pub fn min_rows(c: Call, launches: u32) -> u32 {
    let cols = c.n.saturating_mul(launches);
    if cols < 1024 {
        return MAX_ROWS + 1;
    }
    if cols < 2048 { 7 } else { 6 }
}

/// Whether the decode forward runs a call here (by its rows and columns
/// only); a row's bits are the same either way
/// (`fp8_tile.zig:88  pub fn takes`).
#[must_use]
pub fn takes(c: Call, launches: u32) -> bool {
    c.rows >= min_rows(c, launches) && fits(c) && valid(c, form_for(c.k, c.n, launches))
}

#[cfg(test)]
mod tests {
    use super::{Call, Form, fits, form_for, form_of, takes, valid};

    /// Upstream: `fp8_tile.zig:108` test "the tile's form covers every
    /// release shape within its tree".
    #[test]
    fn the_tiles_form_covers_every_release_shape_within_its_tree() {
        for k in [512u32, 1280, 2304, 4096, 5120, 6144, 8192, 15360] {
            let c = Call {
                k,
                n: 2048,
                rows: 6,
                out: Default::default(),
            };
            assert!(takes(c, 1));
            for f in [form_of(k, 64), form_for(k, 2048, 1)] {
                assert!(valid(c, f) && (k / 32).next_power_of_two() % f.sgs == 0);
            }
        }
        assert!(!takes(
            Call {
                k: 5120,
                n: 1280,
                rows: 6,
                ..Default::default()
            },
            1
        ));
        assert!(takes(
            Call {
                k: 5120,
                n: 1280,
                rows: 7,
                ..Default::default()
            },
            1
        ));
        assert!(!takes(
            Call {
                k: 5120,
                n: 512,
                rows: 16,
                ..Default::default()
            },
            1
        ));
        assert!(fits(Call {
            k: 5120,
            n: 64,
            rows: 1,
            ..Default::default()
        }));
        assert!(takes(
            Call {
                k: 1280,
                n: 4096,
                rows: 6,
                ..Default::default()
            },
            1
        ));
        assert!(!takes(
            Call {
                k: 1280,
                n: 4096,
                rows: 5,
                ..Default::default()
            },
            1
        ));
        assert!(!takes(
            Call {
                k: 4096,
                n: 1024,
                rows: 5,
                ..Default::default()
            },
            8
        ));
        assert!(!fits(Call {
            k: 5120,
            n: 64,
            rows: 17,
            ..Default::default()
        }));
        assert!(!valid(
            Call {
                k: 5120,
                n: 64,
                rows: 2,
                ..Default::default()
            },
            Form { nj: 2, sgs: 16 }
        ));
    }
}
