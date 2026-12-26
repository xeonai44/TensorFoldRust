//! Inkling 2 Mini's forward over several streams' rows: row-wise kernels once,
//! each slot's conv and attention alone.
//!
//! Port of `zig/src/families/inkling2/loop_round.zig` (400 lines). The pure
//! host stream grouping and tap-channel mapping are ported; `prepare`,
//! `forward`, `captured`, `runPrepared`, `launches` and `convAll` (CUDA
//! launches, graphs and cache staging) stay documented GPU/runtime gaps.

use crate::plan;

/// One stream's rows in a shared forward: its slot, the position of its first
/// row, its tokens (upstream `loop_round.zig:20  pub const Chain`).
pub struct Chain<'a> {
    pub slot: usize,
    pub p0: usize,
    pub tokens: &'a [u32],
}

/// The attention split row limit (`kernels.zig:19  pub const split_rows`).
pub const SPLIT_ROWS: usize = 64;
/// External target taps name visit slots; the last tap is the final norm
/// rather than a visit (`loop_engine.zig:133  pub const tap_layers`).
pub const TAP_LAYERS: [u32; 4] = [5, 23, 41, 48];
/// The stream cap (`loop_engine.zig:132  pub const max_slots`).
pub const MAX_SLOTS: usize = 16;
/// The most tiles one group's attention window holds
/// (`loop_round.zig:22  const max_tiles`).
pub const MAX_TILES: usize = 128;

/// External target taps name visit slots; the last tap is the final norm
/// rather than a visit (upstream `loop_round.zig:24  fn tapChannel`).
#[must_use]
pub fn tap_channel(visit: &plan::Visit) -> Option<usize> {
    let channel = TAP_LAYERS
        .iter()
        .position(|t| *t == visit.cache_slot)?;
    if channel < TAP_LAYERS.len() - 1 {
        Some(channel)
    } else {
        None
    }
}

/// A stream's rows of the shared scratch
/// (upstream `loop_round.zig:30  pub const Part`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Part {
    pub slot: usize,
    pub p0: usize,
    pub row0: usize,
    pub n: usize,
}

/// Streams in one attention call: rows <= split_rows, so each global layer
/// takes its solo (split) kernel (upstream `loop_round.zig:33  pub const Group`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Group {
    pub first: usize,
    pub n: usize,
    pub row0: usize,
    pub rows: usize,
    pub last_pos: usize,
    pub n_tiles: [usize; 2],
}

/// Streams in order, a new group where the rows would pass `split_rows`
/// (upstream `loop_round.zig:43  pub fn groupsOf`).
///
/// Writes at most `out.len()` groups and returns the count written. The
/// caller supplies `max_slots` groups, as upstream's fixed buffer does.
pub fn groups_of(parts: &[Part], out: &mut [Group]) -> usize {
    let mut g: usize = 0;
    for (i, p) in parts.iter().enumerate() {
        let last = p.p0 + p.n - 1;
        if g > 0 && out[g - 1].rows + p.n <= SPLIT_ROWS {
            out[g - 1].n += 1;
            out[g - 1].rows += p.n;
            out[g - 1].last_pos = out[g - 1].last_pos.max(last);
            continue;
        }
        if g < out.len() {
            out[g] = Group {
                first: i,
                n: 1,
                row0: p.row0,
                rows: p.n,
                last_pos: last,
                n_tiles: [0, 0],
            };
            g += 1;
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::plan::Precision;

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");

    /// Mirrors `loop_round.zig:367  test "groupsOf: streams join while their rows fit split_rows, a wider stream alone"`.
    #[test]
    fn groups_of_streams_join_while_their_rows_fit_split_rows_a_wider_stream_alone() {
        let mut buf = [Group::default(); MAX_SLOTS];
        let ps = [
            Part {
                slot: 3,
                p0: 10,
                row0: 0,
                n: 1,
            },
            Part {
                slot: 0,
                p0: 99,
                row0: 1,
                n: 16,
            },
            Part {
                slot: 1,
                p0: 5,
                row0: 17,
                n: 47,
            },
            Part {
                slot: 2,
                p0: 7,
                row0: 64,
                n: 1,
            },
            Part {
                slot: 4,
                p0: 0,
                row0: 65,
                n: 65,
            },
        ];
        let count = groups_of(&ps, &mut buf);
        let g = &buf[..count];
        assert_eq!(3, g.len());
        assert_eq!(
            Group {
                first: 0,
                n: 3,
                row0: 0,
                rows: 64,
                last_pos: 114,
                n_tiles: g[0].n_tiles
            },
            g[0]
        );
        assert_eq!(
            Group {
                first: 3,
                n: 1,
                row0: 64,
                rows: 1,
                last_pos: 7,
                n_tiles: g[1].n_tiles
            },
            g[1]
        );
        assert_eq!(
            Group {
                first: 4,
                n: 1,
                row0: 65,
                rows: 65,
                last_pos: 64,
                n_tiles: g[2].n_tiles
            },
            g[2]
        );
    }

    /// Mirrors `loop_round.zig:384  test "DFlash2 target taps follow visit slots through repeated core layers"`.
    #[test]
    fn dflash2_target_taps_follow_visit_slots_through_repeated_core_layers() {
        let mut why = config::Why::default();
        let c = config::parse(MINI, &mut why).unwrap();
        let precisions = vec![Precision::Nvfp4; c.text.layers as usize];
        let p = plan::build(&c.text, &precisions).unwrap();
        for visit in &p.visits[..p.n_visits as usize] {
            let expected = match visit.cache_slot {
                5 => Some(0),
                23 => Some(1),
                41 => Some(2),
                _ => None,
            };
            assert_eq!(expected, tap_channel(visit));
        }
    }
}
