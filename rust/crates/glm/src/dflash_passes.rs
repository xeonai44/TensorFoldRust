//! How a round's drafting GLM streams group into DFlash2 passes: one pass at
//! the deepest stream's block, eight at most.
//!
//! Port of `zig/src/families/glm/metal_dflash_passes.zig` (68 lines) and its
//! two inline walks (`:48`, `:58`). Despite the upstream `metal_` name the
//! module is pure host state/plan math over `state.max_rows`.
//!
//! Labelled adaptation: upstream `Job.sr: *StreamRounds` is a device/stream
//! context pointer that no function here reads; it is omitted (the remaining
//! fields keep upstream's names and order), so tests construct jobs without
//! the `undefined` stream pointer.

use crate::state::MAX_ROWS;

/// A drafting stream's round to run: its rounds, committed end, anchor and
/// the depth the core asked for.
///
/// Upstream: `metal_dflash_passes.zig:7  pub const Job`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub position: u64,
    pub anchor: u32,
    pub depth: u32,
    /// the drafts its pass runs for (0: its own depth): a shared pass takes
    /// its deepest stream's
    pub pass: u32,
}

impl Job {
    /// Upstream: `metal_dflash_passes.zig:14  pub fn passDepth`.
    #[must_use]
    pub fn pass_depth(&self) -> u32 {
        if self.pass > 0 { self.pass } else { self.depth }
    }
}

/// One pass for every drafting stream of a round: each runs at the deepest
/// one's block, its chain cut to its own depth.
///
/// Upstream: `metal_dflash_passes.zig:20  pub fn sharePass`.
pub fn share_pass(jobs: &mut [Job]) {
    let mut deepest: u32 = 0;
    for j in jobs.iter() {
        deepest = deepest.max(j.depth);
    }
    if jobs.len() > 1 {
        for j in jobs.iter_mut() {
            j.pass = deepest;
        }
    }
}

/// Each job's pass (one block size, at most eight jobs a pass, passes in
/// order of their first job), and the count.
///
/// Upstream: `metal_dflash_passes.zig:29  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub group: [u8; MAX_ROWS],
    pub count: usize,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            group: [0; MAX_ROWS],
            count: 0,
        }
    }
}

/// Upstream: `metal_dflash_passes.zig:30  pub fn plan`.
///
/// Panics if `blocks` has more than `state.max_rows` (16) entries, as
/// upstream's fixed `[st.max_rows]` arrays do.
#[must_use]
pub fn plan(blocks: &[u32]) -> Plan {
    let mut p = Plan::default();
    let mut block = [0u32; MAX_ROWS];
    let mut size = [0u8; MAX_ROWS];
    for (i, &b) in blocks.iter().enumerate() {
        let mut found = None;
        for x in 0..p.count {
            if block[x] == b && size[x] < 8 {
                found = Some(x);
                break;
            }
        }
        let g = match found {
            Some(x) => x,
            None => {
                block[p.count] = b;
                p.count += 1;
                p.count - 1
            }
        };
        p.group[i] = u8::try_from(g).expect("at most 16 pass groups");
        size[g] += 1;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal_dflash_passes.zig:48` test "a round's drafting streams
    /// share one pass at the deepest one's depth, each chain cut to its own".
    #[test]
    fn drafting_streams_share_one_pass_at_the_deepest_depth() {
        let mut jobs = [
            Job {
                position: 9,
                anchor: 1,
                depth: 1,
                pass: 0,
            },
            Job {
                position: 9,
                anchor: 1,
                depth: 7,
                pass: 0,
            },
            Job {
                position: 9,
                anchor: 1,
                depth: 3,
                pass: 0,
            },
        ];
        share_pass(&mut jobs);
        for j in &jobs {
            assert_eq!(7, j.pass_depth());
        }
        assert_eq!(1, jobs[0].depth); // its held chain stops at its own
        let mut one = [Job {
            position: 9,
            anchor: 1,
            depth: 2,
            pass: 0,
        }];
        share_pass(&mut one);
        assert_eq!(2, one[0].pass_depth()); // a lone stream keeps its own block
    }

    /// Mirrors `metal_dflash_passes.zig:58` test "a round's passes: streams
    /// of one block size share one, at most eight, in the order of their
    /// first stream".
    #[test]
    fn passes_share_by_block_size_at_most_eight_in_first_stream_order() {
        let p = plan(&[8, 8, 4, 8, 4, 16]);
        assert_eq!(3, p.count);
        assert_eq!(&[0, 0, 1, 0, 1, 2], &p.group[0..6]);
        let tens: [u32; 10] = [8; 10];
        let many = plan(&tens);
        assert_eq!(2, many.count);
        for g in &many.group[0..8] {
            assert_eq!(0, *g);
        }
        assert_eq!(1, many.group[8]);
        assert_eq!(0, plan(&[]).count);
    }
}
