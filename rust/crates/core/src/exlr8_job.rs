//! The EXLR8 projection kernels' arguments: one layout for the Metal and CUDA
//! kernels.
//!
//! Port of `zig/src/core/exlr8_job.zig` (139 lines).

/// The most rows a job takes.
pub const MAX_ROWS: usize = 16;
/// "No table entry" in a job: no input scales, output scales, signs or block
/// scale.
pub const NONE: u32 = 0xFFFF_FFFF;
/// Row capacities of the projection kernels; a window runs on the smallest
/// that holds it.
pub const CAPACITIES: [usize; 5] = [1, 2, 4, 8, 16];
/// (row capacity, sets) of the split kernels.
pub const SPLITS: [[usize; 2]; 5] = [[1, 2], [1, 4], [2, 2], [2, 4], [4, 2]];

/// The capacity kernel for `rows` (1-16) by its index in [`CAPACITIES`].
///
/// # Panics
/// Past sixteen rows.
pub fn capacity(rows: usize) -> usize {
    for (i, c) in CAPACITIES.iter().enumerate() {
        if rows <= *c {
            return i;
        }
    }
    unreachable!("rows are at most 16")
}

/// Sets for `count` jobs of `blocks` blocks at `rows` rows: few long jobs
/// leave cores idle, so their blocks split.
pub fn sets(count: usize, blocks: usize, rows: usize) -> usize {
    if count == 0 || blocks < 32 || rows > 4 {
        return 1;
    }
    if count <= 24 && rows <= 2 {
        return 4;
    }
    if count <= 160 { 2 } else { 1 }
}

/// The split kernel for `rows` (1-16) over `s` sets by its index in
/// [`SPLITS`]; none runs the one-set kernel.
pub fn split(rows: usize, s: usize) -> Option<usize> {
    if s < 2 {
        return None;
    }
    let cap = CAPACITIES[capacity(rows)];
    SPLITS.iter().position(|k| k[0] == cap && k[1] == s)
}

/// 128 output columns over `blocks` input blocks of 128; block b's 64 tiles
/// start at byte `bases[base + b]` (exlr8_job.zig:36 Job).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    /// Legacy mcg K2/K3/K4, or the Trellis tag carrying the codebook and
    /// twice the width.
    pub k: u32,
    pub blocks: u32,
    pub base: u32,
    pub in_scale: u32,
    pub out_scale: u32,
    pub out_sign: u32,
    pub out_block: u32,
    pub x_col: u32,
    pub y_col: u32,
    pub raw: u32,
    /// With `count` members, row i reads input row `members[members + i] >> 16`
    /// and writes row `(that & 0xFFFF)`.
    pub members: u32,
    pub count: u32,
}

impl Default for Job {
    fn default() -> Self {
        Job {
            k: 0,
            blocks: 0,
            base: 0,
            in_scale: NONE,
            out_scale: NONE,
            out_sign: NONE,
            out_block: NONE,
            x_col: 0,
            y_col: 0,
            raw: 0,
            members: 0,
            count: 0,
        }
    }
}

/// The rows kernel's arguments (exlr8_job.zig:52 Rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub rows: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub y_f32: u32,
}

/// The rotate kernel's arguments: r = (x * signs * scale) H0 per 128-block
/// (exlr8_job.zig:54 Rotate).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rotate {
    pub rows: u32,
    pub x_stride: u32,
    pub x_col: u32,
    pub x_f32: u32,
    pub r_stride: u32,
    pub r_col: u32,
    pub sign: u32,
    pub scale: u32,
    pub slot_cols: u32,
    pub scales: u32,
    /// Nonzero: slot s of row r reads its scale offset at
    /// `slot_scales[r * row_slots + s]`.
    pub row_slots: u32,
    pub pad1: u32,
}

impl Default for Rotate {
    fn default() -> Self {
        Rotate {
            rows: 0,
            x_stride: 0,
            x_col: 0,
            x_f32: 0,
            r_stride: 0,
            r_col: 0,
            sign: NONE,
            scale: NONE,
            slot_cols: 0,
            scales: 0,
            row_slots: 0,
            pad1: 0,
        }
    }
}

/// The combine kernel's arguments (exlr8_job.zig:70 Combine).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Combine {
    pub rows: u32,
    pub slots: u32,
    pub z_stride: u32,
    pub y_stride: u32,
    pub y_f32: u32,
    pub sign: u32,
    pub z_slot: u32,
    /// Nonzero: slot e of row r reads its block-scale offset at
    /// `sv[r * slots + e]`.
    pub per_row: u32,
}

impl Default for Combine {
    fn default() -> Self {
        Combine {
            rows: 0,
            slots: 0,
            z_stride: 0,
            y_stride: 0,
            y_f32: 0,
            sign: NONE,
            z_slot: 0,
            per_row: 0,
        }
    }
}

/// The dense format of int4 g32 sharded by input, as the kernels number it.
pub const DENSE_INT4_IN: u32 = 12;

/// Rows `[out0, out0 + outs)` of a matrix over inputs `[in0, in0 + ins)`; w,
/// s: byte offsets of its data and scales (exlr8_job.zig:86 DenseJob).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseJob {
    pub format: u32,
    pub out0: u32,
    pub outs: u32,
    pub in0: u32,
    pub ins: u32,
    pub out_total: u32,
    pub in_total: u32,
    pub x_col: u32,
    pub y_col: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
    pub w: u64,
    pub s: u64,
}

/// A dense dispatch's threadgroups: (job, 32-row block) pairs, every job's
/// blocks in order (exlr8_job.zig:104 denseGroups).
pub fn dense_groups(jobs: &[DenseJob]) -> Vec<[u32; 2]> {
    let n: usize = jobs.iter().map(|j| (j.outs as usize).div_ceil(32)).sum();
    let mut out = Vec::with_capacity(n);
    for (i, j) in jobs.iter().enumerate() {
        for b in 0..(j.outs as usize).div_ceil(32) {
            out.push([i as u32, b as u32]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: the argument structs keep the kernels' layouts, and
    /// windows find their capacity (exlr8_job.zig:116).
    #[test]
    fn the_structs_keep_the_kernels_layouts() {
        assert_eq!(std::mem::size_of::<DenseJob>(), 64);
        let g = dense_groups(&[
            DenseJob {
                format: 3,
                outs: 64,
                ins: 128,
                out_total: 64,
                in_total: 128,
                ..DenseJob::default()
            },
            DenseJob {
                format: 6,
                outs: 33,
                ins: 128,
                out_total: 33,
                in_total: 128,
                ..DenseJob::default()
            },
        ]);
        assert_eq!(g.len(), 4);
        assert_eq!(g[3], [1, 1]);
        assert_eq!(std::mem::size_of::<Job>(), 48);
        assert_eq!(std::mem::size_of::<Rows>(), 16);
        assert_eq!(std::mem::size_of::<Rotate>(), 48);
        assert_eq!(std::mem::size_of::<Combine>(), 32);
        assert_eq!(capacity(1), 0);
        assert_eq!(capacity(3), 2);
        assert_eq!(capacity(9), 4);
        assert_eq!(sets(48, 64, 1), 2);
        assert_eq!(sets(24, 64, 2), 4);
        assert_eq!(sets(48, 64, 3), 2);
        assert_eq!(sets(432, 8, 1), 1);
        assert_eq!(sets(144, 48, 1), 2);
        assert_eq!(sets(288, 48, 1), 1);
        assert_eq!(sets(0, 48, 1), 1);
        assert_eq!(split(3, 2), Some(4));
        assert_eq!(split(3, 4), None);
        assert_eq!(split(1, 1), None);
    }
}
