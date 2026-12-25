//! Gemma's fused lane extension; packing and ordinary projections use the
//! unchanged shared lane module.
//!
//! Port of `families/gemma4/fused_lane.zig:15-32` (the layout's host side).
//! The device availability, the source text and the compiled projection are
//! the Metal half.

use tensorfold_core::lane_projection as lane;

/// Why a fused layout is refused.
#[derive(Debug, PartialEq)]
pub enum Error {
    InvalidFusedShape,
    ThreadgroupMemoryLimit,
    Lane(lane::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidFusedShape => f.write_str("InvalidFusedShape"),
            Error::ThreadgroupMemoryLimit => f.write_str("ThreadgroupMemoryLimit"),
            Error::Lane(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<lane::Error> for Error {
    fn from(e: lane::Error) -> Self {
        Error::Lane(e)
    }
}

/// One fused lane projection's launch shape (fused_lane.zig:15 Layout).
#[derive(Clone, Copy)]
pub struct Layout<'a> {
    pub projection: lane::Layout<'a>,
    pub source: &'a [u8],
    pub defines: &'a [u8],
    pub x_rows: usize,
    pub epilogue: bool,
    pub threads: usize,
}

impl<'a> Layout<'a> {
    /// The field defaults of a layout record (fused_lane.zig:15-20).
    pub const DEFAULT: Layout<'static> = Layout {
        projection: lane::Layout {
            n: 0,
            k: 0,
            format: lane::Format { bits: 0, group: 0 },
            sk: 0,
            pf: 0,
            ranges: &[],
            groups: None,
            output: lane::Output::Bf16,
            precompute_sums: false,
            cooperative: false,
            reg: false,
            rows: lane::REG_ROWS,
            row_blocks: false,
            y_stride: None,
            inline_sums: false,
        },
        source: &[],
        defines: &[],
        x_rows: 1,
        epilogue: false,
        threads: 256,
    };

    /// The threadgroups a dispatch's group holds (fused_lane.zig:19
    /// tilesPerGroup).
    pub fn tiles_per_group(&self) -> usize {
        self.threads / (32 * self.projection.sk)
    }

    /// The threadgroup memory the launch takes (fused_lane.zig:22
    /// threadgroupBytes).
    pub fn threadgroup_bytes(&self) -> usize {
        let p = &self.projection;
        self.tiles_per_group() * p.sk.saturating_sub(1).max(1) * 16 * 32 * 4
            + self.x_rows * p.k * 2
            + (p.k / p.format.group + 16) * 4
            + 16 * 4
    }

    /// Why the launch cannot run: the lane's own shape, the fused one, or the
    /// threadgroup memory (fused_lane.zig:26 validate).
    ///
    /// # Errors
    /// The lane's refusal, an invalid fused shape, or too much threadgroup
    /// memory.
    pub fn validate(&self) -> Result<(), Error> {
        self.projection.validate()?;
        let p = &self.projection;
        if !p.reg
            || self.threads == 0
            || self.threads > 1024
            || self.threads % (32 * p.sk) != 0
            || p.tiles() % self.tiles_per_group() != 0
            || self.x_rows > 16
            || !p.ranges.is_empty()
        {
            return Err(Error::InvalidFusedShape);
        }
        if self.threadgroup_bytes() > 32768 {
            return Err(Error::ThreadgroupMemoryLimit);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane_layout(n: usize, sk: usize) -> lane::Layout<'static> {
        lane::Layout {
            n,
            k: 64,
            format: lane::Format { bits: 4, group: 64 },
            sk,
            reg: true,
            precompute_sums: true,
            ..Default::default()
        }
    }

    fn layout(n: usize, sk: usize, threads: usize) -> Layout<'static> {
        Layout {
            projection: lane_layout(n, sk),
            source: &[],
            defines: &[],
            x_rows: 1,
            epilogue: false,
            threads,
        }
    }

    /// A shape whose tiles fill whole groups validates, and its threadgroup
    /// bytes are the softmax partials, the inputs and the tables
    /// (fused_lane.zig:19-32).
    #[test]
    fn a_whole_group_layout_validates() {
        let l = layout(256, 1, 256);
        assert_eq!(l.tiles_per_group(), 8);
        // 8 * 1 * 16 * 32 * 4 + 64 * 2 + (1 + 16) * 4 + 64
        assert_eq!(l.threadgroup_bytes(), 16384 + 128 + 68 + 64);
        assert_eq!(l.validate(), Ok(()));
    }

    /// A ragged tile count, a thread count off the group, and an oversized
    /// launch refuse by name (fused_lane.zig:26).
    #[test]
    fn a_ragged_or_oversized_layout_refuses() {
        // 32 columns are one tile, not a whole group of eight
        assert_eq!(layout(32, 1, 256).validate(), Err(Error::InvalidFusedShape));
        // threads not a multiple of the group
        assert_eq!(
            layout(256, 1, 250).validate(),
            Err(Error::InvalidFusedShape)
        );
        // four K slices at the full thread count overflow the threadgroup memory
        assert_eq!(
            layout(256, 4, 1024).validate(),
            Err(Error::ThreadgroupMemoryLimit)
        );
    }
}
