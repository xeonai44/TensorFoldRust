//! Scalar and byte-range admission shared by device and host entry points,
//! before any CUDA call or caller read.
//!
//! Port of `zig/src/families/h3/cuda_validation.zig` (58 lines).

/// One launch's sizes.
///
/// Upstream: `cuda_validation.zig:3  pub const Plan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub count: usize,
    pub prefix: usize,
    pub keep: usize,
    pub own0: usize,
    pub own1: usize,
    pub input: [usize; 8],
    pub buffers: [usize; 17],
}

/// The model's attention geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Model<'a> {
    pub hidden: usize,
    pub inner: usize,
    pub heads: usize,
    pub mlp: usize,
    pub blocks: &'a [usize],
}

/// One call's dimensions, pointers and modes (the pointers are the device
/// addresses the kernel takes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Input {
    pub rows: usize,
    pub tiles: usize,
    pub lines: usize,
    pub prefix_tiles: usize,
    pub keep: usize,
    pub rot: usize,
    pub blocks: usize,
    pub attention_out: u64,
    pub x: u64,
    pub tables: u64,
    pub line: u64,
    pub cos: u64,
    pub sin: u64,
    pub slot: u64,
    pub sizes: u64,
}

/// The admission's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadH3Product,
    BadH3Address,
    BadH3Dimensions,
    BadH3Scalar,
    BadH3Keep,
    BadH3Rotary,
    BadH3Blocks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadH3Product => "BadH3Product",
            Error::BadH3Address => "BadH3Address",
            Error::BadH3Dimensions => "BadH3Dimensions",
            Error::BadH3Scalar => "BadH3Scalar",
            Error::BadH3Keep => "BadH3Keep",
            Error::BadH3Rotary => "BadH3Rotary",
            Error::BadH3Blocks => "BadH3Blocks",
        })
    }
}

impl std::error::Error for Error {}

/// A checked product that fits i64.
///
/// Upstream: `cuda_validation.zig:12  pub fn product`.
///
/// # Errors
/// [`Error::BadH3Product`] on overflow or past i64.
pub fn product(ns: &[usize]) -> Result<usize, Error> {
    let mut n: usize = 1;
    for &v in ns {
        n = n.checked_mul(v).ok_or(Error::BadH3Product)?;
    }
    if n > i64::MAX as usize {
        return Err(Error::BadH3Product);
    }
    Ok(n)
}

fn address(ptr: u64, bytes: usize, alignment: usize) -> Result<(), Error> {
    if bytes == 0 {
        return Ok(());
    }
    if ptr == 0 || ptr % alignment as u64 != 0 {
        return Err(Error::BadH3Address);
    }
    ptr.checked_add(bytes as u64).ok_or(Error::BadH3Address)?;
    Ok(())
}

/// The launch plan, or the reason the call cannot be made.
///
/// Upstream: `cuda_validation.zig:23  pub fn read`.
///
/// # Errors
/// The dimension, scalar, keep, rotary, block or address refusal.
#[allow(clippy::too_many_lines)] // mirrors upstream's one admission
pub fn read(m: &Model<'_>, input: &Input, own0: usize, own1: usize) -> Result<Plan, Error> {
    let rows = input.rows;
    let tiles = input.tiles;
    if rows == 0 || tiles == 0 || input.lines == 0 {
        return Err(Error::BadH3Dimensions);
    }
    if m.hidden == 0 || m.inner == 0 || m.heads == 0 || m.mlp == 0 || m.blocks.is_empty() {
        return Err(Error::BadH3Dimensions);
    }
    if product(&[m.heads, 128])? != m.inner {
        return Err(Error::BadH3Dimensions);
    }
    for v in [
        rows,
        tiles,
        input.lines,
        m.hidden,
        product(&[4, m.inner])?,
        product(&[2, m.mlp])?,
        product(&[tiles, 64])?,
        m.blocks.len(),
    ] {
        if v > i32::MAX as usize {
            return Err(Error::BadH3Scalar);
        }
    }
    if m.heads > 65535 || tiles > 65535 {
        return Err(Error::BadH3Scalar);
    }
    if own0 >= own1 || own1 > tiles || rows > product(&[own1 - own0, 64])? || rows < own1 - own0 {
        return Err(Error::BadH3Dimensions);
    }
    if input.prefix_tiles > tiles || (input.keep != 0 && input.keep > tiles - input.prefix_tiles) {
        return Err(Error::BadH3Keep);
    }
    // CUDA's rotary argument is a half-width within a 128-wide head.
    if input.rot > 64 {
        return Err(Error::BadH3Rotary);
    }
    let count: usize = if input.blocks == 0 {
        m.blocks.len()
    } else {
        input.blocks
    };
    if count > m.blocks.len() {
        return Err(Error::BadH3Blocks);
    }
    let prefix: usize = if input.keep == 0 {
        tiles
    } else {
        input.prefix_tiles
    };
    let keep: usize = input.keep;
    let h = m.hidden;
    let i = m.inner;
    let heads = m.heads;
    let mlp = m.mlp;
    let input_sizes = [
        product(&[rows, h, 2])?,
        product(&[count, input.lines, 6, h, 4])?,
        product(&[rows, 4])?,
        product(&[rows, input.rot, 4])?,
        product(&[rows, input.rot, 4])?,
        product(&[rows, 4])?,
        product(&[tiles, 4])?,
        if input.attention_out == 0 {
            0
        } else {
            product(&[rows, i, 2])?
        },
    ];
    let pointers = [
        input.x,
        input.tables,
        input.line,
        input.cos,
        input.sin,
        input.slot,
        input.sizes,
        input.attention_out,
    ];
    for ((&ptr, &n), a) in pointers
        .iter()
        .zip(input_sizes.iter())
        .zip([2usize, 4, 4, 4, 4, 4, 4, 2])
    {
        address(ptr, n, a)?;
    }
    let padded = product(&[heads, tiles, 64, 128, 2])?;
    let means = product(&[heads, tiles, 128, 4])?;
    Ok(Plan {
        count,
        prefix,
        keep,
        own0,
        own1,
        input: input_sizes,
        buffers: [
            input_sizes[0],
            input_sizes[0],
            product(&[rows, 4, i, 2])?,
            padded,
            padded,
            padded,
            means,
            means,
            means,
            product(&[heads, tiles, tiles, 4])?,
            product(&[heads, tiles.saturating_sub(prefix).max(1), prefix + keep, 4])?,
            means,
            product(&[rows, i, 2])?,
            product(&[rows, 2, mlp, 2])?,
            product(&[rows, mlp, 2])?,
            product(&[tiles, 64, 4])?,
            input_sizes[6],
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model<'static> {
        Model {
            hidden: 128,
            inner: 128,
            heads: 1,
            mlp: 64,
            blocks: &[1, 2],
        }
    }

    fn input() -> Input {
        Input {
            rows: 64,
            tiles: 2,
            lines: 1,
            prefix_tiles: 1,
            keep: 0,
            rot: 32,
            blocks: 0,
            attention_out: 0,
            x: 0x1000,
            tables: 0x2000,
            line: 0x3000,
            cos: 0x4000,
            sin: 0x5000,
            slot: 0x6000,
            sizes: 0x7000,
        }
    }

    /// Upstream has no walk for this file; this one pins a valid plan's sizes.
    #[test]
    fn a_valid_call_plans_its_sizes() {
        let plan = read(&model(), &input(), 0, 2).expect("a valid call");
        assert_eq!(plan.count, 2);
        assert_eq!(plan.prefix, 2);
        assert_eq!(plan.keep, 0);
        assert_eq!(plan.input, [16384, 6144, 256, 8192, 8192, 256, 8, 0]);
        assert_eq!(plan.buffers[0], 16384);
        assert_eq!(plan.buffers[2], 65536);
        assert_eq!(plan.buffers[6], 1024);
        assert_eq!(plan.buffers[9], 16);
        assert_eq!(plan.buffers[10], 8);
        assert_eq!(plan.buffers[15], 512);
        assert_eq!(plan.buffers[16], 8);
        // the attention output's size appears when the pointer does
        let with_out = Input {
            attention_out: 0x8000,
            ..input()
        };
        let plan = read(&model(), &with_out, 0, 2).expect("a valid call");
        assert_eq!(plan.input[7], 16384);
        // a kept prefix switches the prefix to the input's
        let kept = Input { keep: 1, ..input() };
        assert_eq!(read(&model(), &kept, 0, 2).expect("kept").prefix, 1);
    }

    /// Upstream has no walk for the refusals; this one pins each.
    #[test]
    fn the_refusals_are_named() {
        let m = model();
        let i = input();
        assert_eq!(
            read(&m, &Input { rows: 0, ..i }, 0, 2),
            Err(Error::BadH3Dimensions)
        );
        assert_eq!(
            read(&Model { heads: 2, ..m }, &i, 0, 2),
            Err(Error::BadH3Dimensions)
        );
        assert_eq!(
            read(&m, &Input { rot: 65, ..i }, 0, 2),
            Err(Error::BadH3Rotary)
        );
        assert_eq!(
            read(&m, &Input { keep: 2, ..i }, 0, 2),
            Err(Error::BadH3Keep)
        );
        assert_eq!(
            read(&m, &Input { blocks: 3, ..i }, 0, 2),
            Err(Error::BadH3Blocks)
        );
        assert_eq!(
            read(&m, &Input { x: 0, ..i }, 0, 2),
            Err(Error::BadH3Address)
        );
        assert_eq!(read(&m, &i, 2, 1), Err(Error::BadH3Dimensions));
        assert_eq!(
            read(&m, &Input { tiles: 70000, ..i }, 0, 2),
            Err(Error::BadH3Scalar)
        );
        assert_eq!(product(&[usize::MAX, 2]), Err(Error::BadH3Product));
    }
}
