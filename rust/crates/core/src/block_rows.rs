//! Products over 128-column blocks on Metal at runtime shapes (block-FP8 or
//! bf16 weights): dense rows, expert pairs.
//!
//! Port of `zig/src/core/block_rows.zig` (98 lines) — the shape checks,
//! source selection, pipeline set and dispatches over the byte-identical
//! kernel. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

/// The byte-identical kernel (upstream `kernel_sources.core_block_rows`).
const CORE_BLOCK_ROWS: &str = include_str!("../../../kernels/metal/core/block_rows.metal");

/// Why a block-rows shape or pipeline refused (upstream block_rows.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedRowsShape,
    UnsupportedRowsPipeline,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedRowsShape => write!(f, "the block rows' shape is unsupported"),
            Error::UnsupportedRowsPipeline => {
                write!(f, "the block rows pipeline's simd width is not 32")
            }
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// A buffer and an offset into it (upstream block_rows.zig:6 `Ref`; its
/// `off` defaults to zero).
#[derive(Clone)]
pub struct Ref {
    pub buf: Buffer,
    pub off: usize,
}

impl Ref {
    /// `.{ .buf = b, .off = 0 }` — the whole-buffer ref.
    pub fn whole(buf: Buffer) -> Ref {
        Ref { buf, off: 0 }
    }
}

/// The dense rows' output type (upstream block_rows.zig:7 `Out`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    F32,
    Bf16,
}

/// The dense rows' argument block (upstream block_rows.zig:9 `Args`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Args {
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub ldx: u32,
    pub ldy: u32,
    pub bf16: u32,
}

/// The expert pairs' argument block (upstream block_rows.zig:10 `PickArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PickArgs {
    pub k: u32,
    pub n: u32,
    pub ldx: u32,
    pub slots: u32,
    pub bf16: u32,
}

/// Byte offsets into one weights buffer of an expert's tensors (the
/// checkpoint's own, mapped): the kernels' `TfExpertAt` (upstream
/// block_rows.zig:12 `ExpertAt`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertAt {
    pub gate: u64,
    pub gate_s: u64,
    pub up: u64,
    pub up_s: u64,
    pub down: u64,
    pub down_s: u64,
}

/// The library's text: `ctl` plants a contract control (0: none), `out` the
/// dense rows' output type.
///
/// Upstream: `block_rows.zig:15  source` — the port's `String` allocation
/// cannot fail, so the allocator parameter is gone.
pub fn source(out: Out, ctl: u8) -> String {
    let out = match out {
        Out::F32 => "float",
        Out::Bf16 => "bfloat",
    };
    format!("#define TF_CTL {ctl}\n#define TF_OUT {out}\n{CORE_BLOCK_ROWS}")
}

/// Refuses what the kernels' block walk cannot take: K in whole 128 blocks,
/// 1-16 rows, no zero width.
///
/// Upstream: `block_rows.zig:20  check`.
pub fn check(rows: usize, k: usize, n: usize) -> Result<(), Error> {
    if rows == 0
        || rows > 16
        || k == 0
        || k % 128 != 0
        || n == 0
        || k > u32::MAX as usize
        || n > u32::MAX as usize
    {
        return Err(Error::UnsupportedRowsShape);
    }
    Ok(())
}

/// The pipelines (upstream block_rows.zig:25 `Pipes`).
pub struct Pipes {
    pub dense_pipe: Pipeline,
    pub glu_pipe: Pipeline,
    pub down_pipe: Pipeline,
}

impl Pipes {
    /// Compile the source and build the dense, gate/up and down pipelines.
    ///
    /// Upstream: `block_rows.zig:30  Pipes.init` — `math_functions = .precise`,
    /// which is the port's [`CompileOptions::plain`].
    pub fn init(device: &Device, out: Out, ctl: u8) -> Result<Pipes, Error> {
        let text = source(out, ctl);
        let lib =
            Library::from_source(device, &text, CompileOptions::plain()).map_err(Error::Compile)?;
        let dense_pipe = lib
            .pipeline(device, "tf_block_rows", false)
            .map_err(Error::Compile)?;
        let glu_pipe = lib
            .pipeline(device, "tf_block_glu", false)
            .map_err(Error::Compile)?;
        let down_pipe = lib
            .pipeline(device, "tf_block_down", false)
            .map_err(Error::Compile)?;
        if dense_pipe.simd_width() != 32
            || glu_pipe.simd_width() != 32
            || down_pipe.simd_width() != 32
        {
            return Err(Error::UnsupportedRowsPipeline);
        }
        Ok(Pipes {
            dense_pipe,
            glu_pipe,
            down_pipe,
        })
    }

    /// y [rows, n] (stride ldy) = x [rows, k] (stride ldx) times w [n, k]:
    /// codes with scales s [n/128, k/128], or bf16.
    ///
    /// Upstream: `block_rows.zig:52  dense`.
    #[allow(clippy::too_many_arguments)]
    pub fn dense(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        w: &Ref,
        s: &Ref,
        y: &Ref,
        a: Args,
    ) -> Result<(), Error> {
        check(a.rows as usize, a.k as usize, a.n as usize)?;
        e.set_pipeline(&self.dense_pipe);
        for (i, r) in [x, w, s].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(&a, 3);
        e.set_buffer(&y.buf, y.off, 4);
        e.dispatch_groups((u64::from(a.n.div_ceil(4)), 1, 1), (128, 1, 1));
        Ok(())
    }

    /// act [pairs, n] = bf16(silu(x . gate) * (x . up)) at each pair's
    /// expert; `at` [experts] offsets into `w`.
    ///
    /// Upstream: `block_rows.zig:65  gateUp`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_up(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        w: &Ref,
        at: &Ref,
        plan: &Plan,
        act: &Ref,
        a: PickArgs,
    ) -> Result<(), Error> {
        self.pick(e, &self.glu_pipe, x, w, at, plan, act, a)
    }

    /// y [pairs, n] fp32 = act [pairs, k] times each pair's expert's down
    /// weights.
    ///
    /// Upstream: `block_rows.zig:70  down`.
    #[allow(clippy::too_many_arguments)]
    pub fn down(
        &self,
        e: &Encoder<'_>,
        act: &Ref,
        w: &Ref,
        at: &Ref,
        plan: &Plan,
        y: &Ref,
        a: PickArgs,
    ) -> Result<(), Error> {
        self.pick(e, &self.down_pipe, act, w, at, plan, y, a)
    }

    /// Upstream: `block_rows.zig:74  pick`.
    #[allow(clippy::too_many_arguments)]
    fn pick(
        &self,
        e: &Encoder<'_>,
        pipe: &Pipeline,
        x: &Ref,
        w: &Ref,
        at: &Ref,
        plan: &Plan,
        out: &Ref,
        a: PickArgs,
    ) -> Result<(), Error> {
        check(1, a.k as usize, a.n as usize)?;
        e.set_pipeline(pipe);
        for (i, r) in [x, w, at, &plan.items, &plan.members, &plan.count]
            .into_iter()
            .enumerate()
        {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(&a, 6);
        e.set_buffer(&out.buf, out.off, 7);
        e.dispatch_groups(
            (u64::from(a.n.div_ceil(4)), plan.most as u64, 1),
            (128, 1, 1),
        );
        Ok(())
    }
}

/// The plan's groups: (pair, expert) items of at most 16 pairs, and how many
/// the plan wrote.
///
/// Upstream: `block_rows.zig:61-62  Pipes.Plan`.
pub struct Plan {
    pub items: Ref,
    pub members: Ref,
    pub count: Ref,
    pub most: usize,
}

/// Items a plan of `pairs` pairs over `groups` experts can write at most:
/// every group's partial item, then sixteens.
///
/// Upstream: `block_rows.zig:85  maxItems`.
pub fn max_items(pairs: usize, groups: usize) -> usize {
    pairs / 16 + pairs.min(groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole 128 blocks, 1-16 rows; the item bound holds for any grouping
    /// (upstream block_rows.zig's test).
    #[test]
    fn block_rows_shapes_whole_128_blocks_1_16_rows_item_bound_holds_for_any_grouping() {
        check(16, 2560, 7168).unwrap();
        assert_eq!(Err(Error::UnsupportedRowsShape), check(17, 2560, 1));
        assert_eq!(Err(Error::UnsupportedRowsShape), check(1, 2500, 1));
        assert_eq!(Err(Error::UnsupportedRowsShape), check(1, 128, 0));
        // 7 pairs in 7 groups: 7 items; 33 in one group: 3 items (16, 16, 1)
        assert!(max_items(7, 385) >= 7);
        assert!(max_items(33, 1) >= 3);
        assert!(max_items(3640, 9) >= 3640 / 16 + 9);
    }
}
