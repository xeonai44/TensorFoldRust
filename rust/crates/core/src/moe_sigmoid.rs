//! A sigmoid + bias MoE layer on Metal at runtime shapes: router, picks,
//! expert groups, gate/up, down, combine.
//!
//! Port of `zig/src/core/moe_sigmoid.zig` (138 lines) — the route checks,
//! source selection, pipeline set, scratch sizing and dispatches over the
//! byte-identical kernel. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Device, Encoder, Pipeline};

use crate::block_rows;

pub use crate::block_rows::Ref;

/// The byte-identical kernel (upstream `kernel_sources.core_moe_sigmoid`).
const CORE_MOE_SIGMOID: &str = include_str!("../../../kernels/metal/core/moe_sigmoid.metal");

/// Why a MoE route, its rows or its pipelines refused (upstream
/// moe_sigmoid.zig's error set plus the compile message).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedRoute,
    EmptyRows,
    UnsupportedRowsShape,
    UnsupportedRowsPipeline,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedRoute => write!(f, "the MoE route is unsupported"),
            Error::EmptyRows => write!(f, "the MoE layer has no rows"),
            Error::UnsupportedRowsShape => write!(f, "the block rows shape is unsupported"),
            Error::UnsupportedRowsPipeline => {
                write!(f, "the block rows pipeline's simd width is not 32")
            }
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<block_rows::Error> for Error {
    fn from(e: block_rows::Error) -> Error {
        match e {
            block_rows::Error::UnsupportedRowsShape => Error::UnsupportedRowsShape,
            block_rows::Error::UnsupportedRowsPipeline => Error::UnsupportedRowsPipeline,
            block_rows::Error::Compile(m) => Error::Compile(m),
        }
    }
}

/// The route, as cuda/moe_glue.zig's Route: rank logit + bias (or sigmoid +
/// bias), groups, normalise, scale.
///
/// Upstream: `moe_sigmoid.zig:10  Route` — Zig's field defaults are the port's
/// [`Route::new`] defaults and the public fields stay overridable with struct
/// update syntax.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub experts: usize,
    pub topk: usize,
    pub shared: bool,
    pub score: bool,
    pub normalize: bool,
    pub scale: f32,
    pub groups: usize,
    pub keep: usize,
}

impl Route {
    /// `.{ .experts = experts, .topk = topk, .shared = shared }` with the
    /// remaining upstream field defaults (`score`/`normalize` false, `scale`
    /// 1, `groups`/`keep` 1).
    pub const fn new(experts: usize, topk: usize, shared: bool) -> Route {
        Route {
            experts,
            topk,
            shared,
            score: false,
            normalize: false,
            scale: 1.0,
            groups: 1,
            keep: 1,
        }
    }

    /// Upstream: `moe_sigmoid.zig:20  Route.slots`.
    pub fn slots(&self) -> usize {
        self.topk + usize::from(self.shared)
    }

    /// Upstream: `moe_sigmoid.zig:24  Route.check`.
    pub fn check(&self) -> Result<(), Error> {
        if self.experts == 0
            || self.experts > 4096
            || self.topk == 0
            || self.topk > self.experts
            || self.groups == 0
            || self.groups > 32
            || self.experts % self.groups != 0
            || (self.groups > 1 && self.experts / self.groups < 2)
            || self.keep == 0
            || self.keep > self.groups
            || (self.groups > 1 && self.topk > self.keep * (self.experts / self.groups))
            || !self.scale.is_finite()
        {
            return Err(Error::UnsupportedRoute);
        }
        Ok(())
    }
}

/// The kernels' argument block (upstream `moe_sigmoid.zig:31  Args`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    pub rows: u32,
    pub experts: u32,
    pub topk: u32,
    pub shared: u32,
    pub ldy: u32,
    pub score: u32,
    pub normalize: u32,
    pub groups: u32,
    pub keep: u32,
    pub scale: f32,
}

fn arg_u32(v: usize) -> u32 {
    u32::try_from(v).expect("moe_sigmoid: argument exceeds u32")
}

/// The kernels' arguments for `rows` rows of y stride `ldy` (the contract
/// binds them too).
///
/// Upstream: `moe_sigmoid.zig:34  argsOf`.
pub fn args_of(r: Route, rows: usize, ldy: usize) -> Args {
    Args {
        rows: arg_u32(rows),
        experts: arg_u32(r.experts),
        topk: arg_u32(r.topk),
        shared: u32::from(r.shared),
        ldy: arg_u32(ldy),
        score: u32::from(r.score),
        normalize: u32::from(r.normalize),
        groups: arg_u32(r.groups),
        keep: arg_u32(r.keep),
        scale: r.scale,
    }
}

/// The library's text: `ctl` plants a contract control (0: none).
///
/// Upstream: `moe_sigmoid.zig:38  source` — the port's `String` allocation
/// cannot fail, so the allocator parameter is gone.
pub fn source(ctl: u8) -> String {
    format!("#define TF_CTL {ctl}\n{CORE_MOE_SIGMOID}")
}

/// The pipelines (upstream `moe_sigmoid.zig:42  Pipes`).
pub struct Pipes {
    pub select: Pipeline,
    pub plan: Pipeline,
    pub combine: Pipeline,
}

impl Pipes {
    /// Compile the source and build the select, plan and combine pipelines.
    ///
    /// Upstream: `moe_sigmoid.zig:47  Pipes.init` — `math_functions = .precise`
    /// with MLX's language version, which is the port's
    /// [`CompileOptions::plain`].
    pub fn init(device: &Device, ctl: u8) -> Result<Pipes, Error> {
        let text = source(ctl);
        let lib = Library::from_source(device, &text, CompileOptions::plain())
            .map_err(Error::Compile)?;
        let select = lib
            .pipeline(device, "tf_moe_select", false)
            .map_err(Error::Compile)?;
        let plan = lib
            .pipeline(device, "tf_moe_plan", false)
            .map_err(Error::Compile)?;
        let combine = lib
            .pipeline(device, "tf_moe_combine", false)
            .map_err(Error::Compile)?;
        Ok(Pipes {
            select,
            plan,
            combine,
        })
    }
}

/// One layer's experts, the shared one last: `at` [E(+1)] byte offsets of each
/// one's tensors into `w`.
///
/// Upstream: `moe_sigmoid.zig:68  Experts`.
#[derive(Clone)]
pub struct Experts {
    pub w: Ref,
    pub at: Ref,
    pub width: usize,
    pub bf16: bool,
}

impl Experts {
    /// Upstream's defaulted `bf16` is false.
    pub fn new(w: Ref, at: Ref, width: usize) -> Experts {
        Experts {
            w,
            at,
            width,
            bf16: false,
        }
    }
}

/// Scratch a layer of `rows` rows takes, as views of caller buffers (sizes
/// from [`bytes`]).
///
/// Upstream: `moe_sigmoid.zig:71  Scratch`.
#[derive(Clone)]
pub struct Scratch {
    pub logits: Ref,
    pub pick: Ref,
    pub wts: Ref,
    pub bucket: Ref,
    pub members: Ref,
    pub items: Ref,
    pub count: Ref,
    pub act: Ref,
    pub y: Ref,
}

/// Upstream: `moe_sigmoid.zig:73  Sizes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub logits: usize,
    pub pick: usize,
    pub wts: usize,
    pub bucket: usize,
    pub members: usize,
    pub items: usize,
    pub count: usize,
    pub act: usize,
    pub y: usize,
}

/// Bytes of each scratch view for `rows` rows at hidden `d` and expert width
/// `width`.
///
/// Upstream: `moe_sigmoid.zig:76  bytes`.
pub fn bytes(r: Route, rows: usize, d: usize, width: usize) -> Sizes {
    let pairs = rows * r.slots();
    Sizes {
        logits: rows * r.experts * 4,
        pick: pairs * 4,
        wts: pairs * 4,
        bucket: (r.experts + 1) * 4,
        members: pairs * 4,
        items: block_rows::max_items(pairs, r.experts + 1) * 12,
        count: 4,
        act: pairs * width * 2,
        y: pairs * d * 4,
    }
}

/// out [rows, d] bf16 = the layer's MoE of x [rows, d] bf16; router [E, d] bf16
/// rows, bias [E] fp32.
///
/// Upstream: `moe_sigmoid.zig:82  encode`.
#[allow(clippy::too_many_arguments)]
pub fn encode(
    e: &Encoder<'_>,
    p: &Pipes,
    br: &block_rows::Pipes,
    r: Route,
    x: &Ref,
    d: usize,
    rows: usize,
    router: &Ref,
    bias: &Ref,
    ex: &Experts,
    s: &Scratch,
    out: &Ref,
) -> Result<(), Error> {
    r.check()?;
    if rows == 0 {
        return Err(Error::EmptyRows);
    }
    let a = args_of(r, rows, d);
    let mut at: usize = 0;
    while at < rows {
        // the router's 16-row launches
        let n = std::cmp::min(16, rows - at);
        let x_at = Ref {
            buf: x.buf.clone(),
            off: x.off + at * d * 2,
        };
        let logits_at = Ref {
            buf: s.logits.buf.clone(),
            off: s.logits.off + at * r.experts * 4,
        };
        br.dense(
            e,
            &x_at,
            router,
            router,
            &logits_at,
            block_rows::Args {
                rows: arg_u32(n),
                k: arg_u32(d),
                n: arg_u32(r.experts),
                ldx: arg_u32(d),
                ldy: arg_u32(r.experts),
                bf16: 1,
            },
        )?;
        at += 16;
    }
    e.barrier();
    e.set_pipeline(&p.select);
    for (i, b) in [&s.logits, bias].into_iter().enumerate() {
        e.set_buffer(&b.buf, b.off, i);
    }
    e.set_value(&a, 2);
    e.set_buffer(&s.pick.buf, s.pick.off, 3);
    e.set_buffer(&s.wts.buf, s.wts.off, 4);
    e.dispatch(
        (rows as u64, 1, 1),
        (std::cmp::min(rows, 64) as u64, 1, 1),
    );
    e.barrier();
    apply(e, p, br, r, x, d, rows, ex, s, out)
}

/// out [rows, d] bf16 = the experts at s.pick weighted by s.wts (a dense MLP:
/// one expert, picks 0, weights 1).
///
/// Upstream: `moe_sigmoid.zig:103  apply`.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    e: &Encoder<'_>,
    p: &Pipes,
    br: &block_rows::Pipes,
    r: Route,
    x: &Ref,
    d: usize,
    rows: usize,
    ex: &Experts,
    s: &Scratch,
    out: &Ref,
) -> Result<(), Error> {
    r.check()?;
    if rows == 0 {
        return Err(Error::EmptyRows);
    }
    let a = args_of(r, rows, d);
    e.set_pipeline(&p.plan);
    e.set_buffer(&s.pick.buf, s.pick.off, 0);
    e.set_value(&a, 1);
    for (i, b) in [&s.bucket, &s.members, &s.items, &s.count]
        .into_iter()
        .enumerate()
    {
        e.set_buffer(&b.buf, b.off, 2 + i);
    }
    e.dispatch((1, 1, 1), (1, 1, 1));
    e.barrier();
    let plan = block_rows::Plan {
        items: s.items.clone(),
        members: s.members.clone(),
        count: s.count.clone(),
        most: block_rows::max_items(rows * r.slots(), r.experts + 1),
    };
    let up = block_rows::PickArgs {
        k: arg_u32(d),
        n: arg_u32(ex.width),
        ldx: arg_u32(d),
        slots: arg_u32(r.slots()),
        bf16: u32::from(ex.bf16),
    };
    br.gate_up(e, x, &ex.w, &ex.at, &plan, &s.act, up)?;
    e.barrier();
    let dn = block_rows::PickArgs {
        k: arg_u32(ex.width),
        n: arg_u32(d),
        ..up
    };
    br.down(e, &s.act, &ex.w, &ex.at, &plan, &s.y, dn)?;
    e.barrier();
    e.set_pipeline(&p.combine);
    e.set_buffer(&s.y.buf, s.y.off, 0);
    e.set_buffer(&s.wts.buf, s.wts.off, 1);
    e.set_value(&a, 2);
    e.set_buffer(&out.buf, out.off, 3);
    e.dispatch((d as u64, rows as u64, 1), (256, 1, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `moe_sigmoid.zig:130  test "MoE route: Kolibri's and Ling's
    /// shapes pass, others are refused before a launch"`.
    #[test]
    fn moe_route_kolibris_and_lings_shapes_pass_others_are_refused_before_a_launch() {
        Route::new(384, 6, true).check().unwrap();
        Route {
            score: true,
            normalize: true,
            scale: 2.5,
            groups: 8,
            keep: 4,
            ..Route::new(128, 8, false)
        }
        .check()
        .unwrap();
        assert_eq!(
            Err(Error::UnsupportedRoute),
            Route::new(8, 9, true).check()
        );
        assert_eq!(
            Err(Error::UnsupportedRoute),
            Route {
                groups: 3,
                ..Route::new(10, 2, true)
            }
            .check()
        );
        // one expert a group: its best-two sum is -inf in every group, so
        // groups would be kept by id (as CUDA refuses)
        assert_eq!(
            Err(Error::UnsupportedRoute),
            Route {
                groups: 2,
                keep: 1,
                ..Route::new(2, 1, false)
            }
            .check()
        );
        assert_eq!(7, Route::new(384, 6, true).slots());
    }

    /// The pipelines compile over the byte-identical kernel (live).
    #[test]
    fn the_pipelines_compile() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the pipelines test skips");
            return;
        };
        let p = Pipes::init(gpu.device(), 0).unwrap();
        assert_eq!(32, p.select.simd_width());
        assert_eq!(32, p.plan.simd_width());
        assert_eq!(32, p.combine.simd_width());
    }
}
