//! GLM-5.3-Flash's glue on CUDA: the Python family's `cuda/glue.py` on
//! `glm_glue.cu`.
//!
//! Port of the host launch surface of `zig/src/families/glm/cuda_glue.zig`
//! (344 lines): the kernel handle table in field order, `Set`, shared-memory
//! constants and the wrappers the latent/DSA host tests drive (rmsnorm,
//! router, sliceSum, chunksSmem). Module loading stays device-bound.

use crate::cuda_capture::{Args, Function, Seen, SharedRecorder};
use crate::cuda_mm;

/// The refusals the glue wrappers raise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlueError {
    NoRmsnormWidth,
    NoSwigluBlock,
    TopkTooWide,
    RouterWidth,
    RowShape,
    WidthNotEights,
    RowsUnaligned,
    StreamsNotFour,
    HcShape,
    BadBits,
    BadShape,
    KNotMultipleOf64,
    FormatNotLoaded,
}

impl std::fmt::Display for GlueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GlueError::NoRmsnormWidth => "NoRmsnormWidth",
            GlueError::NoSwigluBlock => "NoSwigluBlock",
            GlueError::TopkTooWide => "TopkTooWide",
            GlueError::RouterWidth => "RouterWidth",
            GlueError::RowShape => "RowShape",
            GlueError::WidthNotEights => "WidthNotEights",
            GlueError::RowsUnaligned => "RowsUnaligned",
            GlueError::StreamsNotFour => "StreamsNotFour",
            GlueError::HcShape => "HcShape",
            GlueError::BadBits => "BadBits",
            GlueError::BadShape => "BadShape",
            GlueError::KNotMultipleOf64 => "KNotMultipleOf64",
            GlueError::FormatNotLoaded => "FormatNotLoaded",
        })
    }
}

impl std::error::Error for GlueError {}

macro_rules! kernel_struct {
    ($($name:ident),* $(,)?) => {
        /// The upstream kernel field names, in declaration order.
        pub const KERNEL_NAMES: &[&str] = &[$(stringify!($name)),*];

        /// Our glm_glue.cu's functions.
        ///
        /// Upstream: `cuda_glue.zig:36  pub const Kernels`.
        #[derive(Clone, Debug)]
        pub struct Kernels {
            $(pub $name: Function,)*
        }

        impl Kernels {
            /// The fake handles: field order numbers them 1.. in order.
            #[must_use]
            pub fn fake() -> Kernels {
                let mut i = 0usize;
                Kernels {
                    $($name: {
                        i += 1;
                        Function::new(i)
                    },)*
                }
            }
        }
    };
}

kernel_struct!(
    rmsnorm_4096,
    rmsnorm_1536,
    rmsnorm_512,
    rmsnorm_6144,
    rmsnorm_2048,
    rmsnorm_4096_f32w,
    residual_add,
    residual_add_own,
    stream_mean,
    rank_sum,
    hc_post,
    hc_post_own,
    combine,
    combine_tail,
    combine_shared,
    slice_sum,
    top1,
    top1_sums,
    put_words,
    embed_b16,
    conv_shift,
    swiglu_512,
    swiglu_64,
    group_sums,
    topk,
    router_tile,
    hc_partial,
    hc_partial8,
    hc_finish,
    hc_finish_f32w,
    absorb_q,
    expand_v,
    lat_write,
    lat_write_fp8,
    index_write,
    pool_keys,
    select_rows,
    select_rows_wide,
    dsel_scan,
    dsel_merge,
    bmm_decode,
    bmm_rows,
    bmm_tile,
    bmm_tile1,
    bmm_d32s1,
    bmm_d32s2,
    bmm_d32s3,
    bmm_d64s2,
    chunks_16,
    chunks_32,
    chunks_16_fp8,
    chunks_32_fp8,
    merge,
    scores,
);

/// `fieldId(name)` in the Zig test: the kernel handle's 1-based field id.
///
/// Upstream: `cuda_latent_test.zig:101  fn fieldId`.
///
/// # Panics
/// For a name not in [`KERNEL_NAMES`].
#[must_use]
pub fn field_id(name: &str) -> usize {
    KERNEL_NAMES
        .iter()
        .position(|n| *n == name)
        .expect("a glue kernel name")
        + 1
}

/// A hidden-size norm's weight: bf16, or float32 (FP4-Local's) read as
/// float32 by the `_f32w` kernels.
///
/// Upstream: `cuda_glue.zig:33  pub const Norm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    Bf16(u64),
    F32(u64),
}

/// What the forward's kernels launch from.
///
/// Upstream: `cuda_glue.zig:10  pub const Set` (the host launch fields; the
/// device-only handles stay device-bound). The safe recorder is cloned in.
#[derive(Clone)]
pub struct Set<'a> {
    pub glue: &'a Kernels,
    pub mm: Option<&'a cuda_mm::Kernels>,
    pub packs: Option<&'a cuda_mm::Packed>,
    pub prompt: bool,
    /// A decode window's DSA select on many CTAs (`TF_GLM_DSEL`, default on).
    pub dsel: bool,
    /// Full GLM-5.3's roped latent rows (576): `cuda.mla`'s absorb, rope and
    /// 16-head chunk tiles; GLM-5.3-Flash: none.
    pub mla: Option<&'a crate::cuda_mla::Mla>,
    pub rec: SharedRecorder,
}

impl<'a> Set<'a> {
    /// A set over `glue` with the default options and recorder `rec`.
    #[must_use]
    pub fn new(glue: &'a Kernels, rec: SharedRecorder) -> Set<'a> {
        Set {
            glue,
            mm: None,
            packs: None,
            prompt: false,
            dsel: false,
            mla: None,
            rec,
        }
    }

    #[must_use]
    pub fn with_mla(mut self, mla: &'a crate::cuda_mla::Mla) -> Set<'a> {
        self.mla = Some(mla);
        self
    }

    #[must_use]
    pub fn with_mm(mut self, mm: &'a cuda_mm::Kernels) -> Set<'a> {
        self.mm = Some(mm);
        self
    }

    #[must_use]
    pub fn with_prompt(mut self, prompt: bool) -> Set<'a> {
        self.prompt = prompt;
        self
    }

    /// Records one launch through this set's recorder.
    pub fn launch(
        &self,
        f: Function,
        grid: [u32; 3],
        block: u32,
        shared: u32,
        args: &Args,
    ) -> Seen {
        self.rec
            .borrow_mut()
            .record(f.id, grid, block, shared, args.values())
    }
}

/// `tf_glm_bmm_tile`'s shared memory: 3 stages of 128 x and 64 w rows, 64
/// bf16 a row.
///
/// Upstream: `cuda_glue.zig:181  pub const bmm_tile_smem`.
pub const BMM_TILE_SMEM: u32 = 3 * (128 + 64) * 64 * 2;
/// `tf_glm_bmm_tile1`'s `[bf16, fp32 out]`.
///
/// Upstream: `cuda_glue.zig:183  pub const bmm_tile1_smem`.
pub const BMM_TILE1_SMEM: [u32; 2] = [
    3 * (128 + 128) * 32 * 2,
    128 * (128 + 4) * 4,
];

/// `common/mla.cuh`'s `wide_smem<hb>()`: q (hb x 512), two 32-key tiles, p
/// (hb x 32) in bf16, then max/sum scratch.
///
/// Upstream: `cuda_glue.zig:188  pub fn chunksSmem`.
#[must_use]
pub fn chunks_smem(hb: u32) -> u32 {
    (hb * 512 + 2 * 32 * 512 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4
}

/// K slices of the router's dot (`glue.ROUTER_KS`).
///
/// Upstream: `cuda_glue.zig:192  pub const router_ks`.
pub const ROUTER_KS: usize = 8;
/// Shared bytes `tf_glm_router_tile` stages (`common/router_mma.cuh`).
pub const ROUTER_TILE_SMEM: u32 = 2 * (64 + 32) * (64 + 8) * 2;
/// K blocks of the hyper-connection mixing dots (`glue.HC_BLOCKS`).
pub const HC_BLOCKS: usize = 16;

fn i64_of(v: usize) -> i64 {
    v as i64
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// `glue.rmsnorm`: bf16(w * bf16(x / sqrt(mean(x^2) + eps))) into `out`,
/// with `xs` each 64 outputs' fp32 sum.
///
/// Upstream: `cuda_glue.zig:130  pub fn rmsnorm`.
///
/// # Errors
/// [`GlueError::NoRmsnormWidth`] for an unsupported hidden width.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(
    set: &Set<'_>,
    x: u64,
    x_stride: usize,
    w: u64,
    out: u64,
    o_stride: usize,
    xs: Option<u64>,
    eps: f32,
    rows: usize,
    d: usize,
) -> Result<(), GlueError> {
    let (f, warps): (Function, u32) = match d {
        4096 => (set.glue.rmsnorm_4096, 8),
        1536 => (set.glue.rmsnorm_1536, 4),
        512 => (set.glue.rmsnorm_512, 4),
        6144 => (set.glue.rmsnorm_6144, 8),
        2048 => (set.glue.rmsnorm_2048, 4),
        _ => return Err(GlueError::NoRmsnormWidth),
    };
    let mut a = Args::new();
    a.add64(x)
        .add_i64(i64_of(x_stride))
        .add64(w)
        .add64(out)
        .add_i64(i64_of(o_stride))
        .add64(xs.unwrap_or(0))
        .add_f32(eps)
        .add_i32(i32::from(xs.is_some()));
    set.launch(f, [rows as u32, 1, 1], warps * 32, 0, &a);
    Ok(())
}

/// rmsnorm by a `Norm`: a float32 weight through `rmsnorm_4096_f32w`,
/// rmsnorm_4096's arithmetic.
///
/// Upstream: `cuda_glue.zig:152  pub fn rmsnormBy`.
///
/// # Errors
/// [`GlueError::NoRmsnormWidth`] when a float32 weight is not 4096 wide.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_by(
    set: &Set<'_>,
    x: u64,
    x_stride: usize,
    n: Norm,
    out: u64,
    o_stride: usize,
    xs: Option<u64>,
    eps: f32,
    rows: usize,
    d: usize,
) -> Result<(), GlueError> {
    let g = match n {
        Norm::Bf16(w) => return rmsnorm(set, x, x_stride, w, out, o_stride, xs, eps, rows, d),
        Norm::F32(g) => g,
    };
    if d != 4096 {
        return Err(GlueError::NoRmsnormWidth);
    }
    let mut a = Args::new();
    a.add64(x)
        .add_i64(i64_of(x_stride))
        .add64(g)
        .add64(out)
        .add_i64(i64_of(o_stride))
        .add64(xs.unwrap_or(0))
        .add_f32(eps)
        .add_i32(i32::from(xs.is_some()));
    set.launch(set.glue.rmsnorm_4096_f32w, [rows as u32, 1, 1], 256, 0, &a);
    Ok(())
}

/// swiglu's column block: 512 where it divides the width, else 64.
///
/// Upstream: `cuda_glue.zig:167  fn swigluBlock`.
///
/// # Errors
/// [`GlueError::NoSwigluBlock`] for another width.
pub fn swiglu_block(w: usize) -> Result<usize, GlueError> {
    if w % 512 == 0 {
        return Ok(512);
    }
    if w % 64 == 0 {
        return Ok(64);
    }
    Err(GlueError::NoSwigluBlock)
}

/// `glue.swiglu`: [gate | up] -> bf16(bf16(silu(min(g, L))) * clip(u, -L, L)),
/// 64-sums in `xs`.
///
/// Upstream: `cuda_glue.zig:175  pub fn swiglu`.
///
/// # Errors
/// [`GlueError::NoSwigluBlock`] for a width neither block divides.
#[allow(clippy::too_many_arguments)]
pub fn swiglu(
    set: &Set<'_>,
    gu: u64,
    out: u64,
    xs: u64,
    limit: f32,
    rows: usize,
    w: usize,
) -> Result<(), GlueError> {
    let block = swiglu_block(w)?;
    let (f, threads) = if block == 512 {
        (set.glue.swiglu_512, 128u32)
    } else {
        (set.glue.swiglu_64, 64u32)
    };
    let mut a = Args::new();
    a.add64(gu)
        .add64(out)
        .add64(xs)
        .add_f32(limit)
        .add_i64(i64_of(w));
    set.launch(
        f,
        [rows as u32, (w / block) as u32, 1],
        threads,
        0,
        &a,
    );
    Ok(())
}

/// glue.router: out [m][ne] fp32 = x . w rows; d a multiple of router_ks x 64,
/// rows on 16 bytes; K slices in `part`.
///
/// Upstream: `cuda_glue.zig:199  pub fn router`.
///
/// # Errors
/// [`GlueError::RouterWidth`] / [`GlueError::RowShape`] for a bad shape.
#[allow(clippy::too_many_arguments)]
pub fn router(
    set: &Set<'_>,
    x: u64,
    x_stride: usize,
    w: u64,
    out: u64,
    part: u64,
    m: usize,
    d: usize,
    ne: usize,
) -> Result<(), GlueError> {
    if d % (ROUTER_KS * 64) != 0 {
        return Err(GlueError::RouterWidth);
    }
    if x % 16 != 0 || x_stride % 8 != 0 || w % 16 != 0 {
        return Err(GlueError::RowShape);
    }
    let mut a = Args::new();
    a.add64(x)
        .add64(w)
        .add64(part)
        .add_i64(i64_of(m))
        .add_i64(i64_of(x_stride))
        .add_i64(i64_of(d))
        .add_i64(i64_of(ne))
        .add_i32(ROUTER_KS as i32);
    set.launch(
        set.glue.router_tile,
        [cdiv(m, 64), cdiv(ne, 32), ROUTER_KS as u32],
        128,
        ROUTER_TILE_SMEM,
        &a,
    );
    slice_sum(set, part, out, m * ne, ROUTER_KS, true)
}

/// `glue._router_sum` and `qmm._reduce`: `total` values summed over `ks`
/// slices in slice order, fp32 or bf16 out.
///
/// Upstream: `cuda_glue.zig:325  pub fn sliceSum`.
///
/// # Errors
/// None for the host slice.
pub fn slice_sum(
    set: &Set<'_>,
    part: u64,
    out: u64,
    total: usize,
    ks: usize,
    wide: bool,
) -> Result<(), GlueError> {
    let mut a = Args::new();
    a.add64(part)
        .add64(out)
        .add_i64(i64_of(total))
        .add_i32(ks as i32)
        .add_i32(i32::from(wide));
    set.launch(
        set.glue.slice_sum,
        [cdiv(total, 1024), 1, 1],
        128,
        0,
        &a,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_glue.zig:327  test "the wrappers' shape rules as glue.py's"`.
    #[test]
    fn the_wrappers_shape_rules_as_glue_pys() {
        assert_eq!(Ok(512), swiglu_block(6144));
        assert_eq!(Ok(512), swiglu_block(1024));
        assert_eq!(Ok(64), swiglu_block(704));
        assert_eq!(Ok(64), swiglu_block(640));
        assert_eq!(Err(GlueError::NoSwigluBlock), swiglu_block(96));
    }

    /// Port-added: the kernel field-id table matches upstream's field order
    /// for the handles the host tests name.
    #[test]
    fn port_added_field_ids_follow_the_struct_order() {
        assert_eq!(1, field_id("rmsnorm_4096"));
        assert_eq!(3, field_id("rmsnorm_512"));
        assert_eq!(31, field_id("absorb_q"));
        assert_eq!(33, field_id("lat_write"));
        assert_eq!(49, field_id("chunks_16"));
        assert_eq!(50, field_id("chunks_32"));
        assert_eq!(53, field_id("merge"));
        assert_eq!(54, field_id("scores"));
        assert_eq!(KERNEL_NAMES.len(), 54);
    }
}
