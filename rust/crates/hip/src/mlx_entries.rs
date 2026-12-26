//! The registry's MLX affine entries: each tile with its needs, the shapes it
//! has code for and its launch.
//!
//! Port of `zig/src/hip/launches/mlx_entries.zig` (596 lines) and
//! `zig/src/hip/launches/mlx_entries12_test.zig` (156 lines): the host entry
//! table, the capability/shape rules, the GPU/policy environment and the
//! registry selection tests. The HIP launches themselves stay with the
//! recorded device walks.

use std::sync::LazyLock;

use tensorfold_core::quant::types::Format;

use crate::affine::{self, Kernels};
use crate::caps::{Act, Caps, Matrix as CapsMatrix};
use crate::registry::{Env, Entry, Family, Op, Path, Registry, Rounds, Shape};

/// Upstream: `mlx_entries.zig:17  fn always`.
fn always(_: Env) -> bool {
    true
}

/// Upstream: `mlx_entries.zig:21  fn rdna2`.
fn rdna2(e: Env) -> bool {
    !e.bf16
}

/// gfx11's matrix cores, whose tiles write the dot2 GEMM tiles' bytes.
///
/// Upstream: `mlx_entries.zig:26  fn matrix11`.
fn matrix11(e: Env) -> bool {
    e.matrix && e.matrix_item
}

/// gfx12's matrix cores: tiles of their own family (registry.Family.matrix12).
///
/// Upstream: `mlx_entries.zig:31  fn matrix12`.
fn matrix12(e: Env) -> bool {
    e.matrix && !e.matrix_item
}

/// Upstream: `mlx_entries.zig:36  fn streamOn`.
fn stream_on(e: Env) -> bool {
    e.stream_on
}

/// Upstream: `mlx_entries.zig:40  fn gemmOn`.
fn gemm_on(e: Env) -> bool {
    e.gemm_on
}

/// Upstream: `mlx_entries.zig:44  fn matrixOn`.
fn matrix_on(e: Env) -> bool {
    e.matrix && e.matrix_on && e.gemm_on
}

/// Upstream: `mlx_entries.zig:50  fn groupOk`.
fn group_ok(s: Shape) -> bool {
    matches!(s.group, 32 | 64 | 128)
}

/// Upstream: `mlx_entries.zig:54  fn widthOk`.
fn width_ok(s: Shape) -> bool {
    matches!(s.bits, 2 | 3 | 4 | 5 | 6 | 8)
}

/// The words the GEMM tiles load wide, and tables of one kind.
///
/// Upstream: `mlx_entries.zig:62  fn gemmFits`.
fn gemm_fits(s: Shape) -> bool {
    s.words_aligned && s.tables_alike
}

/// The stream tile: whole groups of a multiple of 32, x on 16 bytes, 16-bit
/// tables of one kind.
///
/// Upstream: `mlx_entries.zig:67  fn streamShape`.
fn stream_shape(s: Shape) -> bool {
    let group = u32::from(s.group);
    s.n >= 1
        && s.group != 0
        && group % 32 == 0
        && i32::from(s.group) <= affine::LANE_GROUP_MAX
        && s.k % group == 0
        && s.x_aligned
        && s.tables != tensorfold_core::quant::types::Tables::F32
        && s.tables_alike
        && width_ok(s)
}

/// Upstream: `mlx_entries.zig:72  fn lanesOk`.
fn lanes_ok(s: Shape) -> bool {
    let group = u32::from(s.group);
    s.m >= 1
        && s.m <= affine::LANE_ROWS as u32
        && s.n >= 1
        && s.group != 0
        && group % 32 == 0
        && i32::from(s.group) <= affine::LANE_GROUP_MAX
        && s.k % group == 0
}

/// Upstream: `mlx_entries.zig:77  fn rowOk`.
fn row_ok(s: Shape) -> bool {
    s.m == 1 && lanes_ok(s) && Kernels::row_lanes((s.k / u32::from(s.group)) as i32) != 0
}

/// Upstream: `mlx_entries.zig:81  fn blockOk`.
fn block_ok(s: Shape) -> bool {
    let group = u32::from(s.group);
    s.m >= 1 && s.n >= 1 && s.group != 0 && group % 32 == 0 && s.k % group == 0 && s.k % 16 == 0
}

/// Upstream: `mlx_entries.zig:85  fn prefillOk`.
fn prefill_ok(s: Shape) -> bool {
    let group = u32::from(s.group);
    s.m >= 1
        && s.n >= 1
        && s.k >= 1
        && group_ok(s)
        && s.k % group == 0
        && s.k % 16 == 0
}

/// What the activation type's dot2 kernels take of a product: any group of
/// an even width.
///
/// Upstream: `mlx_entries.zig:90  fn dot2Shape`.
fn dot2_shape(s: Shape) -> bool {
    let group = u32::from(s.group);
    s.m >= 1
        && s.n >= 1
        && s.k >= 1
        && s.group != 0
        && group % 2 == 0
        && s.k % group == 0
}

/// What a decode launch takes of a product on this build: the checks every
/// tile of it shares.
///
/// Upstream: `mlx_entries.zig:96  fn valid`.
fn valid(s: Shape) -> bool {
    if s.fp16 {
        return dot2_shape(s);
    }
    let group = u32::from(s.group);
    s.m >= 1 && s.n >= 1 && group_ok(s) && s.k % group == 0 && s.k % 16 == 0
}

/// Upstream: `mlx_entries.zig:102  fn routedOk`.
fn routed_ok(s: Shape) -> bool {
    group_ok(s) && s.items >= 1
}

fn fits_split(s: Shape) -> bool {
    let group = u32::from(s.group);
    s.parts > 1 && s.fp16 && valid(s) && group_ok(s) && (s.k / group) % s.parts == 0
}

fn fits_stream(s: Shape) -> bool {
    stream_shape(s) && (s.round || valid(s))
}

fn fits_row(s: Shape) -> bool {
    valid(s) && group_ok(s) && row_ok(s)
}

fn fits_lanes(s: Shape) -> bool {
    valid(s) && group_ok(s) && lanes_ok(s)
}

fn fits_wide(s: Shape) -> bool {
    valid(s) && group_ok(s) && s.m > 8 && (s.m < 64 || s.k % 16 != 0)
}

fn fits_matrix(s: Shape) -> bool {
    valid(s) && block_ok(s) && !s.fp16 && gemm_fits(s)
}

fn fits_gemm(s: Shape) -> bool {
    valid(s) && group_ok(s) && block_ok(s) && gemm_fits(s)
}

fn fits_block(s: Shape) -> bool {
    valid(s) && group_ok(s) && block_ok(s)
}

fn fits_tiled(s: Shape) -> bool {
    dot2_shape(s) && !group_ok(s) && s.m > 1 && s.group <= 128
}

fn fits_reference(s: Shape) -> bool {
    dot2_shape(s)
}

fn fits_routed_stream(s: Shape) -> bool {
    routed_ok(s) && stream_shape(s)
}

fn fits_routed_row(s: Shape) -> bool {
    routed_ok(s) && row_ok(s)
}

fn fits_routed_lanes(s: Shape) -> bool {
    routed_ok(s) && lanes_ok(s)
}

fn fits_routed_matrix(s: Shape) -> bool {
    routed_ok(s) && block_ok(s) && !s.fp16 && gemm_fits(s)
}

fn fits_routed_gemm(s: Shape) -> bool {
    routed_ok(s) && block_ok(s) && gemm_fits(s)
}

fn fits_routed_block(s: Shape) -> bool {
    routed_ok(s) && block_ok(s)
}

fn fits_group(s: Shape) -> bool {
    stream_shape(s)
}

fn fits_pair(s: Shape) -> bool {
    s.pairs && s.n >= 2 && s.n % 2 == 0 && stream_shape(s)
}

fn kp_fits<const TIER: usize>(s: Shape) -> bool {
    prefill_ok(s) && gemm_fits(s) && Kernels::tier_takes(TIER, s.m as i32)
}

fn fits_prefill_matrix(s: Shape) -> bool {
    prefill_ok(s) && !s.fp16 && gemm_fits(s)
}

/// The item tile's most rows a launch (`m`).
///
/// Upstream: `mlx_entries.zig:177  const item_rows`.
const ITEM_ROWS: u32 = 1024;

/// An expert's average rows the 64-row item tile takes: past them it splits
/// an expert and reads its weights twice.
///
/// Upstream: `mlx_entries.zig:180  const item_expert_rows`.
const ITEM_EXPERT_ROWS: u32 = 64;

fn fits_prefill_item(s: Shape) -> bool {
    fits_prefill_matrix(s)
        && s.m <= ITEM_ROWS
        && (s.expert_rows == 0 || s.expert_rows <= ITEM_EXPERT_ROWS)
}

/// The deepest product (codes a row) the skewed tile takes: past it a band
/// of blocks outgrows the caches at 3 a WGP.
///
/// Upstream: `mlx_entries.zig:190  const skew_k`.
const SKEW_K: u32 = 8192;

fn fits_prefill_skew(s: Shape) -> bool {
    fits_prefill_matrix(s) && s.k <= SKEW_K
}

/// The routed cuts are Flash Next's by pairs (rows16 to 820 rows, rows32 to
/// 1,380): 16 and 27 rows an expert.
///
/// Upstream: `mlx_entries.zig:194  const rows16_expert_rows` / `rows32_expert_rows`.
const ROWS16_EXPERT_ROWS: u32 = 16;
const ROWS32_EXPERT_ROWS: u32 = 27;

fn fits_routed_prefill_rows27(s: Shape) -> bool {
    fits_prefill_item(s) && s.expert_rows <= ROWS32_EXPERT_ROWS
}

fn fits_routed_prefill_rows64(s: Shape) -> bool {
    fits_prefill_item(s) && s.expert_rows <= 64
}

fn fits_plain_prefill_rows64(s: Shape) -> bool {
    fits_prefill_matrix(s) && s.m <= 64
}

fn fits_routed_prefill_rows16(s: Shape) -> bool {
    fits_prefill_item(s) && s.expert_rows <= ROWS16_EXPERT_ROWS
}

fn fits_plain_prefill_rows32(s: Shape) -> bool {
    fits_prefill_matrix(s) && s.m <= 32
}

fn fits_prefill_gemm(s: Shape) -> bool {
    prefill_ok(s) && gemm_fits(s)
}

fn fits_prefill_block(s: Shape) -> bool {
    prefill_ok(s)
}

/// The device launches are not executed by the host selection slice.
fn launch_stub() {}

macro_rules! entry {
    ($id:expr, $op:expr, $path:expr, $family:expr, $fits:expr,
     caps = $caps:expr, policy = $policy:expr, rounds = $rounds:expr, round_any = $round_any:expr $(,)?) => {
        Entry {
            id: $id,
            format: Format::Mlx,
            op: $op,
            path: $path,
            family: $family,
            caps: $caps,
            policy: $policy,
            fits: $fits,
            rounds: $rounds,
            round_any: $round_any,
            launch: launch_stub,
        }
    };
}

static PROJECT_DECODE: [Entry; 10] = [
    entry!(
        "mlx.project.decode.split",
        Op::Project,
        Path::Decode,
        Family::Split,
        fits_split,
        caps = rdna2,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.stream",
        Op::Project,
        Path::Decode,
        Family::Stream,
        fits_stream,
        caps = always,
        policy = stream_on,
        rounds = Rounds::Always,
        round_any = true
    ),
    entry!(
        "mlx.project.decode.row",
        Op::Project,
        Path::Decode,
        Family::Row,
        fits_row,
        caps = always,
        policy = always,
        rounds = Rounds::Fp16,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.lanes",
        Op::Project,
        Path::Decode,
        Family::Lanes,
        fits_lanes,
        caps = always,
        policy = always,
        rounds = Rounds::Fp16,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.wide",
        Op::Project,
        Path::Decode,
        Family::Wide,
        fits_wide,
        caps = rdna2,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.matrix",
        Op::Project,
        Path::Decode,
        Family::Gemm,
        fits_matrix,
        caps = matrix11,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.gemm",
        Op::Project,
        Path::Decode,
        Family::Gemm,
        fits_gemm,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.block",
        Op::Project,
        Path::Decode,
        Family::Gemm,
        fits_block,
        caps = always,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.tiled",
        Op::Project,
        Path::Decode,
        Family::Tiled,
        fits_tiled,
        caps = rdna2,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.decode.reference",
        Op::Project,
        Path::Decode,
        Family::Reference,
        fits_reference,
        caps = rdna2,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
];

static ROUTED_DECODE: [Entry; 6] = [
    entry!(
        "mlx.routed.decode.stream",
        Op::Routed,
        Path::Decode,
        Family::Stream,
        fits_routed_stream,
        caps = always,
        policy = stream_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.decode.row",
        Op::Routed,
        Path::Decode,
        Family::Row,
        fits_routed_row,
        caps = always,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.decode.lanes",
        Op::Routed,
        Path::Decode,
        Family::Lanes,
        fits_routed_lanes,
        caps = always,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.decode.matrix",
        Op::Routed,
        Path::Decode,
        Family::Gemm,
        fits_routed_matrix,
        caps = matrix11,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.decode.gemm",
        Op::Routed,
        Path::Decode,
        Family::Gemm,
        fits_routed_gemm,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.decode.block",
        Op::Routed,
        Path::Decode,
        Family::Gemm,
        fits_routed_block,
        caps = always,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
];

static OTHER_DECODE: [Entry; 2] = [
    entry!(
        "mlx.group.decode.stream",
        Op::Group,
        Path::Decode,
        Family::Stream,
        fits_group,
        caps = always,
        policy = stream_on,
        rounds = Rounds::Never,
        round_any = true
    ),
    entry!(
        "mlx.routed_act.decode.stream",
        Op::RoutedAct,
        Path::Decode,
        Family::Stream,
        fits_pair,
        caps = always,
        policy = stream_on,
        rounds = Rounds::Never,
        round_any = false
    ),
];

static PREFILL_PROJECT: [Entry; 9] = [
    entry!(
        "mlx.project.prefill.kp0",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<0>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.kp1",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<1>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.kp2",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<2>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.kp3",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<3>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.matrix",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        fits_prefill_matrix,
        caps = matrix11,
        policy = matrix_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.skew",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        fits_prefill_skew,
        caps = matrix11,
        policy = matrix_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.matrix12",
        Op::Project,
        Path::Prefill,
        Family::Matrix12,
        fits_prefill_matrix,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.gemm",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        fits_prefill_gemm,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.block",
        Op::Project,
        Path::Prefill,
        Family::Gemm,
        fits_prefill_block,
        caps = always,
        policy = always,
        rounds = Rounds::Always,
        round_any = false
    ),
];

static PREFILL_ROUTED: [Entry; 9] = [
    entry!(
        "mlx.routed.prefill.kp0",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<0>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.kp1",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<1>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.kp2",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<2>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.kp3",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        kp_fits::<3>,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.matrix",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        fits_routed_matrix,
        caps = matrix11,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.skew",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        fits_prefill_skew,
        caps = matrix11,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.matrix12",
        Op::Routed,
        Path::Prefill,
        Family::Matrix12,
        fits_routed_matrix,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.gemm",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        fits_routed_gemm,
        caps = always,
        policy = gemm_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.block",
        Op::Routed,
        Path::Prefill,
        Family::Gemm,
        fits_routed_block,
        caps = always,
        policy = always,
        rounds = Rounds::Never,
        round_any = false
    ),
];

static ROUTED_ITEM: [Entry; 1] = [entry!(
    "mlx.routed.prefill.item64",
    Op::Routed,
    Path::Prefill,
    Family::Gemm,
    fits_prefill_item,
    caps = matrix11,
    policy = matrix_on,
    rounds = Rounds::Never,
    round_any = false
)];

static ROWS_ENTRIES: [Entry; 5] = [
    entry!(
        "mlx.routed.prefill.rows32",
        Op::Routed,
        Path::Prefill,
        Family::Matrix12,
        fits_routed_prefill_rows27,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.rows64",
        Op::Routed,
        Path::Prefill,
        Family::Matrix12,
        fits_routed_prefill_rows64,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.rows64",
        Op::Project,
        Path::Prefill,
        Family::Matrix12,
        fits_plain_prefill_rows64,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Always,
        round_any = false
    ),
    entry!(
        "mlx.routed.prefill.rows16",
        Op::Routed,
        Path::Prefill,
        Family::Matrix12,
        fits_routed_prefill_rows16,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Never,
        round_any = false
    ),
    entry!(
        "mlx.project.prefill.rows16",
        Op::Project,
        Path::Prefill,
        Family::Matrix12,
        fits_plain_prefill_rows32,
        caps = matrix12,
        policy = matrix_on,
        rounds = Rounds::Always,
        round_any = false
    ),
];

/// Every entry in upstream's concatenation order (`all`).
static ALL: LazyLock<Vec<Entry>> = LazyLock::new(|| {
    let mut out = Vec::new();
    out.extend_from_slice(&PROJECT_DECODE);
    out.extend_from_slice(&ROUTED_DECODE);
    out.extend_from_slice(&OTHER_DECODE);
    out.extend_from_slice(&PREFILL_PROJECT);
    out.extend_from_slice(&PREFILL_ROUTED);
    out.extend_from_slice(&ROUTED_ITEM);
    out.extend_from_slice(&ROWS_ENTRIES);
    out
});

/// All MLX affine entries.
///
/// Upstream: `mlx_entries.zig:396  pub const all`.
pub fn all() -> &'static [Entry] {
    &ALL
}

/// A registry over `gfx`'s tuning table and every MLX entry.
///
/// Upstream: `mlx_entries.zig:400  pub fn kernelsOn`.
///
/// # Panics
/// For a gfx name outside `caps`'s table.
pub fn kernels_on(gfx: &str) -> Registry<'static, 'static> {
    let caps = Caps::of(gfx).expect("a known GPU");
    Registry::init(Kernels::table_for(caps), all())
}

/// The GPU and run policy switches for `gfx`.
///
/// Upstream: `mlx_entries.zig:404  pub fn envOn`.
///
/// # Panics
/// For a gfx name outside `caps`'s table.
pub fn env_on(gfx: &str, stream_on: bool, gemm_on: bool, matrix_on: bool) -> Env {
    let caps = Caps::of(gfx).expect("a known GPU");
    // gfx12's matrix tiles off (TF_HIP_GFX12_WMMA)
    let matrix = caps.act == Act::Bf16 && caps.matrix == CapsMatrix::Wmma11;
    Env {
        bf16: caps.act == Act::Bf16,
        matrix,
        matrix_item: matrix,
        matrix_on: matrix && matrix_on,
        stream_on,
        gemm_on,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::Arg;
    use crate::matrix_item;
    use crate::matrix_rows;
    use crate::moe;
    use crate::registry;
    use crate::tuning;
    use tensorfold_core::quant::types::Tables;
    use tensorfold_core::wyhash::Wyhash;

    /// gfx1201 with TF_HIP_GFX12_WMMA=1 (Kernels.env): its matrix tiles, a
    /// family of their own.
    ///
    /// Upstream: `mlx_entries12_test.zig:11  fn envOn12`.
    fn env_on12(matrix_on: bool) -> Env {
        let mut e = env_on("gfx1201", true, true, matrix_on);
        e.matrix = true;
        e.matrix_item = false;
        e.matrix_on = matrix_on;
        e
    }

    /// Mirrors `mlx_entries.zig:410  test "a lane round and a prompt each keep one family at every row count, on every GPU and policy"`.
    #[test]
    fn a_lane_round_and_a_prompt_each_keep_one_family_at_every_row_count_on_every_gpu_and_policy() {
        for gfx in ["gfx1030", "gfx1100", "gfx1151", "gfx1201"] {
            let r = kernels_on(gfx);
            for matrix_on in [true, false] {
                r.verify(env_on(gfx, true, true, matrix_on), Format::Mlx)
                    .unwrap_or_else(|e| panic!("{gfx} matrix_on={matrix_on}: {e}"));
            }
        }
    }

    /// Mirrors `mlx_entries.zig:417  test "the previous decode tiles take over where the stream tile stops"`.
    #[test]
    fn the_previous_decode_tiles_take_over_where_the_stream_tile_stops() {
        let r = kernels_on("gfx1030");
        let mut shape = Shape {
            m: 1,
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            fp16: true,
            tables: Tables::F16,
            ..Shape::default()
        };
        let env = env_on("gfx1030", true, true, false);
        // a call outside a lane round: the stream tile to 16 rows, then the
        // wide tile, then the GEMM tile from 64
        for (m, want) in [
            (1u32, "stream"),
            (16, "stream"),
            (17, "wide"),
            (63, "wide"),
            (64, "gemm"),
            (200, "gemm"),
        ] {
            shape.m = m;
            let e = r
                .select(env, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap();
            assert!(e.id.ends_with(want), "m={m}: {} != {want}", e.id);
        }
        // a lane round keeps the stream tile
        shape.round = true;
        for m in [1u32, 16, 17, 63, 64, 200] {
            shape.m = m;
            assert_eq!(
                Family::Stream,
                r.select(env, Format::Mlx, Op::Project, Path::Decode, shape)
                    .unwrap()
                    .family
            );
        }
        // the same with the stream tile switched off: the reference tiles by rows
        let off = env_on("gfx1030", false, true, false);
        shape.m = 4;
        assert_eq!(
            Family::Lanes,
            r.select(off, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .family
        );
        shape.m = 1;
        assert_eq!(
            Family::Row,
            r.select(off, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .family
        );
    }

    /// Mirrors `mlx_entries.zig:442  test "the matrix cores take 16 rows and more of a call outside a lane round"`.
    #[test]
    fn the_matrix_cores_take_16_rows_and_more_of_a_call_outside_a_lane_round() {
        let r = kernels_on("gfx1100");
        let mut shape = Shape {
            m: 15,
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            fp16: false,
            ..Shape::default()
        };
        let on = env_on("gfx1100", true, true, true);
        assert!(
            r.select(on, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("stream")
        );
        shape.m = 16;
        assert!(
            r.select(on, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("matrix")
        );
        let off = env_on("gfx1100", true, true, false);
        assert!(
            r.select(off, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("stream")
        );
        shape.m = 17;
        assert!(
            r.select(off, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("gemm")
        );
        // words the GEMM tile cannot load wide keep the reference tile
        shape.words_aligned = false;
        assert!(
            r.select(off, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with("block")
        );
    }

    /// Mirrors `mlx_entries.zig:458  test "a prompt takes the K-parallel tiles by rows and by items, then the 128-row tile"`.
    #[test]
    fn a_prompt_takes_the_k_parallel_tiles_by_rows_and_by_items_then_the_128_row_tile() {
        let r = kernels_on("gfx1100");
        let env = env_on("gfx1100", true, true, true);
        let mut shape = Shape {
            m: 1,
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            fp16: false,
            ..Shape::default()
        };
        for (m, want) in [
            (1u32, "kp0"),
            (2, "kp0"),
            (3, "kp1"),
            (4, "kp1"),
            (5, "kp2"),
            (32, "kp2"),
            (33, "matrix"),
            (2048, "matrix"),
        ] {
            shape.m = m;
            assert!(
                r.select(env, Format::Mlx, Op::Project, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with(want),
                "m={m}"
            );
        }
        shape.items = 100;
        shape.m = 30;
        assert!(
            r.select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("kp3")
        );
        shape.items = 301;
        assert!(
            r.select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("matrix")
        );
        // without the matrix cores the dot2 GEMM tile
        shape.items = 0;
        shape.m = 64;
        assert!(
            r.select(
                env_on("gfx1100", true, true, false),
                Format::Mlx,
                Op::Project,
                Path::Prefill,
                shape
            )
            .unwrap()
            .id
            .ends_with("gemm")
        );
        // RDNA2 takes a plan of up to 410 items on the second K-parallel tile
        let v = kernels_on("gfx1030");
        shape.fp16 = true;
        shape.items = 350;
        shape.m = 10;
        assert!(
            v.select(
                env_on("gfx1030", true, true, false),
                Format::Mlx,
                Op::Routed,
                Path::Prefill,
                shape
            )
            .unwrap()
            .id
            .ends_with("kp1")
        );
    }

    /// Mirrors `mlx_entries.zig:484  test "gfx1151 takes the 2-row K-parallel tile for a plain prompt of 1 or 2 rows, the 1-row tile for 1 row of 2-bit or 3-bit codes"`.
    #[test]
    fn gfx1151_takes_the_2_row_k_parallel_tile_for_a_plain_prompt_of_1_or_2_rows_the_1_row_tile_for_1_row_of_2_bit_or_3_bit_codes()
     {
        let r = kernels_on("gfx1151");
        let mut shape = Shape {
            m: 1,
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            fp16: false,
            ..Shape::default()
        };
        // from 2 rows up every width takes the same tiles, with the matrix cores on or off
        let plain = [(2u32, "kp3"), (3, "kp1"), (4, "kp1"), (5, "kp2"), (32, "kp2")];
        for matrix_on in [true, false] {
            for bits in registry::WIDTHS {
                let env = env_on("gfx1151", true, true, matrix_on);
                shape.bits = bits;
                // one row: the 1-row tile is ahead on 2-bit and 3-bit codes,
                // the 2-row tile from 4-bit up (measured on gfx1151)
                shape.m = 1;
                let want = if bits <= 3 { "kp0" } else { "kp3" };
                assert!(
                    r.select(env, Format::Mlx, Op::Project, Path::Prefill, shape)
                        .unwrap()
                        .id
                        .ends_with(want),
                    "bits={bits} matrix_on={matrix_on}"
                );
                for (m, want) in plain {
                    shape.m = m;
                    assert!(
                        r.select(env, Format::Mlx, Op::Project, Path::Prefill, shape)
                            .unwrap()
                            .id
                            .ends_with(want),
                        "bits={bits} m={m} matrix_on={matrix_on}"
                    );
                }
            }
        }
        // with the dot2 GEMM tiles switched off the reference tile still runs
        shape.bits = 4;
        shape.m = 2;
        assert!(
            r.select(
                env_on("gfx1151", true, false, false),
                Format::Mlx,
                Op::Project,
                Path::Prefill,
                shape
            )
            .unwrap()
            .id
            .ends_with("block")
        );
        // the other GPUs' tables keep the 1-row tile at 1 and 2 rows, whatever the width
        for gfx in ["gfx1030", "gfx1100", "gfx1201"] {
            for bits in registry::WIDTHS {
                for m in [1u32, 2] {
                    shape = Shape {
                        m,
                        n: 4096,
                        k: 4096,
                        bits,
                        group: 64,
                        fp16: Caps::of(gfx).unwrap().act != Act::Bf16,
                        ..Shape::default()
                    };
                    assert!(
                        kernels_on(gfx)
                            .select(
                                env_on(gfx, true, true, false),
                                Format::Mlx,
                                Op::Project,
                                Path::Prefill,
                                shape
                            )
                            .unwrap()
                            .id
                            .ends_with("kp0"),
                        "gfx={gfx} bits={bits} m={m}"
                    );
                }
            }
        }
    }

    /// Mirrors `mlx_entries.zig:511  test "a routed prompt past its pairs per item leaves the K-parallel tiles for the 128-row tile"`.
    #[test]
    fn a_routed_prompt_past_its_pairs_per_item_leaves_the_k_parallel_tiles_for_the_128_row_tile() {
        let mut bounded: Vec<tuning::Row> = tuning::GFX1201.rows.to_vec();
        for r in &mut bounded {
            if r.id == "mlx.routed.prefill.kp3" || r.id == "mlx.routed.prefill.kp1" {
                r.pairs_per_item = 3.0;
            }
        }
        let table = tuning::Table {
            gfx: "gfx1201",
            rows: &bounded,
        };
        let r = Registry::init(&table, all());
        let unbounded = kernels_on("gfx1100");
        let env = env_on("gfx1201", true, true, false);
        let mut shape = Shape {
            m: 8,
            n: 1024,
            k: 2048,
            bits: 4,
            group: 64,
            fp16: false,
            items: 300,
            ..Shape::default()
        };
        for (pairs, want) in [
            (0u32, "kp3"),
            (900, "kp3"),
            (901, "gemm"),
            (2400, "gemm"),
        ] {
            shape.plan_pairs = pairs;
            assert!(
                r.select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with(want),
                "pairs={pairs}"
            );
            // a table without the field bounds no pairs, up to 8 an item
            assert!(
                unbounded
                    .select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with("kp3"),
                "unbounded pairs={pairs}"
            );
        }
        // a fractional bound: 3.5 pairs an item takes 1,050 pairs over 300
        // items and refuses 1,051
        let mut half: Vec<tuning::Row> = bounded.clone();
        for r in &mut half {
            if r.pairs_per_item != 0.0 {
                r.pairs_per_item = 3.5;
            }
        }
        let half_table = tuning::Table {
            gfx: "gfx1201",
            rows: &half,
        };
        let h = Registry::init(&half_table, all());
        shape.plan_pairs = 1050;
        assert!(
            h.select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("kp3")
        );
        shape.plan_pairs = 1051;
        assert!(
            h.select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("gemm")
        );
    }

    /// Mirrors `mlx_entries.zig:544  test "gfx1151 takes the 64-row routed tile while its experts average 64 rows or fewer each, the skewed 128-row tile past them"`.
    #[test]
    fn gfx1151_takes_the_64_row_routed_tile_while_its_experts_average_64_rows_or_fewer_each_the_skewed_128_row_tile_past_them()
     {
        let r = kernels_on("gfx1151");
        let env = env_on("gfx1151", true, true, true);
        // each model's served gate and up, the way moe.expertRows builds the
        // plan's average rows an expert
        let models = [
            (512usize, 10usize, 11usize, 1280u32, 2560u32, 32u16, 128u32, "item64"), // Flash Next
            (512, 10, 11, 1280, 2560, 32, 1024, "item64"),
            (512, 10, 11, 1280, 2560, 32, 2048, "item64"),
            (512, 10, 11, 1280, 2560, 32, 4096, "skew"),
            (512, 10, 11, 1280, 2560, 32, 6554, "skew"),
            (256, 8, 9, 1024, 2048, 64, 2048, "item64"), // Qwen3.6-35B-A3B
            (256, 8, 9, 1024, 2048, 64, 2056, "skew"),
            (128, 6, 6, 1856, 2688, 64, 1024, "item64"), // Nemotron 3.5 Lightning 30B-A3B
            (128, 6, 6, 1856, 2688, 64, 2048, "skew"),
        ];
        for (experts, top_k, slots, n, k, group, rows, tile) in models {
            let expert_rows = moe::expert_rows(rows as usize, top_k, experts);
            let pairs = rows * slots as u32;
            let items = pairs.min(experts as u32) + pairs / 8;
            let arg = Arg {
                scale: affine::GroupTable { p: 0, kind: 1 },
                bias: affine::GroupTable { p: 0, kind: 1 },
                m: rows.min(128) as i32,
                n: n as i32,
                k: k as i32,
                bits: 4,
                group: group as i32,
                fp16: 0,
                route: affine::Routing {
                    items: 1,
                    members: 1,
                    ..affine::Routing::default()
                },
                ..Arg::default()
            };
            let shape = Kernels::prefill_shape(
                arg,
                items as i32,
                pairs as i32,
                expert_rows as i32,
            );
            assert_eq!(shape.expert_rows, expert_rows);
            let got = r
                .select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                .unwrap();
            assert!(got.id.ends_with(tile), "rows={rows}: {}", got.id);
        }
    }

    /// Mirrors `mlx_entries.zig:585  test "gfx1151 takes the skewed matrix tile for prompts up to skew_k codes deep, the padded one past them"`.
    #[test]
    fn gfx1151_takes_the_skewed_matrix_tile_for_prompts_up_to_skew_k_codes_deep_the_padded_one_past_them() {
        let r = kernels_on("gfx1151");
        let env = env_on("gfx1151", true, true, true);
        // Qwen3.8-27B's gate and up, both sides of skew_k, and the 27B's down
        for (n, k, want) in [
            (17408u32, 5120u32, "skew"),
            (5120, SKEW_K, "skew"),
            (5120, SKEW_K + 64, "matrix"),
            (5120, 17408, "matrix"),
        ] {
            let shape = Shape {
                m: 2048,
                n,
                k,
                bits: 4,
                group: 64,
                fp16: false,
                ..Shape::default()
            };
            assert!(
                r.select(env, Format::Mlx, Op::Project, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with(want),
                "n={n} k={k}"
            );
        }
        // gfx1100's table has no row for it
        let shape = Shape {
            m: 2048,
            n: 17408,
            k: 5120,
            bits: 4,
            group: 64,
            fp16: false,
            ..Shape::default()
        };
        assert!(
            kernels_on("gfx1100")
                .select(
                    env_on("gfx1100", true, true, true),
                    Format::Mlx,
                    Op::Project,
                    Path::Prefill,
                    shape
                )
                .unwrap()
                .id
                .ends_with("matrix")
        );
    }

    /// Mirrors `mlx_entries12_test.zig:21  test "gfx1201 takes the K-parallel tile for short routed prompts, up to its items and pairs per item"`.
    #[test]
    fn gfx1201_takes_the_k_parallel_tile_for_short_routed_prompts_up_to_its_items_and_pairs_per_item() {
        let r = kernels_on("gfx1201");
        let env = env_on("gfx1201", true, true, false);
        let want = [
            (1024u32, 2048u32, 64u16, 401u32, 1152u32, "kp3"), // Qwen3.6, 128 tokens
            (1024, 2048, 64, 545, 1161, "gemm"),               // 129
            (1856, 2688, 64, 224, 768, "kp3"), // Nemotron, 128 tokens
            (1856, 2688, 64, 320, 1116, "kp3"), // 186
            (1856, 2688, 64, 320, 1122, "gemm"), // 187
            (1280, 2560, 32, 507, 451, "kp3"), // Flash Next, 41 rows
            (1280, 2560, 32, 519, 462, "gemm"), // 42
        ];
        for (n, k, group, items, plan_pairs, tile) in want {
            let shape = Shape {
                m: 128,
                n,
                k,
                bits: 4,
                group,
                fp16: false,
                items,
                plan_pairs,
                ..Shape::default()
            };
            assert!(
                r.select(env, Format::Mlx, Op::Routed, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with(tile),
                "n={n} k={k} items={items} pairs={plan_pairs}"
            );
        }
    }

    /// Mirrors `mlx_entries12_test.zig:40  test "gfx1201 takes its matrix tiles for a prompt at every row count, the dot2 tiles where they do not fit"`.
    #[test]
    fn gfx1201_takes_its_matrix_tiles_for_a_prompt_at_every_row_count_the_dot2_tiles_where_they_do_not_fit()
     {
        let r = kernels_on("gfx1201");
        let on = env_on12(true);
        let mut shape = Shape {
            m: 1,
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            fp16: false,
            ..Shape::default()
        };
        for (m, want) in [
            (1u32, "rows16"),
            (32, "rows16"),
            (33, "rows64"),
            (64, "rows64"),
            (65, "matrix12"),
            (2048, "matrix12"),
        ] {
            shape.m = m;
            assert!(
                r.select(on, Format::Mlx, Op::Project, Path::Prefill, shape)
                    .unwrap()
                    .id
                    .ends_with(want),
                "m={m}"
            );
        }
        // Flash Next's gate and up as launched (11 slots a row, 513 experts,
        // m = @min(tile, rows)): 2.0-6.8 pairs an item
        for (rows, want) in [
            (1u32, "rows16"),
            (128, "rows16"),
            (1024, "rows32"),
            (2048, "rows64"),
        ] {
            let pairs = rows * 11;
            let routed = Shape {
                m: rows.min(128),
                n: 1280,
                k: 2560,
                bits: 2,
                group: 32,
                fp16: false,
                items: pairs.min(513) + pairs / 8,
                plan_pairs: pairs,
                ..Shape::default()
            };
            assert!(
                r.select(on, Format::Mlx, Op::Routed, Path::Prefill, routed)
                    .unwrap()
                    .id
                    .ends_with(want),
                "rows={rows}"
            );
        }
        // a router that fills its items to 20 rows each: the 64-row block
        let full = Shape {
            m: 128,
            n: 1280,
            k: 2560,
            bits: 2,
            group: 32,
            fp16: false,
            items: 512,
            plan_pairs: 10240,
            ..Shape::default()
        };
        assert!(
            r.select(on, Format::Mlx, Op::Routed, Path::Prefill, full)
                .unwrap()
                .id
                .ends_with("rows64")
        );
        // Nemotron's bucketed plan (128 experts, 6 a row): its capacity
        // doubles past 1,024 rows, so the expert rows bound
        for (rows, want) in [
            (341u32, "rows16"),
            (342, "rows32"),
            (513, "rows32"),
            (1025, "rows64"),
        ] {
            let size = rows.next_power_of_two();
            let bucketed = Shape {
                m: 128,
                n: 1856,
                k: 2688,
                bits: 4,
                group: 64,
                fp16: false,
                items: 128 + size * 6 / 8,
                plan_pairs: rows * 6,
                expert_rows: (rows * 6).div_ceil(128),
                ..Shape::default()
            };
            assert!(
                r.select(on, Format::Mlx, Op::Routed, Path::Prefill, bucketed)
                    .unwrap()
                    .id
                    .ends_with(want),
                "rows={rows}"
            );
        }
        // words the matrix tiles cannot load wide, or the matrix cores
        // switched off: the dot2 tiles by rows
        shape.m = 2;
        shape.words_aligned = false;
        assert!(
            r.select(on, Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("block")
        );
        shape.words_aligned = true;
        assert!(
            r.select(env_on12(false), Format::Mlx, Op::Project, Path::Prefill, shape)
                .unwrap()
                .id
                .ends_with("kp0")
        );
        // a decode call keeps the dot2 tiles: gfx12's matrix tile has no decode entry
        shape.m = 32;
        assert!(
            r.select(on, Format::Mlx, Op::Project, Path::Decode, shape)
                .unwrap()
                .id
                .ends_with(".decode.gemm")
        );
    }

    /// Mirrors `mlx_entries12_test.zig:77  test "a plain product takes a shorter tier only while its 128-row blocks leave compute units idle"`.
    #[test]
    fn a_plain_product_takes_a_shorter_tier_only_while_its_128_row_blocks_leave_compute_units_idle() {
        // upstream skips unless the compiled kernels' arch is gfx1201; the
        // port passes the measured arch explicitly
        assert_eq!(None, matrix_rows::fill_tier("gfx1201", 256, 4096));
        assert_eq!(Some(0), matrix_rows::fill_tier("gfx1201", 128, 4096));
        assert_eq!(Some(1), matrix_rows::fill_tier("gfx1201", 64, 4096));
        assert_eq!(None, matrix_rows::fill_tier("gfx1201", 2048, 1280));
        assert_eq!(Some(0), matrix_rows::fill_tier("gfx1201", 512, 1280));
        assert_eq!(Some(1), matrix_rows::fill_tier("gfx1201", 256, 1280));
    }

    /// Mirrors `mlx_entries12_test.zig:90  test "gfx1201 keeps a routed prompt in the matrix12 family over its items, pairs and expert rows"`.
    #[test]
    fn gfx1201_keeps_a_routed_prompt_in_the_matrix12_family_over_its_items_pairs_and_expert_rows() {
        let r = kernels_on("gfx1201");
        let on = env_on12(true);
        // Qwen3.6, Nemotron and Flash Next's routed products; past 64 expert
        // rows or 1,024 rows the 128-row tile
        let models = [
            (1024u32, 2048u32, 64u16, 4u8),
            (1856, 2688, 64, 4),
            (1280, 2560, 32, 2),
        ];
        for (n, k, group, bits) in models {
            let base = Shape {
                m: 1,
                n,
                k,
                bits,
                group,
                fp16: false,
                ..Shape::default()
            };
            let mut expert_rows: u32 = 1;
            while expert_rows <= 300 {
                for m in [1u32, 16, 128, 1024, 1025] {
                    for items in [64u32, 400, 513, 2000] {
                        for per_item in [1u32, 3, 6, 7, 40] {
                            let mut shape = base;
                            shape.m = m;
                            shape.items = items;
                            shape.plan_pairs = items * per_item;
                            shape.expert_rows = expert_rows;
                            let e = r
                                .select(on, Format::Mlx, Op::Routed, Path::Prefill, shape)
                                .unwrap();
                            assert_eq!(Family::Matrix12, e.family, "{}", e.id);
                        }
                    }
                }
                expert_rows += 7;
            }
        }
    }

    /// Every gfx12 pick over the served models' products, rows and plans, and
    /// the policy's switches, as one hash.
    ///
    /// Upstream: `mlx_entries12_test.zig:107  fn gfx12Picks`.
    fn gfx12_picks(gfx: &str) -> (u64, u64) {
        let r = kernels_on(gfx);
        let mut h = Wyhash::init(0);
        let mut count: u64 = 0;
        let models = [
            (1024u32, 2048u32, 64u16, 4u8),
            (1856, 2688, 64, 4),
            (1280, 2560, 32, 2),
            (4096, 4096, 64, 4),
            (2048, 512, 32, 8),
            (6144, 2048, 128, 3),
        ];
        let rows = [
            1u32, 2, 3, 4, 8, 9, 15, 16, 17, 32, 33, 64, 65, 128, 129, 512, 1024, 2048,
        ];
        for bits_env in 0..8u32 {
            let env = env_on(
                gfx,
                bits_env & 1 != 0,
                bits_env & 2 != 0,
                bits_env & 4 != 0,
            );
            for op in [Op::Project, Op::Group, Op::Routed, Op::RoutedAct] {
                for path in [Path::Decode, Path::Prefill] {
                    for (n, k, group, bits) in models {
                        for m in rows {
                            for aligned in [true, false] {
                                let base = Shape {
                                    m,
                                    n,
                                    k,
                                    bits,
                                    group,
                                    fp16: false,
                                    words_aligned: aligned,
                                    ..Shape::default()
                                };
                                let plain = matches!(op, Op::Project | Op::Group);
                                let item_counts: &[u32] = if plain {
                                    &[0]
                                } else {
                                    &[8, 64, 300, 401, 507, 513, 545, 2000]
                                };
                                let per_items: &[u32] = if plain {
                                    &[0]
                                } else {
                                    &[1, 2, 3, 4, 6, 7, 12]
                                };
                                let experts: &[u32] = if plain {
                                    &[0]
                                } else {
                                    &[1, 5, 16, 17, 27, 28, 64, 300]
                                };
                                for &items in item_counts {
                                    for &per_item in per_items {
                                        for &expert_rows in experts {
                                            let mut s = base;
                                            s.items = items;
                                            s.plan_pairs = items * per_item;
                                            s.expert_rows = expert_rows;
                                            let id = r
                                                .select(env, Format::Mlx, op, path, s)
                                                .map_or("-", |e| e.id);
                                            h.update(id.as_bytes());
                                            h.update(b"\n");
                                            count += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (h.final_(), count)
    }

    /// Mirrors `mlx_entries12_test.zig:148  test "without TF_HIP_GFX12_WMMA, gfx1200 and gfx1201 pick exactly main's tiles"`.
    #[test]
    fn without_tf_hip_gfx12_wmma_gfx1200_and_gfx1201_pick_exactly_main_s_tiles() {
        // main's picks (281d81b8b) over the same sweep, in the same order
        for gfx in ["gfx1200", "gfx1201"] {
            assert_eq!((0xbd85_57c4_188b_8b63u64, 3_103_488u64), gfx12_picks(gfx));
        }
    }

    /// Mirrors `mlx_entries12_test.zig:153  test "with TF_HIP_GFX12_WMMA=1 a lane round and a prompt each keep one family on gfx1201"`.
    #[test]
    fn with_tf_hip_gfx12_wmma_1_a_lane_round_and_a_prompt_each_keep_one_family_on_gfx1201() {
        let r = kernels_on("gfx1201");
        for matrix_on in [true, false] {
            r.verify(env_on12(matrix_on), Format::Mlx).unwrap();
        }
    }

    /// Port-added: the entry table holds every upstream entry once, in its
    /// concatenation order, and all ids name their op/path.
    #[test]
    fn port_added_entry_table_is_complete_and_unique() {
        let entries = all();
        assert_eq!(42, entries.len());
        for (i, a) in entries.iter().enumerate() {
            for b in &entries[i + 1..] {
                assert_ne!(a.id, b.id);
            }
        }
        assert_eq!("mlx.project.decode.split", entries[0].id);
        assert_eq!("mlx.project.prefill.rows16", entries[41].id);
        // every launch is the host stub: no device call runs in the host tests
        assert!(std::ptr::eq(entries[0].launch as *const (), launch_stub as *const ()));
        assert_eq!(matrix_item::FEW_ROWS, 8);
    }
}
