//! MiniMax-M3.1-Flash's CUDA glue-kernel launch metadata.
//!
//! Port of the host half of `zig/src/families/minimax_m3/cuda_kernels.zig`
//! (293 lines): the ceiling arithmetic, `Rows` and `Prep` layouts, `stacked`
//! offsets, the attention head-ratio gate and the grid/block geometry of every
//! glue launch. `Kernels.load`'s driver module/function resolution and every
//! `cuda.launch.launch` call need a CUDA device and stay gaps.

/// The launch's grid and block extents and shared bytes.
///
/// Upstream: `cuda_kernels.zig:65  fn go` (`cuda.launch.launch`'s `.grid`,
/// `.block`, `.shared`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}

impl Launch {
    fn new(grid: [u32; 3], block: [u32; 3]) -> Launch {
        Launch {
            grid,
            block,
            shared: 0,
        }
    }
}

/// The glue kernels' refusals.
///
/// Upstream: `cuda_kernels.zig:158`/`:166`
/// `error.UnsupportedMiniMaxAttention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelError {
    UnsupportedMiniMaxAttention,
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedMiniMaxAttention")
    }
}

impl std::error::Error for KernelError {}

/// The launch ceiling `ceil(n, d)` as u32. Labelled adaptation: a value past
/// `u32::MAX` saturates instead of trapping; `d == 0` still panics.
///
/// Upstream: `cuda_kernels.zig:13  fn ceil`.
#[must_use]
pub fn ceil(n: usize, d: usize) -> u32 {
    (n.div_ceil(d)).min(u32::MAX as usize) as u32
}

/// One projection's bf16 output rows: the first row and the elements between
/// rows.
///
/// Upstream: `cuda_kernels.zig:105  pub const Rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub x: u64,
    pub stride: i32,
    pub pad: i32,
}

impl Rows {
    /// Upstream: `cuda_kernels.zig:110  pub fn of`.
    #[must_use]
    pub fn of(x: u64, stride: usize) -> Rows {
        Rows {
            x,
            stride: stride as i32,
            pad: 0,
        }
    }
}

/// Heads normed and rotated: q, index q rows; k, v, index k into the caches
/// (`xi`: index q heads, then index k).
///
/// Upstream: `cuda_kernels.zig:116  pub const Prep`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prep {
    pub xq: Rows,
    pub xk: Rows,
    pub xv: Rows,
    pub xi: Rows,
    pub qw: u64,
    pub kw: u64,
    pub iqw: u64,
    pub ikw: u64,
    pub q: u64,
    pub iq: u64,
    pub kc: u64,
    pub vc: u64,
    pub ik: u64,
    pub rows: usize,
    pub pos: usize,
    pub hq: usize,
    pub hk: usize,
    pub hi: usize,
    pub rotary: usize,
    pub eps: f32,
    pub theta: f32,
}

impl Prep {
    /// Head groups a `prep` launch covers: `hq + hk + hi + 1`.
    ///
    /// Upstream: `cuda_kernels.zig:130`.
    #[must_use]
    pub fn units(&self) -> usize {
        self.hq + self.hk + self.hi + 1
    }
}

/// `Prep`'s inputs from one stacked row of `q | k | v` heads (a drafter's
/// projection), `stride` elements apart.
///
/// Upstream: `cuda_kernels.zig:119  pub fn stacked`.
#[must_use]
pub fn stacked(x: u64, stride: usize, hq: usize, hk: usize, d: usize) -> [Rows; 4] {
    [
        Rows::of(x, stride),
        Rows::of(x + (hq * d * 2) as u64, stride),
        Rows::of(x + ((hq + hk) * d * 2) as u64, stride),
        Rows::of(0, 0),
    ]
}

// The launch geometry below mirrors each function's `go(...)` call in
// `cuda_kernels.zig`; the argument packing stays with the device calls.

/// Upstream: `cuda_kernels.zig:70`-`:75` (`embed`).
#[must_use]
pub fn embed_plan(rows: usize, hidden: usize) -> Launch {
    Launch::new([ceil(hidden, 256), rows as u32, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:79`-`:85` (`norm`).
#[must_use]
pub fn norm_plan(rows: usize) -> Launch {
    Launch::new([rows as u32, 1, 1], [1024, 1, 1])
}

/// Upstream: `cuda_kernels.zig:89`-`:101` (`addNorm`).
#[must_use]
pub fn add_norm_plan(rows: usize) -> Launch {
    Launch::new([rows as u32, 1, 1], [1024, 1, 1])
}

/// Upstream: `cuda_kernels.zig:123`-`:131` (`prep`).
#[must_use]
pub fn prep_plan(p: &Prep) -> Launch {
    Launch::new([ceil(p.units(), 8), p.rows as u32, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:135`-`:140` (`indexScores`).
#[must_use]
pub fn index_scores_plan(rows: usize, heads: usize, blocks: usize) -> Launch {
    Launch::new([blocks as u32, ceil(rows * heads, 64), 1], [128, 1, 1])
}

/// Upstream: `cuda_kernels.zig:144`-`:148` (`indexSelect`).
#[must_use]
pub fn index_select_plan(rows: usize, heads: usize) -> Launch {
    Launch::new([heads as u32, rows as u32, 1], [32, 1, 1])
}

/// Prompt attention's launch: refused unless `hq == 16 * hk`.
///
/// Upstream: `cuda_kernels.zig:152`-`:161` (`attnPrompt`).
///
/// # Errors
/// [`KernelError::UnsupportedMiniMaxAttention`] when the head ratio is not
/// 16 query heads a key head.
pub fn attn_prompt_plan(rows: usize, hq: usize, hk: usize) -> Result<Launch, KernelError> {
    if hq != 16 * hk {
        return Err(KernelError::UnsupportedMiniMaxAttention);
    }
    Ok(Launch::new([ceil(rows, 8), hk as u32, 1], [256, 1, 1]))
}

/// A draft block's window attention launch: refused unless `hq == 16 * hk`.
///
/// Upstream: `cuda_kernels.zig:165`-`:173` (`attnWindow`).
///
/// # Errors
/// [`KernelError::UnsupportedMiniMaxAttention`] when the head ratio is not
/// 16 query heads a key head.
pub fn attn_window_plan(rows: usize, hq: usize, hk: usize) -> Result<Launch, KernelError> {
    if hq != 16 * hk {
        return Err(KernelError::UnsupportedMiniMaxAttention);
    }
    Ok(Launch::new([ceil(rows, 8), hk as u32, 1], [256, 1, 1]))
}

/// Upstream: `cuda_kernels.zig:177`-`:181` (`markov`).
#[must_use]
pub fn markov_plan(n: usize) -> Launch {
    Launch::new([ceil(n, 8), 1, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:185`-`:192` (`pickMerge`).
#[must_use]
pub fn pick_merge_plan() -> Launch {
    Launch::new([1, 1, 1], [32, 1, 1])
}

/// Upstream: `cuda_kernels.zig:196`-`:203` (`top1f`).
#[must_use]
pub fn top1f_plan() -> Launch {
    Launch::new([1, 1, 1], [1024, 1, 1])
}

/// Upstream: `cuda_kernels.zig:207`-`:211` (`vitRope`).
#[must_use]
pub fn vit_rope_plan(patches: usize) -> Launch {
    Launch::new([patches as u32, 16, 2], [64, 1, 1])
}

/// Upstream: `cuda_kernels.zig:215`-`:221` (`splice`).
#[must_use]
pub fn splice_plan(n: usize, hidden: usize) -> Launch {
    Launch::new([ceil(hidden, 256), n as u32, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:225`-`:233` (`swigluOai`).
#[must_use]
pub fn swiglu_oai_plan(rows: usize, width: usize) -> Launch {
    Launch::new([ceil(width, 256), rows as u32, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:237`-`:241` (`patchEmbed`).
#[must_use]
pub fn patch_embed_plan(rows: usize, n: usize) -> Launch {
    Launch::new([ceil(n, 64), ceil(rows, 64), 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:245`-`:249` (`router`).
#[must_use]
pub fn router_plan(rows: usize, experts: usize) -> Launch {
    Launch::new([ceil(experts, 8), rows as u32, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:253`-`:257` (`route`).
#[must_use]
pub fn route_plan(rows: usize) -> Launch {
    Launch::new([ceil(rows, 8), 1, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:261`-`:266` (`moePartial`).
#[must_use]
pub fn moe_partial_plan(rows: usize, hidden: usize) -> Launch {
    Launch::new([ceil(hidden, 256), rows as u32, 1], [256, 1, 1])
}

/// Upstream: `cuda_kernels.zig:270`-`:278` (`top1`).
#[must_use]
pub fn top1_plan(rows: usize) -> Launch {
    Launch::new([rows as u32, 1, 1], [1024, 1, 1])
}

/// Upstream: `cuda_kernels.zig:282`-`:287` (`tap`).
#[must_use]
pub fn tap_plan(rows: usize, hidden: usize) -> Launch {
    Launch::new([ceil(hidden, 256), rows as u32, 1], [256, 1, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_kernels.zig:290`: launch geometry ceilings.
    #[test]
    fn launch_geometry_ceilings() {
        assert_eq!(ceil(6144, 256), 24);
        assert_eq!(ceil(1, 16), 1);
    }

    /// Port-added: stacked rows, `Prep` units, attention head-ratio refusals
    /// and the glue launch grids/blocks follow `cuda_kernels.zig:104`-`:288`.
    #[test]
    fn port_added_stacked_rows_prep_and_launch_geometry_follow_upstream() {
        assert_eq!(
            Rows::of(0x100, 640),
            Rows {
                x: 0x100,
                stride: 640,
                pad: 0
            }
        );
        let rows = stacked(0x1000, 640, 8, 2, 128);
        assert_eq!(rows[0], Rows::of(0x1000, 640));
        assert_eq!(rows[1].x, 0x1000 + 8 * 128 * 2);
        assert_eq!(rows[2].x, 0x1000 + (8 + 2) * 128 * 2);
        assert_eq!(rows[3], Rows::of(0, 0));
        let p = Prep {
            xq: rows[0],
            xk: rows[1],
            xv: rows[2],
            xi: rows[3],
            qw: 0,
            kw: 0,
            iqw: 0,
            ikw: 0,
            q: 0,
            iq: 0,
            kc: 0,
            vc: 0,
            ik: 0,
            rows: 5,
            pos: 3,
            hq: 16,
            hk: 2,
            hi: 2,
            rotary: 64,
            eps: 1e-6,
            theta: 1e7,
        };
        assert_eq!(p.units(), 21);
        assert_eq!(prep_plan(&p), Launch::new([3, 5, 1], [256, 1, 1]));
        assert_eq!(
            attn_prompt_plan(9, 16, 1),
            Ok(Launch::new([2, 1, 1], [256, 1, 1]))
        );
        assert_eq!(
            attn_prompt_plan(9, 8, 1),
            Err(KernelError::UnsupportedMiniMaxAttention)
        );
        assert_eq!(
            attn_window_plan(4, 32, 2),
            Ok(Launch::new([1, 2, 1], [256, 1, 1]))
        );
        assert_eq!(
            attn_window_plan(4, 32, 3),
            Err(KernelError::UnsupportedMiniMaxAttention)
        );
        assert_eq!(embed_plan(7, 6144).grid, [24, 7, 1]);
        assert_eq!(embed_plan(7, 6144).block, [256, 1, 1]);
        assert_eq!(norm_plan(3), Launch::new([3, 1, 1], [1024, 1, 1]));
        assert_eq!(add_norm_plan(4), Launch::new([4, 1, 1], [1024, 1, 1]));
        assert_eq!(
            index_scores_plan(3, 4, 65),
            Launch::new([65, 1, 1], [128, 1, 1])
        );
        assert_eq!(index_select_plan(3, 4), Launch::new([4, 3, 1], [32, 1, 1]));
        assert_eq!(markov_plan(17), Launch::new([3, 1, 1], [256, 1, 1]));
        assert_eq!(pick_merge_plan(), Launch::new([1, 1, 1], [32, 1, 1]));
        assert_eq!(top1f_plan(), Launch::new([1, 1, 1], [1024, 1, 1]));
        assert_eq!(vit_rope_plan(48), Launch::new([48, 16, 2], [64, 1, 1]));
        assert_eq!(splice_plan(6, 6144), Launch::new([24, 6, 1], [256, 1, 1]));
        assert_eq!(
            swiglu_oai_plan(4, 3072),
            Launch::new([12, 4, 1], [256, 1, 1])
        );
        assert_eq!(
            patch_embed_plan(65, 1280),
            Launch::new([20, 2, 1], [256, 1, 1])
        );
        assert_eq!(router_plan(4, 128), Launch::new([16, 4, 1], [256, 1, 1]));
        assert_eq!(route_plan(9), Launch::new([2, 1, 1], [256, 1, 1]));
        assert_eq!(
            moe_partial_plan(4, 6144),
            Launch::new([24, 4, 1], [256, 1, 1])
        );
        assert_eq!(top1_plan(5), Launch::new([5, 1, 1], [1024, 1, 1]));
        assert_eq!(tap_plan(4, 6144), Launch::new([24, 4, 1], [256, 1, 1]));
        assert_eq!(Launch::new([1, 2, 3], [4, 5, 6]).shared, 0);
    }
}
