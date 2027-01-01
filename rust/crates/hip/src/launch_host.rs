//! HIP launcher host predicates and pre-launch guards.
//!
//! Port of the host-only pieces of `zig/src/hip/launches/{conv,draft,dense,
//! plan,tfq6,exl3,dsv41,nvfp4}.zig`: shape/geometry selection, refusal
//! predicates, flags and pre-launch validation. The loaded launchers,
//! kernel module handles and stream launches stay with the unported HIP
//! runtime.

/// Upstream: `conv.zig:104  pub fn promptPrepFits`.
pub mod conv {
    /// `tf_gdn_prompt_prep`'s shapes: a conv of 1 to 8 taps, key widths in
    /// whole 128-wide heads, and at least one row.
    ///
    /// Upstream: `conv.zig:104  pub fn promptPrepFits`.
    pub fn prompt_prep_fits(kernel: i32, kwidth: i32, len: i32) -> bool {
        (1..=8).contains(&kernel) && kwidth % 128 == 0 && len >= 1
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Mirrors `conv.zig:125` "the prompt prep refuses a conv width
        /// outside 1-8, a key width off 128 and zero rows".
        #[test]
        fn the_prompt_prep_refuses_a_conv_width_outside_1_to_8_a_key_width_off_128_and_zero_rows() {
            for taps in [1, 4, 8] {
                assert!(prompt_prep_fits(taps, 2048, 2048));
            }
            assert!(prompt_prep_fits(4, 128, 1));
            for taps in [0, 9] {
                assert!(!prompt_prep_fits(taps, 2048, 16));
            }
            for kw in [64, 2000, 2048 + 64] {
                assert!(!prompt_prep_fits(4, kw, 16));
            }
            assert!(!prompt_prep_fits(4, 2048, 0));
        }
    }
}

/// Upstream: `draft.zig:16`–`:21` constants and `:87`, `:108`, `:131` fits.
pub mod draft {
    /// Upstream: `draft.zig:16  pub const head`.
    pub const HEAD: usize = 128;
    /// Upstream: `draft.zig:17  pub const chunk`.
    pub const CHUNK: usize = 256;
    /// Upstream: `draft.zig:18  pub const chunks`.
    pub const CHUNKS: usize = 9;
    /// Upstream: `draft.zig:20  pub const most_rows`.
    pub const MOST_ROWS: usize = 64;
    /// Upstream: `draft.zig:21  pub const mask_rows`.
    pub const MASK_ROWS: usize = 32;

    /// `ringPut`'s shapes: no more rows than ring slots, a nonzero width,
    /// and a first position within i64.
    ///
    /// Upstream: `draft.zig:87  pub fn ringPutFits`.
    pub fn ring_put_fits(rows: usize, width: usize, pos0: u64, ring_rows: usize) -> bool {
        ring_rows >= rows && width != 0 && pos0 <= i64::MAX as u64
    }

    /// `dynConv`'s shapes: a width in whole groups, branch 0 or 1, and
    /// blocks of at least one row.
    ///
    /// Upstream: `draft.zig:108  pub fn dynConvFits`.
    pub fn dyn_conv_fits(d: usize, group: usize, branch: usize, block_rows: usize) -> bool {
        group != 0 && d % group == 0 && branch <= 1 && block_rows != 0
    }

    /// `maskRows`' shapes: blocks of at least two rows, and a nonzero width.
    ///
    /// Upstream: `draft.zig:131  pub fn maskRowsFits`.
    pub fn mask_rows_fits(d: usize, block_rows: usize) -> bool {
        block_rows >= 2 && d != 0
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Mirrors `draft.zig:196` "the ring put refuses more rows than ring
        /// slots, a zero width and a first position past i64".
        #[test]
        fn the_ring_put_refuses_more_rows_than_ring_slots_a_zero_width_and_a_first_position_past_i64()
         {
            let top = i64::MAX as u64;
            assert!(ring_put_fits(16, 1024, 0, 2048));
            assert!(ring_put_fits(2048, 1024, top, 2048));
            assert!(ring_put_fits(1, 1, 0, 1));
            assert!(!ring_put_fits(2049, 1024, 0, 2048));
            assert!(!ring_put_fits(2, 1, 0, 1));
            assert!(!ring_put_fits(16, 0, 0, 2048));
            assert!(!ring_put_fits(16, 1024, top + 1, 2048));
        }

        /// Mirrors `draft.zig:207` "the dyn conv refuses a width off its
        /// group, a zero group, a branch past 1 and zero block rows".
        #[test]
        fn the_dyn_conv_refuses_a_width_off_its_group_a_zero_group_a_branch_past_1_and_zero_block_rows()
         {
            for branch in [0usize, 1] {
                assert!(dyn_conv_fits(512, 16, branch, 8));
            }
            assert!(dyn_conv_fits(512, 512, 0, 1));
            for d in [511usize, 513, 512 + 8] {
                assert!(!dyn_conv_fits(d, 16, 0, 8));
            }
            assert!(!dyn_conv_fits(512, 0, 0, 8));
            for branch in [2usize, 3] {
                assert!(!dyn_conv_fits(512, 16, branch, 8));
            }
            assert!(!dyn_conv_fits(512, 16, 0, 0));
        }

        /// Mirrors `draft.zig:216` "the mask rows refuse a block under 2 rows
        /// and a zero width".
        #[test]
        fn the_mask_rows_refuse_a_block_under_2_rows_and_a_zero_width() {
            for block in [2usize, 8, MASK_ROWS] {
                assert!(mask_rows_fits(256, block));
            }
            assert!(mask_rows_fits(1, 2));
            for block in [0usize, 1] {
                assert!(!mask_rows_fits(256, block));
            }
            assert!(!mask_rows_fits(0, 8));
        }
    }
}

/// Upstream: `dense.zig` host tiles, shapes, geometry choices and refusals.
pub mod dense {
    use crate::launches::affine::Matrix;

    /// Upstream: `dense.zig:15  pub const group`.
    pub const GROUP: i32 = 128;
    /// Upstream: `dense.zig:33  pub const small_rows`.
    pub const SMALL_ROWS: i32 = 64;
    /// Upstream: `dense.zig:34  pub const cached_rows`.
    pub const CACHED_ROWS: i32 = 96;
    /// Upstream: `dense.zig:35  pub const narrow_rows`.
    pub const NARROW_ROWS: i32 = 256;
    /// Upstream: `dense.zig:36  pub const narrow_cols`.
    pub const NARROW_COLS: i32 = 1152;
    /// Upstream: `dense.zig:38  pub const cache_bytes`.
    pub const CACHE_BYTES: i64 = 64 << 20;
    /// Upstream: `dense.zig:41  pub const decode_max_cols`.
    pub const DECODE_MAX_COLS: i32 = (u32::MAX / 32) as i32;

    /// The tiles: dot2 on every BF16 build, gfx12's WMMA on gfx12 only.
    ///
    /// Upstream: `dense.zig:17  pub const Tile`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Tile {
        Dot2,
        Wmma12,
    }

    /// The launched kernels: dot2 (block and 1/4-row wave32 decode), and the
    /// WMMA tile's two block geometries.
    ///
    /// Upstream: `dense.zig:20  pub const Shape`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Shape {
        Dot2,
        Dot2Dec1,
        Dot2Dec4,
        W12Small,
        W12Big,
    }

    impl Shape {
        /// Upstream: `dense.zig:27  pub fn isDot2`.
        pub fn is_dot2(self) -> bool {
            matches!(self, Shape::Dot2 | Shape::Dot2Dec1 | Shape::Dot2Dec4)
        }
    }

    /// The packed gate/up product's geometry: a 2-wave pair block for few
    /// rows, the big block past.
    ///
    /// Upstream: `dense.zig:71  pub const PairShape`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PairShape {
        Pair,
        Big,
    }

    /// One kernel geometry: rows, cols and threads per block.
    ///
    /// Upstream: `dense.zig:59  const Geometry`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Geometry {
        pub rows: i32,
        pub cols: i32,
        pub threads: u32,
    }

    /// The kernel `tile` runs an `m` x `n` x `k` product on: wave32 decode
    /// for 1..4 dot2 rows, small WMMA for few rows.
    ///
    /// Upstream: `dense.zig:44  pub fn shapeOf`.
    pub fn shape_of(tile: Tile, m: i32, n: i32, kk: i32) -> Shape {
        if tile == Tile::Dot2 {
            if n <= DECODE_MAX_COLS {
                if m == 1 {
                    return Shape::Dot2Dec1;
                }
                if (2..=4).contains(&m) {
                    return Shape::Dot2Dec4;
                }
            }
            return Shape::Dot2;
        }
        if m <= SMALL_ROWS {
            return Shape::W12Small;
        }
        if n <= NARROW_COLS {
            return if m <= NARROW_ROWS {
                Shape::W12Small
            } else {
                Shape::W12Big
            };
        }
        let weights = i64::from(n) * i64::from(kk) * 2;
        if weights <= CACHE_BYTES && m <= CACHED_ROWS {
            Shape::W12Small
        } else {
            Shape::W12Big
        }
    }

    /// Each kernel's rows, cols and threads per block (`gemm.hpp`,
    /// `dense_tiles.hpp`, `wmma12_gemm.hpp`).
    ///
    /// Upstream: `dense.zig:60  fn geometry`.
    pub fn geometry(shape: Shape) -> Geometry {
        match shape {
            Shape::Dot2 => Geometry {
                rows: 128,
                cols: 128,
                threads: 256,
            },
            Shape::Dot2Dec1 => Geometry {
                rows: 1,
                cols: 1,
                threads: 32,
            },
            Shape::Dot2Dec4 => Geometry {
                rows: 4,
                cols: 1,
                threads: 32,
            },
            Shape::W12Small => Geometry {
                rows: 16,
                cols: 64,
                threads: 128,
            },
            Shape::W12Big => Geometry {
                rows: 128,
                cols: 128,
                threads: 256,
            },
        }
    }

    /// The pair block takes the rows the small block would.
    ///
    /// Upstream: `dense.zig:74  pub fn pairShapeOf`.
    pub fn pair_shape_of(m: i32) -> PairShape {
        if m <= SMALL_ROWS {
            PairShape::Pair
        } else {
            PairShape::Big
        }
    }

    /// The pair geometry (`pair_geometry`).
    ///
    /// Upstream: `dense.zig:78  fn pairGeometry`.
    pub fn pair_geometry(shape: PairShape) -> Geometry {
        match shape {
            PairShape::Pair => Geometry {
                rows: 16,
                cols: 64,
                threads: 64,
            },
            PairShape::Big => Geometry {
                rows: 128,
                cols: 128,
                threads: 256,
            },
        }
    }

    /// The host view of upstream's loaded `Kernels` table: the build
    /// capabilities needed by the pure serving/refusal walks.
    ///
    /// Upstream: `dense.zig:98  pub const Kernels`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Kernels {
        /// The build's activations are BF16 (the tile's dot2); on an FP16
        /// build the symbols only trap.
        pub bf16: bool,
        /// The chip has gfx12's WMMA; elsewhere the WMMA symbol only traps.
        pub wmma12: bool,
    }

    impl Kernels {
        /// Only matrix=on serves gfx12's WMMA tile (its fp32 sums are less
        /// exact); every other choice keeps dot2's bits.
        ///
        /// Upstream: `dense.zig:119  pub fn serving`.
        pub fn serving(bf16: bool, wmma12: bool, matrix: Matrix) -> Tile {
            if bf16 && wmma12 && matrix == Matrix::On {
                Tile::Wmma12
            } else {
                Tile::Dot2
            }
        }

        /// The product's refusal, or `None`: a BF16 build (gfx12 for WMMA),
        /// K in whole groups, 16-byte rows and bases.
        ///
        /// Upstream: `dense.zig:124  pub fn refusal`.
        pub fn refusal(
            &self,
            tile: Tile,
            x: u64,
            w: u64,
            m: i32,
            n: i32,
            kk: i32,
        ) -> Option<&'static str> {
            if !self.bf16 {
                return Some("the BF16 dense GEMM needs a BF16 build");
            }
            if tile == Tile::Wmma12 && !self.wmma12 {
                return Some("the WMMA dense tile needs gfx12");
            }
            if m <= 0 || n <= 0 || kk <= 0 {
                return Some("empty product");
            }
            if kk % GROUP != 0 {
                return Some("K is not a multiple of 128");
            }
            if x % 16 != 0 || w % 16 != 0 {
                return Some("x or the weights are not 16-byte aligned");
            }
            None
        }

        /// The packed product's refusal, or `None`: `refusal`'s on the WMMA
        /// tile, whole gate/up groups of 32 columns, an act.
        ///
        /// Upstream: `dense.zig:144  pub fn siluRefusal`.
        pub fn silu_refusal(
            &self,
            x: u64,
            w: u64,
            act: u64,
            m: i32,
            n: i32,
            kk: i32,
        ) -> Option<&'static str> {
            if let Some(why) = self.refusal(Tile::Wmma12, x, w, m, n, kk) {
                return Some(why);
            }
            if n % 32 != 0 {
                return Some("n is not whole gate/up groups of 32 columns");
            }
            if act == 0 {
                return Some("no act");
            }
            None
        }

        /// The dot2 tile's longest rounding chain of an output: a group's 64
        /// dot2s (two roundings each), one add a group.
        ///
        /// Upstream: `dense.zig:209  pub fn chain`.
        pub fn chain(k: usize) -> usize {
            2 * (GROUP as usize / 2) + k / GROUP as usize + 2
        }

        /// The WMMA tile's depth: k exact products summed through at most
        /// k - 1 fp32 roundings, in any order.
        ///
        /// Upstream: `dense.zig:214  pub fn depthWmma12`.
        pub fn depth_wmma12(k: usize) -> usize {
            k
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::launches::affine::Matrix::{Auto, Off, On};

        /// Mirrors `dense.zig:223` "the dense GEMM refuses what its tile does
        /// not take".
        #[test]
        fn the_dense_gemm_refuses_what_its_tile_does_not_take() {
            let k = Kernels {
                bf16: true,
                wmma12: true,
            };
            for t in [Tile::Dot2, Tile::Wmma12] {
                assert!(k.refusal(t, 0, 0, 3, 5, 256).is_none());
                assert!(k.refusal(t, 0, 0, 3, 5, 200).is_some());
                assert!(k.refusal(t, 8, 0, 3, 5, 256).is_some());
                assert!(k.refusal(t, 0, 8, 3, 5, 256).is_some());
                assert!(k.refusal(t, 0, 0, 0, 5, 256).is_some());
            }
            let half = Kernels {
                bf16: false,
                wmma12: false,
            };
            assert!(half.refusal(Tile::Dot2, 0, 0, 3, 5, 256).is_some());
            let gfx11 = Kernels {
                bf16: true,
                wmma12: false,
            };
            assert!(gfx11.refusal(Tile::Dot2, 0, 0, 3, 5, 256).is_none());
            assert!(gfx11.refusal(Tile::Wmma12, 0, 0, 3, 5, 256).is_some());
        }

        /// Mirrors `dense.zig:239` "the packed silu product takes the pair
        /// block for few rows and refuses a width of broken gate/up pairs".
        #[test]
        fn the_packed_silu_product_takes_the_pair_block_for_few_rows_and_refuses_a_broken_pair_width()
         {
            assert_eq!(pair_shape_of(1), PairShape::Pair);
            assert_eq!(pair_shape_of(SMALL_ROWS), PairShape::Pair);
            assert_eq!(pair_shape_of(SMALL_ROWS + 1), PairShape::Big);
            let k = Kernels {
                bf16: true,
                wmma12: true,
            };
            assert!(k.silu_refusal(16, 16, 16, 1, 32, 128).is_none());
            assert!(k.silu_refusal(16, 16, 16, 300, 24576, 4096).is_none());
            for n in [16, 48, 24560] {
                assert!(k.silu_refusal(16, 16, 16, 1, n, 128).is_some());
            }
            assert!(k.silu_refusal(16, 16, 0, 1, 32, 128).is_some());
            assert!(k.silu_refusal(16, 16, 16, 1, 32, 100).is_some());
        }

        /// Mirrors `dense.zig:251` "WMMA products take their geometry by
        /// size; dot2 picks wave32 decode for 1..4 rows".
        #[test]
        fn wmma_products_take_their_geometry_by_size_and_dot2_picks_wave32_decode_for_1_to_4_rows()
        {
            let small = Shape::W12Small;
            let big = Shape::W12Big;
            assert_eq!(shape_of(Tile::Dot2, 1, 4096, 4096), Shape::Dot2Dec1);
            assert_eq!(shape_of(Tile::Dot2, 2, 4096, 4096), Shape::Dot2Dec4);
            assert_eq!(shape_of(Tile::Dot2, 4, 4096, 4096), Shape::Dot2Dec4);
            assert_eq!(
                shape_of(Tile::Dot2, 1, DECODE_MAX_COLS, 128),
                Shape::Dot2Dec1
            );
            assert_eq!(
                shape_of(Tile::Dot2, 4, DECODE_MAX_COLS, 128),
                Shape::Dot2Dec4
            );
            assert_eq!(
                shape_of(Tile::Dot2, 1, DECODE_MAX_COLS + 1, 128),
                Shape::Dot2
            );
            assert_eq!(
                shape_of(Tile::Dot2, 4, DECODE_MAX_COLS + 1, 128),
                Shape::Dot2
            );
            assert_eq!(shape_of(Tile::Dot2, 5, 4096, 4096), Shape::Dot2);
            assert_eq!(shape_of(Tile::Dot2, 0, 4096, 4096), Shape::Dot2);
            // any product up to small_rows: gate/up's 96 MiB of weights too
            assert_eq!(shape_of(Tile::Wmma12, 1, 12288, 4096), small);
            assert_eq!(shape_of(Tile::Wmma12, SMALL_ROWS, 12288, 4096), small);
            assert_eq!(shape_of(Tile::Wmma12, SMALL_ROWS + 1, 12288, 4096), big);
            assert_eq!(shape_of(Tile::Wmma12, SMALL_ROWS + 1, 4096, 12288), big);
            // weights the cache holds (q/o: 32 MiB) up to cached_rows
            assert_eq!(shape_of(Tile::Wmma12, CACHED_ROWS, 4096, 4096), small);
            assert_eq!(shape_of(Tile::Wmma12, CACHED_ROWS + 1, 4096, 4096), big);
            // narrow outputs (k/v) up to narrow_rows
            assert_eq!(shape_of(Tile::Wmma12, NARROW_ROWS, 1024, 4096), small);
            assert_eq!(shape_of(Tile::Wmma12, NARROW_ROWS + 1, 1024, 4096), big);
            assert_eq!(
                shape_of(Tile::Wmma12, NARROW_ROWS, NARROW_COLS, 4096),
                small
            );
            assert_eq!(shape_of(Tile::Wmma12, CACHED_ROWS + 1, 2048, 4096), big);
            assert_eq!(
                shape_of(Tile::Wmma12, CACHED_ROWS, NARROW_COLS + 1, 4096),
                small
            );
            // a negative k picks a block without trapping; gemmWith refuses the product
            assert_eq!(shape_of(Tile::Wmma12, SMALL_ROWS + 1, 4096, -128), small);
        }

        /// Mirrors `dense.zig:281` "gfx12 serves the WMMA tile only under
        /// matrix=on; other chips keep dot2".
        #[test]
        fn gfx12_serves_the_wmma_tile_only_under_matrix_on_other_chips_keep_dot2() {
            assert_eq!(Kernels::serving(true, true, Auto), Tile::Dot2);
            assert_eq!(Kernels::serving(true, true, On), Tile::Wmma12);
            assert_eq!(Kernels::serving(true, true, Off), Tile::Dot2);
            assert_eq!(Kernels::serving(true, false, Auto), Tile::Dot2);
            assert_eq!(Kernels::serving(false, false, On), Tile::Dot2);
        }
    }
}

/// Upstream: `plan.zig` host round/group planning helpers.
pub mod plan {
    /// Upstream: `plan.zig:98  const score_span`.
    pub const SCORE_SPAN: usize = 16384;
    /// Rows of one slot a `tf_plan_rows_score256_*` block scores from one
    /// read of their keys (`plan_rows.hip`'s `kRows`).
    ///
    /// Upstream: `plan.zig:102  pub const score_rows`.
    pub const SCORE_ROWS: usize = 2;
    /// Blocks under which the values' walk splits a KV head's query heads
    /// over more blocks.
    ///
    /// Upstream: `plan.zig:256  const apply_blocks`.
    pub const APPLY_BLOCKS: usize = 128;
    /// Rows of one slot a `tf_plan_rows_apply_*` block weighs from one read
    /// of their values (`plan_rows.hip`'s `kApplyRows`).
    ///
    /// Upstream: `plan.zig:258  pub const apply_rows`.
    pub const APPLY_ROWS: usize = 4;
    /// Query heads a `tf_plan_rows_apply_*` block takes at most
    /// (`plan_rows.hip`'s `kApplyHeads`): the weights its LDS holds.
    ///
    /// Upstream: `plan.zig:260  const apply_heads`.
    pub const APPLY_HEADS: usize = 8;

    /// Which blocks score a walk's rows: a block a row, or a slot's rows in
    /// chunks of `SCORE_ROWS` a block.
    ///
    /// Upstream: `plan.zig:105  pub const Rows`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Rows {
        One,
        Shared,
    }

    /// The score and values blocks of a walk's launch: one-row launches keep
    /// a block a row, wider ones share loads.
    ///
    /// Upstream: `plan.zig:153  fn roundRows`.
    pub fn round_rows(rows: usize) -> Rows {
        if rows > 1 { Rows::Shared } else { Rows::One }
    }

    /// Query heads a score block takes, of one KV head (at most `plan.hip`'s
    /// `kMaxGroup`): the cache is read once for them.
    ///
    /// Upstream: `plan.zig:158  fn scoreGroup`.
    pub fn score_group(heads: usize, kv_heads: usize) -> usize {
        // Upstream `@divExact` traps when the heads are not a whole multiple
        // of the KV heads; the launcher validates that before calling.
        debug_assert_eq!(heads % kv_heads, 0);
        let mut group = heads / kv_heads;
        while group > 16 {
            let f = smallest_factor(group);
            debug_assert_eq!(group % f, 0);
            group /= f;
        }
        group
    }

    /// Rows a score block works: a chunk of its slot's when `rows` shares
    /// them at d = 256 on long spans with q fp32.
    ///
    /// Upstream: `plan.zig:165  fn blockRows`.
    pub fn block_rows(rows: Rows, d: usize, span: usize, act: bool) -> usize {
        if rows == Rows::Shared && d == 256 && span >= SCORE_SPAN && !act {
            SCORE_ROWS
        } else {
            1
        }
    }

    /// Rows an apply block weighs: a chunk of its slot's where the score's
    /// blocks share theirs and its heads fit the LDS.
    ///
    /// Upstream: `plan.zig:303  fn applyRows`.
    pub fn apply_rows(rows: Rows, d: usize, span: usize, act: bool, group: usize) -> usize {
        if block_rows(rows, d, span, act) > 1 && group <= APPLY_HEADS {
            APPLY_ROWS
        } else {
            1
        }
    }

    /// Query heads an apply block takes: fewer while the grid is small (a
    /// head's sums do not depend on its block).
    ///
    /// Upstream: `plan.zig:308  fn applyGroup`.
    pub fn apply_group(group: usize, tiles: usize, heads: usize, rows: usize) -> usize {
        let mut g = group;
        while g > 1 {
            debug_assert_eq!(heads % g, 0);
            if tiles * (heads / g) * rows >= APPLY_BLOCKS {
                break;
            }
            let f = smallest_factor(g);
            debug_assert_eq!(g % f, 0);
            g /= f;
        }
        g
    }

    /// Upstream: `plan.zig:314  fn smallestFactor`.
    pub fn smallest_factor(n: usize) -> usize {
        let mut f = 2usize;
        while n % f != 0 {
            f += 1;
        }
        f
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn cdiv(n: usize, by: usize) -> usize {
            n.div_ceil(by)
        }

        /// Mirrors `plan.zig:410` "a slot's rows share the score's key loads
        /// only past one row, at d 256 on long spans with q fp32".
        #[test]
        fn a_slots_rows_share_the_scores_key_loads_only_past_one_row_at_d_256_on_long_spans_with_q_fp32()
         {
            assert_eq!(round_rows(1), Rows::One);
            assert_eq!(round_rows(2), Rows::Shared);
            assert_eq!(
                block_rows(round_rows(4), 256, SCORE_SPAN, false),
                SCORE_ROWS
            );
            assert_eq!(block_rows(round_rows(1), 256, 1 << 18, false), 1);
            assert_eq!(block_rows(Rows::Shared, 256, SCORE_SPAN - 1, false), 1);
            assert_eq!(block_rows(Rows::Shared, 128, 1 << 18, false), 1);
            assert_eq!(block_rows(Rows::Shared, 256, 1 << 18, true), 1);
            assert_eq!(score_group(16, 2), 8);
            assert_eq!(score_group(64, 2), 16);
        }

        /// Mirrors `plan.zig:423` "a slot's rows share the values' loads in
        /// chunks of four where the score's do, with at most 8 heads a
        /// block".
        #[test]
        fn a_slots_rows_share_the_values_loads_in_chunks_of_four_at_most_8_heads_a_block() {
            assert_eq!(
                apply_rows(round_rows(4), 256, SCORE_SPAN, false, APPLY_HEADS),
                APPLY_ROWS
            );
            assert_eq!(apply_rows(round_rows(1), 256, 1 << 18, false, 8), 1);
            assert_eq!(apply_rows(Rows::Shared, 256, SCORE_SPAN - 1, false, 8), 1);
            assert_eq!(apply_rows(Rows::Shared, 128, 1 << 18, false, 8), 1);
            assert_eq!(apply_rows(Rows::Shared, 256, 1 << 18, true, 8), 1);
            assert_eq!(apply_rows(Rows::Shared, 256, 1 << 18, false, 16), 1);
            // the served groups: Qwen3.6-35B-A3B's 16 heads over 2 KV heads,
            // Qwen3.8-27B's 24 over 4
            assert_eq!(
                apply_group(score_group(16, 2), cdiv(SCORE_SPAN, 128), 16, 2),
                8
            );
            assert_eq!(
                apply_group(score_group(24, 4), cdiv(SCORE_SPAN, 128), 24, 2),
                6
            );
        }

        /// Mirrors `plan.zig:436` "a small walk splits the heads of a KV head,
        /// a wide one keeps them together".
        #[test]
        fn a_small_walk_splits_the_heads_of_a_kv_head_a_wide_one_keeps_them_together() {
            assert_eq!(apply_group(16, 1, 32, 1), 1);
            assert_eq!(apply_group(16, 2, 32, 8), 4);
            assert_eq!(apply_group(16, 256, 32, 1), 16);
            assert_eq!(apply_group(6, 16, 24, 1), 3);
        }
    }
}

/// Upstream: `tfq6.zig` host geometry, flags, uniform-A8 validation and
/// A16/A8 dispatch selection.
pub mod tfq6 {
    use tensorfold_core::tfq6_format::{MoeActMode, Tfp6TensorMeta};

    /// Threads per block for all TFQ6 MoE launches (8 wave32s, 128 output
    /// rows per block).
    ///
    /// Upstream: `tfq6.zig:19  pub const block`.
    pub const BLOCK: u32 = 256;
    /// Upstream: `tfq6.zig:20  pub const tile_rows`.
    pub const TILE_ROWS: u32 = 128;

    /// The TFQ6 MoE refusal names.
    ///
    /// Upstream: `tfq6.zig:62  uniformMoe` error set and `:113`, `:198`
    /// `error.Invalid`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Tfq6Error {
        InvalidTfq6Shard,
        Tfq6MixedA8Group,
        Invalid,
    }

    impl Tfq6Error {
        pub fn name(self) -> &'static str {
            match self {
                Tfq6Error::InvalidTfq6Shard => "InvalidTfq6Shard",
                Tfq6Error::Tfq6MixedA8Group => "Tfq6MixedA8Group",
                Tfq6Error::Invalid => "Invalid",
            }
        }
    }

    impl std::fmt::Display for Tfq6Error {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.name())
        }
    }

    impl std::error::Error for Tfq6Error {}

    /// Input/output element types encoded into the kernel's flags argument
    /// (0 = BF16, 1 = FP32).
    ///
    /// Upstream: `tfq6.zig:52  pub const Flags`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Flags {
        pub in_f32: bool,
        pub out_f32: bool,
    }

    impl Flags {
        /// Upstream: `tfq6.zig:56  pub fn bits`.
        pub fn bits(self) -> u32 {
            u32::from(self.in_f32) | (u32::from(self.out_f32) << 1)
        }
    }

    /// Per-group activation mode for one TFQ6 MoE layer (routed + optional
    /// shared expert).
    ///
    /// Upstream: `tfq6.zig:39  pub const Layer`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Layer {
        pub words: u64,
        pub scales: u64,
        pub su_sv: u64,
        pub metas: u64,
        pub dims: u32,
        pub inter: u32,
        pub experts: u32,
        /// Mirrors CUDA `MoeLayer.prefers_a8`: false keeps BF16/FP32 inputs
        /// (A16); true quantizes activations to INT8 (A8).
        pub prefers_a8: bool,
    }

    /// The four production kernel handles (upstream `Function` values; the
    /// host port keeps them as opaque generic ids).
    ///
    /// Upstream: `tfq6.zig:22  pub const Fns`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Fns<T> {
        pub moe_gu_a16: T,
        pub moe_down_a16: T,
        pub moe_gu_a8: T,
        pub moe_down_a8: T,
    }

    /// Validates that every tensor in a TFQ6 MoE group agrees on `hasA8()`
    /// (matching CUDA `tfq6_flags.uniformMoe`).
    ///
    /// Upstream: `tfq6.zig:62  pub fn uniformMoe`.
    pub fn uniform_moe(metas: &[Tfp6TensorMeta]) -> Result<bool, Tfq6Error> {
        let Some(first) = metas.first() else {
            return Err(Tfq6Error::InvalidTfq6Shard);
        };
        let a8 = first.has_a8();
        for m in &metas[1..] {
            if m.has_a8() != a8 {
                return Err(Tfq6Error::Tfq6MixedA8Group);
            }
        }
        Ok(a8)
    }

    /// Validates 128-aligned dims/inter, non-empty expert table and launch
    /// grid bounds.
    ///
    /// Upstream: `tfq6.zig:72  pub fn fits`.
    pub fn fits(dims: u32, inter: u32, experts: u32, item_count: usize, x_div: u32) -> bool {
        if dims == 0 || (dims & 127) != 0 || inter == 0 || (inter & 127) != 0 {
            return false;
        }
        if experts == 0 || x_div == 0 || item_count == 0 || item_count > (u32::MAX / 3) as usize {
            return false;
        }
        true
    }

    /// Selects the gate+up production kernel matching the group's
    /// `prefers_a8` checkpoint property.
    ///
    /// Upstream: `tfq6.zig:79  pub fn selectGu`.
    pub fn select_gu<T: Copy>(fns: &Fns<T>, layer: &Layer) -> T {
        if layer.prefers_a8 {
            fns.moe_gu_a8
        } else {
            fns.moe_gu_a16
        }
    }

    /// Selects the down-projection production kernel matching the group's
    /// `prefers_a8` checkpoint property.
    ///
    /// Upstream: `tfq6.zig:84  pub fn selectDown`.
    pub fn select_down<T: Copy>(fns: &Fns<T>, layer: &Layer) -> T {
        if layer.prefers_a8 {
            fns.moe_down_a8
        } else {
            fns.moe_down_a16
        }
    }

    /// `moeGuWith`'s pre-launch validation (everything before the launch
    /// arguments are packed): geometry, activation mode, nonzero pointers,
    /// alignment and flags.
    ///
    /// Upstream: `tfq6.zig:110  pub fn moeGuWith`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_gu(
        layer: &Layer,
        x: u64,
        items: u64,
        members: u64,
        act_out: u64,
        item_count: usize,
        x_div: u32,
        x_stride: u32,
        act_mode: MoeActMode,
        param0: f32,
        param1: f32,
        flags: Flags,
    ) -> Result<(), Tfq6Error> {
        if !fits(layer.dims, layer.inter, layer.experts, item_count, x_div) || x_stride < layer.dims
        {
            return Err(Tfq6Error::Invalid);
        }
        if act_mode == MoeActMode::Relu2
            || (act_mode == MoeActMode::SwigluSoftcap
                && (param0.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
                    || param1.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)))
        {
            return Err(Tfq6Error::Invalid);
        }
        if x == 0
            || items == 0
            || members == 0
            || act_out == 0
            || layer.words == 0
            || layer.scales == 0
            || layer.metas == 0
        {
            return Err(Tfq6Error::Invalid);
        }
        if (flags.in_f32 && ((x & 15) != 0 || (x_stride & 3) != 0))
            || (flags.out_f32 && (act_out & 15) != 0)
        {
            return Err(Tfq6Error::Invalid);
        }
        Ok(())
    }

    /// `moeDownWith`'s pre-launch validation.
    ///
    /// Upstream: `tfq6.zig:175  pub fn moeDownWith`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_down(
        layer: &Layer,
        act_in: u64,
        items: u64,
        members: u64,
        y_out: u64,
        item_count: usize,
        flags: Flags,
    ) -> Result<(), Tfq6Error> {
        if !fits(layer.dims, layer.inter, layer.experts, item_count, 1) {
            return Err(Tfq6Error::Invalid);
        }
        if act_in == 0
            || items == 0
            || members == 0
            || y_out == 0
            || layer.words == 0
            || layer.scales == 0
            || layer.metas == 0
        {
            return Err(Tfq6Error::Invalid);
        }
        if (flags.in_f32 && (act_in & 15) != 0) || (flags.out_f32 && (y_out & 15) != 0) {
            return Err(Tfq6Error::Invalid);
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use tensorfold_core::tfq6_format::{ExpertMeta, FLAG_A8_HADAMARD};

        /// Mirrors `tfq6.zig:214` "tfq6 launches: geometry bounds, flags,
        /// uniformMoe validation and A16/A8 dispatch". The counting-stream
        /// launch calls are omitted (device launch); their pre-launch
        /// validation is exercised through `check_gu`/`check_down`.
        #[test]
        fn tfq6_launches_geometry_bounds_flags_uniform_moe_validation_and_a16_a8_dispatch() {
            assert_eq!(std::mem::size_of::<ExpertMeta>(), 80);
            assert_eq!(std::mem::align_of::<ExpertMeta>(), 8);
            assert!(fits(2048, 512, 257, 9, 9));
            assert!(fits(128, 128, 1, 1, 1));
            assert!(!fits(0, 512, 257, 9, 9));
            assert!(!fits(2000, 512, 257, 9, 9));
            assert!(!fits(2048, 500, 257, 9, 9));
            assert!(!fits(2048, 512, 0, 9, 9));
            assert!(!fits(2048, 512, 257, 0, 9));
            assert!(!fits(2048, 512, 257, (u32::MAX / 3) as usize + 1, 9));
            assert!(!fits(2048, 512, 257, 9, 0));
            assert_eq!(Flags::default().bits(), 0);
            assert_eq!(
                Flags {
                    in_f32: true,
                    ..Flags::default()
                }
                .bits(),
                1
            );
            assert_eq!(
                Flags {
                    out_f32: true,
                    ..Flags::default()
                }
                .bits(),
                2
            );
            assert_eq!(
                Flags {
                    in_f32: true,
                    out_f32: true,
                }
                .bits(),
                3
            );

            let m_a16 = Tfp6TensorMeta::default();
            let m_a8 = Tfp6TensorMeta {
                flags: FLAG_A8_HADAMARD,
                ..Tfp6TensorMeta::default()
            };
            assert_eq!(uniform_moe(&[]), Err(Tfq6Error::InvalidTfq6Shard));
            assert_eq!(uniform_moe(&[m_a16, m_a16]), Ok(false));
            assert_eq!(uniform_moe(&[m_a8, m_a8]), Ok(true));
            assert_eq!(
                uniform_moe(&[m_a16, m_a8]),
                Err(Tfq6Error::Tfq6MixedA8Group)
            );

            let fns: Fns<u64> = Fns {
                moe_gu_a16: 16,
                moe_down_a16: 32,
                moe_gu_a8: 64,
                moe_down_a8: 96,
            };
            let layer_a16 = Layer {
                words: 64,
                scales: 64,
                su_sv: 64,
                metas: 64,
                dims: 128,
                inter: 128,
                experts: 2,
                prefers_a8: false,
            };
            let layer_a8 = Layer {
                prefers_a8: true,
                ..layer_a16
            };
            assert_eq!(select_gu(&fns, &layer_a16), 16);
            assert_eq!(select_down(&fns, &layer_a16), 32);
            assert_eq!(select_gu(&fns, &layer_a8), 64);
            assert_eq!(select_down(&fns, &layer_a8), 96);

            let both = Flags {
                in_f32: true,
                out_f32: true,
            };
            assert!(
                check_gu(
                    &layer_a16,
                    64,
                    64,
                    64,
                    64,
                    1,
                    1,
                    128,
                    MoeActMode::SwigluPlain,
                    0.0,
                    0.0,
                    both
                )
                .is_ok()
            );
            assert!(
                check_gu(
                    &layer_a8,
                    64,
                    64,
                    64,
                    64,
                    1,
                    1,
                    128,
                    MoeActMode::SwigluPlain,
                    0.0,
                    0.0,
                    both
                )
                .is_ok()
            );
            assert_eq!(
                check_gu(
                    &layer_a16,
                    64,
                    64,
                    64,
                    64,
                    1,
                    1,
                    128,
                    MoeActMode::Relu2,
                    0.0,
                    0.0,
                    Flags::default()
                ),
                Err(Tfq6Error::Invalid)
            );
            assert_eq!(
                check_gu(
                    &layer_a8,
                    64,
                    64,
                    64,
                    64,
                    1,
                    1,
                    128,
                    MoeActMode::SwigluSoftcap,
                    0.0,
                    1.0,
                    Flags::default()
                ),
                Err(Tfq6Error::Invalid)
            );
            assert_eq!(
                check_gu(
                    &layer_a16,
                    68,
                    64,
                    64,
                    64,
                    1,
                    1,
                    128,
                    MoeActMode::SwigluPlain,
                    0.0,
                    0.0,
                    Flags {
                        in_f32: true,
                        out_f32: false,
                    }
                ),
                Err(Tfq6Error::Invalid)
            );
            assert_eq!(
                check_gu(
                    &layer_a16,
                    64,
                    64,
                    64,
                    64,
                    1,
                    1,
                    129,
                    MoeActMode::SwigluPlain,
                    0.0,
                    0.0,
                    Flags {
                        in_f32: true,
                        out_f32: false,
                    }
                ),
                Err(Tfq6Error::Invalid)
            );
            assert_eq!(
                check_gu(
                    &layer_a16,
                    64,
                    64,
                    64,
                    68,
                    1,
                    1,
                    128,
                    MoeActMode::SwigluPlain,
                    0.0,
                    0.0,
                    Flags {
                        in_f32: false,
                        out_f32: true,
                    }
                ),
                Err(Tfq6Error::Invalid)
            );
            assert!(check_down(&layer_a16, 64, 64, 64, 64, 1, both).is_ok());
            assert!(check_down(&layer_a8, 64, 64, 64, 64, 1, both).is_ok());
            assert_eq!(
                check_down(
                    &layer_a16,
                    68,
                    64,
                    64,
                    64,
                    1,
                    Flags {
                        in_f32: true,
                        out_f32: false,
                    }
                ),
                Err(Tfq6Error::Invalid)
            );
            assert_eq!(
                check_down(
                    &layer_a16,
                    64,
                    64,
                    64,
                    68,
                    1,
                    Flags {
                        in_f32: false,
                        out_f32: true,
                    }
                ),
                Err(Tfq6Error::Invalid)
            );
        }
    }
}

/// Upstream: `exl3.zig` host widths, fits, wave counts and LDS sizing.
pub mod exl3 {
    /// The trellis widths with a linear (half-bits a weight, 2 to 8 bits),
    /// and the waves a block splits K over.
    ///
    /// Upstream: `exl3.zig:16  pub const widths`.
    pub const WIDTHS: [u32; 6] = [4, 6, 8, 10, 12, 16];
    /// Upstream: `exl3.zig:17  pub const wave_counts`.
    pub const WAVE_COUNTS: [u32; 2] = [4, 8];

    /// The index of a trellis width in `WIDTHS`, `None` for one without a
    /// linear.
    ///
    /// Upstream: `exl3.zig:33  pub fn widthIndex`.
    pub fn width_index(halves: u32) -> Option<usize> {
        WIDTHS.iter().position(|&w| w == halves)
    }

    /// Whole 128-wide blocks of K and N and at least one row, each within the
    /// kernels' int arguments.
    ///
    /// Upstream: `exl3.zig:38  pub fn fits`.
    pub fn fits(rows: usize, k: usize, n: usize) -> bool {
        let most = i32::MAX as usize;
        if rows == 0 || k == 0 || n == 0 || rows > most || k > most || n > most {
            return false;
        }
        k % 128 == 0 && n % 128 == 0
    }

    /// CUDA's dense plan without a K split: 8 waves from 64 column blocks
    /// when each wave keeps 8 k tiles, else 4.
    ///
    /// Upstream: `exl3.zig:45  pub fn waves`.
    pub fn waves(k: usize, n: usize) -> u32 {
        if n / 128 >= 64 && k / 16 / 8 >= 8 {
            8
        } else {
            4
        }
    }

    /// The linear's LDS for its waves' sums: 128 floats a wave and row, at
    /// most 8 rows.
    ///
    /// Upstream: `exl3.zig:50  pub fn sharedBytes`.
    pub fn shared_bytes(wk: u32, rows: usize) -> u32 {
        wk * rows.min(8) as u32 * 128 * 4
    }

    /// A matrix's trellis words: `halves` a weight, tile (kt, nt) at
    /// `kt * stride_k + nt / 8 * stride_nb + nt % 8` tile words.
    ///
    /// Upstream: `exl3.zig:67  pub const Trellis`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Trellis {
        pub words: u64,
        pub halves: u32,
        pub stride_k: u64,
        pub stride_nb: u64,
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Mirrors `exl3.zig:102` "exl3 launches: shapes in whole blocks,
        /// CUDA's wave counts, and LDS for at most 8 rows".
        #[test]
        fn exl3_launches_shapes_in_whole_blocks_cudas_wave_counts_and_lds_for_at_most_8_rows() {
            assert!(fits(1, 5120, 129280) && fits(128, 512, 128));
            assert!(
                !fits(0, 512, 128)
                    && !fits(1, 640 - 64, 128)
                    && !fits(1, 512, 192)
                    && !fits(1, 0, 128)
            );
            assert!(!fits(i32::MAX as usize + 1, 512, 128));
            assert_eq!(waves(5120, 129280), 8);
            assert_eq!(waves(6144, 25600), 8);
            assert_eq!(waves(512, 128), 4);
            assert_eq!(waves(512, 129280), 4);
            assert_eq!(waves(5120, 63 * 128), 4);
            assert_eq!(waves(1024, 64 * 128), 8);
            assert_eq!(waves(1024 - 128, 64 * 128), 4);
            assert_eq!(shared_bytes(4, 1), 4 * 128 * 4);
            assert_eq!(shared_bytes(8, 64), 8 * 8 * 128 * 4);
            assert_eq!(width_index(16), Some(5));
            assert_eq!(width_index(14), None);
        }
    }
}

/// Upstream: `dsv41.zig` host topk512 launch geometry.
pub mod dsv41 {
    /// The indices a row keeps, and the threads of the block that ranks it.
    ///
    /// Upstream: `dsv41.zig:15  pub const keep`.
    pub const KEEP: usize = 512;
    /// Upstream: `dsv41.zig:16  pub const block`.
    pub const BLOCK: usize = 1024;

    /// At least one row of at least one score, each within an int: rows a
    /// grid's x, a row's indices int32 outputs.
    ///
    /// Upstream: `dsv41.zig:27  pub fn fits`.
    pub fn fits(rows: usize, width: usize) -> bool {
        rows > 0 && width > 0 && rows <= i32::MAX as usize && width <= i32::MAX as usize
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Mirrors `dsv41.zig:43` "dsv41 topk512 launches: a row a block, any
        /// width whose indices an int32 holds".
        #[test]
        fn dsv41_topk512_launches_a_row_a_block_any_width_whose_indices_an_int32_holds() {
            assert!(fits(1, 1) && fits(8192, 1 << 20) && fits(1, i32::MAX as usize));
            assert!(!fits(0, 512) && !fits(1, 0) && !fits(i32::MAX as usize + 1, 512));
            assert!(!fits(1, i32::MAX as usize + 1));
        }
    }
}

/// Upstream: `nvfp4.zig` host layout records, constants and launch dispatch.
pub mod nvfp4 {
    /// `quant/mlx.hpp`'s `GroupTable`: the group scales' address and their
    /// kind (0 f32, 1 bf16, 2 f16).
    ///
    /// Upstream: `nvfp4.zig:18  pub const Table`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Table {
        pub p: u64,
        pub kind: i32,
    }

    /// `quant/plan.hpp`'s `Routing`: this format runs one plain (m, n)
    /// product.
    ///
    /// Upstream: `nvfp4.zig:21  pub const Routing`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Routing {
        pub items: u64,
        pub members: u64,
        pub x_div: i32,
        pub first: i32,
    }

    impl Default for Routing {
        fn default() -> Routing {
            Routing {
                items: 0,
                members: 0,
                x_div: 1,
                first: 0,
            }
        }
    }

    /// `quant/nvfp4.hpp`'s `Nvfp4`: the codes (n, K/8 words), the group table
    /// and the one global scale.
    ///
    /// Upstream: `nvfp4.zig:24  pub const Weight`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Weight {
        pub x: u64,
        pub words: u64,
        pub scale: Table,
        pub out: u64,
        pub m: i32,
        pub n: i32,
        pub k: i32,
        pub group: i32,
        pub global: f32,
    }

    /// Four-bit codes, one scale a 16 inputs.
    ///
    /// Upstream: `nvfp4.zig:37  pub const bits`.
    pub const BITS: i32 = 4;
    /// Upstream: `nvfp4.zig:38  pub const group`.
    pub const GROUP: i32 = 16;
    /// Threads a block: the product's one output element a thread.
    ///
    /// Upstream: `nvfp4.zig:53  const threads`.
    pub const THREADS: i32 = 256;
    /// The widest round the column path serves, matching
    /// `quant/nvfp4_tiles.hpp`'s `tf_nvfp4_col4`.
    ///
    /// Upstream: `nvfp4.zig:56  const narrow`.
    pub const NARROW: i32 = 4;
    /// K chunk for the column path.
    ///
    /// Upstream: `nvfp4.zig:74  const chunk`.
    pub const CHUNK: i32 = 64;

    /// The refusal name (`error.Invalid` in `gemmGo`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Nvfp4Error {
        Invalid,
    }

    /// Which kernel a product launches and its grid/block geometry.
    ///
    /// Upstream: `nvfp4.zig:66  pub fn gemmGo`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Path {
        Col1,
        Col2,
        Col3,
        Col4,
        Gemm,
    }

    /// The host launch plan: kernel choice, grid and block extents.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LaunchPlan {
        pub path: Path,
        pub grid_x: u32,
        pub grid_y: u32,
        pub block_x: u32,
    }

    /// `ceil(n / by)` as a grid extent, as the MLX launches write it.
    ///
    /// Upstream: `nvfp4.zig:13  fn cdiv`.
    fn cdiv(n: i32, by: i32) -> u32 {
        ((i64::from(n) + i64::from(by) - 1) / i64::from(by)) as u32
    }

    /// The product's host validation and kernel/grid choice (`gemmGo` before
    /// the launch).
    ///
    /// Upstream: `nvfp4.zig:66  pub fn gemmGo`.
    pub fn plan(a: &Weight) -> Result<LaunchPlan, Nvfp4Error> {
        if a.m <= 0 || a.n <= 0 || a.k <= 0 || a.group != GROUP {
            return Err(Nvfp4Error::Invalid);
        }
        if a.k % a.group != 0 {
            return Err(Nvfp4Error::Invalid);
        }
        // A decode round takes the column path when K is whole chunks and
        // a.m has a variant; else the tile.
        if a.m <= NARROW && a.k % CHUNK == 0 {
            let path = match a.m {
                1 => Path::Col1,
                2 => Path::Col2,
                3 => Path::Col3,
                _ => Path::Col4,
            };
            return Ok(LaunchPlan {
                path,
                grid_x: cdiv(a.n, THREADS),
                grid_y: 1,
                block_x: THREADS as u32,
            });
        }
        // a 64 x 64 block a launch: one an output tile, so a column's weights
        // load once for the block's rows
        Ok(LaunchPlan {
            path: Path::Gemm,
            grid_x: cdiv(a.n, 64),
            grid_y: cdiv(a.m, 64),
            block_x: THREADS as u32,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Mirrors `nvfp4.zig:98` "the weight's layout is
        /// quant/nvfp4.hpp's".
        #[test]
        fn the_weights_layout_is_quant_nvfp4_hpps() {
            assert_eq!(std::mem::size_of::<Weight>(), 64);
            assert_eq!(std::mem::size_of::<Table>(), 16);
        }

        /// Port-added: the host validation order and column/tile dispatch.
        #[test]
        fn the_nvfp4_plan_validates_and_picks_the_column_or_tile_path() {
            let base = Weight {
                x: 64,
                words: 128,
                scale: Table { p: 256, kind: 0 },
                out: 512,
                m: 1,
                n: 256,
                k: 64,
                group: GROUP,
                global: 1.0,
            };
            let one = plan(&base).expect("col1");
            assert_eq!(one.path, Path::Col1);
            assert_eq!((one.grid_x, one.grid_y, one.block_x), (1, 1, 256));
            let four = plan(&Weight { m: 4, ..base }).expect("col4");
            assert_eq!(four.path, Path::Col4);
            assert_eq!(four.grid_x, 1);
            let five = plan(&Weight { m: 5, ..base }).expect("tile");
            assert_eq!(five.path, Path::Gemm);
            assert_eq!((five.grid_x, five.grid_y), (4, 1));
            let odd_k = plan(&Weight { k: 80, ..base }).expect("tile k not chunk");
            assert_eq!(odd_k.path, Path::Gemm);
            let big_n = plan(&Weight {
                m: 2,
                n: 300,
                ..base
            })
            .expect("col2");
            assert_eq!(big_n.path, Path::Col2);
            assert_eq!(big_n.grid_x, 2);
            for bad in [
                Weight { m: 0, ..base },
                Weight { n: 0, ..base },
                Weight { k: 0, ..base },
                Weight { group: 8, ..base },
                Weight { k: 40, ..base },
            ] {
                assert_eq!(plan(&bad), Err(Nvfp4Error::Invalid));
            }
        }
    }
}
