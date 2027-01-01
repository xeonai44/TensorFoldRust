//! Decode admission bounds every scratch dimension before emitting a view or launch.
//!
//! Port of `zig/src/families/deepseek_v41/block_admission.zig` (55 lines).
//! Upstream has no test file of its own: the module is exercised through
//! `world3_test.zig`, `world4_test.zig`, `issue1205_test.zig`,
//! `prefill_heads_test.zig` and `block.emit`. The Rust port keeps the four
//! gates ([`serving`], [`native_prefill`], [`options`], [`tensor`],
//! [`view`]) and adds direct walks for every bound and refusal.
//!
//! Adaptations:
//! - `nativePrefill` reads `@import("block_prefill.zig").bmq` (the constant
//!   `TF_DSV41_PREFILL_ATTN_BMQ = 32`). `block_prefill` is not ported yet, so
//!   the same value is pinned here as [`PREFILL_BMQ`].
//! - Upstream `options` takes `anytype` and reflects `rank` with
//!   `@hasField`; the Rust port defines the host view [`Options`] carrying the
//!   exact fields read by the gate (`world`, `rank`, `expert_rows`,
//!   `dspark_rows`, `branch_rows`, `prefill_rows`, `image_rows`,
//!   `expert_topp`). The emitter-only fields of `block.Options` are not
//!   read here. [`Options::from_block`] copies the three fields the partial
//!   Rust `block::Options` carries.
//! - `expert_topp` accepts Zig's optional float as `Option<f64>` (upstream
//!   `block.Options` declares `?f64`).

use crate::block;
use crate::config::Config;
use crate::partition;

/// `block_prefill.zig:33  pub const bmq`: the prefill attention head tile
/// (`TF_DSV41_PREFILL_ATTN_BMQ`).
pub const PREFILL_BMQ: u32 = 32;

/// Why an admission failed (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadWorld,
    UnsupportedPrefillHeads,
    InvalidBlock,
}

impl Error {
    /// The upstream error's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadWorld => "BadWorld",
            Error::UnsupportedPrefillHeads => "UnsupportedPrefillHeads",
            Error::InvalidBlock => "InvalidBlock",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The block options the admission reads (`block.zig:38  pub const Options`,
/// restricted to the fields `block_admission.options` touches). Defaults
/// mirror upstream `block.Options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// TP world and local rank; expert and vocabulary slices keep whole
    /// 128-column blocks.
    pub world: u32,
    pub rank: u32,
    /// rows the routed experts' scratch holds: the backbone's and a DSpark
    /// block's.
    pub expert_rows: i64,
    pub dspark_rows: i64,
    /// TF_DSV41_BRANCHES: the attention sublayer's indexer / compressor
    /// chains tagged for the side stream.
    pub branch_rows: i64,
    /// rows a prefill segment holds at most (forward.pchunk).
    pub prefill_rows: i64,
    /// TF_DSV41_BIAS_VL: the segment's image rows; `-1` is the buffer plan's
    /// placeholder.
    pub image_rows: i64,
    /// TF_DSV41_EXPERT_TOPP (lossy); `None`: no pruning.
    pub expert_topp: Option<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            world: 2,
            rank: 0,
            expert_rows: 1024,
            dspark_rows: 64,
            branch_rows: 64,
            prefill_rows: 2048,
            image_rows: 0,
            expert_topp: None,
        }
    }
}

impl Options {
    /// Adapts the Rust `block::Options` to the host view. [`block::Options`]
    /// now carries every field this admission reads (`block.zig:38`), so the
    /// conversion is a straight copy; earlier partial ports defaulted the
    /// scratch fields and silently lost `expert_rows`/`dspark_rows`/etc.
    #[must_use]
    pub fn from_block(o: block::Options) -> Options {
        Options {
            world: o.world,
            rank: o.rank,
            expert_rows: o.expert_rows,
            dspark_rows: o.dspark_rows,
            branch_rows: o.branch_rows,
            prefill_rows: o.prefill_rows,
            image_rows: o.image_rows,
            expert_topp: o.expert_topp,
        }
    }
}

impl From<block::Options> for Options {
    fn from(o: block::Options) -> Options {
        Options::from_block(o)
    }
}

/// Serving needs the even split: three ranks plan and write rank files, but
/// have no exchanges yet (`block_admission.zig:6  pub fn serving`).
///
/// # Errors
/// [`Error::BadWorld`] when `world` is zero or does not divide both `heads`
/// and `o_groups`.
pub fn serving(c: &Config, world: u32) -> Result<(), Error> {
    if world == 0 || c.heads % world != 0 || c.o_groups % world != 0 {
        return Err(Error::BadWorld);
    }
    Ok(())
}

/// Native prefill shards heads evenly unless the rank keeps the 16-head
/// single-device path or a whole 32-head tile
/// (`block_admission.zig:11  pub fn nativePrefill`).
///
/// # Errors
/// [`Error::BadWorld`] when `world` is zero or does not divide `heads`;
/// [`Error::UnsupportedPrefillHeads`] when the per-rank heads are neither
/// 16 nor a multiple of [`PREFILL_BMQ`].
pub fn native_prefill(c: &Config, world: u32) -> Result<(), Error> {
    if world == 0 || c.heads % world != 0 {
        return Err(Error::BadWorld);
    }
    let per_rank = c.heads / world;
    if per_rank != 16 && per_rank % PREFILL_BMQ != 0 {
        return Err(Error::UnsupportedPrefillHeads);
    }
    Ok(())
}

/// Bounds every scratch dimension the block options ask for
/// (`block_admission.zig:17  pub fn options`).
///
/// # Errors
/// [`Error::InvalidBlock`] for an impossible rank/world split, a negative
/// row count (`image_rows` allows `-1`), a layer past `allLayers`, a rank
/// too small for the window, a capacity product that overflows `i64`, or an
/// `expert_topp` that is not finite in `(0, 1]`.
pub fn options(c: &Config, o: &Options, layers: &[u32], n: i64) -> Result<(), Error> {
    let part = partition::share(c.expert_width, o.rank as usize, o.world as usize)
        .map_err(|_| Error::InvalidBlock)?;
    if o.expert_rows < 0
        || o.dspark_rows < 0
        || o.branch_rows < 0
        || o.prefill_rows < 0
        || o.image_rows < -1
    {
        return Err(Error::InvalidBlock);
    }
    for &l in layers {
        if l >= c.all_layers() {
            return Err(Error::InvalidBlock);
        }
        let rows = if c.is_backbone(l) {
            o.expert_rows
        } else {
            o.dspark_rows
        };
        if rows < n {
            return Err(Error::InvalidBlock);
        }
    }
    for (rows, topk) in [(o.expert_rows, c.topk), (o.dspark_rows, c.dspark_topk)] {
        let slots = rows
            .checked_mul(i64::from(topk) + 1)
            .ok_or(Error::InvalidBlock)?;
        let width = (8 * i64::from(part.len)).max(i64::from(c.hidden));
        let items = slots.checked_mul(width).ok_or(Error::InvalidBlock)?;
        items.checked_mul(4).ok_or(Error::InvalidBlock)?;
    }
    if let Some(p) = o.expert_topp {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(Error::InvalidBlock);
        }
    }
    Ok(())
}

/// Bounds a contiguous tensor's element count times its element bytes
/// (`block_admission.zig:37  pub fn tensor`).
///
/// # Errors
/// [`Error::InvalidBlock`] for a negative dimension or a product that
/// overflows `i64` (elements) or `u64` (bytes).
pub fn tensor(shape: &[i64], bytes: u64) -> Result<(), Error> {
    let mut elements: i64 = 1;
    for &n in shape.iter().rev() {
        if n < 0 {
            return Err(Error::InvalidBlock);
        }
        elements = elements.checked_mul(n).ok_or(Error::InvalidBlock)?;
    }
    (elements as u64)
        .checked_mul(bytes)
        .ok_or(Error::InvalidBlock)?;
    Ok(())
}

/// Bounds a strided view's shape, strides, offset and byte size
/// (`block_admission.zig:50  pub fn view`).
///
/// # Errors
/// [`Error::InvalidBlock`] for mismatched shape/stride lengths, a negative
/// offset, dimension or stride, or an extent that overflows `u64`. A zero
/// dimension admits the view without checking the reach.
pub fn view(shape: &[i64], stride: &[i64], offset: i64, bytes: u64) -> Result<(), Error> {
    if shape.len() != stride.len() || offset < 0 {
        return Err(Error::InvalidBlock);
    }
    for (&n, &s) in shape.iter().zip(stride) {
        if n < 0 || s < 0 {
            return Err(Error::InvalidBlock);
        }
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let mut last: u64 = 0;
    for (&n, &s) in shape.iter().zip(stride) {
        if n < 0 || s < 0 {
            return Err(Error::InvalidBlock);
        }
        let reach = (n as u64 - 1)
            .checked_mul(s as u64)
            .ok_or(Error::InvalidBlock)?;
        last = last.checked_add(reach).ok_or(Error::InvalidBlock)?;
    }
    let count = last.checked_add(1).ok_or(Error::InvalidBlock)?;
    let size = count.checked_mul(bytes).ok_or(Error::InvalidBlock)?;
    (offset as u64)
        .checked_add(size)
        .ok_or(Error::InvalidBlock)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_config() -> Config {
        Config::default()
    }

    // Mirrors the serving assertions in `world3_test.zig:219-221`.
    #[test]
    fn serving_admits_even_worlds_and_refuses_zero_or_uneven_ones() {
        let c = default_config();
        for world in [1, 2, 4] {
            assert_eq!(serving(&c, world), Ok(()));
        }
        assert_eq!(serving(&c, 0), Err(Error::BadWorld));
        assert_eq!(serving(&c, 3), Err(Error::BadWorld));
        // heads or o_groups not divisible by the world
        let mut heads = c.clone();
        heads.heads = 6;
        assert_eq!(serving(&heads, 4), Err(Error::BadWorld));
        let mut groups = c.clone();
        groups.o_groups = 2;
        assert_eq!(serving(&groups, 4), Err(Error::BadWorld));
    }

    // Mirrors `world3_test.zig:221`, `world4_test.zig:98-101` and
    // `prefill_heads_test.zig:28`.
    #[test]
    fn native_prefill_admits_sixteen_heads_or_whole_tiles_and_refuses_the_rest() {
        let c = default_config();
        for world in [1, 2, 4] {
            assert_eq!(native_prefill(&c, world), Ok(()));
        }
        // world 3 does not divide the 64 heads
        assert_eq!(native_prefill(&c, 3), Err(Error::BadWorld));
        assert_eq!(native_prefill(&c, 0), Err(Error::BadWorld));
        // world 8 gives 8 heads per rank: neither 16 nor a multiple of 32
        assert_eq!(native_prefill(&c, 8), Err(Error::UnsupportedPrefillHeads));
        // 16 per rank is admitted even though it is not a whole 32 tile
        let mut sixteen = c.clone();
        sixteen.heads = 64;
        assert_eq!(native_prefill(&sixteen, 4), Ok(()));
        let mut half = c.clone();
        half.heads = 128;
        assert_eq!(native_prefill(&half, 8), Ok(()));
        // 16 heads on four ranks is 4 per rank: refused
        let mut small = Config::tiny();
        small.heads = 64;
        assert_eq!(native_prefill(&small, 4), Ok(()));
        let mut tiny = Config::tiny();
        tiny.heads = 16;
        assert_eq!(
            native_prefill(&tiny, 4),
            Err(Error::UnsupportedPrefillHeads)
        );
        let mut three = c.clone();
        three.heads = 96;
        assert_eq!(native_prefill(&three, 3), Ok(()));
        // 32 per rank passes the tile check at world 3 only if 32 % 32 == 0
        let mut ninety_six = c.clone();
        ninety_six.heads = 48;
        assert_eq!(native_prefill(&ninety_six, 3), Ok(()));
    }

    // Mirrors the `issue1202` options walk (`issue1205_test.zig:32-45`) and
    // the world-4 rank walks (`world4_test.zig:7-8`, `:42`).
    #[test]
    fn options_admit_the_release_dimensions_and_rank_shares() {
        let c = default_config();
        assert_eq!(options(&c, &Options::default(), &[0], 1), Ok(()));
        for rank in 0..4u32 {
            let o = Options {
                world: 4,
                rank,
                ..Options::default()
            };
            assert_eq!(options(&c, &o, &[0], 1), Ok(()));
        }
        let issue1202 = Options {
            world: 4,
            rank: 0,
            expert_rows: 1024,
            dspark_rows: 64,
            branch_rows: 0,
            prefill_rows: 0,
            image_rows: 0,
            expert_topp: None,
        };
        assert_eq!(options(&c, &issue1202, &[0], 1), Ok(()));
        // adapter from the partial block::Options
        let from_block = Options::from_block(block::Options {
            world: 4,
            rank: 1,
            image_rows: -1,
            ..block::Options::default()
        });
        assert_eq!(from_block.world, 4);
        assert_eq!(from_block.rank, 1);
        assert_eq!(from_block.image_rows, -1);
        assert_eq!(from_block.expert_rows, 1024);
        assert_eq!(options(&c, &from_block, &[0], 1), Ok(()));
    }

    #[test]
    fn options_refuse_invalid_rank_world_width_and_row_counts() {
        let c = default_config();
        let base = Options::default();
        // world zero, rank past world, width smaller than world blocks
        for (world, rank) in [(0, 0), (2, 2)] {
            let o = Options {
                world,
                rank,
                ..base
            };
            assert_eq!(options(&c, &o, &[0], 1), Err(Error::InvalidBlock));
        }
        // 2305 is not a whole 128-block width
        let mut odd = c.clone();
        odd.expert_width = 2305;
        assert_eq!(options(&odd, &base, &[0], 1), Err(Error::InvalidBlock));
        // 128 splits into one block: two ranks are refused
        let mut small = c.clone();
        small.expert_width = 128;
        let two = Options { world: 2, ..base };
        assert_eq!(options(&small, &two, &[0], 1), Err(Error::InvalidBlock));
        // 256 splits into two blocks: four ranks are refused
        let mut two_blocks = c.clone();
        two_blocks.expert_width = 256;
        let four = Options { world: 4, ..base };
        assert_eq!(
            options(&two_blocks, &four, &[0], 1),
            Err(Error::InvalidBlock)
        );
        // each row bound
        for mutate in [
            (|o: &mut Options| o.expert_rows = -1) as fn(&mut Options),
            |o: &mut Options| o.dspark_rows = -1,
            |o: &mut Options| o.branch_rows = -1,
            |o: &mut Options| o.prefill_rows = -1,
            |o: &mut Options| o.image_rows = -2,
        ] {
            let mut o = base;
            mutate(&mut o);
            assert_eq!(options(&c, &o, &[0], 1), Err(Error::InvalidBlock));
        }
        // image_rows = -1 is the buffer plan's placeholder and is admitted
        let image = Options {
            image_rows: -1,
            ..base
        };
        assert_eq!(options(&c, &image, &[0], 1), Ok(()));
    }

    #[test]
    fn options_refuse_out_of_range_layers_and_small_rows() {
        let c = default_config();
        let base = Options::default();
        // all_layers == layers + mtp_layers == 43
        assert_eq!(options(&c, &base, &[42], 1), Ok(()));
        assert_eq!(options(&c, &base, &[43], 1), Err(Error::InvalidBlock));
        assert_eq!(options(&c, &base, &[u32::MAX], 1), Err(Error::InvalidBlock));
        // backbone layer 0 needs expert_rows >= n; layer 40 is a DSpark block
        assert_eq!(options(&c, &base, &[0], 1024), Ok(()));
        assert_eq!(options(&c, &base, &[0], 1025), Err(Error::InvalidBlock));
        assert!(!c.is_backbone(40));
        assert_eq!(options(&c, &base, &[40], 64), Ok(()));
        assert_eq!(options(&c, &base, &[40], 65), Err(Error::InvalidBlock));
        // a larger DSpark share admits a deeper draft window
        let deep = Options {
            dspark_rows: 128,
            ..base
        };
        assert_eq!(options(&c, &deep, &[40], 128), Ok(()));
    }

    #[test]
    fn options_refuse_capacity_overflow_and_bad_expert_topp() {
        let c = default_config();
        let base = Options::default();
        // expert_rows * (topk + 1) overflows i64
        let huge = Options {
            expert_rows: i64::MAX,
            ..base
        };
        assert_eq!(options(&c, &huge, &[0], 1), Err(Error::InvalidBlock));
        // same through dspark_rows
        let huge_dspark = Options {
            dspark_rows: i64::MAX,
            ..base
        };
        assert_eq!(
            options(&c, &huge_dspark, &[40], 1),
            Err(Error::InvalidBlock)
        );
        // slots * width overflows i64: 1024 rows * 7 * 5120 * 8 fits, so
        // raise the hidden width and rows until the checked product trips.
        let mut wide = c.clone();
        wide.hidden = 1_000_000_000;
        let rows = Options {
            expert_rows: i64::MAX / 7,
            ..base
        };
        assert_eq!(options(&wide, &rows, &[0], 1), Err(Error::InvalidBlock));
        // items * 4 overflows: slots * width just under i64::MAX / 4.
        // width is max(8 * part.len = 1024, hidden = 1) = 1024; with
        // topk + 1 = 7 slots per row, i64::MAX / 7168 rows sits just under
        // the limit and the final * 4 trips.
        let mut narrow = c.clone();
        narrow.hidden = 1;
        narrow.expert_width = 128;
        let per_row = (i64::from(narrow.topk) + 1) * 8 * 128;
        let o = Options {
            world: 1,
            expert_rows: i64::MAX / per_row,
            dspark_rows: 1,
            ..base
        };
        assert_eq!(options(&narrow, &o, &[0], 1), Err(Error::InvalidBlock));
        // expert_topp must be finite and in (0, 1]
        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.5,
            1.0001,
        ] {
            let o = Options {
                expert_topp: Some(bad),
                ..base
            };
            assert_eq!(options(&c, &o, &[0], 1), Err(Error::InvalidBlock), "{bad}");
        }
        for good in [f64::MIN_POSITIVE, 0.5, 1.0] {
            let o = Options {
                expert_topp: Some(good),
                ..base
            };
            assert_eq!(options(&c, &o, &[0], 1), Ok(()), "{good}");
        }
    }

    #[test]
    fn tensor_bounds_negative_and_overflowing_shapes() {
        assert_eq!(tensor(&[], 2), Ok(()));
        assert_eq!(tensor(&[0], 4), Ok(()));
        assert_eq!(tensor(&[2, 3, 4], 2), Ok(()));
        assert_eq!(tensor(&[-1], 4), Err(Error::InvalidBlock));
        assert_eq!(tensor(&[2, -1, 4], 4), Err(Error::InvalidBlock));
        assert_eq!(tensor(&[i64::MAX, 2], 1), Err(Error::InvalidBlock));
        // element count fits i64 but bytes overflow u64
        assert_eq!(tensor(&[i64::MAX], u64::MAX), Err(Error::InvalidBlock));
        // element count overflows i64
        assert_eq!(tensor(&[1 << 32, 1 << 32, 2], 1), Err(Error::InvalidBlock));
    }

    #[test]
    fn view_bounds_shape_stride_offset_and_extent() {
        assert_eq!(view(&[2, 4], &[4, 1], 0, 2), Ok(()));
        assert_eq!(view(&[2, 4], &[4, 1], 6, 2), Ok(()));
        // an empty dimension stops before checking reach or offset extent
        assert_eq!(
            view(&[0, 4], &[i64::MAX, i64::MAX], i64::MAX, u64::MAX),
            Ok(())
        );
        // length mismatch and negative offset
        assert_eq!(view(&[2], &[1, 1], 0, 2), Err(Error::InvalidBlock));
        assert_eq!(view(&[2], &[1], -1, 2), Err(Error::InvalidBlock));
        // negative dimension or stride
        assert_eq!(view(&[-1, 4], &[4, 1], 0, 2), Err(Error::InvalidBlock));
        assert_eq!(view(&[2, 4], &[-4, 1], 0, 2), Err(Error::InvalidBlock));
        // reach overflow and extent overflow
        assert_eq!(
            view(&[i64::MAX, 2], &[i64::MAX, 1], 0, 2),
            Err(Error::InvalidBlock)
        );
        // extent overflow: count * bytes fits but offset + size passes u64::MAX
        assert_eq!(
            view(&[1 << 61, 2], &[2, 1], i64::MAX, 3),
            Err(Error::InvalidBlock)
        );
        // count * bytes overflow
        assert_eq!(
            view(&[1 << 32, 1 << 32], &[1 << 32, 1], 0, u64::MAX),
            Err(Error::InvalidBlock)
        );
    }
}
