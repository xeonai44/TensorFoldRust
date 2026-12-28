//! Host planning around the DFlash2 drafter: the frame's scalar layout, the
//! ring addresses, an absorb's feature checks, the step cost and 16-bit
//! logit widening.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/draft/frame.zig`
//! (`Layout`, `rings`) and `draft.zig` (`absorbStart`, `stepMs`, `widen`)
//! with their pure host tests. Device frames and launches stay gaps.

use tensorfold_lanes::backend::{Dtype, Features, Space};
use tensorfold_lanes::drafter::Absorb;

use crate::hip_draft_config::Config;
use crate::hip_draft_context::Segment;

/// The scalars a frame or absorb uploads and a frame downloads, by byte
/// offset in one pinned and one device buffer (`frame.zig:17  pub const Layout`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// u32 a frame row
    pub ids: usize,
    /// i32 a frame row
    pub pos: usize,
    /// i32 a draft row: the selector's top-k
    pub ks: usize,
    /// a Segment a stream
    pub segs: usize,
    /// i32 an absorbed row's position, `window` rows
    pub absorb: usize,
    /// i32 (draft rows, topk), downloaded
    pub top_ids: usize,
    /// 16-bit logits (draft rows, topk)
    pub top_vals: usize,
    /// 16-bit selector rows (draft rows, rank)
    pub hp: usize,
    pub total: usize,
}

impl Layout {
    /// Upstream: `frame.zig:30  pub fn of`.
    #[must_use]
    pub fn of(c: &Config, streams: usize) -> Layout {
        let rows = streams * c.block;
        let drafts = streams * (c.block - 1);
        let align = |n: usize, a: usize| n.div_ceil(a) * a;
        let ids = 0;
        let pos = ids + 4 * rows;
        let ks = pos + 4 * rows;
        let segs = align(ks + 4 * drafts, 8);
        let absorb = segs + std::mem::size_of::<Segment>() * streams;
        let top_ids = align(absorb + 4 * c.window, 8);
        let top_vals = top_ids + 4 * drafts * c.topk;
        let hp = align(top_vals + 2 * drafts * c.topk, 8);
        let total = align(hp + 2 * drafts * c.rank, 256);
        Layout {
            ids,
            pos,
            ks,
            segs,
            absorb,
            top_ids,
            top_vals,
            hp,
            total,
        }
    }
}

/// Refuses a frame's `block` under two rows or past the config's own
/// (`frame.zig:106`'s guard before any take or launch).
///
/// # Errors
/// [`Error::BadDraftFrame`] when `block < 2` or `block > c.block`.
pub fn validate_block(c: &Config, block: usize) -> Result<(), Error> {
    if block < 2 || block > c.block {
        return Err(Error::BadDraftFrame);
    }
    Ok(())
}

/// A layer's key and value rings in a context's ring buffer
/// (`frame.zig:52  pub fn rings`).
#[must_use]
pub fn rings(c: &Config, ring: u64, layer: usize) -> [u64; 2] {
    let half = (c.ring_rows() * c.kv_width() * 2) as u64;
    let k = ring + layer as u64 * 2 * half;
    [k, k + half]
}

/// Why an absorb's features were refused (`draft.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedFeatures,
    FeaturesNotAtStart,
    BadDraftRows,
    BadDraftFrame,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedFeatures => "UnsupportedFeatures",
            Error::FeaturesNotAtStart => "FeaturesNotAtStart",
            Error::BadDraftRows => "BadDraftRows",
            Error::BadDraftFrame => "BadDraftFrame",
        })
    }
}

impl std::error::Error for Error {}

/// An absorb's first row's position: its `start`, which the target's
/// features (its tap ring) name in `offset` too (`draft.zig:409  absorbStart`).
///
/// # Errors
/// [`Error::UnsupportedFeatures`], [`Error::FeaturesNotAtStart`] or
/// [`Error::BadDraftRows`].
pub fn absorb_start(
    it: &Absorb<'_, '_>,
    row_bytes: usize,
    dtype: Dtype,
) -> Result<u64, Error> {
    let f: Features = it.features;
    if f.space != Space::Device || f.dtype != dtype || f.row_bytes as usize != row_bytes {
        return Err(Error::UnsupportedFeatures);
    }
    // hip_lanes.zig's features put their first row's position in `offset`: rows of another position are refused
    if f.offset != it.start {
        return Err(Error::FeaturesNotAtStart);
    }
    // kept rows index the features' rows: one past them would read a ring row the target did not hand over
    if let Some(rs) = it.rows {
        for &r in rs {
            if r >= f.rows {
                return Err(Error::BadDraftRows);
            }
        }
    }
    Ok(it.start)
}

/// The least a draft step costs, so the round loop never takes a draft for
/// free (`draft.zig:424  min_step_ms`).
pub const MIN_STEP_MS: f64 = 0.01;

/// A draft's cost: the block's hold past a one-draft hold a draft; a noisy
/// margin falls back to the block's a draft (`draft.zig:427  stepMs`).
#[must_use]
pub fn step_ms(one_ms: f64, block_ms: f64, block: usize) -> f64 {
    let step = (block_ms - one_ms) / block.saturating_sub(2).max(1) as f64;
    if step.is_finite() && step >= MIN_STEP_MS {
        return step;
    }
    let each = block_ms / block.saturating_sub(1).max(1) as f64;
    if each.is_finite() && each >= MIN_STEP_MS {
        each
    } else {
        MIN_STEP_MS
    }
}

/// The 16-bit kinds `widen` distinguishes (`hip.ops.Kind`'s two used here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F16,
}

/// 16-bit patterns of `kind` as f32 (`draft.zig:439  widen`).
pub fn widen(kind: Kind, input: &[u16], out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    for (&h, o) in input.iter().zip(out.iter_mut()) {
        *o = match kind {
            Kind::F16 => tensorfold_core::exl3_format::f64_of_f16_bits(h) as f32,
            Kind::Bf16 => f32::from_bits(u32::from(h) << 16),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_draft_config::MAX_LAYERS;

    /// Mirrors `frame.zig:177` test "the scalars' layout keeps every region apart and aligned".
    #[test]
    fn draft_frame_layout_keeps_regions_apart_and_aligned() {
        let c = Config {
            hidden: 0,
            intermediate: 0,
            layers: 0,
            vocab: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            block: 8,
            mask: 0,
            window: 2048,
            group: 1,
            rank: 256,
            topk: 16,
            eps: 0.0,
            theta: 0.0,
            taps: [0; MAX_LAYERS],
            n_taps: 0,
        };
        let l = Layout::of(&c, 3);
        assert!(l.pos >= l.ids + 4 * 24 && l.ks >= l.pos + 4 * 24 && l.segs >= l.ks + 4 * 21);
        assert!(l.absorb >= l.segs + 24 * 3 && l.top_ids >= l.absorb + 4 * 2048);
        assert!(l.top_vals >= l.top_ids + 4 * 21 * 16 && l.hp >= l.top_vals + 2 * 21 * 16);
        assert!(l.total >= l.hp + 2 * 21 * 256);
        for o in [l.segs, l.top_ids, l.hp] {
            assert_eq!(0, o % 8);
        }
    }

    fn features(rows: u32, row_bytes: u32) -> Features {
        Features {
            space: Space::Device,
            dtype: Dtype::Bf16,
            buffer: 0x1000,
            offset: 40,
            rows,
            row_bytes,
            device: 0,
            ready: None,
            normalized: None,
        }
    }

    /// Mirrors `draft.zig:445` test "an absorb starts at its own start, and refuses features whose first row is another position".
    #[test]
    fn draft_absorb_starts_at_its_own_start() {
        let f = features(3, 64);
        let follow: [u32; 0] = [];
        let mut it = Absorb::new(std::ptr::null_mut(), f, 40, &follow);
        assert_eq!(Ok(40), absorb_start(&it, 64, Dtype::Bf16));
        it.start = 41;
        assert_eq!(Err(Error::FeaturesNotAtStart), absorb_start(&it, 64, Dtype::Bf16));
        it.start = 40;
        assert_eq!(Err(Error::UnsupportedFeatures), absorb_start(&it, 64, Dtype::F16));
        assert_eq!(Err(Error::UnsupportedFeatures), absorb_start(&it, 128, Dtype::Bf16));
    }

    /// Mirrors `draft.zig:456` test "an absorb's kept rows pick from its features' rows; a row past them is refused".
    #[test]
    fn draft_absorb_kept_rows_checked() {
        let f = features(16, 64);
        let follow: [u32; 0] = [];
        let rows = [0u32, 5, 10, 15];
        let mut it = Absorb::new(std::ptr::null_mut(), f, 40, &follow);
        it.rows = Some(&rows);
        assert_eq!(Ok(40), absorb_start(&it, 64, Dtype::Bf16));
        let past = [0u32, 16];
        it.rows = Some(&past);
        assert_eq!(Err(Error::BadDraftRows), absorb_start(&it, 64, Dtype::Bf16));
        it.features.rows = 17;
        assert_eq!(Ok(40), absorb_start(&it, 64, Dtype::Bf16));
    }

    /// Mirrors `draft.zig:466` test "a draft step costs the block's hold past a one-draft hold; a margin at or under nothing falls back".
    #[test]
    fn draft_step_cost_and_fallback() {
        assert!((step_ms(10.0, 13.0, 8) - 0.5).abs() < 1e-12);
        // noise can time the block's hold under the one-draft hold: a draft is then the block's hold a draft
        assert!((step_ms(10.0, 9.0, 8) - 9.0 / 7.0).abs() < 1e-12);
        assert!((step_ms(10.0, 10.0, 8) - 10.0 / 7.0).abs() < 1e-12);
        assert_eq!(MIN_STEP_MS, step_ms(f64::INFINITY, f64::INFINITY, 8));
        assert_eq!(MIN_STEP_MS, step_ms(0.0, f64::NAN, 8));
        assert_eq!(MIN_STEP_MS, step_ms(0.0, 0.0, 2));
    }

    /// Mirrors `draft.zig:476` test "16-bit logits widen by their kind".
    #[test]
    fn draft_widen_16_bit_logits() {
        let mut out = [0f32; 2];
        widen(Kind::Bf16, &[0x3f80, 0xc000], &mut out);
        assert_eq!([1.0, -2.0], out);
        widen(Kind::F16, &[0x3c00, 0xc000], &mut out);
        assert_eq!([1.0, -2.0], out);
    }

    /// Mirrors `frame.zig:191` test "a frame refuses a block under two rows or past the config's, before it takes or launches anything" (host guard only; the device zero-take check stays a gap).
    #[test]
    fn draft_frame_refuses_bad_block() {
        let c = Config {
            hidden: 0,
            intermediate: 0,
            layers: 0,
            vocab: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            block: 8,
            mask: 0,
            window: 0,
            group: 1,
            rank: 0,
            topk: 0,
            eps: 0.0,
            theta: 0.0,
            taps: [0; MAX_LAYERS],
            n_taps: 0,
        };
        for block in [0usize, 1, 9, 16] {
            assert_eq!(Err(Error::BadDraftFrame), validate_block(&c, block));
        }
        for block in 2..=8 {
            assert_eq!(Ok(()), validate_block(&c, block));
        }
    }

    /// Port-added: rings place each layer's keys and values apart by one
    /// `ringRows * kvWidth * 2` half.
    #[test]
    fn draft_rings_place_layers_apart() {
        let c = Config {
            hidden: 0,
            intermediate: 0,
            layers: 5,
            vocab: 0,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            block: 16,
            mask: 0,
            window: 2048,
            group: 1,
            rank: 256,
            topk: 16,
            eps: 0.0,
            theta: 0.0,
            taps: [0; MAX_LAYERS],
            n_taps: 0,
        };
        let half = (c.ring_rows() * c.kv_width() * 2) as u64;
        assert_eq!([0x1000, 0x1000 + half], rings(&c, 0x1000, 0));
        assert_eq!([0x1000 + 4 * half, 0x1000 + 5 * half], rings(&c, 0x1000, 2));
    }
}
