//! The Qwen CUDA native plan's host sizing: stream cache bytes, diagnostic
//! page padding, scratch/pending buffers, the paged layout and the Lanes
//! paged-layout seam (`cuda_native.zig:119-131`, `cuda_native_plan.zig`,
//! `cuda_cache.zig` and `cuda_pages.zig`'s `layout`/`mostPages`).
//!
//! Device allocation and the page pool's owner stay device-bound; this slice
//! is pure host arithmetic over the safe [`EngineSizing`] record.

use tensorfold_core::kv_pool;
use tensorfold_core::recurrent_workspace::Overlay;

use crate::cuda_mtp_memory::{EngineSizing, MAX_SEGS, MOST_WINDOW_ROWS, PEND_CAP};
use crate::cuda_sm110::{DK, Geometry};
use tensorfold_lanes::config::Model as LaneModel;

/// Rows past a request's prompt and reply its pages hold: one more forward's
/// (`cuda_pages.zig:11  pub const window_rows = engine.grid_rows`).
pub const WINDOW_ROWS: u32 = 4096;

/// A checkpoint's facts without a drafter: the base model's lane facts with
/// root copies enabled for the dense 27B.
///
/// Upstream: `cuda_native_plan.zig:20  pub fn modelFacts`.
#[must_use]
pub fn model_facts(window: u32, verify: u32, g: &Geometry) -> LaneModel<'static> {
    let mut facts = lane_facts(window, verify);
    facts.root_copies = g.dense27();
    facts
}

/// The base lane facts (no copy beside a drafter, target copy match 5).
///
/// Upstream: `cuda_native_plan.zig:26  pub fn laneFacts`.
#[must_use]
pub fn lane_facts(window: u32, verify: u32) -> LaneModel<'static> {
    LaneModel {
        exact_width: window,
        hidden_rows: true,
        batch_rows: verify,
        max_streams: MAX_SEGS as u32,
        streams_exact: true,
        copy_match: 5,
        context_copies: true,
        lone_cost_tile: 16,
        ..LaneModel::default()
    }
}

/// A cache's pending buffer: `pend_cap` rows of every linear layer's head.
///
/// Upstream: `cuda_cache.zig:37  pub fn pendBytes`.
#[must_use]
pub fn pend_bytes(g: &Geometry) -> usize {
    let head = g.v_heads * 4 + g.v_heads * DK * 4 + g.k_heads * DK * 2;
    PEND_CAP * g.deltas() * head
}

/// The log/rollback overlay a window's cache holds.
///
/// Upstream: `cuda_cache.zig:118  fn overlay` / `:120  scratchBytes`'s
/// non-recurrent branch.
#[must_use]
pub fn overlay(e: &EngineSizing) -> Overlay {
    Overlay::init(e.g.state_bytes(), e.g.log_bytes(1), MOST_WINDOW_ROWS)
}

/// Whether the engine's recurrent scratch pool is enabled (`cuda_recurrent.zig:10  pub fn enabled`).
#[must_use]
pub fn recurrent_enabled(e: &EngineSizing) -> bool {
    let g = e.g.model();
    g.dense27() && g.v_heads == 48 && g.k_heads == 16 && g.deltas() == 48
}

/// What a scratch-owning cache may hold at once: a rollback copy when
/// capable, and a widest window's log.
///
/// Upstream: `cuda_recurrent.zig:91  pub fn bound`.
#[must_use]
pub fn recurrent_bound(e: &EngineSizing) -> usize {
    let copy = if e.rollback_capable {
        e.g.state_bytes()
    } else {
        0
    };
    copy + e.g.log_bytes(MOST_WINDOW_ROWS)
}

/// What a cache's log and before take: one overlaid block, or with adaptive
/// scratch the bound its owner holds.
///
/// Upstream: `cuda_cache.zig:118  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(e: &EngineSizing) -> usize {
    if recurrent_enabled(e) {
        recurrent_bound(e)
    } else {
        overlay(e).bytes
    }
}

/// Whether `n` is a valid page test token count.
///
/// Upstream: `cuda_cache.zig:101  pub fn validPageTokens`.
#[must_use]
pub fn valid_page_tokens(n: usize) -> bool {
    n > 0 && n <= i32::MAX as usize
}

/// Why the host sizing refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    BadQwenPageTest,
    CacheUnderflow,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PlanError::BadQwenPageTest => "BadQwenPageTest",
            PlanError::CacheUnderflow => "CacheUnderflow",
        })
    }
}

impl std::error::Error for PlanError {}

/// Logical capacity rounded to whole pages, still representable by `Seg.cap`.
///
/// Upstream: `cuda_cache.zig:108  pub fn cacheRows`.
///
/// # Errors
/// [`PlanError::BadQwenPageTest`] for an out-of-range capacity or token count.
pub fn cache_rows(cap: usize, tokens: usize) -> Result<usize, PlanError> {
    if cap > i32::MAX as usize || (tokens != 0 && !valid_page_tokens(tokens)) {
        return Err(PlanError::BadQwenPageTest);
    }
    if tokens == 0 {
        return Ok(cap);
    }
    let rounded = cap
        .checked_add(tokens - 1)
        .ok_or(PlanError::BadQwenPageTest)?;
    let rows = rounded / tokens * tokens;
    if rows > i32::MAX as usize {
        return Err(PlanError::BadQwenPageTest);
    }
    Ok(rows)
}

/// Diagnostic paging adds padded cache rows and a device page table to a
/// contiguous cache's budget.
///
/// Upstream: `cuda_cache.zig:119  pub fn pageExtra`.
///
/// # Errors
/// [`PlanError::BadQwenPageTest`] from `cache_rows`.
pub fn page_extra(g: &Geometry, cap: usize, tokens: usize, kv8: bool) -> Result<usize, PlanError> {
    if tokens == 0 {
        return Ok(0);
    }
    let rows = cache_rows(cap, tokens)?;
    let padding = (rows - cap)
        .checked_mul(g.kv_bytes(1, kv8))
        .ok_or(PlanError::BadQwenPageTest)?;
    padding
        .checked_add(
            (rows / tokens)
                .checked_mul(4)
                .ok_or(PlanError::BadQwenPageTest)?,
        )
        .ok_or(PlanError::BadQwenPageTest)
}

/// Native cache bytes at `cap` with `taps` tapped layers.
///
/// Upstream: `cuda_native_plan.zig:16  pub fn cacheBytesWithTaps`.
///
/// # Errors
/// [`PlanError::BadQwenPageTest`] or a size overflow.
pub fn cache_bytes_with_taps(
    e: &EngineSizing,
    cap: usize,
    test_tokens: usize,
    taps: usize,
) -> Result<usize, PlanError> {
    let stream = e.stream_bytes_with_taps(cap, taps);
    let extra = page_extra(&e.g, cap, test_tokens, e.kv8)?;
    stream.checked_add(extra).ok_or(PlanError::CacheUnderflow)
}

/// Upstream: `cuda_native_plan.zig:12  pub fn cacheBytes`.
///
/// # Errors
/// [`PlanError::BadQwenPageTest`] or a size overflow.
pub fn cache_bytes(e: &EngineSizing, cap: usize, test_tokens: usize) -> Result<usize, PlanError> {
    cache_bytes_with_taps(e, cap, test_tokens, e.n_taps)
}

/// Bytes of a pool lane's run: state, log with its rollback copy, tap ring
/// and a drafter's ring, each 256-aligned.
///
/// Upstream: `cuda_cache.zig:203  pub fn runBytes`.
#[must_use]
pub fn run_bytes(e: &EngineSizing, ring: usize) -> usize {
    let parts = [e.g.state_bytes(), overlay(e).bytes, e.tap_bytes(), ring];
    parts.iter().map(|&len| len.div_ceil(256) * 256).sum()
}

/// A stream's pages: its prompt, reply and one more forward, no more than a
/// full window's.
///
/// Upstream: `cuda_pages.zig:43  fn mostPages`.
#[must_use]
pub fn most_pages(capacity: usize, tokens: usize) -> usize {
    (capacity + WINDOW_ROWS as usize).div_ceil(tokens)
}

/// A lane's table and `fixed` bytes; its keys and values a token; a run of its
/// state, log, taps and a `ring`-byte ring.
///
/// Upstream: `cuda_pages.zig:50  pub fn layout`.
#[must_use]
pub fn pages_layout(
    e: &EngineSizing,
    capacity: usize,
    tokens: usize,
    ring: usize,
    fixed: usize,
) -> kv_pool::Layout {
    kv_pool::Layout {
        fixed_bytes: (most_pages(capacity, tokens) * 4 + fixed) as u64,
        token_bytes: e.g.kv_bytes(1, e.kv8) as u64,
        page_tokens: tokens as u32,
        snap_bytes: e.g.state_bytes() as u64,
        run_bytes: run_bytes(e, ring) as u64,
        ..kv_pool::Layout::default()
    }
}

/// The host `Lanes` fields `cuda_native.pagedLayout` reads.
///
/// Upstream: `cuda_native.zig:277-305  Lanes`'s paged layout slice.
pub struct LanesPlan<'a> {
    pub e: &'a EngineSizing,
    pub capacity: usize,
    pub page_tokens: usize,
    /// `Lanes.ringBytes()`: the drafter's ring (`Mtp.areaBytes()` or 0).
    pub ring_bytes: usize,
    /// Whether DFlash2 or MTP is attached (their target taps count in the
    /// run).
    pub has_drafter: bool,
    pub extra: usize,
}

impl LanesPlan<'_> {
    /// The pool's layout with a drafter (`extra` bytes a stream): its ring
    /// and target taps in the run, the rest fixed.
    ///
    /// Upstream: `cuda_native.zig:122  pub fn pagedLayout`.
    #[must_use]
    pub fn paged_layout(&mut self, extra: u64) -> Option<kv_pool::Layout> {
        if self.page_tokens == 0 {
            return None;
        }
        let ring = self.ring_bytes;
        let in_run = ring as u64
            + if self.has_drafter {
                self.e.tap_bytes() as u64
            } else {
                0
            };
        self.extra = extra.saturating_sub(in_run) as usize;
        Some(pages_layout(
            self.e,
            self.capacity,
            self.page_tokens,
            ring,
            self.extra,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::Geometry;

    fn engine(scratch_rows: usize) -> EngineSizing {
        EngineSizing {
            g: Geometry {
                hidden: 4096,
                layers: 1,
                ..Geometry::default()
            },
            kv8: false,
            scratch_rows,
            taps: [0; 8],
            n_taps: 0,
            rollback_capable: true,
        }
    }

    /// Port-added: page extra rounds capacity to whole pages and prices the
    /// padding and table; invalid token counts refuse.
    #[test]
    fn port_added_page_extra_and_cache_rows() {
        let g = Geometry {
            layers: 1,
            kv_heads: 1,
            q_heads: 2,
            k_heads: 1,
            v_heads: 1,
            ..Geometry::default()
        };
        assert_eq!(Ok(0), page_extra(&g, 64, 0, false));
        assert_eq!(Ok(64), cache_rows(64, 0));
        assert_eq!(Ok(0), cache_rows(0, 0));
        // 513 rows at 256-token pages round to 768
        assert_eq!(Ok(768), cache_rows(513, 256));
        let extra = page_extra(&g, 513, 256, false).unwrap();
        let per_token = g.kv_bytes(1, false);
        assert_eq!((768 - 513) * per_token + 3 * 4, extra);
        assert_eq!(
            Err(PlanError::BadQwenPageTest),
            page_extra(&g, 1, usize::MAX, false)
        );
        let e = engine(4096);
        assert_eq!(Ok(0), cache_bytes(&e, 512, 0));
        assert_eq!(most_pages(512, 256), 18);
        assert_eq!(most_pages(32768, 256), 144);
    }
}
