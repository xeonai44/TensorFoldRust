//! Grouped experts (fn_gx.metal): a wide window's pairs by expert, the recorded
//! kernels' bits at any width.
//!
//! Port of `zig/src/families/flashnext/gx.zig` (137 lines): the pure host
//! gate and constants. The Metal pipelines, encoders, kernel text and
//! `logCounts` device logging stay gaps of the port's Metal replay runtime.

/// fn_gx.metal's LIST words: gate/up's, the down twin's and the down tiles'
/// threadgroup counts, and the whole list.
///
/// Upstream: `gx.zig:12-16`.
pub const RMAX: usize = 32;
pub const LIST_BYTES: usize =
    4 * (16 + RMAX * 10 + 2 * (RMAX * 10 + RMAX) + 4 * (RMAX * 10 + RMAX / 8));
/// The kernels in launch order: picks, the list, gate/up, down a pair, down a
/// tile.
///
/// Upstream: `gx.zig:18  pub const functions`.
pub const FUNCTIONS: [&str; 5] = [
    "gx_pick",
    "gx_list",
    "gx_gateup",
    "gx_down_one",
    "gx_down_tile",
];

/// Expert widths as the expert kernels name them: routed (WB, WG) and shared
/// (SWB, SWG), gate/up and down apart (upstream `variants.zig:94  Experts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Experts {
    pub gu: [usize; 4],
    pub down: [usize; 4],
}

/// The device-side gate state (upstream `gx.zig:20  Gx`), host fields only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gx {
    /// windows from this many rows take the grouped kernels
    pub min_rows: usize,
    /// gate/up decodes an expert's weights once for two pairs (TF_FN_GX_GATEUP_MB2)
    pub mb2: bool,
    pub mb2_windows: u64,
    pub mb2_rows: u64,
}

impl Gx {
    /// Upstream: `gx.zig:110  g.* = .{ ..., .min_rows = @min(min_rows, rmax), .mb2 = two }`.
    #[must_use]
    pub fn new(min_rows: usize, two: bool) -> Gx {
        Gx {
            min_rows: min_rows.min(RMAX),
            mb2: two,
            mb2_windows: 0,
            mb2_rows: 0,
        }
    }

    /// The counters `encode` bumps for an MB=2 launch (upstream `gx.zig:33-36`).
    pub fn note_launch(&mut self, rows: usize) {
        if self.mb2 {
            self.mb2_windows += 1;
            self.mb2_rows += rows as u64;
        }
    }
}

/// One replay window's existing grouped-kernel gate; the shared-round setting
/// does not change it.
///
/// Upstream: `gx.zig:76  pub fn windowGroups`.
#[must_use]
pub fn window_groups(gx: Option<&Gx>, tp: bool, w: Option<Experts>, rows: usize) -> bool {
    let Some(g) = gx else {
        return false;
    };
    rows >= g.min_rows && !tp && w.is_some_and(applies)
}

/// A shared round groups only when TF_FN_GX_SHARED is enabled and the same
/// window gates hold.
///
/// Upstream: `gx.zig:82  pub fn sharedGroups`.
#[must_use]
pub fn shared_groups(
    gx: Option<&Gx>,
    tp: bool,
    w: Option<Experts>,
    rows: usize,
    enabled: bool,
) -> bool {
    enabled && window_groups(gx, tp, w, rows)
}

/// The grouped kernels read 4-bit group 32 routed and shared experts, gate/up
/// and down.
///
/// Upstream: `gx.zig:87  pub fn applies`.
#[must_use]
pub fn applies(w: Experts) -> bool {
    let four = [4usize, 32, 4, 32];
    w.gu == four && w.down == four
}

/// Kernel `j` of [`FUNCTIONS`], gate/up being the MB=2 one when `two`.
///
/// Upstream: `gx.zig:100  pub fn functionName`.
#[must_use]
pub fn function_name(j: usize, two: bool) -> &'static str {
    if two && j == 2 {
        crate::gx_mb2::FUNCTION
    } else {
        FUNCTIONS[j]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn experts(gu: [usize; 4], down: [usize; 4]) -> Experts {
        Experts { gu, down }
    }

    /// Mirrors gx.zig:114.
    #[test]
    fn the_grouped_kernels_take_4_bit_group_32_experts_only() {
        assert!(applies(experts([4, 32, 4, 32], [4, 32, 4, 32])));
        assert!(!applies(experts([6, 32, 6, 32], [4, 32, 4, 32])));
    }

    /// Mirrors gx.zig:119.
    #[test]
    fn shared_rounds_opt_into_grouped_experts_without_changing_the_single_window_gate() {
        let w = experts([4, 32, 4, 32], [4, 32, 4, 32]);
        let g = Gx::new(5, false);
        assert!(window_groups(Some(&g), false, Some(w), 6));
        assert!(!shared_groups(Some(&g), false, Some(w), 6, false));
        assert!(shared_groups(Some(&g), false, Some(w), 6, true));
        assert!(!window_groups(Some(&g), false, Some(w), 4));
        assert!(!shared_groups(Some(&g), false, Some(w), 4, true));
        assert!(!shared_groups(
            Some(&g),
            false,
            Some(experts([6, 32, 6, 32], [4, 32, 4, 32])),
            6,
            true
        ));
        assert!(!shared_groups(Some(&g), true, Some(w), 6, true));
        assert!(!shared_groups(None, false, Some(w), 6, true));
    }
}
