//! gfx12's matrix-core affine tile on blocks of few rows
//! (`matrix_rows.zig`): its host tier geometry and fill rule.
//!
//! Port of the host-visible constants and `fillTier` of
//! `zig/src/hip/launches/matrix_rows.zig` (60 lines); the loaded tile and its
//! launch stay with the recorded device walks.

/// A block's rows, columns and threads by tier: W12Affine64, W12Affine32, the
/// K-parallel W12AffineKp (8 x 32 cols).
///
/// Upstream: `matrix_rows.zig:11  pub const row_tiers`.
pub const ROW_TIERS: [usize; 3] = [64, 32, 16];
/// Upstream: `matrix_rows.zig:12  pub const col_tiers`.
pub const COL_TIERS: [usize; 3] = [128, 128, 32];
/// The waves that split k, for the K-parallel tier (0: a staged block);
/// W12AffineKp's W and 16 TN columns.
const KP_WAVES: [usize; 3] = [0, 0, 8];
/// Upstream: `matrix_rows.zig:16  const threads`.
pub const THREADS: [u32; 3] = [256, 128, (32 * KP_WAVES[2]) as u32];
/// The K-parallel tier, W12AffineKp.
///
/// Upstream: `matrix_rows.zig:18  pub const kp_tier`.
pub const KP_TIER: usize = 2;
/// An item's most row blocks a launch has (0: one); the K-parallel tier
/// loops past them, splitting a heavy item.
pub const ROW_BLOCKS: [usize; 3] = [0, 0, 2];

fn cdiv(n: i32, by: i32) -> i32 {
    (n + by - 1) / by
}

/// The fewest blocks a plain product should give gfx1201's 64 compute units
/// (measured there only; others keep 128).
///
/// Upstream: `matrix_rows.zig:36  const fill_target`.
fn fill_target(arch: &str) -> Option<usize> {
    if arch == "gfx1201" { Some(64) } else { None }
}

/// A staged tier (64, then 32 rows) for a plain product with too few 128 x
/// 128 blocks: same bytes. None: 128 rows.
///
/// Upstream: `matrix_rows.zig:39  pub fn fillTier`. Upstream reads the
/// compiled kernel's arch; the port takes it as a parameter so host tests can
/// pin the measured gfx1201 rule without a kernel build.
#[must_use]
pub fn fill_tier(arch: &str, m: i32, n: i32) -> Option<usize> {
    let target = fill_target(arch)?;
    let cols = cdiv(n, 128) as usize;
    let rows128 = cdiv(m, 128) as usize;
    if cols * rows128 >= target {
        return None;
    }
    if cols * cdiv(m, ROW_TIERS[0] as i32) as usize >= target {
        Some(0)
    } else {
        Some(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: another arch keeps 128-row tiles (`fill_target` is measured
    /// on gfx1201 only).
    #[test]
    fn port_added_other_arches_keep_128_row_tiles() {
        for arch in ["gfx1100", "gfx1030", "gfx1151", ""] {
            assert_eq!(None, fill_tier(arch, 64, 1280), "{arch:?}");
        }
        assert_eq!(ROW_TIERS, [64, 32, 16]);
        assert_eq!(COL_TIERS, [128, 128, 32]);
        assert_eq!(THREADS, [256, 128, 256]);
        assert_eq!(KP_TIER, 2);
    }
}
