//! Decode windows of more than 16 rows (`TF_DSV41_ROWS_CAP` past 16): mHC
//! sites and router config past `mhc_cuda`'s 16.
//!
//! Port of the pure host half of `zig/src/families/deepseek_v41/block_wide.zig`
//! (167 lines): constants, [`Mode`], [`router_cfg`] and [`pf_on`]. The
//! emitter paths (`mhc`, `decode`, `finishK`, `normOf`) need the Triton
//! emitter, `block_moe` and `block`'s `Emitter`, which are not ported.

/// `mhc_cuda` / `mhc_dec`'s `MAX_ROWS`: windows of more rows take this
/// file's path (`block_wide.zig:10`).
pub const CUDA_ROWS: i64 = 16;
/// `TF_DSV41_MHC_SPLIT_ROWS` (32): split launches and the second streams
/// buffer up to here (`block_wide.zig:12`).
pub const SPLIT_ROWS: i64 = 32;
/// `attn_cuda.MAX_ROWS` / `dtopk.MAX_ROWS` / rowtab's largest bucket: the
/// widest decode window (`block_wide.zig:14`).
pub const MAX_ROWS: i64 = 64;

/// Upstream: `block_wide.zig:16  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Boundary,
    Site1,
    Site2,
    Final,
}

impl Mode {
    /// The enum's backing integer as upstream's `@backingInt(mode)`.
    #[must_use]
    pub fn backing(self) -> i64 {
        match self {
            Mode::Boundary => 0,
            Mode::Site1 => 1,
            Mode::Site2 => 2,
            Mode::Final => 3,
        }
    }
}

/// `TF_DSV41_MHC_PFDEC`: this window's mixing sites take `mhc_pf` plus
/// `coef_kernel` (`block_wide.zig:121  pub fn pfOn`). `mhc_pf_rows` is
/// `e.o.mhc_pf_rows`.
#[must_use]
pub fn pf_on(n: i64, mode: Mode, mhc_pf_rows: i64) -> bool {
    mhc_pf_rows > 0 && n >= mhc_pf_rows && n <= MAX_ROWS && mode != Mode::Final
}

/// `router_gemv` config at `n` rows: (row tile, warps, experts a warp); past
/// 16 rows the prefill config (`block_wide.zig:151  pub fn routerCfg`).
#[must_use]
pub fn router_cfg(n: i64) -> [i64; 3] {
    if n > CUDA_ROWS {
        return [16, 8, 2];
    }
    let t = if n <= 1 {
        1
    } else {
        (n as u64).next_power_of_two()
    };
    [t as i64, 2, 0]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: block_wide.zig:161 "wide rows: router config as
    /// router_gemv.config / row_tile".
    #[test]
    fn wide_rows_router_config_as_router_gemv_config_row_tile() {
        assert_eq!(router_cfg(1), [1, 2, 0]);
        assert_eq!(router_cfg(5), [8, 2, 0]);
        assert_eq!(router_cfg(16), [16, 2, 0]);
        assert_eq!(router_cfg(17), [16, 8, 2]);
        assert_eq!(router_cfg(64), [16, 8, 2]);
    }

    /// Port-added: PF_DEC turns on only for non-final windows in its row band.
    #[test]
    fn port_added_pf_on_row_band_and_final_exclusion() {
        assert!(pf_on(16, Mode::Boundary, 16));
        assert!(!pf_on(16, Mode::Final, 16));
        assert!(!pf_on(15, Mode::Boundary, 16));
        assert!(!pf_on(65, Mode::Boundary, 16));
        assert!(!pf_on(16, Mode::Boundary, 0));
        assert_eq!(Mode::Site2.backing(), 2);
    }
}
