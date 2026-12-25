//! The EXL3 mid-M kernels and linear_wc (17-128 rows): their variants,
//! shared bytes and which one takes a weight.
//!
//! Port of `zig/src/cuda/exl3_midm.zig` (57 lines).

use crate::exl3::{Codebook, Weight};

/// The mid-M kernels (17-128 rows, the same bits as the linear's): mul1 at
/// 3 to 6 bits, 2, 4 and 8 warps, P 1 and 2.
///
/// Upstream: `exl3_midm.zig:7  pub const Mpg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mpg {
    pub halves: u32,
    pub warps: u32,
    pub p: u32,
}

/// Upstream: `exl3_midm.zig:8  pub const mpg_variants`.
pub const MPG_VARIANTS: [Mpg; 24] = {
    let mut vs = [Mpg { halves: 0, warps: 0, p: 0 }; 24];
    let mut i = 0;
    let halves = [6u32, 8, 10, 12];
    let ps = [1u32, 2];
    let warps = [2u32, 4, 8];
    let mut hi = 0;
    while hi < halves.len() {
        let mut pi = 0;
        while pi < ps.len() {
            let mut wi = 0;
            while wi < warps.len() {
                vs[i] = Mpg {
                    halves: halves[hi],
                    warps: warps[wi],
                    p: ps[pi],
                };
                i += 1;
                wi += 1;
            }
            pi += 1;
        }
        hi += 1;
    }
    vs
};

/// linear_wc (17-128 rows, 4- and 6-bit mul1): 16 mt rows a program, ks k
/// steps a stage, fold: every split in one.
///
/// Upstream: `exl3_midm.zig:21  pub const Wc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wc {
    pub halves: u32,
    pub mt: u32,
    pub ks: u32,
    pub fold: bool,
}

/// Upstream: `exl3_midm.zig:22  pub const wc_variants`.
pub const WC_VARIANTS: [Wc; 16] = {
    let mut vs = [Wc {
        halves: 0,
        mt: 0,
        ks: 0,
        fold: false,
    }; 16];
    let mut i = 0;
    let halves = [8u32, 12];
    let folds = [false, true];
    let mts = [2u32, 4];
    let kss = [2u32, 4];
    let mut hi = 0;
    while hi < halves.len() {
        let mut fi = 0;
        while fi < folds.len() {
            let mut mti = 0;
            while mti < mts.len() {
                let mut ksi = 0;
                while ksi < kss.len() {
                    vs[i] = Wc {
                        halves: halves[hi],
                        mt: mts[mti],
                        ks: kss[ksi],
                        fold: folds[fi],
                    };
                    i += 1;
                    ksi += 1;
                }
                mti += 1;
            }
            fi += 1;
        }
        hi += 1;
    }
    vs
};

/// Upstream: `exl3_midm.zig:32  pub fn wcShared`.
pub fn wc_shared(v: Wc) -> u32 {
    let raw = 8 * 4 * v.halves;
    let stage = v.ks * raw * 4 + v.ks * 16 * v.mt * 32;
    (4 * stage).max(16 * v.mt * 128 * 4)
}

/// linear.cu dispatch_wc: which linear_wc takes m rows of this weight, or
/// None for the mid-M kernels.
///
/// Upstream: `exl3_midm.zig:38  pub fn wcPick`.
pub fn wc_pick(w: Weight, m: usize, sk: u32, wk: u32, min_rows: usize) -> Option<usize> {
    if w.codebook != Codebook::Mul1 || (w.halves != 8 && w.halves != 12) {
        return None;
    }
    let per_warp = w.k / 16 / sk / wk;
    if per_warp % 2 != 0 || m < min_rows || m > 128 {
        return None;
    }
    let nb = w.n / 128;
    let fold = sk > 1 && nb >= 32;
    if !fold && w.halves == 8 && m > 32 && m <= 40 {
        return None;
    }
    let four = per_warp % 4 == 0 && !(w.halves == 12 && m > 96);
    let mt2 = m <= 32 || (m > 64 && m <= 96) || (fold && m > 96 && nb >= 64);
    let want = Wc {
        halves: w.halves,
        mt: if mt2 { 2 } else { 4 },
        ks: if four { 4 } else { 2 },
        fold,
    };
    WC_VARIANTS.iter().position(|v| *v == want)
}

/// Upstream: `exl3_midm.zig:51  pub fn mpgIndex`.
pub fn mpg_index(halves: u32, codebook: Codebook, warps: u32, p: u32) -> Option<usize> {
    if codebook != Codebook::Mul1 {
        return None;
    }
    MPG_VARIANTS
        .iter()
        .position(|v| v.halves == halves && v.warps == warps && v.p == p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the variant tables keep upstream's construction order and
    /// every entry is distinct.
    #[test]
    fn port_added_variant_tables_keep_upstreams_order() {
        assert_eq!(MPG_VARIANTS[0], Mpg { halves: 6, warps: 2, p: 1 });
        assert_eq!(MPG_VARIANTS[23], Mpg { halves: 12, warps: 8, p: 2 });
        assert_eq!(mpg_index(12, Codebook::Mul1, 8, 2), Some(23));
        assert_eq!(mpg_index(8, Codebook::Mcg, 4, 1), None);
        assert_eq!(WC_VARIANTS[0], Wc { halves: 8, mt: 2, ks: 2, fold: false });
        assert_eq!(WC_VARIANTS[15], Wc { halves: 12, mt: 4, ks: 4, fold: true });
        assert_eq!(wc_shared(Wc { halves: 8, mt: 2, ks: 2, fold: false }), 16 * 2 * 128 * 4);
    }
}
