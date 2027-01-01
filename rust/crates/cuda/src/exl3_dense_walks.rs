//! Host-only EXL3 launch-choice walks from `zig/src/cuda/exl3_dense_test.zig`.
//!
//! Mirrors the five device-free walks (`planOf`, `wcPick`, `groupable`,
//! `pick`, `pinnedColumns`) over the already-ported host functions in
//! [`crate::exl3`]. The Dense scratch/allocation walks (`:66`, `:125`) and
//! the proposal-head mock driver walk stay device gaps.

use crate::exl3::{Codebook, Pick, WIDE_BLOCKS, Weight, groupable, pick, plan, plan_of, strides};

fn weight(k: u32, n: u32, halves: u32) -> Weight {
    let st = strides(k as usize, n as usize, halves as usize, false);
    Weight {
        trellis: 1,
        suh: 2,
        svh: 3,
        bias: 0,
        k,
        n,
        halves,
        codebook: Codebook::Mul1,
        stride_k: st.k as u64,
        stride_nb: st.nb as u64,
        sk: 0,
        wk: 0,
    }
}

/// Mirrors `exl3_dense_test.zig:15` "planOf takes plan()'s launch unless
/// the weight fixes one".
#[test]
fn plan_of_takes_plans_launch_unless_the_weight_fixes_one() {
    let mut w = weight(4096, 1024, 8);
    assert_eq!(plan(4096, 1024, 192, 8).sk, plan_of(w).sk);
    assert_eq!(plan_of(w).sk, 8);
    assert_eq!(plan_of(w).wk, 4);
    w.sk = 5;
    w.wk = 8;
    assert_eq!(plan_of(w).sk, 5);
    assert_eq!(plan_of(w).wk, 8);
}

/// Mirrors `exl3_dense_test.zig:26` "wcPick: 4- and 6-bit mul1 rows from
/// min_rows to 128, the tile linear.cu's dispatch_wc names".
#[test]
fn wc_pick_4_and_6_bit_mul1_rows_from_min_rows_to_128() {
    let w = weight(5120, 17408, 8); // plan(): 1 split, 8 warps, 40 k tiles a warp
    let p = plan_of(w);
    assert_eq!(crate::exl3_midm::wc_pick(w, 17, p.sk, p.wk, 17), Some(1)); // 32-row tiles, 4 k steps a stage
    assert_eq!(crate::exl3_midm::wc_pick(w, 128, p.sk, p.wk, 17), Some(3)); // 64-row tiles
    assert_eq!(crate::exl3_midm::wc_pick(w, 36, p.sk, p.wk, 17), None); // 33-40 rows, 4-bit: mid-M
    assert_eq!(crate::exl3_midm::wc_pick(w, 16, p.sk, p.wk, 17), None);
    assert_eq!(crate::exl3_midm::wc_pick(w, 16, p.sk, p.wk, 1), Some(1)); // (the contract's runs)
    assert_eq!(crate::exl3_midm::wc_pick(w, 129, p.sk, p.wk, 1), None);
    let mut odd = weight(1920, 1024, 8);
    assert_eq!(crate::exl3_midm::wc_pick(odd, 64, 5, 8, 17), None); // 3 k tiles a warp: odd
    odd.halves = 7;
    assert_eq!(crate::exl3_midm::wc_pick(odd, 64, 1, 4, 17), None);
    let mut mcg = w;
    mcg.codebook = Codebook::Mcg;
    assert_eq!(crate::exl3_midm::wc_pick(mcg, 64, p.sk, p.wk, 17), None);
}

/// Mirrors `exl3_dense_test.zig:44` "groupable: two or three 4-bit mul1
/// layers of one K and one warp count, 1 to 16 rows".
#[test]
fn groupable_two_or_three_4_bit_mul1_layers_of_one_k_and_warp_count() {
    let gate = weight(5120, 17408, 8);
    assert!(groupable(&[gate, gate], 1));
    assert!(groupable(&[gate, gate], 16));
    assert!(!groupable(&[gate, gate], 17));
    assert!(!groupable(&[gate, gate], 0));
    assert!(!groupable(&[gate], 8));
    assert!(!groupable(&[gate, gate, gate, gate], 8));
    assert!(groupable(
        &[weight(5120, 12288, 8), gate, weight(5120, 10240, 8)],
        8
    )); // 8 warps
    assert!(groupable(
        &[weight(5120, 6144, 8), weight(5120, 1024, 8)],
        8
    )); // 4 warps, K split
    assert!(!groupable(
        &[weight(5120, 12288, 8), weight(5120, 1024, 8)],
        8
    )); // 8 warps and 4
    assert!(!groupable(&[gate, weight(5120, 17408, 12)], 8)); // 6-bit
    assert!(!groupable(&[gate, weight(6144, 17408, 8)], 8)); // another K
}

/// Mirrors `exl3_dense_test.zig:88` "pick: linear_wc, then the mid-M
/// kernels from min_rows; the linear below them, for other widths and
/// fixed plans".
#[test]
fn pick_linear_wc_then_mid_m_kernels_from_min_rows() {
    let w = weight(5120, 17408, 8);
    assert!(matches!(pick(w, 17, true, true, 17), Some(Pick::Wc(1))));
    assert!(matches!(pick(w, 36, true, true, 17), Some(Pick::Mpg(_)))); // 33-40 rows, 4-bit: mid-M
    assert!(matches!(
        pick(w, 36, false, true, 17),
        Some(Pick::Linear(_))
    ));
    assert!(matches!(pick(w, 16, true, true, 17), Some(Pick::Linear(_))));
    assert!(matches!(
        pick(weight(5120, 1024, 6), 64, true, true, 17),
        Some(Pick::Mpg(_))
    )); // 3-bit
    assert!(matches!(
        pick(weight(5120, 1024, 7), 64, true, true, 17),
        Some(Pick::Linear(_))
    )); // 3.5-bit: none
    let mut fixed = w;
    fixed.sk = 1;
    fixed.wk = 8;
    assert!(matches!(
        pick(fixed, 64, true, true, 17),
        Some(Pick::Linear(_))
    )); // (unregistered forms otherwise)
}

/// Mirrors `exl3_dense_test.zig:102` "pinnedColumns launches the parent's
/// plan where columns plans its own shape".
#[test]
fn pinned_columns_launches_the_parents_plan_where_columns_plans_its_own() {
    let whole = weight(5120, 12288, 8); // q_proj of the 27B: 1 split, 8 warps; its half plans 4 splits, 4 warps
    let p = plan_of(whole);
    let own = whole.columns(6144, 6144).unwrap();
    assert_eq!(own.sk, 0);
    assert!(plan_of(own).sk != p.sk && plan_of(own).wk != p.wk);
    let pinned = whole.pinned_columns(6144, 6144).unwrap();
    assert_eq!(plan_of(pinned).sk, p.sk);
    assert_eq!(plan_of(pinned).wk, p.wk);
    let mut same = pinned; // the same view of the same columns, only the plan fixed
    same.sk = 0;
    same.wk = 0;
    assert_eq!(own, same);
    assert!(matches!(
        pick(pinned, 64, true, true, 17),
        Some(Pick::Linear(_))
    )); // a fixed plan keeps the linear
    let mut fixed = whole; // a parent that is itself pinned hands its own plan on
    fixed.sk = 2;
    fixed.wk = 4;
    let view = fixed.pinned_columns(128, 256).unwrap();
    assert_eq!(plan_of(view).sk, 2);
    assert_eq!(plan_of(view).wk, 4);
    assert!(whole.pinned_columns(64, 128).is_err());
    assert!(whole.pinned_columns(12160, 256).is_err());
    // The wide threshold and its host constant stay the family's.
    assert_eq!(WIDE_BLOCKS, 64);
}
