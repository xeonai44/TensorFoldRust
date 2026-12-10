//! QSA query, key, index-query and pooled-key Cases share independent
//! BF16-node references.
//!
//! Port of `zig/src/families/qwen4/qsa_norm_contract.zig`'s host half: the
//! shape admission and the reference/bounds/simulate the case hands the
//! contract. The `Case`'s kernel, gates and backend rig are the device half.

use crate::qsa_norm_reference::Fixture;
use tensorfold_core::contract::{Accum, rows};

pub use crate::qsa_control_source::Control;
pub use crate::qsa_norm_reference::{GEOMETRY, Part};

/// The cases' depth, 256 (qsa_norm_contract.zig:24).
pub fn depth() -> usize {
    256
}

/// Whether the case can serve this shape: one to 128 rows of 24 heads by 4 KV
/// heads (qsa_norm_contract.zig:47).
pub fn admits(rows: usize, n: usize, k: usize) -> bool {
    !(rows == 0 || rows > 128 || n != GEOMETRY.heads || k != GEOMETRY.kv)
}

/// The reference values and their magnitudes
/// (qsa_norm_contract.zig:63 reference).
///
/// # Panics
/// When the slices are not the fixture's row count.
pub fn reference(f: &Fixture, want: &mut [f64], mag: &mut [f64]) {
    assert_eq!(want.len(), f.want.len());
    assert_eq!(mag.len(), f.want.len());
    want.copy_from_slice(&f.want);
    for (v, m) in want.iter().zip(mag.iter_mut()) {
        *m = v.abs();
    }
}

/// The error bounds of the reference
/// (qsa_norm_contract.zig:67 bounds).
///
/// # Panics
/// When `out` is not the fixture's row count.
pub fn bounds(f: &Fixture, out: &mut [f64]) {
    assert_eq!(out.len(), f.errors.len());
    out.copy_from_slice(&f.errors);
}

/// The reference computed at another accumulator and order
/// (qsa_norm_contract.zig:70 simulate).
///
/// # Panics
/// When `out` is not the fixture's row count.
pub fn simulate(f: &Fixture, acc: Accum, order: rows::Order, out: &mut [f64]) {
    assert_eq!(out.len(), f.want.len());
    let mut errors = vec![0f64; out.len()];
    f.compute(acc, order, out, &mut errors);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::contract::rows::Fill;

    /// The admission is the served geometry: one to 128 rows, 24 heads, 4 KV
    /// heads (qsa_norm_contract.zig:47).
    #[test]
    fn the_case_admits_the_served_geometry() {
        assert_eq!(depth(), 256);
        assert!(admits(1, 24, 4));
        assert!(admits(128, 24, 4));
        assert!(!admits(0, 24, 4));
        assert!(!admits(129, 24, 4));
        assert!(!admits(2, 32, 4));
        assert!(!admits(2, 24, 2));
    }

    /// The case hands over the fixture's values, their magnitudes, its bounds
    /// and a simulation at another order (qsa_norm_contract.zig:63-73).
    #[test]
    fn the_case_hands_over_the_fixture_and_its_simulation() {
        let f = Fixture::make(Part::Query, 2, Fill::Random, 5);
        let mut want = vec![0f64; f.want.len()];
        let mut mag = vec![0f64; f.want.len()];
        reference(&f, &mut want, &mut mag);
        assert_eq!(want, f.want);
        assert_eq!(mag[0], f.want[0].abs());
        let mut out = vec![0f64; f.errors.len()];
        bounds(&f, &mut out);
        assert_eq!(out, f.errors);
        // the same accumulator and order reproduce the fixture
        let mut simulated = vec![0f64; f.want.len()];
        simulate(&f, Accum::None, rows::Order::Sequential, &mut simulated);
        assert_eq!(simulated, f.want);
    }
}
