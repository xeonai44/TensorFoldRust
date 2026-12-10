//! PLE gates, convolution outputs and kept tails use one independent formula
//! at the native launch boundary.
//!
//! Port of `zig/src/families/qwen4/ple_contract.zig`'s host half (the `Case`
//! kernel and backend rig are the device half).

use crate::config::{self, Config};
use crate::fields::Problem;
use crate::ple_reference::{Fixture, Shape};
use tensorfold_core::contract::{Accum, rows};

pub use crate::ple_control_source::Control;
pub use crate::ple_reference::Part;

/// Whether the case can serve this shape: one to 128 rows of either the PLE
/// (256 hidden, 2 streams) or the projection (5120, 4) geometry
/// (ple_contract.zig:47).
pub fn admits(rows: usize, n: usize, k: usize) -> bool {
    !(rows == 0 || rows > 128) && ((n == 256 && k == 2) || (n == 5120 && k == 4))
}

/// The tiny dense config with the reference shape's fields
/// (ple_contract.zig:79 configuration).
///
/// # Errors
/// The config parse's refusal.
pub fn configuration(shape: Shape) -> Result<Config, config::ConfigError> {
    let mut problem = Problem::new();
    let mut config = config::parse(
        include_str!("../tests/fixtures/tiny-dense.json").as_bytes(),
        &mut problem,
    )?;
    config.hidden = shape.hidden;
    config.streams = shape.streams;
    config.ple_conv = shape.taps;
    config.ngram = shape.dilation;
    config.eps = shape.eps;
    Ok(config)
}

/// The reference values and their magnitudes (ple_contract.zig:63
/// reference).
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

/// The reference's error bound (ple_contract.zig:67 bounds).
///
/// # Panics
/// When `out` is not the fixture's row count.
pub fn bounds(f: &Fixture, out: &mut [f64]) {
    assert_eq!(out.len(), f.error_bound.len());
    out.copy_from_slice(&f.error_bound);
}

/// The reference computed at another accumulator and order
/// (ple_contract.zig:70 simulate).
///
/// # Errors
/// The reference computation's own refusal.
pub fn simulate(
    f: &Fixture,
    acc: Accum,
    order: rows::Order,
    out: &mut [f64],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut errors = vec![0f64; out.len()];
    f.compute(acc, order, out, &mut errors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::contract::rows::Fill;

    fn tiny() -> Shape {
        Shape {
            rows: 4,
            hidden: 256,
            streams: 2,
            taps: 4,
            dilation: 3,
            eps: 1e-6,
        }
    }

    /// The case serves the two admitted geometries over one to 128 rows
    /// (ple_contract.zig:47).
    #[test]
    fn the_case_admits_the_two_served_geometries() {
        assert!(admits(1, 256, 2));
        assert!(admits(128, 5120, 4));
        assert!(!admits(0, 256, 2));
        assert!(!admits(129, 256, 2));
        assert!(!admits(2, 256, 4));
        assert!(!admits(2, 5120, 2));
    }

    /// The configuration is the tiny dense one overridden by the reference
    /// shape's fields (ple_contract.zig:79).
    #[test]
    fn the_configuration_carries_the_reference_shape() {
        let c = configuration(tiny()).unwrap();
        assert_eq!(c.hidden, 256);
        assert_eq!(c.streams, 2);
        assert_eq!(c.ple_conv, 4);
        assert_eq!(c.ngram, 3);
        assert_eq!(c.eps, 1e-6);
    }

    /// The values, magnitudes, bounds and a simulation are handed over as the
    /// fixture holds them (ple_contract.zig:63-74).
    #[test]
    fn the_fixture_hands_over_its_values_and_simulation() {
        let f = Fixture::make(tiny(), Part::Output, Fill::Random, 3).unwrap();
        let mut want = vec![0f64; f.want.len()];
        let mut mag = vec![0f64; f.want.len()];
        reference(&f, &mut want, &mut mag);
        assert_eq!(want, f.want);
        assert_eq!(mag[0], f.want[0].abs());
        let mut out = vec![0f64; f.error_bound.len()];
        bounds(&f, &mut out);
        assert_eq!(out, f.error_bound);
        let mut simulated = vec![0f64; f.want.len()];
        simulate(&f, Accum::None, rows::Order::Sequential, &mut simulated).unwrap();
    }
}
