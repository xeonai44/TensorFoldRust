//! Inkling 2 Metal prompt chunk rows: main's 256 unless TF_INK2_PREFILL_1024=1;
//! buffers hold 1024.
//!
//! Port of `zig/src/families/inkling2/metal/prefill_rows.zig` (18 lines).

/// The environment variable that opts into the wide chunk.
///
/// Upstream: `prefill_rows.zig:4  pub const env`.
pub const ENV: &str = "TF_INK2_PREFILL_1024";

/// Main's chunk and prompt-cache grid.
///
/// Upstream: `prefill_rows.zig:6  pub const default_rows`.
pub const DEFAULT_ROWS: u32 = 256;

/// The scratch capacity and the opt-in chunk.
///
/// Upstream: `prefill_rows.zig:8  pub const wide_rows`.
pub const WIDE_ROWS: u32 = 1024;

/// The chunk rows: the wide capacity when opted in, main's grid otherwise.
///
/// Upstream: `prefill_rows.zig:10  pub fn step`.
pub fn step(wide: bool) -> u32 {
    if wide { WIDE_ROWS } else { DEFAULT_ROWS }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors prefill_rows.zig:14: unset keeps main's 256-row chunk, the
    /// opt-in takes the 1024-row capacity, and the capacity is a multiple of
    /// the default.
    #[test]
    fn the_opt_in_takes_the_wide_capacity() {
        assert_eq!(step(false), 256);
        assert_eq!(step(true), 1024);
        const { assert!(DEFAULT_ROWS <= WIDE_ROWS && WIDE_ROWS % DEFAULT_ROWS == 0) };
    }
}
