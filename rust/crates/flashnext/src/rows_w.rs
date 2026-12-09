//! The row kernels' widths on the host: what one lane step reads, the outputs
//! a simdgroup takes, the nibble conversion and the block sums' bytes.
//!
//! Port of `zig/src/families/flashnext/rows_w.zig`'s pure geometry. The
//! product over device buffers, the pipeline cache, the source and the encode
//! wait on the Metal runtime.

/// Values a lane step reads from one row (rows_w.zig:42 vpt).
pub fn vpt(bits: u8) -> usize {
    if bits == 6 || bits == 8 { 8 } else { 16 }
}

/// Outputs a simdgroup: 4, else the largest of 2 and 1 that divides n -- a
/// row's bits never depend on it (rows_w.zig:47 rps).
pub fn rps(n: usize) -> u8 {
    if n % 4 == 0 {
        4
    } else if n % 2 == 0 {
        2
    } else {
        1
    }
}

/// Outputs a simdgroup at 8 values a lane step (6 and 8 bits): 2 keeps more
/// simdgroups in flight with the same sums (rows_w.zig:52 rps2).
pub fn rps2(n: usize) -> u8 {
    if n % 2 == 0 { 2 } else { 1 }
}

/// How 4-bit dots make nibbles at `rows` rows: converts at one row, then half
/// (M3 to M5) or the exponent trick (M1, M2) (rows_w.zig:57 nib).
pub fn nib(generation: u32, rows: usize) -> u8 {
    if rows < 2 {
        return 0;
    }
    if generation >= 15 { 1 } else { 2 }
}

/// Bytes of block sums the MMA twin needs at `rows` rows of k inputs, scratch
/// the caller owns (rows_w.zig:116 sumsBytes).
pub fn sums_bytes(k: usize, bits: u8, rows: usize) -> usize {
    rows * (k / vpt(bits)) * 4
}

#[cfg(test)]
mod tests {
    use super::*;

    // rows_w.zig carries no test file; these pin the geometry.

    #[test]
    fn a_lane_step_reads_eight_values_at_six_and_eight_bits_and_sixteen_else() {
        for bits in [6u8, 8] {
            assert_eq!(vpt(bits), 8, "bits {bits}");
        }
        for bits in [2u8, 3, 4, 5] {
            assert_eq!(vpt(bits), 16, "bits {bits}");
        }
    }

    #[test]
    fn a_simdgroup_takes_the_largest_of_four_two_one_dividing_n() {
        assert_eq!(rps(128), 4);
        assert_eq!(rps(4), 4);
        assert_eq!(rps(6), 2);
        assert_eq!(rps(2), 2);
        assert_eq!(rps(3), 1);
        assert_eq!(rps2(8), 2);
        assert_eq!(rps2(7), 1);
    }

    #[test]
    fn nibbles_convert_only_from_two_rows_and_halve_on_newer_generations() {
        assert_eq!(nib(20, 1), 0);
        assert_eq!(nib(20, 2), 1);
        assert_eq!(nib(15, 2), 1);
        assert_eq!(nib(14, 2), 2);
        assert_eq!(nib(0, 32), 2);
    }

    #[test]
    fn the_block_sums_are_one_word_a_group_a_row() {
        assert_eq!(sums_bytes(64, 4, 2), 2 * 4 * 4);
        assert_eq!(sums_bytes(64, 6, 2), 2 * 8 * 4);
    }
}
