//! dots.mocr image tower weight row padding: the patch projection's rows as
//! the device holds them.
//!
//! Port of the host row-padding helper `padRows` of
//! `zig/src/families/dots_mocr/cuda_tower_weights.zig:155` (file 260 lines)
//! and the host byte assertions of its tests at `:161` and `:175`.
//! The CUDA loader (`Loader.padded`, `load`) and device uploads stay
//! device-side gaps.

use crate::cuda_tower::PATCH_K;

/// Rows of `k` bf16 values from `src` into rows of [`PATCH_K`] in `dst`, the
/// tail columns zero.
///
/// Upstream: `cuda_tower_weights.zig:155  fn padRows`.
///
/// Labelled adaptation: the upstream slice bounds are a release-mode contract;
/// the port asserts the caller supplied `n` rows of `k` bf16 values in `src`
/// and `n` rows of [`PATCH_K`] bf16 values in `dst`.
pub fn pad_rows(src: &[u8], dst: &mut [u8], n: usize, k: usize) {
    assert!(
        k <= PATCH_K,
        "patch row width {k} exceeds PATCH_K {PATCH_K}"
    );
    let row = k * 2;
    let out_row = PATCH_K * 2;
    assert!(
        src.len() >= n * row,
        "source is {} bytes, needs {}",
        src.len(),
        n * row
    );
    assert!(
        dst.len() >= n * out_row,
        "destination is {} bytes, needs {}",
        dst.len(),
        n * out_row
    );
    dst.fill(0);
    for r in 0..n {
        dst[r * out_row..r * out_row + row].copy_from_slice(&src[r * row..r * row + row]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};
    use crate::cuda_tower::{device_bytes, stored_bytes};

    /// Mirrors `cuda_tower_weights.zig:161` test "dots tower bytes:
    /// 2,524,182,528 stored, 12,288 more on the device for the patch weight's
    /// padded columns" (the stored/device byte sums; the CUDA load itself is a
    /// device gap).
    #[test]
    fn dots_tower_bytes_2524182528_stored_and_12288_more_on_the_device() {
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        let v = c.vision;
        assert_eq!(
            (1536, 4224, 42, 14, 6144),
            (v.hidden, v.intermediate, v.layers, v.patch, v.merged())
        );
        let h: u64 = 1536;
        let m: u64 = 4224;
        let block = 2 * h + 3 * h * h + h * h + 3 * m * h;
        let want =
            (h * 588 + 2 * h + 42 * block + h + 2 * h + 6144 * 6144 + 6144 + h * 6144 + h) * 2;
        assert_eq!(2_524_182_528, want);
        assert_eq!(want, stored_bytes(&c));
        assert_eq!(2_524_194_816, device_bytes(&c).unwrap());
    }

    /// Mirrors `cuda_tower_weights.zig:175` test "the patch weight's rows keep
    /// their values and gain zero columns".
    #[test]
    fn the_patch_weights_rows_keep_their_values_and_gain_zero_columns() {
        let mut src = [0u8; 2 * 3 * 2];
        for (b, i) in src.iter_mut().zip(1u8..) {
            *b = i;
        }
        let mut dst = [0xAAu8; 2 * PATCH_K * 2];
        pad_rows(&src, &mut dst, 2, 3);
        assert_eq!(&src[0..6], &dst[0..6]);
        assert_eq!(&src[6..12], &dst[PATCH_K * 2..PATCH_K * 2 + 6]);
        for &b in &dst[6..PATCH_K * 2] {
            assert_eq!(0, b);
        }
        for &b in &dst[PATCH_K * 2 + 6..] {
            assert_eq!(0, b);
        }
    }

    /// Port-added: zero rows still clear the destination, and a full-width row
    /// copies whole with no tail.
    #[test]
    fn port_added_zero_rows_and_full_width_edges() {
        let mut dst = [0x55u8; 2 * PATCH_K * 2];
        pad_rows(&[], &mut dst, 0, 588);
        assert!(dst.iter().all(|&b| b == 0));

        let src: Vec<u8> = (0..2 * PATCH_K * 2).map(|i| (i % 251) as u8).collect();
        let mut dst = vec![0xAAu8; src.len()];
        pad_rows(&src, &mut dst, 2, PATCH_K);
        assert_eq!(src, dst);
    }
}
