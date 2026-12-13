//! Host repack of Q4 group-64 weights into 32-column tiles for
//! `qmm_q4_tile`; whole vectors and scales move unchanged.
//!
//! Port of `zig/src/vulkan/tile.zig` (104 lines).

/// Columns (outputs) in one tile; one Honeykrisp subgroup, so a lane's
/// 16-byte load sits next to its neighbours'.
///
/// Upstream: `tile.zig:5  pub const columns`.
pub const COLUMNS: usize = 32;
const VECTOR: usize = 16;
const GROUP: usize = 64;

/// Whether a projection can be tiled: nonzero and `k` whole groups (the last
/// tile gets zero columns the kernel never computes).
///
/// Upstream: `tile.zig:10  pub fn fits`.
pub fn fits(n: u64, k: u64) -> bool {
    n != 0 && k != 0 && k % GROUP as u64 == 0
}

/// Columns stored for `n` outputs: rounded up to whole tiles.
///
/// Upstream: `tile.zig:15  pub fn padded`.
pub fn padded(n: usize) -> usize {
    n.div_ceil(COLUMNS) * COLUMNS
}

/// Words (rows of `k/32` vectors) into `[tiles][k/32 vectors][32 lanes]`;
/// `src` is `n * k / 2` bytes, `dst` `padded(n) * k / 2`.
///
/// Upstream: `tile.zig:20  pub fn tileWords`.
///
/// # Panics
/// When the projection does not fit or the slices are the wrong size
/// (upstream asserts; the port keeps the check in every profile).
pub fn tile_words(dst: &mut [u8], src: &[u8], n: usize, k: usize) {
    assert!(
        fits(n as u64, k as u64) && src.len() == n * k / 2 && dst.len() == padded(n) * k / 2,
        "a {n} by {k} projection into {} bytes",
        dst.len()
    );
    dst.fill(0);
    let vectors = k / 32;
    for column in 0..n {
        for j in 0..vectors {
            let from = (column * vectors + j) * VECTOR;
            let to = (((column / COLUMNS) * vectors + j) * COLUMNS + column % COLUMNS) * VECTOR;
            dst[to..][..VECTOR].copy_from_slice(&src[from..][..VECTOR]);
        }
    }
}

/// Scales or biases (rows of `k/64`) into `[tiles][k/64 groups][32 lanes]`;
/// `src` is `n*k/32` bytes, `dst` `padded(n)*k/32`.
///
/// Upstream: `tile.zig:34  pub fn tileParams`.
///
/// # Panics
/// When the projection does not fit or the slices are the wrong size.
pub fn tile_params(dst: &mut [u8], src: &[u8], n: usize, k: usize) {
    assert!(
        fits(n as u64, k as u64) && src.len() == n * k / 32 && dst.len() == padded(n) * k / 32,
        "a {n} by {k} projection into {} bytes",
        dst.len()
    );
    dst.fill(0);
    let groups = k / GROUP;
    for column in 0..n {
        for g in 0..groups {
            let from = (column * groups + g) * 2;
            let to = (((column / COLUMNS) * groups + g) * COLUMNS + column % COLUMNS) * 2;
            dst[to..][..2].copy_from_slice(&src[from..][..2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_sum(bytes: &[u8]) -> u64 {
        bytes.iter().map(|&b| u64::from(b)).sum()
    }

    /// Mirrors tile.zig:55: fits needs whole groups of k, and padded rounds n
    /// up to whole tiles.
    #[test]
    fn fits_needs_whole_groups_and_padded_rounds_up() {
        assert!(fits(32, 64));
        assert!(fits(16, 2048));
        assert!(fits(248320, 2048));
        assert!(!fits(32, 96));
        assert!(!fits(0, 64));
        assert_eq!(padded(1), 32);
        assert_eq!(padded(32), 32);
        assert_eq!(padded(33), 64);
        assert_eq!(padded(248320), 248320);
    }

    /// The shader reads column c, vector j at
    /// `((c / 32) * (k / 32) + j) * 32 + c % 32` vectors; scales likewise per
    /// group. Mirrors tile.zig:68: a tiled vector is the row's vector at the
    /// address the shader computes, padding is zero, and nothing is lost.
    #[test]
    fn a_tiled_vector_lands_where_the_shader_computes() {
        let n = 70;
        let k = 192;
        let mut src = vec![0u8; n * k / 2];
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(2654435761) >> 7 | 1) as u8;
        }
        let mut dst = vec![0u8; padded(n) * k / 2];
        tile_words(&mut dst, &src, n, k);
        for c in 0..n {
            for j in 0..k / 32 {
                let at = (((c / 32) * (k / 32) + j) * 32 + c % 32) * 16;
                assert_eq!(
                    &src[(c * (k / 32) + j) * 16..][..16],
                    &dst[at..][..16],
                    "column {c}, vector {j}"
                );
            }
        }
        assert_eq!(byte_sum(&src), byte_sum(&dst));
        for c in n..padded(n) {
            for j in 0..k / 32 {
                let at = (((c / 32) * (k / 32) + j) * 32 + c % 32) * 16;
                assert_eq!(byte_sum(&dst[at..][..16]), 0);
            }
        }
    }

    /// Mirrors tile.zig:90: tiled scales are the row's scale at the address
    /// the shader computes, padding is zero, and nothing is lost.
    #[test]
    fn tiled_scales_land_where_the_shader_computes() {
        let n = 40;
        let k = 256;
        let mut src = vec![0u8; n * k / 32];
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(40503) >> 3 | 1) as u8;
        }
        let mut dst = vec![0u8; padded(n) * k / 32];
        tile_params(&mut dst, &src, n, k);
        for c in 0..n {
            for g in 0..k / 64 {
                let at = (((c / 32) * (k / 64) + g) * 32 + c % 32) * 2;
                assert_eq!(
                    &src[(c * (k / 64) + g) * 2..][..2],
                    &dst[at..][..2],
                    "column {c}, group {g}"
                );
            }
        }
        assert_eq!(byte_sum(&src), byte_sum(&dst));
    }
}
