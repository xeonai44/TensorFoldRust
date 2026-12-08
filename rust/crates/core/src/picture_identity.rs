//! An image's cache identity for every family: SHA-256 over its bytes,
//! then over that and its patch grid, 62 bits.
//!
//! Port of `zig/src/core/picture/identity.zig` (37 lines; the module
//! lives at `picture/identity.zig` upstream and at the crate root here).

use sha2::{Digest, Sha256};

/// The bits an identity keeps: the server's cache key carries all of them,
/// 31 in each marker around the image's rows.
pub const BITS: u64 = 62;

/// A family's tag and an image's encoded bytes, hashed: what `with_grid`
/// names a prepared grid of (upstream identity.zig:9 ofBytes).
pub fn of_bytes(tag: u64, bytes: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(tag.to_ne_bytes());
    h.update(bytes);
    first(h)
}

/// Those bytes prepared on a `grid` (rows, columns) of patches: one picture
/// at two budgets is two images (upstream identity.zig:15 withGrid).
pub fn with_grid(bytes_id: u64, grid: [u32; 2]) -> u64 {
    let mut h = Sha256::new();
    h.update(bytes_id.to_ne_bytes());
    for g in grid {
        h.update(g.to_ne_bytes());
    }
    first(h) & ((1 << BITS) - 1)
}

/// The digest's first eight bytes, little-endian.
fn first(h: Sha256) -> u64 {
    let d = h.finalize();
    u64::from_le_bytes(d[0..8].try_into().expect("8 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_identity_names_the_bytes_and_the_grid_in_62_bits() {
        // upstream identity.zig:26's test
        let a = with_grid(of_bytes(1, b"abc"), [4, 6]);
        assert_eq!(a, with_grid(of_bytes(1, b"abc"), [4, 6]));
        assert_ne!(a, with_grid(of_bytes(1, b"abd"), [4, 6]));
        assert_ne!(a, with_grid(of_bytes(2, b"abc"), [4, 6])); // another family's tag
        assert_ne!(a, with_grid(of_bytes(1, b"abc"), [6, 4]));
        assert!(a < 1 << BITS);
    }
}
