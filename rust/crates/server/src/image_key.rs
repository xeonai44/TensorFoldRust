//! Cache words locate image rows; the core also compares each image's full
//! identity before it reuses a state.
//!
//! Port of `zig/src/server/image_key.zig` (47 lines before its tests).

use tensorfold_engine::Vision;

/// The marker before an image's rows: its identity's low 31 bits, exactly.
///
/// Upstream: `open` (image_key.zig:9).
pub fn open(hash: u64) -> u32 {
    0x8000_0000 | (hash & 0x7fff_ffff) as u32
}

/// The marker after its rows: the next 31 bits, so the two carry the whole
/// identity however few rows it has.
///
/// Upstream: `close` (image_key.zig:14).
pub fn close(hash: u64) -> u32 {
    0x8000_0000 | ((hash >> 31) & 0x7fff_ffff) as u32
}

/// Row `j`'s word is a compact index hint; exact prefix identity is checked
/// by the core's cache_images.
///
/// Upstream: `row` (image_key.zig:19).
pub fn row(hash: u64, j: usize) -> u32 {
    0x8000_0000
        | (tensorfold_core::wyhash::Wyhash::hash(hash, &j.to_le_bytes()) & 0x7fff_ffff) as u32
}

/// A template marker beside an image's token (the token itself is not one):
/// its cache word names that image.
///
/// Upstream: `isMarker` (image_key.zig:24).
pub fn is_marker(v: &dyn Vision, t: u32) -> bool {
    t != v.image_token() && v.markers().contains(&t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the words partition the identity into low/high halves and
    /// keep the high bit set.
    #[test]
    fn cache_words_carry_both_halves_and_rows_have_the_high_bit() {
        let hash = 0x1234_5678_9abc_def0u64 & ((1 << 62) - 1);
        assert_eq!(open(hash) & 0x7fff_ffff, (hash & 0x7fff_ffff) as u32);
        assert_eq!(close(hash) & 0x7fff_ffff, ((hash >> 31) & 0x7fff_ffff) as u32);
        assert!(open(hash) >= 0x8000_0000);
        assert!(close(hash) >= 0x8000_0000);
        assert!(row(hash, 0) >= 0x8000_0000);
        assert_ne!(row(hash, 0), row(hash, 1));
        // little-endian bytes of j match Zig's asBytes(&j) on the LE targets
        assert_eq!(
            row(7, 3),
            0x8000_0000
                | (tensorfold_core::wyhash::Wyhash::hash(7, &3usize.to_le_bytes()) & 0x7fff_ffff)
                    as u32
        );
    }
}
