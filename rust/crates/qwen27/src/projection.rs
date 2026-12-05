//! Core lane NT32 packing and fixed member K split, independent of active
//! rows.
//!
//! Port of `zig/src/families/qwen27/projection.zig` (112 lines) — the split
//! tables and the packing math; the GPU prepare rides the Metal tranches
//! (the packing walk's byte layout is pinned here host-side).

/// Why a projection refused (upstream projection.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadProjectionShape,
    BadAffineMetadata,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadProjectionShape => "the projection's shape is wrong",
            Error::BadAffineMetadata => "the projection's affine metadata is wrong",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The K split for an [n, k] lane projection: doubling while the tiles stay
/// under 1024 and the K slices keep 8+ groups each (upstream projection.zig:12
/// split).
pub fn split(n: usize, k: usize) -> Result<u32, Error> {
    if n == 0 || k == 0 || n % 4 != 0 || k % 64 != 0 {
        return Err(Error::BadProjectionShape);
    }
    let mut slices: u32 = 1;
    loop {
        if slices >= 8 {
            break;
        }
        let tiles = n.div_ceil(32) * slices as usize;
        let groups = k / 64 / (2 * slices as usize);
        if tiles >= 1024 || groups < 8 {
            break;
        }
        slices *= 2;
    }
    Ok(slices)
}

/// K splits fastest for the reg kernel on an M5: an equal-precision reorder
/// of the fp32 slice sums (upstream projection.zig:19  m5Split; the GPU
/// prepare reads it once the Metal tranches land).
#[allow(dead_code)]
pub(crate) fn m5_split(n: usize, k: usize) -> Option<u32> {
    const TABLE: [(usize, usize, u32); 5] = [
        (10240, 5120, 2),
        (6240, 5120, 2),
        (5120, 6144, 4),
        (2048, 5120, 4),
        (5120, 17408, 4),
    ];
    TABLE.iter().find(|t| t.0 == n && t.1 == k).map(|t| t.2)
}

/// Prompt-row K splits fastest at 128 rows on an M5; prompt rows may differ
/// in bits from decoded rows (upstream projection.zig:27  promptSplit).
pub fn prompt_split(n: usize, k: usize) -> Option<u32> {
    const TABLE: [(usize, usize, u32); 5] = [
        (34816, 5120, 1),
        (10240, 5120, 1),
        (5120, 17408, 2),
        (5120, 6144, 2),
        (12288, 5120, 2),
    ];
    TABLE.iter().find(|t| t.0 == n && t.1 == k).map(|t| t.2)
}

/// The NT32 packing walk's destination index (upstream projection.zig:87's
/// `to` arithmetic): the tile-major group layout the lane kernels read.
pub fn packed_index(base: usize, r: usize, tile: usize, k: usize, g: usize) -> usize {
    ((base + r) / tile * (k / 64) + g) * tile * 8 + ((base + r) % tile) * 8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stacked gate-up keeps the member K split rather than recomputing it
    /// from the stacked width (upstream's test).
    #[test]
    fn the_split_pins() {
        assert_eq!(2, split(17408, 5120).unwrap());
        assert_eq!(1, split(34816, 5120).unwrap());
        assert_eq!(8, split(48, 5120).unwrap());
        assert_eq!(8, split(6144, 5120).unwrap());
        assert_eq!(8, split(5120, 17408).unwrap());
    }

    /// The M5 and prompt tables' entries resolve, the misses fall through.
    #[test]
    fn the_split_tables_pin() {
        assert_eq!(Some(4), m5_split(5120, 6144));
        assert_eq!(None, m5_split(48, 5120));
        assert_eq!(Some(1), prompt_split(34816, 5120));
        assert_eq!(Some(2), prompt_split(5120, 17408));
        assert_eq!(None, prompt_split(48, 5120));
    }

    /// The packing walk's destination index (the tile-major group layout).
    #[test]
    fn the_packed_index_pins() {
        // member 0's row 0 group 0 lands at 0
        assert_eq!(0, packed_index(0, 0, 32, 5120, 0));
        // row 1 group 0: the row offset inside the tile
        assert_eq!(8, packed_index(0, 1, 32, 5120, 0));
        // group 1 shifts a whole tile-row of groups
        assert_eq!(32 * 8, packed_index(0, 0, 32, 5120, 1));
        // the next member's rows continue after the tile's 32 rows
        assert_eq!((5120 / 64) * 32 * 8 + 8, packed_index(32, 1, 32, 5120, 0));
    }
}
