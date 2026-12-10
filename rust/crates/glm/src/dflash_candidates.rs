//! Candidate storage boundaries shared by allocation, gather and host
//! readback.
//!
//! Port of `zig/src/families/glm/dflash_candidates.zig` (10 lines).

/// The device, host and read-back spans of a candidate block
/// (dflash_candidates.zig:2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub device: usize,
    pub host: usize,
    pub read: usize,
}

impl Layout {
    /// One rank's rows of `width` values across `world` ranks, the same span
    /// on the device, the host and the read-back.
    pub fn init(world: usize, rows: usize, width: usize) -> Layout {
        let n = world * rows * width;
        Layout {
            device: n,
            host: n,
            read: n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_three_spans_are_the_same_rank_rows() {
        let l = Layout::init(2, 3, 4);
        assert_eq!(
            l,
            Layout {
                device: 24,
                host: 24,
                read: 24
            }
        );
        // an empty shape is no bytes
        assert_eq!(Layout::init(0, 3, 4), Layout::default());
    }
}
