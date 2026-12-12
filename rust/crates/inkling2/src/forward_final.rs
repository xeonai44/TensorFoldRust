//! The unchanged final normalization, feature capture and last-row
//! unembedding geometry.
//!
//! Port of `zig/src/families/inkling2/metal/forward_final.zig` (13 lines).

/// The final stage's row geometry.
///
/// Upstream: `forward_final.zig:3  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub work_rows: usize,
    pub logits_rows: usize,
    pub logits_row: usize,
    pub capture_rows: usize,
}

/// The geometry for a forward over `rows` rows: every row is worked when
/// `all` or `taps`, every row produces logits when `all`, only the last row's
/// unembedding is read when `taps` alone is set, and the capture span follows
/// `taps`.
///
/// Upstream: `forward_final.zig:5  pub fn plan`.
///
/// # Panics
/// When `rows` is zero. Upstream asserts the same in debug builds; the port
/// keeps the check in every profile.
pub fn plan(rows: usize, all: bool, taps: bool) -> Plan {
    assert!(rows > 0, "rows must be nonzero: {rows}");
    Plan {
        work_rows: if all || taps { rows } else { 1 },
        logits_rows: if all { rows } else { 1 },
        logits_row: if !all && taps { rows - 1 } else { 0 },
        capture_rows: if taps { rows } else { 0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the four flag combinations and the
    /// zero-rows assertion.
    #[test]
    fn the_geometry_follows_the_all_and_taps_flags() {
        let plain = Plan {
            work_rows: 1,
            logits_rows: 1,
            logits_row: 0,
            capture_rows: 0,
        };
        assert_eq!(plan(5, false, false), plain);

        assert_eq!(
            plan(5, true, false),
            Plan {
                work_rows: 5,
                logits_rows: 5,
                ..plain
            }
        );
        assert_eq!(
            plan(5, false, true),
            Plan {
                work_rows: 5,
                logits_row: 4,
                capture_rows: 5,
                ..plain
            }
        );
        assert_eq!(
            plan(5, true, true),
            Plan {
                work_rows: 5,
                logits_rows: 5,
                capture_rows: 5,
                ..plain
            }
        );
    }

    #[test]
    #[should_panic(expected = "rows must be nonzero: 0")]
    fn zero_rows_is_refused() {
        plan(0, true, true);
    }
}
