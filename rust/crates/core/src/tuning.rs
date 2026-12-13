//! The registry's costs per GPU, read at build time from a backend's `.zon`
//! files; no autotuning, so ranks agree.
//!
//! Port of `zig/src/core/tuning.zig` (94 lines), the runtime half. Zig's
//! `comptime build` reflects over a `.zon` document at compile time, which
//! Rust has no counterpart for, so the table is constructed directly (a
//! build script would generate it); `build` and `stray` are not ported.

/// One entry's cost and the products it takes (the file's header says what
/// each field means).
///
/// Upstream: `tuning.zig:6  pub const Row`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row<'r> {
    pub id: &'r str,
    pub cost: f32,
    pub rows: u32,
    pub rows_matrix: u32,
    pub min_rows: u32,
    pub items: u32,
    /// The most pairs a routed plan holds per item: more than
    /// `pairs_per_item * items` is refused (0: any).
    pub pairs_per_item: f32,
    /// A routed prompt item of at most this many rows takes its kernel's
    /// K-parallel passes (0: none does).
    pub few_rows: u32,
    /// The most bits a weight code holds (0: any); a bound that is no code
    /// width takes no product.
    pub max_bits: u8,
    pub plain: bool,
    pub routed: bool,
}

impl<'r> Default for Row<'r> {
    fn default() -> Row<'r> {
        Row {
            id: "",
            cost: 0.0,
            rows: 0,
            rows_matrix: 0,
            min_rows: 0,
            items: 0,
            pairs_per_item: 0.0,
            few_rows: 0,
            max_bits: 0,
            // Upstream's field defaults.
            plain: true,
            routed: true,
        }
    }
}

/// A backend's rows for one gfx.
///
/// Upstream: `tuning.zig:23  pub const Table`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table<'t> {
    pub gfx: &'t str,
    pub rows: &'t [Row<'t>],
}

/// The widths a format's codes come in.
///
/// Upstream: `tuning.zig:26  pub const widths`.
pub const WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];

/// Whether `max_bits` is a bound a row may carry: 0 for any width, or a
/// width the codes come in.
///
/// Upstream: `tuning.zig:60  pub fn widthBound`.
pub fn width_bound(max_bits: u8) -> bool {
    max_bits == 0 || WIDTHS.contains(&max_bits)
}

/// The row an entry id names.
///
/// Upstream: `tuning.zig:64  pub fn find`.
pub fn find<'t>(t: &Table<'t>, id: &str) -> Option<Row<'t>> {
    t.rows.iter().copied().find(|r| r.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tuning.zig:69  test "a table is found by an entry's id"`.
    #[test]
    fn a_table_is_found_by_an_entrys_id() {
        let rows = [
            Row {
                id: "a",
                cost: 1.0,
                ..Row::default()
            },
            Row {
                id: "b",
                cost: 2.0,
                rows: 8,
                ..Row::default()
            },
        ];
        let t = Table {
            gfx: "toy",
            rows: &rows,
        };
        assert_eq!(find(&t, "b").expect("b").rows, 8);
        assert!(find(&t, "c").is_none());
        let defaults = Row::default();
        assert!(defaults.plain && defaults.routed);
    }

    /// Upstream: `tuning.zig:84  test "a width bound that is no code width is
    /// told apart, so a table that writes one stops the build instead of
    /// taking nothing"`.
    #[test]
    fn a_width_bound_that_is_no_code_width_is_told_apart() {
        assert!(width_bound(0));
        for bits in WIDTHS {
            assert!(width_bound(bits));
        }
        for bits in [1u8, 7, 9, 255] {
            assert!(!width_bound(bits));
        }
    }
}
