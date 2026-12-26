//! The kernel registry's costs per GPU, read from the backend's tuning
//! tables; no autotuning, so ranks agree.
//!
//! Port of `zig/src/core/tuning.zig` (93 lines) and `zig/src/hip/tuning/tuning.zig`
//! (73 lines) with the four `.zon` tables copied row for row.

/// One entry's cost and the products it takes.
///
/// Upstream: `core/tuning.zig:7  pub const Row`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub id: &'static str,
    pub cost: f32,
    pub rows: u32,
    /// The most rows when matrix cores take the rows above `rows`.
    pub rows_matrix: u32,
    pub min_rows: u32,
    /// The most items of a routed plan (0: any).
    pub items: u32,
    /// The most pairs a routed plan holds per item (0: any).
    pub pairs_per_item: f32,
    /// A routed prompt item of at most this many rows takes its kernel's K-parallel passes (0: none).
    pub few_rows: u32,
    /// The most bits a weight code holds (0: any); a bound that is no code width takes no product.
    pub max_bits: u8,
    pub plain: bool,
    pub routed: bool,
}

/// Upstream: `core/tuning.zig:23  pub const Table`.
#[derive(Clone, Copy, Debug)]
pub struct Table<'a> {
    pub gfx: &'static str,
    pub rows: &'a [Row],
}

/// The widths a format's codes come in.
///
/// Upstream: `core/tuning.zig:26  pub const widths`.
pub const WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];

/// Whether `max_bits` is a bound a row may carry: 0 for any width, or a
/// width the codes come in.
///
/// Upstream: `core/tuning.zig:68  pub fn widthBound`.
#[must_use]
pub fn width_bound(max_bits: u8) -> bool {
    max_bits == 0 || WIDTHS.contains(&max_bits)
}

/// The first tuned row with `id`, or None.
///
/// Upstream: `core/tuning.zig:72  pub fn find`.
#[must_use]
pub fn find(table: &Table<'_>, id: &str) -> Option<Row> {
    table.rows.iter().copied().find(|r| r.id == id)
}

const ROW_DEFAULT: Row = Row {
    id: "",
    cost: 0.0,
    rows: 0,
    rows_matrix: 0,
    min_rows: 0,
    items: 0,
    pairs_per_item: 0.0,
    few_rows: 0,
    max_bits: 0,
    plain: true,
    routed: true,
};

macro_rules! row {
    ($id:expr, $cost:expr $(, $field:ident = $val:expr)* $(,)?) => {
        Row {
            id: $id,
            cost: $cost,
            $($field: $val,)*
            ..ROW_DEFAULT
        }
    };
}

/// The kernel registry's costs on RDNA2 (fp16 activations, dot2 tiles, no
/// matrix cores).
///
/// Copied byte-identically from `zig/src/hip/tuning/gfx1030.zon`.
pub static GFX1030: Table<'static> = Table {
    gfx: "gfx1030",
    rows: &[
        row!("mlx.project.decode.split", 0.0),
        row!("mlx.project.decode.stream", 1.0, rows = 16),
        row!("mlx.project.decode.row", 2.0),
        row!("mlx.project.decode.lanes", 3.0, rows = 8),
        row!("mlx.project.decode.wide", 4.0, min_rows = 9),
        row!("mlx.project.decode.gemm", 6.0, min_rows = 64),
        row!("mlx.project.decode.block", 7.0, min_rows = 64),
        row!("mlx.project.decode.tiled", 8.0),
        row!("mlx.project.decode.reference", 9.0),
        row!("mlx.group.decode.stream", 1.0, rows = 16),
        row!("mlx.routed.decode.stream", 1.0, rows = 16),
        row!("mlx.routed.decode.row", 2.0),
        row!("mlx.routed.decode.lanes", 3.0, rows = 8),
        row!("mlx.routed.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.routed.decode.block", 7.0, min_rows = 9),
        row!("mlx.routed_act.decode.stream", 1.0, rows = 16),
        row!("mlx.project.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.project.prefill.kp3", 2.0, items = 300, plain = false),
        row!("mlx.project.prefill.kp1", 3.0, rows = 4, items = 410),
        row!("mlx.project.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.project.prefill.gemm", 11.0),
        row!("mlx.project.prefill.block", 12.0),
        row!("mlx.routed.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.routed.prefill.kp3", 2.0, items = 300, plain = false),
        row!("mlx.routed.prefill.kp1", 3.0, rows = 4, items = 410),
        row!("mlx.routed.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.routed.prefill.gemm", 11.0),
        row!("mlx.routed.prefill.block", 12.0),
    ],
};

/// The kernel registry's costs on RDNA3 and RDNA3.5 (bf16 activations,
/// dot2 tiles and the gfx11 matrix cores).
///
/// Copied byte-identically from `zig/src/hip/tuning/gfx1100.zon`.
pub static GFX1100: Table<'static> = Table {
    gfx: "gfx1100",
    rows: &[
        row!("mlx.project.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.project.decode.row", 2.0),
        row!("mlx.project.decode.lanes", 3.0, rows = 8),
        row!("mlx.project.decode.matrix", 5.0, min_rows = 16),
        row!("mlx.project.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.project.decode.block", 7.0, min_rows = 9),
        row!("mlx.group.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.routed.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.routed.decode.row", 2.0),
        row!("mlx.routed.decode.lanes", 3.0, rows = 8),
        row!("mlx.routed.decode.matrix", 5.0, min_rows = 16),
        row!("mlx.routed.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.routed.decode.block", 7.0, min_rows = 9),
        row!("mlx.routed_act.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.project.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.project.prefill.kp3", 2.0, items = 300, plain = false),
        row!("mlx.project.prefill.kp1", 3.0, rows = 4, items = 300),
        row!("mlx.project.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.project.prefill.matrix", 10.0),
        row!("mlx.project.prefill.gemm", 11.0),
        row!("mlx.project.prefill.block", 12.0),
        row!("mlx.routed.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.routed.prefill.kp3", 2.0, items = 300, plain = false),
        row!("mlx.routed.prefill.kp1", 3.0, rows = 4, items = 300),
        row!("mlx.routed.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.routed.prefill.matrix", 10.0),
        row!("mlx.routed.prefill.gemm", 11.0),
        row!("mlx.routed.prefill.block", 12.0),
    ],
};

/// The kernel registry's costs on RDNA3.5 (bf16 activations, dot2 tiles and
/// the gfx11 matrix cores, plus the measured gfx1151 routed item/skew rows).
///
/// Copied byte-identically from `zig/src/hip/tuning/gfx1151.zon`.
pub static GFX1151: Table<'static> = Table {
    gfx: "gfx1151",
    rows: &[
        row!("mlx.project.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.project.decode.row", 2.0),
        row!("mlx.project.decode.lanes", 3.0, rows = 8),
        row!("mlx.project.decode.matrix", 5.0, min_rows = 16),
        row!("mlx.project.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.project.decode.block", 7.0, min_rows = 9),
        row!("mlx.group.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.routed.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.routed.decode.row", 2.0),
        row!("mlx.routed.decode.lanes", 3.0, rows = 8),
        row!("mlx.routed.decode.matrix", 5.0, min_rows = 16),
        row!("mlx.routed.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.routed.decode.block", 7.0, min_rows = 9),
        row!("mlx.routed_act.decode.stream", 1.0, rows = 16, rows_matrix = 15),
        row!("mlx.project.prefill.kp0", 1.0, rows = 1, max_bits = 3, routed = false),
        row!("mlx.project.prefill.kp3", 2.0, rows = 2, items = 300),
        row!("mlx.project.prefill.kp1", 3.0, rows = 4, items = 300),
        row!("mlx.project.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.project.prefill.skew", 9.5),
        row!("mlx.project.prefill.matrix", 10.0),
        row!("mlx.project.prefill.gemm", 11.0),
        row!("mlx.project.prefill.block", 12.0),
        row!("mlx.routed.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.routed.prefill.kp3", 2.0, items = 300, plain = false),
        row!("mlx.routed.prefill.kp1", 3.0, rows = 4, items = 300),
        row!("mlx.routed.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.routed.prefill.item64", 9.0, pairs_per_item = 12.0, few_rows = 8, plain = false),
        row!("mlx.routed.prefill.skew", 9.5),
        row!("mlx.routed.prefill.matrix", 10.0),
        row!("mlx.routed.prefill.gemm", 11.0),
        row!("mlx.routed.prefill.block", 12.0),
    ],
};

/// The kernel registry's costs on RDNA4 (bf16 activations, dot2 tiles and
/// gfx12's matrix-core affine GEMM tiles).
///
/// Copied byte-identically from `zig/src/hip/tuning/gfx1201.zon`.
pub static GFX1201: Table<'static> = Table {
    gfx: "gfx1201",
    rows: &[
        row!("mlx.project.decode.stream", 1.0, rows = 16),
        row!("mlx.project.decode.row", 2.0),
        row!("mlx.project.decode.lanes", 3.0, rows = 8),
        row!("mlx.project.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.project.decode.block", 7.0, min_rows = 9),
        row!("mlx.group.decode.stream", 1.0, rows = 16),
        row!("mlx.routed.decode.stream", 1.0, rows = 16),
        row!("mlx.routed.decode.row", 2.0),
        row!("mlx.routed.decode.lanes", 3.0, rows = 8),
        row!("mlx.routed.decode.gemm", 6.0, min_rows = 9),
        row!("mlx.routed.decode.block", 7.0, min_rows = 9),
        row!("mlx.routed_act.decode.stream", 1.0, rows = 16),
        row!("mlx.project.prefill.rows16", 0.4, rows = 32),
        row!("mlx.project.prefill.rows64", 0.5),
        row!("mlx.project.prefill.matrix12", 0.6),
        row!("mlx.routed.prefill.rows16", 0.4, pairs_per_item = 5.5),
        row!("mlx.routed.prefill.rows32", 0.5, pairs_per_item = 6.3),
        row!("mlx.routed.prefill.rows64", 0.55),
        row!("mlx.routed.prefill.matrix12", 0.6),
        row!("mlx.project.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.project.prefill.kp3", 2.0, items = 300, plain = false),
        row!("mlx.project.prefill.kp1", 3.0, rows = 4, items = 300),
        row!("mlx.project.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.project.prefill.gemm", 11.0),
        row!("mlx.project.prefill.block", 12.0),
        row!("mlx.routed.prefill.kp0", 1.0, rows = 2, routed = false),
        row!("mlx.routed.prefill.kp3", 2.0, items = 507, pairs_per_item = 3.5, plain = false),
        row!("mlx.routed.prefill.kp1", 3.0, rows = 4, items = 300),
        row!("mlx.routed.prefill.kp2", 4.0, rows = 32, routed = false),
        row!("mlx.routed.prefill.gemm", 11.0),
        row!("mlx.routed.prefill.block", 12.0),
    ],
};

/// The fewest rows a prompt's routed plan cuts at the GEMM tile on `chip`:
/// its own table's, None where none sets it.
///
/// Upstream: `hip/tuning/tuning.zig:18  pub fn promptBlockFrom`.
#[must_use]
pub fn prompt_block_from(chip: &str) -> Option<usize> {
    if chip == "gfx1151" {
        Some(33)
    } else {
        None
    }
}

/// The table a gfx generation's caps name.
pub fn table_for_gfx(gfx: &str) -> Option<&'static Table<'static>> {
    match crate::caps::Caps::of(gfx)?.generation {
        crate::caps::Generation::Rdna2 => Some(&GFX1030),
        crate::caps::Generation::Rdna3 => Some(&GFX1100),
        crate::caps::Generation::Rdna3_5 => Some(&GFX1151),
        crate::caps::Generation::Rdna4 => Some(&GFX1201),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `zig/src/hip/tuning/tuning.zig:39  test "only gfx1151 starts a prompt's routed GEMM tile below 64 rows, and only on that chip"`.
    #[test]
    fn only_gfx1151_starts_a_prompt_s_routed_gemm_tile_below_64_rows_and_only_on_that_chip() {
        assert_eq!(Some(33), prompt_block_from("gfx1151"));
        for chip in [
            "gfx1150", "gfx1152", "gfx1153", "gfx1030", "gfx1100", "gfx1101", "gfx1201", "",
        ] {
            assert_eq!(None, prompt_block_from(chip), "{chip:?}");
        }
        assert!(prompt_block_from("gfx1151").unwrap() > 8);
        assert!(prompt_block_from("gfx1151").unwrap() <= 64);
    }

    /// Mirrors `zig/src/hip/tuning/tuning.zig:51  test "only a routed prompt row bounds its pairs per item, by a finite number from 0 to 256"`.
    #[test]
    fn only_a_routed_prompt_row_bounds_its_pairs_per_item_by_a_finite_number_from_0_to_256() {
        for t in [&GFX1030, &GFX1100, &GFX1151, &GFX1201] {
            for r in t.rows {
                assert!(
                    r.pairs_per_item.is_finite()
                        && (0.0..=256.0).contains(&r.pairs_per_item)
                );
                if r.pairs_per_item != 0.0 {
                    assert!(r.id.starts_with("mlx.routed.prefill."), "{}", r.id);
                }
            }
        }
    }

    /// Mirrors `zig/src/hip/tuning/tuning.zig:58  test "only the routed prompt's item tile cuts at few rows, at no more than its K-parallel passes take"`.
    #[test]
    fn only_the_routed_prompt_s_item_tile_cuts_at_few_rows_at_no_more_than_its_k_parallel_passes_take() {
        let most = crate::matrix_item::FEW_ROWS;
        for t in [&GFX1030, &GFX1100, &GFX1151, &GFX1201] {
            for r in t.rows {
                assert!(r.few_rows as usize <= most);
                if r.few_rows != 0 {
                    assert_eq!("mlx.routed.prefill.item64", r.id);
                }
            }
        }
        assert_ne!(find(&GFX1151, "mlx.routed.prefill.item64").unwrap().few_rows, 0);
    }

    /// Mirrors `zig/src/hip/tuning/tuning.zig:66  test "a row's width bound is a width the codes come in"`.
    #[test]
    fn a_row_s_width_bound_is_a_width_the_codes_come_in() {
        for t in [&GFX1030, &GFX1100, &GFX1151, &GFX1201] {
            for r in t.rows {
                if r.max_bits != 0 {
                    assert!(WIDTHS.contains(&r.max_bits), "{}", r.id);
                }
            }
        }
        assert_eq!(3, find(&GFX1151, "mlx.project.prefill.kp0").unwrap().max_bits);
    }

    /// Mirrors `zig/src/hip/tuning/tuning.zig:72  test "the tables name each entry once"`.
    #[test]
    fn the_tables_name_each_entry_once() {
        for t in [&GFX1030, &GFX1100, &GFX1151, &GFX1201] {
            for (i, r) in t.rows.iter().enumerate() {
                for o in &t.rows[i + 1..] {
                    assert_ne!(r.id, o.id, "{}", r.id);
                }
            }
        }
        assert!(find(&GFX1100, "mlx.project.decode.matrix").is_some());
        assert!(find(&GFX1030, "mlx.project.decode.matrix").is_none());
    }
}
