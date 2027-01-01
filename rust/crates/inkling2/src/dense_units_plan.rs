//! Host-only planning pieces of Inkling 2 Mini's BF16 dense tensor-unit
//! projections.
//!
//! Port of the pure-host slice of
//! `zig/src/families/inkling2/metal_exl3/dense_units.zig`: the band enum and
//! its row/tile math (`bandFor` `:84`-`:86`, `bandRows` `:88`-`:95`, `tiles`
//! `:97`-`:99`), the shape checks (`check` `:101`-`:105`, `check6` `:107`-`:110`),
//! the call/ABI structures (`DenseArgs` `:23`, `Dense6Args` `:24`, `Call`
//! `:26`, `Call6` `:27`), and the inline walk `:148`-`:174`. The Metal
//! pipeline compilation, `encode`/`encode6` dispatch helpers, buffer bindings
//! and shader source stay unported device paths.
//!
//! Labelled adaptations: the four `single_names`/`fused6_names` Metal symbols
//! are kept for name parity but are not compiled; `Ref`/`Buffers6` device
//! handles are omitted (the host call structs carry the same fields the
//! shader args do). `DenseArgs`/`Dense6Args` are `repr(C)` with upstream's
//! exact field layout and `size_of` 16/32 bytes as pinned by the walk.

/// `dense_units.zig:8  pub const single_names`.
pub const SINGLE_NAMES: [&str; 4] = [
    "tf_ink2_dense_units_1",
    "tf_ink2_dense_units_16",
    "tf_ink2_dense_units_32",
    "tf_ink2_dense_units_64",
];

/// `dense_units.zig:14  pub const fused6_names`.
pub const FUSED6_NAMES: [&str; 4] = [
    "tf_ink2_dense6_units_1",
    "tf_ink2_dense6_units_16",
    "tf_ink2_dense6_units_32",
    "tf_ink2_dense6_units_64",
];

/// Rows per threadgroup band (`dense_units.zig:21  pub const Band`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Band {
    B1 = 0,
    B16 = 1,
    B32 = 2,
    B64 = 3,
}

/// The shader's single-projection argument struct
/// (`dense_units.zig:23  pub const DenseArgs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DenseArgs {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub ldy: u32,
}

/// The shader's fused six-projection argument struct
/// (`dense_units.zig:24  pub const Dense6Args`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Dense6Args {
    pub rows: u32,
    pub k: u32,
    pub nq: u32,
    pub nk: u32,
    pub nv: u32,
    pub nr: u32,
    pub ns: u32,
    pub ng: u32,
}

/// One dense projection call (`dense_units.zig:26  pub const Call`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub ldy: u32,
}

/// One fused six-projection call (`dense_units.zig:27  pub const Call6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call6 {
    pub rows: u32,
    pub k: u32,
    pub nq: u32,
    pub nk: u32,
    pub nv: u32,
    pub nr: u32,
    pub ns: u32,
    pub ng: u32,
}

/// Why a dense call was refused (`dense_units.zig:102`'s `BadDenseShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDenseShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadDenseShape")
    }
}

impl std::error::Error for Error {}

/// The row band a call dispatches with (`dense_units.zig:84  pub fn bandFor`).
#[must_use]
pub fn band_for(rows: u32) -> Band {
    if rows == 1 {
        Band::B1
    } else if rows <= 16 {
        Band::B16
    } else if rows <= 32 {
        Band::B32
    } else {
        Band::B64
    }
}

/// Rows per threadgroup of a band (`dense_units.zig:88  pub fn bandRows`).
#[must_use]
pub fn band_rows(band: Band) -> u32 {
    match band {
        Band::B1 => 1,
        Band::B16 => 16,
        Band::B32 => 32,
        Band::B64 => 64,
    }
}

/// 32-column tiles across `n` (`dense_units.zig:97  pub fn tiles`).
#[must_use]
pub fn tiles(n: u32) -> u32 {
    n.div_ceil(32)
}

/// Single-projection shape gate (`dense_units.zig:101  pub fn check`).
///
/// # Errors
/// [`Error::BadDenseShape`] for zero rows/n/k, a `k` not a multiple of 128,
/// or an explicit `ldy` narrower than `n`.
pub fn check(c: Call) -> Result<(), Error> {
    if c.rows == 0 || c.n == 0 || c.k == 0 || c.k % 128 != 0 {
        return Err(Error::BadDenseShape);
    }
    let ldy = if c.ldy == 0 { c.n } else { c.ldy };
    if ldy < c.n {
        return Err(Error::BadDenseShape);
    }
    Ok(())
}

/// Fused six-projection shape gate (`dense_units.zig:107  pub fn check6`).
///
/// # Errors
/// [`Error::BadDenseShape`] for zero rows or k, a `k` not a multiple of 128,
/// or all six projection widths zero.
pub fn check6(c: Call6) -> Result<(), Error> {
    if c.rows == 0 || c.k == 0 || c.k % 128 != 0 {
        return Err(Error::BadDenseShape);
    }
    if c.nq == 0 && c.nk == 0 && c.nv == 0 && c.nr == 0 && c.ns == 0 && c.ng == 0 {
        return Err(Error::BadDenseShape);
    }
    Ok(())
}

/// The row grid for a banded dispatch (`(rows + band_rows - 1) / band_rows`).
#[must_use]
pub fn row_grid(c: Call, band: Band) -> u32 {
    c.rows.div_ceil(band_rows(band))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dense_units.zig:148  test "dense_units band selection, tile
    /// math, shape validation, and ABI sizes"`.
    #[test]
    fn dense_units_band_selection_tile_math_shape_validation_and_abi_sizes() {
        assert_eq!(Band::B1, band_for(1));
        assert_eq!(Band::B16, band_for(2));
        assert_eq!(Band::B16, band_for(16));
        assert_eq!(Band::B32, band_for(17));
        assert_eq!(Band::B32, band_for(32));
        assert_eq!(Band::B64, band_for(33));
        assert_eq!(Band::B64, band_for(512));
        assert_eq!(1, band_rows(Band::B1));
        assert_eq!(16, band_rows(Band::B16));
        assert_eq!(32, band_rows(Band::B32));
        assert_eq!(64, band_rows(Band::B64));
        assert_eq!(1, tiles(24));
        assert_eq!(1, tiles(32));
        assert_eq!(2, tiles(33));
        assert_eq!(96, tiles(3072));
        check(Call {
            rows: 1,
            n: 24,
            k: 2304,
            ldy: 0,
        })
        .unwrap();
        check(Call {
            rows: 512,
            n: 3072,
            k: 3072,
            ldy: 0,
        })
        .unwrap();
        assert_eq!(
            Err(Error::BadDenseShape),
            check(Call {
                rows: 0,
                n: 24,
                k: 2304,
                ldy: 0
            })
        );
        assert_eq!(
            Err(Error::BadDenseShape),
            check(Call {
                rows: 1,
                n: 0,
                k: 2304,
                ldy: 0
            })
        );
        assert_eq!(
            Err(Error::BadDenseShape),
            check(Call {
                rows: 1,
                n: 24,
                k: 64,
                ldy: 0
            })
        );
        assert_eq!(
            Err(Error::BadDenseShape),
            check(Call {
                rows: 1,
                n: 24,
                k: 2304,
                ldy: 16
            })
        );
        check6(Call6 {
            rows: 1,
            k: 2304,
            nq: 3072,
            nk: 1024,
            nv: 1024,
            nr: 384,
            ns: 24,
            ng: 3072,
        })
        .unwrap();
        assert_eq!(
            Err(Error::BadDenseShape),
            check6(Call6 {
                rows: 1,
                k: 2304,
                nq: 0,
                nk: 0,
                nv: 0,
                nr: 0,
                ns: 0,
                ng: 0,
            })
        );
        assert_eq!(16, std::mem::size_of::<DenseArgs>());
        assert_eq!(32, std::mem::size_of::<Dense6Args>());
    }

    /// Port-added: the dispatch row-grid math and remaining refusals.
    #[test]
    fn dense_units_row_grids_and_remaining_refusals() {
        let c = Call {
            rows: 17,
            n: 33,
            k: 128,
            ldy: 64,
        };
        check(c).unwrap();
        assert_eq!(Band::B32, band_for(c.rows));
        assert_eq!(1, row_grid(c, band_for(c.rows)));
        assert_eq!(1, row_grid(Call { rows: 33, ..c }, band_for(33)));
        assert_eq!(2, row_grid(Call { rows: 65, ..c }, band_for(65)));
        assert_eq!(1, row_grid(Call { rows: 1, ..c }, band_for(1)));
        assert_eq!(1, row_grid(Call { rows: 16, ..c }, band_for(16)));
        assert_eq!(
            Err(Error::BadDenseShape),
            check(Call {
                rows: 1,
                n: 24,
                k: 0,
                ldy: 0
            })
        );
        assert_eq!(
            Err(Error::BadDenseShape),
            check6(Call6 {
                rows: 0,
                k: 128,
                nq: 1,
                nk: 0,
                nv: 0,
                nr: 0,
                ns: 0,
                ng: 0
            })
        );
        assert_eq!(
            Err(Error::BadDenseShape),
            check6(Call6 {
                rows: 1,
                k: 127,
                nq: 1,
                nk: 0,
                nv: 0,
                nr: 0,
                ns: 0,
                ng: 0
            })
        );
        assert_eq!(SINGLE_NAMES[3], "tf_ink2_dense_units_64");
        assert_eq!(FUSED6_NAMES[0], "tf_ink2_dense6_units_1");
    }
}
