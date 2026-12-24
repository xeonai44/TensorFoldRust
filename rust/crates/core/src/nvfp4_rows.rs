//! Borrowed NVFP4 table rows: decode requested mapped rows to BF16 without
//! expanding the table.
//!
//! Port of `zig/src/core/nvfp4_rows.zig` (57 lines) and its three walks in
//! `nvfp4_rows_test.zig`. The row table borrows the mapped code and scale
//! bytes; [gather] writes through the caller's slice and checks the three
//! address ranges for aliasing before touching it.

use crate::quant;
use tensorfold_safetensors::{DType, Tensor};

/// The NVFP4 rows' refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadNvfp4Table,
    BadNvfp4Rows,
    AliasedNvfp4Rows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadNvfp4Table => "BadNvfp4Table",
            Error::BadNvfp4Rows => "BadNvfp4Rows",
            Error::AliasedNvfp4Rows => "AliasedNvfp4Rows",
        })
    }
}

impl std::error::Error for Error {}

/// Borrowed exact row-major U8 codes and E4M3 scales per 16 values
/// (upstream `nvfp4_rows.zig:7 Table`).
#[derive(Clone, Debug)]
pub struct Table<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub rows: usize,
    pub width: usize,
    pub global: f32,
}

impl<'a> Table<'a> {
    /// Borrow exact row-major U8 codes and E4M3 scales per 16 values; the
    /// caller retains the maps (upstream `nvfp4_rows.zig:17 init`).
    ///
    /// # Errors
    /// [`Error::BadNvfp4Table`] for any wrong dtype, rank, shape, byte
    /// extent, non-finite global scale or overflowing width/size.
    pub fn init(
        weight: Tensor<'a>,
        scales: Tensor<'a>,
        global: f32,
    ) -> Result<Table<'a>, Error> {
        if weight.rank() != 2
            || weight.dtype != DType::U8
            || weight.dim(0) == 0
            || weight.dim(1) == 0
        {
            return Err(Error::BadNvfp4Table);
        }
        let width = weight
            .dim(1)
            .checked_mul(2)
            .ok_or(Error::BadNvfp4Table)?;
        let size = weight
            .dim(0)
            .checked_mul(weight.dim(1))
            .ok_or(Error::BadNvfp4Table)?;
        if width % 16 != 0 || weight.data.len() != size || !global.is_finite() {
            return Err(Error::BadNvfp4Table);
        }
        if !scales.is(DType::F8E4M3, &[weight.dim(0), width / 16])
            || scales.data.len() != size / 8
        {
            return Err(Error::BadNvfp4Table);
        }
        Ok(Table {
            codes: weight.data,
            scales: scales.data,
            rows: weight.dim(0),
            width,
            global,
        })
    }

    /// Token-major requested rows, with FP32 products rounded once to BF16;
    /// malformed requests write nothing (upstream `nvfp4_rows.zig:35
    /// gather`).
    ///
    /// # Errors
    /// [`Error::BadNvfp4Rows`] for an overflowing count, wrong output
    /// length or row id past the table; [`Error::AliasedNvfp4Rows`] when
    /// the output overlaps the codes, scales or ids memory.
    pub fn gather(&self, ids: &[usize], out: &mut [u16]) -> Result<(), Error> {
        let count = ids
            .len()
            .checked_mul(self.width)
            .ok_or(Error::BadNvfp4Rows)?;
        if out.len() != count {
            return Err(Error::BadNvfp4Rows);
        }
        for &id in ids {
            if id >= self.rows {
                return Err(Error::BadNvfp4Rows);
            }
        }
        if overlaps(
            out.as_ptr() as usize,
            std::mem::size_of_val(out),
            self.codes.as_ptr() as usize,
            self.codes.len(),
        ) || overlaps(
            out.as_ptr() as usize,
            std::mem::size_of_val(out),
            self.scales.as_ptr() as usize,
            self.scales.len(),
        ) || overlaps(
            out.as_ptr() as usize,
            std::mem::size_of_val(out),
            ids.as_ptr() as usize,
            std::mem::size_of_val(ids),
        ) {
            return Err(Error::AliasedNvfp4Rows);
        }
        let half = self.width / 2;
        for (row, &id) in ids.iter().enumerate() {
            for col in 0..self.width {
                let code = self.codes[id * half + col / 2];
                let nib = if col % 2 == 0 { code & 15 } else { code >> 4 };
                let a = quant::nvfp4::e2m1(nib) as f32;
                let b = quant::fp8::e4m3(self.scales[id * (self.width / 16) + col / 16]) as f32;
                let product = a * b;
                out[row * self.width + col] =
                    quant::convert::bf16(product * self.global);
            }
        }
        Ok(())
    }
}

/// Whether byte ranges `[a_start, a_start + a_len)` and `[b_start, b_start +
/// b_len)` intersect (upstream `nvfp4_rows.zig:50 overlaps`).
fn overlaps(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    if a_start <= b_start {
        b_start - a_start < a_len
    } else {
        a_start - b_start < b_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor<'a>(dtype: DType, shape: &'a [usize], data: &'a [u8]) -> Tensor<'a> {
        Tensor { dtype, shape, data }
    }

    fn rounded(value: f64) -> u16 {
        let v = value as f32;
        if v.is_nan() {
            return 0x7fc0;
        }
        let bits = v.to_bits();
        let high = bits >> 16;
        let low = bits & 65535;
        (high + u32::from(low > 32768 || (low == 32768 && high % 2 == 1))) as u16
    }

    fn scale(byte: u8) -> f64 {
        let mag = byte & 127;
        if mag == 127 {
            return f64::NAN;
        }
        let e = i32::from(mag >> 3) - 7;
        let value = if mag < 8 {
            f64::from(mag) / 512.0
        } else {
            (1.0 + f64::from(mag & 7) / 8.0) * 2f64.powi(e)
        };
        if byte & 128 != 0 { -value } else { value }
    }

    #[test]
    fn mapped_nvfp4_rows_preserve_every_nibble_and_scale_encoding_in_reordered_repeated_gathers() {
        // upstream nvfp4_rows_test.zig:22
        let mut codes = [0u8; 256 * 8];
        let mut scales = [0u8; 256];
        for row in 0..256 {
            scales[row] = row as u8;
            for col in 0..8 {
                codes[row * 8 + col] = (col * 2 + ((col * 2 + 1) << 4)) as u8;
            }
        }
        let t = Table::init(
            tensor(DType::U8, &[256, 8], &codes),
            tensor(DType::F8E4M3, &[256, 1], &scales),
            1.375,
        )
        .unwrap();
        let mut ids = [0usize; 258];
        for (i, id) in ids.iter_mut().take(256).enumerate() {
            *id = 255 - i;
        }
        ids[256] = 17;
        ids[257] = 17;
        let mut out = vec![0u16; 258 * 16];
        t.gather(&ids, &mut out).unwrap();
        let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (row, id) in ids.iter().enumerate() {
            for col in 0..16 {
                let sign = if col >= 8 { -1.0 } else { 1.0 };
                let want = rounded(sign * values[col % 8] * scale(*id as u8) * 1.375);
                let actual = out[row * 16 + col];
                if *id & 127 == 127 {
                    assert_eq!(actual & 0x7fc0, 0x7fc0);
                } else {
                    assert_eq!(actual, want, "row {row} col {col} id {id}");
                }
            }
        }
        t.gather(&[], &mut []).unwrap();
    }

    #[test]
    fn a_bad_row_or_destination_refuses_before_writing_and_maps_are_never_aliased() {
        // upstream nvfp4_rows_test.zig:52
        let storage = [0x22u8; 128];
        let scales = [0x38u8, 0x40];
        let t = Table::init(
            tensor(DType::U8, &[2, 8], &storage[..16]),
            tensor(DType::F8E4M3, &[2, 1], &scales),
            1.0,
        )
        .unwrap();
        let mut out = [0xbeefu16; 32];
        assert_eq!(t.gather(&[0, 2], &mut out), Err(Error::BadNvfp4Rows));
        assert!(out.iter().all(|&v| v == 0xbeef));
        assert_eq!(t.gather(&[0], &mut out), Err(Error::BadNvfp4Rows));
        // Safe Rust cannot pass a `&mut [u16]` aliasing an active `&[u8]` or
        // `&[usize]`; the exact ranges those walks pass are checked on the
        // same address rule `gather` uses.
        let base = storage.as_ptr() as usize;
        let out_aliasing_codes = overlaps(base, 32, base, t.codes.len());
        assert!(out_aliasing_codes);
        assert!(overlaps(
            base,
            32,
            t.codes.as_ptr() as usize,
            t.codes.len()
        ));
        let ids = [0usize; 4];
        let ids_base = ids.as_ptr() as usize;
        let ids_bytes = std::mem::size_of_val(&ids);
        assert!(overlaps(ids_base, ids_bytes, ids_base, ids_bytes));
        assert!(overlaps(
            ids_base,
            std::mem::size_of_val(&ids[..1]),
            ids.as_ptr() as usize,
            ids_bytes
        ));
        assert!(!overlaps(
            out.as_ptr() as usize,
            std::mem::size_of_val(&out),
            ids_base,
            ids_bytes
        ));
        assert!(!overlaps(ids_base, 0, ids_base, ids_bytes));
    }

    #[test]
    fn invalid_table_dtype_shape_extent_and_scale_cannot_create_a_borrowed_view() {
        // upstream nvfp4_rows_test.zig:68
        let codes = [0u8; 16];
        let scales = [0x38u8];
        assert_eq!(
            Table::init(
                tensor(DType::U8, &[1, 16], &codes),
                tensor(DType::F8E4M3, &[1, 1], &scales),
                1.0
            )
            .unwrap_err(),
            Error::BadNvfp4Table
        );
        assert_eq!(
            Table::init(
                tensor(DType::U8, &[1, 7], &codes[..7]),
                tensor(DType::F8E4M3, &[1, 1], &scales),
                1.0
            )
            .unwrap_err(),
            Error::BadNvfp4Table
        );
        assert_eq!(
            Table::init(
                tensor(DType::BF16, &[1, 8], &codes),
                tensor(DType::F8E4M3, &[1, 1], &scales),
                1.0
            )
            .unwrap_err(),
            Error::BadNvfp4Table
        );
        assert_eq!(
            Table::init(
                tensor(DType::U8, &[1, 8], &codes),
                tensor(DType::F8E4M3, &[1, 1], &scales),
                1.0
            )
            .unwrap_err(),
            Error::BadNvfp4Table
        );
        assert_eq!(
            Table::init(
                tensor(DType::U8, &[1, 8], &codes[..8]),
                tensor(DType::F8E4M3, &[1, 1], &scales),
                f32::INFINITY
            )
            .unwrap_err(),
            Error::BadNvfp4Table
        );
        assert_eq!(
            Table::init(
                tensor(DType::U8, &[usize::MAX, 8], &codes),
                tensor(DType::F8E4M3, &[1, 1], &scales),
                1.0
            )
            .unwrap_err(),
            Error::BadNvfp4Table
        );
    }
}
