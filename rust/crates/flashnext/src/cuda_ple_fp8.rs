//! Borrowed FP8 n-gram rows (E4M3 codes times one table scale, rounded once
//! to BF16), and a ModelOpt shard's open.
//!
//! Port of `zig/src/families/flashnext/cuda_ple_fp8.zig` (110 lines): the
//! LUT, borrowed row table and gathering checks are pure host code. The
//! ModelOpt shard open and the PLE Ngram state reader wait for the PLE
//! loader tranche.

use tensorfold_core::quant::{convert, fp8};
use tensorfold_safetensors::DType;

/// The FP8 PLE table refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadFp8Table,
    BadFp8Rows,
    AliasedFp8Rows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadFp8Table => "BadFp8Table",
            Error::BadFp8Rows => "BadFp8Rows",
            Error::AliasedFp8Rows => "AliasedFp8Rows",
        })
    }
}

impl std::error::Error for Error {}

/// A 256-entry BF16 code table for one FP8 table scale.
///
/// Upstream: `cuda_ple_fp8.zig:11  pub const Lut`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lut {
    pub values: [u16; 256],
}

impl Lut {
    /// Upstream: `cuda_ple_fp8.zig:14  pub fn init`.
    pub fn init(scale: f32) -> Result<Lut, Error> {
        if !scale.is_finite() {
            return Err(Error::BadFp8Table);
        }
        let mut lut = Lut { values: [0; 256] };
        for (i, entry) in lut.values.iter_mut().enumerate() {
            let code = i as u8;
            let value = fp8::e4m3(code) as f32;
            *entry = convert::bf16(value * scale);
        }
        Ok(lut)
    }
}

/// Upstream: `cuda_ple_fp8.zig:27  pub fn decodeRow`.
pub fn decode_row(lut: &Lut, codes: &[u8], out: &mut [u16]) {
    debug_assert_eq!(codes.len(), out.len());
    for (code, dst) in codes.iter().zip(out.iter_mut()) {
        *dst = lut.values[usize::from(*code)];
    }
}

/// One borrowed row-major E4M3 weight and the immutable LUT for its scale.
///
/// Upstream: `cuda_ple_fp8.zig:34  pub const Table`.
#[derive(Clone, Copy)]
pub struct Table<'a, 'l> {
    codes: &'a [u8],
    rows: usize,
    width: usize,
    lut: &'l Lut,
}

/// The stored tensor view [`Table::init`] checks (upstream's
/// `core.safetensors.Tensor` subset).
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

impl<'a, 'l> Table<'a, 'l> {
    /// The borrowed row-major codes (upstream `Table.codes`).
    #[must_use]
    pub fn codes(&self) -> &'a [u8] {
        self.codes
    }

    /// The table's row count (upstream `Table.rows`).
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The row width in values (upstream `Table.width`).
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The scale table (upstream `Table.lut`).
    #[must_use]
    pub fn lut(&self) -> &'l Lut {
        self.lut
    }

    /// The caller retains the row-major E4M3 codes and the immutable LUT for
    /// their scale.
    ///
    /// Upstream: `cuda_ple_fp8.zig:44  pub fn init`.
    pub fn init(weight: TensorView<'a>, lut: &'l Lut) -> Result<Table<'a, 'l>, Error> {
        if weight.shape.len() != 2 || weight.dtype != DType::F8E4M3 {
            return Err(Error::BadFp8Table);
        }
        let (rows, width) = (weight.shape[0], weight.shape[1]);
        if rows == 0 || width == 0 {
            return Err(Error::BadFp8Table);
        }
        let size = rows.checked_mul(width).ok_or(Error::BadFp8Table)?;
        if weight.bytes.len() != size {
            return Err(Error::BadFp8Table);
        }
        Ok(Table {
            codes: weight.bytes,
            rows,
            width,
            lut,
        })
    }

    /// Token-major requested rows, with FP32 products rounded once to BF16;
    /// malformed requests write nothing.
    ///
    /// Upstream: `cuda_ple_fp8.zig:56  pub fn gather`.
    pub fn gather(&self, ids: &[usize], out: &mut [u16]) -> Result<(), Error> {
        let count = ids.len().checked_mul(self.width).ok_or(Error::BadFp8Rows)?;
        if out.len() != count || count > usize::MAX / std::mem::size_of::<u16>() {
            return Err(Error::BadFp8Rows);
        }
        for &id in ids {
            if id >= self.rows {
                return Err(Error::BadFp8Rows);
            }
        }
        let out_bytes = std::mem::size_of_val(out);
        let out_ptr = out.as_ptr() as usize;
        if overlaps(out_ptr, out_bytes, self.codes.as_ptr() as usize, self.codes.len())
            || overlaps(
                out_ptr,
                out_bytes,
                ids.as_ptr() as usize,
                std::mem::size_of_val(ids),
            )
            || overlaps(
                out_ptr,
                out_bytes,
                self.lut.values.as_ptr() as usize,
                std::mem::size_of_val(&self.lut.values),
            )
        {
            return Err(Error::AliasedFp8Rows);
        }
        for (row, &id) in ids.iter().enumerate() {
            decode_row(
                self.lut,
                &self.codes[id * self.width..][..self.width],
                &mut out[row * self.width..][..self.width],
            );
        }
        Ok(())
    }
}

fn overlaps(a: usize, a_len: usize, b: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    if a <= b {
        b - a < a_len
    } else {
        a - b < b_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor<'a>(
        dtype: DType,
        rows: usize,
        cols: usize,
        bytes: &'a [u8],
        shape: &'a [usize; 2],
    ) -> TensorView<'a> {
        let _ = (rows, cols);
        TensorView {
            dtype,
            shape,
            bytes,
        }
    }

    fn e4m3(byte: u8) -> f64 {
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

    fn rounded(value: f64) -> u16 {
        let v = value as f32;
        let bits = v.to_bits();
        let high = bits >> 16;
        let low = bits & 65535;
        (high + u32::from(low > 32768 || (low == 32768 && high % 2 == 1))) as u16
    }

    fn expect_value(code: u8, scale: f32, actual: u16) {
        if code & 127 == 127 {
            assert_eq!(actual & 0x7fc0, 0x7fc0);
        } else {
            assert_eq!(rounded(e4m3(code) * f64::from(scale)), actual);
        }
    }

    /// Upstream: `cuda_ple_fp8_test.zig:43`.
    #[test]
    fn fp8_lut_all_256_codes_match_the_old_scalar_bf16_bits_at_finite_scales() {
        let mut codes = [0u8; 256];
        for (i, code) in codes.iter_mut().enumerate() {
            *code = i as u8;
        }
        let scales = [
            1.0f32,
            -1.0,
            0.0,
            f32::from_bits(0x8000_0000),
            f32::from_bits(0xBE53_0000),
            0.37123456,
            f32::from_bits(0x3F80_8000),
            f32::from_bits(1),
            f32::MAX,
        ];
        for scale in scales {
            let lut = Lut::init(scale).unwrap();
            let shape = [1usize, codes.len()];
            let table = Table::init(tensor(DType::F8E4M3, 1, codes.len(), &codes, &shape), &lut).unwrap();
            let mut got = [0u16; 256];
            table.gather(&[0], &mut got).unwrap();
            let mut want = [0u16; 256];
            for (code, bits) in codes.iter().zip(want.iter_mut()) {
                *bits = convert::bf16((fp8::e4m3(*code) as f32) * scale);
            }
            assert_eq!(want, lut.values);
            assert_eq!(want, got);
        }
    }

    /// Upstream: `cuda_ple_fp8_test.zig:67`.
    #[test]
    fn fp8_lut_non_finite_scales_are_refused() {
        for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(Err(Error::BadFp8Table), Lut::init(scale));
        }
    }

    /// Upstream: `cuda_ple_fp8_test.zig:74`.
    #[test]
    fn fp8_lut_tables_with_distinct_scales_can_gather_the_same_codes_independently() {
        let codes = [0x38u8, 0xb8, 0x01, 0x7f];
        let scales = [1.0f32, -0.37123456];
        let first = Lut::init(scales[0]).unwrap();
        let second = Lut::init(scales[1]).unwrap();
        let shape = [1usize, codes.len()];
        let weight = tensor(DType::F8E4M3, 1, codes.len(), &codes, &shape);
        let tables = [
            Table::init(weight, &first).unwrap(),
            Table::init(weight, &second).unwrap(),
        ];
        let mut out = [[0u16; 4]; 2];
        for ((table, scale), row) in tables.iter().zip(scales).zip(out.iter_mut()) {
            table.gather(&[0], row).unwrap();
            for (code, bits) in codes.iter().zip(row.iter()) {
                let want = convert::bf16((fp8::e4m3(*code) as f32) * scale);
                assert_eq!(want, *bits);
            }
        }
        assert_ne!(out[0][0], out[1][0]);
    }

    /// Upstream: `cuda_ple_fp8_test.zig:97`.
    #[test]
    fn fp8_rows_every_e4m3_code_times_a_bf16_scale_rounds_once_to_bf16_in_reordered_repeated_gathers() {
        let mut codes = [0u8; 256];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = i as u8;
        }
        let shape = [16usize, 16];
        for bits in [0xBE53u32, 0x3B8D, 0x4241] {
            let scale = f32::from_bits(bits << 16);
            let lut = Lut::init(scale).unwrap();
            let t = Table::init(tensor(DType::F8E4M3, 16, 16, &codes, &shape), &lut).unwrap();
            let mut ids = [0usize; 18];
            for (i, slot) in ids.iter_mut().take(16).enumerate() {
                *slot = 15 - i;
            }
            ids[16] = 3;
            ids[17] = 3;
            let mut out = [0u16; 18 * 16];
            t.gather(&ids, &mut out).unwrap();
            for (row, &id) in ids.iter().enumerate() {
                for col in 0..16 {
                    expect_value(
                        codes[id * 16 + col],
                        scale,
                        out[row * 16 + col],
                    );
                }
            }
        }
    }

    /// Upstream: `cuda_ple_fp8_test.zig:123`.
    #[test]
    fn fp8_rows_a_bad_row_or_destination_refuses_before_writing_and_maps_are_never_aliased() {
        let mut storage = [0x38u8; 64];
        let lut = Lut::init(0.5).unwrap();
        let shape = [2usize, 8];
        // SAFETY: the table only reads these 16 bytes; the aliased probes
        // below never write because gather refuses before decoding.
        let codes = unsafe { std::slice::from_raw_parts(storage.as_ptr(), 16) };
        let t = Table::init(tensor(DType::F8E4M3, 2, 8, codes, &shape), &lut).unwrap();
        let mut out = [0xbeefu16; 16];
        assert_eq!(Err(Error::BadFp8Rows), t.gather(&[0, 2], &mut out));
        for v in out {
            assert_eq!(0xbeef, v);
        }
        assert_eq!(Err(Error::BadFp8Rows), t.gather(&[0], &mut out));
        // SAFETY: test-only aliased view of the codes storage; gather checks
        // the pointer ranges and returns AliasedFp8Rows before any write.
        let storage_alias = unsafe {
            std::slice::from_raw_parts_mut(storage.as_mut_ptr() as *mut u16, 8)
        };
        assert_eq!(Err(Error::AliasedFp8Rows), t.gather(&[0], storage_alias));
        let ids = [0usize; 8];
        // SAFETY: test-only aliased view of ids; gather returns before write.
        let out_alias = unsafe {
            std::slice::from_raw_parts_mut(ids.as_ptr() as *mut u16, 8)
        };
        assert_eq!(Err(Error::AliasedFp8Rows), t.gather(&ids[..1], out_alias));
        let before = lut.values;
        // SAFETY: test-only aliased view of the LUT's tail; gather checks the
        // pointer ranges and returns AliasedFp8Rows before any write.
        let lut_alias = unsafe {
            std::slice::from_raw_parts_mut(
                lut.values.as_ptr().add(248) as *mut u16,
                8,
            )
        };
        assert_eq!(Err(Error::AliasedFp8Rows), t.gather(&[0], lut_alias));
        assert_eq!(before, lut.values);
        t.gather(&[], &mut []).unwrap();
    }

    /// Upstream: `cuda_ple_fp8_test.zig:150`.
    #[test]
    fn fp8_rows_invalid_dtype_shape_and_extent_cannot_create_a_borrowed_view() {
        let codes = [0u8; 16];
        let lut = Lut::init(1.0).unwrap();
        let s28 = [2usize, 8];
        assert_eq!(
            Err(Error::BadFp8Table),
            Table::init(tensor(DType::U8, 2, 8, &codes, &s28), &lut).map(|_| ())
        );
        let s27 = [2usize, 7];
        assert_eq!(
            Err(Error::BadFp8Table),
            Table::init(tensor(DType::F8E4M3, 2, 7, &codes, &s27), &lut).map(|_| ())
        );
        let s016 = [0usize, 16];
        assert_eq!(
            Err(Error::BadFp8Table),
            Table::init(tensor(DType::F8E4M3, 0, 16, &codes[0..0], &s016), &lut).map(|_| ())
        );
        let smax = [usize::MAX, 8];
        assert_eq!(
            Err(Error::BadFp8Table),
            Table::init(tensor(DType::F8E4M3, usize::MAX, 8, &codes, &smax), &lut).map(|_| ())
        );
    }
}
