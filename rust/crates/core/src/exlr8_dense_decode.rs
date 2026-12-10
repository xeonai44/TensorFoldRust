//! FP32 reference materialization: trellis blocks retain the legacy two
//! ordered Hadamard products.
//!
//! Port of `zig/src/core/exlr8_dense_decode.zig` (62 lines).

use crate::exlr8_codebooks::Trellis;
use crate::exlr8_codec;
use crate::exlr8_dense::{Error, Matrix};

fn f16_at(bytes: &[u8], i: usize) -> f32 {
    f32::from(crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
        bytes[2 * i..][..2].try_into().expect("2 bytes"),
    )) )
}

/// The trellis rows `[first, first + count)` of the matrix into `out`
/// (exlr8_dense_decode.zig:7).
///
/// # Errors
/// [`Error::BadExlr8Rows`] for a range past the matrix or a wrong output
/// length.
pub fn row_trellis(
    m: &Matrix<'_>,
    first: usize,
    count: usize,
    out: &mut [f32],
) -> Result<(), Error> {
    let r = m.record;
    if first > r.out
        || count > r.out - first
        || out.len() != count.checked_mul(r.r#in).ok_or(Error::BadExlr8Rows)?
    {
        return Err(Error::BadExlr8Rows);
    }
    let t = Trellis::init(r.half_width(), m.book)?;
    let d0 = m.part(0);
    let scales_in = m.data[1].expect("the format fills this part");
    let scales_out = m.data[2].expect("the format fills this part");
    for row in 0..count {
        for tile in 0..(r.r#in / 256) {
            let offset = (first + row) * d0.shape[1] + tile * t.tile_bytes();
            let bytes = &d0.data[offset..][..t.tile_bytes()];
            let mut row_values = [0f32; 256];
            for (p, v) in row_values.iter_mut().enumerate() {
                *v = t.book.value(t.state(bytes, p), p & 1 != 0);
            }
            for half in 0..2 {
                for c in 0..128 {
                    let mut sum: f32 = 0.0;
                    for k in 0..128 {
                        let h = if (c & k).count_ones() & 1 == 0 {
                            exlr8_codec::had_f32()
                        } else {
                            -exlr8_codec::had_f32()
                        };
                        sum = h.mul_add(row_values[half * 128 + k], sum);
                    }
                    let i = tile * 256 + half * 128 + c;
                    out[row * r.r#in + i] =
                        (f16_at(&scales_in.data, i) * sum) * f16_at(&scales_out.data, first + row);
                }
            }
        }
    }
    Ok(())
}

/// The trellis codes decoded into their 16x16 tiles, in the matrix's order
/// (exlr8_dense_decode.zig:25).
///
/// # Errors
/// [`Error::BadExlr8Rows`] unless a trellis matrix of the right length.
pub fn values(m: &Matrix<'_>, out: &mut [f32]) -> Result<(), Error> {
    let r = m.record;
    if r.format != crate::exlr8_dense::Format::Trellis
        || out.len() != r.r#in.checked_mul(r.out).ok_or(Error::BadExlr8Rows)?
    {
        return Err(Error::BadExlr8Rows);
    }
    let t = Trellis::init(r.half_width(), m.book)?;
    let d0 = m.part(0);
    let entry = d0.shape[1];
    for ri in 0..(r.r#in / 16) {
        for co in 0..(r.out / 16) {
            let offset = if r.side == crate::exlr8_dense::Side::Input {
                ri / 8 * entry + (co / 8 * 64 + ri % 8 * 8 + co % 8) * t.tile_bytes()
            } else {
                co / 8 * entry + (ri * 8 + co % 8) * t.tile_bytes()
            };
            t.decode(
                &d0.data[offset..][..t.tile_bytes()],
                &mut out[ri * 16 * r.out + co * 16..],
                r.out,
            )?;
        }
    }
    Ok(())
}

/// The matrix as the reference loader materializes it: verified first, every
/// non-trellis format by its rows, a trellis by its tiles then the two ordered
/// Hadamard products with both scale vectors (exlr8_dense_decode.zig:38).
///
/// # Errors
/// [`Error::Exlr8ChecksumMismatch`] for a failed checksum,
/// [`Error::BadExlr8Rows`] for a wrong output length.
pub fn decode(m: &Matrix<'_>, out: &mut [f32]) -> Result<(), Error> {
    if !m.verify()? {
        return Err(Error::Exlr8ChecksumMismatch);
    }
    let r = m.record;
    if out.len() != r.r#in.checked_mul(r.out).ok_or(Error::BadExlr8Rows)? {
        return Err(Error::BadExlr8Rows);
    }
    if r.format != crate::exlr8_dense::Format::Trellis {
        return m.rows(0, r.out, out);
    }
    let mut decoded = vec![0f32; out.len()];
    values(m, &mut decoded)?;
    let mut su = vec![0f32; r.r#in];
    let mut sv = vec![0f32; r.out];
    m.suh(&mut su);
    m.svh(&mut sv);
    let mut block = [0f32; 128 * 128];
    for bi in 0..(r.r#in / 128) {
        for bj in 0..(r.out / 128) {
            let mut tile = [[0f32; 128]; 128];
            for k in 0..128 {
                tile[k].copy_from_slice(&decoded[(bi * 128 + k) * r.out + bj * 128..][..128]);
            }
            crate::exlr8_codec::reconstruct_values_block_f32(
                &tile,
                &su[bi * 128..],
                &sv[bj * 128..],
                &mut block,
            );
            for (i, row) in tile.iter().enumerate() {
                let _ = row;
                for o in 0..128 {
                    out[(bj * 128 + o) * r.r#in + bi * 128 + i] = block[i * 128 + o];
                }
            }
        }
    }
    Ok(())
}
