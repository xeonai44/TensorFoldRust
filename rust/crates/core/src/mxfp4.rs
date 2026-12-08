//! Host-only MXFP4: 32 E2M1 values in 16 bytes and one UE8M0 scale, with
//! explicit nibble order.
//!
//! Port of `zig/src/core/mxfp4.zig` (69 lines).

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::Tensor;

/// The nibble order within a byte (upstream mxfp4.zig:5 Order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    LowFirst,
    HighFirst,
}

/// Values a block holds.
pub const GROUP: usize = 32;

/// The finite UE8M0 code's value, 2^(code-127) (255 is the reserved NaN
/// scale) (upstream mxfp4.zig:10 scale64).
pub fn scale64(code: u8) -> Result<f64, BadMxfp4Scale> {
    if code == 255 {
        return Err(Mxfp4Error::BadMxfp4Scale);
    }
    Ok(f64::from_bits(((code as u64) + 896) << 52))
}

/// The E2M1 code's value.
fn code64(code: u8) -> f64 {
    const MAGNITUDE: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let value = MAGNITUDE[(code & 7) as usize];
    if code & 8 != 0 {
        -value
    } else {
        value
    }
}

fn nibble(byte: u8, column: usize, order: Order) -> u8 {
    let low = (column % 2 == 0) == (order == Order::LowFirst);
    if low {
        byte & 15
    } else {
        byte >> 4
    }
}

/// The MXFP4 refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mxfp4Error {
    BadMxfp4Scale,
    BadMxfp4Shape,
    BadMxfp4Index,
}

impl std::fmt::Display for Mxfp4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Mxfp4Error::BadMxfp4Scale => "BadMxfp4Scale",
            Mxfp4Error::BadMxfp4Shape => "BadMxfp4Shape",
            Mxfp4Error::BadMxfp4Index => "BadMxfp4Index",
        })
    }
}

impl std::error::Error for Mxfp4Error {}

/// The scale's refusal (upstream's `error.BadMxfp4Scale`).
pub type BadMxfp4Scale = Mxfp4Error;

/// One 16-byte block decoded as FP64, preserving signed zero and finite
/// products beyond FP32's range (upstream mxfp4.zig:25 decodeBlock).
pub fn decode_block(bytes: &[u8; 16], scale: u8, order: Order, out: &mut [f64; 32]) -> Result<(), BadMxfp4Scale> {
    let factor = scale64(scale)?;
    for (i, value) in out.iter_mut().enumerate() {
        *value = code64(nibble(bytes[i / 2], i, order)) * factor;
    }
    Ok(())
}

/// Borrowed stored tensors [E,N,K/32,16] and [E,N,K/32]; the caller retains
/// their bytes (upstream mxfp4.zig:31 Host).
pub struct Host<'a> {
    pub blocks: &'a [u8],
    pub scales: &'a [u8],
    pub experts: usize,
    pub rows: usize,
    pub groups: usize,
    pub order: Order,
}

impl<'a> Host<'a> {
    /// The two stored tensors as a host view, their shapes checked.
    pub fn init(blocks: &Tensor<'a>, scales: &Tensor<'a>, order: Order) -> Result<Host<'a>, Mxfp4Error> {
        if blocks.dtype != DType::U8
            || scales.dtype != DType::U8
            || blocks.shape.len() != 4
            || scales.shape.len() != 3
            || blocks.shape[3] != 16
        {
            return Err(Mxfp4Error::BadMxfp4Shape);
        }
        let mut count: usize = 1;
        for i in 0..3 {
            if blocks.shape[i] == 0 || blocks.shape[i] != scales.shape[i] {
                return Err(Mxfp4Error::BadMxfp4Shape);
            }
            count = count.checked_mul(blocks.shape[i]).ok_or(Mxfp4Error::BadMxfp4Shape)?;
        }
        let size = count.checked_mul(16).ok_or(Mxfp4Error::BadMxfp4Shape)?;
        blocks.shape[2].checked_mul(GROUP).ok_or(Mxfp4Error::BadMxfp4Shape)?;
        if blocks.data.len() != size || scales.data.len() != count {
            return Err(Mxfp4Error::BadMxfp4Shape);
        }
        Ok(Host {
            blocks: blocks.data,
            scales: scales.data,
            experts: blocks.shape[0],
            rows: blocks.shape[1],
            groups: blocks.shape[2],
            order,
        })
    }

    pub fn columns(&self) -> usize {
        self.groups * GROUP
    }

    /// One value at (expert, row index, column), bounds checked
    /// (upstream mxfp4.zig:52 value).
    pub fn value(&self, expert: usize, index: usize, column: usize) -> Result<f64, Mxfp4Error> {
        if expert >= self.experts || index >= self.rows || column >= self.columns() {
            return Err(Mxfp4Error::BadMxfp4Index);
        }
        let block = (expert * self.rows + index) * self.groups + column / GROUP;
        let byte = self.blocks[block * 16 + (column % GROUP) / 2];
        Ok(code64(nibble(byte, column, self.order)) * scale64(self.scales[block])?)
    }

    /// One row decoded (upstream mxfp4.zig:61 row).
    pub fn row(&self, expert: usize, index: usize, out: &mut [f64]) -> Result<(), Mxfp4Error> {
        if out.len() != self.columns() {
            return Err(Mxfp4Error::BadMxfp4Shape);
        }
        for (column, v) in out.iter_mut().enumerate() {
            *v = self.value(expert, index, column)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_and_codes_decode_with_their_orders() {
        // upstream carries no test in the file; the walk pins the arithmetic
        assert_eq!(scale64(127), Ok(1.0));
        assert_eq!(scale64(128), Ok(2.0));
        assert_eq!(scale64(126), Ok(0.5));
        assert_eq!(scale64(255), Err(Mxfp4Error::BadMxfp4Scale));
        let bytes = [0x21u8; 16]; // low nibble 1 (0.5), high 2 (1.0)
        let mut low = [0f64; 32];
        decode_block(&bytes, 127, Order::LowFirst, &mut low).unwrap();
        assert_eq!(low[0], 0.5);
        assert_eq!(low[1], 1.0);
        let mut high = [0f64; 32];
        decode_block(&bytes, 127, Order::HighFirst, &mut high).unwrap();
        assert_eq!(high[0], 1.0);
        assert_eq!(high[1], 0.5);
        // the negative zero is preserved (the high nibble 8 is -0)
        let zero = [0x80u8; 16];
        let mut out = [0f64; 32];
        decode_block(&zero, 127, Order::LowFirst, &mut out).unwrap();
        assert!(out[0] == 0.0 && !out[0].is_sign_negative());
        assert!(out[1] == 0.0 && out[1].is_sign_negative());
    }

    #[test]
    fn the_host_checks_shapes_indices_and_decodes_rows() {
        let blocks = [0x21u8; 2 * 3 * 16];
        let scales = [127u8; 2 * 3];
        let b = Tensor { dtype: DType::U8, shape: &[2, 3, 1, 16], data: &blocks };
        let s = Tensor { dtype: DType::U8, shape: &[2, 3, 1], data: &scales };
        let h = Host::init(&b, &s, Order::LowFirst).unwrap();
        assert_eq!(h.columns(), 32);
        assert_eq!(h.value(0, 0, 0), Ok(0.5));
        assert_eq!(h.value(1, 2, 31), Ok(1.0));
        assert_eq!(h.value(2, 0, 0), Err(Mxfp4Error::BadMxfp4Index));
        assert_eq!(h.value(0, 0, 32), Err(Mxfp4Error::BadMxfp4Index));
        let mut row = [0f64; 32];
        h.row(0, 1, &mut row).unwrap();
        assert_eq!(row[1], 1.0);
        assert_eq!(h.row(0, 1, &mut row[..31]), Err(Mxfp4Error::BadMxfp4Shape));
        // a wrong dtype or a mismatched extent refuses
        let f32s = Tensor { dtype: DType::F32, shape: &[2, 3, 1], data: &[0u8; 2 * 3 * 4] };
        assert_eq!(Host::init(&b, &f32s, Order::LowFirst).err(), Some(Mxfp4Error::BadMxfp4Shape));
        let short = Tensor { dtype: DType::U8, shape: &[2, 3, 1], data: &scales[..5] };
        assert_eq!(Host::init(&b, &short, Order::LowFirst).err(), Some(Mxfp4Error::BadMxfp4Shape));
    }
}
