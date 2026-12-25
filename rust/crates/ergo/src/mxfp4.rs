//! Shared OCP MXFP4 (E2M1 + E8M0 block-32) layout checks and exact reference
//! for Ergo.
//!
//! Port of `zig/src/families/ergo/mxfp4.zig` (155 lines).

pub const GROUP_SIZE: usize = 32;
pub const E2M1_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    U8,
    Bf16,
    F16,
    F32,
}

#[derive(Clone, Copy, Debug)]
pub struct TensorDesc<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    BadMxfp4Dtype,
    BadMxfp4Rank,
    BadMxfp4Dimension,
    BadMxfp4ScaleShape,
    BadMxfp4ByteLength,
}

impl LayoutError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            LayoutError::BadMxfp4Dtype => "BadMxfp4Dtype",
            LayoutError::BadMxfp4Rank => "BadMxfp4Rank",
            LayoutError::BadMxfp4Dimension => "BadMxfp4Dimension",
            LayoutError::BadMxfp4ScaleShape => "BadMxfp4ScaleShape",
            LayoutError::BadMxfp4ByteLength => "BadMxfp4ByteLength",
        }
    }
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for LayoutError {}

/// Decodes a single 4-bit E2M1 code (sign bit 3, magnitude bits 0..2).
///
/// Upstream: `mxfp4.zig  pub inline fn decodeE2M1`.
#[must_use]
pub fn decode_e2m1(code: u8) -> f32 {
    let mag = E2M1_LUT[(code & 7) as usize];
    if code & 8 != 0 { -mag } else { mag }
}

/// Decodes an 8-bit E8M0 shared exponent (2^(e - 127); 0xff is NaN per OCP MX spec).
///
/// Upstream: `mxfp4.zig  pub inline fn decodeE8M0`.
#[must_use]
pub fn decode_e8m0(exp_byte: u8) -> f32 {
    if exp_byte == 0xff {
        return f32::NAN;
    }
    if exp_byte == 0 {
        return f32::from_bits(0x0040_0000); // 2^-127
    }
    f32::from_bits(u32::from(exp_byte) << 23)
}

/// Validates a packed MXFP4 [experts, rows, cols/2] blocks + [experts, rows, cols/32] scales pair.
///
/// Upstream: `mxfp4.zig  pub fn validateExpertPair`.
pub fn validate_expert_pair(
    blocks: TensorDesc<'_>,
    scales: TensorDesc<'_>,
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<(), LayoutError> {
    if blocks.dtype != Dtype::U8 || scales.dtype != Dtype::U8 {
        return Err(LayoutError::BadMxfp4Dtype);
    }
    if blocks.shape.len() != 3 || scales.shape.len() != 3 {
        return Err(LayoutError::BadMxfp4Rank);
    }
    if experts == 0 || rows == 0 || cols == 0 || cols % GROUP_SIZE != 0 {
        return Err(LayoutError::BadMxfp4Dimension);
    }
    if blocks.shape[0] != experts || blocks.shape[1] != rows || blocks.shape[2] != cols / 2 {
        return Err(LayoutError::BadMxfp4Dimension);
    }
    if scales.shape[0] != experts || scales.shape[1] != rows || scales.shape[2] != cols / GROUP_SIZE
    {
        return Err(LayoutError::BadMxfp4ScaleShape);
    }
    Ok(())
}

/// Exact FP32 block-32 MXFP4 dot product in ascending group order.
///
/// Upstream: `mxfp4.zig  pub fn matvecRow`.
pub fn matvec_row(
    x: &[f32],
    blocks: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), LayoutError> {
    if cols == 0 || cols % GROUP_SIZE != 0 {
        return Err(LayoutError::BadMxfp4Dimension);
    }
    let groups = cols / GROUP_SIZE;
    if x.len() != cols || out.len() != rows {
        return Err(LayoutError::BadMxfp4Dimension);
    }
    if blocks.len() != rows * (cols / 2) || scales.len() != rows * groups {
        return Err(LayoutError::BadMxfp4ByteLength);
    }
    for r in 0..rows {
        let rb = &blocks[r * (cols / 2)..][..cols / 2];
        let rs = &scales[r * groups..][..groups];
        let mut acc = 0.0f32;
        for (g, &scale_byte) in rs.iter().enumerate().take(groups) {
            let sc = decode_e8m0(scale_byte);
            let mut gsum = 0.0f32;
            let xbase = g * GROUP_SIZE;
            let bbase = g * (GROUP_SIZE / 2);
            for b in 0..GROUP_SIZE / 2 {
                let packed_byte = rb[bbase + b];
                let lo = decode_e2m1(packed_byte & 0x0f);
                let hi = decode_e2m1(packed_byte >> 4);
                gsum += x[xbase + 2 * b] * lo;
                gsum += x[xbase + 2 * b + 1] * hi;
            }
            acc += gsum * sc;
        }
        out[r] = acc;
    }
    Ok(())
}

/// Multi-row MXFP4 matmul: every row uses identical arithmetic to single-row decode.
///
/// Upstream: `mxfp4.zig  pub fn matmulRows`.
pub fn matmul_rows(
    x: &[f32],
    blocks: &[u8],
    scales: &[u8],
    m: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), LayoutError> {
    if x.len() != m * cols || out.len() != m * rows {
        return Err(LayoutError::BadMxfp4Dimension);
    }
    for i in 0..m {
        matvec_row(
            &x[i * cols..][..cols],
            blocks,
            scales,
            rows,
            cols,
            &mut out[i * rows..][..rows],
        )?;
    }
    Ok(())
}
