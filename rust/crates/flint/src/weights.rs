//! Flint's MLX checkpoint affine shapes: dtype, dims, group and code width checks.
//!
//! Port of the pure shape checks in `zig/src/families/flint/weights.zig`
//! (`checkedAffine`, `require`, `stacked` offsets). Device buffers and the
//! checkpoint loader need Metal and are not part of this slice.

use crate::config::Config;

/// The tensor dtypes `checkedAffine` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
    U32,
    U8,
}

impl DType {
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            DType::Bf16 => 2,
            DType::F32 | DType::U32 => 4,
            DType::U8 => 1,
        }
    }
}

/// A tensor's stored shape and byte extent, as the shape checks read a
/// checkpoint's Tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorShape {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

impl TensorShape {
    #[must_use]
    pub fn new(dtype: DType, shape: &[usize]) -> TensorShape {
        let elems = shape.iter().product::<usize>();
        TensorShape {
            dtype,
            shape: shape.to_vec(),
            bytes: dtype.size() * elems,
        }
    }
}

/// A validated affine [n, k] matrix shape: the row kernel's group, bits, n and k.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearShape {
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub bits: u8,
}

impl LinearShape {
    /// Mirrors `row_projection.Weights.validate`: whole 8-row and 16-input
    /// blocks, group dividing k and 512, and 2/4/6/8-bit codes.
    ///
    /// # Errors
    /// [`FlintError::UnsupportedRowShape`] or [`FlintError::UnsupportedRowBits`].
    pub fn validate(&self) -> Result<(), FlintError> {
        if self.n == 0
            || self.n % 8 != 0
            || self.k == 0
            || self.k % 16 != 0
            || self.group < 16
            || self.group % 16 != 0
            || self.k % self.group != 0
            || 512 % self.group != 0
        {
            return Err(FlintError::UnsupportedRowShape);
        }
        if !matches!(self.bits, 2 | 4 | 6 | 8) {
            return Err(FlintError::UnsupportedRowBits);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlintError {
    UnexpectedFlintTensor,
    UnsupportedRowShape,
    UnsupportedRowBits,
}

impl std::fmt::Display for FlintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FlintError::UnexpectedFlintTensor => "UnexpectedFlintTensor",
            FlintError::UnsupportedRowShape => "UnsupportedRowShape",
            FlintError::UnsupportedRowBits => "UnsupportedRowBits",
        })
    }
}

impl std::error::Error for FlintError {}

/// `t` is `dtype` with exactly `dims`, its bytes those dims' extent.
///
/// Upstream: `weights.zig:44  fn require`.
///
/// # Errors
/// [`FlintError::UnexpectedFlintTensor`] on a mismatch.
pub fn require(t: &TensorShape, dtype: DType, dims: &[usize]) -> Result<(), FlintError> {
    if t.dtype != dtype || t.shape.len() != dims.len() {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    if t.shape.as_slice() != dims {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    let mut bytes = dtype.size();
    for &n in dims {
        if n == 0 {
            return Err(FlintError::UnexpectedFlintTensor);
        }
        bytes = bytes
            .checked_mul(n)
            .ok_or(FlintError::UnexpectedFlintTensor)?;
    }
    if t.bytes != bytes {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    Ok(())
}

/// Packed words stored as u32, or as their bytes (u8, four a word) as this
/// release's export writes them.
///
/// Upstream: `weights.zig:78  pub fn checkedAffine`.
///
/// # Errors
/// [`FlintError`] from the tensor shape or row validation.
pub fn checked_affine(
    w: &TensorShape,
    s: &TensorShape,
    z: &TensorShape,
    stack: usize,
    n: usize,
    k: usize,
) -> Result<LinearShape, FlintError> {
    if stack == 0 || n == 0 || k == 0 || n > i32::MAX as usize || k > i32::MAX as usize {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    let rank: usize = if stack == 1 { 2 } else { 3 };
    if w.shape.len() != rank || s.shape.len() != rank || z.shape.len() != rank {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    let per: usize = match w.dtype {
        DType::U32 => 1,
        DType::U8 => 4,
        _ => return Err(FlintError::UnexpectedFlintTensor),
    };
    let stored = w.shape[rank - 1];
    if stored % per != 0 {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    let words = stored / per;
    let groups = s.shape[rank - 1];
    let wd = [stack, n, stored];
    let sd = [stack, n, groups];
    require(w, w.dtype, &wd[3 - rank..])?;
    require(s, DType::Bf16, &sd[3 - rank..])?;
    require(z, DType::Bf16, &sd[3 - rank..])?;
    let packed_bits = words
        .checked_mul(32)
        .ok_or(FlintError::UnexpectedFlintTensor)?;
    if groups == 0 || k % groups != 0 || packed_bits % k != 0 {
        return Err(FlintError::UnexpectedFlintTensor);
    }
    let bits = packed_bits / k;
    let bits = u8::try_from(bits).map_err(|_| FlintError::UnexpectedFlintTensor)?;
    let out = LinearShape {
        n,
        k,
        group: k / groups,
        bits,
    };
    out.validate()?;
    Ok(out)
}

/// `parts` (one format and input width) stacked layout: rows in order, word
/// region then aligned scales then aligned biases at 256-byte boundaries.
///
/// Upstream: `weights.zig:109  fn stacked` (layout portion).
///
/// # Errors
/// [`FlintError::UnexpectedFlintTensor`] when a part's shape disagrees.
pub fn stacked_layout(parts: &[LinearShape]) -> Result<StackedLayout, FlintError> {
    let Some(first) = parts.first() else {
        return Err(FlintError::UnexpectedFlintTensor);
    };
    let k = first.k;
    let words = k * first.bits as usize / 32;
    let groups = k / first.group;
    let mut n: usize = 0;
    for p in parts {
        if p.k != k || p.bits != first.bits || p.group != first.group {
            return Err(FlintError::UnexpectedFlintTensor);
        }
        n += p.n;
    }
    let s_at = align_up(n * words * 4, 256);
    let b_at = align_up(s_at + n * groups * 2, 256);
    let out = LinearShape {
        n,
        k,
        group: first.group,
        bits: first.bits,
    };
    out.validate()?;
    Ok(StackedLayout {
        shape: out,
        words,
        groups,
        s_at,
        b_at,
        bytes: b_at + n * groups * 2,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackedLayout {
    pub shape: LinearShape,
    pub words: usize,
    pub groups: usize,
    pub s_at: usize,
    pub b_at: usize,
    pub bytes: usize,
}

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// The release's router experts check: a bf16 router [experts, hidden] against
/// the config's dims.
///
/// Upstream: `weights.zig:137  fn router` / `config.validateExperts`.
///
/// # Errors
/// [`FlintError`] from `validate_experts` or `require`.
pub fn validate_experts(c: &Config) -> Result<(), FlintError> {
    crate::config::validate_experts(c)
        .map_err(|_| FlintError::UnexpectedFlintTensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: u32 and u8 packed storage agree on a 4-bit matrix; bad shapes and widths refuse.
    #[test]
    fn port_added_checked_affine_reads_words_and_bytes_and_refuses_bad_shapes() {
        // 16 rows x 128 inputs, 4-bit: 16 words a row; group 32 -> 4 groups
        let w32 = TensorShape::new(DType::U32, &[16, 16]);
        let w8 = TensorShape::new(DType::U8, &[16, 64]);
        let s = TensorShape::new(DType::Bf16, &[16, 4]);
        let z = TensorShape::new(DType::Bf16, &[16, 4]);
        let a = checked_affine(&w32, &s, &z, 1, 16, 128).unwrap();
        let b = checked_affine(&w8, &s, &z, 1, 16, 128).unwrap();
        assert_eq!(
            a,
            LinearShape {
                n: 16,
                k: 128,
                group: 32,
                bits: 4,
            }
        );
        assert_eq!(a, b);
        // a stack of two matrices has rank 3
        let w3 = TensorShape::new(DType::U32, &[2, 16, 16]);
        let s3 = TensorShape::new(DType::Bf16, &[2, 16, 4]);
        let z3 = TensorShape::new(DType::Bf16, &[2, 16, 4]);
        assert_eq!(
            checked_affine(&w3, &s3, &z3, 2, 16, 128),
            Ok(a)
        );
        assert_eq!(
            checked_affine(&w32, &s, &z, 1, 16, 127),
            Err(FlintError::UnexpectedFlintTensor)
        );
        let w12 = TensorShape::new(DType::U32, &[12, 16]);
        let s12 = TensorShape::new(DType::Bf16, &[12, 4]);
        let z12 = TensorShape::new(DType::Bf16, &[12, 4]);
        assert_eq!(
            checked_affine(&w12, &s12, &z12, 1, 12, 128),
            Err(FlintError::UnsupportedRowShape)
        );
    }

    /// Port-added: stacking aligns scales and biases to 256-byte boundaries and sums rows.
    #[test]
    fn port_added_stacked_layout_aligns_scales_and_biases() {
        let parts = [
            LinearShape {
                n: 8,
                k: 128,
                group: 32,
                bits: 4,
            },
            LinearShape {
                n: 8,
                k: 128,
                group: 32,
                bits: 4,
            },
        ];
        let l = stacked_layout(&parts).unwrap();
        assert_eq!(l.shape.n, 16);
        assert_eq!(l.words, 16);
        assert_eq!(l.s_at, 16 * 16 * 4); // already 256 aligned
        assert_eq!(l.b_at, align_up(l.s_at + 16 * 4 * 2, 256));
        assert_eq!(l.bytes, l.b_at + 16 * 4 * 2);
        let mut bad = parts;
        bad[1].bits = 6;
        assert_eq!(
            stacked_layout(&bad),
            Err(FlintError::UnexpectedFlintTensor)
        );
    }
}
