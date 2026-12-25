//! One MLX affine module's `.weight`, `.scales` and `.biases` checked as a
//! projection, views only.
//!
//! Port of `zig/src/core/quant/mlx_affine.zig` (the `Want`, `Dims`, `dims`,
//! `require`, `width` and `check` declarations the glm_ax family calls).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedAffineTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedAffineTensor")
    }
}

impl std::error::Error for Error {}

/// Upstream: `mlx_affine.zig  pub const Want`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Want {
    pub stack: usize,
    pub n: usize,
    pub k: usize,
    pub bits: Option<u8>,
    pub group: Option<usize>,
}

impl Want {
    #[must_use]
    pub fn new(stack: usize, n: usize, k: usize) -> Self {
        Want { stack, n, k, bits: None, group: None }
    }
}

/// Upstream: `mlx_affine.zig  pub const Dims`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub rank: usize,
    pub words: [usize; 3],
    pub tables: [usize; 3],
}

/// Upstream: `mlx_affine.zig  pub fn dims`.
pub fn dims(want: Want, bits: usize, group: usize) -> Result<Dims, Error> {
    if want.stack == 0 || want.n == 0 || want.k == 0 || bits == 0 || group == 0 {
        return Err(Error::UnexpectedAffineTensor);
    }
    if want.n > i32::MAX as usize || want.k > i32::MAX as usize {
        return Err(Error::UnexpectedAffineTensor);
    }
    if want.k % group != 0 || (want.k * bits) % 32 != 0 {
        return Err(Error::UnexpectedAffineTensor);
    }
    let words = want.k * bits / 32;
    let groups = want.k / group;
    if want.stack == 1 {
        return Ok(Dims {
            rank: 2,
            words: [want.n, words, 0],
            tables: [want.n, groups, 0],
        });
    }
    Ok(Dims {
        rank: 3,
        words: [want.stack, want.n, words],
        tables: [want.stack, want.n, groups],
    })
}

/// A header entry as the affine check reads one: dtype, shape and byte extent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub dtype: tensorfold_safetensors::dtype::DType,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

/// Upstream: `mlx_affine.zig  pub fn require`.
pub fn require(
    t: &View,
    dtype: tensorfold_safetensors::dtype::DType,
    want: &[usize],
) -> Result<(), Error> {
    if t.dtype != dtype || t.shape.len() != want.len() {
        return Err(Error::UnexpectedAffineTensor);
    }
    if t.shape != want {
        return Err(Error::UnexpectedAffineTensor);
    }
    let mut bytes = dtype.size();
    for &n in want {
        if n == 0 {
            return Err(Error::UnexpectedAffineTensor);
        }
        bytes = bytes
            .checked_mul(n)
            .ok_or(Error::UnexpectedAffineTensor)?;
    }
    if t.bytes != bytes {
        return Err(Error::UnexpectedAffineTensor);
    }
    Ok(())
}

fn width(w: &View, s: &View, want: Want) -> Result<(usize, usize), Error> {
    if w.shape.len() != s.shape.len() || w.shape.len() < 2 {
        return Err(Error::UnexpectedAffineTensor);
    }
    let words = *w.shape.last().unwrap();
    let groups = *s.shape.last().unwrap();
    let packed_bits = words
        .checked_mul(32)
        .ok_or(Error::UnexpectedAffineTensor)?;
    if groups == 0 || want.k == 0 || want.k % groups != 0 || packed_bits % want.k != 0 {
        return Err(Error::UnexpectedAffineTensor);
    }
    if packed_bits / want.k > u8::MAX as usize {
        return Err(Error::UnexpectedAffineTensor);
    }
    Ok((
        want.bits.map_or(packed_bits / want.k, usize::from),
        want.group.unwrap_or(want.k / groups),
    ))
}

/// The width the shapes carry (bits, group).
///
/// Upstream: `mlx_affine.zig  pub fn check` (returns `bits` and `group`).
pub fn check(
    w: &View,
    s: &View,
    z: &View,
    want: Want,
) -> Result<(u8, usize), Error> {
    let (bits, group) = width(w, s, want)?;
    let d = dims(want, bits, group)?;
    require(w, tensorfold_safetensors::dtype::DType::U32, &d.words[..d.rank])?;
    require(s, tensorfold_safetensors::dtype::DType::BF16, &d.tables[..d.rank])?;
    require(z, tensorfold_safetensors::dtype::DType::BF16, &d.tables[..d.rank])?;
    Ok((bits as u8, group))
}
