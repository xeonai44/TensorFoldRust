//! Affine storage metadata keeps MLX packed words, scale and bias precision
//! explicit before any device allocation.
//!
//! Port of `zig/src/families/flashnext/affine.zig` (92 lines).

/// Upstream: affine.zig:5  Spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub bits: u8,
    pub group: usize,
}

/// Why an affine spec or a call was refused.
#[derive(Debug, PartialEq)]
pub enum Error {
    UnsupportedAffineBits,
    UnsupportedAffineGroup,
    InvalidAffineWidth,
    UnsupportedFlashAffineKernel,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::UnsupportedAffineBits => "unsupported affine bits",
            Error::UnsupportedAffineGroup => "unsupported affine group",
            Error::InvalidAffineWidth => "invalid affine width",
            Error::UnsupportedFlashAffineKernel => "unsupported flash affine kernel",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

impl Spec {
    /// Upstream: affine.zig:8  init.
    pub fn init(bits: usize, group: usize) -> Result<Spec, Error> {
        if bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8 {
            return Err(Error::UnsupportedAffineBits);
        }
        if group != 32 && group != 64 && group != 128 {
            return Err(Error::UnsupportedAffineGroup);
        }
        Ok(Spec { bits: bits as u8, group })
    }

    /// Upstream: affine.zig:16  words — the packed words a `[k]` row takes.
    pub fn words(&self, k: usize) -> Result<usize, Error> {
        if k == 0 || k % self.group != 0 {
            return Err(Error::InvalidAffineWidth);
        }
        let count = k
            .checked_mul(self.bits as usize)
            .ok_or(Error::InvalidAffineWidth)?;
        if count % 32 != 0 {
            return Err(Error::InvalidAffineWidth);
        }
        Ok(count / 32)
    }

    /// Upstream: affine.zig:22  checkFlashKernel.
    pub fn check_flash_kernel(&self) -> Result<(), Error> {
        if self.bits != 6 || self.group != 32 {
            return Err(Error::UnsupportedFlashAffineKernel);
        }
        Ok(())
    }
}

/// The affine shape the header metadata proves (upstream affine.zig:27
/// Shape — the port's dtype from the core's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub experts: usize,
    pub n: usize,
    pub k: usize,
    pub words: usize,
    pub groups: usize,
    pub dtype: tensorfold_safetensors::DType,
}

/// A header entry's reads (upstream passes safetensors Entry records; the
/// port's Header carries the same fields with the byte count computed).
pub struct Header<'a> {
    pub dtype: tensorfold_safetensors::DType,
    pub shape: &'a [usize],
    pub bytes: usize,
}

/// Why the metadata refused (upstream's affine.zig error set).
#[derive(Debug, PartialEq)]
pub enum MetadataError {
    InvalidAffineRank,
    InvalidAffineStorage,
    InvalidAffineMetadataPrecision,
    InvalidAffineByteCount,
    InvalidAffineWidth,
    InvalidAffineShape,
    PackedCodeOutOfBounds,
}

impl std::fmt::Display for MetadataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            MetadataError::InvalidAffineRank => "invalid affine rank",
            MetadataError::InvalidAffineStorage => "invalid affine storage",
            MetadataError::InvalidAffineMetadataPrecision => "invalid affine metadata precision",
            MetadataError::InvalidAffineByteCount => "invalid affine byte count",
            MetadataError::InvalidAffineWidth => "invalid affine width",
            MetadataError::InvalidAffineShape => "invalid affine shape",
            MetadataError::PackedCodeOutOfBounds => "the packed code is out of bounds",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for MetadataError {}

fn byte_count(h: &Header<'_>) -> Option<usize> {
    let mut bytes = h.dtype.size();
    for &n in h.shape {
        bytes = bytes.checked_mul(n)?;
    }
    Some(bytes)
}

/// Upstream: affine.zig:30  matrix — the shape the three headers prove
/// (the byte counts exact, the shapes aligned, k = scales·group).
pub fn matrix(
    weight: Header<'_>,
    scales: Header<'_>,
    biases: Header<'_>,
    spec: Spec,
) -> Result<Shape, MetadataError> {
    use tensorfold_safetensors::DType;
    if weight.shape.len() != 2 && weight.shape.len() != 3 {
        return Err(MetadataError::InvalidAffineRank);
    }
    if scales.shape.len() != weight.shape.len()
        || biases.shape.len() != weight.shape.len()
        || weight.dtype != DType::U32
    {
        return Err(MetadataError::InvalidAffineStorage);
    }
    if scales.dtype != biases.dtype
        || (scales.dtype != DType::BF16
            && scales.dtype != DType::F16
            && scales.dtype != DType::F32)
    {
        return Err(MetadataError::InvalidAffineMetadataPrecision);
    }
    for h in [&weight, &scales, &biases] {
        let bytes = byte_count(h).ok_or(MetadataError::InvalidAffineByteCount)?;
        if bytes != h.bytes {
            return Err(MetadataError::InvalidAffineByteCount);
        }
    }
    let last = weight.shape.len() - 1;
    if scales.shape[last] == 0 {
        return Err(MetadataError::InvalidAffineWidth);
    }
    let k = scales
        .shape[last]
        .checked_mul(spec.group)
        .ok_or(MetadataError::InvalidAffineWidth)?;
    let words = spec.words(k).map_err(|e| match e {
        Error::InvalidAffineWidth => MetadataError::InvalidAffineWidth,
        _ => unreachable!("the spec exists, only the width can refuse"),
    })?;
    for axis in 0..weight.shape.len() {
        if weight.shape[axis] == 0
            || scales.shape[axis] == 0
            || biases.shape[axis] != scales.shape[axis]
        {
            return Err(MetadataError::InvalidAffineShape);
        }
        if axis == last {
            if weight.shape[axis] != words {
                return Err(MetadataError::InvalidAffineShape);
            }
        } else if weight.shape[axis] != scales.shape[axis] {
            return Err(MetadataError::InvalidAffineShape);
        }
    }
    Ok(Shape {
        experts: if weight.shape.len() == 3 { weight.shape[0] } else { 1 },
        n: weight.shape[last - 1],
        k,
        words,
        groups: k / spec.group,
        dtype: scales.dtype,
    })
}

/// Upstream: affine.zig:52  code6 — the 6-bit code at `index` over
/// little-endian words.
pub fn code6(words: &[u32], index: usize) -> Result<u8, MetadataError> {
    let bit = index
        .checked_mul(6)
        .ok_or(MetadataError::PackedCodeOutOfBounds)?;
    let at = bit / 32;
    if at >= words.len() {
        return Err(MetadataError::PackedCodeOutOfBounds);
    }
    let shift: u32 = (bit % 32) as u32;
    let mut value = words[at] >> shift;
    if shift > 26 {
        if at + 1 >= words.len() {
            return Err(MetadataError::PackedCodeOutOfBounds);
        }
        value |= words[at + 1] << (32 - shift);
    }
    Ok((value & 63) as u8)
}

/// The packed code at `index` for `spec.bits`-wide codes over
/// little-endian words in `bytes`, which may be unaligned.
///
/// Upstream: affine.zig:66  code.
pub fn code(spec: Spec, bytes: &[u8], index: usize) -> Result<u8, MetadataError> {
    let bit = index
        .checked_mul(spec.bits as usize)
        .ok_or(MetadataError::PackedCodeOutOfBounds)?;
    let at = bit / 32;
    if (at + 1) * 4 > bytes.len() {
        return Err(MetadataError::PackedCodeOutOfBounds);
    }
    let shift: u32 = (bit % 32) as u32;
    let mut value = u32::from_le_bytes(
        bytes[at * 4..at * 4 + 4]
            .try_into()
            .map_err(|_| MetadataError::PackedCodeOutOfBounds)?,
    ) >> shift;
    if shift + spec.bits as u32 > 32 {
        if (at + 2) * 4 > bytes.len() {
            return Err(MetadataError::PackedCodeOutOfBounds);
        }
        value |= u32::from_le_bytes(
            bytes[(at + 1) * 4..(at + 1) * 4 + 4]
                .try_into()
                .map_err(|_| MetadataError::PackedCodeOutOfBounds)?,
        ) << (32 - shift);
    }
    let mask: u32 = (1u32 << spec.bits) - 1;
    Ok((value & mask) as u8)
}

/// Upstream: affine.zig:82  setCode6.
pub fn set_code6(words: &mut [u32], index: usize, value: u8) -> Result<(), MetadataError> {
    if value > 63 {
        return Err(MetadataError::PackedCodeOutOfBounds);
    }
    let bit = index
        .checked_mul(6)
        .ok_or(MetadataError::PackedCodeOutOfBounds)?;
    let at = bit / 32;
    if at >= words.len() || (bit % 32 > 26 && at + 1 >= words.len()) {
        return Err(MetadataError::PackedCodeOutOfBounds);
    }
    let shift: u32 = (bit % 32) as u32;
    let mask = 63u32 << shift;
    words[at] = (words[at] & !mask) | ((value as u32) << shift);
    if shift > 26 {
        let carry: u32 = 32 - shift;
        let high_mask = 63u32 >> carry;
        words[at + 1] = (words[at + 1] & !high_mask) | ((value as u32) >> carry);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own pin: the supported bits/groups, the words arithmetic,
    /// and the runtime kernel's exact format.
    #[test]
    fn the_affine_specs_pin() {
        assert!(Spec::init(6, 32).is_ok());
        for bits in [2, 3, 4, 5, 8] {
            assert!(Spec::init(bits, 32).is_ok(), "bits {bits}");
        }
        for bits in [1, 7, 9, 0] {
            assert_eq!(Err(Error::UnsupportedAffineBits), Spec::init(bits, 32));
        }
        for group in [32, 64, 128] {
            assert!(Spec::init(6, group).is_ok(), "group {group}");
        }
        assert_eq!(Err(Error::UnsupportedAffineGroup), Spec::init(6, 16));
        assert_eq!(Err(Error::UnsupportedAffineGroup), Spec::init(6, 0));
        // words: 6-bit codes a 32-group row: 32*6/32 = 6
        assert_eq!(6, Spec::init(6, 32).unwrap().words(32).unwrap());
        assert_eq!(Err(Error::InvalidAffineWidth), Spec::init(6, 32).unwrap().words(0));
        assert_eq!(Err(Error::InvalidAffineWidth), Spec::init(6, 32).unwrap().words(31));
        assert_eq!(Err(Error::UnsupportedFlashAffineKernel), Spec::init(4, 64).unwrap().check_flash_kernel());
        assert!(Spec::init(6, 32).unwrap().check_flash_kernel().is_ok());
    }

    /// The metadata shape: the byte counts exact, the shapes aligned, the
    /// codes round-trip through the packing.
    #[test]
    fn the_metadata_shape_and_codes_pin() {
        use tensorfold_safetensors::DType;
        let spec = Spec::init(6, 32).unwrap();
        let k = 64usize;
        let n = 32usize;
        let words = spec.words(k).unwrap();
        let weight = Header { dtype: DType::U32, shape: &[n, words], bytes: n * words * 4 };
        let scales = Header { dtype: DType::BF16, shape: &[n, k / 32], bytes: n * (k / 32) * 2 };
        let biases = Header { dtype: DType::BF16, shape: &[n, k / 32], bytes: n * (k / 32) * 2 };
        let shape = matrix(weight, scales, biases, spec).unwrap();
        assert_eq!(1, shape.experts);
        assert_eq!(n, shape.n);
        assert_eq!(k, shape.k);
        assert_eq!(words, shape.words);
        assert_eq!(k / 32, shape.groups);
        assert_eq!(DType::BF16, shape.dtype);
        // a rank-3 (experts) shape
        let w3 = Header { dtype: DType::U32, shape: &[3, n, words], bytes: 3 * n * words * 4 };
        let s3 = Header { dtype: DType::BF16, shape: &[3, n, k / 32], bytes: 3 * n * (k / 32) * 2 };
        let b3 = Header { dtype: DType::BF16, shape: &[3, n, k / 32], bytes: 3 * n * (k / 32) * 2 };
        let shape3 = matrix(w3, s3, b3, spec).unwrap();
        assert_eq!(3, shape3.experts);
        // the 6-bit codes: set then get round-trips, across the word carry
        let mut words_buf = vec![0u32; 8];
        for i in 0..42usize {
            let v = (i * 7 % 64) as u8;
            set_code6(&mut words_buf, i, v).unwrap();
            assert_eq!(v, code6(&words_buf, i).unwrap(), "code {i}");
        }
        // the unaligned byte reader over the same words
        let bytes: Vec<u8> = words_buf.iter().flat_map(|w| w.to_le_bytes()).collect();
        for i in 0..42usize {
            let v = (i * 7 % 64) as u8;
            assert_eq!(v, code(spec, &bytes, i).unwrap(), "byte code {i}");
        }
        assert_eq!(Err(MetadataError::PackedCodeOutOfBounds), code6(&words_buf, 8 * 32 / 6 + 1));
        assert_eq!(Err(MetadataError::PackedCodeOutOfBounds), set_code6(&mut words_buf, 8 * 32 / 6 + 1, 1));
        assert_eq!(Err(MetadataError::PackedCodeOutOfBounds), set_code6(&mut words_buf, 0, 64));
    }
}
