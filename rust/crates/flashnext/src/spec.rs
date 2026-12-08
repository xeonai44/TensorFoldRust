//! The affine bits and group a checkpoint declares; no checkpoint file is
//! read, so any backend's module takes it.
//!
//! Port of `zig/src/families/flashnext/spec.zig` (20 lines).

/// The affine width declaration (upstream spec.zig:4 Spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub bits: u8,
    pub group: usize,
}

/// The declaration's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecError {
    UnsupportedAffineBits,
    UnsupportedAffineGroup,
    InvalidAffineWidth,
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SpecError::UnsupportedAffineBits => "UnsupportedAffineBits",
            SpecError::UnsupportedAffineGroup => "UnsupportedAffineGroup",
            SpecError::InvalidAffineWidth => "InvalidAffineWidth",
        })
    }
}

impl std::error::Error for SpecError {}

impl Spec {
    /// The bits (2/3/4/5/6/8) and group (32/64/128) a module declares
    /// (upstream spec.zig:8 init).
    pub fn init(bits: usize, group: usize) -> Result<Spec, SpecError> {
        if ![2usize, 3, 4, 5, 6, 8].contains(&bits) {
            return Err(SpecError::UnsupportedAffineBits);
        }
        if ![32usize, 64, 128].contains(&group) {
            return Err(SpecError::UnsupportedAffineGroup);
        }
        Ok(Spec {
            bits: bits as u8,
            group,
        })
    }

    /// The u32 words a K-wide row packs into (upstream spec.zig:14 words).
    pub fn words(self, k: usize) -> Result<usize, SpecError> {
        if k == 0 || k % self.group != 0 {
            return Err(SpecError::InvalidAffineWidth);
        }
        let count = k
            .checked_mul(self.bits as usize)
            .ok_or(SpecError::InvalidAffineWidth)?;
        if count % 32 != 0 {
            return Err(SpecError::InvalidAffineWidth);
        }
        Ok(count / 32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spec_admits_its_widths_and_counts_the_words() {
        let s = Spec::init(4, 64).unwrap();
        assert_eq!(s.words(64), Ok(8)); // 64 x 4 bits = 8 words
        assert_eq!(Spec::init(7, 64), Err(SpecError::UnsupportedAffineBits));
        assert_eq!(Spec::init(4, 16), Err(SpecError::UnsupportedAffineGroup));
        assert_eq!(s.words(65), Err(SpecError::InvalidAffineWidth));
        // every bits value packs whole words over a group-multiple width
        assert_eq!(Spec::init(5, 64).unwrap().words(64), Ok(10));
        assert_eq!(s.words(0), Err(SpecError::InvalidAffineWidth));
    }
}
