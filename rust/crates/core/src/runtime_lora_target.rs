//! Compatible rank-two base projections and the storage layouts a
//! runtime overlay admits.
//!
//! Port of `zig/src/core/runtime_lora_target.zig` (39 lines).

use tensorfold_safetensors::dtype::DType;

/// An affine storage's width and group (upstream runtime_lora_target.zig:5
/// Affine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    pub bits: u8,
    pub group: usize,
}

/// The storage a base projection keeps (upstream runtime_lora_target.zig:10
/// Storage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Dense(DType),
    Affine(Affine),
    Unsupported,
}

/// One overlay target: its module name and base projection
/// (upstream runtime_lora_target.zig:16 Target).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target<'a> {
    pub module: &'a str,
    pub n: usize,
    pub k: usize,
    pub rank: usize,
    pub storage: Storage,
}

/// The target's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetError {
    UnsupportedGeometry,
    UnsupportedQuantization,
}

impl std::fmt::Display for TargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TargetError::UnsupportedGeometry => "UnsupportedGeometry",
            TargetError::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for TargetError {}

impl Target<'_> {
    /// A rank-two projection with a supported storage
    /// (upstream runtime_lora_target.zig:24 validate).
    pub fn validate(&self) -> Result<(), TargetError> {
        if self.module.is_empty() || self.rank != 2 || self.n == 0 || self.k == 0 {
            return Err(TargetError::UnsupportedGeometry);
        }
        self.n
            .checked_mul(self.k)
            .ok_or(TargetError::UnsupportedGeometry)?;
        match self.storage {
            Storage::Dense(dtype) => match dtype {
                DType::F32 | DType::BF16 | DType::F16 => Ok(()),
                _ => Err(TargetError::UnsupportedQuantization),
            },
            Storage::Affine(q) => {
                if q.bits != 4 {
                    return Err(TargetError::UnsupportedQuantization);
                }
                if q.group != 32 && q.group != 64 && q.group != 128 {
                    return Err(TargetError::UnsupportedQuantization);
                }
                if self.k % q.group != 0 {
                    return Err(TargetError::UnsupportedGeometry);
                }
                Ok(())
            }
            Storage::Unsupported => Err(TargetError::UnsupportedQuantization),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_target_admits_dense_and_affine_and_refuses_the_rest() {
        let base = Target { module: "m", n: 8, k: 64, rank: 2, storage: Storage::Dense(DType::BF16) };
        assert_eq!(base.validate(), Ok(()));
        let affine = Target { storage: Storage::Affine(Affine { bits: 4, group: 64 }), ..base };
        assert_eq!(affine.validate(), Ok(()));
        assert_eq!(
            Target { storage: Storage::Affine(Affine { bits: 8, group: 64 }), ..base }.validate(),
            Err(TargetError::UnsupportedQuantization)
        );
        assert_eq!(
            Target { storage: Storage::Affine(Affine { bits: 4, group: 64 }), k: 65, ..base }.validate(),
            Err(TargetError::UnsupportedGeometry)
        );
        assert_eq!(
            Target { storage: Storage::Unsupported, ..base }.validate(),
            Err(TargetError::UnsupportedQuantization)
        );
        assert_eq!(
            Target { rank: 3, ..base }.validate(),
            Err(TargetError::UnsupportedGeometry)
        );
        assert_eq!(
            Target { storage: Storage::Dense(DType::U8), ..base }.validate(),
            Err(TargetError::UnsupportedQuantization)
        );
    }
}
