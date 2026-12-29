//! Host-only split-output validation of the packed AWQ/linear wrapper.
//!
//! Port of `zig/src/families/sensenova_loop/linear_quant.zig` (150 lines):
//! `validateSplits` (`:61`-`:75`). Device uploads, address resolution and
//! dispatch (`:13`-`:58`, `:77`-`:150`) stay device-bound.

use crate::linear_gpu::OutSplits;

/// Host refusals of the linear wrapper (upstream's inferred error name).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidShape => "InvalidShape",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Check split-output geometry for an `[n]`-wide output with row pitch `ldy`.
///
/// Upstream: `linear_quant.zig:61  pub fn validateSplits`.
///
/// # Errors
/// `InvalidShape` for any missing/extra/reordered split, a split not on a
/// 128 boundary, an out-of-range split, or a too-small `ldy`/`ldy1`/`ldy2`.
pub fn validate_splits(n: u32, ldy: u32, splits: OutSplits) -> Result<(), Error> {
    if splits.y1 {
        if splits.split1 == 0 || splits.split1 >= n || splits.split1 % 128 != 0 {
            return Err(Error::InvalidShape);
        }
        if ldy < splits.split1 {
            return Err(Error::InvalidShape);
        }
        let end1 = if splits.y2 { splits.split2 } else { n };
        if splits.y2 {
            if splits.split2 <= splits.split1 || splits.split2 >= n || splits.split2 % 128 != 0 {
                return Err(Error::InvalidShape);
            }
            if splits.ldy2 < n - splits.split2 {
                return Err(Error::InvalidShape);
            }
        }
        if splits.ldy1 < end1 - splits.split1 {
            return Err(Error::InvalidShape);
        }
    } else {
        if splits.y2 || splits.split1 != 0 || splits.split2 != 0 {
            return Err(Error::InvalidShape);
        }
        if ldy < n {
            return Err(Error::InvalidShape);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream `linear_quant.zig` has no inline test; this walks
    /// both split arms and each refusal of `validateSplits` (:61).
    #[test]
    fn validate_splits_accepts_only_aligned_ordered_output_views() {
        let none = OutSplits::default();
        assert_eq!(validate_splits(256, 256, none), Ok(()));
        assert_eq!(validate_splits(256, 128, none), Err(Error::InvalidShape));
        assert_eq!(
            validate_splits(
                256,
                256,
                OutSplits {
                    split1: 128,
                    ..none
                }
            ),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            validate_splits(256, 256, OutSplits { y2: true, ..none }),
            Err(Error::InvalidShape)
        );

        let one = OutSplits {
            split1: 128,
            y1: true,
            ldy1: 128,
            ..none
        };
        assert_eq!(validate_splits(256, 128, one), Ok(()));
        // split1 unaligned, zero, at/over n
        assert_eq!(
            validate_splits(256, 256, OutSplits { split1: 64, ..one }),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            validate_splits(256, 256, OutSplits { split1: 0, ..one }),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            validate_splits(256, 256, OutSplits { split1: 256, ..one }),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            validate_splits(256, 127, OutSplits { ldy1: 1, ..one }),
            Err(Error::InvalidShape)
        );
        assert_eq!(
            validate_splits(256, 256, OutSplits { ldy1: 127, ..one }),
            Err(Error::InvalidShape)
        );

        let two = OutSplits {
            split1: 128,
            y1: true,
            ldy1: 128,
            split2: 256,
            y2: true,
            ldy2: 128,
        };
        assert_eq!(validate_splits(384, 256, two), Ok(()));
        assert_eq!(
            validate_splits(
                384,
                256,
                OutSplits {
                    y2: false,
                    ldy1: 256,
                    ..two
                }
            ),
            Ok(())
        );
        // split2 <= split1, >= n, unaligned, too-small ldy2
        for split2 in [128, 384, 200] {
            assert_eq!(
                validate_splits(
                    384,
                    256,
                    OutSplits {
                        split2,
                        y2: true,
                        ldy2: 256,
                        ..two
                    }
                ),
                Err(Error::InvalidShape)
            );
        }
        assert_eq!(
            validate_splits(
                384,
                256,
                OutSplits {
                    split2: 256,
                    y2: true,
                    ldy2: 127,
                    ..two
                }
            ),
            Err(Error::InvalidShape)
        );
        assert_eq!(Error::InvalidShape.name(), "InvalidShape");
    }
}
