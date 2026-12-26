//! One-rank, text-only Inkling 2 Mini: the complete 48-visit CUDA forward.
//!
//! Port of `zig/src/families/inkling2/loop_engine.zig` (592 lines). The pure
//! host geometry: row limits, the stream/tap constants and the DFlash2 target
//! feature views (`TapFeatures::tap_features`) are ported; the CUDA `Model`,
//! `Kernels`, slot/snapshot allocation and forward launches stay a documented
//! GPU/runtime gap.

pub use crate::loop_round::{MAX_SLOTS, TAP_LAYERS};

/// Prompt chunk rows (upstream `loop_engine.zig:15  pub const prompt_rows`).
pub const PROMPT_ROWS: usize = 2048;
/// Decode window rows (upstream `loop_engine.zig:16  pub const window_rows`).
pub const WINDOW_ROWS: usize = 16;
/// A shared forward's rows at most: several streams' windows in one pass
/// (upstream `loop_engine.zig:18  pub const round_rows`).
pub const ROUND_ROWS: usize = 128;

/// Latest shared-forward row mapping; serves target features without copying
/// the whole prompt (upstream `loop_engine.zig:135  pub const FeaturePart`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeaturePart {
    pub slot: usize,
    pub p0: usize,
    pub row0: usize,
    pub n: usize,
}

/// A view of the current forward's target taps
/// (upstream `loop_engine.zig:136  pub const FeatureView`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureView {
    pub buffer: u64,
    pub offset: usize,
    pub row_bytes: usize,
}

/// Why a target feature view was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DraftFeaturesUnsupported,
    DraftFeatureRows,
    DraftFeatureStream,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DraftFeaturesUnsupported => "DraftFeaturesUnsupported",
            Error::DraftFeatureRows => "DraftFeatureRows",
            Error::DraftFeatureStream => "DraftFeatureStream",
        })
    }
}

impl std::error::Error for Error {}

/// Bytes of one target tap row: four taps of `hidden` bf16 values
/// (upstream `loop_engine.zig:191  Model.tapRowBytes`).
#[must_use]
pub fn tap_row_bytes(hidden: usize) -> usize {
    TAP_LAYERS.len() * hidden * 2
}

/// The host view of `Model.taps` and `Model.feature_parts`
/// (upstream `loop_engine.zig:202  Model.tapFeatures`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TapFeatures {
    pub hidden: usize,
    pub taps: u64,
    pub parts: Vec<FeaturePart>,
}

impl TapFeatures {
    #[must_use]
    pub fn tap_row_bytes(&self) -> usize {
        tap_row_bytes(self.hidden)
    }

    /// Features are valid only for the requested contiguous rows of the most
    /// recent shared forward on this slot.
    ///
    /// # Errors
    /// [`Error::DraftFeaturesUnsupported`] without taps or for zero rows,
    /// [`Error::DraftFeatureRows`] for a stale range on a known slot,
    /// [`Error::DraftFeatureStream`] for a slot not in the last forward.
    pub fn tap_features(
        &self,
        slot: usize,
        start: usize,
        count: usize,
    ) -> Result<FeatureView, Error> {
        if self.taps == 0 || count == 0 {
            return Err(Error::DraftFeaturesUnsupported);
        }
        let row_bytes = self.tap_row_bytes();
        for part in &self.parts {
            if part.slot != slot {
                continue;
            }
            if start < part.p0 || start - part.p0 > part.n || count > part.n - (start - part.p0) {
                return Err(Error::DraftFeatureRows);
            }
            let row = part.row0 + (start - part.p0);
            return Ok(FeatureView {
                buffer: self.taps,
                offset: row * row_bytes,
                row_bytes,
            });
        }
        Err(Error::DraftFeatureStream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `loop_engine.zig:574  test "DFlash2 target feature views preserve stream rows and reject stale ranges"`.
    #[test]
    fn dflash2_target_feature_views_preserve_stream_rows_and_reject_stale_ranges() {
        let hidden = 2304usize;
        let m = TapFeatures {
            hidden,
            taps: 0x1000,
            parts: vec![
                FeaturePart {
                    slot: 1,
                    p0: 8,
                    row0: 3,
                    n: 5,
                },
                FeaturePart {
                    slot: 2,
                    p0: 20,
                    row0: 8,
                    n: 2,
                },
            ],
        };
        let row_bytes = 4 * hidden * 2;
        let view = m.tap_features(1, 10, 3).unwrap();
        assert_eq!(0x1000, view.buffer);
        assert_eq!(5 * row_bytes, view.offset);
        assert_eq!(row_bytes, view.row_bytes);
        let other = m.tap_features(2, 21, 1).unwrap();
        assert_eq!(9 * row_bytes, other.offset);
        assert_eq!(
            Err(Error::DraftFeatureRows),
            m.tap_features(1, 7, 1)
        );
        assert_eq!(
            Err(Error::DraftFeatureRows),
            m.tap_features(1, 12, 2)
        );
        assert_eq!(
            Err(Error::DraftFeatureStream),
            m.tap_features(3, 8, 1)
        );
        assert_eq!(
            Err(Error::DraftFeaturesUnsupported),
            m.tap_features(1, 8, 0)
        );
    }
}
