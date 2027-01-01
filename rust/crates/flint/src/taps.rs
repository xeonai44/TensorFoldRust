//! Flint's DFlash2 feature-tap admission: the tap order a prepared backend
//! accepts and the stream-row window a feature request must lie inside.
//!
//! Port of the host checks in `zig/src/families/flint/backend.zig`
//! (`prepareFeatures` `:406`/`:408`/`:409`, `featuresFn` `:412`/`:416`/`:418`,
//! `prefillFeatures` `:421`/`:423`, and the walk `:470`/`:486`-`:489`). The
//! Metal buffers, cache map and lane drain need a device and are not part of
//! this slice; [`TAP_IDS`] mirrors `dflash/config.zig:8  flint_tap_ids[0..5]`
//! locally so this crate keeps its host-only dependency set.

/// The five DFlash2 taps Flint exports (`dflash/config.zig:8 flint_tap_ids[0..5]`).
pub const TAP_IDS: [u32; 5] = [5, 15, 26, 36, 46];

/// The refusals of the tap admission checks (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Preparing taps after a stream cache exists, or taps other than [`TAP_IDS`].
    UnsupportedFlintTaps,
    /// A feature request for another tap order or outside the cache's captured rows.
    StaleFlintTaps,
    /// The cache has no captured tap buffer yet (`:418`).
    FlintTapsNotPrepared,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedFlintTaps => "UnsupportedFlintTaps",
            Error::StaleFlintTaps => "StaleFlintTaps",
            Error::FlintTapsNotPrepared => "FlintTapsNotPrepared",
        })
    }
}

impl std::error::Error for Error {}

/// A host feature window: byte offset, rows and row stride (`backend.zig:418`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub offset: u64,
    pub rows: u32,
    pub row_bytes: u64,
}

/// The tap order a backend has prepared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedTaps {
    ids: [u32; 5],
}

impl PreparedTaps {
    /// The five exported tap ids, in order.
    #[must_use]
    pub fn ids(&self) -> &[u32; 5] {
        &self.ids
    }

    /// Validate and locate a feature request over rows `[start, start + count)`
    /// from a cache whose captured rows begin at `tap_start` with `tap_rows`
    /// total. Upstream checks the taps and window first (`backend.zig:416`)
    /// and only then whether the tap buffer exists (`:418`).
    ///
    /// # Errors
    /// [`Error::StaleFlintTaps`] for another tap order or a window outside the
    /// captured rows; [`Error::FlintTapsNotPrepared`] when no tap buffer exists.
    ///
    /// The byte offset uses saturating multiplication instead of Zig's
    /// trapping `usize` multiply (labelled adaptation; admitted windows are
    /// bounded by `tap_rows` and a model's hidden width).
    #[allow(clippy::too_many_arguments)]
    pub fn features(
        &self,
        taps: &[u32],
        tap_start: u64,
        tap_rows: u32,
        taps_ready: bool,
        start: u64,
        count: u32,
        row_bytes: u64,
    ) -> Result<Window, Error> {
        if taps != self.ids
            || start < tap_start
            || count > tap_rows
            || start - tap_start > u64::from(tap_rows - count)
        {
            return Err(Error::StaleFlintTaps);
        }
        if !taps_ready {
            return Err(Error::FlintTapsNotPrepared);
        }
        Ok(Window {
            offset: (start - tap_start).saturating_mul(row_bytes),
            rows: count,
            row_bytes,
        })
    }

    /// The prompt path's tap-order check (`backend.zig:423`): only the
    /// prepared tap ids are accepted.
    ///
    /// # Errors
    /// [`Error::UnsupportedFlintTaps`] for another tap order.
    pub fn check_prefill(&self, taps: &[u32]) -> Result<(), Error> {
        if taps != self.ids {
            Err(Error::UnsupportedFlintTaps)
        } else {
            Ok(())
        }
    }
}

/// Prepare Flint's DFlash2 taps (`backend.zig:406`): only with no active stream
/// caches and exactly the five published tap ids; then the backend's prepared
/// tap order is those ids (`:409`).
///
/// # Errors
/// [`Error::UnsupportedFlintTaps`] when a cache exists or the order differs.
pub fn prepare_features(active_caches: usize, taps: &[u32]) -> Result<PreparedTaps, Error> {
    if active_caches != 0 || taps != TAP_IDS {
        return Err(Error::UnsupportedFlintTaps);
    }
    Ok(PreparedTaps { ids: TAP_IDS })
}

/// Bytes of one captured row: `hidden * 5 * 2` (`backend.zig:418`).
#[must_use]
pub fn row_bytes(hidden: u32) -> u64 {
    u64::from(hidden) * 5 * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `backend.zig:470  test "Flint DFlash2 taps reject stale stream rows and another tap order before reading buffers"`.
    #[test]
    fn flint_dflash2_taps_reject_stale_stream_rows_and_another_tap_order_before_reading_buffers() {
        let bytes = row_bytes(2048);
        let b = prepare_features(0, &TAP_IDS).expect("prepared with no caches");
        let tap_start = 100;
        let tap_rows = 3;
        assert_eq!(
            b.features(&TAP_IDS, tap_start, tap_rows, true, 99, 1, bytes),
            Err(Error::StaleFlintTaps)
        );
        assert_eq!(
            b.features(&TAP_IDS, tap_start, tap_rows, true, 102, 2, bytes),
            Err(Error::StaleFlintTaps)
        );
        assert_eq!(
            b.features(&[5], tap_start, tap_rows, true, 100, 1, bytes),
            Err(Error::StaleFlintTaps)
        );
        assert_eq!(
            prepare_features(1, &TAP_IDS).map(|p| *p.ids()),
            Err(Error::UnsupportedFlintTaps)
        );
    }

    /// Port-added: the admitted window, prefill tap check, absent buffer and boundaries.
    #[test]
    fn port_added_admitted_window_prefill_check_and_boundaries() {
        let bytes = row_bytes(2048);
        assert_eq!(bytes, 20_480);
        let b = prepare_features(0, &TAP_IDS).expect("prepared");
        assert_eq!(
            b.features(&TAP_IDS, 100, 3, true, 101, 2, bytes),
            Ok(Window {
                offset: bytes,
                rows: 2,
                row_bytes: bytes,
            })
        );
        assert_eq!(
            b.features(&TAP_IDS, 100, 3, true, 100, 3, bytes),
            Ok(Window {
                offset: 0,
                rows: 3,
                row_bytes: bytes,
            })
        );
        assert_eq!(
            b.features(&TAP_IDS, 100, 3, true, 100, 4, bytes),
            Err(Error::StaleFlintTaps)
        );
        assert_eq!(
            b.features(&TAP_IDS, 100, 3, false, 100, 1, bytes),
            Err(Error::FlintTapsNotPrepared)
        );
        assert_eq!(b.check_prefill(&TAP_IDS), Ok(()));
        assert_eq!(
            b.check_prefill(&TAP_IDS[..4]),
            Err(Error::UnsupportedFlintTaps)
        );
        assert_eq!(
            prepare_features(0, &TAP_IDS[..4]),
            Err(Error::UnsupportedFlintTaps)
        );
        assert_eq!(*b.ids(), TAP_IDS);
    }
}
