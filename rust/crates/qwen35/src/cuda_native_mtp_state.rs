//! Qwen3.5 CUDA native MTP normalized prefill views: the pure View range and
//! expiry rules over lanes stream pointers.
//!
//! Port of `zig/src/families/qwen3_5/cuda_native_mtp_state.zig` (97 lines) and
//! its three inline tests.

use std::fmt;

use tensorfold_lanes::backend::Normalized;
use tensorfold_lanes::Stream;

/// The pass's normalized-view bookkeeping for one stream chunk.
/// Upstream: `cuda_native_mtp_state.zig:5  pub const View`.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub stream: *const Stream<'a>,
    pub chunk_start: usize,
    pub end: usize,
    pub valid_from: usize,
    pub epoch: u64,
}

fn same_stream(view: *const Stream<'_>, stream: &Stream<'_>) -> bool {
    std::ptr::eq(view.cast::<()>(), (stream as *const Stream<'_>).cast::<()>())
}

/// The error names of the upstream module's error union.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MtpNormalizedViewExpired,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::MtpNormalizedViewExpired => f.write_str("MtpNormalizedViewExpired"),
        }
    }
}

impl std::error::Error for Error {}

/// The normalized row view for `[start, start + count)` when the live view is
/// current and covers it, else None.
/// Upstream: `cuda_native_mtp_state.zig:7  pub fn normalizedFeatures`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn normalized_features(
    view: Option<View<'_>>,
    mtp: bool,
    stream: &Stream<'_>,
    epoch: u64,
    cache_written: u64,
    start: u64,
    count: u32,
    buffer: u64,
    row_bytes: usize,
) -> Option<Normalized> {
    let v = view?;
    let requested_end = start.checked_add(u64::from(count))?;
    let chunk_start = v.chunk_start as u64;
    let end = v.end as u64;
    if !mtp
        || !same_stream(v.stream, stream)
        || v.epoch != epoch
        || cache_written != end
        || start < chunk_start
        || requested_end > end
    {
        return None;
    }
    let norm_start = start.max(v.valid_from as u64);
    let norm_end = requested_end.min(end);
    let norm_rows = norm_end.saturating_sub(norm_start);
    let byte_offset = (norm_start - chunk_start).checked_mul(row_bytes as u64)?;
    Some(Normalized {
        buffer,
        byte_offset,
        start: norm_start,
        rows: norm_rows as u32,
        row_bytes: row_bytes as u32,
    })
}

/// Whether the requested suffix overlaps the expected view's required rows and
/// a refreshed normalized view is needed.
/// Upstream: `cuda_native_mtp_state.zig:23  pub fn directSuffixRequired`.
#[must_use]
pub fn direct_suffix_required(
    expected: Option<View<'_>>,
    stream: &Stream<'_>,
    start: u64,
    count: u32,
) -> bool {
    let Some(v) = expected else {
        return false;
    };
    if !same_stream(v.stream, stream) || stream.prompt_len == 0 {
        return false;
    }
    let Some(request_end) = start.checked_add(u64::from(count)) else {
        return true;
    };
    let required_start = v.valid_from as u64;
    let prompt_last = (stream.prompt_len - 1) as u64;
    let required_end = (v.end as u64).min(prompt_last);
    required_start < required_end && start < required_end && request_end > required_start
}

fn final_prompt_row(stream: &Stream<'_>, start: u64, count: u32) -> bool {
    stream.prompt_len > 0 && count == 1 && start == (stream.prompt_len - 1) as u64
}

/// The normalized view, or `MtpNormalizedViewExpired` when an expired direct
/// suffix is required; the final prompt row and prefix paths return None.
/// Upstream: `cuda_native_mtp_state.zig:34  pub fn normalizedFeaturesOrExpired`.
///
/// # Errors
/// [`Error::MtpNormalizedViewExpired`] when the required suffix view expired.
#[allow(clippy::too_many_arguments)]
pub fn normalized_features_or_expired(
    expected: Option<View<'_>>,
    view: Option<View<'_>>,
    mtp: bool,
    stream: &Stream<'_>,
    epoch: u64,
    cache_written: u64,
    start: u64,
    count: u32,
    buffer: u64,
    row_bytes: usize,
) -> Result<Option<Normalized>, Error> {
    if final_prompt_row(stream, start, count) {
        return Ok(None);
    }
    let normalized = normalized_features(
        view,
        mtp,
        stream,
        epoch,
        cache_written,
        start,
        count,
        buffer,
        row_bytes,
    );
    if normalized.is_none() && direct_suffix_required(expected, stream, start, count) {
        return Err(Error::MtpNormalizedViewExpired);
    }
    Ok(normalized)
}

/// Drop both views when `stream` is the expected view's stream.
/// Upstream: `cuda_native_mtp_state.zig:42  pub fn release`.
pub fn release<'a>(
    normalized: &mut Option<View<'a>>,
    expected: &mut Option<View<'a>>,
    stream: &Stream<'_>,
) {
    if let Some(view) = *expected {
        if same_stream(view.stream, stream) {
            *expected = None;
            *normalized = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::stream::Spec;

    fn stream(id: &str) -> Stream<'_> {
        Stream::init(Spec::new(id, &[1, 2, 3], 1))
    }

    /// Mirrors cuda_native_mtp_state.zig:47 (MTP normalized prefill views
    /// reject stale stream, epoch, cache, and range).
    #[test]
    fn mtp_normalized_prefill_views_reject_stale_stream_epoch_cache_and_range() {
        let mut a = stream("a");
        let mut b = stream("b");
        let stream: &Stream<'_> = &a;
        let other: &Stream<'_> = &b;
        let view = View {
            stream: stream as *const Stream<'_>,
            chunk_start: 100,
            end: 200,
            valid_from: 150,
            epoch: 7,
        };
        let valid = normalized_features(
            Some(view),
            true,
            stream,
            7,
            200,
            140,
            40,
            0x1000,
            64,
        )
        .unwrap();
        assert_eq!(150u64, valid.start);
        assert_eq!(30u32, valid.rows);
        assert_eq!(3200u64, valid.byte_offset);
        assert!(
            normalized_features(Some(view), false, stream, 7, 200, 140, 40, 0x1000, 64)
                .is_none()
        );
        assert!(
            normalized_features(Some(view), true, other, 7, 200, 140, 40, 0x1000, 64)
                .is_none()
        );
        assert!(
            normalized_features(Some(view), true, stream, 8, 200, 140, 40, 0x1000, 64)
                .is_none()
        );
        assert!(
            normalized_features(Some(view), true, stream, 7, 199, 140, 40, 0x1000, 64)
                .is_none()
        );
        assert!(
            normalized_features(Some(view), true, stream, 7, 200, 99, 40, 0x1000, 64)
                .is_none()
        );
        assert!(
            normalized_features(Some(view), true, stream, 7, 200, 180, 21, 0x1000, 64)
                .is_none()
        );
        assert!(
            normalized_features(
                Some(view),
                true,
                stream,
                7,
                200,
                u64::MAX - 2,
                4,
                0x1000,
                64
            )
            .is_none()
        );
        let _ = (&mut a, &mut b);
    }

    /// Mirrors cuda_native_mtp_state.zig:66 (MTP normalized suffix expiry fails
    /// closed while prefix and final-row paths remain valid).
    #[test]
    fn mtp_normalized_suffix_expiry_fails_closed() {
        let mut target = stream("target");
        target.prompt_len = 8192;
        let mut other = stream("other");
        other.prompt_len = 8192;
        let stream: &Stream<'_> = &target;
        let view = View {
            stream: stream as *const Stream<'_>,
            chunk_start: 4096,
            end: 8192,
            valid_from: 7935,
            epoch: 7,
        };

        let valid = normalized_features_or_expired(
            Some(view),
            Some(view),
            true,
            stream,
            7,
            8192,
            4096,
            4095,
            0x1000,
            64,
        )
        .unwrap();
        assert_eq!(7935u64, valid.unwrap().start);
        assert_eq!(256u32, valid.unwrap().rows);

        assert_eq!(
            Err(Error::MtpNormalizedViewExpired),
            normalized_features_or_expired(
                Some(view),
                None,
                true,
                stream,
                7,
                8192,
                4096,
                4095,
                0x1000,
                64
            )
        );
        assert_eq!(
            Err(Error::MtpNormalizedViewExpired),
            normalized_features_or_expired(
                Some(view),
                Some(view),
                true,
                stream,
                8,
                8192,
                4096,
                4095,
                0x1000,
                64
            )
        );
        assert!(
            normalized_features_or_expired(
                Some(view),
                None,
                true,
                stream,
                7,
                8192,
                4096,
                3839,
                0x1000,
                64
            )
            .unwrap()
            .is_none()
        );
        assert!(
            normalized_features_or_expired(
                Some(view),
                Some(view),
                true,
                stream,
                7,
                8192,
                8191,
                1,
                0x1000,
                64
            )
            .unwrap()
            .is_none()
        );
        assert!(
            normalized_features_or_expired(
                Some(view),
                None,
                true,
                stream,
                8,
                8192,
                8191,
                1,
                0x1000,
                64
            )
            .unwrap()
            .is_none()
        );
        assert!(
            normalized_features_or_expired(
                Some(view),
                None,
                true,
                &other,
                7,
                8192,
                4096,
                4095,
                0x1000,
                64
            )
            .unwrap()
            .is_none()
        );
        assert!(
            normalized_features_or_expired(
                None,
                None,
                true,
                stream,
                7,
                8192,
                4096,
                4095,
                0x1000,
                64
            )
            .unwrap()
            .is_none()
        );
    }

    /// Mirrors cuda_native_mtp_state.zig:88 (MTP normalized views release only
    /// with their stream).
    #[test]
    fn mtp_normalized_views_release_only_with_their_stream() {
        let target = stream("target");
        let other = stream("other");
        let view = View {
            stream: &target as *const Stream<'_>,
            chunk_start: 100,
            end: 200,
            valid_from: 150,
            epoch: 7,
        };
        let mut normalized = Some(view);
        let mut expected = normalized;
        release(&mut normalized, &mut expected, &other);
        assert!(normalized.is_some() && expected.is_some());
        release(&mut normalized, &mut expected, &target);
        assert!(normalized.is_none() && expected.is_none());
    }
}
