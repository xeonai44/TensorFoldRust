//! Read the bound stream's MTP probabilities before the common lane policy
//! sizes its verify window.
//!
//! Port of `zig/src/families/nemotron/cuda_mtp_policy.zig` (29 lines). The
//! Zig comptime `Ops` seam becomes the [`Ops`] trait over a [`PolicyBackend`];
//! the common cumulative rule is `tensorfold_lanes::mtp_policy`.

use tensorfold_lanes::mtp_policy::{self, DraftError};
use tensorfold_lanes::stream::Stream;

use crate::cuda_mtp::MAX_CHAIN;

/// The bound backend fields the policy reads: its MTP confidence switch, its
/// head and the lane sequence for a stream (upstream `b.mtp_confidence`,
/// `b.head`, `b.lanes.getPtr(s)`).
pub trait PolicyBackend {
    type Seq;
    type DownloadError;

    fn mtp_confidence(&self) -> Option<f64>;
    fn has_head(&self) -> bool;
    fn lane_seq(&self, s: *const Stream<'_>) -> Option<Self::Seq>;
}

/// The device seam supplying binding and a completed raw probability copy
/// (upstream `comptime Ops: type` with `bind` and `download`).
pub trait Ops<B: PolicyBackend> {
    fn bind(b: &mut B, seq: B::Seq);
    fn download(b: &mut B, raw: &mut [f32]) -> Result<(), B::DownloadError>;
}

/// The policy read's refusals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error<E> {
    UnknownStream,
    BadDraftCount,
    BadDraftProbability,
    Download(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnknownStream => f.write_str("UnknownStream"),
            Error::BadDraftCount => f.write_str("BadDraftCount"),
            Error::BadDraftProbability => f.write_str("BadDraftProbability"),
            Error::Download(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

impl<E> From<DraftError> for Error<E> {
    fn from(e: DraftError) -> Self {
        match e {
            DraftError::BadDraftCount => Error::BadDraftCount,
            DraftError::BadDraftProbability => Error::BadDraftProbability,
        }
    }
}

/// The production entry: read the bound stream's probabilities through `Ops`
/// (upstream `probabilities`, cuda_mtp_policy.zig:5).
///
/// # Errors
/// [`Error::UnknownStream`] when the stream has no lane, `BadDraftCount` past
/// [`MAX_CHAIN`], `BadDraftProbability` for a probability outside [0, 1], or
/// the `Ops::download` failure.
pub fn probabilities<B: PolicyBackend, O: Ops<B>>(
    b: &mut B,
    s: *const Stream<'_>,
    out: &mut [f64],
) -> Result<bool, Error<B::DownloadError>> {
    read::<B, O>(b, s, out)
}

/// The production read boundary, with binding and completed copying supplied
/// for device-free owner checks (upstream `read`, cuda_mtp_policy.zig:19).
///
/// # Errors
/// As [`probabilities`].
pub fn read<B: PolicyBackend, O: Ops<B>>(
    b: &mut B,
    s: *const Stream<'_>,
    out: &mut [f64],
) -> Result<bool, Error<B::DownloadError>> {
    if b.mtp_confidence().is_none() || !b.has_head() {
        return Ok(false);
    }
    if out.len() > MAX_CHAIN {
        return Err(Error::BadDraftCount);
    }
    if out.is_empty() {
        return Ok(true);
    }
    let seq = b.lane_seq(s).ok_or(Error::UnknownStream)?;
    O::bind(b, seq);
    let mut raw = [0f32; MAX_CHAIN];
    O::download(b, &mut raw[..out.len()]).map_err(Error::Download)?;
    mtp_policy::cumulative(&raw[..out.len()], out)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeBackend {
        confidence: Option<f64>,
        head: bool,
        streams: Vec<usize>,
        seqs: Vec<u64>,
        bound: Option<u64>,
        downloads: usize,
        next_raw: Vec<f32>,
        fail_download: bool,
    }

    struct FakeOps;

    impl PolicyBackend for FakeBackend {
        type Seq = u64;
        type DownloadError = &'static str;

        fn mtp_confidence(&self) -> Option<f64> {
            self.confidence
        }
        fn has_head(&self) -> bool {
            self.head
        }
        fn lane_seq(&self, s: *const Stream<'_>) -> Option<u64> {
            let key = s as usize;
            self.streams
                .iter()
                .position(|&p| p == key)
                .map(|i| self.seqs[i])
        }
    }

    impl Ops<FakeBackend> for FakeOps {
        fn bind(b: &mut FakeBackend, seq: u64) {
            b.bound = Some(seq);
        }
        fn download(b: &mut FakeBackend, raw: &mut [f32]) -> Result<(), &'static str> {
            b.downloads += 1;
            if b.fail_download {
                return Err("download failed");
            }
            for (dst, src) in raw.iter_mut().zip(&b.next_raw) {
                *dst = *src;
            }
            Ok(())
        }
    }

    fn backend() -> FakeBackend {
        FakeBackend {
            confidence: Some(0.5),
            head: true,
            streams: Vec::new(),
            seqs: Vec::new(),
            bound: None,
            downloads: 0,
            next_raw: vec![0.5, 0.5, 0.5],
            fail_download: false,
        }
    }

    /// Port-added: the early exits, the bad-count guard, stream lookup,
    /// binding/download ordering and the cumulative chances through
    /// `lanes::mtp_policy`.
    #[test]
    fn policy_read_checks_head_confidence_bounds_and_cumulative_chances() {
        let dummy = std::ptr::NonNull::<Stream<'_>>::dangling().as_ptr();
        let mut b = backend();

        // no confidence or no head: false without touching the lanes
        b.confidence = None;
        let mut out = [0f64; 3];
        assert_eq!(Ok(false), read::<FakeBackend, FakeOps>(&mut b, dummy, &mut out));
        b.confidence = Some(0.5);
        b.head = false;
        assert_eq!(Ok(false), read::<FakeBackend, FakeOps>(&mut b, dummy, &mut out));
        assert_eq!(0, b.downloads);

        // a count past MAX_CHAIN refuses before stream lookup
        b.head = true;
        let mut too_long = [0f64; MAX_CHAIN + 1];
        assert!(matches!(
            read::<FakeBackend, FakeOps>(&mut b, dummy, &mut too_long),
            Err(Error::BadDraftCount)
        ));
        // zero drafts true
        assert_eq!(Ok(true), read::<FakeBackend, FakeOps>(&mut b, dummy, &mut []));
        // an unknown stream refuses without download
        assert_eq!(
            Err(Error::UnknownStream),
            read::<FakeBackend, FakeOps>(&mut b, dummy, &mut out)
        );

        // a known stream binds its sequence then downloads cumulative chances
        b.streams.push(dummy as usize);
        b.seqs.push(77);
        assert_eq!(Ok(true), read::<FakeBackend, FakeOps>(&mut b, dummy, &mut out));
        assert_eq!(Some(77), b.bound);
        assert_eq!(1, b.downloads);
        assert_eq!([0.5, 0.25, 0.125], out);
        assert_eq!(Ok(true), probabilities::<FakeBackend, FakeOps>(&mut b, dummy, &mut out));

        // the cumulative rule refuses a probability outside [0, 1]
        b.next_raw = vec![0.5, 1.5, 0.5];
        assert_eq!(
            Err(Error::BadDraftProbability),
            read::<FakeBackend, FakeOps>(&mut b, dummy, &mut out)
        );
        // and a download failure propagates
        b.fail_download = true;
        assert_eq!(
            Err(Error::Download("download failed")),
            read::<FakeBackend, FakeOps>(&mut b, dummy, &mut out)
        );
    }
}
