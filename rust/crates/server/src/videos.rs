//! Video input: video_url parts bounded as 0.6.6's vision/videos.py, decoded
//! by libtfvideo, prepared by the family.
//!
//! Port of `zig/src/server/videos.zig` (261 lines) over the ported
//! `tensorfold_core::tfvideo` safe wrapper and the engine's `VideoOffer`.

/// `videos.py`'s VideoLimits.
///
/// Upstream: `max_videos`..`total_s` (videos.zig:10).
pub const MAX_VIDEOS: usize = 2;
pub const MAX_BYTES: usize = 16 << 20;
pub const MAX_TOTAL_BYTES: usize = 20 << 20;
pub const MAX_SIDE: i64 = 8192;
pub const MAX_SECONDS: i64 = 3600;
pub const TIMEOUT_S: u64 = 20;
pub const TOTAL_S: u64 = 120;

/// A request's videos' shared budgets: bytes left and the downloads' deadline.
///
/// Upstream: `Budget` (videos.zig:20).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub used: usize,
    pub deadline: i128,
}

/// A frame group's time as the processor writes it: Python's
/// `f"{t:.1f} seconds"` (one decimal, an exact tie to even).
///
/// Upstream: `seconds` (videos.zig:156).
pub fn seconds(t: f64) -> String {
    // t * 10 exactly from the double's bits, rounded once, ties to even
    let bits: u64 = t.abs().to_bits();
    let biased: i32 = (bits >> 52) as i32;
    let m: u64 = (bits & ((1u64 << 52) - 1)) | if biased == 0 { 0 } else { 1u64 << 52 };
    let e: i32 = (if biased == 0 { 1 } else { biased }) - 1075;
    let x = m * 10; // under 2^57
    let mut r: u64 = 0;
    if e >= 0 {
        r = x << e.min(6) as u32;
    } else if e > -64 {
        let s = (-e) as u32;
        let q = x >> s;
        let rem = x & ((1u64 << s) - 1);
        let half = 1u64 << (s - 1);
        r = q + u64::from(rem > half || (rem == half && q & 1 == 1));
    }
    format!("{}.{} seconds", r / 10, r % 10)
}


fn bytes_of(
    fetch: Option<&crate::images::Fetch<'_>>,
    url: &str,
    b: &mut Budget,
) -> Result<Vec<u8>, crate::errors::Refused> {
    use crate::errors::Refused;
    let limit = MAX_BYTES.min(MAX_TOTAL_BYTES.saturating_sub(b.used));
    if limit == 0 {
        return Err(Refused::request(
            "video request exceeds the total byte or time limit",
        ));
    }
    let bytes = if url
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("data:"))
    {
        crate::images::data_bytes_of(url, limit, "video")?
    } else {
        if !url.starts_with("https://") {
            return Err(Refused::request(
                "videos require data URLs or public HTTPS URLs",
            ));
        }
        let Some(f) = fetch else {
            return Err(Refused::request(
                "video URLs are off on this server; send the video as a data URL, or start the server with --vision-urls",
            ));
        };
        if url.len() > crate::media_fetch::MAX_URL_CHARS {
            return Err(Refused::request("video URL is too long"));
        }
        let deadline = crate::media_fetch::within(b.deadline, TIMEOUT_S as i64);
        match (f.get)(url, limit, deadline, crate::media_fetch::VIDEO_MEDIA) {
            Ok(bytes) => bytes,
            Err(text) => return Err(Refused::request(text)),
        }
    };
    if bytes.is_empty() {
        return Err(Refused::request(
            "video is empty or exceeds the encoded byte limit",
        ));
    }
    b.used += bytes.len();
    Ok(bytes)
}

struct SinkAdapter<'a> {
    sink: &'a mut dyn tensorfold_engine::FrameSink,
}

impl tensorfold_core::tfvideo::FrameSink for SinkAdapter<'_> {
    fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<(), tensorfold_core::tfvideo::SinkError> {
        self.sink.take(k, rgb, width, height, stride)
    }
}

/// Video `i` (0-based) of the request at `url`, prepared within `max_tokens`
/// tokens.
///
/// Upstream: `prepare` (videos.zig:114).
pub fn prepare(
    offer: &tensorfold_engine::VideoOffer<'_>,
    fetch: Option<&crate::images::Fetch<'_>>,
    url: &str,
    i: usize,
    max_tokens: u32,
    b: &mut Budget,
) -> Result<tensorfold_engine::PreparedVideo, crate::errors::Refused> {
    use crate::errors::Refused;
    let bytes = bytes_of(fetch, url, b)?;
    let video = match tensorfold_core::tfvideo::Video::open(&bytes) {
        Ok(v) => v,
        Err(tensorfold_core::tfvideo::Error::NoLibrary) => {
            return Err(Refused::request(format!(
                "video {}: this server takes no video input: {}",
                i + 1,
                tensorfold_core::platform::optional_libraries::spec(
                    tensorfold_core::platform::optional_libraries::Id::Video
                )
                .message()
            )))
        }
        Err(tensorfold_core::tfvideo::Error::NoStream) => {
            return Err(Refused::request(format!(
                "video {}: the video has no video stream",
                i + 1
            )))
        }
        Err(tensorfold_core::tfvideo::Error::OutOfMemory) => {
            return Err(Refused::server("out of memory"))
        }
        Err(_) => {
            return Err(Refused::request(format!(
                "video {}: the video's bytes are invalid or unsupported; use MP4 or WebM (H.264, HEVC, VP8, VP9 or MPEG-4)",
                i + 1
            )))
        }
    };
    let info = video.info;
    if info.width <= 0 || info.height <= 0 || info.width > MAX_SIDE as i32 || info.height > MAX_SIDE as i32
    {
        return Err(Refused::request(format!(
            "video {}: video dimensions are missing or exceed the pixel limit",
            i + 1
        )));
    }
    if info.frames <= 0 || info.rate_num <= 0 || info.rate_den <= 0 {
        return Err(Refused::request(format!(
            "video {}: the video's frame count or rate is missing",
            i + 1
        )));
    }
    let length = info.frames as f64 * info.rate_den as f64 / info.rate_num as f64;
    if length > MAX_SECONDS as f64 {
        return Err(Refused::request(format!(
            "video {}: videos are limited to {} minutes",
            i + 1,
            MAX_SECONDS / 60
        )));
    }
    let decode = |indices: &[u32],
                  sink: &mut dyn tensorfold_engine::FrameSink|
     -> Result<(), tensorfold_engine::vision::PrepareError> {
        let mut adapter = SinkAdapter { sink };
        video
            .frames(indices, &mut adapter)
            .map_err(|e| Box::new(e) as tensorfold_engine::vision::PrepareError)
    };
    let src = tensorfold_engine::VideoSource {
        frames: info.frames as u64,
        rate_num: info.rate_num as u64,
        rate_den: info.rate_den as u64,
        width: info.width as u32,
        height: info.height as u32,
        decode: &decode,
    };
    (offer.prepare)(src, max_tokens, offer.max_frames).map_err(|e| {
        let name = e.to_string();
        if name == "VideoTooShort" {
            Refused::request(format!(
                "video {} is too short: sampled at 2 frames a second it gives no frame; send at least half a second",
                i + 1
            ))
        } else if name == "VideoTooLarge" {
            Refused::request(format!(
                "video {}: the visual-token budget (--vision-video-tokens) is too small for its frames",
                i + 1
            ))
        } else {
            Refused::request(format!(
                "video {}: the video's bytes are invalid or unsupported; use MP4 or WebM (H.264, HEVC, VP8, VP9 or MPEG-4)",
                i + 1
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `videos.zig:176  test "group times as Python's f\"{t:.1f}
    /// seconds\""`.
    #[test]
    fn group_times_as_python_formats_them() {
        assert_eq!(seconds(0.25), "0.2 seconds");
        assert_eq!(seconds(0.75), "0.8 seconds");
        assert_eq!(seconds(149.3), "149.3 seconds");
        let cases: [(f64, &str); 10] = [
            (0.05, "0.1"),
            (0.15, "0.1"),
            (0.35, "0.3"),
            (0.45, "0.5"),
            (1.25, "1.2"),
            (0.95, "0.9"),
            (9.95, "9.9"),
            (99.95, "100.0"),
            (0.0, "0.0"),
            (3599.95, "3599.9"),
        ];
        for (t, want) in cases {
            assert_eq!(seconds(t), format!("{want} seconds"), "{t}");
        }
    }

    /// Port-added: the limits mirror videos.py.
    #[test]
    fn limits_match_upstream_constants() {
        assert_eq!(MAX_VIDEOS, 2);
        assert_eq!(MAX_BYTES, 16 << 20);
        assert_eq!(MAX_TOTAL_BYTES, 20 << 20);
        assert_eq!(MAX_SIDE, 8192);
        assert_eq!(MAX_SECONDS, 3600);
        assert_eq!(TIMEOUT_S, 20);
        assert_eq!(TOTAL_S, 120);
    }
    /// Upstream: `videos.zig:190  test "video bytes: data URLs within the
    /// limits; URLs only with --vision-urls"`.
    #[test]
    fn video_bytes_data_urls_within_the_limits_and_urls_only_with_vision_urls() {
        let mut b = Budget {
            used: 0,
            deadline: 0,
        };
        assert_eq!(
            bytes_of(None, "data:video/mp4;base64,YWJj", &mut b).unwrap(),
            b"abc"
        );
        assert_eq!(b.used, 3);
        let err = bytes_of(None, "https://example.com/a.mp4", &mut b).unwrap_err();
        assert_eq!(
            err.message,
            "video URLs are off on this server; send the video as a data URL, or start the server with --vision-urls"
        );
        let err = bytes_of(None, "http://example.com/a.mp4", &mut b).unwrap_err();
        assert_eq!(err.message, "videos require data URLs or public HTTPS URLs");
        b.used = MAX_TOTAL_BYTES;
        let err = bytes_of(None, "data:video/mp4;base64,YWJj", &mut b).unwrap_err();
        assert_eq!(
            err.message,
            "video request exceeds the total byte or time limit"
        );
    }

}
