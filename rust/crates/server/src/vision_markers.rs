//! Vision parsing accepts only added-token markers, which request provenance
//! can exclude from matching.
//!
//! Port of `zig/src/server/vision_markers.zig` (20 lines). The Zig `Text`
//! vtable's `isAdded` becomes a predicate closure, so the check is pure and
//! host-testable without a tokenizer fixture. The startup refusal that calls
//! it (`server.zig:146`, `error.InvalidVisionMarkers`) stays with the
//! port's engine-open path.

/// The video markers that must be added tokens: the video token, the group
/// boundary tokens, the template's wrappers and the optional timestamp token.
///
/// Upstream: `api.Vision.video`'s fields (engine_vision.zig:73 `VideoOffer`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoMarkers {
    pub video_token: u32,
    pub group_open: u32,
    pub group_close: u32,
    pub markers: Vec<u32>,
    pub time_first: Option<u32>,
}

/// The image markers that must be added tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VisionMarkers {
    pub image_token: u32,
    pub markers: Vec<u32>,
    pub wrap: Option<[u32; 2]>,
    pub video: Option<VideoMarkers>,
}

/// The first unsafe marker, including wrappers and optional video timestamps;
/// None when every marker is an added token.
///
/// Upstream: `firstUnsafe` (vision_markers.zig:6).
pub fn first_unsafe(
    is_added: impl Fn(u32) -> bool,
    vision: &VisionMarkers,
) -> Option<u32> {
    if !is_added(vision.image_token) {
        return Some(vision.image_token);
    }
    if let Some(&id) = vision.markers.iter().find(|&&id| !is_added(id)) {
        return Some(id);
    }
    if let Some(ids) = vision.wrap {
        for id in ids {
            if !is_added(id) {
                return Some(id);
            }
        }
    }
    if let Some(video) = &vision.video {
        if !is_added(video.video_token) {
            return Some(video.video_token);
        }
        if !is_added(video.group_open) {
            return Some(video.group_open);
        }
        if !is_added(video.group_close) {
            return Some(video.group_close);
        }
        if let Some(&id) = video.markers.iter().find(|&&id| !is_added(id)) {
            return Some(id);
        }
        if let Some(id) = video.time_first {
            if !is_added(id) {
                return Some(id);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `vision_markers_test.zig:76  test "vision markers: plain vocabulary entries cannot become image or video markers"` (the pure `firstUnsafe` walks; the tokenizer/Server.init startup refusal is the port's engine-open gap).
    #[test]
    fn plain_vocabulary_entries_cannot_become_image_or_video_markers() {
        let image = 10u32;
        let video = 11u32;
        let open = 12u32;
        let close = 13u32;
        let bad = 800u32;
        let valid = VisionMarkers {
            image_token: image,
            markers: vec![open, image, close],
            wrap: Some([open, close]),
            video: Some(VideoMarkers {
                video_token: video,
                group_open: open,
                group_close: close,
                markers: vec![open, video, close],
                time_first: Some(video),
            }),
        };
        let added = |id: u32| id != bad;
        assert_eq!(first_unsafe(added, &valid), None);
        // the tokenizer has no added-token hook: every marker is unsafe
        assert_eq!(first_unsafe(|_| false, &valid), Some(image));

        let mut cases = Vec::new();
        let mut invalid = valid.clone();
        invalid.image_token = bad;
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.markers = vec![bad];
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.wrap = Some([open, bad]);
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.video.as_mut().unwrap().video_token = bad;
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.video.as_mut().unwrap().group_open = bad;
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.video.as_mut().unwrap().group_close = bad;
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.video.as_mut().unwrap().markers = vec![bad];
        cases.push(invalid);
        let mut invalid = valid.clone();
        invalid.video.as_mut().unwrap().time_first = Some(bad);
        cases.push(invalid);
        assert_eq!(cases.len(), 8);
        for invalid in cases {
            assert_eq!(first_unsafe(added, &invalid), Some(bad));
        }
    }
}
