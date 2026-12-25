//! Image and video input an engine serves, and `--vision`'s limits.
//!
//! Port of `zig/src/core/engine_vision.zig` (157 lines). Zig's records of
//! function pointers become traits; the data records stay structs.

use serde_json::Value as Json;

/// Why preparing an image, video or audio clip failed.
pub type PrepareError = Box<dyn std::error::Error + Send + Sync>;

/// An image's pixel size.
///
/// Upstream: `engine_vision.zig:18  pub const Size`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

/// One tower input of an image, and the tokens the placeholder expands to
/// around its rows.
///
/// Upstream: `engine_vision.zig:21  pub const Piece`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Piece {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub before: Vec<u32>,
    pub after: Vec<u32>,
}

/// An image prepared for the engine's tower: patches, patch grid, tokens and
/// a content hash.
///
/// Upstream: `engine_vision.zig:5  pub const PreparedImage`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedImage {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    /// Visible pixel height and width before padding, for towers with
    /// content-normalized positions.
    pub content_size: Option<[u32; 2]>,
    pub hash: u64,
    /// The image as tower inputs in order, each image tokens between
    /// `before` and `after`; empty: `pixels` alone.
    pub pieces: Vec<Piece>,
    /// Pixel size of the tower input the image was resized to; set by every
    /// family with an OCR reader.
    pub frame: Option<Size>,
}

/// How a request's images share `image_tokens`.
///
/// Upstream: `engine_vision.zig:25  pub const ImageShare`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageShare {
    #[default]
    Request,
    Fixed,
}

/// Image input an engine serves (`Info.vision`), and what a request may
/// hold.
///
/// Upstream: `engine_vision.zig:29  pub const Vision`.
pub trait Vision: Send + Sync {
    /// The image's bytes (any format the platform decodes) at most
    /// `max_tokens` tokens.
    ///
    /// # Errors
    /// The family's decoder refusal.
    fn prepare(&self, bytes: &[u8], max_tokens: u32) -> Result<PreparedImage, PrepareError>;

    /// The token the chat template writes once per image, expanded to the
    /// image's tokens.
    fn image_token(&self) -> u32;

    /// The tokens the template wraps an image in (the image token among
    /// them): text that spells one stays text.
    fn markers(&self) -> &[u32] {
        &[]
    }

    /// The content part type the template reads: OpenAI's, or "image" (most
    /// HF ones).
    fn part_type(&self) -> &str {
        "image_url"
    }

    /// Tokens the server writes around each image's rows (Nemotron Omni's
    /// `<img>` and `</img>`); None: the template's own.
    fn wrap(&self) -> Option<[u32; 2]> {
        None
    }

    /// Image tokens one request may hold in all.
    fn image_tokens(&self) -> u32;

    /// Images one request may hold.
    fn max_images(&self) -> u32;

    /// How the images share [`Vision::image_tokens`].
    fn image_share(&self) -> ImageShare {
        ImageShare::Request
    }

    /// Video input, when the engine's family reads it.
    fn video(&self) -> Option<&VideoOffer<'_>> {
        None
    }

    /// The engine's words for a prepare error the server cannot word (a
    /// decoder library it lacks); None: the server's.
    fn explain(&self, _err: &PrepareError) -> Option<&str> {
        None
    }
}

/// A frame decoder: the frames at the indices, each to the sink in order.
pub type DecodeFn<'s> = &'s dyn Fn(&[u32], &mut dyn FrameSink) -> Result<(), PrepareError>;

/// An audio clip's preparer.
pub type AudioPrepareFn<'v> =
    &'v (dyn Fn(&[u8], u32) -> Result<PreparedAudio, PrepareError> + Send + Sync);

/// A video's facts as the server's decoder reads them, and its frames on
/// request.
///
/// Upstream: `engine_vision.zig:53  pub const VideoSource`.
pub struct VideoSource<'s> {
    /// The stream's frame count.
    pub frames: u64,
    /// Its average frame rate, `rate_num / rate_den`.
    pub rate_num: u64,
    pub rate_den: u64,
    pub width: u32,
    pub height: u32,
    /// The frames at `indices` (ascending, distinct), each to the sink in
    /// order.
    pub decode: DecodeFn<'s>,
}

/// Where a decoded frame goes: RGB rows of `width` * 3 bytes, `stride` bytes
/// apart.
///
/// Upstream: `engine_vision.zig:64  pub const FrameSink`.
pub trait FrameSink {
    /// Takes frame `k`.
    ///
    /// # Errors
    /// The sink's refusal.
    fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<(), PrepareError>;
}

/// A video for the tower: each group of frames an image, its time in
/// seconds, and the words before it (`labels`).
///
/// Upstream: `engine_vision.zig:70  pub const PreparedVideo`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedVideo {
    pub groups: Vec<PreparedImage>,
    pub times: Vec<f64>,
    pub labels: Vec<String>,
}

/// Video input an engine serves (`Vision.video`): how a decoded video
/// becomes images and how the prompt holds them.
///
/// Upstream: `engine_vision.zig:73  pub const VideoOffer`.
pub struct VideoOffer<'v> {
    /// `src` at most `max_tokens` tokens and `max_frames` sampled frames.
    /// The safe port borrows the callback as a `Send + Sync` shared closure so
    /// `Info` and implementors stay `Send + Sync`, as `AudioOffer` does.
    pub prepare:
        &'v (dyn Fn(VideoSource<'_>, u32, u32) -> Result<PreparedVideo, PrepareError>
                 + Send
                 + Sync),
    /// The token the chat template writes once per video, expanded to its
    /// groups.
    pub video_token: u32,
    /// The text the template writes for a video, swapped for `video_token`'s
    /// text before encoding (Omni's `<video>`).
    pub video_text: &'v str,
    /// The tokens around each group's image tokens; the group's time follows
    /// as text.
    pub group_open: u32,
    pub group_close: u32,
    /// Qwen video groups place the timestamp before the rows marked by this
    /// token.
    pub time_first: Option<u32>,
    /// The tokens the template wraps a video in (the video token among
    /// them): text that spells one stays text.
    pub markers: Vec<u32>,
    /// Video tokens one request may hold in all.
    pub video_tokens: u32,
    /// Videos one request may hold.
    pub max_videos: u32,
    /// Frames sampled a video.
    pub max_frames: u32,
}

/// An audio clip prepared for the engine's encoder: samples, rows and a
/// content hash.
///
/// Upstream: `engine_vision.zig:112  pub const PreparedAudio`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedAudio {
    pub samples: Vec<f32>,
    pub tokens: u32,
    pub hash: u64,
}

/// Audio input an engine serves (`Info.audio`): a clip's bytes to encoder
/// input, and what a request may hold.
///
/// Upstream: `engine_vision.zig:116  pub const AudioOffer`. The safe port borrows
/// the prepare callback as a `Send + Sync` shared closure so `Info` itself stays
/// `Send + Sync` for the engine trait object.
pub struct AudioOffer<'v> {
    /// The clip's bytes (a WAV file) at most `max_tokens` rows.
    pub prepare: AudioPrepareFn<'v>,
    /// The template's once-a-clip token, expanded to its rows (0 from an
    /// engine; the server sets the locator's id).
    pub audio_token: u32,
    /// The audio locator text (config.json's audio_locator_tag).
    pub locator: &'v str,
    /// Audio rows one request may hold in all.
    pub audio_tokens: u32,
    /// Clips one request may hold.
    pub max_audios: u32,
}

impl<'v> Clone for AudioOffer<'v> {
    /// The offer's fields are shared references, so a clone copies the seam.
    fn clone(&self) -> AudioOffer<'v> {
        AudioOffer {
            prepare: self.prepare,
            audio_token: self.audio_token,
            locator: self.locator,
            audio_tokens: self.audio_tokens,
            max_audios: self.max_audios,
        }
    }
}

/// `--vision`'s limits (`Open.vision`); `image_tokens_set`: the flag given;
/// `image_share`: `--vision-image-share`'s value.
///
/// Upstream: `engine_vision.zig:129  pub const VisionOpen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionOpen {
    pub image_tokens: u32,
    pub image_tokens_set: bool,
    pub max_images: u32,
    pub video_tokens: u32,
    pub max_videos: u32,
    pub max_frames: u32,
    pub image_share: ImageShare,
}

impl Default for VisionOpen {
    fn default() -> VisionOpen {
        VisionOpen {
            image_tokens: 4096,
            image_tokens_set: false,
            max_images: 4,
            video_tokens: 16384,
            max_videos: 2,
            max_frames: 256,
            image_share: ImageShare::Request,
        }
    }
}

/// A `--vision` refusal.
///
/// Upstream: the error set of `engine_vision.zig:134  pub fn gate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    VisionWithoutTower,
    VisionNotLoaded,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::VisionWithoutTower => "vision without a tower",
            Error::VisionNotLoaded => "vision not loaded",
        })
    }
}

impl std::error::Error for Error {}

/// `--vision` against the checkpoint: given without a tower, refused by
/// name; a tower without it stays unread.
///
/// Upstream: `engine_vision.zig:134  pub fn gate`.
///
/// # Errors
/// `--vision` was given but the checkpoint has no vision tower.
pub fn gate(requested: bool, tower: bool) -> Result<bool, Error> {
    if requested && !tower {
        return Err(Error::VisionWithoutTower);
    }
    Ok(requested)
}

/// Whether config.json's bytes name a `vision_config` other than null; JSON
/// that does not parse counts as one.
///
/// Upstream: `engine_vision.zig:139  pub fn declared`.
pub fn declared(config: &[u8]) -> bool {
    let Ok(doc) = serde_json::from_slice::<Json>(config) else {
        return true;
    };
    let Json::Object(obj) = doc else {
        return true;
    };
    match obj.get("vision_config") {
        None => false,
        Some(vc) => !vc.is_null(),
    }
}

/// The gate's words for `model` ("this LFM2 checkpoint"): one format in
/// every family; None for any other error.
///
/// Upstream: `engine_vision.zig:147  pub fn words`.
pub fn words(model: &str, err: &(dyn std::error::Error + 'static)) -> Option<String> {
    match err.downcast_ref::<Error>() {
        Some(Error::VisionWithoutTower) => {
            Some(format!("--vision given but {model} has no vision tower"))
        }
        Some(Error::VisionNotLoaded) => Some(format!(
            "{model} has a vision tower; pass --vision to load it"
        )),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `engine_vision.zig:150  test "the gate refuses --vision
    /// without a tower by name and leaves a tower unread without --vision"`.
    #[test]
    fn the_gate_refuses_vision_without_a_tower_by_name() {
        assert_eq!(gate(true, false), Err(Error::VisionWithoutTower));
        assert!(gate(true, true).expect("a tower"));
        assert!(!gate(false, true).expect("unread"));
        assert!(!gate(false, false).expect("nothing"));
        let m = "this X checkpoint";
        assert_eq!(
            words(m, &Error::VisionWithoutTower).expect("words"),
            "--vision given but this X checkpoint has no vision tower"
        );
        assert_eq!(
            words(m, &Error::VisionNotLoaded).expect("words"),
            "this X checkpoint has a vision tower; pass --vision to load it"
        );
        assert!(words(m, &std::fmt::Error).is_none());
    }

    /// Upstream: `engine_vision.zig:161  test "a vision_config is declared
    /// unless absent or null"`.
    #[test]
    fn a_vision_config_is_declared_unless_absent_or_null() {
        assert!(declared(br#"{"vision_config":{"depth":2}}"#));
        assert!(declared(br#"{"vision_config":[]}"#));
        assert!(declared(br#"{"vision_config":"x"}"#));
        assert!(!declared(br#"{"vision_config":null}"#));
        assert!(!declared(br#"{"text_config":{}}"#));
        assert!(declared(b"not json"));
    }
}
