//! Image and audio inputs a request carries, beside the prompt.
//!
//! Port of the `Image` and `Audio` records of `zig/src/core/lanes/stream.zig`
//! (lines 104-116), re-exported through `engine_api.zig`. The lanes crate has
//! its own copies for the stream core (`lanes::stream::Image`/`Audio`); this
//! crate keeps matching records because the engine contract sits below the
//! lanes crate in the dependency graph. The field names, defaults and comments
//! mirror upstream exactly.

/// One image of a request (`Request.images`): the tower's input and the
/// placeholder rows its output replaces.
///
/// Upstream: `lanes/stream.zig:104  pub const Image`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Image<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub at: u32,
    pub tokens: u32,
    /// Visible pixel height and width before padding, for towers with
    /// content-normalized positions.
    pub content_size: Option<[u32; 2]>,
    /// `core/picture/identity.zig`'s: the bytes and the grid, as the prompt
    /// cache's key names the image.
    pub hash: u64,
}

/// One audio clip of a prompt: 16 kHz mono samples for the `tokens`
/// placeholder rows from `at`; `hash` keys the cache.
///
/// Upstream: `lanes/stream.zig:116  pub const Audio`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Audio<'a> {
    pub samples: &'a [f32],
    pub at: u32,
    pub tokens: u32,
    pub hash: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the defaults match the Zig field defaults (`content_size =
    /// null`, `hash = 0`, empty slices).
    #[test]
    fn image_and_audio_defaults_match_upstream() {
        let image = Image::default();
        assert!(image.pixels.is_empty());
        assert_eq!((image.gh, image.gw, image.at, image.tokens), (0, 0, 0, 0));
        assert_eq!(image.content_size, None);
        assert_eq!(image.hash, 0);
        let audio = Audio::default();
        assert!(audio.samples.is_empty());
        assert_eq!((audio.at, audio.tokens, audio.hash), (0, 0, 0));
        let pixels = [0.5f32, -0.5];
        let image = Image {
            pixels: &pixels,
            gh: 2,
            gw: 3,
            at: 4,
            tokens: 6,
            content_size: Some([4, 3]),
            hash: 7,
        };
        assert_eq!(image.pixels, &pixels);
        assert_eq!(image.content_size, Some([4, 3]));
        let audio = Audio {
            samples: &pixels,
            at: 1,
            tokens: 2,
            hash: 3,
        };
        assert_eq!(audio.samples, &pixels);
        assert_eq!(audio.hash, 3);
    }
}
