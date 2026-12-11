//! What a server needs to turn a speech request into ZONOS3 Mini's prompt
//! rows, with no GPU code behind it.
//!
//! Port of `zig/src/families/zonos3/request.zig` (20 lines).

pub use crate::config;
pub use crate::prompt;
pub use crate::release;
pub use crate::voices;

/// The release's sampling defaults (registries/generation.json).
pub const TEMPERATURE: f32 = 0.75;
pub const TOP_P: f32 = 0.69;
pub const TOP_K: u32 = 80;
/// Silence frames prefilled after the text: the reference servers' default.
pub const SILENCE_FRAMES: usize = 3;
/// The longest reference prefix: 60 s of the codec's 15 frames a second.
pub const REFERENCE_FRAMES: usize = 900;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the constants; this one pins that the release
    /// defaults are the sampler's own defaults.
    #[test]
    fn the_release_defaults_match_the_sampler_defaults() {
        let s = crate::sampler::Sampling::default();
        assert_eq!(TEMPERATURE, s.temperature);
        assert_eq!(TOP_P, s.top_p);
        assert_eq!(TOP_K, s.top_k);
    }
}
