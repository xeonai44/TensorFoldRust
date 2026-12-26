//! RADIO image input root host surface: the config loader, the decoder problem
//! words and the prompt's image tokens.
//!
//! Port of the host-testable parts of `zig/src/families/radio/radio.zig`
//! (lines 17-64). `Tower` (CUDA), `upload_test.zig` and container decoding need
//! a device or library and are not part of this slice.

use std::path::Path;

use tensorfold_core::tokenizer::Tokenizer;

use crate::config::{Config, Error as ConfigError};

pub use tensorfold_core::picture::decoder_problem;

/// The reserved token a video's `<video>` stands as before encoding: the
/// checkpoint's first spare special token.
pub const VIDEO_TOKEN: &str = "<SPECIAL_30>";

#[derive(Debug)]
pub enum LoadError {
    NoConfig,
    Config(ConfigError),
    Io,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::NoConfig => f.write_str("NoConfig"),
            LoadError::Config(e) => e.fmt(f),
            LoadError::Io => f.write_str("Io"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<ConfigError> for LoadError {
    fn from(e: ConfigError) -> LoadError {
        LoadError::Config(e)
    }
}

fn read(dir: &Path, name: &str) -> Result<Option<String>, LoadError> {
    match std::fs::read_to_string(dir.join(name)) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err(LoadError::Io),
    }
}

/// `dir`'s image side (config.json, preprocessor_config.json), or `None` with
/// `problem`; `Err(NoConfig)` without one.
/// Upstream: `radio.zig:21  pub fn load`.
///
/// # Errors
/// [`LoadError::NoConfig`] when config.json is absent, [`LoadError::Io`] for an
/// unreadable file, or the config parse refusal.
pub fn load(dir: &Path, problem: &mut String) -> Result<Option<Config>, LoadError> {
    let text = read(dir, "config.json")?.ok_or(LoadError::NoConfig)?;
    let pre = read(dir, "preprocessor_config.json")?;
    Ok(Config::parse(&text, pre.as_deref(), problem)?)
}

/// The prompt's image tokens: the placeholder the template writes, and the two
/// the processor wraps its rows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub image: u32,
    pub open: u32,
    pub close: u32,
    /// The token a video's placeholder becomes before encoding (the tokenizer
    /// has no `<video>` token); `None`: none.
    pub video: Option<u32>,
}

impl Marks {
    /// The marks from the tokenizer's special tokens; `None` when one is
    /// missing or the image token is not the config's.
    /// Upstream: `radio.zig:50  pub fn resolve`.
    #[must_use]
    pub fn resolve(t: &Tokenizer, c: &Config) -> Option<Marks> {
        let m = Marks {
            image: t.special_token_id("<image>")?,
            open: t.special_token_id("<img>")?,
            close: t.special_token_id("</img>")?,
            video: t.special_token_id(VIDEO_TOKEN),
        };
        if m.image == c.image_token {
            Some(m)
        } else {
            None
        }
    }

    /// The tokens user text may not spell (it stays text): the placeholder and
    /// its wrapper.
    /// Upstream: `radio.zig:61  pub fn markers`.
    #[must_use]
    pub fn markers(&self) -> [u32; 3] {
        [self.image, self.open, self.close]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors the module-wiring test at radio.zig:66 (host modules: config,
    /// image, video, position, weights, rows; tower is CUDA-only).
    #[test]
    fn root_host_modules_are_wired() {
        assert_eq!(crate::config::Config::SHUFFLE, 2);
        let _ = crate::image::grid;
        let _ = crate::video::prepare;
        let _ = crate::position::rows;
        let _ = crate::rows::plan;
        assert_eq!(VIDEO_TOKEN, "<SPECIAL_30>");
    }

    /// Mirrors the module-wiring test at radio.zig:76 (video_test host tests are
    /// ported; upload_test needs CUDA and is a documented gap).
    #[test]
    fn root_video_host_tests_are_wired() {
        // port-added: the second root block only imports the test files upstream.
        let marks = Marks {
            image: 1,
            open: 2,
            close: 3,
            video: Some(4),
        };
        assert_eq!(marks.markers(), [1, 2, 3]);
    }
}
