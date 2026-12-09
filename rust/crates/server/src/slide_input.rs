//! Lessons accept text, not chat message parts or image buffers that
//! their token-only examples cannot carry.
//!
//! Port of `zig/src/server/slide_input.zig` (40 lines).

use crate::json::field;
use serde_json::Value;

/// The lesson input's refusals (upstream slide_input.zig:5 Refused).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    ImagesNotSupported,
    TextRequired,
}

impl Refused {
    /// The refusal's message.
    pub fn message(self) -> &'static str {
        match self {
            Refused::ImagesNotSupported => {
                "Living Weights lessons take text only: images and message parts cannot be learned"
            }
            Refused::TextRequired => "text is required",
        }
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Refused {}

/// The lesson's text, refusing any media-bearing field before a model or
/// learner call (upstream slide_input.zig:14 read).
pub fn read(body: &Value) -> Result<&str, Refused> {
    for key in [
        "images",
        "image",
        "image_url",
        "input_image",
        "messages",
        "content",
    ] {
        if let Some(v) = field(body, key) {
            match v.as_array() {
                Some(a) if a.is_empty() => {}
                _ => return Err(Refused::ImagesNotSupported),
            }
        }
    }
    let text = field(body, "text").ok_or(Refused::TextRequired)?;
    if text.is_array() {
        return Err(Refused::ImagesNotSupported);
    }
    text.as_str().ok_or(Refused::TextRequired)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn media_bearing_lessons_refuse_before_any_model_or_learner_call() {
        // upstream slide_input.zig:24's test
        for raw in [
            json!({"text": "a fact", "images": [{}]}),
            json!({"text": "a fact", "image_url": "data:image/png;base64,AA=="}),
            json!({"text": [{"type": "image_url", "image_url": {"url": "x"}}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
        ] {
            assert_eq!(read(&raw), Err(Refused::ImagesNotSupported), "{raw}");
        }
        let text = json!({"text": "an image of a bridge", "images": [], "source": "chat"});
        assert_eq!(read(&text), Ok("an image of a bridge"));
        assert_eq!(read(&json!({})), Err(Refused::TextRequired));
        assert_eq!(read(&json!({"text": 7})), Err(Refused::TextRequired));
        assert_eq!(
            Refused::ImagesNotSupported.message(),
            "Living Weights lessons take text only: images and message parts cannot be learned"
        );
    }
}
