//! Content, role and reasoning deltas shared by the reply and wire
//! endpoints.
//!
//! Port of `zig/src/server/chat_delta.zig` (9 lines).

pub use crate::reply_text::delta_of;

/// The role delta that opens a reply (chat_delta.zig:5).
pub fn role() -> serde_json::Value {
    delta_of("role", "assistant")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_role_delta_names_the_assistant() {
        assert_eq!(role(), serde_json::json!({"role": "assistant"}));
        assert_eq!(
            delta_of("content", "hi"),
            serde_json::json!({"content": "hi"})
        );
    }
}
