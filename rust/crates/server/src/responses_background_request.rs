//! What a background request needs: a boolean, a stored response to poll,
//! and no stream on the POST.
//!
//! Port of `zig/src/server/responses_background_request.zig` (11 lines).

use crate::errors::Refused;
use crate::json;

/// Why a background request is refused, or the refusal itself: `background`
/// must be a boolean, `store` must be on to poll it, and the POST must not
/// stream (responses_background_request.zig:6). An absent `background` is a
/// refusal (upstream unwraps it; the port never panics).
///
/// # Errors
/// The named refusal.
pub fn validate(body: &serde_json::Value, store: bool) -> Result<(), Refused> {
    if !body
        .get("background")
        .is_some_and(serde_json::Value::is_boolean)
    {
        return Err(Refused::request("background must be a boolean"));
    }
    if !store {
        return Err(Refused::request(
            "background: true needs store: true (the default): GET /v1/responses/{id} polls the stored response",
        ));
    }
    if json::truthy_field(body, "stream") {
        return Err(Refused::request(
            "background: true with stream: true is not supported: send stream: false and poll GET /v1/responses/{id}",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A boolean background needs a store and no stream
    /// (responses_background_request.zig:6).
    #[test]
    fn a_background_request_needs_a_store_and_no_stream() {
        assert!(validate(&json!({"background": true}), true).is_ok());
        // not a boolean, or absent
        assert_eq!(
            validate(&json!({"background": "yes"}), true)
                .err()
                .map(|r| r.message),
            Some("background must be a boolean".to_owned())
        );
        assert_eq!(
            validate(&json!({}), true).err().map(|r| r.message),
            Some("background must be a boolean".to_owned())
        );
        // no store
        assert_eq!(
            validate(&json!({"background": true}), false).err().map(|r| r.message),
            Some("background: true needs store: true (the default): GET /v1/responses/{id} polls the stored response".to_owned())
        );
        // a stream on the POST
        assert_eq!(
            validate(&json!({"background": true, "stream": true}), true).err().map(|r| r.message),
            Some("background: true with stream: true is not supported: send stream: false and poll GET /v1/responses/{id}".to_owned())
        );
    }
}
