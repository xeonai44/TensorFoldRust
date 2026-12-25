//! POST /v1/slide/facts/{id}/pin, a durable pin or unpin under the same
//! lock as learning and deletion.
//!
//! Port of `zig/src/server/slide_pin.zig` (45 lines).

use serde_json::Value;

pub const PREFIX: &str = "/v1/slide/facts/";

/// The fact id a pin path names (upstream `slide_pin.zig:12 id`).
#[allow(clippy::result_unit_err)]
pub fn id(path: &str) -> Result<u32, ()> {
    if !path.starts_with(PREFIX) || !path.ends_with("/pin") {
        return Err(());
    }
    if path.len() <= PREFIX.len() + 4 {
        return Err(());
    }
    let raw = &path[PREFIX.len()..path.len() - 4];
    let n: u32 = raw.parse().map_err(|_| ())?;
    if n == 0 {
        return Err(());
    }
    Ok(n)
}

/// The body's pinned value: absent means true (upstream `slide_pin.zig:21
/// value`).
#[allow(clippy::result_unit_err)]
pub fn value(v: &Value) -> Result<bool, ()> {
    if !v.is_object() {
        return Err(());
    }
    match v.get("pinned") {
        None => Ok(true),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(()),
    }
}

#[cfg(target_os = "macos")]
pub async fn route(
    axum::extract::State(state): axum::extract::State<std::sync::Arc<crate::state::AppState>>,
    axum::extract::Path(id_str): axum::extract::Path<String>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    if body.len() > 32 * 1024 * 1024 {
        return crate::slide::refuse(400, "request body exceeds the 32 MiB limit");
    }
    let path = format!("{PREFIX}{id_str}/pin");
    let Ok(n) = id(&path) else {
        return crate::slide::refuse(400, "pin needs a positive fact id");
    };
    let parsed: Value = match serde_json::from_slice(if body.is_empty() {
        b"{}".as_slice()
    } else {
        &body
    }) {
        Ok(v) => v,
        Err(e) => return crate::slide::refuse(400, &e.to_string()),
    };
    let Ok(pinned) = value(&parsed) else {
        return crate::slide::refuse(400, "pinned must be true or false");
    };
    let state_for = state.clone();
    let result = tokio::task::spawn_blocking(move || {
        let folded = state_for
            .engine_info
            .as_ref()
            .is_some_and(|i| i.folded_memory);
        let guard = if folded {
            match state_for.teacher.try_lock() {
                Ok(g) => g,
                Err(_) => {
                    return Err((
                        503u16,
                        "a learn or delete request is running: send yours when it ends"
                            .to_string(),
                    ));
                }
            }
        } else {
            match crate::slide_forget::admit(&state_for) {
                Ok(g) => g,
                Err(r) => return Err((r.code, r.message)),
            }
        };
        let out = crate::slide_usage::pin(&state_for.slide, n, pinned);
        drop(guard);
        match out {
            Ok(()) => Ok(()),
            Err(e) => Err((
                match e {
                    crate::slide_usage::Error::NoSuchFact => 404,
                    crate::slide_usage::Error::FactNotLearned => 409,
                    _ => 500,
                },
                "the pin was not changed: the fact must be learned and its graph writable"
                    .to_string(),
            )),
        }
    })
    .await
    .unwrap_or_else(|_| Err((500, "the pin did not finish".to_string())));
    match result {
        Ok(()) => (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            format!("{{\"id\":{n},\"pinned\":{pinned}}}"),
        )
            .into_response(),
        Err((code, message)) => crate::slide::refuse(code, &message),
    }
}

#[cfg(target_os = "macos")]
use axum::response::IntoResponse;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `slide_pin.zig` "pin path ids and values are bounded"
    /// (upstream's own route tests exercise the same helpers).
    #[test]
    fn pin_path_ids_and_values_are_bounded() {
        assert_eq!(id("/v1/slide/facts/3/pin"), Ok(3));
        for bad in [
            "/v1/slide/facts/0/pin",
            "/v1/slide/facts//pin",
            "/v1/slide/facts/x/pin",
            "/v1/slide/facts/3/unpin",
            "/v1/slide/fact/3/pin",
        ] {
            assert_eq!(id(bad), Err(()), "{bad}");
        }
        assert_eq!(value(&json!({})), Ok(true));
        assert_eq!(value(&json!({"pinned": true})), Ok(true));
        assert_eq!(value(&json!({"pinned": false})), Ok(false));
        assert_eq!(value(&json!({"pinned": "yes"})), Err(()));
        assert_eq!(value(&json!([])), Err(()));
    }
}
