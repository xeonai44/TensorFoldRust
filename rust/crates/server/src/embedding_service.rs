//! Embedding request admission, vector planning and terminal mapping.
//!
//! Host port of the host-safe portions of `zig/src/server/embeddings.zig`
//! (`reply` `:16`-`:44`): capability and served-model guards, the checked
//! full-width vector allocation filled with NaN (`:26`-`:28`), the client
//! gone check (`:30`-`:31`), submit-error mapping to wait reasons (`:32`-`:37`)
//! and terminal completion mapping (`:38`-`:42`).
//!
//! Labelled adaptations:
//!
//! * The request parser and response encoder (`embedding_request.zig`,
//!   `embedding_response.zig`) are not duplicated here; their host ports are
//!   concurrent work. This module stops at the admitted capabilities and the
//!   vector plan, and callers pass the parsed input's ends count.
//! * `prompt_only_wait.zig`'s engine wait is likewise concurrent work; the
//!   terminal outcome is represented by the small [`Ended`] mirror and mapped
//!   here exactly as `reply`'s switch does.
//! * Rust's `Refused` carries no wait code, so [`ServiceRefusal`] pairs the
//!   existing refusal with the optional [`Wait`] the HTTP error layer keys on.
//! * The engine request/sink plumbing and HTTP `post`/`refused` helpers stay
//!   with the route layer; no device, network or allocation-failure seam is
//!   touched.

use crate::errors::{Kind, Refused};
use crate::json;
use crate::wait_reason::{self, Wait};
use serde_json::Value;
use tensorfold_engine::{PRESSURE_MESSAGE, SubmitError};
use tensorfold_lanes::embedding::Info as EmbeddingInfo;

/// The capabilities `reply` reads from `srv.info` and `srv.config`.
///
/// Upstream reads `srv.info.embeddings`, `srv.info.capability(.text_generation)`
/// and `srv.config.model_ids` (`embeddings.zig:17`-`:23`).
#[derive(Clone, Copy, Debug)]
pub struct Capabilities<'a> {
    /// The embedding surface's facts, or None when the model produces none.
    pub embeddings: Option<&'a EmbeddingInfo<'a>>,
    /// `srv.info.capability(.text_generation)`.
    pub text_generation: bool,
    /// `srv.config.model_ids`.
    pub model_ids: &'a [&'a str],
}

/// A refusal with the optional retryable wait code upstream stores on `Cx`.
///
/// Upstream `Cx.code` (errors.zig:32) is set by `cx.wait` for capacity
/// refusals; the HTTP error body emits it as the OpenAI `code` field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceRefusal {
    pub refused: Refused,
    pub wait: Option<Wait>,
}

impl ServiceRefusal {
    fn request(message: &'static str) -> ServiceRefusal {
        ServiceRefusal {
            refused: Refused::request(message),
            wait: None,
        }
    }

    fn server(message: &'static str) -> ServiceRefusal {
        ServiceRefusal {
            refused: Refused::server(message),
            wait: None,
        }
    }

    #[must_use]
    fn capacity(wait: Wait) -> ServiceRefusal {
        ServiceRefusal {
            refused: Refused::capacity(wait.message),
            wait: Some(wait),
        }
    }

    /// The HTTP status (`cx.status()`, errors.zig:46).
    #[must_use]
    pub fn status(&self) -> u16 {
        self.refused.status()
    }

    /// The refusal kind (`cx.kind`, errors.zig:11).
    #[must_use]
    pub fn kind(&self) -> Kind {
        self.refused.kind
    }

    /// The bounded wait code a capacity refusal carries, else None.
    #[must_use]
    pub fn code(&self) -> Option<&'static str> {
        self.wait.map(|w| w.code)
    }

    /// The message clients read.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.refused.message
    }
}

impl From<ServiceRefusal> for Refused {
    fn from(value: ServiceRefusal) -> Refused {
        value.refused
    }
}

/// `Failure = errors.Refused || error{Cancelled}` (`embeddings.zig:14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    Refused(ServiceRefusal),
    Cancelled,
}

impl From<ServiceRefusal> for Failure {
    fn from(value: ServiceRefusal) -> Failure {
        Failure::Refused(value)
    }
}

/// `prompt_only_wait.Ended` (`prompt_only_wait.zig:25`), mirrored locally so
/// this module does not depend on the concurrent wait-port module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    Done,
    Failed,
    Cancelled,
}

/// The guards `reply` runs before request parsing: missing embedding surface,
/// a generator claiming embeddings, and the optional served-model name.
///
/// Upstream: `embeddings.zig:17`-`:24`. Returns the full output width
/// (`cap.dimensions`) the vector plan uses.
///
/// # Errors
/// The exact refusal kind/message upstream raises.
pub fn admit(caps: &Capabilities<'_>, body: &Value) -> Result<u32, ServiceRefusal> {
    let Some(cap) = caps.embeddings else {
        return Err(ServiceRefusal::request(
            "this model does not produce embeddings",
        ));
    };
    if caps.text_generation {
        return Err(ServiceRefusal::server(
            "invalid embedding model capabilities",
        ));
    }
    if let Some(model) = json::field(body, "model") {
        let Some(name) = model.as_str() else {
            return Err(ServiceRefusal::request("model must be a string"));
        };
        if !caps.model_ids.contains(&name) {
            return Err(ServiceRefusal::request("model is not served here"));
        }
    }
    Ok(cap.dimensions)
}

/// The checked full-width vector storage `reply` allocates before submission:
/// `ends.len * cap.dimensions` floats, every one NaN so a backend that leaves
/// a row unwritten cannot become a successful embedding.
///
/// Upstream: `embeddings.zig:26`-`:28`.
///
/// # Errors
/// Request-kind `"embedding output size overflows"` when the product does not
/// fit `usize`.
pub fn plan_output(ends: usize, full_dimensions: u32) -> Result<Vec<f32>, ServiceRefusal> {
    let count = ends
        .checked_mul(full_dimensions as usize)
        .ok_or_else(|| ServiceRefusal::request("embedding output size overflows"))?;
    let mut output = vec![0.0f32; count];
    output.fill(f32::NAN);
    Ok(output)
}

/// Whether the client left before the request was submitted: upstream's
/// `if (gone.check()) return error.Cancelled` (`embeddings.zig:31`).
///
/// # Errors
/// [`Failure::Cancelled`] when `gone` is true.
pub fn check_gone(gone: bool) -> Result<(), Failure> {
    if gone {
        Err(Failure::Cancelled)
    } else {
        Ok(())
    }
}

/// Maps an engine submission failure exactly as `reply`'s catch switch does.
///
/// Upstream: `embeddings.zig:32`-`:37`:
/// * `InvalidRequest`/`InvalidSpans`: request refusal naming the model;
/// * `Busy`: capacity with code `engine_busy`;
/// * `Closed`/`Stale`: capacity with code `engine_unavailable`;
/// * `MemoryPressure`: capacity with code `memory_pressure` and the engine's
///   pressure message.
#[must_use]
pub fn submit_refusal(error: SubmitError) -> ServiceRefusal {
    match error {
        SubmitError::InvalidRequest | SubmitError::InvalidSpans => {
            ServiceRefusal::request("the embedding request does not match the model")
        }
        SubmitError::Busy => ServiceRefusal::capacity(Wait {
            code: wait_reason::ENGINE_BUSY,
            message: "the embedding engine is busy; retry shortly",
        }),
        SubmitError::Closed | SubmitError::Stale => ServiceRefusal::capacity(Wait {
            code: wait_reason::ENGINE_UNAVAILABLE,
            message: "the embedding engine is unavailable",
        }),
        SubmitError::MemoryPressure => ServiceRefusal::capacity(Wait {
            code: wait_reason::MEMORY_PRESSURE,
            message: PRESSURE_MESSAGE,
        }),
    }
}

/// Maps the engine wait's terminal outcome: cancelled propagates as
/// cancellation, failed becomes the server-kind `"embedding inference failed"`,
/// done continues to response encoding.
///
/// Upstream: `embeddings.zig:38`-`:42`.
///
/// # Errors
/// [`Failure::Cancelled`] or the server-kind refusal.
pub fn finish_outcome(ended: Ended) -> Result<(), Failure> {
    match ended {
        Ended::Done => Ok(()),
        Ended::Cancelled => Err(Failure::Cancelled),
        Ended::Failed => Err(ServiceRefusal::server("embedding inference failed").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(dimensions: u32) -> EmbeddingInfo<'static> {
        EmbeddingInfo {
            dimensions,
            vocabulary: 256,
            max_batch_tokens: 8,
            max_inputs: 4,
            mrl_dimensions: &[1, 2],
            mrl_min: 0,
        }
    }

    /// Mirrors `embedding_service_test.zig:89` (the host-safe capability
    /// half): a generator claiming an embedding surface refuses before any
    /// submission with the server-kind invalid-capability message, while a
    /// missing surface names the model as non-embedding.
    #[test]
    fn capability_guards_refuse_generators_before_submission() {
        let cap = info(3);
        let body: Value =
            serde_json::from_str(r#"{"model":"m","input":[[3,4],[5,12]],"dimensions":2}"#).unwrap();
        let generator = Capabilities {
            embeddings: Some(&cap),
            text_generation: true,
            model_ids: &["m"],
        };
        let refused = admit(&generator, &body).unwrap_err();
        assert_eq!(refused.kind(), Kind::Server);
        assert_eq!(refused.status(), 500);
        assert_eq!(refused.message(), "invalid embedding model capabilities");
        assert_eq!(refused.code(), None);

        let no_surface = Capabilities {
            embeddings: None,
            text_generation: true,
            model_ids: &["m"],
        };
        let refused = admit(&no_surface, &body).unwrap_err();
        assert_eq!(refused.kind(), Kind::Request);
        assert_eq!(refused.status(), 400);
        assert_eq!(refused.message(), "this model does not produce embeddings");

        let embed = Capabilities {
            embeddings: Some(&cap),
            text_generation: false,
            model_ids: &["m"],
        };
        assert_eq!(admit(&embed, &body), Ok(3));
        // absent or null model names no model: upstream `body.field("model")`
        for body in [
            serde_json::json!({"input": [1, 2]}),
            serde_json::json!({"model": null, "input": [1, 2]}),
        ] {
            assert_eq!(admit(&embed, &body), Ok(3), "{body}");
        }
        // a served alias is accepted; every other shape refuses before parse
        assert_eq!(admit(&embed, &serde_json::json!({"model": "m"})), Ok(3));
        let alias = Capabilities {
            embeddings: Some(&cap),
            text_generation: false,
            model_ids: &["m", "alias"],
        };
        assert_eq!(admit(&alias, &serde_json::json!({"model": "alias"})), Ok(3));
        for (body, message) in [
            (serde_json::json!({"model": 7}), "model must be a string"),
            (
                serde_json::json!({"model": "other"}),
                "model is not served here",
            ),
        ] {
            let refused = admit(&embed, &body).unwrap_err();
            assert_eq!(refused.kind(), Kind::Request);
            assert_eq!(refused.message(), message);
            assert_eq!(refused.code(), None);
        }
    }

    /// Mirrors `embedding_service_test.zig:120`: a busy engine answers
    /// `engine_busy` and a closed/stale one `engine_unavailable`, both 503
    /// with the exact message clients read; memory pressure carries its own
    /// code; invalid requests/spans name the model mismatch.
    #[test]
    fn busy_and_closed_map_to_wait_codes_and_messages() {
        let cases = [
            (
                SubmitError::Busy,
                wait_reason::ENGINE_BUSY,
                "the embedding engine is busy; retry shortly",
            ),
            (
                SubmitError::Closed,
                wait_reason::ENGINE_UNAVAILABLE,
                "the embedding engine is unavailable",
            ),
            (
                SubmitError::Stale,
                wait_reason::ENGINE_UNAVAILABLE,
                "the embedding engine is unavailable",
            ),
            (
                SubmitError::MemoryPressure,
                wait_reason::MEMORY_PRESSURE,
                PRESSURE_MESSAGE,
            ),
        ];
        for (error, code, message) in cases {
            let refused = submit_refusal(error);
            assert_eq!(refused.status(), 503);
            assert_eq!(refused.kind(), Kind::Capacity);
            assert_eq!(refused.code(), Some(code));
            assert_eq!(refused.message(), message);
            let wait = refused.wait.expect("capacity refusal keeps its wait");
            assert_eq!(wait.code, code);
            assert_eq!(wait.message, message);
        }
        for error in [SubmitError::InvalidRequest, SubmitError::InvalidSpans] {
            let refused = submit_refusal(error);
            assert_eq!(refused.kind(), Kind::Request);
            assert_eq!(refused.status(), 400);
            assert_eq!(refused.code(), None);
            assert_eq!(
                refused.message(),
                "the embedding request does not match the model"
            );
        }
    }

    /// Mirrors `embedding_service_test.zig:143` (the host half) and `:106`:
    /// a departed client cancels before submission; a cancelled wait
    /// propagates cancellation and a failed wait is the server-kind
    /// `"embedding inference failed"`.
    #[test]
    fn disconnect_before_submit_cancels_and_terminal_outcomes_map() {
        assert_eq!(check_gone(false), Ok(()));
        assert_eq!(check_gone(true), Err(Failure::Cancelled));
        assert_eq!(finish_outcome(Ended::Done), Ok(()));
        assert_eq!(finish_outcome(Ended::Cancelled), Err(Failure::Cancelled));
        let failed = finish_outcome(Ended::Failed).unwrap_err();
        match failed {
            Failure::Refused(refused) => {
                assert_eq!(refused.kind(), Kind::Server);
                assert_eq!(refused.status(), 500);
                assert_eq!(refused.message(), "embedding inference failed");
                assert_eq!(refused.code(), None);
            }
            Failure::Cancelled => panic!("failed wait must not read as cancelled"),
        }
    }

    /// Port-added: the vector allocation checks the ends-major product,
    /// refuses an overflowing size as a request refusal, and fills every
    /// float with NaN so unwritten rows cannot pass as vectors.
    #[test]
    fn vector_plan_checks_overflow_and_fills_nan() {
        let output = plan_output(2, 3).unwrap();
        assert_eq!(output.len(), 6);
        assert!(output.iter().all(|value| value.is_nan()));
        assert!(plan_output(0, 3).unwrap().is_empty());

        let refused = plan_output(usize::MAX / 2 + 1, 2).unwrap_err();
        assert_eq!(refused.kind(), Kind::Request);
        assert_eq!(refused.status(), 400);
        assert_eq!(refused.code(), None);
        assert_eq!(refused.message(), "embedding output size overflows");
        assert_eq!(plan_output(1, 3).unwrap().len(), 3);
    }
}
