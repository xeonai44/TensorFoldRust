//! ``echo`` on /v1/completions, beside vLLM's ``prompt_logprobs``: the
//! prompt's own text and rows in a whole reply.
//!
//! Port of the pure validation of `zig/src/server/completion_echo.zig` (68
//! lines): `noTokens`, the `plan` refusals and the prompt-only `max_tokens`
//! rule. The route's prompt echo and logprob rows stay a documented gap.

use serde_json::Value;

/// The body asks for no reply tokens: a ``max_tokens`` or
/// ``max_completion_tokens`` of 0, and neither asks for more.
///
/// Upstream: `completion_echo.zig:29  fn noTokens`.
#[must_use]
pub fn no_tokens(body: &Value) -> bool {
    if body.get("max_tokens").is_some_and(crate::pyrepr::truthy)
        || body
            .get("max_completion_tokens")
            .is_some_and(crate::pyrepr::truthy)
    {
        return false;
    }
    body.get("max_tokens").is_some_and(|v| !v.is_null())
        || body
            .get("max_completion_tokens")
            .is_some_and(|v| !v.is_null())
}

/// What the echo plan decides: whether echo is on and whether the reply is
/// prompt-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Echo {
    pub echo: bool,
    pub prompt_only: bool,
}

/// The echo half of the completion plan.
///
/// Upstream: `completion_echo.zig:11  pub fn plan`'s checks.
///
/// # Errors
/// The refusal wording for a non-boolean echo, streamed echo, echo with
/// messages or a model without prompt logprob rows.
pub fn plan(
    body: &Value,
    completions: bool,
    streamed: bool,
    rows: bool,
) -> Result<Echo, &'static str> {
    let asked = if completions {
        body.get("echo").filter(|v| !v.is_null())
    } else {
        None
    };
    let Some(asked) = asked else {
        return Ok(Echo {
            echo: false,
            prompt_only: false,
        });
    };
    let Some(on) = asked.as_bool() else {
        return Err("echo must be a boolean or null");
    };
    if !on {
        return Ok(Echo {
            echo: false,
            prompt_only: false,
        });
    }
    if streamed {
        return Err("echo is supported on /v1/completions without streaming only");
    }
    if body.get("messages").is_some() {
        return Err("echo is supported with a prompt, not messages");
    }
    if !rows {
        return Err("echo is not supported by this model or backend");
    }
    Ok(Echo {
        echo: true,
        prompt_only: no_tokens(body),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `completion_echo_test.zig:62` / `94` / `113`'s validation outcomes.
    #[test]
    fn completions_echo_accepts_only_a_whole_completion_prompt_with_rows() {
        assert_eq!(
            plan(&json!({}), false, false, false),
            Ok(Echo {
                echo: false,
                prompt_only: false
            })
        );
        assert_eq!(
            plan(&json!({"echo": "yes"}), true, false, true),
            Err("echo must be a boolean or null")
        );
        assert_eq!(
            plan(&json!({"echo": null}), true, false, true),
            Ok(Echo {
                echo: false,
                prompt_only: false
            })
        );
        assert_eq!(
            plan(&json!({"echo": false}), true, false, true),
            Ok(Echo {
                echo: false,
                prompt_only: false
            })
        );
        assert_eq!(
            plan(&json!({"echo": true}), true, true, true),
            Err("echo is supported on /v1/completions without streaming only")
        );
        assert_eq!(
            plan(&json!({"echo": true, "messages": []}), true, false, true),
            Err("echo is supported with a prompt, not messages")
        );
        assert_eq!(
            plan(&json!({"echo": true}), true, false, false),
            Err("echo is not supported by this model or backend")
        );
        // chat routes never read echo
        assert_eq!(
            plan(&json!({"echo": true}), false, false, false),
            Ok(Echo {
                echo: false,
                prompt_only: false
            })
        );
        assert_eq!(
            plan(&json!({"echo": true, "prompt": "abc", "max_tokens": 0}), true, false, true),
            Ok(Echo {
                echo: true,
                prompt_only: true
            })
        );
    }

    /// Port-added: `noTokens` mirrors upstream's zero-only rule for both fields.
    #[test]
    fn completions_echo_prompt_only_only_for_an_explicit_zero_limit() {
        assert!(no_tokens(&json!({"max_tokens": 0})));
        assert!(no_tokens(&json!({"max_completion_tokens": 0})));
        assert!(no_tokens(&json!({"max_tokens": null, "max_completion_tokens": 0})));
        assert!(!no_tokens(&json!({"max_tokens": 0, "max_completion_tokens": 2})));
        assert!(!no_tokens(&json!({"max_tokens": 2, "max_completion_tokens": 0})));
        assert!(!no_tokens(&json!({"max_tokens": 2})));
        assert!(!no_tokens(&json!({"prompt": "abc"})));
        assert!(!no_tokens(&json!({"max_tokens": "0"})));
        assert!(!no_tokens(&json!({"max_tokens": null})));
    }
}
