//! One reason for every wait: the fixed code a client keys on, and the words
//! it reads.
//!
//! Port of `zig/src/server/wait_reason.zig` (39 lines).

/// A retryable wait (HTTP 503 with Retry-After): the code clients key on and
/// the message they read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    pub code: &'static str,
    pub message: &'static str,
}

/// The server is draining for a restart: no new work until it ends.
pub const RESTARTING: Wait = Wait {
    code: "server_restarting",
    message: "server restarting: retry shortly",
};
/// A parked engine is still unloading, or its reload is under way.
pub const LOADING: Wait = Wait {
    code: "engine_loading",
    message: "the model is loading; retry shortly",
};
/// A parked engine's reload was attempted and failed; the next request tries
/// it again.
pub const RELOAD_FAILED: Wait = Wait {
    code: "engine_reload_failed",
    message: "the model could not reload; retry shortly",
};

/// The problem an idle reload reports while the engine is still unloading.
pub const UNLOADING_PROBLEM: &str = "the engine is still unloading; send the request again";

/// A retryable capacity refusal: the engine had no room and it can be sent
/// again.
pub const ENGINE_BUSY: &str = "engine_busy";
pub const ENGINE_UNAVAILABLE: &str = "engine_unavailable";
pub const MEMORY_PRESSURE: &str = "memory_pressure";

/// Every server wait and capacity code, in one bounded set.
pub const ALL: [Wait; 3] = [RESTARTING, LOADING, RELOAD_FAILED];
pub const CAPACITY_CODES: [&str; 3] = [ENGINE_BUSY, ENGINE_UNAVAILABLE, MEMORY_PRESSURE];

/// The OpenAI-shaped wait body: the message, its type and the wait's code
/// (wait_reason.zig:29 body; the port's String is upstream's buffer).
pub fn body(w: Wait) -> String {
    format!(
        "{{\"error\": {{\"message\": \"{}\", \"type\": \"server_error\", \"param\": null, \"code\": \"{}\"}}}}",
        w.message, w.code
    )
}

/// The Anthropic-shaped wait body: its envelope has no code field
/// (wait_reason.zig:33 anthropicBody).
pub fn anthropic_body(w: Wait) -> String {
    format!(
        "{{\"type\": \"error\", \"error\": {{\"type\": \"overloaded_error\", \"message\": \"{}\"}}}}",
        w.message
    )
}

/// The reason an idle reload's problem stands for: still unloading, or a
/// reload that failed (wait_reason.zig:38 reloadReason).
pub fn reload_reason(problem: &str) -> Wait {
    if problem.starts_with(UNLOADING_PROBLEM) {
        LOADING
    } else {
        RELOAD_FAILED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both bodies are valid JSON carrying the wait's message, the OpenAI one
    /// its code and the Anthropic one its overloaded type
    /// (wait_reason.zig:29-36).
    #[test]
    fn the_wait_bodies_carry_the_code_and_message() {
        for w in ALL {
            let openai: serde_json::Value = serde_json::from_str(&body(w)).unwrap();
            assert_eq!(openai["error"]["code"], w.code);
            assert_eq!(openai["error"]["message"], w.message);
            assert_eq!(openai["error"]["type"], "server_error");
            let anthropic: serde_json::Value = serde_json::from_str(&anthropic_body(w)).unwrap();
            assert_eq!(anthropic["error"]["type"], "overloaded_error");
            assert_eq!(anthropic["error"]["message"], w.message);
            assert!(anthropic["error"].get("code").is_none());
        }
    }

    /// An idle reload's problem names the still-unloading wait, any other the
    /// failed one (wait_reason.zig:38).
    #[test]
    fn the_reload_reason_follows_the_problem() {
        assert_eq!(reload_reason(UNLOADING_PROBLEM), LOADING);
        assert_eq!(reload_reason("another problem"), RELOAD_FAILED);
    }
}
