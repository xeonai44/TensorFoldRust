//! Request-time budget refusals retain resource, deadline and slot causes
//! instead of calling them uncovered rules.
//!
//! Port of `zig/src/server/grammar_budget.zig` (14 lines) plus the pure host
//! seam exercised by `grammar_real_budget_host.zig` without libxgrammar FFI.

use crate::errors::Refused;
use tensorfold_lanes::grammar_readiness::Status;
use tensorfold_lanes::grammar::Compiled;

/// An unknown readiness code from the library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidReadiness;

/// The host seam over a compiled grammar's budget readiness.
pub trait Host {
    /// Whether the compiled grammar exposes a budget readiness hook (current
    /// `budget_status` or older `budget_ready`).
    fn has_hook(&self) -> bool;
    /// The readiness, or Err for an unknown status code.
    fn readiness(&self) -> Result<Status, InvalidReadiness>;
}

impl Host for Compiled {
    fn has_hook(&self) -> bool {
        self.has_budget_hook()
    }

    fn readiness(&self) -> Result<Status, InvalidReadiness> {
        self.budget_readiness().map_err(|_| InvalidReadiness)
    }
}

/// The refusal words for a budget readiness, None when ready.
///
/// Upstream: `grammar_budget.zig:11  pub fn message`.
pub fn message(ready: Status) -> Option<&'static str> {
    Some(match ready {
        Status::Ready => return None,
        Status::OverWork => {
            "grammar_budget exploration exceeded its work limit; send the request without grammar_budget"
        }
        Status::OverEdges => {
            "grammar_budget exploration exceeded its successor-edge limit; send the request without grammar_budget"
        }
        Status::OverBytes => {
            "grammar_budget exploration exceeded its table-memory limit; send the request without grammar_budget"
        }
        Status::Timeout => {
            "grammar_budget exploration exceeded its time limit; retry or send the request without grammar_budget"
        }
        Status::Slots => {
            "grammar_budget timed out waiting for a compile slot; retry or send the request without grammar_budget"
        }
        Status::Uncovered => {
            "grammar_budget cannot be kept for this grammar: it uses token-level, budgeted, captured or left-recursive rules"
        }
    })
}

/// Refuse a grammar whose budget exploration is not ready, retaining the
/// library's resource, deadline or slot cause.
///
/// Upstream: `grammar_budget.zig:4  pub fn require`.
pub fn require(host: &dyn Host) -> Result<(), Refused> {
    if !host.has_hook() {
        return Err(Refused::request(
            "grammar_budget needs a current libtfgrammar: rebuild with zig build grammar or use a release archive's lib/",
        ));
    }
    let ready = host.readiness().map_err(|_| {
        Refused::request(
            "grammar_budget exploration failed; retry or send the request without grammar_budget",
        )
    })?;
    match message(ready) {
        Some(why) => Err(Refused::request(why)),
        None => Ok(()),
    }
}

/// Request-time grammar_budget planning: a boolean field that marks a
/// compiled grammar's reply as budgeted; a non-boolean is refused, and true
/// is a no-op without a grammar. Upstream: `server.zig:359  fn budgetStructure`.
///
/// # Errors
/// The refusal for a malformed field, a grammar that was not compiled here,
/// or a budget readiness that is not ready.
pub fn plan(
    body: &serde_json::Value,
    has_structure: bool,
    host: Option<&dyn Host>,
) -> Result<bool, Refused> {
    let Some(v) = body.get("grammar_budget") else {
        return Ok(false);
    };
    let Some(on) = v.as_bool() else {
        return Err(Refused::request("grammar_budget must be a boolean"));
    };
    if !on {
        return Ok(false);
    }
    if !has_structure {
        return Ok(false); // no grammar: nothing to keep
    }
    let Some(host) = host else {
        return Err(Refused::request(
            "grammar_budget: the grammar was not compiled here",
        ));
    };
    require(host)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        hook: bool,
        status: i32,
    }

    impl Host for Fake {
        fn has_hook(&self) -> bool {
            self.hook
        }

        fn readiness(&self) -> Result<Status, InvalidReadiness> {
            tensorfold_lanes::grammar_readiness::decode(self.status)
                .map_err(|_| InvalidReadiness)
        }
    }

    /// Mirrors the helpers in `grammar_real_budget_host.zig:105` (the FFI
    /// fixture is swapped for this host seam).
    #[test]
    fn the_server_helper_emits_distinct_400s_and_keeps_legacy_status_fallback() {
        let parts = [
            "rules",
            "",
            "work limit",
            "successor-edge",
            "table-memory",
            "time limit",
            "compile slot",
        ];
        for (code, part) in parts.iter().enumerate() {
            let host = Fake {
                hook: true,
                status: code as i32,
            };
            if code == 1 {
                assert_eq!(require(&host), Ok(()));
                continue;
            }
            let refused = require(&host).expect_err("refused");
            assert_eq!(refused.kind, crate::errors::Kind::Request);
            assert_eq!(refused.status(), 400);
            assert!(refused.message.contains(part), "{code}: {}", refused.message);
            if code > 1 {
                assert!(!refused.message.contains("left-recursive"));
            }
        }
        // an unknown readiness code is the exploration failure
        let unknown = Fake {
            hook: true,
            status: -1,
        };
        let refused = require(&unknown).expect_err("refused");
        assert!(refused.message.contains("exploration failed"));
        // an old library with only status 2 still reads over_work
        assert!(require(&Fake {
            hook: true,
            status: 2
        })
        .unwrap_err()
        .message
        .contains("work limit"));
    }

    /// Mirrors the no-hook refusal branch of `grammar_budget.zig:5`.
    #[test]
    fn a_grammar_without_the_budget_hook_names_the_library_refusal() {
        let refused = require(&Fake {
            hook: false,
            status: 1,
        })
        .expect_err("refused");
        assert_eq!(refused.kind, crate::errors::Kind::Request);
        assert!(refused.message.contains("needs a current libtfgrammar"));
        assert!(refused.message.contains("release archive's lib/"));
        assert_eq!(message(Status::Ready), None);
        for status in [
            Status::Uncovered,
            Status::OverWork,
            Status::OverEdges,
            Status::OverBytes,
            Status::Timeout,
            Status::Slots,
        ] {
            assert!(message(status).is_some());
        }
    }

    /// Port-added: the budget planning field mirrors `server.zig:359`: a
    /// boolean field, no-op without a grammar or when false, and the compiled
    /// grammar host's readiness checked only when a grammar exists.
    #[test]
    fn budget_planning_checks_the_boolean_and_the_compiled_grammar_host() {
        let ready = Fake {
            hook: true,
            status: 1,
        };
        let over = Fake {
            hook: true,
            status: 2,
        };
        use serde_json::json;
        assert_eq!(plan(&json!({}), true, Some(&ready)), Ok(false));
        assert_eq!(
            plan(&json!({"grammar_budget": true}), false, None),
            Ok(false)
        );
        assert_eq!(
            plan(&json!({"grammar_budget": false}), true, None),
            Ok(false)
        );
        assert_eq!(
            plan(&json!({"grammar_budget": "yes"}), true, None)
                .unwrap_err()
                .message,
            "grammar_budget must be a boolean"
        );
        assert_eq!(
            plan(&json!({"grammar_budget": true}), true, None)
                .unwrap_err()
                .message,
            "grammar_budget: the grammar was not compiled here"
        );
        assert_eq!(
            plan(&json!({"grammar_budget": true}), true, Some(&ready)),
            Ok(true)
        );
        assert!(plan(&json!({"grammar_budget": true}), true, Some(&over))
            .unwrap_err()
            .message
            .contains("work limit"));
    }

}
