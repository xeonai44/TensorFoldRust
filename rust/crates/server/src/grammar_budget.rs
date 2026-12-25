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
}
