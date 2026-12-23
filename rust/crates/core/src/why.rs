//! Why a begun stream resumed no deeper: the same reason names the reply's
//! report.
//!
//! Port of `zig/src/core/lanes/why.zig` (44 lines).

/// One reason a request; the names are /metrics labels, so the set is
/// fixed (upstream why.zig:5 Reason).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reason {
    /// resumed as deep as any kept or remembered prompt shares, within SLACK tokens
    None,
    /// nothing kept shares the prompt
    Cold,
    /// the prompt is below the family's shortest kept prompt
    TooShort,
    /// no lookup: a prompt-only, prompt-logprobs or untaught request, past the window, or a failed lookup
    Bypass,
    /// the prompt parts from a kept prompt at `shared`, outside a reply the engine wrote
    PromptChanged,
    /// it parts inside a reply the engine wrote: the template re-rendered the model's own output
    ReplyChanged,
    /// an image at `shared` differs (another picture, or the same one re-sized)
    ImageChanged,
    /// a kept state matches the tokens, but the family's image frame differs
    FrameChanged,
    /// a kept state matches the tokens, but its decoded rows' arithmetic differs
    RowsChanged,
    /// a kept state matches, but the prompt ends inside it: a state must leave a row to compute
    EndsInside,
    /// a kept state matches, but not at one of this request's chunk starts
    OffGrid,
    /// the prompt extends a kept prompt, but no state was kept between the resume point and `shared`
    BetweenMarks,
    /// the deeper state was removed for room
    Evicted,
    /// the deeper state was removed under memory pressure
    Shed,
    /// the deeper state expired (the backend dropped it, or a peer could not resume it)
    Expired,
    /// the deeper state went when the weights changed
    Cleared,
    /// the deeper state was never kept: memory pressure, the budget, promised room, or a failed save
    NotKept,
    /// the deeper state was found, but its restore was refused
    RestoreFailed,
}

/// The reason count (`std.enums.values(Reason).len`).
pub const REASONS: usize = 19;

/// Tokens a re-rendered generation prompt may differ by and still count as
/// resumed as deep as anything kept.
pub const SLACK: u32 = 32;

/// A request's reason, `shared` the longest prefix it shares with a kept or
/// remembered prompt (upstream why.zig:30 Why).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Why {
    pub reason: Reason,
    pub shared: u32,
    /// planned at lookup; `ended` makes it what the backend restored (cached_tokens)
    pub resumed: u32,
}

impl Default for Why {
    fn default() -> Why {
        Why {
            reason: Reason::Bypass,
            shared: 0,
            resumed: 0,
        }
    }
}

impl Why {
    /// The tokens resumed less than planned: the backend refused the
    /// restore (upstream why.zig:37 ended).
    pub fn ended(self, resumed: u32) -> Why {
        Why {
            reason: if resumed < self.resumed {
                Reason::RestoreFailed
            } else {
                self.reason
            },
            shared: self.shared.max(resumed),
            resumed,
        }
    }

    /// The shared tokens not resumed.
    pub fn lost(self) -> u32 {
        self.shared.saturating_sub(self.resumed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reason_set_is_fixed_and_the_ended_rule_names_a_refused_restore() {
        // upstream carries no test in the file; the walk pins the record
        assert_eq!(REASONS, 19);
        let w = Why { reason: Reason::None, shared: 40, resumed: 40 };
        assert_eq!(w.lost(), 0);
        // the backend restored less than planned: restore_failed, shared raised
        let e = w.ended(4);
        assert_eq!(e.reason, Reason::RestoreFailed);
        assert_eq!(e.shared, 40);
        assert_eq!(e.resumed, 4);
        assert_eq!(e.lost(), 36);
        // a full restore keeps the reason
        assert_eq!(w.ended(40).reason, Reason::None);
        assert_eq!(Why::default().reason, Reason::Bypass);
    }
}
