//! A drafter outside the target family reading its tapped states; each call
//! takes a round's streams together.
//!
//! Port of `zig/src/core/lanes/drafter.zig` (120 lines). Upstream's value
//! with a vtable is the port's [`Drafter`] trait, its optional entries
//! provided methods.

use crate::Error;
use crate::backend::Features;
use crate::config::{Cost, DraftKv};
use crate::hold_price::HoldCost;
use crate::proposal_head::{Mode, Plan, Service};
use crate::sampling::Sampling;
use crate::shape::Shape;
use crate::stream::{Held, Stream};

/// Kept rows a stream may owe the drafter at most: one target feature view
/// covers them (drafter.zig:41).
pub const OWED_MAX: usize = 64;

/// What the round loop's depth rule needs from the drafter itself, not from
/// the target, whose own head may not exist (drafter.zig:10 Facts).
#[derive(Clone, Copy, Debug)]
pub struct Facts<'a> {
    pub draft_kv: Option<DraftKv>,
    /// Every positive depth runs the same block pass.
    pub fixed_block: bool,
    /// Retain the depth rule's head-step price before reserving shared rows.
    pub limit_shared_drafts: bool,
    /// Drafts a round at most.
    pub depth: u32,
    /// One more draft's cost; the rule prices a round as forward(rows) plus
    /// this times drafts.
    pub step_ms: f64,
    /// Acceptance by depth until a stream has its own.
    pub prior: &'a [f64],
    /// Plain rounds compete with drafted depths.
    pub plain_guard: bool,
    /// Hold runs a shared round's streams as one batch.
    pub batched: bool,
    /// False: only a round of one live stream asks for drafts.
    pub shared_heads: bool,
    /// Device bytes each opened stream holds, for memory admission.
    pub stream_bytes: usize,
    /// Hold takes a tree of lanes, each lane its parent's rank-r token.
    pub trees: bool,
    /// The target's window ms by rows, for the depth rule.
    pub window_costs: &'a [Cost],
    /// The same for the lane planner.
    pub lane_costs: &'a [Cost],
    /// Matching tokens a copy needs beside this drafter's proposals (0: the
    /// target's).
    pub copy_match: i64,
    /// Hold without lanes grows its own tree of up to `depth` nodes, at most
    /// this many.
    pub tree_nodes: u32,
    /// A shared-round depth cap when `tree_nodes` exceeds a chain's depth.
    pub shared_cap: u32,
    /// Chances gives each held chain draft's chance.
    pub chances: bool,
    /// With chances: every round drafts the deepest chain and verifies
    /// drafts this likely.
    pub confidence_floor: Option<f64>,
    /// With chances: drafts a hold offers past the stream's last grant.
    pub slack: u32,
    /// A hold costs a pass of its own: none is asked for a stream with a copy
    /// ahead.
    pub copy_first: bool,
    /// That pass's ms by blocks and depth.
    pub hold_costs: &'a [HoldCost],
    /// Kept rows a depth-0 stream may owe before the wrapper absorbs them.
    pub lazy_rows: u32,
    /// Prompt rows before its last that later reads reach.
    pub prompt_reach: u32,
    /// One absorb pass's ms.
    pub absorb_ms: f64,
    /// True: prefill take absorbs prompt_len - 1 directly.
    pub prefill_warm_last_row: bool,
}

impl Default for Facts<'_> {
    /// Upstream's field defaults (drafter.zig:10); `depth` and `step_ms` are
    /// the drafter's to set.
    fn default() -> Self {
        Facts {
            draft_kv: None,
            fixed_block: false,
            limit_shared_drafts: false,
            depth: 0,
            step_ms: 0.0,
            prior: &[],
            plain_guard: true,
            batched: false,
            shared_heads: true,
            stream_bytes: 0,
            trees: false,
            window_costs: &[],
            lane_costs: &[],
            copy_match: 0,
            tree_nodes: 0,
            shared_cap: 0,
            chances: false,
            confidence_floor: None,
            slack: 0,
            copy_first: false,
            hold_costs: &[],
            lazy_rows: 0,
            prompt_reach: 0,
            absorb_ms: 0.0,
            prefill_warm_last_row: false,
        }
    }
}

/// Target rows [start, start + features.rows) and the token after each;
/// `rows`, when given, picks which to absorb (drafter.zig:44 Absorb).
pub struct Absorb<'a, 's> {
    pub stream: *mut Stream<'s>,
    pub features: Features,
    pub start: u64,
    pub follow: &'a [u32],
    pub rows: Option<&'a [u32]>,
    /// Prompt ingestion keeps its historical arithmetic; accepted live rows
    /// set false.
    pub prompt: bool,
    /// False: retain committed context without computing unused proposal
    /// outputs.
    pub propose: bool,
    /// The drafter's grown tree's first nodes the verified window carried.
    pub offered: u32,
}

impl<'a, 's> Absorb<'a, 's> {
    /// Upstream's field defaults (drafter.zig:44).
    pub fn new(stream: *mut Stream<'s>, features: Features, start: u64, follow: &'a [u32]) -> Self {
        Absorb {
            stream,
            features,
            start,
            follow,
            rows: None,
            prompt: true,
            propose: true,
            offered: 0,
        }
    }
}

/// `depth` drafts after `pending` at `position` (drafter.zig:56 Hold).
pub struct Hold<'a, 's> {
    pub stream: *mut Stream<'s>,
    pub pending: u32,
    pub position: u64,
    pub depth: u32,
    pub plan: Option<*const Plan<'a>>,
    pub lanes: Option<*const Shape>,
    pub tokens: &'a [u32],
    pub sampling: Option<Sampling>,
}

impl<'a, 's> Hold<'a, 's> {
    /// Upstream's field defaults (drafter.zig:56).
    pub fn new(stream: *mut Stream<'s>, pending: u32, position: u64, depth: u32) -> Self {
        Hold {
            stream,
            pending,
            position,
            depth,
            plan: None,
            lanes: None,
            tokens: &[],
            sampling: None,
        }
    }
}

/// A drafter outside the target family (drafter.zig:58 Drafter).
pub trait Drafter {
    /// The target's layers the drafter reads, in the order its features
    /// concatenate them (drafter.zig:68).
    fn taps(&self) -> &[u32];

    /// What the depth rule needs (drafter.zig:91).
    fn facts(&self) -> Facts<'_>;

    /// The proposal head, when the drafter has one (drafter.zig:60).
    /// The port's service carries a `'static` artifact lifetime: the
    /// validated model artifact outlives every queued use (proposal_head.zig:
    /// 43 "keep at a stable address... outlives every queued use").
    fn proposal_head(&self) -> Option<&Service<'static>> {
        None
    }

    /// It owes rows: the wrapper hands out the first token before a draft
    /// (drafter.zig:61).
    fn lazy(&self) -> bool {
        false
    }

    /// Its state does not survive a prompt-cache restore
    /// (drafter.zig:62).
    fn fresh_only(&self) -> bool {
        false
    }

    /// A new stream: its own caches, empty (drafter.zig:71).
    ///
    /// # Errors
    /// The drafter's refusal.
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error>;

    /// Absorb the round's kept rows (drafter.zig:72).
    ///
    /// # Errors
    /// The drafter's refusal.
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error>;

    /// Whether the fused round entry stands (upstream
    /// `vtable.draft_round != null`).
    fn has_draft_round(&self) -> bool {
        false
    }

    /// Absorb and hold in one drafter call (drafter.zig:74).
    ///
    /// # Errors
    /// The drafter's refusal; the default refuses as absent.
    fn draft_round(
        &mut self,
        _absorbs: &[Absorb<'_, '_>],
        _holds: &[Hold<'_, '_>],
    ) -> Result<(), Error> {
        Err(Error::Backend(
            "the drafter has no fused draft round".into(),
        ))
    }

    /// Hold drafts; a proposal head in a non-legacy mode requires the planned
    /// entry (drafter.zig:99).
    ///
    /// # Errors
    /// [`Error::ProposalServiceUnsupported`] without the planned entry, or
    /// the drafter's refusal.
    fn hold(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        if let Some(service) = self.proposal_head() {
            if service.mode != Mode::Legacy {
                return self.hold_planned(items);
            }
        }
        self.hold_legacy(items)
    }

    /// The legacy hold (drafter.zig:104).
    ///
    /// # Errors
    /// The drafter's refusal.
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error>;

    /// The planned hold (drafter.zig:75; absent from the vtable: unsupported).
    ///
    /// # Errors
    /// [`Error::ProposalServiceUnsupported`] by default.
    fn hold_planned(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
        Err(Error::ProposalServiceUnsupported)
    }

    /// Clear a stream's proposals (drafter.zig:76).
    fn clear_proposals(&mut self, _s: *mut Stream<'_>) {}

    /// Whether the optional planned hold entry stands (upstream
    /// `vtable.hold_planned != null`).
    fn has_hold_planned(&self) -> bool {
        false
    }

    /// Whether the optional clear-proposals entry stands (upstream
    /// `vtable.clear_proposals != null`).
    fn has_clear_proposals(&self) -> bool {
        false
    }

    /// Each stream's first held drafts; an error if fewer
    /// (drafter.zig:78).
    ///
    /// # Errors
    /// The drafter's refusal.
    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error>;

    /// The stream left the rounds (drafter.zig:80).
    fn release(&mut self, s: *mut Stream<'_>);

    /// Whether the chances entry stands (upstream's `vtable.chances !=
    /// null`).
    fn has_chances(&self) -> bool {
        false
    }

    /// Whether the tree entry stands (upstream's `vtable.tree != null`).
    fn has_tree(&self) -> bool {
        false
    }

    /// A grown tree's drafts and parents, or none (drafter.zig:82).
    ///
    /// # Errors
    /// The drafter's refusal.
    fn tree(&mut self, _s: *mut Stream<'_>) -> Result<Option<Held>, Error> {
        Ok(None)
    }

    /// Each held node's chance of landing; false when there is none to give
    /// (drafter.zig:84).
    ///
    /// # Errors
    /// The drafter's refusal.
    fn chances(&mut self, _s: *mut Stream<'_>, _out: &mut [f64]) -> Result<bool, Error> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drafter that records which hold ran.
    struct Fake {
        planned: bool,
        legacy: bool,
        service: Option<Service<'static>>,
    }

    impl Drafter for Fake {
        fn taps(&self) -> &[u32] {
            &[1, 2]
        }
        fn facts(&self) -> Facts<'_> {
            Facts {
                depth: 3,
                step_ms: 0.5,
                ..Facts::default()
            }
        }
        fn proposal_head(&self) -> Option<&Service<'static>> {
            self.service.as_ref()
        }
        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }
        fn absorb(&mut self, _items: &[Absorb<'_, '_>]) -> Result<(), Error> {
            Ok(())
        }
        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
            self.legacy = true;
            Ok(())
        }
        fn hold_planned(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
            self.planned = true;
            Ok(())
        }
        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// The hold dispatches on the proposal head's mode, and the optional
    /// entries default to none (drafter.zig:99).
    #[test]
    fn the_hold_dispatches_on_the_proposal_heads_mode() {
        let mut f = Fake {
            planned: false,
            legacy: false,
            service: None,
        };
        f.hold(&[]).unwrap();
        assert!(f.legacy && !f.planned);
        assert_eq!(f.facts().depth, 3);
        assert_eq!(f.taps(), [1, 2]);
        assert!(f.tree(std::ptr::null_mut()).unwrap().is_none());
        let mut chances = [0f64; 2];
        assert!(!f.chances(std::ptr::null_mut(), &mut chances).unwrap());
        let full = Service::full(4, true).unwrap();
        let mut f = Fake {
            planned: false,
            legacy: false,
            service: Some(full),
        };
        f.hold(&[]).unwrap();
        assert!(f.planned && !f.legacy);
    }
}
