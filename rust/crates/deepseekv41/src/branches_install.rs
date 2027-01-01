//! Host option overlay of `branches.zig:91 install`.
//!
//! Host subset of `zig/src/families/deepseek_v41/branches.zig` (204 lines):
//! the decision half of `install` (`:91`-`:113`): read [`Settings`], compute
//! `dfr = mhcDefer() and opts.r1`, return `None` when both are off, and
//! otherwise produce the [`InstallPlan`] carrying the emitter-option overlay
//! (`branches`, `branch_rows`, `mhc_defer`, `mhc_defer_hold`, `coef_late`,
//! `mhc_defer_hold_rows`) and the priorities of the side / deferred streams.
//! The deferred environment (`TF_DSV41_MHC_DEFER_AT`, `TF_DSV41_COEF_LATE`,
//! `TF_DSV41_MHC_DEFER_AT_ROWS`) is read only inside the `dfr` branch, so
//! malformed values are ignored when deferred mode is off (as upstream).
//!
//! Device gaps: `Branches` allocation, `sideOf`/`sideWithMarks` CUDA stream
//! and event creation, `f.runner.br`/`dfr` wiring, `closeFn`/`hooks_table`
//! release and the rank-0 log lines (`branches.zig:114`-`:120`, which format
//! the runner's messages) are CUDA/runtime surfaces and stay unported.
//! `branches_test.zig:10` drives the unported decode emitter (`block.emit`),
//! so its launch-order observation remains an emitter gap; the host overlay
//! here pins the option effects and priority decisions that walk depends on.
//!
//! Labelled adaptations: the two CUDA streams become [`SidePriority`]
//! (`side` -> `Highest`, else `Default`; deferred always `Default`) plus a
//! boolean presence; `apply` mutates the ported `block::Options` fields
//! directly instead of `Forward.opts`.

use crate::block::Options;
use crate::branches::{self, Prio, Settings};
use crate::serve_knobs::{Error as KnobError, Get};

/// Environment knobs read by `install`'s deferred branch
/// (`branches.zig:109`-`:111`).
pub const ENV_MHC_DEFER_AT: &str = "TF_DSV41_MHC_DEFER_AT";
pub const ENV_MHC_DEFER_AT_ROWS: &str = "TF_DSV41_MHC_DEFER_AT_ROWS";

/// CUDA stream priority the side stream asks for: `cuda.Stream.Priority`
/// (`branches.zig:101` `if (s.prio == .side) .highest else .default`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidePriority {
    Highest,
    Default,
}

/// The host decision of `branches.install` (`branches.zig:91`-`:113`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstallPlan {
    /// `TF_DSV41_BRANCHES` on: side stream with marks installed.
    pub side: Option<SidePriority>,
    /// `TF_DSV41_MHC_DEFER` on with `r1`: deferred stream installed.
    pub deferred: Option<SidePriority>,
    /// Emitter options the install writes (`branches.zig:102`-`:111`).
    pub branches: bool,
    pub branch_rows: i64,
    pub mhc_defer: bool,
    pub mhc_defer_hold: bool,
    pub coef_late: bool,
    pub mhc_defer_hold_rows: i64,
}

impl InstallPlan {
    /// Writes the emitter-option overlay into `o` (the `f.opts.*` writes of
    /// `branches.zig:102`-`:111`).
    pub fn apply(&self, o: &mut Options) {
        if self.branches {
            o.branches = true;
            o.branch_rows = self.branch_rows;
        }
        if self.mhc_defer {
            o.mhc_defer = true;
            o.mhc_defer_hold = self.mhc_defer_hold;
            o.coef_late = self.coef_late;
            o.mhc_defer_hold_rows = self.mhc_defer_hold_rows;
        }
    }
}

/// `install`'s host decision: `None` when both `TF_DSV41_BRANCHES` and the
/// deferred `r1` path are off, otherwise the overlay and stream priorities.
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for a malformed `TF_DSV41_BRANCHES*`
/// knob, or (only when `dfr` is on) a malformed deferred knob.
pub fn install_plan(get: &Get<'_>, opts_r1: bool) -> Result<Option<InstallPlan>, KnobError> {
    let s: Settings = branches::settings_of(get)?;
    let dfr = branches::mhc_defer(get)? && opts_r1;
    if !s.on && !dfr {
        return Ok(None);
    }
    let mut plan = InstallPlan {
        side: None,
        deferred: None,
        branches: false,
        branch_rows: Options::default().branch_rows,
        mhc_defer: false,
        mhc_defer_hold: false,
        coef_late: false,
        mhc_defer_hold_rows: 0,
    };
    if s.on {
        plan.side = Some(if s.prio == Prio::Side {
            SidePriority::Highest
        } else {
            SidePriority::Default
        });
        plan.branches = true;
        plan.branch_rows = s.rows;
    }
    if dfr {
        // mhc_cuda._side: torch's default priority
        plan.deferred = Some(SidePriority::Default);
        plan.mhc_defer = true;
        plan.mhc_defer_hold = branches::defer_at(get(ENV_MHC_DEFER_AT).as_deref())?;
        plan.coef_late = branches::coef_late(get)?;
        plan.mhc_defer_hold_rows = branches::defer_at_rows(get)?;
    }
    Ok(Some(plan))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    /// Port-added: `install` returns `None` with both branches and deferred
    /// off, and never reads the deferred env in that case (a malformed
    /// `TF_DSV41_MHC_DEFER_AT_ROWS` is ignored), matching `branches.zig:94`.
    #[test]
    fn install_plan_is_none_when_both_modes_are_off() {
        assert_eq!(install_plan(&table(&[]), false), Ok(None));
        let malformed = table(&[("TF_DSV41_MHC_DEFER_AT_ROWS", "not-a-number")]);
        assert_eq!(install_plan(&malformed, false), Ok(None));
        // mhc defer set but r1 off: dfr is false, so still None
        let defer_no_r1 = table(&[("TF_DSV41_MHC_DEFER", "1")]);
        assert_eq!(install_plan(&defer_no_r1, false), Ok(None));
        // r1 on alone does not install deferred mode
        assert_eq!(install_plan(&table(&[]), true), Ok(None));
    }

    /// Port-added: branches on sets the side stream with marks, highest
    /// priority only for `prio=side` (else default), and writes
    /// `branches`/`branch_rows` (`branches.zig:100`-`:105`).
    #[test]
    fn install_plan_writes_branches_and_side_priority() {
        let side = table(&[
            ("TF_DSV41_BRANCHES", "1"),
            ("TF_DSV41_BRANCHES_ROWS", "24"),
            ("TF_DSV41_BRANCHES_PRIO", "side"),
        ]);
        let p = install_plan(&side, false).unwrap().unwrap();
        assert_eq!(p.side, Some(SidePriority::Highest));
        assert_eq!(p.deferred, None);
        assert!(p.branches);
        assert_eq!(p.branch_rows, 24);
        assert!(!p.mhc_defer);
        let mut o = Options {
            branch_rows: 64,
            ..Options::default()
        };
        p.apply(&mut o);
        assert!(o.branches);
        assert_eq!(o.branch_rows, 24);
        assert!(!o.mhc_defer);

        for prio in ["main", "equal"] {
            let pairs = [("TF_DSV41_BRANCHES", "1"), ("TF_DSV41_BRANCHES_PRIO", prio)];
            let t = table(&pairs);
            let p = install_plan(&t, false).unwrap().unwrap();
            assert_eq!(p.side, Some(SidePriority::Default));
            assert_eq!(p.branch_rows, 64);
        }
        // malformed TF_DSV41_BRANCHES* knob is refused before early return
        let bad = table(&[("TF_DSV41_BRANCHES_PRIO", "highest")]);
        assert_eq!(install_plan(&bad, true), Err(KnobError::InvalidEnvironment));
    }

    /// Port-added: deferred mode requires both `TF_DSV41_MHC_DEFER` and
    /// `opts.r1`; it sets the default-priority deferred stream and reads
    /// `TF_DSV41_MHC_DEFER_AT` / `_COEF_LATE` / `_ROWS`
    /// (`branches.zig:106`-`:112`).
    #[test]
    fn install_plan_reads_deferred_knobs_only_when_r1_and_mhc_defer_are_on() {
        let base = [
            ("TF_DSV41_MHC_DEFER", "1"),
            ("TF_DSV41_MHC_DEFER_AT", "exchange"),
            ("TF_DSV41_COEF_LATE", "1"),
            ("TF_DSV41_MHC_DEFER_AT_ROWS", "16"),
        ];
        let p = install_plan(&table(&base), true).unwrap().unwrap();
        assert_eq!(p.deferred, Some(SidePriority::Default));
        assert_eq!(p.side, None);
        assert!(!p.branches);
        assert!(p.mhc_defer && p.mhc_defer_hold && p.coef_late);
        assert_eq!(p.mhc_defer_hold_rows, 16);
        let mut o = Options::default();
        p.apply(&mut o);
        assert!(o.mhc_defer && o.mhc_defer_hold && o.coef_late);
        assert_eq!(o.mhc_defer_hold_rows, 16);
        assert!(!o.branches);
        assert!(o.holds_deferred(16));
        assert!(!o.holds_deferred(17));

        // defer-at off / row cap unset: hold false, rows 0
        let off = table(&[("TF_DSV41_MHC_DEFER", "1"), ("TF_DSV41_MHC_DEFER_AT", "0")]);
        let p = install_plan(&off, true).unwrap().unwrap();
        assert!(p.mhc_defer && !p.mhc_defer_hold && !p.coef_late);
        assert_eq!(p.mhc_defer_hold_rows, 0);

        // malformed deferred knob refused only when dfr is on
        let bad = table(&[
            ("TF_DSV41_MHC_DEFER", "1"),
            ("TF_DSV41_MHC_DEFER_AT_ROWS", "65"),
        ]);
        assert_eq!(install_plan(&bad, true), Err(KnobError::InvalidEnvironment));
        assert_eq!(install_plan(&bad, false), Ok(None));

        // both modes on: side and deferred streams both installed
        let both = table(&[
            ("TF_DSV41_BRANCHES", "1"),
            ("TF_DSV41_BRANCHES_ROWS", "32"),
            ("TF_DSV41_BRANCHES_PRIO", "side"),
            ("TF_DSV41_MHC_DEFER", "1"),
            ("TF_DSV41_MHC_DEFER_AT", "exchange"),
            ("TF_DSV41_COEF_LATE", "1"),
        ]);
        let p = install_plan(&both, true).unwrap().unwrap();
        assert_eq!(p.side, Some(SidePriority::Highest));
        assert_eq!(p.deferred, Some(SidePriority::Default));
        assert!(p.branches && p.branch_rows == 32);
        assert!(p.mhc_defer && p.mhc_defer_hold && p.coef_late);
    }
}
