//! GLM's opt-in copy facts; acceptance estimates and cost allocation stay in
//! the shared lane core.
//!
//! Port of `zig/src/families/glm/cuda_copy_policy.zig` (51 lines, no inline
//! tests). The host half is the two seeded cost tables, [`apply`] over
//! `tensorfold_lanes::Model`, [`confidence`] over `mtp_policy::Controls` and
//! the [`held`] prefix rule. The upstream `cuda_lanes.Lanes`/`cuda_engine`
//! types are device-side and not ported; [`held`] adapts its state and the
//! backend `probabilities` vtable call to the safe [`HeldHost`] seam over
//! `lanes::Stream` (no production `unsafe`). Port-added host tests cover the
//! policy computations.

use tensorfold_lanes::config::Model;
use tensorfold_lanes::mtp_policy::Controls;
use tensorfold_lanes::{Cost, Error as LanesError, Held, Stream};

use crate::cuda_pages::WINDOW_ROWS;

/// A shared window's rows (`cuda_engine.zig:42 shared_rows`).
pub const SHARED_ROWS: usize = 32;
/// The most drafts a stream's head holds (`cuda_engine.zig:30 max_drafts`).
pub const MAX_DRAFTS: usize = 15;

/// A window's ms by rows (upstream `costTable`: width `i + 1`, ms
/// `one + row * i`).
const fn cost_table<const N: usize>(one: f64, row: f64) -> [Cost; N] {
    let mut c = [Cost { width: 0, ms: 0.0 }; N];
    let mut i = 0;
    while i < N {
        c[i] = Cost {
            width: i as u32 + 1,
            ms: one + row * i as f64,
        };
        i += 1;
    }
    c
}

/// With DFlash2: a window's ms by rows on two GB10s (EXL3, TF_GLM_PROF: 86 to
/// 107 ms at 5 to 8), shared as `glm_cuda`'s.
///
/// Upstream: `cuda_copy_policy.zig:6  pub const window_costs`.
pub const WINDOW_COSTS: [Cost; WINDOW_ROWS] = cost_table(52.0, 6.8);

/// Upstream: `cuda_copy_policy.zig:7  pub const shared_costs`.
pub const SHARED_COSTS: [Cost; SHARED_ROWS] = cost_table(76.0, 4.1);

/// The serving drafts switch wins; unset keeps the family's facts.
/// `measured`: timed prices, so no seed tables.
///
/// Upstream: `cuda_copy_policy.zig:16  pub fn apply`.
#[must_use]
pub fn apply(base: Model<'_>, enabled: bool, measured: bool) -> Model<'_> {
    if !enabled || !base.mtp {
        return base;
    }
    let mut m = base;
    m.root_copies = true;
    m.context_copies = true;
    m.copy_match = 4;
    m.own_copy_rates = true;
    m.plain_guard = true;
    if !measured {
        m.window_costs = &WINDOW_COSTS;
    }
    if !measured {
        m.shared_costs = &SHARED_COSTS;
    }
    m.window_costs_lone = false; // every copy pays for its rows, in shared rounds too
    m.shared_drafts = 0;
    // Keep head confidence in the backend's probabilities so every copy still
    // pays its target-window cost.
    m.draft_confidence = None;
    m
}

/// The same shared confidence prefix, encoded as zero tail probabilities for
/// the ordinary cost allocator.
///
/// Upstream: `cuda_copy_policy.zig:34  pub fn confidence`.
pub fn confidence(floor: Option<f64>, chances: &mut [f64]) {
    if floor.is_none() {
        return;
    }
    let kept = Controls { cap: None, floor }.prefix(chances);
    chances[kept..].fill(0.0);
}

/// Why a held-prefix query refused (upstream's error names plus a backend
/// probability failure).
#[derive(Clone, Debug, PartialEq)]
pub enum HeldError {
    UnknownStream,
    NoHeldDrafts,
    NoDraftProbabilities,
    Backend(LanesError),
}

impl std::fmt::Display for HeldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HeldError::UnknownStream => f.write_str("UnknownStream"),
            HeldError::NoHeldDrafts => f.write_str("NoHeldDrafts"),
            HeldError::NoDraftProbabilities => f.write_str("NoDraftProbabilities"),
            HeldError::Backend(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for HeldError {}

impl From<LanesError> for HeldError {
    fn from(e: LanesError) -> HeldError {
        HeldError::Backend(e)
    }
}

/// The host state and backend `probabilities` slot [`held`] reads
/// (upstream's `Lanes` fields and its backend vtable call).
pub trait HeldHost {
    fn mtp_confidence(&self) -> Option<f64>;
    fn copy_confidence(&self) -> bool;
    /// Upstream `self.x.e.drafter != null`.
    fn has_drafter(&self) -> bool;
    /// The stream's held draft count; `None` is upstream's missing map entry.
    fn held_count(&self, stream: &Stream<'_>) -> Option<usize>;
    /// The backend trait's `probabilities` call over a safe `&mut Stream`.
    fn probabilities(
        &mut self,
        stream: &mut Stream<'_>,
        out: &mut [f64],
    ) -> Result<bool, LanesError>;
}

/// Publish the explicit head prefix as the held count, so even a cheaper
/// wider tile cannot cross the cap.
///
/// Upstream: `cuda_copy_policy.zig:41  pub fn held`.
///
/// # Errors
/// [`HeldError::UnknownStream`] for an unknown stream,
/// [`HeldError::NoHeldDrafts`] when more than [`MAX_DRAFTS`] drafts are held,
/// [`HeldError::NoDraftProbabilities`] when the backend has no probabilities,
/// or the backend's own refusal.
pub fn held<H: HeldHost>(host: &mut H, stream: &mut Stream<'_>) -> Result<Option<Held>, HeldError> {
    let Some(confidence) = host.mtp_confidence() else {
        return Ok(None);
    };
    if !host.copy_confidence() || host.has_drafter() {
        return Ok(None);
    }
    let Some(held_n) = host.held_count(stream) else {
        return Err(HeldError::UnknownStream);
    };
    if held_n > MAX_DRAFTS {
        return Err(HeldError::NoHeldDrafts);
    }
    let mut chances = [0f64; MAX_DRAFTS];
    let out = &mut chances[..held_n];
    if !host.probabilities(stream, out)? {
        return Err(HeldError::NoDraftProbabilities);
    }
    let count = Controls {
        cap: None,
        floor: Some(confidence),
    }
    .prefix(out);
    Ok(Some(Held {
        count: count as u32,
        tokens: None,
        parents: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::Spec;

    const PROMPT: &[u32] = &[1, 2, 3];

    fn stream<'a>(id: &'a str) -> Stream<'a> {
        Stream::init(Spec::new(id, PROMPT, 4))
    }

    /// Port-added: the two seed tables are linear in width, 1..=32.
    #[test]
    fn window_and_shared_cost_tables_are_the_seeded_linear_prices_by_rows() {
        assert_eq!(WINDOW_COSTS.len(), 32);
        assert_eq!(SHARED_COSTS.len(), 32);
        for (i, c) in WINDOW_COSTS.iter().enumerate() {
            assert_eq!(c.width as usize, i + 1);
            assert_eq!(c.ms, 52.0 + 6.8 * i as f64);
        }
        for (i, c) in SHARED_COSTS.iter().enumerate() {
            assert_eq!(c.width as usize, i + 1);
            assert_eq!(c.ms, 76.0 + 4.1 * i as f64);
        }
        assert_eq!(WINDOW_COSTS[0], Cost { width: 1, ms: 52.0 });
        assert_eq!(
            SHARED_COSTS[31],
            Cost {
                width: 32,
                ms: 76.0 + 4.1 * 31.0
            }
        );
    }

    /// Port-added: the switch only changes an MTP model, and measured prices
    /// leave the existing tables alone while still setting the copy policy.
    #[test]
    fn apply_sets_the_copy_policy_only_for_an_mtp_model_and_keeps_measured_tables() {
        let no_mtp = Model::default();
        let same = apply(no_mtp, true, false);
        assert!(!same.root_copies);
        assert!(!same.context_copies);
        assert_eq!(same.copy_match, 0);
        assert!(same.window_costs.is_empty());

        let base = Model {
            mtp: true,
            draft_confidence: Some(0.5),
            ..Model::default()
        };
        let off = apply(base, false, false);
        assert!(!off.root_copies);
        assert_eq!(off.draft_confidence, Some(0.5));

        let m = apply(base, true, false);
        assert!(m.root_copies);
        assert!(m.context_copies);
        assert_eq!(m.copy_match, 4);
        assert!(m.own_copy_rates);
        assert!(m.plain_guard);
        assert_eq!(m.window_costs, &WINDOW_COSTS[..]);
        assert_eq!(m.shared_costs, &SHARED_COSTS[..]);
        assert!(!m.window_costs_lone);
        assert_eq!(m.shared_drafts, 0);
        assert_eq!(m.draft_confidence, None);

        let mut priced = base;
        let custom_window = [Cost { width: 1, ms: 3.0 }];
        let custom_shared = [Cost { width: 1, ms: 4.0 }];
        priced.window_costs = &custom_window;
        priced.shared_costs = &custom_shared;
        let measured = apply(priced, true, true);
        assert!(measured.root_copies && measured.context_copies);
        assert_eq!(measured.copy_match, 4);
        assert_eq!(measured.window_costs, &custom_window[..]);
        assert_eq!(measured.shared_costs, &custom_shared[..]);
    }

    /// Port-added: `confidence` zeroes the probabilities past the shared
    /// prefix, leaving `None` untouched and stopping at NaN or below-floor.
    #[test]
    fn confidence_encodes_the_prefix_as_zero_tail_chances() {
        let mut chances = [0.9f64, 0.7, 0.4, 0.3];
        confidence(None, &mut chances);
        assert_eq!(chances, [0.9, 0.7, 0.4, 0.3]);
        confidence(Some(0.5), &mut chances);
        assert_eq!(chances, [0.9, 0.7, 0.0, 0.0]);
        let mut zero = [0.8f64, 0.0, 0.9];
        confidence(Some(0.1), &mut zero);
        assert_eq!(zero, [0.8, 0.0, 0.0]); // the first below-floor (at index 1) cuts the rest
        let mut nan = [0.8f64, f64::NAN, 0.9];
        confidence(Some(0.1), &mut nan);
        assert_eq!(nan, [0.8, 0.0, 0.0]);
    }

    struct FakeHost {
        mtp_confidence: Option<f64>,
        copy_confidence: bool,
        has_drafter: bool,
        held: Option<usize>,
        available: bool,
        chances: Vec<f64>,
        calls: usize,
        fail: bool,
    }

    impl HeldHost for FakeHost {
        fn mtp_confidence(&self) -> Option<f64> {
            self.mtp_confidence
        }
        fn copy_confidence(&self) -> bool {
            self.copy_confidence
        }
        fn has_drafter(&self) -> bool {
            self.has_drafter
        }
        fn held_count(&self, _stream: &Stream<'_>) -> Option<usize> {
            self.held
        }
        fn probabilities(
            &mut self,
            _stream: &mut Stream<'_>,
            out: &mut [f64],
        ) -> Result<bool, LanesError> {
            self.calls += 1;
            if self.fail {
                return Err(LanesError::Backend("planted".into()));
            }
            if !self.available {
                return Ok(false);
            }
            out.copy_from_slice(&self.chances[..out.len()]);
            Ok(true)
        }
    }

    fn host(held: Option<usize>, floor: Option<f64>) -> FakeHost {
        FakeHost {
            mtp_confidence: floor,
            copy_confidence: true,
            has_drafter: false,
            held,
            available: true,
            chances: vec![0.9, 0.7, 0.4, 0.3],
            calls: 0,
            fail: false,
        }
    }

    /// Port-added: the early returns, refusal names and prefix count of `held`.
    #[test]
    fn held_publishes_the_confidence_prefix_or_refuses_by_name() {
        let mut s = stream("s");
        let mut h = host(Some(4), Some(0.5));
        let got = held(&mut h, &mut s).unwrap().unwrap();
        assert_eq!(got.count, 2);
        assert!(got.tokens.is_none() && got.parents.is_none());
        assert_eq!(h.calls, 1);

        let mut none_floor = host(Some(4), None);
        assert!(held(&mut none_floor, &mut s).unwrap().is_none());
        assert_eq!(none_floor.calls, 0);

        let mut no_copy = host(Some(4), Some(0.5));
        no_copy.copy_confidence = false;
        assert!(held(&mut no_copy, &mut s).unwrap().is_none());

        let mut drafter = host(Some(4), Some(0.5));
        drafter.has_drafter = true;
        assert!(held(&mut drafter, &mut s).unwrap().is_none());

        let mut unknown = host(None, Some(0.5));
        assert_eq!(
            held(&mut unknown, &mut s).err().unwrap(),
            HeldError::UnknownStream
        );

        let mut too_many = host(Some(MAX_DRAFTS + 1), Some(0.5));
        assert_eq!(
            held(&mut too_many, &mut s).err().unwrap(),
            HeldError::NoHeldDrafts
        );
        assert_eq!(too_many.calls, 0);

        let mut unavailable = host(Some(4), Some(0.5));
        unavailable.available = false;
        assert_eq!(
            held(&mut unavailable, &mut s).err().unwrap(),
            HeldError::NoDraftProbabilities
        );

        let mut failing = host(Some(4), Some(0.5));
        failing.fail = true;
        assert_eq!(
            held(&mut failing, &mut s).err().unwrap(),
            HeldError::Backend(LanesError::Backend("planted".into()))
        );

        let mut all = host(Some(4), None);
        assert!(held(&mut all, &mut s).unwrap().is_none());
        assert_eq!(all.calls, 0);
    }
}
