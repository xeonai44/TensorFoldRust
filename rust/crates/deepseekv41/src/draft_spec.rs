//! The next round's DSpark pass started after a verify window
//! (`TF_DSV41_SPEC_DRAFT=1`): GPU drafts while host commits.
//!
//! Port of the pure host half of `zig/src/families/deepseek_v41/draft/spec.zig`
//! (313 lines): knobs, bookkeeping, launch/ingest/take/describe and the
//! stats, with a safe [`Pass`] seam in place of `iface.Pass`'s raw vtable.
//! Its host tests from `spec_test.zig` (knobs, the `spec-golden.json` replay)
//! and the speculative-collection ownership test from `ownership_test.zig` /
//! `review_release_test.zig` are mirrored here; the Twin/Lanes integration
//! walks are mirrored in `draft_lanes::tests` (`spec_*`) over the lanes
//! `Engine` and [`crate::draft_lanes::Lanes`]'s `SpecPass` adapter.

use tensorfold_core::environment_read;
use tensorfold_lanes::sampling::Sampling;

use crate::draft_dspark::{self, Params};

/// Upstream: `spec.zig:8  pub const decay`.
pub const DECAY: f64 = 0.8;
/// Upstream: `spec.zig:9  pub const min_rate`.
pub const MIN_RATE: f64 = 0.3;
/// Upstream: `spec.zig:10  pub const probe`.
pub const PROBE: u8 = 8;

/// The module's refusals or the pass seam's failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    TooManySlots,
    CollectFailed,
    /// The pass seam's own failure (its message, as the lanes error funnels).
    Backend(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidEnvironment => f.write_str("InvalidEnvironment"),
            Error::TooManySlots => f.write_str("TooManySlots"),
            Error::CollectFailed => f.write_str("CollectFailed"),
            Error::Backend(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

/// Upstream: `spec.zig:12  pub const Settings`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    /// `TF_DSV41_SPEC_DRAFT`
    pub on: bool,
    /// `TF_DSV41_SPEC_NUCLEUS`: rounds with top-p-without-top-k rows speculate too
    pub nucleus: bool,
}

impl Settings {
    /// Upstream: `spec.zig:17  fromEnv`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed switch.
    pub fn from_env() -> Result<Settings, Error> {
        let spec = std::env::var("TF_DSV41_SPEC_DRAFT").ok();
        let nucleus = std::env::var("TF_DSV41_SPEC_NUCLEUS").ok();
        Settings::parse(spec.as_deref(), nucleus.as_deref())
    }

    /// `fromEnv`, the pass `on` while `TF_DSV41_SPEC_DRAFT` is unset.
    ///
    /// Upstream: `spec.zig:23  fromEnvOr`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed switch.
    pub fn from_env_or(on: bool) -> Result<Settings, Error> {
        let spec = std::env::var("TF_DSV41_SPEC_DRAFT").ok();
        let nucleus = std::env::var("TF_DSV41_SPEC_NUCLEUS").ok();
        let mut s = Settings::parse(spec.as_deref(), nucleus.as_deref())?;
        if spec.is_none() {
            s.on = on;
        }
        Ok(s)
    }

    /// The knob values: `0 | 1 | on | off | true | false` (case-insensitive),
    /// empty is 0.
    ///
    /// Upstream: `spec.zig:31  parse`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed switch.
    pub fn parse(spec: Option<&str>, nucleus: Option<&str>) -> Result<Settings, Error> {
        let on = environment_read::value::<bool>("TF_DSV41_SPEC_DRAFT", spec, false)
            .map_err(|_| Error::InvalidEnvironment)?;
        let nucleus =
            environment_read::value::<bool>("TF_DSV41_SPEC_NUCLEUS", nucleus, false)
                .map_err(|_| Error::InvalidEnvironment)?;
        Ok(Settings { on, nucleus })
    }
}

/// A nucleus row: T > 0, top_k 0 and 0 < top_p < 1.
///
/// Upstream: `spec.zig:41  pub fn isNucleus`.
#[must_use]
pub fn is_nucleus(s: Option<Sampling>) -> bool {
    let Some(x) = s else {
        return false;
    };
    x.temperature > 0.0 && x.top_k == 0 && x.top_p > 0.0 && x.top_p < 1.0
}

/// Why a speculation was dropped.
///
/// Upstream: `spec.zig:47  pub const Why`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Reset,
    Unused,
    Slots,
    Commit,
    Pending,
    Inputs,
}

impl Why {
    pub const ALL: [Why; 6] = [
        Why::Reset,
        Why::Unused,
        Why::Slots,
        Why::Commit,
        Why::Pending,
        Why::Inputs,
    ];

    /// Upstream's enum tag text.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Why::Reset => "reset",
            Why::Unused => "unused",
            Why::Slots => "slots",
            Why::Commit => "commit",
            Why::Pending => "pending",
            Why::Inputs => "inputs",
        }
    }

    fn index(self) -> usize {
        match self {
            Why::Reset => 0,
            Why::Unused => 1,
            Why::Slots => 2,
            Why::Commit => 3,
            Why::Pending => 4,
            Why::Inputs => 5,
        }
    }
}

/// Upstream: `spec.zig:49  pub const Stats`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub launched: u64,
    pub hit: u64,
    pub miss: [u64; 6],
    pub commit_differs: u64,
    /// commits whose ingest the speculation had done
    pub ingests_skipped: u64,
    /// slots speculated over every launch (each ingested its window's rows once)
    pub launched_slots: u64,
}

impl Stats {
    /// Upstream: `spec.zig:61  pub fn missed`.
    #[must_use]
    pub fn missed(&self) -> u64 {
        self.miss.iter().sum()
    }
}

/// A DSpark window of the round, as the speculation sees it.
///
/// Upstream: `spec.zig:67  pub const Candidate`.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub slot: u32,
    /// the window's start (its pending row's position)
    pub start: u64,
    /// drafts the window's choices accept
    pub accepted: u32,
    /// the choice after them: the next pending token
    pub bonus: u32,
    pub sampling: Option<Sampling>,
}

/// One slot of a DSpark pass.
///
/// Upstream: `iface.zig` `Ask`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ask {
    pub slot: u32,
    pub anchor: u32,
    pub start: u64,
    pub params: Params,
}

/// One slot's pass results.
///
/// Upstream: `iface.zig` `Proposal`.
pub struct Proposal<'a> {
    pub drafts: &'a mut [u32],
    pub conf: &'a mut [f32],
    pub cand: Option<&'a mut [i32]>,
    pub base: Option<&'a mut [f32]>,
}

/// The safe seam replacing `iface.Pass`'s raw-pointer vtable for the pure host
/// bookkeeping tested here.
pub trait Pass {
    /// Start a pass `collect` finishes; `Ok(false)`: no split begin (propose now).
    ///
    /// # Errors
    /// The pass's own failure.
    fn begin(&mut self, _asks: &[Ask]) -> Result<bool, Error> {
        Ok(false)
    }
    /// One pass over every ask; results into `out` in ask order.
    ///
    /// # Errors
    /// The pass's own failure.
    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error>;
    /// The begun pass's results, in its asks' order.
    ///
    /// # Errors
    /// The pass's own failure (the pending ownership stays for retry).
    fn collect(&mut self, _out: &mut [Proposal<'_>]) -> Result<(), Error> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Win {
    start: u64,
    accepted: u32,
    ask: Ask,
    epoch: u64,
    matched: Option<bool>,
}

/// Upstream: `spec.zig:77  pub const Spec`.
#[derive(Clone, Debug)]
pub struct Spec {
    pub settings: Settings,
    pub block: usize,
    pub cands: usize,
    pub rate: Vec<f64>,
    pub skipped: Vec<u32>,
    pub epoch: Vec<u64>,
    wins: Vec<Option<Win>>,
    asks: Vec<Ask>,
    pub n: usize,
    pub live: bool,
    /// a pass begun on the device and not collected yet (`Pass.begin`)
    pub begun: bool,
    drafts: Vec<u32>,
    conf: Vec<f32>,
    cand: Vec<i32>,
    base: Vec<f32>,
    pub trees: bool,
    pub stats: Stats,
}

impl Spec {
    /// Upstream: `spec.zig:96  pub fn init`.
    #[must_use]
    pub fn new(settings: Settings, slots: usize, block: usize, candidates: usize) -> Spec {
        Spec {
            settings,
            block,
            cands: candidates,
            rate: vec![1.0; slots],
            skipped: vec![0; slots],
            epoch: vec![0; slots],
            wins: vec![None; slots],
            asks: vec![Ask::default(); slots],
            n: 0,
            live: false,
            begun: false,
            drafts: vec![0; slots * block],
            conf: vec![0.0; slots * block],
            cand: vec![0; slots * block * candidates],
            base: vec![0.0; slots * block * candidates],
            trees: false,
            stats: Stats::default(),
        }
    }

    // -- bookkeeping ----------------------------------------------------------------------------------------

    /// The slot was reset (a new request, a release): its speculation and rate
    /// start over.
    ///
    /// Upstream: `spec.zig:120  pub fn forget`.
    pub fn forget(&mut self, slot: u32) {
        self.epoch[slot as usize] += 1;
        self.rate[slot as usize] = 1.0;
        self.skipped[slot as usize] = 0;
        if self.live && self.wins[slot as usize].is_some() {
            self.drop_why(Why::Reset);
        }
    }

    /// Upstream: `spec.zig:127  pub fn wanted`.
    pub fn wanted(&mut self, slot: u32) -> bool {
        if self.rate[slot as usize] >= MIN_RATE {
            return true;
        }
        self.skipped[slot as usize] += 1;
        if self.skipped[slot as usize] >= u32::from(PROBE) {
            self.skipped[slot as usize] = 0;
            return true;
        }
        false
    }

    /// `wanted` without counting a skip: whether a launch after this slot's
    /// coming window would take it (the arm).
    ///
    /// Upstream: `spec.zig:136  pub fn wouldWant`.
    #[must_use]
    pub fn would_want(&self, slot: u32) -> bool {
        self.rate[slot as usize] >= MIN_RATE
            || self.skipped[slot as usize] + 1 >= u32::from(PROBE)
    }

    fn score(&mut self, hit: bool) {
        let add = if hit { 1.0 } else { 0.0 };
        let n = self.n;
        let asks = &self.asks;
        for a in &asks[..n] {
            let slot = a.slot as usize;
            self.rate[slot] = DECAY * self.rate[slot] + (1.0 - DECAY) * add;
        }
    }

    fn end(&mut self) {
        let n = self.n;
        for i in 0..n {
            let slot = self.asks[i].slot as usize;
            self.wins[slot] = None;
        }
        self.n = 0;
        self.live = false;
    }

    fn drop_why(&mut self, why: Why) {
        self.stats.miss[why.index()] += 1;
        self.score(false);
        self.end();
    }

    /// A window without speculation: an unused one is dropped.
    ///
    /// Upstream: `spec.zig:151  pub fn clear`.
    pub fn clear(&mut self) {
        if self.live {
            self.drop_why(Why::Unused);
        }
    }

    /// Whether the round's windows may speculate at all (not tree rounds;
    /// nucleus rows only with the knob).
    ///
    /// Upstream: `spec.zig:156  pub fn roundAllowed`.
    #[must_use]
    pub fn round_allowed(&self, tree_round: bool, any_nucleus: bool) -> bool {
        !tree_round && (!any_nucleus || self.settings.nucleus)
    }

    // -- launch (after the window) ---------------------------------------------------------------------------

    /// Drops an unused speculation, takes the wanted candidates; returns their
    /// asks (caller ingests, then `run`s).
    ///
    /// Upstream: `spec.zig:162  pub fn launch`.
    pub fn launch(&mut self, cands: &[Candidate]) -> &[Ask] {
        if self.live {
            self.drop_why(Why::Unused);
        }
        for c in cands {
            let slot = c.slot as usize;
            if slot >= self.wins.len() {
                continue;
            }
            if !self.wanted(c.slot) {
                continue;
            }
            if self.wins[slot].is_some() {
                continue; // one window a slot
            }
            let next = c.start + u64::from(c.accepted) + 1;
            let ask = Ask {
                slot: c.slot,
                anchor: c.bonus,
                start: next,
                params: Params::of(c.sampling, next),
            };
            self.asks[self.n] = ask;
            self.wins[slot] = Some(Win {
                start: c.start,
                accepted: c.accepted,
                ask,
                epoch: self.epoch[slot],
                matched: None,
            });
            self.n += 1;
        }
        if self.n == 0 {
            return &[];
        }
        self.live = true;
        self.stats.launched += 1;
        self.stats.launched_slots += self.n as u64;
        &self.asks[..self.n]
    }

    #[allow(clippy::too_many_arguments)]
    fn proposals<'a>(
        block: usize,
        cands: usize,
        trees: bool,
        drafts: &'a mut [u32],
        conf: &'a mut [f32],
        cand: &'a mut [i32],
        base: &'a mut [f32],
        n: usize,
    ) -> Vec<Proposal<'a>> {
        let b = block;
        let c = cands;
        let mut out = Vec::with_capacity(n);
        let mut d = drafts;
        let mut cf = conf;
        let mut cd = cand;
        let mut bs = base;
        for _ in 0..n {
            let (drafts_i, d_rest) = d.split_at_mut(b);
            let (conf_i, cf_rest) = cf.split_at_mut(b);
            let (cand_i, cd_rest) = if trees {
                let (a, r) = cd.split_at_mut(b * c);
                (Some(a), r)
            } else {
                (None, cd)
            };
            let (base_i, bs_rest) = if trees {
                let (a, r) = bs.split_at_mut(b * c);
                (Some(a), r)
            } else {
                (None, bs)
            };
            out.push(Proposal {
                drafts: drafts_i,
                conf: conf_i,
                cand: cand_i,
                base: base_i,
            });
            d = d_rest;
            cf = cf_rest;
            cd = cd_rest;
            bs = bs_rest;
        }
        out
    }

    /// The pass over the launched asks: begun on device if possible (`settle`
    /// collects), else now; `trees`: gather too.
    ///
    /// Upstream: `spec.zig:184  pub fn run`.
    ///
    /// # Errors
    /// [`Error::TooManySlots`] past 64 slots, or the pass's own failure.
    pub fn run<P: Pass>(&mut self, pass: &mut P, trees: bool) -> Result<(), Error> {
        if !self.live {
            return Ok(());
        }
        self.trees = trees;
        let n = self.n;
        if pass.begin(&self.asks[..n])? {
            self.begun = true;
            return Ok(());
        }
        if n > 64 {
            return Err(Error::TooManySlots);
        }
        let Self {
            asks,
            drafts,
            conf,
            cand,
            base,
            block,
            cands,
            ..
        } = self;
        let mut props = Self::proposals(*block, *cands, trees, drafts, conf, cand, base, n);
        pass.propose(&asks[..n], &mut props)
    }

    /// Collects a begun pass before other pass, target or ingest work
    /// (collective order); proposals stay for `take`.
    ///
    /// Upstream: `spec.zig:198  pub fn settle`.
    ///
    /// # Errors
    /// [`Error::TooManySlots`] past 64 slots, or the pass's own failure (then
    /// `begun` stays true for retry).
    pub fn settle<P: Pass>(&mut self, pass: &mut P) -> Result<(), Error> {
        if !self.begun {
            return Ok(());
        }
        let n = self.n;
        if n > 64 {
            return Err(Error::TooManySlots);
        }
        let trees = self.trees;
        {
            let Self {
                drafts,
                conf,
                cand,
                base,
                block,
                cands,
                ..
            } = self;
            let mut props = Self::proposals(*block, *cands, trees, drafts, conf, cand, base, n);
            pass.collect(&mut props)?;
        }
        self.begun = false;
        Ok(())
    }

    // -- consumers (the next round) --------------------------------------------------------------------------

    /// At the commit's ingest: true when the speculation ingested this
    /// window's kept path (a chain 0..accepted).
    ///
    /// Upstream: `spec.zig:211  pub fn ingested`.
    pub fn ingested(&mut self, slot: u32, start: u64, path: &[u32]) -> bool {
        if !self.live {
            return false;
        }
        let Some(w) = self.wins.get_mut(slot as usize).and_then(|x| x.as_mut()) else {
            return false;
        };
        if w.start != start || w.epoch != self.epoch[slot as usize] {
            return false;
        }
        let ok = path.len() == w.accepted as usize + 1
            && path.iter().enumerate().all(|(i, &r)| r == i as u32);
        w.matched = Some(ok);
        if ok {
            self.stats.ingests_skipped += 1;
        } else {
            self.stats.commit_differs += 1;
        }
        ok
    }

    /// After `ingested` said no: the speculation ingested another path of this
    /// window (the commit's must land anyway).
    ///
    /// Upstream: `spec.zig:223  pub fn differs`.
    #[must_use]
    pub fn differs(&self, slot: u32, start: u64) -> bool {
        if !self.live || slot as usize >= self.wins.len() {
            return false;
        }
        let Some(w) = self.wins[slot as usize] else {
            return false;
        };
        w.start == start && w.epoch == self.epoch[slot as usize] && w.matched == Some(false)
    }

    /// At the draft: the speculated proposals into `out` (caller's ask order)
    /// and true, or false; the speculation ends.
    ///
    /// Upstream: `spec.zig:230  pub fn take`.
    pub fn take(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> bool {
        if !self.live {
            return false;
        }
        let why: Option<Why> = 'check: {
            if asks.len() != self.n {
                break 'check Some(Why::Slots);
            }
            for a in asks {
                if a.slot as usize >= self.wins.len() || self.wins[a.slot as usize].is_none() {
                    break 'check Some(Why::Slots);
                }
            }
            for a in asks {
                let w = self.wins[a.slot as usize].unwrap();
                if w.matched != Some(true) || w.epoch != self.epoch[a.slot as usize] {
                    break 'check Some(Why::Commit);
                }
                if w.ask.anchor != a.anchor || w.ask.start != a.start {
                    break 'check Some(Why::Pending);
                }
                if w.ask.params != a.params {
                    break 'check Some(Why::Inputs);
                }
            }
            None
        };
        if let Some(y) = why {
            self.drop_why(y);
            return false;
        }
        let b = self.block;
        let c = self.cands;
        let n = self.n;
        for (a, o) in asks.iter().zip(out.iter_mut()) {
            let Some(i) = self.asks[..n].iter().position(|x| x.slot == a.slot) else {
                continue;
            };
            let drafts = &self.drafts[i * b..][..b];
            let conf = &self.conf[i * b..][..b];
            let take_b = b.min(o.drafts.len()).min(drafts.len());
            o.drafts[..take_b].copy_from_slice(&drafts[..take_b]);
            let take_c = b.min(o.conf.len()).min(conf.len());
            o.conf[..take_c].copy_from_slice(&conf[..take_c]);
            if let Some(cd) = o.cand.as_mut() {
                let src = &self.cand[i * b * c..][..b * c];
                let m = cd.len().min(src.len());
                cd[..m].copy_from_slice(&src[..m]);
            }
            if let Some(bs) = o.base.as_mut() {
                let src = &self.base[i * b * c..][..b * c];
                let m = bs.len().min(src.len());
                bs[..m].copy_from_slice(&src[..m]);
            }
        }
        self.score(true);
        self.stats.hit += 1;
        self.end();
        true
    }

    /// `"speculative DSpark passes L launched, H used, M dropped (why n, ...)"`.
    ///
    /// Upstream: `spec.zig:287  pub fn describe`.
    #[must_use]
    pub fn describe(&self) -> String {
        let st = &self.stats;
        let mut out = format!(
            "speculative DSpark passes {} launched, {} used, {} dropped",
            st.launched,
            st.hit,
            st.missed()
        );
        let mut first = true;
        for y in Why::ALL {
            let v = st.miss[y.index()];
            if v == 0 {
                continue;
            }
            if first {
                out.push_str(" (");
            } else {
                out.push_str(", ");
            }
            out.push_str(&format!("{} {}", y.tag(), v));
            first = false;
        }
        if !first {
            out.push(')');
        }
        out.push_str(&format!(", {} commit ingests skipped", st.ingests_skipped));
        out
    }
}

/// `dspark::Params::of` shorthand for tests that build asks from a sampling.
#[must_use]
pub fn params_of(sampling: Option<Sampling>, start: u64) -> Params {
    draft_dspark::Params::of(sampling, start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const GOLDEN: &str = include_str!("../fixtures/spec-golden.json");

    /// Mirrors `spec_test.zig:20  test "the knobs parse as Python's"`.
    #[test]
    fn the_knobs_parse_as_pythons() {
        assert_eq!(Settings::parse(None, None).unwrap(), Settings::default());
        assert_eq!(
            Settings::parse(Some(" On"), Some("")).unwrap(),
            Settings { on: true, nucleus: false }
        );
        assert_eq!(
            Settings::parse(Some("true"), Some("1")).unwrap(),
            Settings {
                on: true,
                nucleus: true
            }
        );
        assert_eq!(
            Settings::parse(Some("0"), Some("off")).unwrap(),
            Settings::default()
        );
        assert_eq!(
            Settings::parse(Some("2"), None),
            Err(Error::InvalidEnvironment)
        );
        assert!(is_nucleus(Some(Sampling {
            seed: 1,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0
        })));
        assert!(!is_nucleus(Some(Sampling {
            seed: 1,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.0
        })));
        assert!(!is_nucleus(Some(Sampling {
            seed: 1,
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0
        })));
        assert!(!is_nucleus(None));
    }

    fn int(v: &Value) -> u64 {
        v.as_i64().expect("integer") as u64
    }

    /// The golden's keyed noise: `[]` greedy, `[seed]` sampled (compared as params).
    fn sampling_of(v: &Value) -> Option<Sampling> {
        let a = v.as_array().expect("sampling");
        if a.is_empty() {
            return None;
        }
        Some(Sampling {
            seed: int(&a[0]),
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        })
    }

    fn num(v: &Value) -> f64 {
        v.as_f64().expect("number")
    }

    fn expect_state(s: &Spec, want: &Value) {
        let o = want.as_object().expect("state object");
        for (w, g) in o["rates"].as_array().expect("rates").iter().zip(&s.rate) {
            assert_eq!(num(w), *g);
        }
        for (w, g) in o["skipped"].as_array().expect("skipped").iter().zip(&s.skipped) {
            assert_eq!(int(w) as u32, *g);
        }
        assert_eq!(int(&o["launched"]), s.stats.launched);
        assert_eq!(int(&o["hit"]), s.stats.hit);
        assert_eq!(int(&o["differs"]), s.stats.commit_differs);
        let miss = o["miss"].as_object().expect("miss object");
        for y in Why::ALL {
            let w = miss.get(y.tag()).map_or(0, int);
            assert_eq!(w, s.stats.miss[y.index()]);
        }
    }

    /// Mirrors `spec_test.zig:64  test "the decisions replay spec.py's (launch, ingested, take, forget, clear, rates, probes)"`.
    #[test]
    fn the_decisions_replay_spec_pys() {
        let parsed: Value = serde_json::from_str(GOLDEN).expect("golden json");
        assert_eq!(DECAY, num(&parsed["decay"]));
        assert_eq!(MIN_RATE, num(&parsed["min_rate"]));
        assert_eq!(u64::from(PROBE), int(&parsed["probe"]));
        let mut s = Spec::new(
            Settings {
                on: true,
                nucleus: false,
            },
            4,
            5,
            1,
        );
        let mut drafts = [[0u32; 5]; 4];
        let mut conf = [[0.0f32; 5]; 4];
        for op in parsed["ops"].as_array().expect("ops") {
            let o = op.as_object().expect("op object");
            let kind = o["op"].as_str().expect("op");
            if kind == "forget" {
                s.forget(int(&o["slot"]) as u32);
            } else if kind == "clear" {
                s.clear();
            } else if kind == "launch" {
                let items = o["cands"].as_array().expect("cands");
                let mut cands: Vec<Candidate> = Vec::new();
                for c in items {
                    let a = c.as_array().expect("cand");
                    cands.push(Candidate {
                        slot: int(&a[0]) as u32,
                        start: int(&a[1]),
                        accepted: int(&a[2]) as u32,
                        bonus: int(&a[3]) as u32,
                        sampling: sampling_of(&a[4]),
                    });
                }
                let asks = s.launch(&cands);
                assert_eq!(o["got"].as_bool().expect("got"), !asks.is_empty());
            } else if kind == "ingested" {
                for c in o["commits"].as_array().expect("commits") {
                    let a = c.as_array().expect("commit");
                    let n = int(&a[2]) as usize + 1;
                    let path: Vec<u32> = (0..n as u32).collect();
                    assert_eq!(
                        a[3].as_bool().expect("expected"),
                        s.ingested(int(&a[0]) as u32, int(&a[1]), &path)
                    );
                }
            } else {
                let items = o["asks"].as_array().expect("asks");
                let mut asks: Vec<Ask> = Vec::new();
                for c in items {
                    let a = c.as_array().expect("ask");
                    let start = int(&a[2]);
                    asks.push(Ask {
                        slot: int(&a[0]) as u32,
                        anchor: int(&a[1]) as u32,
                        start,
                        params: Params::of(sampling_of(&a[3]), start),
                    });
                }
                let mut out: Vec<Proposal<'_>> = drafts
                    .iter_mut()
                    .zip(conf.iter_mut())
                    .map(|(d, c)| Proposal {
                        drafts: d,
                        conf: c,
                        cand: None,
                        base: None,
                    })
                    .collect();
                assert_eq!(
                    o["got"].as_bool().expect("got"),
                    s.take(&asks, &mut out)
                );
            }
            expect_state(&s, &o["state"]);
        }
    }

    struct FaultPass;

    impl Pass for FaultPass {
        fn propose(&mut self, _asks: &[Ask], _out: &mut [Proposal<'_>]) -> Result<(), Error> {
            Ok(())
        }
        fn collect(&mut self, _out: &mut [Proposal<'_>]) -> Result<(), Error> {
            Err(Error::CollectFailed)
        }
    }

    /// Mirrors the speculative-collection test of `ownership_test.zig:43` and
    /// `review_release_test.zig:43` (adapted to the safe [`Pass`] seam):
    /// unsuccessful speculative collection retains its pending ownership for retry.
    #[test]
    fn unsuccessful_speculative_collection_retains_its_pending_ownership_for_retry() {
        let mut spec = Spec::new(
            Settings {
                on: true,
                nucleus: false,
            },
            1,
            1,
            1,
        );
        spec.begun = true;
        spec.n = 0;
        let mut pass = FaultPass;
        assert_eq!(spec.settle(&mut pass), Err(Error::CollectFailed));
        assert!(spec.begun);
    }
}
