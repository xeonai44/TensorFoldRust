//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth
//! and FamilyRounds._head_depth).
//!
//! Port of `zig/src/core/lanes/depth.zig`.

use crate::allocate;
use crate::stream::Stream;

pub use crate::depth_constants::Constants;
use crate::row_cost::RowCost;
use crate::table::Table;
use crate::Error;

/// A stream's acceptance by depth and probe counters (Python
/// `_depth_state[stream]`). Upstream: `depth.zig:17  pub const State`.
pub struct State {
    pub p: Vec<f64>,
    pub rounds: u64,
    pub plain: Option<u64>,
    pub wait: Option<u64>,
    /// plain_guard: the stream's own round times.
    pub ms: Option<Table>,
    /// opt-in copy prices, independent of the head depth rule.
    pub copy_ms: Option<Table>,
    /// Rounds the copy price has taken.
    pub copy_rounds: u64,
    /// The depth this rule last chose: another must beat it by `depth_margin`.
    pub last: Option<i64>,
    /// A probe's depth for the next round (a lone window keeps it).
    pub probe: Option<i64>,
    /// Plain rounds since the copy rule last probed.
    pub copy_plain: Option<u64>,
    /// Plain rounds between probes at most.
    pub copy_wait: Option<u64>,
}

impl State {
    fn new(prior: &[f64], most: usize) -> State {
        State {
            p: prior[..prior.len().min(most.max(1))].to_vec(),
            rounds: 0,
            plain: None,
            wait: None,
            ms: None,
            copy_ms: None,
            copy_rounds: 0,
            last: None,
            probe: None,
            copy_plain: None,
            copy_wait: None,
        }
    }
}

/// What the rule reads of a stream when it decides. Upstream: `depth.zig:31
/// pub const Who` — the state is the stream's own `depth` field, reached through a
/// raw pointer exactly as upstream reaches it through `*?State`.
///
/// Safety: `state` must point at a `Stream`'s `depth` field, `stream` at that
/// stream, both alive and untouched elsewhere while the rule runs (the engine's
/// single-thread invariant, lib.rs).
#[derive(Clone, Copy)]
pub struct Who {
    pub state: *mut Option<State>,
    /// Keyed draws: host work a row that a greedy round does not have.
    pub sampled: bool,
    pub draft_room: i64,
    pub finished: bool,
    pub forced: bool,
    pub granted: Option<u32>,
    /// The grant stopped short of the held drafts: the width did not bind.
    pub grant_short: bool,
    pub stream: Option<*mut Stream<'static>>,
}

/// Whether a copied continuation is ahead of a stream (the round loop proposes;
/// Python `_copy_proposal`). Upstream: `depth.zig:41  Probe` — the same
/// pointer-callback pair, under the crate's single-thread invariants.
#[derive(Clone, Copy)]
pub struct Probe {
    pub ptr: *mut core::ffi::c_void,
    pub copy: unsafe fn(*mut core::ffi::c_void, *mut Who) -> bool,
}

/// Upstream: `depth.zig:46  pub const Overhead`.
#[derive(Clone, Copy)]
pub struct Overhead {
    pub streams: u32,
    /// The fixed part: the forward's excess past its rows.
    pub ms: f64,
    /// The head steps the measured rounds drafted.
    pub head: f64,
}

/// Upstream: `depth.zig:48  pub const Rule`.
pub struct Rule {
    pub k: Constants<'static>,
    pub prior: Vec<f64>,
    pub most_drafts: u32,
    pub family_costs: *const Table,
    pub shared_costs: *const Table,
    pub mtp_step_ms: f64,
    pub plain_guard: bool,
    /// Enables the copy rule; existing head pricing never reads it.
    pub copy_guard: bool,
    /// A greedy stream keeps its rates' depth under this confidence floor.
    pub confidence_floor: Option<f64>,
    /// The model's shared chain cap: most a shared round chains a stream; a
    /// lone one chains `most_drafts` (0: off).
    pub shared_cap: u32,
    /// Granted depths: the last grant plus its slack, not the priced depth.
    pub granted_depth: bool,
    /// Heads are priced as one batched step.
    pub batched_heads: bool,
    pub node_probabilities: bool,
    pub batch_rows: u32,
    /// A round's wall time by drafts, shared by every stream.
    pub round_ms: Table,
    /// A shared round's ms past its forward, by streams (insertion order).
    pub overhead: Vec<Overhead>,
    /// The same for rounds without a sampled stream.
    pub greedy_overhead: Vec<Overhead>,
    /// What rows cost past the table on this machine, learned from rounds.
    pub row_cost: RowCost,
}

impl Rule {
    /// Upstream: `Engine.init` builds the rule from the config's fields
    /// (engine.zig:50-61).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        k: Constants<'static>,
        prior: &[f64],
        most_drafts: u32,
        family_costs: *const Table,
        shared_costs: *const Table,
        mtp_step_ms: f64,
        plain_guard: bool,
        node_probabilities: bool,
        batch_rows: u32,
    ) -> Rule {
        Rule {
            k,
            prior: prior.to_vec(),
            most_drafts,
            family_costs,
            shared_costs,
            mtp_step_ms,
            plain_guard,
            copy_guard: false,
            confidence_floor: None,
            shared_cap: 0,
            granted_depth: false,
            batched_heads: false,
            node_probabilities,
            batch_rows,
            round_ms: Table::new(),
            overhead: Vec::new(),
            greedy_overhead: Vec::new(),
            row_cost: RowCost::default(),
        }
    }

    /// Upstream: `rates` — the stream's own acceptance, seeded from the prior.
    ///
    /// Safety: `who.state` points into a live stream (crate invariants).
    pub fn rates(&self, who: Who) -> Result<&[f64], Error> {
        unsafe {
            let slot = &mut *who.state;
            if slot.is_none() {
                let n = self.prior.len().min((self.most_drafts as usize).max(1));
                *slot = Some(State::new(&self.prior, n));
            }
            Ok(&slot.as_ref().unwrap().p)
        }
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves
    /// toward whether it was kept. Upstream: `observeDepth`.
    pub fn observe_depth(&mut self, who: Who, proposed: i64, accepted: i64) -> Result<(), Error> {
        // Safety: the rule mutates the stream's own depth state under the engine's
        // single-thread invariant.
        let p_len;
        {
            let p = self.rates(who)?;
            p_len = p.len();
        }
        unsafe {
            let p = (*who.state).as_mut().unwrap().p.as_mut_slice();
            let n = proposed.clamp(0, p_len as i64);
            let mut j: i64 = 0;
            while j < n {
                if accepted < j {
                    break;
                }
                let hit: f64 = if accepted > j { 1.0 } else { 0.0 };
                let at = j as usize;
                p[at] += self.k.depth_rate * (hit - p[at]);
                j += 1;
            }
        }
        Ok(())
    }

    /// Round times by depth: the stream's own under `plain_guard` (its sampling
    /// sets a row's host work), else shared. Upstream: `costs`.
    ///
    /// Safety: `who.state` per crate invariants.
    fn costs(&self, who: Option<Who>) -> Result<*mut Table, Error> {
        match who {
            None => Ok(&self.round_ms as *const Table as *mut Table),
            Some(w) => {
                if !self.plain_guard {
                    return Ok(&self.round_ms as *const Table as *mut Table);
                }
                self.rates(w)?;
                unsafe {
                    let slot = &mut *w.state;
                    let st = slot.as_mut().unwrap();
                    if st.ms.is_none() {
                        st.ms = Some(Table::new());
                    }
                    Ok(st.ms.as_mut().unwrap() as *mut Table)
                }
            }
        }
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays
    /// out of the costs. Upstream: `observeCost`.
    pub fn observe_cost(
        &mut self,
        drafts: i64,
        ms: f64,
        initializing: bool,
        who: Option<Who>,
    ) -> Result<(), Error> {
        if drafts < 0 || (drafts == 0 && !self.plain_guard) || initializing {
            return Ok(());
        }
        // Safety: the table pointer is either the rule's own or the stream's own
        // depth state, both alive under the crate invariants.
        unsafe {
            let table = self.costs(who)?;
            let before = (*table).get(drafts);
            (*table).put(drafts, before.map_or(ms, |b| b + self.k.cost_rate * (ms - b)));
        }
        Ok(())
    }

    /// The head's time for `drafts` steps: a fixed block counts the most drafts.
    ///
    /// Upstream: `depth.zig:145  fn draftHeadMs`.
    fn draft_head_ms(&self, drafts: i64) -> f64 {
        let steps: f64 = if self.k.fixed_draft_block {
            if drafts > 0 { self.most_drafts as f64 } else { 0.0 }
        } else {
            drafts as f64
        };
        self.mtp_step_ms * steps
    }

    /// Measured round time when there is one, else the load-time forward cost plus
    /// head steps. Upstream: `roundCost`.
    pub fn round_cost(&mut self, drafts: i64, who: Option<Who>) -> Result<Option<f64>, Error> {
        // Safety: as `costs`.
        let table = self.costs(who)?;
        unsafe {
            if let Some(v) = (*table).get(drafts) {
                return Ok(Some(v));
            }
            let Some(forward) = (*self.family_costs).get(drafts + 1) else {
                return Ok(None);
            };
            let mut modeled = forward + self.draft_head_ms(drafts);
            if self.plain_guard {
                // Untimed: its model plus the least time a row of a timed round
                // took beyond its model.
                let mut least: Option<f64> = None;
                for (d, slot) in (*table).slots().iter().enumerate() {
                    let Some(ms) = *slot else { continue };
                    let Some(fc) = (*self.family_costs).get(d as i64 + 1) else {
                        continue;
                    };
                    let beyond = (ms - fc - self.draft_head_ms(d as i64)) / (d as f64 + 1.0);
                    least = Some(match least {
                        Some(l) => beyond.min(l),
                        None => beyond,
                    });
                }
                let floor = least.unwrap_or(0.0);
                modeled += (drafts as f64 + 1.0) * floor.max(0.0);
            }
            Ok(Some(modeled))
        }
    }

    /// The most expected tokens a ms, probing one depth farther every
    /// `depth_probe_every` rounds. Upstream: `depth`.
    pub fn depth(&mut self, who: Who) -> Result<i64, Error> {
        let most = (self.most_drafts as i64).min(who.draft_room - 1);
        if most <= 0 {
            return Ok(0);
        }
        if self.confidence_floor.is_some() && !who.sampled && !self.k.floor_rates {
            return Ok(most);
        }
        let chances = self.rates(who)?.to_vec();
        // Safety: family_costs is the config's table, alive as long as the engine.
        if unsafe { (*self.family_costs).is_empty() } {
            let want: i64 = if chances[0] < 0.8 {
                1
            } else if chances[0] < 0.9 {
                2
            } else if self.shared_cap != 0 {
                self.most_drafts as i64
            } else {
                3
            };
            return Ok(1.max(most.min(want)));
        }
        // Safety: the stream's depth state, under the crate invariants.
        let held = unsafe { (*who.state).as_ref().unwrap().last };
        let (mut best, _) = self.best_rows(who, &chances, most, held)?;
        // Safety: as above.
        unsafe {
            let st = (*who.state).as_mut().unwrap();
            st.rounds += 1;
            if best == 0 {
                st.last = None; // plain holds no depth: the next drafted depth is chosen fresh
                st.probe = None;
                return Ok(i64::from(self.probe_plain(st)));
            }
            st.plain = Some(0);
            st.wait = Some(self.k.depth_probe_every);
            st.last = Some(best);
            st.probe = None;
            if best < most && st.rounds % self.k.depth_probe_every == 0 {
                best += 1;
                st.probe = Some(best);
            }
        }
        Ok(best)
    }

    /// The rows with the most expected tokens a ms (0: plain); `hold` stays
    /// unless another beats it by `depth_margin`.
    ///
    /// Upstream: `depth.zig:207  fn bestRows`.
    fn best_rows(
        &mut self,
        who: Who,
        chances: &[f64],
        most: i64,
        hold: Option<i64>,
    ) -> Result<(i64, i64), Error> {
        let mut best: i64 = 1;
        let mut best_rate: f64 = -1.0;
        if self.plain_guard {
            if let Some(plain) = self.round_cost(0, Some(who))? {
                if plain != 0.0 {
                    // a draft must beat plain by plain_margin: estimates near
                    // the line are noise
                    best = 0;
                    best_rate = self.k.plain_margin / plain;
                }
            }
        }
        let mut drafted: i64 = 1;
        let mut drafted_rate: f64 = -1.0;
        let mut held_rate: f64 = -1.0;
        let mut expected: f64 = 1.0;
        let mut run: f64 = 1.0;
        let mut d: i64 = 1;
        while d <= most {
            let Some(cost) = self.round_cost(d, Some(who))? else {
                break;
            };
            let at = (d - 1) as usize;
            run *= if at < chances.len() {
                chances[at]
            } else {
                chances[chances.len() - 1]
            };
            expected += run;
            let rate = expected / cost;
            if hold == Some(d) {
                held_rate = rate;
            }
            if rate > best_rate {
                best = d;
                best_rate = rate;
            }
            if rate > drafted_rate {
                drafted = d;
                drafted_rate = rate;
            }
            d += 1;
        }
        // a noisy round must not flip a held depth: another wins it only by
        // depth_margin
        if let Some(h) = hold {
            if best != 0
                && h >= 1
                && h <= most
                && h != best
                && held_rate >= 0.0
                && best_rate < held_rate * self.k.depth_margin
            {
                best = h;
            }
        }
        Ok((best, drafted))
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait
    /// until drafting wins again. Upstream: `probePlain`.
    fn probe_plain(&self, st: &mut State) -> bool {
        st.plain = Some(st.plain.unwrap_or(0) + 1);
        let wait = st.wait.unwrap_or(self.k.depth_probe_every);
        if st.plain.unwrap() < wait {
            return false;
        }
        st.plain = Some(0);
        st.wait = Some((2 * wait).min(self.k.plain_wait_most));
        true
    }

    /// Drafts past a grant: none when it stopped short of the held drafts
    /// (the width did not bind), else `grant_slack`.
    ///
    /// Upstream: `depth.zig:253  fn slack`.
    fn slack(&self, who: Who) -> i64 {
        if who.grant_short {
            self.k.short_slack
        } else {
            self.k.grant_slack
        }
    }

    /// The last grant plus its slack (the deepest chain before any); after a
    /// grant of none, a probe of `draft_slack`.
    ///
    /// Upstream: `depth.zig:262  fn grantDepth`.
    fn grant_depth(&mut self, who: Who) -> Result<i64, Error> {
        let most = (self.most_drafts as i64).min((who.draft_room - 1).max(1));
        let Some(granted) = who.granted else {
            return Ok(most);
        };
        self.rates(who)?;
        // Safety: the stream's depth state, under the crate invariants.
        let st = unsafe { (*who.state).as_mut().unwrap() };
        if granted == 0 {
            return Ok(if !self.plain_guard || self.probe_plain(st) {
                most.min(self.k.draft_slack)
            } else {
                0
            });
        }
        st.plain = Some(0);
        st.wait = Some(self.k.depth_probe_every);
        Ok(most.min(i64::from(granted) + self.slack(who)))
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when
    /// forced, 1 with a copy ahead). Upstream: `headDepth`.
    pub fn head_depth(&mut self, who: &Who, budget: Option<i64>, probe: Probe) -> Result<i64, Error> {
        let d: i64 = if who.finished || who.draft_room <= 1 {
            0
        } else if let Some(b) = budget {
            b
        } else if self.granted_depth {
            self.grant_depth(*who)?
        } else if self.node_probabilities
            && !((who.sampled || self.k.floor_rates) && self.confidence_floor.is_some())
        {
            (self.most_drafts as i64).min((who.draft_room - 1).max(1))
        } else {
            self.depth(*who)?
        };
        if who.forced {
            return Ok(0);
        }
        if d != 0 {
            // Safety: the probe is the engine's own copy-ahead check, running
            // under the crate's single-thread invariants.
            unsafe {
                if (probe.copy)(probe.ptr, who as *const Who as *mut Who) {
                    return Ok(i64::from(!self.k.copy_first));
                }
            }
        }
        Ok(d)
    }

    /// Head drafts for the streams of a shared round, sized by allocation over
    /// their chain chances. Upstream: `budgets`.
    pub fn budgets(&mut self, whos: &[Who], probe: Probe, out: &mut [i64]) -> Result<(), Error> {
        if self.node_probabilities {
            for (w, o) in whos.iter().zip(out.iter_mut()) {
                let inner = self.head_depth(w, None, probe)?;
                let granted = w.granted.map(|g| g as i64).unwrap_or(self.most_drafts as i64);
                *o = self.head_depth(w, Some(inner.min(granted + self.k.draft_slack)), probe)?;
            }
            return Ok(());
        }
        let mut most = vec![0i64; whos.len()];
        let mut probs: Vec<Vec<f64>> = Vec::with_capacity(whos.len());
        for (i, w) in whos.iter().enumerate() {
            most[i] = (self.most_drafts as i64).min((w.draft_room - 1).max(1));
            let rates = self.rates(*w)?.to_vec();
            probs.push(allocate::chain_probabilities(&rates, most[i] as usize));
        }
        let ones = vec![1u32; whos.len()];
        let slices: Vec<&[f64]> = probs.iter().map(|p| p.as_slice()).collect();
        // Safety: shared_costs is the config's table, alive as long as the engine.
        let mut counts = unsafe {
            allocate::allocate(
                &ones,
                &slices,
                &*self.shared_costs,
                self.overhead_ms(whos.len(), whos.iter().any(|w| w.sampled)),
                whos.len().max(self.batch_rows as usize) as u64,
            )
        };
        if self.plain_guard {
            // No draft where none pays; a probe after a growing run of plain rounds
            // (upstream rewrites each zero count with the probe's answer).
            for (w, c) in whos.iter().zip(counts.iter_mut()) {
                // Safety: the stream's depth state, under the crate invariants.
                unsafe {
                    let st = (*w.state).as_mut().unwrap();
                    st.rounds += 1;
                    if *c != 0 {
                        st.plain = Some(0);
                        st.wait = Some(self.k.depth_probe_every);
                    } else {
                        *c = u32::from(self.probe_plain(st));
                    }
                }
            }
            for (((w, m), c), o) in whos
                .iter()
                .zip(most.iter())
                .zip(counts.iter())
                .zip(out.iter_mut())
            {
                *o = self.head_depth(w, Some((*m).min(*c as i64)), probe)?;
            }
            return Ok(());
        }
        for (((w, m), c), o) in whos
            .iter()
            .zip(most.iter())
            .zip(counts.iter())
            .zip(out.iter_mut())
        {
            *o = self.head_depth(w, Some((*m).min(1.max(*c as i64))), probe)?;
        }
        Ok(())
    }

    /// `sampled`: the round drew keyed samples, so it counts for sampled
    /// streams' overhead alone; `head_ms` its drafts.
    ///
    /// Upstream: `observeOverhead`.
    pub fn observe_overhead(
        &mut self,
        streams: u32,
        rows: u64,
        ms: f64,
        sampled: bool,
        head_ms: f64,
    ) -> Result<(), Error> {
        // Safety: shared_costs is the config's table.
        let forward = unsafe { (*self.shared_costs).get(rows as i64) };
        let Some(forward) = forward else {
            return Ok(());
        };
        if self.k.learn_rows {
            self.row_cost
                .observe(streams, rows, ms - forward - head_ms, sampled);
        }
        // rows the table underprices are no fixed cost: called fixed, they
        // would make the next draft look cheaper
        let row_ms = self.row_cost.extra_ms(streams as usize, sampled);
        // no fit yet: a wide round's excess may be its rows, and adding it to
        // the overhead draws the next round wider
        if self.k.learn_rows && streams > 1 && row_ms == 0.0 && rows > u64::from(streams) {
            return Ok(());
        }
        // Safety: shared_costs is the config's table.
        let paid = crate::allocate::row_term(
            unsafe { &*self.shared_costs },
            true,
            crate::allocate::HeadCost {
                row_ms,
                ..Default::default()
            },
            rows,
            u64::from(streams),
        );
        let extra = if ms - forward - paid > 0.0 {
            ms - forward - paid
        } else {
            0.0
        };
        let fixed = if extra - head_ms > 0.0 { extra - head_ms } else { 0.0 };
        Rule::add_overhead(&mut self.overhead, streams, fixed, extra - fixed);
        if !sampled {
            Rule::add_overhead(&mut self.greedy_overhead, streams, fixed, extra - fixed);
        }
        Ok(())
    }
}

impl Rule {
    /// The overhead record nearest `streams` in `sampled`'s list.
    ///
    /// Upstream: `depth.zig:501  fn nearest`.
    fn nearest(&self, streams: usize, sampled: bool) -> Option<Overhead> {
        let list = if sampled {
            &self.overhead
        } else {
            &self.greedy_overhead
        };
        let mut best = *list.first()?;
        for o in &list[1..] {
            if distance(o.streams, streams) < distance(best.streams, streams) {
                best = *o;
            }
        }
        Some(best)
    }

    /// `overheadMs` without the head steps the measured rounds drafted.
    ///
    /// Upstream: `depth.zig:496  pub fn fixedMs`.
    pub fn fixed_ms(&self, streams: usize, sampled: bool) -> f64 {
        match self.nearest(streams, sampled) {
            Some(o) => o.ms,
            None => 8.0,
        }
    }

    /// A shared round's overhead by streams: the fixed part and its head
    /// steps.
    ///
    /// Upstream: `depth.zig:490  pub fn overheadMs`.
    pub fn overhead_ms(&self, streams: usize, sampled: bool) -> f64 {
        match self.nearest(streams, sampled) {
            Some(o) => o.ms + o.head,
            None => 8.0,
        }
    }

    /// The head step's ms: the shared step when set, else the MTP step.
    ///
    /// Upstream: `depth.zig:511  pub fn sharedStepMs`.
    pub fn shared_step_ms(&self) -> f64 {
        self.k.shared_step_ms.unwrap_or(self.mtp_step_ms)
    }

    /// The modeled time of the head steps for the depths a round drafted.
    ///
    /// Upstream: `depth.zig:517  pub fn headMs`.
    pub fn head_ms(&self, depths: &[i64]) -> f64 {
        self.head_cost(depths, self.batched_heads)
    }

    /// `headMs` when a batched head prices as one step.
    ///
    /// Upstream: `depth.zig:521  pub fn pricedHeadMs`.
    pub fn priced_head_ms(&self, depths: &[i64]) -> f64 {
        self.head_cost(
            depths,
            self.batched_heads && crate::allocate::priced_batched(),
        )
    }

    /// The head steps' time: their sum, or the deepest when batched.
    ///
    /// Upstream: `depth.zig:525  fn headCost`.
    fn head_cost(&self, depths: &[i64], batched: bool) -> f64 {
        let mut steps: i64 = 0;
        for d in depths {
            steps = if batched { steps.max(*d) } else { steps + *d };
        }
        self.shared_step_ms() * steps as f64
    }

    /// Blend a round into a list at a fifth.
    ///
    /// Upstream: `depth.zig:546  fn addOverhead`.
    fn add_overhead(list: &mut Vec<Overhead>, streams: u32, fixed: f64, head: f64) {
        for o in list.iter_mut() {
            if o.streams == streams {
                o.ms += 0.2 * (fixed - o.ms);
                o.head += 0.2 * (head - o.head);
                return;
            }
        }
        list.push(Overhead {
            streams,
            ms: fixed,
            head,
        });
    }
}

fn distance(a: u32, b: usize) -> usize {
    (a as usize).abs_diff(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors depth.zig:259: depth picks the most tokens a ms and probes deeper.
    #[test]
    fn depth_picks_the_most_tokens_a_ms() {
        let mut fc = Table::new();
        for w in 1..5 {
            fc.put(w, 5.0 + w as f64);
        }
        let shared = Table::new();
        let mut rule = Rule::new(
            Constants::default(),
            &[0.9, 0.9, 0.9],
            3,
            &fc,
            &shared,
            0.5,
            false,
            false,
            8,
        );
        let mut st: Option<State> = None;
        let who = Who {
            state: &mut st,
            sampled: false,
            draft_room: 100,
            finished: false,
            forced: false,
            granted: None,
            grant_short: false,
            stream: None,
        };
        assert_eq!(rule.depth(who).unwrap(), 3);
    }
}
