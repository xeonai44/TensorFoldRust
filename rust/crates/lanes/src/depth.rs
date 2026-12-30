//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth
//! and FamilyRounds._head_depth).
//!
//! Port of `zig/src/core/lanes/depth.zig`.

use crate::allocate::{self, HeadCost};
use crate::stream::Stream;

pub use crate::depth_constants::Constants;
use crate::hold_price;
use crate::row_cost::RowCost;
use crate::shared_price::Prices;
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
    /// The context band a lone stream started its copy prices in.
    pub copy_band: Option<usize>,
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
            copy_band: None,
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
    /// What the last grant measured it can gain.
    pub gain: Option<f64>,
    /// The grant stopped short of the held drafts: the width did not bind.
    pub grant_short: bool,
    /// A lone round priced from the stream's own times (lone_costs),
    /// whatever plain_guard says (depth.zig:44 lone).
    pub lone: bool,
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
    /// This many streams make drafts lose: none asked, no head pass.
    pub plain_streams: u32,
    /// A head step's extra ms past the shared one.
    pub draft_step_ms: f64,
    /// Shared rounds seen, for the probe's rotation.
    pub shared_rounds: u64,
    pub node_probabilities: bool,
    pub batch_rows: u32,
    /// A round's wall time by drafts, shared by every stream.
    pub round_ms: Table,
    /// round_ms from greedy rounds alone: what greedy streams price by.
    pub greedy_ms: Table,
    /// A shared round's ms past its forward, by streams (insertion order).
    pub overhead: Vec<Overhead>,
    /// The same for rounds without a sampled stream.
    pub greedy_overhead: Vec<Overhead>,
    /// What rows cost past the table on this machine, learned from rounds.
    pub row_cost: RowCost,
    /// The exact-count shared prices.
    pub shared_price: Prices,
    /// The hold pass's stream order, reused a round.
    pub hold_order: Vec<usize>,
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
            plain_streams: 0,
            draft_step_ms: 0.0,
            shared_rounds: 0,
            node_probabilities,
            batch_rows,
            // Room for the first depths' slots: a greedy round feeds both
            // tables without growing either inside the measured round.
            round_ms: Table::with_capacity(32),
            greedy_ms: Table::with_capacity(32),
            overhead: Vec::new(),
            greedy_overhead: Vec::new(),
            row_cost: RowCost::default(),
            shared_price: Prices::new(),
            hold_order: Vec::new(),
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
        let Some(w) = who else {
            return Ok(&self.round_ms as *const Table as *mut Table);
        };
        if !self.plain_guard && !w.lone {
            // keyed draws add host work a greedy round does not have: sampled
            // rounds price from round_ms, greedy rounds from greedy_ms alone
            // (depth.zig:120)
            return Ok(if w.sampled {
                &self.round_ms as *const Table as *mut Table
            } else {
                &self.greedy_ms as *const Table as *mut Table
            });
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
            // a greedy round counts for every stream too (depth.zig:139)
            if std::ptr::eq(table as *const Table, &self.greedy_ms as *const Table) {
                let before = self.round_ms.get(drafts);
                self.round_ms
                    .put(drafts, before.map_or(ms, |b| b + self.k.cost_rate * (ms - b)));
            }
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

    /// Rows a copied continuation should verify, priced against the stream's
    /// own timed rounds. Upstream: `copyRows`.
    ///
    /// # Errors
    /// The copy rule's own refusals.
    pub fn copy_rows(
        &mut self,
        who: Who,
        chances: &[f64],
        most: i64,
        take: bool,
    ) -> Result<i64, Error> {
        crate::copy_rule::rows(self, who, chances, most, take)
    }

    /// Head drafts for the streams of a shared round, sized by allocation over
    /// their chain chances. Upstream: `budgets`.
    pub fn budgets(
        &mut self,
        whos: &[Who],
        probe: Probe,
        sampled: bool,
        out: &mut [i64],
    ) -> Result<(), Error> {
        self.budgets_for(whos, probe, sampled, out, whos.len())
    }

    /// [`Rule::budgets`] over `total_streams` (the batch's whole width).
    ///
    /// Upstream: `depth.zig:425  pub fn budgetsFor`.
    ///
    /// # Errors
    /// The depth rule's own refusals.
    pub fn budgets_for(
        &mut self,
        whos: &[Who],
        probe: Probe,
        sampled: bool,
        out: &mut [i64],
        total_streams: usize,
    ) -> Result<(), Error> {
        let paired = self.shared_price(total_streams, sampled);
        let streams = if paired.is_some() {
            total_streams
        } else {
            whos.len()
        };
        // drafts lose here: none asked, no head pass
        if self.plain_streams > 0 && whos.len() >= self.plain_streams as usize {
            out.fill(0);
            return Ok(());
        }
        let top: i64 = if self.shared_cap != 0 {
            (self.most_drafts as i64).min(i64::from(self.shared_cap))
        } else {
            self.most_drafts as i64
        };
        if self.confidence_floor.is_some() {
            for (w, o) in whos.iter().zip(out.iter_mut()) {
                *o = self.head_depth(w, None, probe)?.min(top);
            }
            return Ok(());
        }
        if self.node_probabilities {
            for (w, o) in whos.iter().zip(out.iter_mut()) {
                let inner = self.head_depth(w, None, probe)?.min(top);
                *o = if self.granted_depth {
                    inner
                } else {
                    let granted = w.granted.map(i64::from).unwrap_or(self.most_drafts as i64);
                    self.head_depth(
                        w,
                        Some(inner.min(granted + self.k.draft_slack)),
                        probe,
                    )?
                };
            }
            if self.granted_depth {
                Rule::cap_pass(out, self.batch_rows);
            }
            if self.granted_depth && !self.k.hold_costs.is_empty() {
                self.pay_holds_for(whos, sampled, out, total_streams)?;
            }
            return Ok(());
        }
        let mut most: Vec<i64> = vec![0; whos.len()];
        let mut probs: Vec<&[f64]> = vec![&[]; streams];
        let mut made: Vec<Vec<f64>> = Vec::with_capacity(whos.len());
        for (w, m) in whos.iter().zip(most.iter_mut()) {
            *m = top.min((w.draft_room - 1).max(1));
            let rates = self.rates(*w)?.to_vec();
            made.push(allocate::chain_probabilities(&rates, *m as usize));
        }
        for (i, p) in made.iter().enumerate() {
            probs[i] = p;
        }
        let ones = vec![1u32; streams];
        let head = HeadCost {
            step_ms: self.shared_step_ms(),
            batched: self.batched_heads,
            row_ms: self.row_cost.extra_ms(whos.len(), sampled),
            least_rows: self.row_cost.least_rows(whos.len(), sampled),
            ..HeadCost::default()
        };
        // Safety: shared_costs is the config's table, alive as long as the engine.
        let mut all_counts = match paired {
            Some(p) => allocate::allocate_drafts(
                &ones,
                &probs,
                unsafe { &*self.shared_costs },
                if self.k.fixed_draft_block { p.plain } else { p.fixed },
                self.row_cost.cap_rows(
                    streams,
                    sampled,
                    streams.max(self.batch_rows as usize) as u64,
                ),
                HeadCost {
                    plain_ms: Some(p.plain),
                    block_ms: if self.k.fixed_draft_block {
                        p.fixed + p.head - p.plain
                    } else {
                        0.0
                    },
                    step_ms: if self.k.fixed_draft_block {
                        0.0
                    } else {
                        self.shared_step_ms()
                    },
                    extra_step_ms: if self.k.fixed_draft_block {
                        0.0
                    } else {
                        self.draft_step_ms
                    },
                    batched: self.batched_heads && allocate::priced_batched(),
                    row_ms: p.row,
                    least_rows: self.row_cost.least_rows(streams, sampled),
                    ..HeadCost::default()
                },
            ),
            None if self.draft_step_ms != 0.0 => allocate::allocate_drafts(
                &ones,
                &probs,
                unsafe { &*self.shared_costs },
                self.overhead_ms(whos.len(), sampled),
                self.row_cost.cap_rows(
                    whos.len(),
                    sampled,
                    whos.len().max(self.batch_rows as usize) as u64,
                ),
                HeadCost {
                    step_ms: self.draft_step_ms,
                    batched: self.batched_heads && allocate::priced_batched(),
                    free_first: true,
                    row_ms: self.row_cost.extra_ms(whos.len(), sampled),
                    least_rows: head.least_rows,
                    ..HeadCost::default()
                },
            ),
            None => allocate::allocate_drafts(
                &ones,
                &probs,
                unsafe { &*self.shared_costs },
                self.fixed_ms(whos.len(), sampled),
                self.row_cost.cap_rows(
                    whos.len(),
                    sampled,
                    whos.len().max(self.batch_rows as usize) as u64,
                ),
                head,
            ),
        };
        let counts = &mut all_counts[..whos.len()];
        if streams == whos.len() {
            self.probe_shared(whos, &most, counts);
        }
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

    /// One extra offered row, rotating streams; the normal window allocator
    /// still prices and trims it.
    ///
    /// Upstream: `depth.zig:402  fn probeShared`.
    fn probe_shared(&mut self, whos: &[Who], most: &[i64], counts: &mut [u32]) {
        self.shared_rounds = self.shared_rounds.wrapping_add(1);
        let every = self.k.depth_probe_every;
        if whos.is_empty() || every == 0 || self.shared_rounds % every != 0 {
            return;
        }
        let mut rows: u64 = whos.len() as u64;
        for c in counts.iter() {
            rows += u64::from(*c);
        }
        if rows >= whos.len().max(self.batch_rows as usize) as u64 {
            return;
        }
        let first: usize =
            ((self.shared_rounds / every).wrapping_sub(1) % whos.len() as u64) as usize;
        for offset in 0..whos.len() {
            let i = (first + offset) % whos.len();
            if whos[i].finished
                || whos[i].forced
                || counts[i] == 0
                || i64::from(counts[i]) >= most[i]
            {
                continue;
            }
            counts[i] += 1;
            return;
        }
    }

    /// A shared round's price and overhead observed
    /// (depth.zig:474 observeShared).
    ///
    /// # Errors
    /// The overhead record's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_shared(
        &mut self,
        streams: u32,
        rows: u64,
        ms: f64,
        sampled: bool,
        head_ms: f64,
        plain: bool,
        calibration: bool,
    ) -> Result<(), Error> {
        self.observe_shared_price(streams, rows, ms, sampled, head_ms, plain, calibration);
        self.observe_overhead(streams, rows, ms, sampled, head_ms)
    }

    /// The shared price's independent residual, using the same batching
    /// policy as next-draft allocation (depth.zig:480 observeSharedPrice).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_shared_price(
        &mut self,
        streams: u32,
        rows: u64,
        ms: f64,
        sampled: bool,
        head_ms: f64,
        plain: bool,
        calibration: bool,
    ) {
        if streams > 1 && self.plain_guard && self.confidence_floor.is_none() {
            // Safety: shared_costs is the config's table.
            let forward = unsafe { (*self.shared_costs).get(rows as i64) };
            if let Some(forward) = forward {
                self.shared_price
                    .observe_table(streams as usize, sampled, ms - head_ms, forward);
            }
            let residual = match forward {
                Some(forward) => ms - forward - head_ms,
                None => f64::NAN,
            };
            self.shared_price.observe_head(
                streams as usize,
                rows,
                residual,
                head_ms,
                sampled,
                plain,
                calibration,
            );
        }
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

    /// A shared hold pads every block to its deepest: depths cut so the
    /// drafting streams' blocks fit `rows` (one pass).
    ///
    /// Upstream: `depth.zig:287  pub fn capPass`.
    pub fn cap_pass(out: &mut [i64], rows: u32) {
        let mut n: i64 = 0;
        for d in out.iter() {
            n += i64::from(*d > 0);
        }
        if n == 0 {
            return;
        }
        let most = (i64::from(rows) / n).max(1);
        for d in out.iter_mut() {
            *d = (*d).min(most);
        }
    }

    /// A plain measurement changes only the zero-draft option, never the
    /// existing drafted curve.
    ///
    /// Upstream: `depth.zig:448  pub fn sharedPrice`.
    pub fn shared_price(&self, streams: usize, sampled: bool) -> Option<crate::shared_price::Price> {
        if streams < 2 || !self.plain_guard || self.confidence_floor.is_some() {
            return None;
        }
        let head = match self.nearest(streams, sampled) {
            Some(o) => o.head,
            None => 0.0,
        };
        let row = self.row_cost.extra_ms(streams, sampled);
        let mut price = if self.k.fixed_draft_block {
            self.shared_price.block_price(
                streams,
                sampled,
                self.fixed_ms(streams, sampled),
                head,
                row,
            )
        } else {
            self.shared_price.price(streams, sampled, row)
        }?;
        if self.k.learn_rows {
            price.fixed = price.plain;
            price.row = row;
        }
        if !self.k.fixed_draft_block {
            price.head = head;
        }
        Some(price)
    }

    /// Held drafts have already run; every verify option retains the round's
    /// same head fixed cost.
    ///
    /// Upstream: `depth.zig:466  pub fn verifyPrice`.
    pub fn verify_price(&self, streams: usize, sampled: bool) -> Option<crate::shared_price::Price> {
        let mut price = self.shared_price(streams, sampled)?;
        let head = price.head;
        price.plain += head;
        price.fixed += head;
        Some(price)
    }

    /// Granted holds kept, most expected drafts a row first, while they raise
    /// the next round's expected tokens a ms.
    ///
    /// Upstream: `depth.zig:321  pub fn payHolds`.
    ///
    /// # Errors
    /// [`Error::BadHoldStreamCount`] when more streams than a batch are priced.
    pub fn pay_holds(&mut self, whos: &[Who], sampled: bool, out: &mut [i64]) -> Result<(), Error> {
        self.pay_holds_for(whos, sampled, out, whos.len())
    }

    /// [`Rule::pay_holds`] over `total_streams` (the batch's whole width).
    ///
    /// Upstream: `depth.zig:326  pub fn payHoldsFor`.
    ///
    /// # Errors
    /// [`Error::BadHoldStreamCount`] when more streams than a batch are priced.
    pub fn pay_holds_for(
        &mut self,
        whos: &[Who],
        sampled: bool,
        out: &mut [i64],
        total_streams: usize,
    ) -> Result<(), Error> {
        if whos.len() > self.batch_rows as usize {
            return Err(Error::BadHoldStreamCount);
        }
        if self.hold_order.is_empty() {
            self.hold_order = vec![0; self.batch_rows as usize];
        }
        let mut m: usize = 0;
        // a probe after a grant of none keeps its hold: it measures the stream again
        let mut probes: usize = 0;
        let mut deepest: i64 = 0;
        for (i, (w, d)) in whos.iter().zip(out.iter()).enumerate() {
            if *d <= 0 {
                continue;
            }
            if w.granted == Some(0) {
                probes += 1;
                deepest = deepest.max(*d);
            } else {
                self.hold_order[m] = i;
                m += 1;
            }
        }
        if m == 0 {
            return Ok(());
        }
        // most expected drafts a row first, ties to the lower stream
        let mut keyed: Vec<(f64, f64, usize)> = Vec::with_capacity(m);
        let indices: Vec<usize> = self.hold_order[..m].to_vec();
        for &i in &indices {
            keyed.push((self.gain_of(whos[i])?, Rule::rows_of(whos[i]), i));
        }
        keyed.sort_by(|a, b| {
            let x = a.0 * b.1; // a gain times b rows
            let y = b.0 * a.1;
            y.partial_cmp(&x)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.2.cmp(&b.2))
        });
        let order: Vec<usize> = keyed.iter().map(|x| x.2).collect();
        let paired = self.shared_price(total_streams, sampled);
        let streams = if paired.is_some() {
            total_streams
        } else {
            whos.len()
        };
        let fixed = match paired {
            Some(p) => p.fixed,
            None => self.fixed_ms(streams, sampled),
        };
        let mut rows: f64 = streams as f64;
        let mut tokens = rows;
        // Safety: shared_costs is the config's table.
        let Some(plain) = (unsafe { (*self.shared_costs).get(streams as i64) }) else {
            return Ok(());
        };
        let probe_ms = if probes > 0 {
            hold_price::hold_ms(self.k.hold_costs, probes, deepest) + self.k.absorb_ms
        } else {
            0.0
        };
        let mut best = tokens / (plain + paired.map_or(fixed, |p| p.plain) + probe_ms);
        let mut keep: usize = 0;
        for (k, &i) in order.iter().enumerate() {
            rows += Rule::rows_of(whos[i]);
            tokens += self.gain_of(whos[i])?;
            deepest = deepest.max(out[i]);
            // Safety: shared_costs is the config's table.
            let Some(verify) = (unsafe { (*self.shared_costs).get(rows.ceil() as i64) }) else {
                break;
            };
            let extra = paired.map_or(self.row_cost.extra_ms(streams, sampled), |p| p.row)
                * (rows - streams as f64);
            let now = tokens
                / (verify
                    + (if extra < 0.0 {
                        extra.max(plain - verify)
                    } else {
                        extra
                    })
                    + fixed
                    + hold_price::hold_ms(self.k.hold_costs, k + 1 + probes, deepest)
                    + self.k.absorb_ms);
            if now > best {
                best = now;
                keep = k + 1;
            }
        }
        for &i in &order[keep..] {
            out[i] = 0;
        }
        Ok(())
    }

    /// The drafts a granted stream's next round is expected to keep: its last
    /// grant's, or its first draft's rate.
    ///
    /// Upstream: `depth.zig:355  fn gainOf`.
    fn gain_of(&mut self, w: Who) -> Result<f64, Error> {
        if let Some(g) = w.gain {
            if w.granted.is_some() {
                return Ok(g);
            }
        }
        Ok(self.rates(w)?[0])
    }

    /// The rows a stream's hold covers.
    ///
    /// Upstream: `depth.zig:360  fn rowsOf`.
    fn rows_of(w: Who) -> f64 {
        w.granted.unwrap_or(1).max(1) as f64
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
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        };
        assert_eq!(rule.depth(who).unwrap(), 3);
    }
}
