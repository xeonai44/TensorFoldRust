//! Price a lone window from its own complete rounds, retaining startup tile
//! steps between measured widths.
//!
//! Port of `zig/src/core/lanes/lone_costs.zig` (307 lines) and its tests
//! (`lone_costs_test.zig`, 515 lines). The allocator argument of upstream is
//! ordinary owned `Vec`/`Table` storage; the engine's allocator is the bump
//! arena and the calibration tables own their slots.

use crate::allocate::{self, HeadCost};
use crate::depth::Who;
use crate::engine::Engine;
use crate::stream::Stream;
use crate::table::Table;
use crate::windows::{Kind, Plan};

fn usable(ms: Option<f64>) -> bool {
    matches!(ms, Some(x) if x > 0.0 && x.is_finite())
}

/// The stream's own round times, or an empty table when it has none.
fn observed<'a>(s: &'a Stream<'_>, empty: &'a Table) -> &'a Table {
    s.depth
        .as_ref()
        .and_then(|state| state.ms.as_ref())
        .unwrap_or(empty)
}

/// Whether a lone round is priced from its own times (lone_costs.zig:14
/// enabled).
pub fn enabled(e: &Engine<'_>, p: &Plan<'_>) -> bool {
    e.alone
        && e.cfg.lone_cost_tile > 0
        && e.cfg.timed
        && e.cfg.plain_guard
        && e.cfg.draft_confidence.is_none()
        && p.kind == Kind::Head
        && p.lanes.is_none()
}

/// The rule's view of a stream, marked as a lone round priced from its own
/// times or not (lone_costs.zig:19 marked).
pub fn marked(who: Who, lone: bool) -> Who {
    let mut w = who;
    w.lone = lone;
    w
}

/// Widths sampled before a line over rows is fitted: with fewer, a width keeps
/// its own sample or its nearest one.
const FIT_LEAST: usize = 3;

/// A line over rows through the samples beyond the startup model: one noisy
/// timing moves no width's price alone (lone_costs.zig:28 fitted).
fn fitted(startup: &Table, samples: &Table, rows: usize) -> Option<f64> {
    let mut n: f64 = 0.0;
    let mut sx: f64 = 0.0;
    let mut sy: f64 = 0.0;
    let mut sxx: f64 = 0.0;
    let mut sxy: f64 = 0.0;
    for (idx, ms) in samples.slots().iter().enumerate() {
        let width = idx + 1;
        if !usable(*ms) {
            continue;
        }
        let Some(model) = startup.get(width as i64) else {
            continue;
        };
        if !usable(Some(model)) {
            continue;
        }
        let x = width as f64;
        let y = ms.expect("usable") - model;
        n += 1.0;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let spread = sxx - sx * sx / n;
    if (n as usize) < FIT_LEAST || spread <= 0.0 {
        return None;
    }
    let slope = (sxy - sx * sy / n) / spread;
    let base = startup.get(rows as i64)?;
    let price = base + (sy - slope * sx) / n + slope * rows as f64;
    if usable(Some(price)) {
        Some(price)
    } else {
        None
    }
}

/// Measured full-round time at this width; otherwise the nearest sample plus
/// the startup forward-time difference (lone_costs.zig:53 estimate).
pub fn estimate(startup: &Table, samples: &Table, rows: usize, overhead: f64) -> Option<f64> {
    if rows > 0 && usable(samples.get(rows as i64 - 1)) {
        return samples.get(rows as i64 - 1);
    }
    let base = startup.get(rows as i64)?;
    let mut nearest: Option<usize> = None;
    let mut distance: usize = usize::MAX;
    for (idx, ms) in samples.slots().iter().enumerate() {
        let width = idx + 1;
        if !usable(*ms) || !usable(startup.get(width as i64)) {
            continue;
        }
        let delta = width.abs_diff(rows);
        if delta < distance {
            nearest = Some(width);
            distance = delta;
        }
    }
    if let Some(width) = nearest {
        let price = samples.get(width as i64 - 1).expect("nearest sample") + base
            - startup.get(width as i64).expect("nearest startup");
        if usable(Some(price)) {
            return Some(price);
        }
    }
    Some(base + overhead)
}

/// `estimate`, or with `line` (a lone XPU tree; the engine keeps each width's
/// own timing) the fitted time when sampled (lone_costs.zig:77 priceOf).
pub fn price_of(
    startup: &Table,
    samples: &Table,
    rows: usize,
    overhead: f64,
    line: bool,
) -> Option<f64> {
    if line {
        if let Some(ms) = fitted(startup, samples, rows) {
            return Some(ms);
        }
    }
    estimate(startup, samples, rows, overhead)
}

/// Complete-round prices in the caller's allocator (an arena or a fixed
/// buffer, never freed), with no added overhead (lone_costs.zig:83 prices).
pub fn prices(e: &Engine<'_>, p: &Plan<'_>, line: bool) -> Table {
    let empty = Table::new();
    let mut out = Table::new();
    // Safety: the plan's stream pointer under the crate invariants.
    let s = unsafe { &*p.stream };
    let overhead = e.rule.overhead_ms(1, s.sampling.is_some());
    let samples = observed(s, &empty);
    for rows in 1..p.count() + 2 {
        if let Some(ms) = price_of(&e.cfg.shared_costs, samples, rows, overhead, line) {
            out.put(rows as i64, ms);
        }
    }
    out
}

/// What a sampled width's retry must be able to beat: the priced pick's
/// expected tokens a ms, by the round's chances (lone_costs.zig:97 Bar).
pub struct Bar<'a> {
    pub chances: &'a [f64],
    pub rate: f64,
}

/// A sampled width no retry can make win: its tokens over the fastest time it
/// or a narrower width has taken (lone_costs.zig:100 hopeless).
fn hopeless(samples: &Table, rows: u32, bar: &Bar<'_>) -> bool {
    let mut floor: Option<f64> = None;
    for i in 0..rows {
        if let Some(ms) = samples.get(i as i64) {
            if usable(Some(ms)) {
                floor = Some(match floor {
                    Some(f) => f.min(ms),
                    None => ms,
                });
            }
        }
    }
    let mut expected: f64 = 1.0;
    let upto = (rows as usize).saturating_sub(1).min(bar.chances.len());
    for &c in &bar.chances[..upto] {
        expected += c;
    }
    match floor {
        Some(f) => expected / f < bar.rate,
        None => false,
    }
}

/// Keep overdue calibration through short offers; space later probes from the
/// completed trial (lone_costs.zig:114 probe).
pub fn probe(e: &Engine<'_>, p: &Plan<'_>, bar: Option<&Bar<'_>>) -> Option<u32> {
    let empty = Table::new();
    // Safety: the plan's stream pointer under the crate invariants.
    let s = unsafe { &*p.stream };
    if s.rounds < s.cost_probe_after {
        return None;
    }
    let samples = observed(s, &empty);
    let most: u32 = (p.count() + 1).min(e.cfg.batch_rows as usize) as u32;
    let mut retry: Option<u32> = None;
    let mut earliest: u64 = u64::MAX;
    // without plain_guard, when the plan offers a draft, no round is drafted
    // with nothing
    let mut rows: u32 = if e.cfg.plain_guard { 1 } else { 2 }.min(most);
    loop {
        if (rows as usize) < s.cost_probes.len() {
            let cd = s.cost_probes[rows as usize];
            if s.rounds >= cd.after {
                if !usable(samples.get(rows as i64 - 1)) {
                    return Some(rows - 1);
                }
                let worth = bar.is_none_or(|b| !hopeless(samples, rows, b));
                if cd.retry && worth && (retry.is_none() || cd.after < earliest) {
                    retry = Some(rows - 1);
                    earliest = cd.after;
                }
            }
        }
        if rows == most {
            return retry;
        }
        let next = if rows == 1 {
            2.max(e.cfg.lone_cost_tile)
        } else {
            rows.saturating_add(e.cfg.lone_cost_tile)
        };
        let next = most.min(next);
        if next == rows {
            return retry;
        }
        rows = next;
    }
}

/// Kept calibration's retry deadline for one width (lone_costs.zig:138
/// Cooldown).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cooldown {
    pub after: u64,
    pub spacing: u64,
    pub retry: bool,
}

impl Default for Cooldown {
    fn default() -> Cooldown {
        Cooldown {
            after: 8,
            spacing: 8,
            retry: false,
        }
    }
}

/// Kept calibrations a context band: a long prompt's round times would hold a
/// short stream off its wide windows.
pub const BANDS: usize = 6;

/// A context's band: under 8,192 tokens, then one a doubling, the last from
/// 131,072 on (lone_costs.zig:147 band).
pub fn band(len: usize) -> usize {
    if len < 8192 {
        0
    } else {
        (BANDS - 1).min(1 + (len / 8192).ilog2() as usize)
    }
}

/// The furthest a kept deadline or spacing reaches into the next stream:
/// carried doublings would end every re-check.
pub const CARRY_MOST: u64 = 256;

/// The kept calibration a stream starts from and leaves: its sampling mode's,
/// at its prompt's band, whatever its reply (lone_costs.zig:153 slot).
pub fn slot<'a>(kept: &'a mut [[Option<Kept>; BANDS]; 2], s: &Stream<'_>) -> &'a mut Option<Kept> {
    &mut kept[usize::from(s.sampling.is_some())][band(s.prompt_len)]
}

/// A finished lone stream's calibration, so the next stream starts priced
/// instead of probing every width again (lone_costs.zig:158 Kept).
#[derive(Clone, Debug)]
pub struct Kept {
    pub ms: Table,
    /// A lone stream's copy rounds' times (keepCopies).
    pub copy_ms: Table,
    /// And its copies' landing history, by source (Stream.copied_landed).
    pub copied_landed: [f64; 2],
    pub copied_broke: [f64; 2],
    pub probes: [Cooldown; 129],
    pub after: u64,
    pub spacing: u64,
    /// The stream's rounds when kept: its deadlines rebase from here.
    pub rounds: u64,
}

impl Default for Kept {
    fn default() -> Kept {
        Kept {
            ms: Table::new(),
            copy_ms: Table::new(),
            copied_landed: [-1.0, -1.0],
            copied_broke: [0.0, 0.0],
            probes: [Cooldown::default(); 129],
            after: 8,
            spacing: 8,
            rounds: 0,
        }
    }
}

/// Keep a stream's prices and deadlines when every round it ran was its own
/// (shared rounds price others' rows) (lone_costs.zig:175 keep).
pub fn keep(kept: &mut Option<Kept>, s: &Stream<'_>) {
    if s.shared_round {
        return;
    }
    let empty = Table::new();
    let ms = observed(s, &empty);
    if ms.is_empty() {
        return;
    }
    let slots = ms.slots().to_vec();
    *kept = Some(Kept {
        ms: Table::from_slots(slots),
        probes: s.cost_probes,
        after: s.cost_probe_after,
        spacing: s.cost_probe_spacing,
        rounds: s.rounds,
        ..Kept::default()
    });
}

/// Start a stream's own prices from the newest kept calibration, the
/// deadlines counted from its first round (lone_costs.zig:184 seed).
pub fn seed(kept: Option<&Kept>, s: &mut Stream<'_>) {
    let Some(k) = kept else {
        return;
    };
    let Some(state) = s.depth.as_mut() else {
        return;
    };
    if let Some(own) = state.ms.as_ref() {
        if !own.is_empty() {
            return;
        }
    }
    state.ms = Some(Table::from_slots(k.ms.slots().to_vec()));
    for (cd, old) in s.cost_probes.iter_mut().zip(k.probes.iter()) {
        cd.after = s
            .rounds
            .saturating_add(CARRY_MOST.min(old.after.saturating_sub(k.rounds)));
        cd.spacing = CARRY_MOST.min(old.spacing);
        cd.retry = old.retry;
    }
    let after = s
        .rounds
        .saturating_add(CARRY_MOST.min(k.after.saturating_sub(k.rounds)));
    s.cost_probe_after = after;
    s.cost_probe_spacing = CARRY_MOST.min(k.spacing);
}

/// A lone stream's copy prices (lanes/lone_copy.zig), kept as keep keeps a
/// head's; `own_plain`: its plain times too (lone_costs.zig:198 keepCopies).
pub fn keep_copies(kept: &mut Option<Kept>, s: &Stream<'_>, own_plain: bool) {
    if s.shared_round {
        return;
    }
    let Some(state) = s.depth.as_ref() else {
        return;
    };
    let Some(copies) = state.copy_ms.as_ref() else {
        return;
    };
    if copies.is_empty() {
        return;
    }
    let copy_ms = Table::from_slots(copies.slots().to_vec());
    let empty = Table::new();
    let ms = if own_plain {
        Table::from_slots(observed(s, &empty).slots().to_vec())
    } else {
        Table::new()
    };
    *kept = Some(Kept {
        ms,
        copy_ms,
        copied_landed: s.copied_landed,
        copied_broke: s.copied_broke,
        rounds: s.rounds,
        ..Kept::default()
    });
}

fn fill(own: &mut Option<Table>, from: &Table) {
    if from.is_empty() {
        return;
    }
    if let Some(t) = own {
        if !t.is_empty() {
            return;
        }
    }
    *own = Some(from.clone());
}

/// Start a stream's copy prices from the newest kept ones, each table only
/// while the stream has timed none of its own (lone_costs.zig:213 seedCopies).
pub fn seed_copies(kept: Option<&Kept>, s: &mut Stream<'_>) {
    let Some(k) = kept else {
        return;
    };
    let Some(state) = s.depth.as_mut() else {
        return;
    };
    fill(&mut state.copy_ms, &k.copy_ms);
    fill(&mut state.ms, &k.ms);
    // the landing rate a copy's rows are priced by, a source's only while the
    // stream has seen none of its own copies
    for i in 0..2 {
        if s.copied_landed[i] >= 0.0 || k.copied_landed[i] < 0.0 {
            continue;
        }
        s.copied_landed[i] = k.copied_landed[i];
        s.copied_broke[i] = k.copied_broke[i];
    }
}

/// A lone round's drafts, for the engine and a backend alike, after
/// `prepare`: price each width, pick or trial one (lone_costs.zig:237 Pick).
pub struct Pick {
    pub counts: Vec<u32>,
    pub prices: Table,
    pub trial: Option<u32>,
}

/// A lone round's drafts after pricing each width
/// (lone_costs.zig:240 choose).
pub fn choose(
    e: &Engine<'_>,
    p: &mut Plan<'_>,
    chances: &[f64],
    least_rows: u32,
    line: bool,
) -> Pick {
    let priced = prices(e, p, line);
    let mut counts = allocate::allocate_drafts(
        &[1],
        &[chances],
        &priced,
        0.0,
        u64::from(e.cfg.batch_rows.max(1)),
        HeadCost {
            least_rows: u64::from(least_rows),
            ..HeadCost::default()
        },
    );
    let mut out = Pick {
        counts: counts.clone(),
        prices: priced,
        trial: None,
    };
    let mut expected: f64 = 1.0;
    let upto = (counts[0] as usize).min(chances.len());
    for &c in &chances[..upto] {
        expected += c;
    }
    let ms = out.prices.get(i64::from(out.counts[0]) + 1);
    let bar = if usable(ms) {
        Some(Bar {
            chances,
            rate: expected / ms.expect("usable"),
        })
    } else {
        None
    };
    if let Some(drafts) = probe(e, p, bar.as_ref()) {
        counts[0] = drafts;
        out.trial = Some(drafts + 1);
        // Safety: the plan's stream pointer under the crate invariants.
        let s = unsafe { &mut *p.stream };
        s.cost_probe_trial = Some(trial(s, chances, drafts + 1));
    }
    out.counts = counts;
    out
}

/// One width's trial snapshot (lone_costs.zig:272 Trial).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trial {
    pub rows: u32,
    pub expected: f64,
    pub best: Option<Best>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    pub expected: f64,
    pub ms: f64,
}

/// Snapshot landing probabilities and only this stream's measured, feasible
/// alternatives before forcing a trial (lone_costs.zig:278 trial).
pub fn trial(s: &Stream<'_>, chances: &[f64], rows: u32) -> Trial {
    let empty = Table::new();
    let mut out = Trial {
        rows,
        expected: 1.0,
        best: None,
    };
    let samples = observed(s, &empty);
    let mut expected: f64 = 1.0;
    for i in 0..chances.len() + 1 {
        if i > 0 {
            expected += chances[i - 1];
        }
        if i + 1 == rows as usize {
            out.expected = expected;
        }
        let ms = samples.get(i as i64);
        if i + 1 == rows as usize || !usable(ms) {
            continue;
        }
        let ms = ms.expect("usable");
        if out
            .best
            .is_none_or(|best| expected / ms > best.expected / best.ms)
        {
            out.best = Some(Best { expected, ms });
        }
    }
    out
}

/// A completed trial resets its own sample; losing widths retry after doubling
/// and an expected repayment bound (lone_costs.zig:295 observe).
pub fn observe(s: &mut Stream<'_>, requested: Option<u32>, rows: usize, ms: f64) {
    if rows == 0 || rows >= s.cost_probes.len() || !usable(Some(ms)) {
        return;
    }
    let Some(state) = s.depth.as_mut() else {
        return;
    };
    let Some(samples) = state.ms.as_mut() else {
        return;
    };
    if rows > samples.len() {
        return;
    }
    let rounds = s.rounds;
    if requested.is_none() {
        // Active widths refresh their age; a width abandoned after an ordinary
        // bad sample remains retryable.
        let cd = &mut s.cost_probes[rows];
        cd.after = rounds.saturating_add(cd.spacing);
        cd.retry = true;
        return;
    }
    if requested == Some(rows as u32) && rows < s.cost_probes.len() {
        if let Some(t) = s.cost_probe_trial {
            if t.rows != rows as u32 {
                return;
            }
            let previous = s.cost_probes[rows].spacing;
            s.cost_probes[rows].spacing = 8;
            s.cost_probes[rows].retry = false;
            if let Some(best) = t.best {
                let expected_saving = best.expected * ms / t.expected - best.ms;
                if expected_saving > 0.0 {
                    let repay = (ms / expected_saving).ceil();
                    let limit = u64::MAX as f64;
                    let spacing: u64 = if repay >= limit {
                        u64::MAX
                    } else if repay <= 0.0 {
                        0
                    } else {
                        repay as u64
                    };
                    let spacing = spacing.max(previous.saturating_mul(2));
                    s.cost_probes[rows].spacing = spacing;
                    s.cost_probes[rows].retry = true;
                }
            }
        }
        samples.set_slot(rows - 1, ms);
        let cd = &mut s.cost_probes[rows];
        cd.after = rounds.saturating_add(cd.spacing);
        s.cost_probe_trial = None;
        s.cost_probe_spacing = cd.spacing;
        s.cost_probe_after = cd.after;
    }
}

#[cfg(test)]
mod tests {
    use crate::FixedClock;
    use crate::config::{Config, Model};
    use crate::depth::State;
    use crate::engine::Engine;
    use crate::fake::Fake;
    use crate::stream::{Spec, Stream};
    use crate::windows as win;

    /// The backoff walks' stream: every prior rate one, as upstream's
    /// `@memset(rule.rates(win.who(&s)), 1)` sets (`lone_backoff_test.zig:15`).
    fn seed_rates(e: &Engine<'_>, s: &mut Stream<'_>) {
        let n = e.rule.prior.len().min((e.rule.most_drafts as usize).max(1));
        s.depth = Some(State {
            p: vec![1.0; n],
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
        });
    }

    fn observe(e: &mut Engine<'_>, drafts: i64, ms: f64, s: &mut Stream<'_>) {
        // Safety: the stream is live and owned by the test.
        let who = unsafe { win::who(s as *mut Stream<'_>) };
        e.rule.observe_cost(drafts, ms, false, Some(who)).unwrap();
    }

    fn base_model<'a>() -> Model<'a> {
        Model {
            exact_width: 64,
            mtp: true,
            speculate: true,
            drafts: 63,
            plain_guard: true,
            draft_probabilities: true,
            hidden_rows: true,
            batch_rows: 128,
            lone_cost_tile: 16,
            ..Model::default()
        }
    }

    fn head_plan<'s>(stream: *mut Stream<'s>, tokens: &'static [u32]) -> win::Plan<'s> {
        win::Plan {
            stream,
            position: 1,
            kind: win::Kind::Head,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens,
            forced: &[],
            parents: None,
            branch_from: 0,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[],
        }
    }

    /// Upstream: `lone_backoff_test.zig:9  fn trials`.
    fn trials(costs: &[f64], waits: &[u64]) {
        let model = base_model();
        let mut cfg = Config::new(&model, 64, 63).unwrap();
        for rows in 1..65 {
            cfg.shared_costs
                .put(rows, if rows <= 16 { 10.0 } else { 80.0 });
        }
        let mut target = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        e.alone = true;
        let mut s = Stream::init(Spec::new("backoff", &[3], 8192));
        seed_rates(&e, &mut s);
        observe(&mut e, 0, 20.0, &mut s);
        observe(&mut e, 15, 20.0, &mut s);
        let tokens: &'static [u32] = Box::leak(vec![7u32; 63].into_boxed_slice());
        for (i, (&ms, &wait)) in costs.iter().zip(waits.iter()).enumerate() {
            s.rounds = s.cost_probe_after;
            let rows = 32 + 16 * i;
            let ptr: *mut Stream<'_> = &mut s;
            let mut p = [head_plan(ptr, &tokens[..rows - 1])];
            win::allocate(&mut e, &mut p).unwrap();
            assert_eq!(p[0].cost_probe_rows, Some(rows as u32));
            observe(&mut e, (rows - 1) as i64, ms, &mut s);
            s.rounds += 1;
            crate::lone_costs::observe(&mut s, p[0].cost_probe_rows, rows, ms);
            assert_eq!(s.rounds + wait, s.cost_probe_after);
            s.rounds = s.cost_probe_after - 1;
            assert_eq!(crate::lone_costs::probe(&e, &p[0], None), None);
        }
    }

    /// Upstream: `lone_backoff_test.zig:39` test "lone backoff: different widths
    /// have independent loss spacing and a winning trial resets its own".
    #[test]
    fn different_widths_have_independent_loss_spacing_and_a_winning_trial_resets_its_own() {
        trials(&[80.0, 120.0, 60.0], &[16, 16, 8]);
    }

    /// Upstream: `lone_backoff_test.zig:43` test "lone backoff: a narrow expected
    /// advantage must repay the entire trial before another probe".
    #[test]
    fn a_narrow_expected_advantage_must_repay_the_entire_trial_before_another_probe() {
        // Expected 16/20 beats 32/40.5: a 0.25 ms saving needs 162 rounds to
        // cover 40.5 ms.
        trials(&[40.5], &[162]);
    }

    /// Upstream: `lone_backoff_test.zig:47  fn recovered`.
    fn recovered(losses: usize, ordinary_first: bool) {
        let model = base_model();
        let mut cfg = Config::new(&model, 64, 63).unwrap();
        for rows in 1..65 {
            cfg.shared_costs.put(
                rows,
                if rows <= 16 {
                    10.0
                } else if ordinary_first {
                    20.0
                } else {
                    80.0
                },
            );
        }
        let mut target = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        e.alone = true;
        let mut s = Stream::init(Spec::new("same-width-recovery", &[3], 8192));
        seed_rates(&e, &mut s);
        observe(&mut e, 0, 20.0, &mut s);
        observe(&mut e, 15, 20.0, &mut s);
        let tokens: &'static [u32] = Box::leak(vec![7u32; 31].into_boxed_slice());
        let mut attempts: usize = 0;
        let mut retried = false;
        for completed in 1..129usize {
            s.rounds = completed as u64;
            let ptr: *mut Stream<'_> = &mut s;
            let mut p = [head_plan(ptr, tokens)];
            win::allocate(&mut e, &mut p).unwrap();
            let rows = p[0].count() + 1;
            let ms: f64 = if rows < 32 {
                20.0
            } else if attempts < losses {
                80.0
            } else {
                35.0
            };
            attempts += usize::from(rows == 32);
            observe(&mut e, (rows - 1) as i64, ms, &mut s);
            s.rounds += 1;
            let recovery = p[0].cost_probe_rows == Some(32) && attempts == losses + 1;
            if recovery {
                assert!(
                    s.depth
                        .as_ref()
                        .unwrap()
                        .ms
                        .as_ref()
                        .unwrap()
                        .get(31)
                        .unwrap()
                        > ms
                );
            }
            crate::lone_costs::observe(&mut s, p[0].cost_probe_rows, rows, ms);
            if p[0].cost_probe_rows == Some(32) {
                if attempts <= losses {
                    assert!(s.cost_probes[32].retry);
                    assert_eq!(s.cost_probes[32].spacing, 8u64 << attempts);
                } else {
                    assert_eq!(s.cost_probes[32].spacing, 8);
                    assert!(!s.cost_probes[32].retry);
                    assert_eq!(
                        s.depth.as_ref().unwrap().ms.as_ref().unwrap().get(31),
                        Some(ms)
                    );
                    retried = true;
                }
            }
        }
        assert!(attempts > losses && retried);
        assert_eq!(
            s.depth.as_ref().unwrap().ms.as_ref().unwrap().get(31),
            Some(35.0)
        );
    }

    /// Upstream: `lone_backoff_test.zig:94` test "lone backoff: the same width
    /// recovers after one bad trial instead of starving forever".
    #[test]
    fn the_same_width_recovers_after_one_bad_trial_instead_of_starving_forever() {
        recovered(1, false);
    }

    /// Upstream: `lone_backoff_test.zig:97` test "lone backoff: repeated losses
    /// at one width double only its cooldown before fresh-time recovery".
    #[test]
    fn repeated_losses_at_one_width_double_only_its_cooldown_before_fresh_time_recovery() {
        recovered(2, false);
    }

    /// Upstream: `lone_backoff_test.zig:101` test "lone backoff: an ordinary bad
    /// first sample ages into a same-width recovery trial".
    #[test]
    fn an_ordinary_bad_first_sample_ages_into_a_same_width_recovery_trial() {
        recovered(1, true);
    }
}
