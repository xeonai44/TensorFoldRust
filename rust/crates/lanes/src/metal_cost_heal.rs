//! Plan warm probes before scratch setup; retain only measured, consistent
//! lower prices.
//!
//! Port of `zig/src/core/lanes/metal_cost_heal.zig` (169 lines).

/// The wall-clock budget of one heal pass.
///
/// Upstream: `metal_cost_heal.zig:3  pub const budget_ms`.
pub const BUDGET_MS: f64 = 200.0;

/// The cursor bit that skips one warm turn.
const COOLDOWN: u64 = 1 << 63;

/// What one pass charged.
///
/// Upstream: `metal_cost_heal.zig:5  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub reads: u32,
    pub ms: f64,
    pub lowered: u32,
}

/// One warm turn's cursor value.
///
/// Upstream: `metal_cost_heal.zig:6  pub const Turn`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    pub value: u64,
    pub attempted: bool,
}

impl Turn {
    /// Whether this turn prefers the shared (odd) entry.
    ///
    /// Upstream: `metal_cost_heal.zig:10  pub fn preferredShared`.
    pub fn preferred_shared(self) -> bool {
        self.value % 2 == 1
    }

    /// The shared and non-shared preferences in order.
    ///
    /// Upstream: `metal_cost_heal.zig:14  pub fn order`.
    pub fn order(self) -> [bool; 2] {
        let shared = self.preferred_shared();
        [shared, !shared]
    }

    /// The next turn's value.
    ///
    /// Upstream: `metal_cost_heal.zig:19  pub fn next`.
    pub fn next(self) -> u64 {
        self.value.wrapping_add(1)
    }
}

/// The ranks' agreement on one bit.
pub trait Agree {
    type Error;

    /// The ranks' agreed bit from this rank's `mine`.
    ///
    /// # Errors
    /// The collective's own failure.
    fn decide(&mut self, mine: bool) -> Result<bool, Self::Error>;
}

/// The single-rank agreement: every rank decides its own choice.
///
/// Upstream: `metal_cost_heal.zig:24  pub const Local`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Local;

impl Agree for Local {
    type Error = std::convert::Infallible;

    fn decide(&mut self, mine: bool) -> Result<bool, Self::Error> {
        Ok(mine)
    }
}

/// The heal timer a backend supplies; an operation it does not have is a
/// no-op (upstream checks `@hasDecl`).
pub trait Timer {
    type Error;

    /// Whether elapsed times are read (upstream's `elapsedMs` presence).
    const READS_ELAPSED: bool = false;

    /// Starts the clock.
    fn start(&mut self) {}

    /// Prepares the scratch for the selected entries.
    fn prepare(&mut self, selected: Plan, widths: &[u32]) {
        let _ = (selected, widths);
    }

    /// The elapsed milliseconds.
    fn elapsed_ms(&self) -> f64 {
        0.0
    }

    /// Warms one entry, returning its measured milliseconds.
    ///
    /// # Errors
    /// The backend's own failure.
    fn time(&mut self, i: usize) -> Result<f64, Self::Error>;
}

/// A heal failure: the agreement's or the timer's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HealError<A, T> {
    Agree(A),
    Timer(T),
}

/// Whether the prices and widths can be planned: none or mismatched lengths,
/// a non-positive or non-finite price, a zero width, or widths not ascending.
///
/// Upstream: `metal_cost_heal.zig:30  pub fn valid`.
pub fn valid(ms: &[f64], widths: &[u32]) -> bool {
    if ms.is_empty() || ms.len() != widths.len() {
        return false;
    }
    for (i, (&m, &w)) in ms.iter().zip(widths).enumerate() {
        if !m.is_finite() || m <= 0.0 || w == 0 {
            return false;
        }
        if i > 0 && w <= widths[i - 1] {
            return false;
        }
    }
    true
}

/// The entries a pass probes: the rotating one, then the narrower and wider
/// edges; empty means no scratch setup.
///
/// Upstream: `metal_cost_heal.zig:39  pub const Plan`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plan {
    at: [usize; 3],
    n: usize,
}

impl Plan {
    fn add(&mut self, i: usize) {
        if self.at[..self.n].contains(&i) {
            return;
        }
        if self.n < self.at.len() {
            self.at[self.n] = i;
            self.n += 1;
        }
    }

    /// The widest selected entry's width.
    ///
    /// Upstream: `metal_cost_heal.zig:49  pub fn widest`.
    pub fn widest(self, widths: &[u32]) -> u32 {
        let mut rows: u32 = 0;
        for &i in &self.at[..self.n] {
            rows = rows.max(widths[i]);
        }
        rows
    }

    /// The selected entries.
    pub fn entries(&self) -> &[usize] {
        &self.at[..self.n]
    }
}

/// The plan for this cursor: the rotating affordable entry first, then the
/// narrower and wider edges around the turn's tile, keeping only what fits the
/// budget.
///
/// Upstream: `metal_cost_heal.zig:57  pub fn select`.
pub fn select(ms: &[f64], widths: &[u32], cursor: u64) -> Plan {
    let mut p = Plan::default();
    if !valid(ms, widths) || ms[ms.len() - 1] >= BUDGET_MS {
        return p;
    }
    let raw = cursor & !COOLDOWN;
    let position = raw % widths.len() as u64;
    let mut rotating: usize = position as usize;
    while ms[rotating] >= BUDGET_MS {
        rotating = (rotating + 1) % widths.len();
    }
    p.add(rotating);
    let tile = 16 * (1 + (position % 3 + (raw / widths.len() as u64) % 3) % 3);
    let mut below: usize = 0;
    let mut above = widths.len() - 1;
    for (i, &w) in widths.iter().enumerate() {
        if u64::from(w) <= tile {
            below = i;
        }
        if u64::from(w) > tile {
            above = i;
            break;
        }
    }
    p.add(below);
    p.add(above);
    let mut fits = Plan::default();
    let mut estimate: f64 = 0.0;
    for i in p.at[..p.n].iter().copied() {
        if estimate + ms[i] <= BUDGET_MS {
            fits.add(i);
            estimate += ms[i];
        }
    }
    fits
}

/// Whether this turn runs a warm read; a cooldown turn is skipped instead.
///
/// Upstream: `metal_cost_heal.zig:87  pub fn admit`.
pub fn admit(ms: &[f64], widths: &[u32], cursor: &mut u64) -> bool {
    if *cursor & COOLDOWN != 0 {
        *cursor &= !COOLDOWN;
        return false;
    }
    select(ms, widths, *cursor).n != 0
}

fn charge<T: Timer>(timer: &T, stats: &mut Stats, measured: f64) {
    if T::READS_ELAPSED {
        stats.ms = timer.elapsed_ms();
        if !stats.ms.is_finite() || stats.ms < 0.0 {
            stats.ms = BUDGET_MS;
        }
    } else {
        stats.ms += if measured > 0.0 && measured.is_finite() {
            measured
        } else {
            BUDGET_MS
        };
    }
}

/// Three bit-encoded indices replace one collective per table entry per slot.
fn broadcast<A: Agree>(p: Plan, len: usize, agree: &mut A, lead: bool) -> Result<Plan, A::Error> {
    let mut selected = Plan::default();
    for slot in 0..3 {
        let mine = if lead && slot < p.n {
            p.at[slot] + 1
        } else {
            0
        };
        let mut value: usize = 0;
        let mut bit: usize = 1;
        while bit <= len {
            if agree.decide(lead && mine & bit != 0)? {
                value |= bit;
            }
            bit *= 2;
        }
        if value > 0 && value <= len {
            selected.add(value - 1);
        }
    }
    Ok(selected)
}

/// One heal pass: the lead's selection broadcast to the ranks, each entry
/// warmed under the agreement and the wall-clock budget, with only measured,
/// consistent lower prices kept.
///
/// Upstream: `metal_cost_heal.zig:125  pub fn prepared`.
///
/// # Errors
/// The agreement's or the timer's first failure.
pub fn prepared<A: Agree, T: Timer>(
    timer: &mut T,
    ms: &mut [f64],
    widths: &[u32],
    cursor: &mut u64,
    floor: f64,
    agree: &mut A,
    lead: bool,
) -> Result<Stats, HealError<A::Error, T::Error>> {
    let mut stats = Stats::default();
    timer.start();
    let mine = if lead && admit(ms, widths, cursor) {
        select(ms, widths, *cursor)
    } else {
        Plan::default()
    };
    if !agree.decide(lead && mine.n > 0).map_err(HealError::Agree)? {
        return Ok(stats);
    }
    let selected = broadcast(mine, ms.len(), agree, lead).map_err(HealError::Agree)?;
    timer.prepare(selected, widths);
    if T::READS_ELAPSED {
        charge(timer, &mut stats, 0.0);
    }
    for i in selected.entries().to_vec() {
        if T::READS_ELAPSED {
            charge(timer, &mut stats, 0.0);
        }
        if !agree
            .decide(lead && stats.ms + ms[i] <= BUDGET_MS)
            .map_err(HealError::Agree)?
        {
            break;
        }
        let measured = timer.time(i).map_err(HealError::Timer)?;
        stats.reads += 1;
        charge(timer, &mut stats, measured);
        if !lead || !measured.is_finite() || measured <= 0.0 || measured >= ms[i] {
            continue;
        }
        let mut predecessor = floor;
        for &m in &ms[..i] {
            predecessor = predecessor.max(m);
        }
        if measured < predecessor {
            continue;
        }
        ms[i] = measured;
        stats.lowered += 1;
    }
    if lead {
        *cursor = cursor.wrapping_add(1) & !COOLDOWN;
        if stats.reads == 0 {
            *cursor |= COOLDOWN;
        }
    }
    Ok(stats)
}

/// [`prepared`] with a floor of zero.
///
/// Upstream: `metal_cost_heal.zig:153  pub fn synced`.
///
/// # Errors
/// The agreement's or the timer's first failure.
pub fn synced<A: Agree, T: Timer>(
    timer: &mut T,
    ms: &mut [f64],
    widths: &[u32],
    cursor: &mut u64,
    agree: &mut A,
    lead: bool,
) -> Result<Stats, HealError<A::Error, T::Error>> {
    prepared(timer, ms, widths, cursor, 0.0, agree, lead)
}

/// [`synced`] on one rank.
///
/// Upstream: `metal_cost_heal.zig:157  pub fn local`.
///
/// # Errors
/// The timer's first failure.
pub fn local<T: Timer>(
    timer: &mut T,
    ms: &mut [f64],
    widths: &[u32],
    cursor: &mut u64,
) -> Result<Stats, HealError<std::convert::Infallible, T::Error>> {
    synced(timer, ms, widths, cursor, &mut Local, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors metal_cost_heal.zig:161: the cooldown leaves the rotating entry
    /// and tile edges unchanged.
    #[test]
    fn cooldown_leaves_the_rotating_entry_and_tile_edges_unchanged() {
        let ms: [f64; 7] = [10.0; 7];
        let widths = [1u32, 16, 17, 32, 33, 48, 49];
        for raw in 0..3 * widths.len() as u64 {
            let plain = select(&ms, &widths, raw);
            let flagged = select(&ms, &widths, raw | COOLDOWN);
            assert_eq!(plain.entries(), flagged.entries(), "raw {raw}");
        }
    }

    #[test]
    fn a_measured_consistent_lower_price_is_kept() {
        struct FakeTimer;

        impl Timer for FakeTimer {
            type Error = std::convert::Infallible;

            fn time(&mut self, _: usize) -> Result<f64, Self::Error> {
                Ok(9.0)
            }
        }

        let mut ms = [10.0f64; 7];
        let widths = [1u32, 16, 17, 32, 33, 48, 49];
        let mut cursor = 0u64;
        let stats = local(&mut FakeTimer, &mut ms, &widths, &mut cursor).expect("healed");
        assert_eq!(stats.reads, 3);
        assert_eq!(stats.lowered, 3);
        assert_eq!(&ms[..3], &[9.0; 3]);
        assert_eq!(&ms[3..], &[10.0; 4]);
    }
}
