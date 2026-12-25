//! What a Llama load on Metal may hold: weights, scratch and every stream's
//! caches, below the panic line.
//!
//! Port of `zig/src/families/llama/budget.zig` (204 lines). The Zig `anytype`
//! host in `admitStream` is the safe [`Host`] trait; the ledger and its
//! failure cleanup keep upstream's ordering exactly.

use crate::config::Config;
use crate::state;

/// The default share of RAM: past about 80% wired, macOS stalls until its
/// watchdog restarts the Mac.
pub const DEFAULT_SHARE: f64 = 0.75;
/// Kept free inside the limit for the command buffers, the keepalive and the
/// host.
pub const MARGIN: u64 = 2 << 30;

/// Why a budget or admission refused (`budget.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLoadLimit,
    LaneMemory,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadLoadLimit => "BadLoadLimit",
            Error::LaneMemory => "LaneMemory",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

/// Bytes for caches: `ram` times the share (or LLAMA_LOAD_LIMIT_GB's GB, at
/// most the GPU's working set), less the rest.
///
/// Upstream: `budget.zig:9  pub fn caches`.
///
/// # Errors
/// [`Error::BadLoadLimit`] for text that is not a positive finite number.
pub fn caches(
    ram: u64,
    working_set: u64,
    text: Option<&str>,
    resident: u64,
) -> Result<u64, Error> {
    let mut limit: u64 = (ram as f64 * DEFAULT_SHARE) as u64;
    let t = text.unwrap_or("").trim_matches([' ', '\t']);
    if !t.is_empty() {
        let gb: f64 = t.parse().map_err(|_| Error::BadLoadLimit)?;
        if !gb.is_finite() || gb <= 0.0 {
            return Err(Error::BadLoadLimit);
        }
        limit = ((gb * 1e9) as u64).min(ram.min(working_set));
    }
    Ok(if limit > resident + MARGIN {
        limit - resident - MARGIN
    } else {
        0
    })
}

/// One budget for every cache a load holds: each stream's, the drafter's slots
/// (taken or kept) and their growth copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ledger {
    pub limit: u64,
    pub held: u64,
}

impl Ledger {
    #[must_use]
    pub fn fits(&self, bytes: u64) -> bool {
        self.held.saturating_add(bytes) <= self.limit
    }

    pub fn take(&mut self, bytes: u64) {
        debug_assert!(self.fits(bytes));
        self.held += bytes;
    }

    pub fn give(&mut self, bytes: u64) {
        debug_assert!(self.held >= bytes);
        self.held -= bytes;
    }

    #[must_use]
    pub fn left(&self) -> u64 {
        self.limit - self.held
    }
}

/// The host's stream caches inside the budget (`budget.zig:47  admitStream`'s
/// `h: anytype`): growth, shedding, kept states, restore entry and prepare.
pub trait Host {
    fn growth(&self, ledger: &Ledger) -> u64;
    fn shed(&mut self, bytes: u64, ledger: &mut Ledger);
    fn restore_bytes(&self) -> u64;
    fn drop_restore(&mut self);
    fn trim(&mut self, bytes: u64, ledger: &Ledger);
    /// Allocate the grown and copy buffers, charging and releasing through the
    /// ledger as the real host does.
    ///
    /// # Errors
    /// The host's allocation refusal, or [`Error::LaneMemory`].
    fn prepare(&mut self, ledger: &mut Ledger) -> Result<(), Error>;
}

/// A stream's admission inside the limit: peak checked, kept states (and an
/// unfitting restore) trimmed, then made.
///
/// Upstream: `budget.zig:47  pub fn admitStream`.
///
/// # Errors
/// [`Error::LaneMemory`] when the peak cannot fit, or the host's own refusal.
pub fn admit_stream<H: Host>(l: &mut Ledger, need: u64, h: &mut H) -> Result<(), Error> {
    let mut peak = h.growth(l);
    if !l.fits(need + peak) {
        h.shed(need + peak, l);
        peak = h.growth(l);
    }
    if !l.fits(need + peak) {
        return Err(Error::LaneMemory);
    }
    let room = l.left() - need - peak;
    if h.restore_bytes() > room {
        h.drop_restore();
    }
    h.trim(room, l);
    l.take(need);
    if let Err(e) = h.prepare(l) {
        l.give(need);
        return Err(e);
    }
    Ok(())
}

/// A drafter's caches beside a stream's: `streams` of them, each the window
/// and a decode window of rows more.
#[derive(Clone, Copy, Debug)]
pub struct Drafted<'a> {
    pub c: &'a Config,
    pub streams: u32,
}

/// The longest window one stream's caches fit in `bytes`, at most `most`: a
/// stream holds its window and one slot more.
///
/// Upstream: `budget.zig:66  pub fn longest`.
#[must_use]
pub fn longest(c: &Config, bytes: u64, most: usize) -> usize {
    longest_with(c, None, bytes, most)
}

/// As `longest`, with the drafter's caches for every stream taken from the
/// same bytes.
///
/// Upstream: `budget.zig:72  pub fn longestWith`.
#[must_use]
pub fn longest_with(
    c: &Config,
    drafted: Option<Drafted<'_>>,
    bytes: u64,
    most: usize,
) -> usize {
    if needed(c, drafted, 1) > bytes {
        return 0;
    }
    let mut lo: usize = 1;
    let mut hi: usize = most;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if needed(c, drafted, mid) <= bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Bytes a window of `n` tokens takes: one stream's caches a slot longer, and
/// the drafter's caches when it drafts.
///
/// Upstream: `budget.zig:82  pub fn needed`.
#[must_use]
pub fn needed(c: &Config, drafted: Option<Drafted<'_>>, n: usize) -> u64 {
    let mut total = state::cache_bytes(c, n + 1) as u64;
    if let Some(d) = drafted {
        total += u64::from(d.streams.max(1))
            * state::cache_bytes(d.c, n + state::WINDOW_ROWS) as u64;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse;

    const CONFIG: &str = include_str!("../fixtures/config.json");
    const DRAFTER: &str = include_str!("../fixtures/drafter_config.json");

    fn parsed() -> Config {
        parse(CONFIG.as_bytes()).unwrap()
    }

    fn drafter() -> Config {
        parse(DRAFTER.as_bytes()).unwrap()
    }

    /// Mirrors budget.zig:88.
    #[test]
    fn llama_budget_two_drafted_requests_that_each_fit_alone_are_refused_together_and_pass_in_turn() {
        let gib: u64 = 1 << 30;
        let c = parsed();
        let dc = drafter();
        // a 100 GiB budget, a 262,144-token context and two streams: startup admits the window
        let drafted = Drafted { c: &dc, streams: 2 };
        assert_eq!(262144, longest_with(&c, Some(drafted), 100 * gib, 262144));
        // a 240,000-token request: its caches and its drafter slot's at the same capacity
        let capacity = 240_000 + 1;
        let one = state::cache_bytes(&c, capacity) as u64
            + state::cache_bytes(&dc, capacity + state::WINDOW_ROWS) as u64;
        let mut l = Ledger {
            limit: 100 * gib,
            held: 0,
        };
        assert!(l.fits(one));
        l.take(one);
        assert!(!l.fits(one)); // the second waits: together they would pass the budget by 24.5 GiB
        assert!(2 * one - l.limit > 24 * gib);
        // the first ends: its stream's caches are given back, its drafter slot kept (and still counted)
        l.give(state::cache_bytes(&c, capacity) as u64);
        assert!(l.fits(one));
    }

    /// A fake prompt store, drafter slot and allocation recorder: the most the
    /// ledger and the kept states held at once.
    struct Fake {
        kept: u64,
        restore: u64,
        old: u64,
        grown: u64,
        copy: u64,
        fail: bool,
        peak: u64,
    }

    impl Fake {
        fn note(&mut self, l: &Ledger) {
            self.peak = self.peak.max(l.held + self.kept + self.restore);
        }
    }

    impl Host for Fake {
        fn growth(&self, _l: &Ledger) -> u64 {
            self.grown + self.copy
        }
        fn shed(&mut self, _bytes: u64, _l: &mut Ledger) {}
        fn restore_bytes(&self) -> u64 {
            self.restore
        }
        fn drop_restore(&mut self) {
            self.restore = 0;
        }
        fn trim(&mut self, bytes: u64, l: &Ledger) {
            self.kept = self.kept.min(bytes.saturating_sub(self.restore));
            self.note(l);
        }
        fn prepare(&mut self, l: &mut Ledger) -> Result<(), Error> {
            l.take(self.grown);
            self.note(l);
            if self.fail {
                l.give(self.grown);
                return Err(Error::OutOfMemory);
            }
            l.take(self.copy);
            self.note(l);
            l.give(self.copy);
            l.give(self.old);
            Ok(())
        }
    }

    /// Mirrors budget.zig:139.
    #[test]
    fn llama_budget_admission_trims_kept_prompt_states_before_it_allocates_so_its_peak_stays_inside_the_budget()
     {
        let g: u64 = 1 << 30;
        // 8 GiB, slot 1 and kept states 3 held; allocating the stream's 3 + 2.5 before the trim would reach 9.5 GiB
        let mut l = Ledger {
            limit: 8 * g,
            held: 0,
        };
        l.take(g);
        let mut f = Fake {
            kept: 2 * g,
            restore: g,
            old: g,
            grown: 2 * g,
            copy: g / 2,
            fail: false,
            peak: 0,
        };
        admit_stream(&mut l, 3 * g, &mut f).unwrap();
        assert!(f.peak <= l.limit);
        assert_eq!(g, f.restore); // the protected entry stayed
        assert_eq!(5 * g, l.held); // the stream's 3 and the grown slot's 2

        // a restore entry that cannot stay beside the stream's peak is dropped, not kept past the budget
        let mut l2 = Ledger {
            limit: 8 * g,
            held: 0,
        };
        l2.take(g);
        let mut f2 = Fake {
            kept: g,
            restore: 2 * g,
            old: g,
            grown: 2 * g,
            copy: g / 2,
            fail: false,
            peak: 0,
        };
        admit_stream(&mut l2, 3 * g, &mut f2).unwrap();
        assert!(f2.peak <= l2.limit);
        assert_eq!(0, f2.restore);
    }

    /// Mirrors budget.zig:161.
    #[test]
    fn llama_budget_a_failed_drafter_growth_gives_every_byte_back_and_its_peak_stays_inside_the_budget() {
        let g: u64 = 1 << 30;
        let mut l = Ledger {
            limit: 8 * g,
            held: 0,
        };
        l.take(g);
        let mut f = Fake {
            kept: 2 * g,
            restore: g,
            old: g,
            grown: 2 * g,
            copy: g / 2,
            fail: true,
            peak: 0,
        };
        assert_eq!(admit_stream(&mut l, 3 * g, &mut f), Err(Error::OutOfMemory));
        assert!(f.peak <= l.limit);
        assert_eq!(g, l.held); // the stream's caches and the growth given back; the old slot still held
        // a peak that cannot fit at all waits before anything is trimmed or made
        let mut f2 = Fake {
            kept: 2 * g,
            restore: g,
            old: g,
            grown: 6 * g,
            copy: g,
            fail: false,
            peak: 0,
        };
        assert_eq!(admit_stream(&mut l, 3 * g, &mut f2), Err(Error::LaneMemory));
        assert_eq!(2 * g, f2.kept);
        assert_eq!(0, f2.peak);
    }

    /// Mirrors budget.zig:180.
    #[test]
    fn llama_budget_a_share_of_ram_less_the_weights_a_set_limit_capped_at_the_working_set_bad_text_refused()
     {
        let gib: u64 = 1 << 30;
        assert_eq!(
            192 * gib - 62 * gib - MARGIN,
            caches(256 * gib, 240 * gib, None, 62 * gib).unwrap()
        );
        assert_eq!(0, caches(256 * gib, 240 * gib, None, 191 * gib).unwrap());
        assert_eq!(
            128 * gib - 62 * gib - MARGIN,
            caches(256 * gib, 240 * gib, Some("137.438953472"), 62 * gib).unwrap()
        );
        assert_eq!(
            caches(256 * gib, 240 * gib, Some("lots"), 62 * gib),
            Err(Error::BadLoadLimit)
        );
        let c = parsed();
        assert_eq!(
            4095,
            longest(&c, state::cache_bytes(&c, 4096) as u64, 1 << 20)
        ); // 4,096 + 1 needs a block more
        assert_eq!(
            4159,
            longest(&c, state::cache_bytes(&c, 4097) as u64, 1 << 20)
        );
        assert_eq!(4096, longest(&c, state::cache_bytes(&c, 4097) as u64, 4096));
        assert_eq!(0, longest(&c, 1000, 1 << 20));
        // a drafter of the same geometry for two streams: its caches come out of the same bytes
        let two = Drafted { c: &c, streams: 2 };
        assert_eq!(
            state::cache_bytes(&c, 4081) as u64
                + 2 * state::cache_bytes(&c, 4096) as u64,
            needed(&c, Some(two), 4080)
        );
        assert_eq!(
            4080,
            longest_with(&c, Some(two), needed(&c, Some(two), 4080), 1 << 20)
        ); // 4,081 needs a block more
        assert!(longest_with(
            &c,
            Some(two),
            state::cache_bytes(&c, 4097) as u64,
            1 << 20
        ) < 1500);
        assert_eq!(0, longest_with(&c, Some(two), 1000, 1 << 20));
    }
}
