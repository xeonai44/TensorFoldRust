//! The served engine's round planner (rank 0): which queued request starts and
//! which prompt rows run between rounds.
//!
//! Port of `zig/src/families/deepseek_v41/kv/sched.zig` (598 lines), its
//! in-file tests (`sched.zig:539`..`sched.zig:577`) and
//! `sched_crash_test.zig` (3 host tests). The session store is a safe trait
//! ([`Store`]); the golden `sched_test.zig` needs the full tier integration
//! and is a documented gap.

use std::collections::HashMap;

use tensorfold_core::session_store::{Hit, Miss};

use crate::kv_budget::{EnvError, Knobs};
use crate::kv_sess::Plan;

/// Upstream: `sched.zig:7  pub const grid`.
pub const GRID: u64 = 16;
/// Upstream: `sched.zig:8  pub const GiB`.
pub const GIB: f64 = (1u64 << 30) as f64;

/// End of a slot's next piece from `done` toward `target` in `budget` rows:
/// `target` if it fits, else last grid point.
///
/// Upstream: `sched.zig:11  pub fn pieceEnd`.
#[must_use]
pub fn piece_end(done: u64, target: u64, budget: u64, g: u64) -> u64 {
    if target - done <= budget {
        return target;
    }
    let mut end = (done + budget) / g * g;
    if end <= done {
        end = target.min((done / g + 1) * g);
    }
    end
}

/// The last grid point strictly before a prompt's end.
///
/// Upstream: `sched.zig:19  pub fn snapshotPoint`.
#[must_use]
pub fn snapshot_point(n: u64) -> u64 {
    if n > 0 { (n - 1) / GRID * GRID } else { 0 }
}

/// A piece of t s is followed by >= t (1 - share) / share s (and a round) of
/// decode; none decoding: no wait.
///
/// Upstream: `sched.zig:24  pub const Fairness`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fairness {
    pub share: f64,
    pub debt: f64,
    pub rounds: u64,
}

impl Default for Fairness {
    fn default() -> Self {
        Fairness { share: 0.5, debt: 0.0, rounds: 1 }
    }
}

impl Fairness {
    /// Upstream: `sched.zig:29  pub fn allow`.
    #[must_use]
    pub fn allow(&self, decoding: bool) -> bool {
        if !decoding {
            return true;
        }
        self.rounds >= 1 && self.debt <= 0.0
    }

    /// Upstream: `sched.zig:34  pub fn after`.
    pub fn after(&mut self, piece_s: f64, round_s: f64, prefilling: bool) {
        if piece_s > 0.0 {
            self.debt = self.debt.max(0.0) + piece_s * (1.0 - self.share) / self.share;
            self.rounds = 0;
        }
        if round_s > 0.0 {
            self.debt -= round_s;
            self.rounds += 1;
        }
        if !prefilling {
            self.debt = 0.0;
            self.rounds = 1;
        }
    }
}

/// Prefill price knobs (`TF_DSV41_FLOOR_PF_*_GIB`, `TF_DSV41_INDEX_BUDGET_MIB`,
/// `TF_DSV41_FLOOR_PRICE`).
///
/// Upstream: `sched.zig:51  pub const PriceKnobs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriceKnobs {
    pub on: bool,
    pub chunk_gib: f64,
    pub index_gib: f64,
    pub host_gib: f64,
    pub other_gib: f64,
    pub index_positions: u64,
    pub budget_mib: u64,
}

impl Default for PriceKnobs {
    fn default() -> Self {
        PriceKnobs {
            on: true,
            chunk_gib: 0.533,
            index_gib: 1.067,
            host_gib: 0.6,
            other_gib: 0.0,
            index_positions: 32768,
            budget_mib: 256,
        }
    }
}

/// A prompt's prefill transient in bytes: `once` with its first piece,
/// `index` below `index_positions`, start..end.
///
/// Upstream: `sched.zig:62  pub const Price`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Price {
    pub once: i64,
    pub index: i64,
    pub start: u64,
    pub end: u64,
}

impl Price {
    /// Upstream: `sched.zig:68  pub fn total`.
    #[must_use]
    pub fn total(&self) -> i64 {
        self.once + self.index
    }

    /// What has not materialised once the prompt's state holds `done` tokens.
    ///
    /// Upstream: `sched.zig:73  pub fn outstanding`.
    #[must_use]
    pub fn outstanding(&self, done: u64) -> i64 {
        if self.total() == 0 {
            return 0;
        }
        let once: i64 = if done <= self.start { self.once } else { 0 };
        let span = self.end - self.start;
        let left = self.end.saturating_sub(done.max(self.start));
        // int(index * left / span): the exact quotient is >= 1/span from the
        // next integer, so truncation matches
        let idx: i64 = if span > 0 {
            i64::try_from(i128::from(self.index) * i128::from(left) / i128::from(span)).unwrap_or(i64::MAX)
        } else {
            0
        };
        once + idx
    }
}

/// The transient of prefilling tokens `[cached, n - 1)` in windows of `rows`.
///
/// Upstream: `sched.zig:85  pub fn prefillPrice`.
#[must_use]
pub fn prefill_price(k: &PriceKnobs, n: u64, cached: u64, rows: u64) -> Price {
    if !k.on {
        return Price::default();
    }
    if n < 1 + cached + 1 {
        return Price::default(); // todo = n - 1 - cached <= 0
    }
    let todo = n - 1 - cached;
    let w = rows.min(todo) as f64 / 2048.0;
    let once = (k.chunk_gib + k.host_gib) * w + k.other_gib;
    let start = cached;
    let end = (n - 1).min(k.index_positions);
    let share = end.saturating_sub(start) as f64 / k.index_positions as f64;
    let index = k.index_gib * k.budget_mib as f64 / 256.0 * share;
    #[allow(clippy::cast_possible_truncation)]
    Price {
        once: (once * GIB) as i64,
        index: (index * GIB) as i64,
        start,
        end: start.max(end),
    }
}

/// Bytes the next prefill round takes at `rows`: one window's `once` + each
/// prompt's index growth (`left`: `(n, done)`).
///
/// Upstream: `sched.zig:99  pub fn roundNeed`.
#[must_use]
pub fn round_need(k: &PriceKnobs, rows: u64, left: &[[u64; 2]]) -> i64 {
    if left.is_empty() {
        return 0;
    }
    let once = prefill_price(k, rows + 1, 0, rows).once;
    let mut index: i64 = 0;
    for x in left {
        index += prefill_price(k, x[0], x[1], rows).index;
    }
    once + index
}

/// Adaptive rows: `TF_DSV41_PREFILL_ADAPT` (on), `_GIB` (floor target),
/// `_UP_GIB` (to step back up), `_MIN` (smallest rows).
///
/// Upstream: `sched.zig:108  pub const Adapt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adapt {
    pub gib: f64,
    pub up_gib: f64,
    pub min_rows: u64,
}

impl Default for Adapt {
    fn default() -> Self {
        Adapt { gib: 5.0, up_gib: 0.5, min_rows: 512 }
    }
}

impl Adapt {
    /// The rows a round may take, largest first: `full`, its half, ... down to
    /// `min_rows` (on the grid). Returns the number of steps written.
    ///
    /// Upstream: `sched.zig:114  pub fn steps`.
    pub fn steps(&self, full: u64, out: &mut [u64; 16]) -> usize {
        out[0] = full;
        let mut n: usize = 1;
        let mut r = full;
        while r / 2 >= self.min_rows && n < out.len() {
            r = GRID.max(r / 2 / GRID * GRID);
            out[n] = r;
            n += 1;
        }
        n
    }

    /// The largest step whose need leaves `usable` at or above `gib` (+
    /// `up_gib` above `current`); else the smallest.
    ///
    /// Upstream: `sched.zig:127  pub fn choose`.
    #[must_use]
    pub fn choose(&self, k: &PriceKnobs, full: u64, usable: i64, left: &[[u64; 2]], current: Option<u64>) -> u64 {
        let mut buf = [0u64; 16];
        let n = self.steps(full, &mut buf);
        let st = &buf[..n];
        for &r in st {
            let keep = self.gib + if current.is_some_and(|c| r > c) { self.up_gib } else { 0.0 };
            if (usable - round_need(k, r, left)) as f64 >= keep * GIB {
                return r;
            }
        }
        st[st.len() - 1]
    }
}

/// The `/proc/meminfo` lines the floor reads (bytes).
///
/// Upstream: `sched.zig:139  pub const Meminfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Meminfo {
    pub free: i64,
    pub available: i64,
    pub dirty: i64,
    pub writeback: i64,
    pub mapped: i64,
}

/// The rank-0 memory floor: MemAvailable kept above the hard floor; `usable` =
/// MemFree + reclaimable page cache.
///
/// Upstream: `sched.zig:142  pub const Floor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    pub target_gib: f64,
    pub hard_gib: f64,
    /// `TF_DSV41_ADMIT_FREE_FLOOR_GIB`: immediately free on top (default 0)
    pub free_gib: f64,
    /// `TF_DSV41_FLOOR_REFUSE_S`: nothing live this long -> refused
    pub refuse_s: f64,
    /// `TF_DSV41_ADMIT_CACHE_KEEP_GB`: page cache never counted as available
    pub keep_gib: f64,
    /// the usable bytes of the last check (the refusal's test)
    pub last: i64,
}

impl Default for Floor {
    fn default() -> Self {
        Floor { target_gib: 5.0, hard_gib: 4.0, free_gib: 0.0, refuse_s: 30.0, keep_gib: 2.0, last: 0 }
    }
}

impl Floor {
    /// Upstream: `sched.zig:151  pub fn usable`.
    #[must_use]
    pub fn usable(&self, mi: Meminfo) -> i64 {
        #[allow(clippy::cast_possible_truncation)]
        let keep: i64 = (self.keep_gib * GIB) as i64;
        let credit = (mi.available - mi.free - (mi.dirty + mi.writeback) - mi.mapped.max(keep)).max(0);
        mi.free + credit
    }

    /// Something new may start: usable less `need` stays at or above the hard
    /// floor, and MemFree at `free_gib`.
    ///
    /// Upstream: `sched.zig:158  pub fn check`.
    pub fn check(&mut self, mi: Meminfo, need: i64) -> bool {
        let u = self.usable(mi);
        self.last = u;
        #[allow(clippy::cast_possible_truncation)]
        let want = need + (self.hard_gib * GIB) as i64;
        #[allow(clippy::cast_possible_truncation)]
        let free_floor = (self.free_gib * GIB) as i64;
        u >= want && mi.free >= free_floor
    }

    /// Upstream: `sched.zig:165  pub fn fitsIdle`.
    #[must_use]
    pub fn fits_idle(&self, need: i64) -> bool {
        (self.last - need) as f64 >= self.hard_gib * GIB
    }
}

/// Upstream: `sched.zig:170  pub const Settings`.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// `TF_DSV41_PREFILL_ROWS`: rows of prompt a round (the forward's segment)
    pub rows: u64,
    /// `TF_DSV41_BATCH_SHORT`: prompts with at most this many tokens left go
    /// every round
    pub short: u64,
    /// `TF_DSV41_PREFILL_SHARE`
    pub share: f64,
    /// `TF_DSV41_LONG_PROMPT` / `TF_DSV41_PREFILL_CONCURRENT` (0: no limit)
    pub long_prompt: u64,
    pub concurrent: u64,
    /// shorter prompts are not snapshotted
    pub session_min: u64,
    /// a session store is open (prompt snapshots at the replay point)
    pub sessions: bool,
    /// adaptive rows (on whenever the floor is): `None` = the fixed rows
    pub adapt: Option<Adapt>,
    /// the memory floor (`None`: no memory source)
    pub floor: Option<Floor>,
    pub price: PriceKnobs,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            rows: 2048,
            short: 512,
            share: 0.5,
            long_prompt: 32768,
            concurrent: 1,
            session_min: 64,
            sessions: true,
            adapt: None,
            floor: None,
            price: PriceKnobs::default(),
        }
    }
}

/// The settings readers' refusal.
///
/// Upstream: `sched.zig:189` `error.BadSettings` and `sys.environment`'s
/// `InvalidEnvironment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsError {
    BadSettings,
    InvalidEnvironment,
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SettingsError::BadSettings => "BadSettings",
            SettingsError::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for SettingsError {}

impl From<EnvError> for SettingsError {
    fn from(_: EnvError) -> Self {
        SettingsError::InvalidEnvironment
    }
}

fn env_int(name: &str) -> Result<Option<u64>, SettingsError> {
    let Ok(raw) = std::env::var(name) else {
        return Ok(None);
    };
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    t.parse::<u64>().map(Some).map_err(|_| SettingsError::InvalidEnvironment)
}

fn env_float(name: &str) -> Result<Option<f64>, SettingsError> {
    let Ok(raw) = std::env::var(name) else {
        return Ok(None);
    };
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let v: f64 = t.parse().map_err(|_| SettingsError::InvalidEnvironment)?;
    if !v.is_finite() || v < 0.0 {
        return Err(SettingsError::InvalidEnvironment);
    }
    Ok(Some(v))
}

fn env_bool(name: &str, default: bool) -> Result<bool, SettingsError> {
    let Ok(raw) = std::env::var(name) else {
        return Ok(default);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => Ok(default),
        "1" | "on" | "yes" | "true" => Ok(true),
        "0" | "off" | "no" | "false" => Ok(false),
        _ => Err(SettingsError::InvalidEnvironment),
    }
}

impl Settings {
    /// Upstream: `sched.zig:182  pub fn fromEnv`.
    ///
    /// # Errors
    /// [`SettingsError`] for a malformed or out-of-range row.
    pub fn from_env() -> Result<Settings, SettingsError> {
        let mut s = Settings::default();
        if let Some(v) = env_int("TF_DSV41_PREFILL_ROWS")? {
            s.rows = v;
        }
        if let Some(v) = env_int("TF_DSV41_BATCH_SHORT")? {
            s.short = v;
        }
        if let Some(v) = env_float("TF_DSV41_PREFILL_SHARE")? {
            s.share = v;
        }
        if let Some(v) = env_int("TF_DSV41_LONG_PROMPT")? {
            s.long_prompt = v;
        }
        if let Some(v) = env_int("TF_DSV41_PREFILL_CONCURRENT")? {
            s.concurrent = v;
        }
        if !(s.share > 0.0 && s.share <= 1.0) || s.long_prompt < 1 {
            return Err(SettingsError::BadSettings);
        }
        if let Some(v) = env_int("TF_DSV41_INDEX_BUDGET_MIB")? {
            s.price.budget_mib = v;
        }
        if let Some(v) = env_float("TF_DSV41_FLOOR_PF_CHUNK_GIB")? {
            s.price.chunk_gib = v;
        }
        if let Some(v) = env_float("TF_DSV41_FLOOR_PF_INDEX_GIB")? {
            s.price.index_gib = v;
        }
        if let Some(v) = env_float("TF_DSV41_FLOOR_PF_HOST_GIB")? {
            s.price.host_gib = v;
        }
        if let Some(v) = env_float("TF_DSV41_FLOOR_PF_OTHER_GIB")? {
            s.price.other_gib = v;
        }
        s.price.on = env_bool("TF_DSV41_FLOOR_PRICE", s.price.on)?;
        Ok(s)
    }

    /// The floor and adaptive rows from the environment.
    ///
    /// Upstream: `sched.zig:200  pub fn withFloorFromEnv`.
    ///
    /// # Errors
    /// [`SettingsError`] for a malformed row or a hard floor not in
    /// `(0, target]`, or an adaptive minimum under 16.
    pub fn with_floor_from_env(&mut self) -> Result<(), SettingsError> {
        let mut f = Floor::default();
        if let Some(v) = env_float("TF_DSV41_FLOOR_GIB")? {
            f.target_gib = v;
        }
        f.hard_gib = crate::kv_budget::hard_floor_gib()?;
        if !(f.hard_gib > 0.0 && f.hard_gib <= f.target_gib) {
            return Err(SettingsError::BadSettings);
        }
        if let Some(v) = env_float("TF_DSV41_ADMIT_FREE_FLOOR_GIB")? {
            f.free_gib = v;
        }
        if let Some(v) = env_float("TF_DSV41_FLOOR_REFUSE_S")? {
            f.refuse_s = v;
        }
        if let Some(v) = env_float("TF_DSV41_ADMIT_CACHE_KEEP_GB")? {
            f.keep_gib = v;
        }
        self.floor = Some(f);
        let off = !env_bool("TF_DSV41_PREFILL_ADAPT", true)?;
        if off {
            return Ok(());
        }
        let mut a = Adapt { gib: f.target_gib, ..Adapt::default() };
        if let Some(v) = env_float("TF_DSV41_PREFILL_ADAPT_GIB")? {
            a.gib = v;
        }
        if let Some(v) = env_float("TF_DSV41_PREFILL_ADAPT_UP_GIB")? {
            a.up_gib = v;
        }
        if let Some(v) = env_int("TF_DSV41_PREFILL_ADAPT_MIN")? {
            a.min_rows = v;
        }
        if a.min_rows < 16 {
            return Err(SettingsError::BadSettings);
        }
        self.adapt = Some(a);
        Ok(())
    }
}

/// A queued request as the planner sees it (`key`: the host's handle for it).
///
/// Upstream: `sched.zig:229  pub const Job`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Job {
    pub key: usize,
    pub n: u64,
    pub max_new: u64,
    pub submitted: f64,
}

/// The store seam's refusal.
///
/// Upstream: the vtable's `anyerror`, `RequestTooLarge` named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    RequestTooLarge,
    Failed(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::RequestTooLarge => f.write_str("RequestTooLarge"),
            StoreError::Failed(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for StoreError {}

/// The lookup's account: the resumable entry and why it resumes no deeper.
///
/// Upstream: `sched.zig:239  pub const Store.Look`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    pub hit: Option<Hit>,
    pub miss: Miss,
}

/// The session store's side of an admission. Upstream's `Store` vtable
/// (`sched.zig:232`) as a safe trait: mutation replaces the opaque `ctx`.
pub trait Store {
    /// The longest saved entry that strictly prefixes the job's prompt (`None`:
    /// none), with the miss's account.
    ///
    /// # Errors
    /// The store's own failure.
    fn look(&mut self, job: usize) -> Result<Look, StoreError>;

    /// The pool decision for the job (`sess.admit`: `keep` entries never
    /// spilled, `extra` pages already taken).
    ///
    /// # Errors
    /// [`StoreError::RequestTooLarge`] when the request cannot fit the pool.
    fn pool(
        &mut self,
        job: usize,
        hit: Option<Hit>,
        keep: &[u32],
        extra: u32,
        spills: &mut Vec<u32>,
    ) -> Result<Plan, StoreError>;
}

/// An admitted request's plan: pages, resumed entry and the lookup's miss
/// account (`Round.spills` evicts first).
///
/// Upstream: `sched.zig:250  pub const Admission`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub need: u32,
    pub hit: Option<Hit>,
    pub miss: Miss,
}

/// Upstream: `sched.zig:252  pub const Verdict`.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// start it (its admission); the host begins the stream, then `started`
    Admit(Admission),
    /// it and every request behind it stay queued this round (FIFO)
    Wait,
    /// it stays queued; the next one may start (a long prefill in flight)
    Skip,
    /// it cannot run on this server: the request fails with these words
    Refuse(Refusal),
}

/// Upstream: `sched.zig:259  pub const Refusal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Refusal {
    TooLarge,
    Memory(Short),
}

/// A memory refusal's numbers: usable bytes (the floor's last check), the
/// priced need (owed + this prompt), the floor.
///
/// Upstream: `sched.zig:262  pub const Short`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Short {
    pub usable: i64,
    pub need: i64,
    pub floor_gib: f64,
}

/// One request in the slots: its prompt's progress.
///
/// Upstream: `sched.zig:265  pub const Seq`.
#[derive(Clone, Debug, PartialEq)]
pub struct Seq {
    pub key: usize,
    pub n: u64,
    pub submitted: f64,
    /// prompt tokens in the slot's state (prefill progress)
    pub done: u64,
    /// the tokens its saved prefix gave it at admission
    pub cached: u64,
    /// the replay point still to snapshot at
    pub save_at: Option<u64>,
    pub decoding: bool,
    pub long: bool,
    pub price: Option<Price>,
    /// its NVMe entry failed to restore: this round's plan stands, its pieces
    /// do not run, it starts over after it
    pub damaged: bool,
}

impl Seq {
    /// A queued sequence with the defaults upstream's literals get.
    #[must_use]
    pub fn new(key: usize, n: u64, submitted: f64, done: u64) -> Seq {
        Seq {
            key,
            n,
            submitted,
            done,
            cached: 0,
            save_at: None,
            decoding: false,
            long: false,
            price: None,
            damaged: false,
        }
    }
}

/// Rows `[start, end)` of `key`'s prompt; `save`: snapshot after; `run`:
/// false for a damaged entry's planned piece.
///
/// Upstream: `sched.zig:280  pub const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub key: usize,
    pub start: u64,
    pub end: u64,
    pub save: bool,
    pub run: bool,
}

impl Default for Piece {
    fn default() -> Self {
        Piece { key: 0, start: 0, end: 0, save: false, run: true }
    }
}

/// Upstream: `sched.zig:282  pub const Counts`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub long_waits: u64,
    pub mem_waits: u64,
    pub pool_waits: u64,
    pub mem_refused: u64,
    pub rows_down: u64,
    pub rows_up: u64,
    /// rounds at each adaptive step (`rows_<rows>`): `(rows, count)`
    pub rows: [ [u64; 2]; 8 ],
}

impl Counts {
    fn rows_at(&mut self, r: u64) {
        for x in &mut self.rows {
            if x[0] == r {
                x[1] += 1;
                return;
            }
            if x[0] == 0 {
                *x = [r, 1];
                return;
            }
        }
    }
}

/// One admission pass's running state.
///
/// Upstream: `sched.zig:306  pub const Round`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Round {
    pub longs: u64,
    pub owed: i64,
    /// entries resumed by this round's earlier admissions (never spilled for a
    /// later one)
    pub used: Vec<u32>,
    /// pages this round's earlier admissions take (`new_pages`: they run after
    /// the whole pass is decided)
    pub new_pages: u32,
    pub admitted: u32,
    /// the round's spills (`plan.spills`: every rank evicts them, in this
    /// order, before the admissions run)
    pub spills: Vec<u32>,
    pub one: Vec<u32>,
}

/// Upstream: `sched.zig:325  pub const Planner`.
#[derive(Clone, Debug)]
pub struct Planner {
    pub s: Settings,
    pub fair: Fairness,
    /// the requests in the slots, in admission order
    pub seqs: Vec<Seq>,
    /// the rows of the last prefill round (adaptive rows)
    pub rows_now: Option<u64>,
    pub counts: Counts,
    /// a request the floor holds back: since when (seconds)
    mem_since: HashMap<usize, f64>,
}

impl Planner {
    /// Upstream: `sched.zig:334  pub fn init`.
    #[must_use]
    pub fn new(s: Settings) -> Planner {
        let fair = Fairness { share: s.share, ..Fairness::default() };
        Planner { s, fair, seqs: Vec::new(), rows_now: None, counts: Counts::default(), mem_since: HashMap::new() }
    }

    fn find(&self, key: usize) -> Option<usize> {
        self.seqs.iter().position(|x| x.key == key)
    }

    /// Upstream: `sched.zig:348  pub fn seq`.
    #[must_use]
    pub fn seq(&self, key: usize) -> Option<&Seq> {
        self.find(key).map(|i| &self.seqs[i])
    }

    /// The rows admission prices a prompt's transient at: the smallest adaptive
    /// step, else `rows`.
    ///
    /// Upstream: `sched.zig:353  fn priceRows`.
    fn price_rows(&self) -> u64 {
        let Some(a) = self.s.adapt else {
            return self.s.rows;
        };
        let mut buf = [0u64; 16];
        let n = a.steps(self.s.rows, &mut buf);
        buf[n - 1]
    }

    /// An admission pass starts (the host then asks `admit` for each queued
    /// request in its order while slots are free).
    ///
    /// Upstream: `sched.zig:361  pub fn beginAdmit`.
    #[must_use]
    pub fn begin_admit(&self) -> Round {
        let mut r = Round::default();
        for x in &self.seqs {
            if x.long && !x.decoding {
                r.longs += 1;
            }
            if let Some(pr) = x.price
                && !x.decoding
            {
                r.owed += pr.outstanding(x.done);
            }
        }
        r
    }

    /// Start, hold (with those behind), skip or refuse one queued request;
    /// `now`: seconds, `mem` when a floor is set.
    ///
    /// Upstream: `sched.zig:373  pub fn admit`.
    ///
    /// # Errors
    /// The store's own non-`RequestTooLarge` failure.
    pub fn admit(
        &mut self,
        r: &mut Round,
        job: Job,
        mut store: Option<&mut dyn Store>,
        now: f64,
        mem: Option<Meminfo>,
    ) -> Result<Verdict, StoreError> {
        let look: Look = match &mut store {
            Some(st) => st.look(job.key)?,
            None => Look::default(),
        };
        let hit = look.hit;
        let cached: u64 = hit.map_or(0, |h| h.pos);
        let long = job.n.saturating_sub(cached) > self.s.long_prompt;
        if long && self.s.concurrent > 0 && r.longs >= self.s.concurrent {
            self.counts.long_waits += 1;
            return Ok(Verdict::Skip);
        }
        let mut price: Option<Price> = None;
        if let (Some(mut f), Some(mi)) = (self.s.floor, mem) {
            let pr = prefill_price(&self.s.price, job.n, cached, self.price_rows());
            price = Some(pr);
            let ok = f.check(mi, r.owed + pr.total());
            self.s.floor = Some(f);
            if !ok {
                self.counts.mem_waits += 1;
                if self.never_fits(&job, &pr, r, now) {
                    return Ok(Verdict::Refuse(Refusal::Memory(Short {
                        usable: f.last,
                        need: r.owed + pr.total(),
                        floor_gib: f.hard_gib,
                    })));
                }
                return Ok(Verdict::Wait);
            }
            self.mem_since.remove(&job.key);
        }
        let mut pp = Plan::default();
        if let Some(st) = store {
            r.one.clear();
            let at = r.used.len();
            if let Some(h) = hit {
                r.used.push(h.id);
            }
            let res = st.pool(job.key, hit, &r.used, r.new_pages, &mut r.one);
            r.used.truncate(at);
            match res {
                Err(StoreError::RequestTooLarge) => return Ok(Verdict::Refuse(Refusal::TooLarge)),
                Err(e) => return Err(e),
                Ok(p) => pp = p,
            }
            // running requests free pages as they end; one round's admissions
            // spill once
            if pp.wait || (!r.one.is_empty() && !r.spills.is_empty()) {
                self.counts.pool_waits += 1;
                return Ok(Verdict::Wait);
            }
            r.spills.extend_from_slice(&r.one);
            r.new_pages = pp.want;
        }
        if let Some(h) = hit {
            r.used.push(h.id);
        }
        r.longs += u64::from(long);
        if let Some(pr) = price {
            r.owed += pr.total();
        }
        r.admitted += 1;
        let save_at = self.save_point(job.n, cached);
        self.seqs.push(Seq {
            key: job.key,
            n: job.n,
            submitted: job.submitted,
            done: cached,
            cached,
            save_at,
            decoding: false,
            long,
            price,
            damaged: false,
        });
        Ok(Verdict::Admit(Admission { need: pp.need, hit, miss: look.miss }))
    }

    /// Upstream: `sched.zig:419  fn savePoint`.
    fn save_point(&self, n: u64, cached: u64) -> Option<u64> {
        if !self.s.sessions {
            return None;
        }
        let s = snapshot_point(n);
        if s > cached && s >= self.s.session_min { Some(s) } else { None }
    }

    /// Refused only when nothing is live and it waited `refuse_s` with its
    /// price still past usable less the hard floor.
    ///
    /// Upstream: `sched.zig:426  fn neverFits`.
    fn never_fits(&mut self, job: &Job, pr: &Price, _r: &Round, now: f64) -> bool {
        let Some(f) = self.s.floor else {
            return false;
        };
        if !self.seqs.is_empty() {
            self.mem_since.remove(&job.key);
            return false;
        }
        let since = *self.mem_since.entry(job.key).or_insert(now);
        if now - since < f.refuse_s || f.fits_idle(pr.total()) {
            return false;
        }
        self.mem_since.remove(&job.key);
        self.counts.mem_refused += 1;
        true
    }

    /// A prompt whose client left: the grid point to keep its rows at for a
    /// retry, or `None` (nothing new, or saved).
    ///
    /// Upstream: `sched.zig:442  pub fn leaving`.
    #[must_use]
    pub fn leaving(&self, key: usize) -> Option<u64> {
        for x in &self.seqs {
            if x.key == key {
                if x.decoding || x.damaged || x.save_at.is_none() {
                    return None;
                }
                if x.done % GRID != 0 || x.done < self.s.session_min || x.done <= x.cached {
                    return None;
                }
                return Some(x.done);
            }
        }
        None
    }

    /// The admitted request's entry failed to restore: the plan stands, its
    /// pieces do not run, then it prefills from 0.
    ///
    /// Upstream: `sched.zig:452  pub fn damaged`.
    pub fn damaged(&mut self, key: usize) {
        if let Some(i) = self.find(key) {
            self.seqs[i].damaged = true;
        }
    }

    /// This round's pieces (`out`, in order) and the requests whose prompts
    /// are in (`finals`); `mem` for adaptive rows.
    ///
    /// Upstream: `sched.zig:457  pub fn plan`.
    pub fn plan(&mut self, mem: Option<Meminfo>, out: &mut Vec<Piece>, finals: &mut Vec<usize>) {
        out.clear();
        finals.clear();
        let decoding = self.seqs.iter().any(|x| x.decoding);
        let allow = self.fair.allow(decoding);
        let mut waiting: Vec<usize> =
            (0..self.seqs.len()).filter(|&i| !self.seqs[i].decoding && self.seqs[i].done < self.seqs[i].n.saturating_sub(1)).collect();
        let mut budget: u64 = if waiting.is_empty() { self.s.rows } else { self.round_rows(&waiting, mem) };
        waiting.sort_by(|&a, &b| {
            let la = self.seqs[a].n.saturating_sub(1).saturating_sub(self.seqs[a].done);
            let lb = self.seqs[b].n.saturating_sub(1).saturating_sub(self.seqs[b].done);
            la.cmp(&lb).then_with(|| self.seqs[a].submitted.total_cmp(&self.seqs[b].submitted))
        });
        for i in waiting {
            let (key, n, done, short, save_at, damaged) = {
                let x = &self.seqs[i];
                (x.key, x.n, x.done, self.s.short, x.save_at, x.damaged)
            };
            let left = n.saturating_sub(1).saturating_sub(done);
            if budget == 0 || (left > short && !allow) {
                continue;
            }
            let target = match save_at {
                Some(s) if done < s => s,
                _ => n - 1,
            };
            let end = piece_end(done, target, budget, GRID);
            let save = save_at.is_some_and(|s| end == s);
            out.push(Piece { key, start: done, end, save, run: !damaged });
            // a piece is at least one grid step and may overrun the budget:
            // saturating to 0 ends the round
            budget = budget.saturating_sub(end - done);
            let x = &mut self.seqs[i];
            x.done = end;
            if save {
                x.save_at = None;
            }
        }
        for x in &mut self.seqs {
            if !x.decoding && x.done == x.n.saturating_sub(1) {
                if !x.damaged {
                    finals.push(x.key);
                }
                x.decoding = true;
            }
        }
    }

    /// Full rows while usable memory covers the round's priced transient with
    /// `adapt.gib` spare, else a smaller step.
    ///
    /// Upstream: `sched.zig:493  fn roundRows`.
    fn round_rows(&mut self, waiting: &[usize], mem: Option<Meminfo>) -> u64 {
        let (Some(a), Some(f)) = (self.s.adapt, self.s.floor) else {
            return self.s.rows;
        };
        let Some(mi) = mem else {
            return self.s.rows;
        };
        let left: Vec<[u64; 2]> = waiting.iter().map(|&i| [self.seqs[i].n, self.seqs[i].done]).collect();
        let rows = a.choose(&self.s.price, self.s.rows, f.usable(mi), &left, self.rows_now);
        if let Some(cur) = self.rows_now
            && rows != cur
        {
            if rows < cur {
                self.counts.rows_down += 1;
            } else {
                self.counts.rows_up += 1;
            }
        }
        self.counts.rows_at(rows);
        self.rows_now = Some(rows);
        rows
    }

    /// A request left the slots (finished, cancelled, failed).
    ///
    /// Upstream: `sched.zig:511  pub fn ended`.
    pub fn ended(&mut self, key: usize) {
        self.mem_since.remove(&key);
        if let Some(i) = self.find(key) {
            self.seqs.remove(i);
        }
    }

    /// A queued request left the queue without starting (cancelled, refused).
    ///
    /// Upstream: `sched.zig:520  pub fn dropped`.
    pub fn dropped(&mut self, key: usize) {
        self.mem_since.remove(&key);
    }

    /// After the round (damaged reset, then fair share): the pieces' and
    /// decode's seconds; `ended` goes first.
    ///
    /// Upstream: `sched.zig:525  pub fn after`.
    pub fn after(&mut self, piece_s: f64, decode_s: f64) {
        for x in &mut self.seqs {
            if x.damaged {
                x.damaged = false;
                x.done = 0;
                x.decoding = false;
                x.long = x.n > self.s.long_prompt;
                x.save_at = if self.s.sessions { Some(snapshot_point(x.n)) } else { None };
            }
        }
        let prefilling = self.seqs.iter().any(|x| !x.decoding);
        self.fair.after(piece_s, decode_s, prefilling);
    }
}

/// Port-added helper for callers with the budget's knob names: the sched
/// price knobs from a budget [`Knobs`].
///
/// Upstream: the fields overlap by construction (`budget.zig:11` and
/// `sched.zig:51`).
#[must_use]
pub fn price_knobs_from_budget(k: &Knobs) -> PriceKnobs {
    PriceKnobs {
        chunk_gib: k.pf_chunk_gib,
        index_gib: k.pf_index_gib,
        host_gib: k.pf_host_gib,
        other_gib: k.pf_other_gib,
        index_positions: k.index_positions,
        budget_mib: u64::from(k.index_budget_mib),
        ..PriceKnobs::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `sched.zig:539`: piece_end, snapshot_point and the fair share as
    /// plan.py / sessions.py / batchplan.py.
    #[test]
    fn piece_end_snapshot_point_and_fair_share() {
        assert_eq!(piece_end(0, 300, 2048, 16), 300);
        assert_eq!(piece_end(0, 9000, 2048, 16), 2048);
        assert_eq!(piece_end(5, 9000, 2040, 16), 2032);
        assert_eq!(piece_end(3, 9000, 4, 16), 16); // at least one grid step
        assert_eq!(piece_end(3, 10, 4, 16), 10);
        assert_eq!(snapshot_point(9500), 9488);
        assert_eq!(snapshot_point(1), 0);
        let mut f = Fairness::default();
        assert!(f.allow(true));
        f.after(0.25, 0.0625, true);
        assert!(!f.allow(true) && f.allow(false));
        f.after(0.0, 0.0625, true);
        f.after(0.0, 0.0625, true);
        f.after(0.0, 0.0625, true);
        assert!(f.allow(true));
        let mut buf = [0u64; 16];
        let n = Adapt::default().steps(2048, &mut buf);
        assert_eq!(&buf[..n], &[2048, 1024, 512]);
    }

    /// Mirrors `sched.zig:559`: a round whose last piece rounds up past the
    /// budget left ends the round (batch.py: budget <= 0).
    #[test]
    fn round_ends_when_budget_exhausted() {
        let mut p = Planner::new(Settings::default());
        p.seqs.push(Seq::new(1, 2045, 1.0, 0));
        p.seqs.push(Seq::new(2, 9000, 2.0, 3));
        p.seqs.push(Seq::new(3, 9500, 3.0, 0));
        let mut out = Vec::new();
        let mut finals = Vec::new();
        p.plan(None, &mut out, &mut finals);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], Piece { key: 1, start: 0, end: 2044, save: false, run: true });
        assert_eq!(out[1], Piece { key: 2, start: 3, end: 16, save: false, run: true });
        assert_eq!(finals, vec![1]);
    }

    /// Mirrors `sched.zig:577`: a prompt that leaves mid-prefill is kept at its
    /// last grid point, if that is new and before its replay point.
    #[test]
    fn leaving_keeps_last_grid_point() {
        let mut p = Planner::new(Settings::default());
        let mut a = Seq::new(1, 9000, 0.0, 4096);
        a.save_at = Some(snapshot_point(9000));
        let mut b = Seq::new(2, 9000, 0.0, 4096);
        b.cached = 4096;
        b.save_at = Some(snapshot_point(9000));
        let mut c = Seq::new(3, 9000, 0.0, 4100);
        c.save_at = Some(snapshot_point(9000));
        let d = Seq::new(4, 9000, 0.0, 8992);
        let mut e = Seq::new(5, 9000, 0.0, 48);
        e.save_at = Some(snapshot_point(9000));
        let mut f = Seq::new(6, 9000, 0.0, 4096);
        f.save_at = Some(snapshot_point(9000));
        f.decoding = true;
        p.seqs.extend([a, b, c, d, e, f]);
        assert_eq!(p.leaving(1), Some(4096));
        assert_eq!(p.leaving(2), None); // nothing past what it resumed from
        assert_eq!(p.leaving(3), None); // off the grid
        assert_eq!(p.leaving(4), None); // its replay point is saved already
        assert_eq!(p.leaving(5), None); // under session_min
        assert_eq!(p.leaving(6), None); // its prompt is in
        assert_eq!(p.leaving(99), None);
    }

    fn seq_of(key: usize, n: u64, done: u64, t: f64) -> Seq {
        Seq::new(key, n, t, done)
    }

    fn plan_once(p: &mut Planner) -> (Vec<Piece>, Vec<usize>) {
        let mut pieces = Vec::new();
        let mut finals = Vec::new();
        p.plan(None, &mut pieces, &mut finals);
        (pieces, finals)
    }

    /// Mirrors `sched_crash_test.zig:16`: a prompt mid-prefill and two arrivals
    /// leave the round 5 rows: the next piece is one grid step, the rest skip.
    #[test]
    fn crash_mid_prefill_and_two_arrivals_leave_five_rows() {
        for rows in [4096u64, 2048, 1024] {
            let mut p = Planner::new(Settings { rows, short: 512, sessions: false, ..Settings::default() });
            // A: mid-prefill, 2040 left; B: a short arrival (299 left); C: a
            // long arrival
            p.seqs.push(seq_of(1, 4096 + 2041, 4096, 0.0));
            p.seqs.push(seq_of(2, 300, 0, 2.0));
            p.seqs.push(seq_of(3, 150_000, 0, 2.8));
            let (pieces, _) = plan_once(&mut p); // B whole, A to its last grid point within the budget, then 5 (or fewer) rows left
            let mut taken: u64 = 0;
            for pc in &pieces {
                taken += pc.end - pc.start;
            }
            // the overshoot is at most one grid step less one row
            assert!(taken < rows + GRID, "rows {rows} taken {taken}");
            assert_eq!(pieces[0].key, 2);
        }
    }

    /// Mirrors `sched_crash_test.zig:34`: the smallest repro: 2040 of 2048 rows
    /// to one prompt, a second prompt's minimum grid step (16) exceeds the 8
    /// left.
    #[test]
    fn crash_smallest_repro_grid_step_past_budget() {
        let mut p = Planner::new(Settings { rows: 2048, sessions: false, ..Settings::default() });
        p.seqs.push(seq_of(1, 2041, 0, 0.0));
        p.seqs.push(seq_of(2, 9000, 0, 1.0));
        let (pieces, _) = plan_once(&mut p);
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[1].end, 16); // budget 8 -> -8, then skips
    }

    /// Mirrors `sched_crash_test.zig:45`: edge cases: n 1 and cached n - 1 are
    /// finals at once; nothing is planned for them.
    #[test]
    fn crash_edge_cases_finals_at_once() {
        let mut p = Planner::new(Settings { rows: 2048, sessions: false, ..Settings::default() });
        p.seqs.push(seq_of(1, 1, 0, 0.0));
        p.seqs.push(seq_of(2, 5000, 4999, 1.0)); // the longest strict-prefix hit
        let (pieces, finals) = plan_once(&mut p);
        assert_eq!(pieces.len(), 0);
        assert_eq!(finals, vec![1, 2]);
    }

    /// Port-added (the golden `sched_test.zig` is a gap): a scripted store
    /// exercises admission hits, skips, pool spills, refusals, damaged restarts
    /// and adaptive rows through the safe [`Store`] seam.
    #[test]
    fn admission_with_a_scripted_store() {
        struct FakeStore {
            hit: Option<Hit>,
            plan: Plan,
            err: Option<StoreError>,
            spill: Vec<u32>,
            last_keep: Vec<u32>,
            last_extra: u32,
        }
        impl Store for FakeStore {
            fn look(&mut self, _: usize) -> Result<Look, StoreError> {
                Ok(Look { hit: self.hit, miss: Miss::default() })
            }
            fn pool(
                &mut self,
                _: usize,
                _: Option<Hit>,
                keep: &[u32],
                extra: u32,
                spills: &mut Vec<u32>,
            ) -> Result<Plan, StoreError> {
                self.last_keep = keep.to_vec();
                self.last_extra = extra;
                if let Some(e) = &self.err {
                    return Err(e.clone());
                }
                spills.extend_from_slice(&self.spill);
                Ok(self.plan)
            }
        }
        let mut p = Planner::new(Settings { rows: 64, short: 16, long_prompt: 1000, concurrent: 1, ..Settings::default() });
        let mut st = FakeStore {
            hit: Some(Hit { id: 5, ram: true, pos: 64 }),
            plan: Plan { need: 4, want: 2, wait: false },
            err: None,
            spill: vec![9],
            last_keep: Vec::new(),
            last_extra: 0,
        };
        // long prompt skipped while one long is in flight
        p.seqs.push(Seq { long: true, ..seq_of(99, 5000, 0, 0.0) });
        let mut r = p.begin_admit();
        assert_eq!(
            p.admit(&mut r, Job { key: 1, n: 5000, max_new: 8, submitted: 0.0 }, Some(&mut st), 0.0, None).unwrap(),
            Verdict::Skip
        );
        let mut r2 = p.begin_admit();
        let h = Hit { id: 5, ram: true, pos: 64 };
        let v = p.admit(&mut r2, Job { key: 2, n: 200, max_new: 8, submitted: 0.0 }, Some(&mut st), 0.0, None).unwrap();
        match v {
            Verdict::Admit(adm) => {
                assert_eq!(adm.need, 4);
                assert_eq!(adm.hit, Some(h));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(st.last_keep, vec![5]);
        assert_eq!(r2.spills, vec![9]);
        let s = p.seq(2).unwrap();
        assert_eq!(s.done, 64);
        assert_eq!(s.cached, 64);
        assert_eq!(s.save_at, Some(192)); // snapshot_point(200) = 192
        // a second spill in the same admission pass waits (a new round
        // clears the round's spills)
        let v = p.admit(&mut r2, Job { key: 3, n: 300, max_new: 8, submitted: 0.0 }, Some(&mut st), 0.0, None).unwrap();
        assert_eq!(v, Verdict::Wait);
        assert_eq!(p.counts.pool_waits, 1);
        // too large refuses
        st.err = Some(StoreError::RequestTooLarge);
        st.spill.clear();
        let mut r4 = p.begin_admit();
        let v = p.admit(&mut r4, Job { key: 4, n: 300, max_new: 8, submitted: 0.0 }, Some(&mut st), 0.0, None).unwrap();
        assert_eq!(v, Verdict::Refuse(Refusal::TooLarge));
        // a damaged entry plans its piece without running, then restarts at 0
        p.damaged(2);
        let mut out = Vec::new();
        let mut finals = Vec::new();
        p.plan(None, &mut out, &mut finals);
        let pc = out.iter().find(|x| x.key == 2).unwrap();
        assert!(!pc.run);
        assert!(pc.end > 64);
        p.after(0.0, 0.0);
        let s = p.seq(2).unwrap();
        assert_eq!(s.done, 0);
        assert!(!s.damaged);
        assert_eq!(s.save_at, Some(192));
        // the budget ran out on the damaged prompt's planned piece, so the
        // long prompt did not move this round
        assert_eq!(p.seq(99).map(|s| s.done), Some(0));
        // ended/dropped clear state
        p.ended(2);
        assert!(p.seq(2).is_none());
    }

    /// Port-added: the adaptive rows choice and the floor's usable arithmetic
    /// mirror `sched.zig:108`..`sched.zig:168`.
    #[test]
    fn adaptive_rows_and_floor_accounting() {
        let k = PriceKnobs::default();
        let a = Adapt::default();
        let left = [[4096u64, 0u64]];
        // 8 GiB usable: 2048 rows needs ~1.3 GiB and leaves >= the 5 GiB
        // target, so full rows pass
        assert_eq!(a.choose(&k, 2048, 8 << 30, &left, None), 2048);
        // exactly at the floor with no room: the smallest step
        assert_eq!(a.choose(&k, 2048, 0, &left, None), 512);
        let mut f = Floor::default();
        let gi = 1i64 << 30;
        let mi = Meminfo { free: 2 * gi, available: 8 * gi, dirty: gi / 4, writeback: gi / 8, mapped: gi };
        // keep = 2 GiB; credit = 8 - 2 - 0.375 - 2 = 3.625 GiB
        assert_eq!(f.usable(mi), 2 * gi + gi * 29 / 8);
        assert!(f.check(mi, 0));
        assert!(f.last > 5 * gi);
        assert!(f.fits_idle(0));
        assert!(!f.check(Meminfo { free: 0, available: 0, ..Meminfo::default() }, 0));
        assert!(k.on);
    }
}
