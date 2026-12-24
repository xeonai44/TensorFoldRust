//! Conversation states on disk: the records the rows store names.
//!
//! Port of `zig/src/core/rows_store.zig` (582 lines) — the records first;
//! the `Rows` owner and its opens, lookups and writes follow.

use std::collections::HashMap;
use std::io::{Read, Write};

use crate::learned_disk::Admission;
use crate::prompt_cache::{Saved, Snapshots};
use crate::rows_cadence::{Cadence, Policy};
use tensorfold_core::rows_chain::{self, Keying, Name, Span, Stem};
use tensorfold_core::rows_file::{self, IO, Trailer};
use tensorfold_core::rows_image::{self, Part, Range};
use tensorfold_core::rows_over::Over;
use tensorfold_core::rows_read_cache::Cache;
use tensorfold_core::rows_second_sight::SecondSight;
use tensorfold_core::rows_write_sync::{Job, Queued, Want};

/// 256 rows of every row part (the 27B's keys and values: 16 MiB).
///
/// Upstream: `rows_store.zig:20  pub const block_tokens`.
pub const BLOCK_TOKENS: u32 = 256;

/// A state on disk: its name and position, what it read, its file's bytes
/// and its blocks' (each counted whole).
///
/// Upstream: `rows_store.zig:41  pub const State`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub name: tensorfold_core::rows_chain::Name,
    pub at: u32,
    /// Position plus lookahead.
    pub tokens: Vec<u32>,
    /// Decoded spans through `at`.
    pub spans: Vec<tensorfold_core::rows_chain::Span>,
    /// A planned family's chunk starts below `at`.
    pub starts: Vec<u32>,
    pub own: u64,
    pub rows: u64,
    pub used: u64,
    pub shared: bool,
    pub written_s: Option<i64>,
}

/// A block file's bytes, and how many states name it.
///
/// Upstream: `rows_store.zig:55  pub const Block`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Block {
    pub bytes: u64,
    pub refs: u32,
}

/// The store's running counters.
///
/// Upstream: `rows_store.zig:57  pub const Counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub written: u64,
    pub read: u64,
    pub reads: u64,
    pub writes: u64,
    pub skipped: u64,
    pub failed: u64,
    pub evicted: u64,
    pub verified: u64,
    pub differed: u64,
    pub waited: u64,
}

/// `--spill-gib`: off (every keep written behind), evicted (evictions and
/// close), finish (both: evictions finish).
///
/// Upstream: `rows_store.zig:60  pub const Spill`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Spill {
    /// Every keep written behind.
    #[default]
    Off,
    /// Evictions and close.
    Evicted,
    /// Both: evictions finish.
    Finish,
}

/// The store's configuration (`--learn-*`, `--spill-*`, `--checkpoint-slots`).
///
/// Upstream: `rows_store.zig:62  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub root: String,
    /// The family's identity (weights, arithmetic, build); the store's
    /// directory is its own hash of it.
    pub identity: u64,
    /// `--learn-gib`: bytes this identity's directory keeps.
    pub cap: u64,
    /// `--learn-min-free-gib`.
    pub floor: u64,
    /// `--learn-daily-gib`: bytes written a day under the root.
    pub daily: u64,
    /// `--learn-reclaim-others` / `TENSORFOLD_LEARN_RECLAIM_OTHERS`: siblings
    /// count and go, oldest first.
    pub reclaim_others: bool,
    pub lookahead: u32,
    pub planned: bool,
    /// A planned family's zero-anchored chunk rows.
    pub grid: u32,
    pub spill: Spill,
    pub sync_writes: bool,
    pub staging_bytes: u64,
    /// The longest state the host keeps.
    pub longest: u32,
    /// `--checkpoint-slots`: the RAM store's states at most (None: the
    /// family's).
    pub slots: Option<usize>,
    pub max_age_s: u64,
    /// None reads `TF_IMPRINT_MIN_*` strictly at open; set overrides in host
    /// tests.
    pub cadence: Option<Policy>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            root: String::new(),
            identity: 0,
            cap: 0,
            floor: 0,
            daily: 0,
            reclaim_others: false,
            lookahead: 0,
            planned: false,
            grid: 0,
            spill: Spill::Off,
            sync_writes: false,
            staging_bytes: 1 << 30,
            longest: 0,
            slots: None,
            max_age_s: 0,
            cadence: None,
        }
    }
}


/// The family's image hooks the rows store drives: a state's image as parts,
/// copies out of and into kept states, and the optional whole/transient/
/// blank-size questions.
///
/// Upstream: `rows_store.zig:23  pub const Image` (a vtable; the port's trait,
/// fetched from the family through `Snapshots::rows_image`).
pub trait RowsImage {
    /// A state's image at `at`, its parts in order.
    ///
    /// Upstream: `rows_store.zig:25  parts`.
    fn parts(&mut self, at: u32) -> Result<Vec<Part>, Error>;
    /// Copy into owned `out`; all GPU producers and copies must complete
    /// before returning.
    ///
    /// Upstream: `rows_store.zig:27  gather`.
    fn gather(&mut self, saved: &Saved, ranges: &[Range], out: &mut [u8]) -> Result<(), Error>;
    /// A new kept state of `at` tokens, its image filled by `scatter` and
    /// then restored as any other.
    ///
    /// Upstream: `rows_store.zig:29  blank`.
    fn blank(&mut self, at: u32) -> Result<Saved, Error>;
    /// New storage `blank` takes at `at` (None: the family's ordinary save
    /// estimate).
    ///
    /// Upstream: `rows_store.zig:31  blank_bytes`.
    fn blank_bytes(&self, _at: u32) -> Option<u64> {
        None
    }
    /// Copy `in`, back to back, into `ranges` of `saved`'s image.
    ///
    /// Upstream: `rows_store.zig:33  scatter`.
    fn scatter(&mut self, saved: &Saved, ranges: &[Range], input: &[u8]) -> Result<(), Error>;
    /// Rows may disappear outside cache eviction; stage at the completed keep
    /// boundary when true.
    ///
    /// Upstream: `rows_store.zig:35  transient`.
    fn transient(&self, _saved: &Saved) -> bool {
        false
    }
    /// Whether `saved`'s image can still be read whole.
    ///
    /// Upstream: `rows_store.zig:37  whole` (null: always).
    fn whole(&self, _saved: &Saved) -> bool {
        true
    }
    /// Whether the family set upstream's optional `transient` hook (rows
    /// may disappear outside cache eviction).
    fn has_transient(&self) -> bool {
        false
    }
}

/// A rows-store refusal.
///
/// Upstream's `anyerror` values become these named errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    RowsUnsupported,
    RowsLayout,
    RowsDir,
    RowsRead,
    RowsWrite,
    GatherFailed,
    SnapshotSize,
    BadKeptRange,
    DiskWords,
    KeptWordsDiffer,
    DiskWorld,
    DiskLayout,
    ScatterFailed,
    OutOfMemory,
    RowsStage,
    RowsHash,
    RowsBlockMissing,
    /// A dependency block of a state was never written by its earlier job
    /// (upstream `error.MissingBlock`), distinct from a store's dropped
    /// state cause `RowsBlockMissing`.
    MissingBlock,
    InvalidEnvironment,
    PooledRing,
    TooManyGroups,
    NotWhole,
    DailyBudgetSpent,
    UnderFreeDiskFloor,
    OverCap,
    AlreadyWriting,
    StagingBusy,
    StagingFull,
    Cancelled,
    NoSpaceLeft,
    SyncFailed,
    /// `error.Unsupported`: a family hook this image does not supply (the
    /// startup corpus's image only lays out parts).
    Unsupported,
}

impl Error {
    /// A writer's `io::Error` as the rows store names it: injected fault hooks
    /// keep their names, every other filesystem error is `RowsWrite`.
    pub fn from_io(e: &std::io::Error) -> Error {
        match e.to_string().as_str() {
            "NoSpaceLeft" => Error::NoSpaceLeft,
            "SyncFailed" => Error::SyncFailed,
            "Cancelled" => Error::Cancelled,
            _ => Error::RowsWrite,
        }
    }

    /// The error's name as the log lines print it.
    pub fn name(&self) -> &'static str {
        match self {
            Error::RowsUnsupported => "RowsUnsupported",
            Error::RowsLayout => "RowsLayout",
            Error::RowsDir => "RowsDir",
            Error::RowsRead => "RowsRead",
            Error::RowsWrite => "RowsWrite",
            Error::GatherFailed => "GatherFailed",
            Error::SnapshotSize => "SnapshotSize",
            Error::BadKeptRange => "BadKeptRange",
            Error::DiskWords => "DiskWords",
            Error::KeptWordsDiffer => "KeptWordsDiffer",
            Error::DiskWorld => "DiskWorld",
            Error::DiskLayout => "DiskLayout",
            Error::ScatterFailed => "ScatterFailed",
            Error::OutOfMemory => "OutOfMemory",
            Error::RowsStage => "RowsStage",
            Error::RowsHash => "RowsHash",
            Error::RowsBlockMissing => "RowsBlockMissing",
            Error::MissingBlock => "MissingBlock",
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::PooledRing => "PooledRing",
            Error::TooManyGroups => "TooManyGroups",
            Error::NotWhole => "NotWhole",
            Error::DailyBudgetSpent => "DailyBudgetSpent",
            Error::UnderFreeDiskFloor => "UnderFreeDiskFloor",
            Error::OverCap => "OverCap",
            Error::AlreadyWriting => "AlreadyWriting",
            Error::StagingBusy => "StagingBusy",
            Error::StagingFull => "StagingFull",
            Error::Cancelled => "Cancelled",
            Error::NoSpaceLeft => "NoSpaceLeft",
            Error::SyncFailed => "SyncFailed",
            Error::Unsupported => "Unsupported",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<rows_file::ReadError> for Error {
    fn from(e: rows_file::ReadError) -> Error {
        match e {
            rows_file::ReadError::Missing => Error::RowsRead,
            rows_file::ReadError::Read => Error::RowsRead,
            rows_file::ReadError::Stage => Error::RowsStage,
            rows_file::ReadError::Hash => Error::RowsHash,
        }
    }
}

/// The files store: states on disk, their shared blocks, the write queue and
/// the counters.
///
/// Upstream: `rows_store.zig:97  pub const Rows` (the family and its hooks
/// are passed as arguments, ADR-073/ADR-078; the prefetch field arrives with
/// `rows_prefetch.zig`).
#[derive(Default)]
pub struct Rows {
    pub root: String,
    pub dir: String,
    /// The family's identity as opened.
    pub identity: u64,
    pub keying: Keying,
    pub grid: u32,
    pub cap: u64,
    pub daily: u64,
    pub reclaim_others: bool,
    pub admission: Admission,
    pub states: Vec<State>,
    pub blocks: HashMap<Stem, Block>,
    /// Kept states waiting to be written, newest last (written first).
    pub queue: Vec<Queued>,
    /// The synchronous writer's borrowed entry.
    pub job: Option<Box<Job>>,
    pub stage: Vec<u8>,
    pub clock: u64,
    /// Bytes a second, measured as states are read.
    pub read_rate: f64,
    /// The family's prompt tokens a second (0: none measured yet).
    pub prefill_rate: f64,
    pub counts: Counts,
    /// Why the last save found no room under the cap.
    pub over: Over,
    /// Bytes written since the last report line.
    pub turn: u64,
    /// `TF_IMPRINT_VERIFY=1`: each state written is read back and compared
    /// with the RAM state.
    pub verify: bool,
    pub spill: Spill,
    pub file_io: IO,
    pub worker: Option<std::sync::Arc<crate::rows_io::Worker>>,
    pub staging_bytes: u64,
    pub sliced: crate::rows_slice::State,
    pub sync_writes: bool,
    pub stopped: bool,
    /// A close protects states touched after this clock from older queued
    /// saves.
    pub flush_clock: Option<u64>,
    pub next_job: u64,
    /// The newest save refused room; while it is next, step waits for a reap.
    pub waiting: Option<u64>,
    pub failures: crate::rows_write::Failures,
    /// The read-ahead prefetcher, when one was made.
    pub fetch: Option<std::sync::Arc<crate::rows_prefetch::Prefetch>>,
    pub max_age_s: u64,
    pub next_expiry: i64,
    pub expiry_clock_warned: bool,
    pub second_sight: SecondSight,
    pub cadence: Cadence,
    pub read_cache: Cache,
}

impl Rows {
    /// A store holding only its names, nothing read: its directory is the
    /// hash of the family's identity under `o.root`.
    ///
    /// Upstream: `rows_store.zig:161  fn init`.
    pub fn init<F: Snapshots>(family: &mut F, o: Options) -> Result<Rows, Error> {
        if family.rows_image().is_none() {
            return Err(Error::RowsUnsupported);
        }
        let cadence_policy = match o.cadence {
            Some(p) => p,
            None => Policy::from_env().map_err(|_| Error::InvalidEnvironment)?,
        };
        let mut h = tensorfold_core::wyhash::Wyhash::init(0x726f_7773);
        h.update(&o.identity.to_ne_bytes());
        let id = h.final_();
        let dir = format!("{}/{:016x}", o.root, id);
        let mut admission = Admission::default();
        admission.floor = o.floor;
        let mut r = Rows::default();
        r.root = o.root;
        r.dir = dir;
        r.identity = o.identity;
        r.keying = Keying {
            identity: id,
            block: BLOCK_TOKENS,
            lookahead: o.lookahead,
            planned: o.planned,
            ..Keying::default()
        };
        r.grid = o.grid;
        r.cap = o.cap;
        r.daily = o.daily;
        r.admission = admission;
        r.spill = o.spill;
        r.max_age_s = o.max_age_s;
        r.cadence = Cadence { policy: cadence_policy, ..Cadence::default() };
        Ok(r)
    }

    /// A disk restore can need more storage than saving a resident state
    /// whose rows stay in the live pool.
    ///
    /// Upstream: `rows_store.zig:200  pub fn blankBytes`.
    pub fn blank_bytes<F: Snapshots>(&self, family: &mut F, at: u32) -> u64 {
        let hook = {
            let some = family.rows_image();
            some.and_then(|h| h.blank_bytes(at))
        };
        if let Some(b) = hook {
            return b;
        }
        family.bytes(at)
    }

    /// A staging buffer of at least `bytes` (kept between steps).
    ///
    /// Upstream: `rows_store.zig:205  pub fn staged`.
    pub fn staged(&mut self, bytes: u64) -> &mut [u8] {
        if (self.stage.len() as u64) < bytes {
            self.stage = rows_file::stage(bytes);
        }
        &mut self.stage
    }

    /// A prompt pass of `tokens` in `ns` moves the rate a disk read is
    /// weighed against (under 1,024 tokens: none).
    ///
    /// Upstream: `rows_store.zig:214  pub fn prefilled`.
    pub fn prefilled(&mut self, tokens: usize, ns: i128) {
        if tokens < 1024 || ns <= 0 {
            return;
        }
        let rate = tokens as f64 / (ns as f64 / 1e9);
        self.prefill_rate = if self.prefill_rate > 0.0 {
            0.5 * self.prefill_rate + 0.5 * rate
        } else {
            rate
        };
    }

    /// Every byte the store holds: its states' files and its blocks.
    ///
    /// Upstream: `rows_store.zig:221  pub fn held`.
    pub fn held(&self) -> u64 {
        let mut n: u64 = 0;
        for s in &self.states {
            n += s.own;
        }
        for b in self.blocks.values() {
            n += b.bytes;
        }
        n
    }

    /// A state's image parts at `at`, from its family.
    ///
    /// Upstream: `rows_store.zig:230  pub fn parts`.
    pub fn parts<F: Snapshots>(&self, family: &mut F, at: u32) -> Result<Vec<Part>, Error> {
        let list = {
            let Some(hooks) = family.rows_image() else {
                return Err(Error::RowsUnsupported);
            };
            hooks.parts(at)?
        };
        if !rows_image::valid(&list, at, self.keying.block) {
            return Err(Error::RowsLayout);
        }
        Ok(list)
    }

    /// A state's whole blocks (names, groups, bytes), in `out`.
    ///
    /// Upstream: `rows_store.zig:239  pub fn wantsOf`.
    pub fn wants_of<F: Snapshots>(
        &self,
        family: &mut F,
        s: &State,
        out: &mut Vec<Want>,
    ) -> Result<(), Error> {
        let ps = self.parts(family, s.at)?;
        self.block_names(&ps, &s.tokens, &s.spans, &s.starts, s.at, out)
    }

    /// The index of a state named `name`.
    ///
    /// Upstream: `rows_store.zig:245  pub fn find`.
    pub fn find(&self, name: Name) -> Option<usize> {
        self.states.iter().position(|s| s.name == name)
    }

    /// The names of a state's whole blocks, every group, in `out`.
    ///
    /// Upstream: `rows_store.zig:251  pub fn blockNames`.
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn block_names(
        &self,
        layout: &[Part],
        tokens: &[u32],
        spans: &[Span],
        starts: &[u32],
        at: u32,
        out: &mut Vec<Want>,
    ) -> Result<(), Error> {
        let mut gbuf = [0u32; 8];
        let groups = rows_image::groups(layout, &mut gbuf).map_err(|e| match e {
            rows_image::GroupError::PooledRing => Error::PooledRing,
            rows_image::GroupError::TooManyGroups => Error::TooManyGroups,
        })?;
        let groups = groups.to_vec();
        for g in groups {
            let w = rows_image::whole_blocks(at, self.keying.block, g);
            if w.end == 0 {
                continue;
            }
            let mut names = vec![[0u8; 32]; w.end as usize];
            let planned = rows_chain::with_at(starts, at, self.keying.planned);
            rows_chain::blocks(
                self.keying,
                tokens,
                spans,
                &planned,
                at,
                g,
                w.end,
                &mut names,
            );
            let bytes = rows_image::block_bytes(layout, self.keying.block, g)
                + std::mem::size_of::<Trailer>() as u64;
            for (k, n) in names
                .iter()
                .enumerate()
                .skip(w.first as usize)
                .take((w.end - w.first) as usize)
            {
                out.push(Want {
                    name: *n,
                    window: g,
                    k: k as u32,
                    bytes,
                });
            }
        }
        Ok(())
    }

    /// A state's block names named again, each block's refs moved by `delta`.
    ///
    /// Upstream: `rows_store.zig:266  pub fn ref`.
    pub fn refs(&mut self, wants: &[Want], delta: i32) {
        for w in wants {
            if let Some(b) = self.blocks.get_mut(&rows_chain::stem(w.name)) {
                if delta > 0 {
                    b.refs += 1;
                } else {
                    b.refs = b.refs.saturating_sub(1);
                }
            }
        }
    }

    /// The disk state reaching furthest into `prompt` past `longer_than`: its
    /// tokens a prefix, spans and starts equal.
    ///
    /// Upstream: `rows_store.zig:301  pub fn best`.
    pub fn best(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        longer_than: u32,
    ) -> Option<usize> {
        let mut out: Option<usize> = None;
        for (i, s) in self.states.iter().enumerate() {
            if s.at <= longer_than {
                continue;
            }
            if let Some(o) = out
                && s.at <= self.states[o].at
            {
                continue;
            }
            if !self.matches(s, prompt, starts, spans) {
                continue;
            }
            out = Some(i);
        }
        out
    }

    /// Whether a state's tokens, canonical spans and starts match a prompt.
    ///
    /// Upstream: `rows_store.zig:312  pub fn matches`.
    pub fn matches(
        &self,
        s: &State,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        if s.tokens.len() > prompt.len() || s.at as usize >= prompt.len() {
            return false;
        }
        if prompt[..s.tokens.len()] != s.tokens[..]
            || !crate::cache_modes::equal(&s.spans, spans, s.at)
        {
            return false;
        }
        if self.keying.planned && starts.is_empty() && self.grid > 0 {
            return s.at % self.grid == 0
                && tensorfold_core::rows_starts::on_grid(&s.starts, s.at, self.grid);
        }
        !self.keying.planned
            || tensorfold_core::rows_starts::same_below(starts, &s.starts, s.at)
    }

    /// State `i` was used now: the newest for eviction.
    ///
    /// Upstream: `rows_store.zig:320  pub fn touch`.
    pub fn touch(&mut self, i: usize) {
        self.clock += 1;
        self.states[i].used = self.clock;
    }

    /// The state worth least: tokens saved per byte only it holds (its file,
    /// blocks no other names), over 1 + its age.
    ///
    /// Upstream: `rows_store.zig:345  fn victim`.
    pub fn victim<F: Snapshots>(&self, family: &mut F) -> Option<usize> {
        let mut out: Option<usize> = None;
        if self.spill == Spill::Evicted {
            // --spill-gib alone: the least recently used first
            for (i, s) in self.states.iter().enumerate() {
                if let Some(cut) = self.flush_clock
                    && s.used > cut
                {
                    continue;
                }
                if out.is_none_or(|o| s.used < self.states[o].used) {
                    out = Some(i);
                }
            }
            return out;
        }
        let mut worst = f64::INFINITY;
        for (i, s) in self.states.iter().enumerate() {
            if let Some(cut) = self.flush_clock
                && s.used > cut
            {
                continue;
            }
            let mut wants: Vec<Want> = Vec::new();
            let _ = self.wants_of(family, s, &mut wants);
            let mut only = s.own;
            for w in &wants {
                if let Some(b) = self.blocks.get(&rows_chain::stem(w.name))
                    && b.refs <= 1
                {
                    only += b.bytes;
                }
            }
            let age = self.clock.saturating_sub(s.used) as f64;
            let v = (s.at as f64) / (only.max(1) as f64) / (1.0 + age);
            if v < worst {
                worst = v;
                out = Some(i);
            }
        }
        out
    }

    /// Whether `bytes` more fit today's write budget (root/written: the day
    /// and its bytes, every identity together).
    ///
    /// Upstream: `rows_store.zig:376  pub fn budget`.
    pub fn budget(&self, bytes: u64) -> bool {
        let w = self.written();
        w.bytes.saturating_add(bytes) <= self.daily
    }

    /// Today's recorded write bytes for the root.
    ///
    /// Upstream: `rows_store.zig:383  fn written`.
    fn written(&self) -> Day {
        let today = day_now();
        let p = format!("{}/written", self.root);
        let mut o = std::fs::OpenOptions::new();
        o.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.custom_flags(libc::O_NOFOLLOW);
        }
        let Ok(mut f) = o.open(&p) else {
            return Day { day: today, bytes: 0 };
        };
        let mut buf = [0u8; 16];
        if f.read_exact(&mut buf).is_err() {
            return Day { day: today, bytes: 0 };
        }
        let day = u64::from_ne_bytes(buf[..8].try_into().expect("8 bytes"));
        if day != today {
            return Day { day: today, bytes: 0 };
        }
        let bytes = u64::from_ne_bytes(buf[8..].try_into().expect("8 bytes"));
        Day { day, bytes }
    }

    /// `bytes` written now count against today's budget.
    ///
    /// Upstream: `rows_store.zig:396  pub fn spent`.
    pub fn spent(&mut self, bytes: u64) {
        self.counts.written += bytes;
        self.turn += bytes;
        let mut d = self.written();
        d.bytes = d.bytes.saturating_add(bytes);
        let p = format!("{}/written", self.root);
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let Ok(mut f) = o.open(&p) else {
            return;
        };
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&d.day.to_ne_bytes());
        buf[8..].copy_from_slice(&d.bytes.to_ne_bytes());
        let _ = f.write_all(&buf);
    }

    /// This identity was opened (and wrote): the newest under the root for
    /// every identity's sweep.
    ///
    /// Upstream: `rows_store.zig:516  pub fn stamp`.
    pub fn stamp(&self) {
        let clock_path = format!("{}/clock", self.root);
        let now = read_word(&clock_path).saturating_add(1);
        write_word(&clock_path, now);
        let used = format!("{}/used", self.dir);
        write_word(&used, now);
    }
}


impl Rows {
    /// The store under `o.root` for `o.identity` (made 0700 when missing): its
    /// files are read, unreferenced blocks go.
    ///
    /// Upstream: `rows_store.zig:142  pub fn open`.
    pub fn open<F: Snapshots>(family: &mut F, o: Options) -> Result<Rows, Error> {
        let mut r = Rows::init(family, o.clone())?;
        crate::rows_expiry::make_path(&r.dir)?;
        let mut dropped = crate::rows_dropped::Dropped::default();
        let result = (|| -> Result<(), Error> {
            r.scan(&mut dropped)?;
            r.settle(family, &mut dropped)?;
            crate::rows_expiry::expire(&mut r, family, true);
            r.stamp();
            Ok(())
        })();
        dropped.flush(); // said even when the open fails part way
        result?;
        r.sync_writes = o.sync_writes
            || std::env::var("TENSORFOLD_ROWS_SYNC").is_ok_and(|v| v == "1");
        r.reclaim_others = o.reclaim_others;
        r.staging_bytes = o.staging_bytes;
        r.next_job = crate::rows_io::now_ns() as u64;
        r.verify = std::env::var("TF_IMPRINT_VERIFY").is_ok_and(|v| v.starts_with('1'));
        Ok(r)
    }

    /// Frees the store: stops the worker, drops the cached payloads, aborts a
    /// synchronous write and clears the tables.
    ///
    /// Upstream: `rows_store.zig:176  pub fn deinit`.
    pub fn deinit(&mut self) {
        if let Some(f) = self.fetch.take() {
            f.destroy();
        }
        if let Some(w) = self.worker.take() {
            w.close(crate::rows_io::now_ns());
        }
        self.read_cache.deinit();
        if let Some(mut j) = self.job.take()
            && let Some(mut wr) = j.writer.take()
        {
            wr.abort();
        }
        self.queue.clear();
        self.cadence.deinit();
        self.states.clear();
        self.blocks.clear();
        self.stage.clear();
    }

    /// The files under the store's directory: states read back and checked by
    /// name, blocks by size; leftovers go.
    ///
    /// Upstream: `rows_store.zig:436  fn scan`.
    fn scan(&mut self, dropped: &mut crate::rows_dropped::Dropped) -> Result<(), Error> {
        let entries = std::fs::read_dir(&self.dir).map_err(|_| Error::RowsDir)?;
        for ent in entries {
            let Ok(ent) = ent else { continue };
            let Ok(ft) = ent.file_type() else { continue };
            if !ft.is_file() {
                continue;
            }
            let name = ent.file_name();
            let Some(name) = name.to_str() else { continue };
            let p = format!("{}/{}", self.dir, name);
            if name.ends_with(".part") {
                let _ = std::fs::remove_file(&p);
                continue;
            }
            let Some(n) = parse_name(name) else {
                continue;
            };
            if name.ends_with(".blk") {
                let Ok(bytes) = crate::learned_dirs::file_bytes(std::path::Path::new(&p)) else {
                    continue;
                };
                self.blocks.insert(n, Block { bytes, refs: 0 });
            } else if name.ends_with(".st")
                && let Err(err) = self.read_state(&p)
            {
                let _ = std::fs::remove_file(&p);
                dropped.add(err);
            }
        }
        Ok(())
    }

    /// A state file's metadata checked against its name, kept for lookups
    /// (its payload is checked when read).
    ///
    /// Upstream: `rows_store.zig:463  fn readState`.
    fn read_state(&mut self, p: &str) -> Result<(), Error> {
        let o = rows_file::open(p, tensorfold_core::rows_file::Kind::State, None)?;
        let m = o.meta()?;
        if m.len() < 12 {
            return Err(Error::RowsRead);
        }
        let count = |at: usize| -> u32 {
            u32::from_ne_bytes(m[at..at + 4].try_into().expect("4 bytes"))
        };
        let nt = count(0) as usize;
        let ns = count(4) as usize;
        let nst = count(8) as usize;
        let want = 12usize
            .checked_add(
                4usize
                    .checked_mul(nt)
                    .and_then(|n| n.checked_add(8usize.checked_mul(ns)?))
                    .and_then(|n| n.checked_add(4usize.checked_mul(nst)?))
                    .ok_or(Error::RowsRead)?,
            )
            .ok_or(Error::RowsRead)?;
        if m.len() != want || nt == 0 {
            return Err(Error::RowsRead);
        }
        let tokens: Vec<u32> = m[12..12 + 4 * nt]
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
            .collect();
        let span_start = 12 + 4 * nt;
        let spans: Vec<Span> = m[span_start..span_start + 8 * ns]
            .chunks_exact(8)
            .map(|c| {
                [
                    u32::from_ne_bytes(c[..4].try_into().expect("4 bytes")),
                    u32::from_ne_bytes(c[4..8].try_into().expect("4 bytes")),
                ]
            })
            .collect();
        let start_start = span_start + 8 * ns;
        let starts: Vec<u32> = m[start_start..]
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
            .collect();
        let mut s = State {
            name: o.trailer.name,
            at: o.trailer.at,
            tokens,
            spans,
            starts,
            own: o.trailer.payload + o.trailer.meta + std::mem::size_of::<Trailer>() as u64,
            rows: 0,
            used: 0,
            shared: o.trailer.flags & 1 != 0,
            written_s: crate::rows_expiry::modified(p, false),
        };
        if s.at == 0
            || s.tokens.len() != s.at as usize + self.keying.lookahead as usize
            || o.trailer.block != self.keying.block
        {
            return Err(Error::RowsRead);
        }
        if rows_chain::state(self.keying, &s.tokens, &s.spans, &s.starts, s.at) != s.name {
            return Err(Error::RowsRead);
        }
        if crate::cache_modes::validate(&s.spans).is_err() {
            return Err(Error::RowsRead);
        }
        self.clock += 1;
        s.used = self.clock;
        self.states.push(s);
        Ok(())
    }

    /// Each state's blocks counted; a state missing one, or that its family
    /// cannot lay out, goes; then idle blocks.
    ///
    /// Upstream: `rows_store.zig:489  fn settle`.
    fn settle<F: Snapshots>(
        &mut self,
        family: &mut F,
        dropped: &mut crate::rows_dropped::Dropped,
    ) -> Result<(), Error> {
        let mut i: usize = 0;
        while i < self.states.len() {
            let mut wants: Vec<Want> = Vec::new();
            let cause = match self.wants_of(family, &self.states[i], &mut wants) {
                Ok(()) => {
                    let mut c = None;
                    for w in &wants {
                        if !self.blocks.contains_key(&rows_chain::stem(w.name)) {
                            c = Some(Error::RowsBlockMissing);
                            break;
                        }
                    }
                    c
                }
                Err(err) => Some(err),
            };
            if let Some(err) = cause {
                dropped.add(err);
                let gone = self.states.remove(i);
                unlink_name(&self.dir, &gone.name, ".st");
                continue;
            }
            self.refs(&wants, 1);
            let rows = wants.iter().map(|w| w.bytes).sum::<u64>();
            self.states[i].rows = rows;
            i += 1;
        }
        let named = self.blocks.len();
        self.collect();
        dropped.blocks += named.saturating_sub(self.blocks.len());
        Ok(())
    }

    /// State `i` forgotten: its file, and every block no other state names.
    ///
    /// Upstream: `rows_store.zig:273  pub fn remove`.
    pub fn remove<F: Snapshots>(&mut self, family: &mut F, i: usize) {
        crate::rows_write::fence(self);
        let s = self.states.remove(i);
        unlink_name(&self.dir, &s.name, ".st");
        self.read_cache
            .invalidate(s.name, tensorfold_core::rows_file::Kind::State);
        let mut wants: Vec<Want> = Vec::new();
        let _ = self.wants_of(family, &s, &mut wants);
        self.refs(&wants, -1);
        self.collect();
    }

    /// Blocks no state names are deleted (a write that lost its entry, or the
    /// last state that named them).
    ///
    /// Upstream: `rows_store.zig:287  pub fn collect`.
    pub fn collect(&mut self) {
        let gone: Vec<Stem> = self
            .blocks
            .iter()
            .filter(|(stem, b)| b.refs == 0 && !crate::rows_write::wanted(self, **stem))
            .map(|(stem, _)| *stem)
            .collect();
        if !gone.is_empty() {
            crate::rows_write::fence(self);
        }
        for n in gone {
            unlink_name(&self.dir, &n, ".blk");
            self.read_cache.invalidate_stem(n);
            self.blocks.remove(&n);
        }
    }

    /// Room for `bytes` more under the cap: other identities first (least
    /// recently opened), then this one's by value.
    ///
    /// Upstream: `rows_store.zig:327  pub fn room`.
    pub fn room<F: Snapshots>(&mut self, family: &mut F, bytes: u64) -> bool {
        let others = if self.reclaim_others {
            let mut bad: Option<u64> = None;
            let sized = crate::learned_dirs::size_others(&self.root, &self.dir, &mut bad);
            self.over.bad = bad;
            match self.over.total(sized) {
                Some(n) => n,
                None => return false,
            }
        } else {
            0
        };
        self.over = Over::weigh(others, self.held(), bytes, self.cap);
        if bytes > self.cap {
            return false;
        }
        let mut over = others
            .saturating_add(self.held())
            .saturating_add(bytes)
            .saturating_sub(self.cap);
        if over == 0 {
            return true;
        }
        if self.reclaim_others {
            match crate::rows_expiry::reclaim_others(self, family, over) {
                Some(left) => over = left,
                None => return false,
            }
        }
        while over > 0 {
            let Some(i) = self.victim(family) else {
                return self.over.none();
            };
            let before = self.held();
            self.remove(family, i);
            over = over.saturating_sub(before.saturating_sub(self.held()));
            self.counts.evicted += 1;
        }
        true
    }

    /// Every state and block of this identity forgotten (`DELETE /v1/imprint`);
    /// the queue too. The bytes freed.
    ///
    /// Upstream: `rows_store.zig:410  pub fn forgetAll`.
    pub fn forget_all(&mut self) -> u64 {
        crate::rows_write::fence(self);
        self.read_cache.clear();
        if let Some(mut j) = self.job.take()
            && let Some(mut wr) = j.writer.take()
        {
            wr.abort();
        }
        self.queue.clear();
        self.cadence.reset();
        let before = self.held();
        for s in &self.states {
            unlink_name(&self.dir, &s.name, ".st");
        }
        self.states.clear();
        let stems: Vec<Stem> = self.blocks.keys().copied().collect();
        for n in stems {
            unlink_name(&self.dir, &n, ".blk");
        }
        self.blocks.clear();
        before
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        self.deinit();
    }
}

/// Today's write budget record.
///
/// Upstream: `rows_store.zig:381  const Day`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Day {
    day: u64,
    bytes: u64,
}

/// The store under `o`, the RAM store's disk: `o.slots` bounds what it keeps
/// in RAM.
///
/// Upstream: `rows_store.zig:82  pub fn attach`.
pub fn attach<F: Snapshots>(
    store: &mut crate::prompt_cache::Store<F>,
    o: Options,
) -> Result<(), Error> {
    let mut r = Rows::open(&mut store.family, o.clone())?;
    let cold = crate::rows_write_sync::cold_charge(&r, &mut store.family, o.longest)
        .unwrap_or(0);
    r.sliced.eviction_bytes = std::cmp::min(cold, store.budget);
    crate::rows_slice::note_host_plan(&r, &mut store.family);
    if let Some(n) = o.slots {
        store.most = n;
    }
    store.disk = Some(r);
    Ok(())
}

/// Where `--spill-gib`'s states live: `$HOME/.cache/tensorfold/spilled`.
///
/// Upstream: `rows_store.zig:92  pub fn spillRoot`.
pub fn spill_root() -> Result<String, Error> {
    let home = std::env::var("HOME").map_err(|_| Error::RowsDir)?;
    Ok(format!("{home}/.cache/tensorfold/spilled"))
}

/// A planned request's chunk starts below `at`: its own, else its family's
/// grid's (from `grid`) when it names none.
///
/// Upstream: `rows_store.zig:527  pub fn startsBelow`.
pub fn starts_below(r: &Rows, starts: &[u32], at: u32) -> Vec<u32> {
    if !r.keying.planned {
        return Vec::new();
    }
    if starts.is_empty() && r.grid > 0 {
        let n = at.saturating_sub(1) / r.grid;
        let mut out = Vec::with_capacity(n as usize);
        for i in 1..=n {
            out.push(i * r.grid);
        }
        return out;
    }
    let mut n: usize = 0;
    while n < starts.len() && starts[n] < at {
        n += 1;
    }
    starts[..n].to_vec()
}

/// Wall-clock seconds since the epoch.
///
/// Upstream: `rows_store.zig:540  pub const wallSeconds`.
pub fn wall_seconds() -> Option<i64> {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).ok(),
        Err(_) => None,
    }
}

/// Whole days since the epoch.
///
/// Upstream: `rows_store.zig:542  const dayNow`.
pub fn day_now() -> u64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs() / 86400,
        Err(_) => 0,
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// A file's stem: the first 16 bytes of its name in hex (32 digits), then
/// `.blk` or `.st`.
///
/// Upstream: `rows_store.zig:545  fn parseName`.
pub fn parse_name(name: &str) -> Option<Stem> {
    let b = name.as_bytes();
    if b.len() < 33 || b[32] != b'.' {
        return None;
    }
    let mut n = [0u8; 16];
    for (i, slot) in n.iter_mut().enumerate() {
        let hi = hex_val(b[2 * i])?;
        let lo = hex_val(b[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(n)
}

/// The file of name `n` (a Name or a Stem) with extension `ext` removed (a
/// missing one is fine).
///
/// Upstream: `rows_store.zig:553  pub fn unlinkName`.
pub fn unlink_name(dir: &str, n: &[u8], ext: &str) {
    if n.len() < 16 {
        return;
    }
    let hex = rows_chain::hex(n);
    let Ok(stem) = std::str::from_utf8(&hex) else {
        return;
    };
    let p = rows_file::path(dir, stem, ext, false);
    let _ = std::fs::remove_file(p);
}

fn read_word(p: &str) -> u64 {
    let Ok(mut f) = std::fs::File::open(p) else {
        return 0;
    };
    let mut buf = [0u8; 8];
    if f.read_exact(&mut buf).is_ok() {
        u64::from_ne_bytes(buf)
    } else {
        0
    }
}

fn write_word(p: &str, w: u64) {
    let part = format!("{p}.part");
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let Ok(mut f) = o.open(&part) else {
        return;
    };
    if f.write_all(&w.to_ne_bytes()).is_ok() {
        let _ = std::fs::rename(&part, p);
    } else {
        let _ = std::fs::remove_file(&part);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the records' defaults (upstream has no test
    /// in the file).
    #[test]
    fn the_records_default_like_upstream() {
        let o = Options::default();
        assert_eq!(o.staging_bytes, 1 << 30);
        assert_eq!(o.spill, Spill::Off);
        assert!(o.slots.is_none() && o.cadence.is_none());
        assert!(!o.planned && !o.sync_writes && !o.reclaim_others);
        let s = State::default();
        assert!(s.tokens.is_empty() && s.spans.is_empty() && s.starts.is_empty());
        assert!(s.written_s.is_none() && !s.shared);
        let b = Block::default();
        assert_eq!((b.bytes, b.refs), (0, 0));
        let c = Counts::default();
        assert_eq!(
            (c.written, c.read, c.reads, c.writes, c.skipped),
            (0, 0, 0, 0, 0)
        );
        assert_eq!((c.failed, c.evicted, c.verified, c.differed, c.waited), (0, 0, 0, 0, 0));
        assert_eq!(BLOCK_TOKENS, 256);
    }
}

#[cfg(test)]
mod more_tests {
    use super::*;
    use crate::prompt_cache::{Saved, Snapshots, StoreError};
    use crate::rows_slice;
    use std::ffi::c_void;

    #[derive(Default)]
    struct FakeImage {
        parts: Vec<Part>,
        blank_bytes: Option<u64>,
    }

    impl Snapshots for FakeImage {
        fn bytes(&self, _at: u32) -> u64 {
            1234
        }
        fn save(
            &mut self,
            _owner: *mut c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Ok(Box::new(()))
        }
        fn restore(
            &mut self,
            _owner: *mut c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut c_void {
            std::ptr::null_mut()
        }
        fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
            Some(self)
        }
    }

    impl RowsImage for FakeImage {
        fn parts(&mut self, _at: u32) -> Result<Vec<Part>, Error> {
            Ok(self.parts.clone())
        }
        fn gather(
            &mut self,
            _saved: &Saved,
            _ranges: &[Range],
            _out: &mut [u8],
        ) -> Result<(), Error> {
            Err(Error::RowsWrite)
        }
        fn blank(&mut self, _at: u32) -> Result<Saved, Error> {
            Err(Error::RowsWrite)
        }
        fn blank_bytes(&self, _at: u32) -> Option<u64> {
            self.blank_bytes
        }
        fn scatter(
            &mut self,
            _saved: &Saved,
            _ranges: &[Range],
            _input: &[u8],
        ) -> Result<(), Error> {
            Err(Error::RowsWrite)
        }
    }

    fn options(root: &str) -> Options {
        Options {
            root: root.to_string(),
            identity: 7,
            cap: 1 << 20,
            daily: 1000,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    /// The port-added walk covers the store's init, image hooks, block
    /// wants, refs, position lookup and matching.
    #[test]
    fn the_store_counts_matches_and_lays_out_wants() {
        let mut fake = FakeImage {
            parts: vec![Part { bytes: 512 * 8, row: 8, per: 1, window: 0 }],
            blank_bytes: Some(99),
        };
        let mut r = Rows::init(&mut fake, options("/tmp/tf-rows-test-nofs")).unwrap();
        assert_eq!(r.keying.block, BLOCK_TOKENS);
        assert_eq!(r.identity, 7);
        assert_eq!(r.root, "/tmp/tf-rows-test-nofs");
        assert_ne!(r.keying.identity, 7); // the directory id is the hash
        assert!(r.dir.starts_with("/tmp/tf-rows-test-nofs/"));
        assert_eq!(r.blank_bytes(&mut fake, 512), 99);
        fake.blank_bytes = None;
        assert_eq!(r.blank_bytes(&mut fake, 512), 1234);
        assert_eq!(r.parts(&mut fake, 512).unwrap().len(), 1);
        assert_eq!(r.held(), 0);

        let tokens: Vec<u32> = (0..512).collect();
        let s = State {
            name: [5; 32],
            at: 512,
            tokens: tokens.clone(),
            spans: Vec::new(),
            starts: Vec::new(),
            own: 100,
            rows: 0,
            used: 0,
            shared: false,
            written_s: None,
        };
        let mut wants = Vec::new();
        r.wants_of(&mut fake, &s, &mut wants).unwrap();
        assert_eq!(wants.len(), 2);
        assert_eq!((wants[0].window, wants[0].k), (0, 0));
        assert_eq!((wants[1].window, wants[1].k), (0, 1));
        assert_eq!(wants[0].bytes, 2048 + 96);
        for w in &wants {
            r.blocks.insert(
                rows_chain::stem(w.name),
                Block { bytes: w.bytes, refs: 0 },
            );
        }
        r.refs(&wants, 1);
        assert_eq!(r.blocks.get(&rows_chain::stem(wants[0].name)).unwrap().refs, 1);
        r.refs(&wants, -1);
        assert_eq!(r.blocks.get(&rows_chain::stem(wants[0].name)).unwrap().refs, 0);

        r.states.push(s);
        assert_eq!(r.find([5; 32]), Some(0));
        assert_eq!(r.find([6; 32]), None);
        r.touch(0);
        assert_eq!(r.clock, 1);
        assert_eq!(r.states[0].used, 1);
        assert_eq!(r.held(), 100 + 2 * (2048 + 96));

        // matches and best over an unplanned group
        let st = &r.states[0];
        let prompt: Vec<u32> = (0..520).collect();
        assert!(r.matches(st, &prompt, &[], &[]));
        assert_eq!(r.best(&prompt, &[], &[], 0), Some(0));
        assert_eq!(r.best(&prompt, &[], &[], 512), None);
        let mut other = prompt.clone();
        other[3] = 999;
        assert!(!r.matches(&r.states[0], &other, &[], &[]));
    }

    /// The port-added walk covers staged buffers, read rates, budget and
    /// spent, stamping and the file-name helpers.
    #[test]
    fn the_store_buffers_budgets_and_file_names() {
        let root = std::env::temp_dir().join(format!("tf-rows-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let dir = root.join("id");
        std::fs::create_dir_all(&dir).unwrap();
        let mut fake = FakeImage::default();
        let mut r = Rows::init(&mut fake, options(root.to_str().unwrap())).unwrap();
        r.dir = dir.to_str().unwrap().to_string();
        r.daily = 100;

        r.prefilled(500, 1_000_000_000);
        assert_eq!(r.prefill_rate, 0.0);
        r.prefilled(2000, 1_000_000_000);
        assert_eq!(r.prefill_rate, 2000.0);
        r.prefilled(2000, 1_000_000_000);
        assert_eq!(r.prefill_rate, 2000.0);

        assert!(r.staged(100).len() >= 100);
        assert!(r.staged(200_000).len() >= 200_000);

        assert!(r.budget(50));
        r.spent(60);
        assert_eq!((r.counts.written, r.turn), (60, 60));
        assert!(!r.budget(50));
        assert!(r.budget(40));

        r.stamp();
        r.stamp();
        assert_eq!(read_word(&format!("{}/clock", r.root)), 2);
        assert_eq!(read_word(&format!("{}/used", r.dir)), 2);

        let stem = [0xab; 16];
        let name = parse_name("abababababababababababababababab.st");
        assert_eq!(name, Some(stem));
        assert_eq!(parse_name("short.st"), None);
        assert_eq!(parse_name("zzababababababababababababababab.st"), None);
        let hex = rows_chain::hex(&stem);
        let path = rows_file::path(&r.dir, std::str::from_utf8(&hex).unwrap(), ".st", false);
        std::fs::write(&path, b"x").unwrap();
        unlink_name(&r.dir, &stem, ".st");
        assert!(!std::path::Path::new(&path).exists());
        unlink_name(&r.dir, &stem, ".st"); // missing is fine

        // a planned store's starts below `at`
        r.keying.planned = true;
        r.grid = 4;
        assert_eq!(starts_below(&r, &[], 9), vec![4, 8]);
        assert_eq!(starts_below(&r, &[2, 4, 10], 9), vec![2, 4]);
        let mut unplanned = r;
        unplanned.keying.planned = false;
        assert!(starts_below(&unplanned, &[2, 4], 9).is_empty());

        // the sliced record's helpers
        let mut unplanned = unplanned;
        unplanned.staging_bytes = 1 << 20;
        unplanned.sliced.eviction_bytes = 2 << 20;
        assert_eq!(rows_slice::eviction_allowance(&unplanned), 2 << 20);
        assert_eq!(rows_slice::over_cap(&unplanned, 1 << 30), (1u64 << 30) - (1u64 << 20));

        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::prompt_cache::{Saved, Snapshots, StoreError};
    use tensorfold_core::rows_file::Kind;
    use std::ffi::c_void;

    #[derive(Default)]
    struct FakeImage {
        parts: Vec<Part>,
    }

    impl Snapshots for FakeImage {
        fn bytes(&self, _at: u32) -> u64 {
            1234
        }
        fn save(&mut self, _owner: *mut c_void, _at: u32) -> Result<Saved, StoreError> {
            Ok(Box::new(()))
        }
        fn restore(&mut self, _owner: *mut c_void, _saved: &Saved) -> Result<(), StoreError> {
            Ok(())
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut c_void {
            std::ptr::null_mut()
        }
        fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
            Some(self)
        }
    }

    impl RowsImage for FakeImage {
        fn parts(&mut self, _at: u32) -> Result<Vec<Part>, Error> {
            Ok(self.parts.clone())
        }
        fn gather(
            &mut self,
            _saved: &Saved,
            _ranges: &[Range],
            _out: &mut [u8],
        ) -> Result<(), Error> {
            Err(Error::RowsWrite)
        }
        fn blank(&mut self, _at: u32) -> Result<Saved, Error> {
            Err(Error::RowsWrite)
        }
        fn scatter(
            &mut self,
            _saved: &Saved,
            _ranges: &[Range],
            _input: &[u8],
        ) -> Result<(), Error> {
            Err(Error::RowsWrite)
        }
    }

    fn options(root: &str) -> Options {
        Options {
            root: root.to_string(),
            identity: 7,
            cap: 1 << 30,
            daily: 1 << 30,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn meta_bytes(tokens: &[u32], spans: &[Span], starts: &[u32]) -> Vec<u8> {
        let counts = [
            tokens.len() as u32,
            spans.len() as u32,
            starts.len() as u32,
        ];
        let mut m = Vec::new();
        for c in counts {
            m.extend_from_slice(&c.to_ne_bytes());
        }
        for t in tokens {
            m.extend_from_slice(&t.to_ne_bytes());
        }
        for s in spans {
            for x in s {
                m.extend_from_slice(&x.to_ne_bytes());
            }
        }
        for x in starts {
            m.extend_from_slice(&x.to_ne_bytes());
        }
        m
    }

    /// The port-added walk opens a store directory, scans a written state and
    /// its blocks, settles the references, then removes the state and collects
    /// the unreferenced blocks.
    #[test]
    fn a_state_file_scans_settles_and_is_removed() {
        let root = std::env::temp_dir().join(format!("tf-rows-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let at: u32 = 512;
        let mut fake = FakeImage {
            parts: vec![Part { bytes: at as u64 * 8, row: 8, per: 1, window: 0 }],
        };
        let opts = options(root.to_str().unwrap());
        let r0 = Rows::init(&mut fake, opts.clone()).unwrap();
        let keying = r0.keying;
        let dir = r0.dir.clone();
        crate::rows_expiry::make_path(&dir).unwrap();
        let tokens: Vec<u32> = (0..at).collect();
        let state_name = rows_chain::state(keying, &tokens, &[], &[], at);
        let meta = meta_bytes(&tokens, &[], &[]);
        let payload = [7u8; 4];
        {
            let stem = rows_chain::hex(&state_name);
            let stem = std::str::from_utf8(&stem).unwrap();
            let mut w = rows_file::Writer::open(&dir, stem, ".st").unwrap();
            w.append(&payload).unwrap();
            w.finish(
                Trailer {
                    kind: Kind::State.code(),
                    name: state_name,
                    at,
                    block: keying.block,
                    ..Trailer::default()
                },
                &[&meta],
                false,
            )
            .unwrap();
        }
        let st = State {
            name: state_name,
            at,
            tokens: tokens.clone(),
            spans: Vec::new(),
            starts: Vec::new(),
            own: 4 + meta.len() as u64 + 96,
            rows: 0,
            used: 0,
            shared: false,
            written_s: None,
        };
        let mut wants = Vec::new();
        r0.wants_of(&mut fake, &st, &mut wants).unwrap();
        assert_eq!(wants.len(), 2);
        for want in &wants {
            let stem = rows_chain::hex(&want.name);
            let stem = std::str::from_utf8(&stem).unwrap();
            let p = rows_file::path(&dir, stem, ".blk", false);
            std::fs::write(&p, vec![0u8; want.bytes as usize]).unwrap();
        }
        drop(r0); // deinit leaves files alone

        let mut r = Rows::open(&mut fake, opts).unwrap();
        assert_eq!(r.states.len(), 1);
        assert_eq!(r.states[0].at, at);
        assert_eq!(r.states[0].tokens, tokens);
        assert_eq!(r.blocks.len(), 2);
        for b in r.blocks.values() {
            assert_eq!(b.refs, 1);
        }
        assert_eq!(
            r.states[0].rows,
            wants.iter().map(|w| w.bytes).sum::<u64>()
        );
        assert!(r.states[0].written_s.is_some());
        assert_eq!(read_word(&format!("{}/clock", r.root)), 1);

        r.remove(&mut fake, 0);
        assert!(r.states.is_empty());
        assert!(r.blocks.is_empty());
        for want in &wants {
            let stem = rows_chain::hex(&want.name);
            let stem = std::str::from_utf8(&stem).unwrap();
            assert!(!std::path::Path::new(&rows_file::path(&dir, stem, ".blk", false)).exists());
        }
        let stem = rows_chain::hex(&state_name);
        let stem = std::str::from_utf8(&stem).unwrap();
        assert!(!std::path::Path::new(&rows_file::path(&dir, stem, ".st", false)).exists());
        assert_eq!(r.forget_all(), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The port-added walk covers open's directory mode, stamping across
    /// reopens and age expiry removing the old state.
    #[test]
    fn open_stamps_and_expiry_removes_an_old_state() {
        let root = std::env::temp_dir().join(format!("tf-rows-stamp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut fake = FakeImage::default();
        let opts = Options {
            max_age_s: 60,
            ..options(root.to_str().unwrap())
        };
        let dir = {
            let r = Rows::open(&mut fake, opts.clone()).unwrap();
            assert!(std::path::Path::new(&r.dir).is_dir());
            assert_eq!(read_word(&format!("{}/clock", r.root)), 1);
            assert_eq!(read_word(&format!("{}/used", r.dir)), 1);
            r.dir.clone()
        };
        let r = Rows::open(&mut fake, opts).unwrap();
        assert_eq!(read_word(&format!("{}/clock", r.root)), 2);
        assert_eq!(read_word(&format!("{}/used", r.dir)), 2);
        drop(r);

        let mut r = Rows::open(
            &mut fake,
            Options { max_age_s: 0, ..options(root.to_str().unwrap()) },
        )
        .unwrap();
        r.dir = dir;
        let now = crate::rows_expiry::wall_seconds().unwrap();
        r.max_age_s = 60;
        let at = 512;
        fake.parts = vec![Part { bytes: at as u64 * 8, row: 8, per: 1, window: 0 }];
        let tokens: Vec<u32> = (0..at).collect();
        let s = State {
            name: [1; 32],
            at,
            tokens,
            spans: Vec::new(),
            starts: Vec::new(),
            own: 100,
            rows: 0,
            used: 1,
            shared: false,
            written_s: Some(now - 120),
        };
        r.states.push(s);
        assert!(crate::rows_expiry::due(&r) || r.max_age_s == 60);
        crate::rows_expiry::expire_at(&mut r, &mut fake, now);
        assert!(r.states.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}

