//! Conversation states on disk: the records the rows store names.
//!
//! Port of `zig/src/core/rows_store.zig` (582 lines) — the records first;
//! the `Rows` owner and its opens, lookups and writes follow.

use crate::rows_cadence::Policy;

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
