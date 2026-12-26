//! CUDA graphs for decode windows: keyed by rows and context bucket.
//!
//! Port of the host-only parts of `zig/src/families/deepseek_v41/graphs.zig`
//! (context buckets, emitted starts, the room rule, settings validation and
//! the /proc/meminfo parser). The graph cache itself lives in the CUDA crate;
//! reading the host's `/proc/meminfo` and the collective agreement buffers
//! are OS/device walks not ported here.

/// The graphed row counts (a window's rows are exact; this caps them).
///
/// Upstream: `graphs.zig:10  pub const row_buckets`.
pub const ROW_BUCKETS: [u32; 14] = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64];
/// Context buckets 0-15 are `size` tokens each; past them each ends `grow` x
/// further.
pub const LINEAR: u32 = 16;

/// Graph settings, as environment/CLI names them.
///
/// Upstream: `graphs.zig:42  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub on: bool,
    pub max: u32,
    pub bucket: u32,
    pub grow: f64,
    pub rows_max: u32,
    pub room: Room,
    /// TF_DSV41_GRAPH_FLOOR=hold (default `shed`): under the floor a miss runs
    /// eagerly and held graphs stay.
    pub floor_hold: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            on: false,
            max: 48,
            bucket: 2048,
            grow: 1.25,
            rows_max: 64,
            room: Room::default(),
            floor_hold: false,
        }
    }
}

/// Why the graph settings are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGraphBucket,
    BadGraphFloor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGraphBucket => "BadGraphBucket",
            Error::BadGraphFloor => "BadGraphFloor",
        })
    }
}

impl std::error::Error for Error {}

impl Settings {
    /// Upstream: `graphs.zig:57  Settings.validate`.
    ///
    /// # Errors
    /// [`Error::BadGraphBucket`] or [`Error::BadGraphFloor`] for an invalid
    /// bucket, growth, row window or room.
    pub fn validate(&self) -> Result<(), Error> {
        if self.bucket == 0
            || self.rows_max == 0
            || self.rows_max > 64
            || self.max > u32::MAX / 2
        {
            return Err(Error::BadGraphBucket);
        }
        if !self.grow.is_finite() || !(1.0..=16.0).contains(&self.grow) {
            return Err(Error::BadGraphBucket);
        }
        if !self.room.cost_gib.is_finite()
            || self.room.cost_gib < 0.0
            || !self.room.keep_gib.is_finite()
            || self.room.keep_gib < 0.0
        {
            return Err(Error::BadGraphFloor);
        }
        if let Some(f) = self.room.floor_gib {
            if !f.is_finite() || f < 0.0 {
                return Err(Error::BadGraphFloor);
            }
        }
        Ok(())
    }
}

/// The end (exclusive) of bucket `b`: `size` steps, then x `grow` (truncated)
/// rounded up to `size`, at least one step.
///
/// Upstream: `graphs.zig:106  pub fn endOf`.
#[must_use]
pub fn end_of(b: u32, size: u64, grow: f64) -> u64 {
    let mut e: u64 = size * u64::from((b + 1).min(LINEAR));
    let mut i: u32 = LINEAR;
    while i <= b {
        let nxt: u64 = if grow > 1.0 {
            let prod: u64 = ((e as f64) * grow).trunc() as u64;
            prod.div_ceil(size) * size
        } else {
            e + size
        };
        e = nxt.max(e + size);
        i += 1;
    }
    e
}

/// The context bucket of a window whose last position is `last` (the first
/// bucket ending past it).
///
/// Upstream: `graphs.zig:120  pub fn bucketOf`.
#[must_use]
pub fn bucket_of(last: u64, size: u64, grow: f64) -> u32 {
    let mut b: u32 = 0;
    while end_of(b, size, grow) <= last {
        b += 1;
    }
    b
}

/// The last position bucket `b`'s graphs score keys for.
///
/// Upstream: `graphs.zig:127  pub fn bucketEnd`.
#[must_use]
pub fn bucket_end(b: u32, size: u64, limit: u64, grow: f64) -> u64 {
    (end_of(b, size, grow) - 1).min(limit - 1)
}

/// A cache key: rows, context bucket and part (0 whole; 1/2 head/tail graph).
///
/// Upstream: `graphs.zig:133  pub const Key`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Key {
    pub rows: u32,
    pub ctx: u32,
    pub part: u8,
}

/// The window's start for emitting a graphed program: its end lands at the
/// bucket's end (the indexer's NK).
///
/// Upstream: `graphs.zig:137  pub fn emitStart`.
#[must_use]
pub fn emit_start(n: u32, b: u32, s: Settings, limit: u64) -> i64 {
    bucket_end(b, u64::from(s.bucket), limit, s.grow) as i64 + 1 - i64::from(n)
}

/// One more graph fits when its price leaves the hard floor and a 2K
/// segment's floor (a fixed 5 GiB kept ~1 GiB).
///
/// Upstream: `graphs.zig:150  pub const Room`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    /// TF_DSV41_GRAPH_FLOOR_GIB set: MemAvailable at least this instead.
    pub floor_gib: Option<f64>,
    /// TF_DSV41_GRAPH_COST_MIB: a capture's price.
    pub cost_gib: f64,
    /// max(TF_DSV41_FLOOR_HARD_GIB, TF_DSV41_PF_WS_FLOOR_GIB + a 2K
    /// segment's host transient).
    pub keep_gib: f64,
}

impl Default for Room {
    fn default() -> Self {
        Room {
            floor_gib: None,
            cost_gib: 64.0 / 1024.0,
            keep_gib: 4.0,
        }
    }
}

impl Room {
    /// A 2K segment's own run-time memory: its buffers are the boot plan's,
    /// so only Engram's bulk-read batches.
    pub const PREFILL_2K_GIB: f64 = 64.0 / 1024.0;

    /// Upstream: `graphs.zig:171  Room.fits`.
    #[must_use]
    pub fn fits(self, avail_gib: f64) -> bool {
        if let Some(f) = self.floor_gib {
            return avail_gib >= f;
        }
        avail_gib - self.cost_gib >= self.keep_gib
    }
}

/// MemAvailable parsed from `/proc/meminfo` text (GiB; null when absent).
///
/// Upstream: `graphs.zig:196  fn memAvailableOf`.
#[must_use]
pub fn mem_available_of(text: &str) -> Option<f64> {
    for line in text.split('\n') {
        let Some(rest) = line.strip_prefix("MemAvailable:") else {
            continue;
        };
        let kb = rest
            .split(' ')
            .find(|s| !s.is_empty())?
            .parse::<u64>()
            .ok()?;
        return Some(kb as f64 / f64::from(1u32 << 20));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `graphs.zig:359 test "graphs: context buckets as Python's
    /// (2,048 steps to 32K, then 1.25x rounded up to 2,048)"`.
    #[test]
    fn context_buckets_match_pythons_power_steps_then_growth() {
        let want = [
            2048u64, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432, 20480, 22528, 24576,
            26624, 28672, 30720, 32768, 40960, 51200, 65536, 81920, 102400, 129024,
        ];
        for (b, e) in want.iter().enumerate() {
            assert_eq!(end_of(b as u32, 2048, 1.25), *e, "bucket {b}");
        }
        assert_eq!(bucket_of(0, 2048, 1.25), 0);
        assert_eq!(bucket_of(2047, 2048, 1.25), 0);
        assert_eq!(bucket_of(2048, 2048, 1.25), 1);
        assert_eq!(bucket_of(32768, 2048, 1.25), 16);
        assert_eq!(bucket_of(40960, 2048, 1.25), 17);
        assert_eq!(bucket_end(0, 2048, 1 << 20, 1.25), 2047);
        assert_eq!(bucket_end(1, 2048, 4000, 1.25), 3999);
        // grow 1: equal steps throughout
        assert_eq!(end_of(19, 2048, 1.0), 2048 * 20);
    }

    /// Mirrors `graphs.zig:374 test "graphs: emitted start puts the window's
    /// end at the bucket's end"`.
    #[test]
    fn emitted_start_puts_the_windows_end_at_the_buckets_end() {
        let s = Settings::default();
        // a 5-row window in bucket 0: rows end at 2047, so end = start + n =
        // 2048, NK = 2048 / ratio
        assert_eq!(emit_start(5, 0, s, 1 << 20), 2043);
    }

    /// Mirrors `graphs.zig:380 test "graphs: MemAvailable in GiB"`.
    #[test]
    fn mem_available_is_parsed_in_gib() {
        assert_eq!(
            mem_available_of("MemTotal: 1 kB\nMemAvailable:   6291456 kB\n"),
            Some(6.0)
        );
        assert_eq!(mem_available_of("MemTotal: 1 kB\n"), None);
    }

    /// Mirrors `graphs.zig:385 test "graphs: one more graph fits when its
    /// price leaves the hard floor and a 2K segment's floor and transient"`.
    #[test]
    fn one_more_graph_fits_when_its_price_leaves_the_floor() {
        let served = Room {
            keep_gib: 4.0_f64.max(3.5 + Room::PREFILL_2K_GIB),
            ..Room::default()
        };
        assert!(served.fits(4.66));
        assert!(!served.fits(4.03));
        let high = Room {
            keep_gib: 4.0_f64.max(4.5 + Room::PREFILL_2K_GIB),
            ..Room::default()
        };
        assert!(high.fits(4.66) && !high.fits(4.6));
        let fixed = Room {
            floor_gib: Some(5.0),
            ..Room::default()
        };
        assert!(!fixed.fits(4.66) && fixed.fits(5.1));
    }

    /// Mirrors `graphs.zig:444 test "Snapshot state: graph settings refuse
    /// zero buckets, nonfinite growth and oversized row windows"`.
    #[test]
    fn graph_settings_refuse_zero_buckets_nonfinite_growth_and_oversized_rows() {
        assert_eq!(
            Settings {
                bucket: 0,
                ..Settings::default()
            }
            .validate(),
            Err(Error::BadGraphBucket)
        );
        assert_eq!(
            Settings {
                grow: f64::NAN,
                ..Settings::default()
            }
            .validate(),
            Err(Error::BadGraphBucket)
        );
        assert_eq!(
            Settings {
                grow: f64::INFINITY,
                ..Settings::default()
            }
            .validate(),
            Err(Error::BadGraphBucket)
        );
        assert_eq!(
            Settings {
                rows_max: 65,
                ..Settings::default()
            }
            .validate(),
            Err(Error::BadGraphBucket)
        );
        Settings::default().validate().expect("default graph settings");
    }

    /// Port-added: the row-bucket table stays in ascending order and ends at 64.
    #[test]
    fn port_added_row_buckets_are_ascending_and_capped_at_64() {
        assert!(ROW_BUCKETS.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(ROW_BUCKETS.last().copied(), Some(64));
        assert_eq!(LINEAR, 16);
    }
}
