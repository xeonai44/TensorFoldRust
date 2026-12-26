//! Inkling 2 Mini DSpark checkpoint weights and committed per-stream caches.
//!
//! Port of `zig/src/families/inkling2/dspark.zig` (284 lines). The fixed
//! shapes, ring sizes and host-side committed-span admission ([`Context`]) are
//! ported; checkpoint/device loading (`load`, `Weights`, `Proj`) and the
//! device ring allocations (`Context::init` with `DeviceBuffer`, `deinit`)
//! stay documented GPU/runtime gaps. [`Context::host`] mirrors `init`'s pure
//! validation and ring arithmetic.

/// Fixed Mini DSpark geometry (upstream `dspark.zig:10-15`).
pub const HIDDEN: u32 = 2304;
pub const QUERY: u32 = 3072;
pub const KV: u32 = 1024;
pub const INTER: u32 = 9216;
pub const RANK: u32 = 256;
pub const MARKOV_VOCAB: u32 = 201024;
/// The block's rows: the pending token, then seven masks; each mask row
/// drafts one step (upstream `dspark.zig:17-18`).
pub const ROWS: u32 = 8;
pub const DEPTH: u32 = ROWS - 1;
/// Context rows one absorb launch set takes
/// (upstream `dspark.zig:20  pub const absorb_rows`).
pub const ABSORB_ROWS: u32 = 64;
/// Mini's four visit taps (upstream `dspark.zig:21  pub const taps`).
pub const TAPS: [u32; 4] = [5, 23, 41, 48];
/// The local rings retain the last 1,024 committed keys plus eight transient
/// draft keys (upstream `dspark.zig:23  pub const local_ring`).
pub const LOCAL_RING: u32 = 1024 + ROWS;

/// The global ring retains `capacity` committed keys plus eight transient
/// draft keys (upstream `dspark.zig:26  pub fn globalRing`).
#[must_use]
pub fn global_ring(capacity: u32) -> u32 {
    capacity.wrapping_add(ROWS)
}

/// Why a DSpark context was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DSparkContextFull,
    DraftContextGap,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DSparkContextFull => "DSparkContextFull",
            Error::DraftContextGap => "DraftContextGap",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// One stream's committed context host state: each layer's ring size, the
/// committed limit, and its span
/// (upstream `dspark.zig:201  pub const Context`, device buffers omitted).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Context {
    pub rings: [u32; 3],
    pub limit: u32,
    pub from: u64,
    pub end: u64,
}

/// The committed span returned by [`Context::admit`]
/// (upstream `dspark.zig:245  pub const Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub from: u64,
    pub end: u64,
}

impl Context {
    /// The host state `Context::init` builds for `capacity`, before device
    /// allocation: `rings[1]` adds `rows` transient slots
    /// (upstream `dspark.zig:211  pub fn init`).
    ///
    /// # Errors
    /// [`Error::DSparkContextFull`] for a zero capacity or one that would
    /// overflow the transient ring.
    pub fn host(capacity: u32) -> Result<Context> {
        if capacity == 0 || capacity > u32::MAX - ROWS {
            return Err(Error::DSparkContextFull);
        }
        Ok(Context {
            rings: [LOCAL_RING, global_ring(capacity), LOCAL_RING],
            limit: capacity,
            from: 0,
            end: 0,
        })
    }

    /// Reject overlap and overflow before device work; a gap restarts the
    /// committed span (upstream `dspark.zig:248  pub fn admit`).
    ///
    /// # Errors
    /// [`Error::DraftContextGap`] for an overlapping start,
    /// [`Error::DSparkContextFull`] past the committed limit,
    /// [`Error::Overflow`] past `u64::MAX`.
    pub fn admit(&self, start: u64, n: usize) -> Result<Span> {
        if start < self.end {
            return Err(Error::DraftContextGap);
        }
        let from = if start > self.end { start } else { self.from };
        let end = start
            .checked_add(n as u64)
            .ok_or(Error::Overflow)?;
        let span = end.checked_sub(from).ok_or(Error::Overflow)?;
        if span > u64::from(self.limit) {
            return Err(Error::DSparkContextFull);
        }
        Ok(Span { from, end })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dspark.zig:256  test "a rejected absorb leaves the context's span whole and the next one lands"`.
    #[test]
    fn a_rejected_absorb_leaves_the_contexts_span_whole_and_the_next_one_lands() {
        let mut c = Context {
            rings: [LOCAL_RING, global_ring(64), LOCAL_RING],
            limit: 64,
            from: 10,
            end: 20,
        };
        assert_eq!(Err(Error::DSparkContextFull), c.admit(100, 65));
        assert_eq!(Err(Error::DraftContextGap), c.admit(19, 1));
        assert_eq!((c.from, c.end), (10, 20));
        assert_eq!(
            Span { from: 10, end: 74 },
            c.admit(20, 54).unwrap()
        );
        let s = c.admit(100, 64).unwrap();
        assert_eq!((s.from, s.end), (100, 164));
        c.from = s.from;
        c.end = s.end;
        assert_eq!(Err(Error::DraftContextGap), c.admit(163, 1));
        assert_eq!(c.end, 164);
        // Transient block rows fit past the committed context limit without aliasing committed slots.
        assert_eq!(64 + ROWS, c.rings[1]);
        assert!(c.end + u64::from(ROWS) - c.from <= u64::from(c.rings[1]));
    }

    /// Port-added: the host context builds the same rings and refuses a zero
    /// or overflowing capacity.
    #[test]
    fn the_host_context_checks_capacity_and_builds_the_rings() {
        let c = Context::host(64).unwrap();
        assert_eq!(c.rings, [LOCAL_RING, 72, LOCAL_RING]);
        assert_eq!(c.limit, 64);
        assert_eq!(Context::host(0).err(), Some(Error::DSparkContextFull));
        assert_eq!(
            Context::host(u32::MAX).err(),
            Some(Error::DSparkContextFull)
        );
        assert_eq!(TAPS, [5, 23, 41, 48]);
        assert_eq!(DEPTH, 7);
    }
}
