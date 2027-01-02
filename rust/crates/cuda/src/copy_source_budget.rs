//! Process-wide custody admission includes active, quarantined and
//! callback-disposal owners.
//!
//! Host-only port of `zig/src/cuda/copy_source_budget.zig` (41 lines). Upstream
//! holds the ledger in module statics under a blocking custody mutex; Rust
//! callers own a [`Custody`] value instead (labelled adaptation) so unit tests
//! and independent copy-source pools stay isolated.

/// Upstream: `copy_source_budget.zig:4  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub bytes: usize,
    pub nodes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            bytes: 1 << 30,
            nodes: 4096,
        }
    }
}

/// Why custody admission refused (upstream `error{CopySourceLimit}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopySourceLimit;

impl std::fmt::Display for CopySourceLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CopySourceLimit")
    }
}

impl std::error::Error for CopySourceLimit {}

/// Upstream's module-static `limits`/`bytes`/`nodes`/`mutex` as one owned
/// custody ledger.
#[derive(Debug)]
pub struct Custody {
    limits: Limits,
    bytes: usize,
    nodes: usize,
}

impl Default for Custody {
    fn default() -> Self {
        Custody::new()
    }
}

impl Custody {
    /// Fresh custody under the default limits.
    #[must_use]
    pub fn new() -> Custody {
        Custody {
            limits: Limits::default(),
            bytes: 0,
            nodes: 0,
        }
    }

    /// Reserves `size` bytes and `count` nodes when they fit the limits.
    ///
    /// Upstream: `copy_source_budget.zig:10  pub fn acquire`.
    ///
    /// # Errors
    /// [`CopySourceLimit`] when either limit would be exceeded.
    pub fn acquire(&mut self, size: usize, count: usize) -> Result<(), CopySourceLimit> {
        if size > self.limits.bytes.saturating_sub(self.bytes)
            || count > self.limits.nodes.saturating_sub(self.nodes)
        {
            return Err(CopySourceLimit);
        }
        self.bytes += size;
        self.nodes += count;
        Ok(())
    }

    /// Custody that already exists (a buffer a failed wait left in use)
    /// counts even past the limit.
    ///
    /// Upstream: `copy_source_budget.zig:19  pub fn charge`.
    pub fn charge(&mut self, size: usize) {
        self.bytes += size;
    }

    /// Upstream: `copy_source_budget.zig:23  pub fn release`.
    ///
    /// # Panics
    /// When releasing more than the ledger holds (upstream's debug assert).
    pub fn release(&mut self, size: usize, count: usize) {
        assert!(size <= self.bytes && count <= self.nodes);
        self.bytes -= size;
        self.nodes -= count;
    }

    /// Upstream: `copy_source_budget.zig:28  pub fn usage`.
    #[must_use]
    pub fn usage(&self) -> (usize, usize) {
        (self.bytes, self.nodes)
    }

    /// Test-only upstream `setForTest`: asserts the ledger is empty and
    /// replaces the limits.
    ///
    /// # Panics
    /// When custody is still held (upstream's debug assert).
    pub fn set_for_test(&mut self, value: Limits) {
        assert_eq!((self.bytes, self.nodes), (0, 0));
        self.limits = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream has no walk): admission, the hard cap, charges
    /// past the limit and exact release accounting.
    #[test]
    fn custody_admits_charges_and_releases_under_the_limits() {
        let mut c = Custody::default();
        assert_eq!((0, 0), c.usage());
        c.acquire(100, 2).unwrap();
        c.acquire(200, 3).unwrap();
        assert_eq!((300, 5), c.usage());
        c.charge(50);
        assert_eq!((350, 5), c.usage());
        c.release(100, 2);
        assert_eq!((250, 3), c.usage());

        // Acquire refuses past either limit; charge still counts past it.
        assert_eq!(Err(CopySourceLimit), c.acquire(1 << 30, 1));
        assert_eq!(Err(CopySourceLimit), c.acquire(1, 4094));
        c.charge(1 << 30);
        assert_eq!((1 << 30) + 250, c.usage().0);
        // Reset a fresh ledger with custom limits.
        let mut small = Custody::new();
        small.set_for_test(Limits {
            bytes: 16,
            nodes: 1,
        });
        small.acquire(16, 1).unwrap();
        assert_eq!(Err(CopySourceLimit), small.acquire(1, 0));
        assert_eq!(Err(CopySourceLimit), small.acquire(0, 1));
        small.release(16, 1);
        assert_eq!((0, 0), small.usage());
    }

    #[test]
    #[should_panic]
    fn release_past_the_ledger_panics() {
        let mut c = Custody::new();
        c.release(1, 0);
    }
}
