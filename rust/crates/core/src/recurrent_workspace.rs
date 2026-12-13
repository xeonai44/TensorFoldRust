//! Recurrent scratch leases share one ordered queue; physical disposal
//! requires its completion watermark.
//!
//! Port of `zig/src/core/recurrent_workspace.zig` (215 lines). The generic
//! `Workspace(Resource)` becomes `Workspace<Resource>`, and the duck-typed
//! provider becomes the [`Provider`] trait.

/// A recurrent-workspace failure.
///
/// Upstream: the error sets of `recurrent_workspace.zig` (plus the checked
/// arithmetic's overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidRecurrentWindow,
    ForeignRecurrentQueue,
    InvalidRecurrentLease,
    StaleRecurrentLease,
    RecurrentLeaseReleased,
    EmptyRecurrentScratch,
    RecurrentScratchInFlight,
    RecurrentScratchLeased,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidRecurrentWindow => "invalid recurrent window",
            Error::ForeignRecurrentQueue => "foreign recurrent queue",
            Error::InvalidRecurrentLease => "invalid recurrent lease",
            Error::StaleRecurrentLease => "stale recurrent lease",
            Error::RecurrentLeaseReleased => "recurrent lease released",
            Error::EmptyRecurrentScratch => "empty recurrent scratch",
            Error::RecurrentScratchInFlight => "recurrent scratch in flight",
            Error::RecurrentScratchLeased => "recurrent scratch leased",
            Error::Overflow => "overflow",
        })
    }
}

impl std::error::Error for Error {}

/// The power-of-two class a window's rows take.
///
/// Upstream: `recurrent_workspace.zig:4  pub fn rowClass`.
pub fn row_class(rows: usize, maximum: usize) -> Result<usize, Error> {
    if rows == 0 || rows > maximum {
        return Err(Error::InvalidRecurrentWindow);
    }
    let class = rows.checked_next_power_of_two().ok_or(Error::Overflow)?;
    Ok(maximum.min(class))
}

/// A window's verify log and rollback copy in one block: only a one-row
/// window has a copy, past the log's first row.
///
/// Upstream: `recurrent_workspace.zig:10  pub const Overlay`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overlay {
    pub before_at: usize,
    pub bytes: usize,
}

impl Overlay {
    /// `state` bytes a copy, `row_log` bytes a window row's log, `rows` the
    /// widest window's rows.
    ///
    /// Upstream: `recurrent_workspace.zig:15  pub fn init`.
    pub fn init(state: usize, row_log: usize, rows: usize) -> Overlay {
        let at = row_log.next_multiple_of(256);
        Overlay {
            before_at: at,
            bytes: (at + state).max(row_log * rows),
        }
    }
}

/// A source and sink of scratch resources.
///
/// Upstream: the `provider` parameter's `allocate`/`dispose` of
/// `recurrent_workspace.zig:57`.
pub trait Provider {
    /// What a lease holds.
    type Resource;
    /// Why an allocation failed.
    type Error;

    /// Allocates `bytes`.
    ///
    /// # Errors
    /// The provider's own refusal.
    fn allocate(&mut self, bytes: usize) -> Result<Self::Resource, Self::Error>;

    /// Frees a resource.
    fn dispose(&mut self, resource: &mut Self::Resource);
}

/// A workspace failure, or the provider's own.
///
/// Upstream: the inferred error union of `acquire` (`recurrent_workspace.zig:57`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireError<E> {
    Workspace(Error),
    Provider(E),
}

impl<E: std::fmt::Display> std::fmt::Display for AcquireError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AcquireError::Workspace(e) => e.fmt(f),
            AcquireError::Provider(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for AcquireError<E> {}

impl<E> From<Error> for AcquireError<E> {
    fn from(e: Error) -> AcquireError<E> {
        AcquireError::Workspace(e)
    }
}

/// A held scratch slot; its generation makes an old lease stale.
///
/// Upstream: `recurrent_workspace.zig:24  pub const Lease`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lease {
    pub slot: usize,
    pub generation: u64,
}

#[derive(Debug)]
struct Entry<Resource> {
    resource: Option<Resource>,
    bytes: usize,
    generation: u64,
    leased: bool,
    last_use: u64,
}

/// The ordered scratch queue of one domain.
///
/// Upstream: `recurrent_workspace.zig:21  pub fn Workspace`.
#[derive(Debug)]
pub struct Workspace<Resource> {
    domain: usize,
    entries: Vec<Entry<Resource>>,
    issued: u64,
    completed: u64,
    /// Resident bytes a miss may reach before it frees idle scratch first
    /// (0: it always frees first).
    pub cap: usize,
}

impl<Resource> Workspace<Resource> {
    /// An empty queue for `domain`.
    ///
    /// Upstream: `recurrent_workspace.zig:40  pub fn init`.
    pub fn new(domain: usize) -> Workspace<Resource> {
        Workspace {
            domain,
            entries: Vec::new(),
            issued: 0,
            completed: 0,
            cap: 0,
        }
    }

    fn check(&self, domain: usize) -> Result<(), Error> {
        if domain != self.domain {
            return Err(Error::ForeignRecurrentQueue);
        }
        Ok(())
    }

    /// The slot a lease names, checked for domain, generation and release.
    ///
    /// Upstream: `recurrent_workspace.zig:48  fn entry`.
    fn slot(&self, domain: usize, lease: Lease) -> Result<usize, Error> {
        self.check(domain)?;
        if lease.slot >= self.entries.len() {
            return Err(Error::InvalidRecurrentLease);
        }
        let e = &self.entries[lease.slot];
        if e.generation != lease.generation {
            return Err(Error::StaleRecurrentLease);
        }
        if !e.leased || e.resource.is_none() {
            return Err(Error::RecurrentLeaseReleased);
        }
        Ok(lease.slot)
    }

    /// A lease of an idle slot of `bytes`, or of a new one, freeing idle
    /// scratch first when the cap would be passed.
    ///
    /// Upstream: `recurrent_workspace.zig:57  pub fn acquire`.
    ///
    /// # Errors
    /// A foreign domain, an empty size, an exhausted generation, or the
    /// provider's refusal.
    pub fn acquire<P>(
        &mut self,
        domain: usize,
        bytes: usize,
        provider: &mut P,
    ) -> Result<Lease, AcquireError<P::Error>>
    where
        P: Provider<Resource = Resource>,
    {
        self.check(domain)?;
        if bytes == 0 {
            return Err(AcquireError::Workspace(Error::EmptyRecurrentScratch));
        }
        for (i, e) in self.entries.iter_mut().enumerate() {
            if e.leased || e.resource.is_none() || e.bytes != bytes {
                continue;
            }
            let generation = e
                .generation
                .checked_add(1)
                .ok_or(AcquireError::Workspace(Error::Overflow))?;
            e.generation = generation;
            e.leased = true;
            return Ok(Lease {
                slot: i,
                generation,
            });
        }
        if self.resident_bytes() + bytes > self.cap {
            self.collect(domain, provider)?;
        }
        let at = self.entries.iter().position(|e| e.resource.is_none());
        let previous = at.map_or(0, |i| self.entries[i].generation);
        let generation = previous
            .checked_add(1)
            .ok_or(AcquireError::Workspace(Error::Overflow))?;
        let resource = provider.allocate(bytes).map_err(AcquireError::Provider)?;
        let value = Entry {
            resource: Some(resource),
            bytes,
            generation,
            leased: true,
            last_use: 0,
        };
        let i = match at {
            Some(i) => {
                self.entries[i] = value;
                i
            }
            None => {
                self.entries.push(value);
                self.entries.len() - 1
            }
        };
        Ok(Lease {
            slot: i,
            generation,
        })
    }

    /// The resource a lease holds.
    ///
    /// Upstream: `recurrent_workspace.zig:82  pub fn view`.
    pub fn view(&self, domain: usize, lease: Lease) -> Result<&Resource, Error> {
        let i = self.slot(domain, lease)?;
        Ok(self.entries[i]
            .resource
            .as_ref()
            .expect("a checked lease has a resource"))
    }

    /// Marks the lease used at a new epoch.
    ///
    /// Upstream: `recurrent_workspace.zig:86  pub fn markUsed`.
    pub fn mark_used(&mut self, domain: usize, lease: Lease) -> Result<(), Error> {
        let i = self.slot(domain, lease)?;
        let epoch = self.issued.checked_add(1).ok_or(Error::Overflow)?;
        self.issued = epoch;
        self.entries[i].last_use = epoch;
        Ok(())
    }

    /// Whether the lease's last use is covered by the completion watermark.
    ///
    /// Upstream: `recurrent_workspace.zig:93  pub fn reclaimable`.
    pub fn reclaimable(&self, domain: usize, lease: Lease) -> Result<bool, Error> {
        let i = self.slot(domain, lease)?;
        Ok(self.entries[i].last_use <= self.completed)
    }

    /// Gives the lease back (the resource stays for reuse).
    ///
    /// Upstream: `recurrent_workspace.zig:97  pub fn release`.
    pub fn release(&mut self, domain: usize, lease: Lease) -> Result<(), Error> {
        let i = self.slot(domain, lease)?;
        self.entries[i].leased = false;
        Ok(())
    }

    /// Call only after a successful wait covering every previously marked use
    /// on this queue.
    ///
    /// Upstream: `recurrent_workspace.zig:102  pub fn complete`.
    pub fn complete(&mut self, domain: usize) -> Result<(), Error> {
        self.check(domain)?;
        self.completed = self.issued;
        Ok(())
    }

    /// Disposes every unleased resource whose last use is complete.
    ///
    /// Upstream: `recurrent_workspace.zig:107  pub fn collect`.
    pub fn collect<P>(&mut self, domain: usize, provider: &mut P) -> Result<(), Error>
    where
        P: Provider<Resource = Resource>,
    {
        self.check(domain)?;
        for e in &mut self.entries {
            if e.leased || e.resource.is_none() || e.last_use > self.completed {
                continue;
            }
            provider.dispose(e.resource.as_mut().expect("a resource"));
            e.resource = None;
            e.bytes = 0;
        }
        Ok(())
    }

    /// The bytes of every resident resource.
    ///
    /// Upstream: `recurrent_workspace.zig:117  pub fn residentBytes`.
    pub fn resident_bytes(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.resource.is_some())
            .map(|e| e.bytes)
            .sum()
    }

    /// Disposes everything, refusing in-flight or leased scratch.
    ///
    /// Upstream: `recurrent_workspace.zig:125  pub fn deinit`.
    pub fn deinit<P>(&mut self, domain: usize, provider: &mut P) -> Result<(), Error>
    where
        P: Provider<Resource = Resource>,
    {
        self.check(domain)?;
        for e in &self.entries {
            if e.last_use > self.completed {
                return Err(Error::RecurrentScratchInFlight);
            }
            if e.leased {
                return Err(Error::RecurrentScratchLeased);
            }
        }
        self.collect(domain, provider)?;
        self.entries.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct FakeResource {
        id: usize,
        bytes: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FakeError {
        InjectedAllocation,
    }

    #[derive(Default)]
    struct Fake {
        allocs: usize,
        frees: usize,
        fail: bool,
    }

    impl Provider for Fake {
        type Resource = FakeResource;
        type Error = FakeError;

        fn allocate(&mut self, bytes: usize) -> Result<FakeResource, FakeError> {
            if self.fail {
                return Err(FakeError::InjectedAllocation);
            }
            self.allocs += 1;
            Ok(FakeResource {
                id: self.allocs,
                bytes,
            })
        }

        fn dispose(&mut self, _: &mut FakeResource) {
            self.frees += 1;
        }
    }

    /// Upstream: `recurrent_workspace.zig:153  test "recurrent workspace:
    /// pending leases reuse one queue but cannot be freed before its
    /// completion"`.
    #[test]
    fn pending_leases_reuse_one_queue_but_cannot_be_freed_before_completion() {
        let mut f = Fake::default();
        let mut p: Workspace<FakeResource> = Workspace::new(7);
        let one = p.acquire(7, 1024, &mut f).expect("a lease");
        let id = p.view(7, one).expect("a view").id;
        p.mark_used(7, one).expect("used");
        p.release(7, one).expect("released");
        p.collect(7, &mut f).expect("collected");
        assert_eq!(f.frees, 0);
        assert_eq!(
            p.acquire(8, 1024, &mut f),
            Err(AcquireError::Workspace(Error::ForeignRecurrentQueue))
        );
        let two = p.acquire(7, 1024, &mut f).expect("a lease");
        assert_eq!(id, p.view(7, two).expect("a view").id);
        assert_eq!(p.view(7, one), Err(Error::StaleRecurrentLease));
        assert_eq!(p.deinit(7, &mut f), Err(Error::RecurrentScratchInFlight));
        p.complete(7).expect("complete");
        assert_eq!(p.deinit(7, &mut f), Err(Error::RecurrentScratchLeased));
        p.release(7, two).expect("released");
        assert_eq!(p.release(7, two), Err(Error::RecurrentLeaseReleased));
        p.collect(7, &mut f).expect("collected");
        assert_eq!(f.allocs, 1);
        assert_eq!(f.frees, 1);
        p.deinit(7, &mut f).expect("deinit");
    }

    /// Upstream: `recurrent_workspace.zig:177  test "recurrent workspace:
    /// failed growth preserves a live lease and metadata allocation precedes
    /// resources"`. The metadata half has no Rust counterpart (a `Vec` push
    /// aborts on allocation failure), noted in the map.
    #[test]
    fn failed_growth_preserves_a_live_lease() {
        let mut f = Fake::default();
        let mut p: Workspace<FakeResource> = Workspace::new(9);
        let old = p.acquire(9, 32, &mut f).expect("a lease");
        f.fail = true;
        assert_eq!(
            p.acquire(9, 64, &mut f),
            Err(AcquireError::Provider(FakeError::InjectedAllocation))
        );
        assert_eq!(p.view(9, old).expect("a view").bytes, 32);
        p.release(9, old).expect("released");
        p.deinit(9, &mut f).expect("deinit");
    }

    /// Upstream: `recurrent_workspace.zig:194  test "recurrent overlay: a
    /// one-row window's log row and copy are apart, and the widest log fits"`.
    #[test]
    fn overlay_keeps_the_copy_apart_and_the_widest_log() {
        for (state, row_log, rows) in [
            (64usize << 20, 2usize << 20, 64usize),
            (147 << 20, 4 << 20, 64),
            (1000, 300, 2),
            (0, 1, 1),
        ] {
            let o = Overlay::init(state, row_log, rows);
            assert!(o.before_at >= row_log && o.before_at % 256 == 0);
            assert!(o.bytes >= o.before_at + state && o.bytes >= row_log * rows);
        }
        let o = Overlay::init(1000, 300, 2);
        assert_eq!(o.before_at, 512);
        assert_eq!(o.bytes, 1512);
    }

    /// Upstream: `recurrent_workspace.zig:205  test "recurrent workspace:
    /// every admitted window fits its power-of-two log class"`.
    #[test]
    fn every_admitted_window_fits_its_power_of_two_log_class() {
        for rows in 1..65 {
            let n = row_class(rows, 64).expect("a class");
            assert!(n >= rows && n <= 64);
            assert!(n.is_power_of_two());
            if rows > 1 {
                assert!(n < 2 * rows);
            }
        }
        assert_eq!(row_class(0, 64), Err(Error::InvalidRecurrentWindow));
        assert_eq!(row_class(65, 64), Err(Error::InvalidRecurrentWindow));
    }
}
