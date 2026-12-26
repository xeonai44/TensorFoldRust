//! Qwen3.5 CUDA kept states' freed pinned buffers, kept whole for the next
//! save or disk recall of the same size.
//!
//! Port of the host buffer-list half of `zig/src/families/qwen3_5/cuda_spares.zig`
//! (125 lines): the exact-fit and smallest-at-least selection, giving buffers
//! back, the newest-two cap and trimming the largest first. Upstream stores
//! `cuda.HostBuffer` beside a `cuda.Driver`; the port is generic over an owned
//! spare buffer, so drops free the buffer without a driver call. The
//! prompt-cache hooks (`spare`/`trim`/`reuses`) over `cuda_reuse.Target`,
//! `cuda_keep.slots` and `cuda_snaps` stay CUDA-integration gaps (ADR-239).

/// A host buffer the spare list can hold; dropping it frees the buffer.
pub trait HostSpare {
    /// The buffer's byte length.
    fn spare_len(&self) -> usize;
}

impl HostSpare for Vec<u8> {
    fn spare_len(&self) -> usize {
        self.len()
    }
}

/// Freed pinned buffers, oldest first; one comes back only once no copy into
/// or out of it can still be queued.
///
/// Upstream: `cuda_spares.zig:7  pub const Spares`.
#[derive(Clone, Debug)]
pub struct Spares<B: HostSpare> {
    bufs: Vec<B>,
    /// the buffers this list keeps (`cuda_keep.zig` keeps more, of one size)
    pub limit: usize,
}

impl<B: HostSpare> Default for Spares<B> {
    fn default() -> Self {
        Spares {
            bufs: Vec::new(),
            limit: CAP,
        }
    }
}

/// The most buffers kept; the prompt cache's budget trims them further (`trim`).
///
/// Upstream: `cuda_spares.zig:13  Spares.cap`.
pub const CAP: usize = 2;

/// The fixed capacity of upstream's spare array (`Spares.most`).
///
/// Upstream: `cuda_spares.zig:14  Spares.most`.
pub const MOST: usize = 64;

impl<B: HostSpare> Spares<B> {
    /// An empty list keeping [`CAP`] buffers.
    #[must_use]
    pub fn new() -> Spares<B> {
        Spares::default()
    }

    /// The buffers currently held, oldest first.
    #[must_use]
    pub fn bufs(&self) -> &[B] {
        &self.bufs
    }

    /// How many buffers are held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bufs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bufs.is_empty()
    }

    /// The newest spare of exactly `len` bytes.
    ///
    /// Upstream: `cuda_spares.zig:17  fn find`.
    fn find(&self, len: usize) -> Option<usize> {
        self.bufs
            .iter()
            .rposition(|b| b.spare_len() == len)
    }

    fn remove(&mut self, i: usize) -> B {
        self.bufs.remove(i)
    }

    /// Whether a spare of exactly `len` bytes waits.
    ///
    /// Upstream: `cuda_spares.zig:34  pub fn fits`.
    #[must_use]
    pub fn fits(&self, len: usize) -> bool {
        self.find(len).is_some()
    }

    /// The smallest spare of at least `len` bytes, taken; `None` when none is
    /// that long.
    ///
    /// Upstream: `cuda_spares.zig:39  pub fn takeAtLeast`.
    pub fn take_at_least(&mut self, len: usize) -> Option<B> {
        let mut best: Option<usize> = None;
        for (i, b) in self.bufs.iter().enumerate() {
            if b.spare_len() >= len
                && best.is_none_or(|j| b.spare_len() < self.bufs[j].spare_len())
            {
                best = Some(i);
            }
        }
        Some(self.remove(best?))
    }

    /// A buffer of `len` bytes: a spare of that size, else `alloc(len)`.
    ///
    /// Upstream: `cuda_spares.zig:48  pub fn take` (the `cuda.HostBuffer.alloc`
    /// call becomes the caller's allocator).
    ///
    /// # Errors
    /// The allocator's error when it fails.
    pub fn take_with<E>(
        &mut self,
        len: usize,
        alloc: impl FnOnce(usize) -> Result<B, E>,
    ) -> Result<B, E> {
        match self.find(len) {
            Some(i) => Ok(self.remove(i)),
            None => alloc(len),
        }
    }

    /// A drained buffer back (no copy queued into or out of it); a full list
    /// frees its oldest.
    ///
    /// Upstream: `cuda_spares.zig:54  pub fn give`.
    pub fn give(&mut self, host: B) {
        if self.bufs.len() == self.limit {
            let old = self.remove(0);
            drop(old);
        }
        self.bufs.push(host);
    }

    /// The spares' bytes.
    ///
    /// Upstream: `cuda_spares.zig:64  pub fn bytes`.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.spare_len() as u64).sum()
    }

    /// Spares freed, the largest first, until at most `room` bytes stay.
    ///
    /// Upstream: `cuda_spares.zig:71  pub fn trim`.
    pub fn trim(&mut self, room: u64) {
        while self.bytes() > room && !self.bufs.is_empty() {
            let mut big = 0usize;
            for (i, b) in self.bufs.iter().enumerate().skip(1) {
                if b.spare_len() > self.bufs[big].spare_len() {
                    big = i;
                }
            }
            let old = self.remove(big);
            drop(old);
        }
    }

    /// Every spare freed: with the engine, after the prompt cache dropped its
    /// states.
    ///
    /// Upstream: `cuda_spares.zig:83  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.trim(0);
    }
}

/// A host copy's `len` bytes: from `spares` when the copy has a list, else
/// `alloc(len)` newly pinned.
///
/// Upstream: `cuda_spares.zig:89  pub fn pin`.
///
/// # Errors
/// The allocator's error when it fails.
pub fn pin<B: HostSpare, E>(
    spares: Option<&mut Spares<B>>,
    len: usize,
    alloc: impl FnOnce(usize) -> Result<B, E>,
) -> Result<B, E> {
    match spares {
        Some(s) => s.take_with(len, alloc),
        None => alloc(len),
    }
}

/// A drained host copy's buffer: back to its list, else freed.
///
/// Upstream: `cuda_spares.zig:94  pub fn release`.
pub fn release<B: HostSpare>(spares: Option<&mut Spares<B>>, host: B) {
    match spares {
        Some(s) => s.give(host),
        None => drop(host),
    }
}

/// The prompt cache's spare bytes (`cuda_snaps.zig`) counted with
/// `cuda_keep.slots`: upstream's `spare(ptr)`. The pointer hook needs the
/// port's `Target` bridge; the host sum is [`Spares::bytes`] plus the caller's
/// slot bytes.
///
/// Upstream: `cuda_spares.zig:105  pub fn spare`.
#[must_use]
pub fn spare_bytes<B: HostSpare>(spares: &Spares<B>, slot_bytes: u64) -> u64 {
    spares.bytes() + slot_bytes
}

/// Upstream's `reuses(ptr, at)` decision: a host save with a spare of its
/// exact size. The caller supplies whether the target is on device and the
/// save's length (`cuda_reuse.Layout.total`).
///
/// Upstream: `cuda_spares.zig:118  pub fn reuses`.
#[must_use]
pub fn reuses<B: HostSpare>(on_device: bool, spares: &Spares<B>, save_len: usize) -> bool {
    !on_device && spares.fits(save_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Counts {
        pins: usize,
        unpins: usize,
        next_id: usize,
    }

    struct MockBuf {
        id: usize,
        id_len: usize,
        counts: Rc<RefCell<Counts>>,
    }

    impl MockBuf {
        fn alloc(len: usize, counts: &Rc<RefCell<Counts>>) -> MockBuf {
            let mut c = counts.borrow_mut();
            c.pins += 1;
            c.next_id += 1;
            MockBuf {
                id: c.next_id,
                id_len: len,
                counts: Rc::clone(counts),
            }
        }
    }

    impl HostSpare for MockBuf {
        fn spare_len(&self) -> usize {
            self.id_len
        }
    }

    impl Drop for MockBuf {
        fn drop(&mut self) {
            self.counts.borrow_mut().unpins += 1;
        }
    }

    fn counts() -> Rc<RefCell<Counts>> {
        Rc::new(RefCell::new(Counts::default()))
    }

    /// Mirrors `cuda_spares_test.zig:178  test "Qwen kept spares: a drained copy's buffer goes to the next save of its size, which pins nothing"` at the host list surface.
    #[test]
    fn a_drained_copy_s_buffer_goes_to_the_next_save_of_its_size_which_pins_nothing() {
        let c = counts();
        let mut spares: Spares<MockBuf> = Spares::new();
        let first = pin(Some(&mut spares), 10, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        assert_eq!(1, c.borrow().pins);
        let buffer = first.id;
        release(Some(&mut spares), first);
        assert_eq!(0, c.borrow().unpins);
        assert_eq!(10, spares.bytes());
        assert!(reuses(false, &spares, 10) && !reuses(false, &spares, 11));
        let again = pin(Some(&mut spares), 10, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        assert_eq!(1, c.borrow().pins);
        assert_eq!(buffer, again.id);
        assert_eq!(0, spares.bytes());
        release(Some(&mut spares), again);
        spares.deinit();
        assert_eq!(c.borrow().pins, c.borrow().unpins);
    }

    /// Mirrors `cuda_spares_test.zig:244  test "Qwen kept spares: a save of another size pins a new buffer and leaves the spare for its own size"` at the host list surface.
    #[test]
    fn a_save_of_another_size_pins_a_new_buffer_and_leaves_the_spare_for_its_own_size() {
        let c = counts();
        let mut spares: Spares<MockBuf> = Spares::new();
        let ten = pin(Some(&mut spares), 10, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        let buffer = ten.id;
        release(Some(&mut spares), ten);
        let mut others = Vec::new();
        for at in [12usize, 9] {
            let buf = pin(Some(&mut spares), at, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
            assert_ne!(buf.id, buffer);
            assert_eq!(at, buf.id_len);
            assert_eq!(1, spares.len());
            assert!(spares.fits(10));
            others.push(buf);
        }
        assert_eq!(3, c.borrow().pins);
        let again = pin(Some(&mut spares), 10, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        assert_eq!(buffer, again.id);
        assert_eq!(3, c.borrow().pins);
        for buf in others {
            release(Some(&mut spares), buf);
        }
        release(Some(&mut spares), again);
    }

    /// Mirrors `cuda_spares_test.zig:265  test "Qwen kept spares: the list keeps the newest two buffers and frees the oldest"` at the host list surface.
    #[test]
    fn the_list_keeps_the_newest_two_buffers_and_frees_the_oldest() {
        let c = counts();
        let mut spares: Spares<MockBuf> = Spares::new();
        let mut kept = Vec::new();
        for at in [10usize, 11, 12] {
            kept.push(pin(Some(&mut spares), at, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap());
        }
        for buf in kept {
            release(Some(&mut spares), buf);
        }
        assert_eq!(CAP, spares.len());
        assert_eq!(1, c.borrow().unpins);
        assert!(!spares.fits(10) && spares.fits(11) && spares.fits(12));
        assert_eq!(23, spares.bytes());
    }

    /// Mirrors `cuda_spares_test.zig:279  test "Qwen kept spares: trim frees the largest first down to the cache's room, and teardown frees every one"` at the host list surface.
    #[test]
    fn trim_frees_the_largest_first_down_to_the_cache_s_room_and_teardown_frees_every_one() {
        let c = counts();
        let mut spares: Spares<MockBuf> = Spares::new();
        let a = pin(Some(&mut spares), 10, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        let b = pin(Some(&mut spares), 12, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        release(Some(&mut spares), a);
        release(Some(&mut spares), b);
        spares.trim(12); // both pass the room: the larger goes, the smaller fits it
        assert!(spares.fits(10) && !spares.fits(12));
        assert_eq!(1, c.borrow().unpins);
        spares.trim(10); // within the room: nothing goes
        assert_eq!(1, c.borrow().unpins);
        let again = pin(Some(&mut spares), 12, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
        release(Some(&mut spares), again);
        spares.deinit();
        assert_eq!(0, spares.bytes());
        assert_eq!(c.borrow().pins, c.borrow().unpins);
    }

    /// Port-added: covers `takeAtLeast`'s smallest-fit choice and `release(None, ...)` freeing directly, used by `cuda_keep.room`.
    #[test]
    fn take_at_least_takes_the_smallest_spare_that_fits_and_release_without_a_list_frees() {
        let c = counts();
        let mut spares: Spares<MockBuf> = Spares {
            bufs: Vec::new(),
            limit: MOST,
        };
        for at in [12usize, 10, 16] {
            let b = pin(None, at, |n| Ok::<_, ()>(MockBuf::alloc(n, &c))).unwrap();
            release(Some(&mut spares), b);
        }
        assert_eq!(3, c.borrow().pins);
        assert_eq!(3, spares.len());
        let got = spares.take_at_least(10).unwrap();
        assert_eq!(10, got.id_len);
        assert_eq!(2, spares.len());
        let got2 = spares.take_at_least(11).unwrap();
        assert_eq!(12, got2.id_len);
        assert!(spares.take_at_least(17).is_none());
        let only = spares.take_at_least(0).unwrap();
        assert_eq!(16, only.id_len);
        assert!(spares.is_empty());
        release(None, only);
        assert_eq!(1, c.borrow().unpins);
        assert_eq!(spares.bytes(), 0);
    }
}
