//! Qwen3.5 CUDA kept states' freed pinned buffers, kept whole for the next
//! save or disk recall of the same size.
//!
//! Port of `zig/src/families/qwen3_5/cuda_spares.zig` (125 lines) and the
//! lazy-save slot store slice of `cuda_keep.zig` over the safe host device
//! seam.

use std::cell::RefCell;

use crate::cuda_host::{Device, HostBuffer, HostError};
use crate::cuda_reuse::Target;

/// The most buffers kept; the prompt cache's budget trims them further
/// (`trim`).
///
/// Upstream: `cuda_spares.zig:13  Spares.cap` / `:14  Spares.most`.
pub const CAP: usize = 2;
pub const MOST: usize = 64;

/// Freed pinned buffers, oldest first; one comes back only once no copy into
/// or out of it can still be queued.
///
/// Upstream: `cuda_spares.zig:7  pub const Spares`.
#[derive(Clone, Debug)]
pub struct Spares {
    pub bufs: Vec<HostBuffer>,
    /// The buffers this list keeps (`cuda_keep.zig` keeps more, of one size).
    pub limit: usize,
}

impl Default for Spares {
    fn default() -> Spares {
        Spares {
            bufs: Vec::new(),
            limit: CAP,
        }
    }
}

impl Spares {
    /// A list keeping up to `limit` buffers (`cuda_keep.slots`: `most`).
    #[must_use]
    pub fn with_limit(limit: usize) -> Spares {
        Spares {
            bufs: Vec::new(),
            limit,
        }
    }

    /// The newest spare of exactly `len` bytes.
    fn find(&self, len: usize) -> Option<usize> {
        self.bufs.iter().rposition(|b| b.len == len)
    }

    fn remove(&mut self, i: usize) -> HostBuffer {
        self.bufs.remove(i)
    }

    /// Whether a spare of exactly `len` bytes waits.
    ///
    /// Upstream: `cuda_spares.zig:37  pub fn fits`.
    #[must_use]
    pub fn fits(&self, len: usize) -> bool {
        self.find(len).is_some()
    }

    /// The smallest spare of at least `len` bytes, taken; None when none is
    /// that long.
    ///
    /// Upstream: `cuda_spares.zig:42  pub fn takeAtLeast`.
    pub fn take_at_least(&mut self, len: usize) -> Option<HostBuffer> {
        let mut best: Option<usize> = None;
        for (i, b) in self.bufs.iter().enumerate() {
            if b.len >= len && best.is_none_or(|j| b.len < self.bufs[j].len) {
                best = Some(i);
            }
        }
        let i = best?;
        Some(self.remove(i))
    }

    /// A buffer of `len` bytes: a spare of that size, else newly pinned
    /// memory.
    ///
    /// Upstream: `cuda_spares.zig:52  pub fn take`.
    ///
    /// # Errors
    /// The driver's pinned-allocation refusal.
    pub fn take(&mut self, device: &dyn Device, len: usize) -> Result<HostBuffer, HostError> {
        if let Some(i) = self.find(len) {
            return Ok(self.remove(i));
        }
        device.host_alloc(len)
    }

    /// A drained buffer back (no copy queued into or out of it); a full list
    /// frees its oldest.
    ///
    /// Upstream: `cuda_spares.zig:60  pub fn give`.
    pub fn give(&mut self, device: &dyn Device, host: HostBuffer) {
        if self.bufs.len() == self.limit {
            let old = self.remove(0);
            device.host_free(old);
        }
        self.bufs.push(host);
    }

    /// The spares' bytes.
    ///
    /// Upstream: `cuda_spares.zig:70  pub fn bytes`.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.len as u64).sum()
    }

    /// Spares freed, the largest first, until at most `room` bytes stay.
    ///
    /// Upstream: `cuda_spares.zig:78  pub fn trim`.
    pub fn trim(&mut self, device: &dyn Device, room: u64) {
        while self.bytes() > room {
            let mut big = 0usize;
            for i in 1..self.bufs.len() {
                if self.bufs[i].len > self.bufs[big].len {
                    big = i;
                }
            }
            let old = self.remove(big);
            device.host_free(old);
        }
    }

    /// Every spare freed: with the engine, after the prompt cache dropped its
    /// states.
    ///
    /// Upstream: `cuda_spares.zig:91  pub fn deinit`.
    pub fn deinit(&mut self, device: &dyn Device) {
        self.trim(device, 0);
    }

    /// The number of spares held.
    #[must_use]
    pub fn n(&self) -> usize {
        self.bufs.len()
    }
}

thread_local! {
    /// Recurrent-state buffers (all one size) between uses; the prompt cache
    /// counts and trims them as spare storage
    /// (`cuda_keep.zig:24  pub var slots`).
    static SLOTS: RefCell<Spares> = RefCell::new(Spares::with_limit(MOST));
}

/// The lazy keep slots' bytes (`cuda_keep.slots.bytes()`).
#[must_use]
pub fn slots_bytes() -> u64 {
    SLOTS.with(|s| s.borrow().bytes())
}

/// Trim the lazy keep slots to `room` bytes.
pub fn slots_trim(device: &dyn Device, room: u64) {
    SLOTS.with(|s| s.borrow_mut().trim(device, room));
}

/// `cuda_keep.on()`: the lazy save switch (`TF_QWEN_LAZY_SAVE`); the lazy
/// save path's own tests stay unported, so the switch reads off.
#[must_use]
pub fn keep_on() -> bool {
    false
}

/// A host copy's `len` bytes: from `spares` when the copy has a list, else
/// newly pinned.
///
/// Upstream: `cuda_spares.zig:100  pub fn pin`.
///
/// # Errors
/// The driver's pinned-allocation refusal.
pub fn pin(
    spares: Option<&mut Spares>,
    device: &dyn Device,
    len: usize,
) -> Result<HostBuffer, HostError> {
    match spares {
        Some(s) => s.take(device, len),
        None => device.host_alloc(len),
    }
}

/// A drained host copy's buffer: back to its list, else freed.
///
/// Upstream: `cuda_spares.zig:105  pub fn release`.
pub fn release(spares: Option<&mut Spares>, device: &dyn Device, host: HostBuffer) {
    match spares {
        Some(s) => s.give(device, host),
        None => device.host_free(host),
    }
}

/// The prompt cache's spare bytes (`cuda_snaps.zig`): counted inside its
/// budget, `cuda_keep.zig`'s free slots too.
///
/// Upstream: `cuda_spares.zig:113  pub fn spare`.
#[must_use]
pub fn spare(target: &Target) -> u64 {
    target.spares.bytes() + slots_bytes()
}

/// The prompt cache's trim: spares freed until at most `room` bytes stay,
/// `cuda_keep.zig`'s free slots first.
///
/// Upstream: `cuda_spares.zig:118  pub fn trim`.
pub fn trim(target: &mut Target, room: u64) {
    let device = target.engine.device.clone();
    let spare_bytes = target.spares.bytes();
    slots_trim(device.as_ref(), room.saturating_sub(spare_bytes));
    let slot_bytes = slots_bytes();
    target
        .spares
        .trim(device.as_ref(), room.saturating_sub(slot_bytes));
}

/// Whether a save at `at` takes a spare: a host save, with a spare of its
/// exact size.
///
/// Upstream: `cuda_spares.zig:126  pub fn reuses`.
#[must_use]
pub fn reuses(target: &Target, at: u32) -> bool {
    !target.on_device() && target.spares.fits(crate::cuda_reuse::bytes(target, at) as usize)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_disk;
    use crate::cuda_host::{
        Copy2D, Device, DeviceBuffer, HostBuffer, HostError, ReuseError,
    };
    use crate::cuda_reuse::{self as reuse, Cache, Copy, Engine, Paged, Target};
    use crate::cuda_sm110::Geometry;
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::rc::Rc;
    use tensorfold_core::prompt_rules::Rules;
    use tensorfold_core::rows_image::Range;
    use tensorfold_lanes::prompt_cache::Store;

    const OWNER: u64 = 0x10_0000;
    const PAGE_TOKENS: usize = 16;

    #[derive(Default)]
    struct MockState {
        next: u64,
        regions: Vec<(u64, Vec<u8>)>,
        host_live: usize,
        pins: usize,
        unpins: usize,
        copies: usize,
        fail_at: usize,
        stuck: bool,
    }

    #[derive(Clone)]
    struct MockDevice {
        st: Rc<RefCell<MockState>>,
    }

    impl MockDevice {
        fn new() -> MockDevice {
            MockDevice {
                st: Rc::new(RefCell::new(MockState {
                    next: 0x100_000,
                    fail_at: usize::MAX,
                    ..MockState::default()
                })),
            }
        }
        fn reset(&self) {
            let mut s = self.st.borrow_mut();
            s.regions.clear();
            s.host_live = 0;
            s.pins = 0;
            s.unpins = 0;
            s.copies = 0;
            s.fail_at = usize::MAX;
            s.stuck = false;
        }
        fn alloc_region(&self, len: usize, fill: u8) -> u64 {
            let mut s = self.st.borrow_mut();
            let ptr = s.next;
            s.next += len as u64 + 256;
            s.regions.push((ptr, vec![fill; len]));
            ptr
        }
        fn fill_region(&self, ptr: u64, byte: u8) {
            let mut s = self.st.borrow_mut();
            if let Some((_, b)) = s.regions.iter_mut().find(|(p, _)| *p == ptr) {
                b.fill(byte);
            }
        }
        fn region(&self, ptr: u64, len: usize) -> Vec<u8> {
            let mut out = vec![0u8; len];
            self.read_mem(ptr, &mut out).unwrap();
            out
        }
        fn pins(&self) -> usize {
            self.st.borrow().pins
        }
        fn unpins(&self) -> usize {
            self.st.borrow().unpins
        }
        fn copies(&self) -> usize {
            self.st.borrow().copies
        }
        fn set_fail_at(&self, n: usize) {
            self.st.borrow_mut().fail_at = n;
        }
        fn set_stuck(&self, stuck: bool) {
            self.st.borrow_mut().stuck = stuck;
        }
        fn next_copy(&self) -> bool {
            let mut s = self.st.borrow_mut();
            s.copies += 1;
            s.copies - 1 < s.fail_at
        }
    }

    impl MockState {
        fn copy_inner(&mut self, src: u64, dst: u64, len: usize) -> Result<(), HostError> {
            if len == 0 {
                return Ok(());
            }
            let data = {
                let Some((p, b)) = self
                    .regions
                    .iter()
                    .find(|(p, b)| src >= *p && src + len as u64 <= *p + b.len() as u64)
                else {
                    return Err(HostError::Invalid);
                };
                let off = (src - *p) as usize;
                b[off..off + len].to_vec()
            };
            let Some((p, b)) = self
                .regions
                .iter_mut()
                .find(|(p, b)| dst >= *p && dst + len as u64 <= *p + b.len() as u64)
            else {
                return Err(HostError::Invalid);
            };
            let off = (dst - *p) as usize;
            b[off..off + len].copy_from_slice(&data);
            Ok(())
        }
    }

    impl Device for MockDevice {
        fn host_alloc(&self, len: usize) -> Result<HostBuffer, HostError> {
            let mut s = self.st.borrow_mut();
            if s.host_live >= 8 {
                return Err(HostError::Invalid);
            }
            let ptr = s.next;
            s.next += len as u64 + 256;
            s.regions.push((ptr, vec![0x5a; len]));
            s.host_live += 1;
            s.pins += 1;
            Ok(HostBuffer { ptr, len })
        }
        fn host_free(&self, host: HostBuffer) {
            let mut s = self.st.borrow_mut();
            if let Some(i) = s.regions.iter().position(|(p, _)| *p == host.ptr) {
                s.regions.remove(i);
                s.host_live = s.host_live.saturating_sub(1);
                s.unpins += 1;
            }
        }
        fn copy_dtoh(&self, dst_host: u64, src_dev: u64, len: usize) -> Result<(), HostError> {
            if !self.next_copy() {
                return Err(HostError::NotReady);
            }
            self.st.borrow_mut().copy_inner(src_dev, dst_host, len)
        }
        fn copy_htod(&self, dst_dev: u64, src_host: u64, len: usize) -> Result<(), HostError> {
            if !self.next_copy() {
                return Err(HostError::NotReady);
            }
            self.st.borrow_mut().copy_inner(src_host, dst_dev, len)
        }
        fn copy_dtod(&self, dst_dev: u64, src_dev: u64, len: usize) -> Result<(), HostError> {
            if !self.next_copy() {
                return Err(HostError::NotReady);
            }
            self.st.borrow_mut().copy_inner(src_dev, dst_dev, len)
        }
        fn copy_2d(&self, m: &Copy2D) -> Result<(), HostError> {
            if !self.next_copy() {
                return Err(HostError::NotReady);
            }
            let mut s = self.st.borrow_mut();
            for h in 0..m.height {
                s.copy_inner(
                    m.src + (h * m.src_pitch) as u64,
                    m.dst + (h * m.dst_pitch) as u64,
                    m.width,
                )?;
            }
            Ok(())
        }
        fn sync(&self) -> Result<(), HostError> {
            if self.st.borrow().stuck {
                Err(HostError::NotReady)
            } else {
                Ok(())
            }
        }
        fn read_mem(&self, addr: u64, out: &mut [u8]) -> Result<(), HostError> {
            let s = self.st.borrow();
            let Some((p, b)) = s
                .regions
                .iter()
                .find(|(p, b)| addr >= *p && addr + out.len() as u64 <= *p + b.len() as u64)
            else {
                return Err(HostError::Invalid);
            };
            let off = (addr - *p) as usize;
            out.copy_from_slice(&b[off..off + out.len()]);
            Ok(())
        }
        fn write_mem(&self, addr: u64, data: &[u8]) -> Result<(), HostError> {
            let mut s = self.st.borrow_mut();
            let Some((p, b)) = s
                .regions
                .iter_mut()
                .find(|(p, b)| addr >= *p && addr + data.len() as u64 <= *p + b.len() as u64)
            else {
                return Err(HostError::Invalid);
            };
            let off = (addr - *p) as usize;
            b[off..off + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    /// Three linear layers then attention, twice: the 27B's pattern at a
    /// test's size.
    fn test_geometry() -> Geometry {
        let mut g = Geometry {
            hidden: 256,
            k_heads: 2,
            v_heads: 4,
            q_heads: 4,
            kv_heads: 2,
            layers: 8,
            first: 0,
            whole: 0,
            ..Geometry::default()
        };
        for i in 0..g.layers {
            g.linear[i] = i % 4 != 3;
        }
        g
    }

    struct Fixture {
        mock: MockDevice,
        dev: Rc<dyn Device>,
        e: Engine,
        cache: Rc<RefCell<Cache>>,
        t: Rc<RefCell<Target>>,
        state_ptr: u64,
        kv_ptr: u64,
        state_len: usize,
        kv_len: usize,
    }

    impl Fixture {
        fn init(kv8: bool, paged: bool) -> Fixture {
            let mock = MockDevice::new();
            mock.reset();
            let dev: Rc<dyn Device> = Rc::new(mock.clone());
            let g = test_geometry();
            let state_len = g.state_bytes();
            let kv_len = if paged {
                4 * g.kv_bytes(PAGE_TOKENS, kv8)
            } else {
                g.kv_bytes(64, kv8)
            };
            let state_ptr = mock.alloc_region(state_len, 0);
            let kv_ptr = mock.alloc_region(kv_len, 0);
            let cache = Rc::new(RefCell::new(Cache {
                cap: 64,
                len: 0,
                last: None,
                pend: 0,
                delta: 0,
                paged: if paged {
                    Some(Paged {
                        base: kv_ptr,
                        table: DeviceBuffer {
                            ptr: 0,
                            len: 0,
                            borrowed: true,
                        },
                        ids: vec![3, 0, 2, 1],
                        tokens: PAGE_TOKENS,
                        own_ids: false,
                    })
                } else {
                    None
                },
                state: DeviceBuffer {
                    ptr: state_ptr,
                    len: state_len,
                    borrowed: false,
                },
                kv: DeviceBuffer {
                    ptr: kv_ptr,
                    len: kv_len,
                    borrowed: false,
                },
            }));
            let e = Engine {
                device: dev.clone(),
                g,
                kv8,
            };
            let mut target = Target::new(e.clone());
            target.caches.insert(OWNER, cache.clone());
            Fixture {
                mock,
                dev,
                e,
                cache,
                t: Rc::new(RefCell::new(target)),
                state_ptr,
                kv_ptr,
                state_len,
                kv_len,
            }
        }

        fn deinit(&mut self) {
            self.t.borrow_mut().spares.deinit(self.dev.as_ref());
        }

        fn fill(&mut self, at: usize, seed: u8) {
            let state: Vec<u8> = (0..self.state_len)
                .map(|i| i.wrapping_mul(31).wrapping_add(seed as usize) as u8)
                .collect();
            self.mock.write_mem(self.state_ptr, &state).unwrap();
            let kv: Vec<u8> = (0..self.kv_len)
                .map(|i| {
                    i.wrapping_mul(17)
                        .wrapping_add(seed as usize * 3) as u8
                })
                .collect();
            self.mock.write_mem(self.kv_ptr, &kv).unwrap();
            self.cache.borrow_mut().len = at;
        }

        fn save(&mut self, at: usize) -> Result<Copy, ReuseError> {
            self.cache.borrow_mut().len = at;
            self.t.borrow_mut().save(OWNER, at as u32)
        }

        fn drop_copy(&mut self, c: Copy) {
            self.t.borrow_mut().drop_copy(c);
        }

        fn bytes(&self, at: u32) -> usize {
            reuse::bytes(&self.t.borrow(), at) as usize
        }

        fn restore(&mut self, c: &mut Copy) -> Result<(), ReuseError> {
            reuse::restore_cache(&self.e, &mut self.cache.borrow_mut(), c, &[])
        }
    }

    /// Mirrors `cuda_spares_test.zig:52  test "Qwen kept spares: a drained copy's buffer goes to the next save of its size, which pins nothing"`.
    #[test]
    fn qwen_kept_spares_a_drained_copys_buffer_goes_to_the_next_save_of_its_size_which_pins_nothing() {
        let mut f = Fixture::init(false, false);
        f.fill(10, 1);
        let mut first = f.save(10).unwrap();
        assert_eq!(1, f.mock.pins());
        f.restore(&mut first).unwrap();
        let buffer = first.host.ptr;
        f.drop_copy(first);
        assert_eq!(0, f.mock.unpins());
        assert_eq!(f.bytes(10) as u64, spare(&f.t.borrow()));
        assert!(reuses(&f.t.borrow(), 10) && !reuses(&f.t.borrow(), 11));
        let again = f.save(10).unwrap();
        assert_eq!(1, f.mock.pins());
        assert_eq!(buffer, again.host.ptr);
        assert_eq!(0, spare(&f.t.borrow()));
        f.drop_copy(again);
        f.deinit();
        assert_eq!(f.mock.pins(), f.mock.unpins());
    }

    /// Mirrors `cuda_spares_test.zig:75  test "Qwen kept spares: a buffer a copy may still use stays out of the list until a wait proves it drained"`.
    #[test]
    fn qwen_kept_spares_a_buffer_a_copy_may_still_use_stays_out_of_the_list_until_a_wait_proves_it_drained()
    {
        let mut f = Fixture::init(false, false);
        f.fill(10, 2);
        // a restore whose later copies fail on a stream that will not drain:
        // its drop quarantines the buffer
        let mut read = f.save(10).unwrap();
        let fail_at = f.mock.copies() + 2;
        f.mock.set_fail_at(fail_at);
        f.mock.set_stuck(true);
        assert_eq!(Err(ReuseError::NotReady), f.restore(&mut read));
        let held = crate::cuda_host::retained();
        f.drop_copy(read);
        assert_eq!(held + 1, crate::cuda_host::retained());
        assert!(
            f.t.borrow().spares.n() == 0 && !reuses(&f.t.borrow(), 10)
        );
        f.mock.set_fail_at(usize::MAX);
        f.mock.set_stuck(false);
        let next = f.save(10).unwrap();
        assert_eq!(2, f.mock.pins()); // new memory, not the buffer the stuck restore may read
        f.e.stream_synchronize().unwrap(); // a wait that drains: quarantine frees the old buffer, not the list
        assert_eq!(held, crate::cuda_host::retained());
        assert_eq!(1, f.mock.unpins());
        f.drop_copy(next);
        // a save that took the spare and failed on a stuck stream: the buffer
        // goes to quarantine, not back
        f.mock.set_fail_at(f.mock.copies() + 1);
        f.mock.set_stuck(true);
        assert_eq!(ReuseError::NotReady, f.save(10).unwrap_err());
        assert!(
            f.t.borrow().spares.n() == 0
                && crate::cuda_host::retained() == held + 1
        );
        f.mock.set_fail_at(usize::MAX);
        f.mock.set_stuck(false);
        f.e.stream_synchronize().unwrap();
        assert_eq!(2, f.mock.unpins());
        // a failed save whose stream drains gives its buffer back: the wait
        // proved no copy into it is queued
        f.mock.set_fail_at(f.mock.copies() + 1);
        assert_eq!(ReuseError::NotReady, f.save(10).unwrap_err());
        f.mock.set_fail_at(usize::MAX);
        assert!(f.t.borrow().spares.n() == 1 && reuses(&f.t.borrow(), 10));
        assert_eq!(3, f.mock.pins());
        let last = f.save(10).unwrap();
        f.drop_copy(last);
        assert_eq!(3, f.mock.pins());
        f.deinit();
    }

    /// Mirrors `cuda_spares_test.zig:124  test "Qwen kept spares: a save of another size pins a new buffer and leaves the spare for its own size"`.
    #[test]
    fn qwen_kept_spares_a_save_of_another_size_pins_a_new_buffer_and_leaves_the_spare_for_its_own_size()
    {
        let mut f = Fixture::init(false, false);
        f.fill(12, 3);
        let ten = f.save(10).unwrap();
        let buffer = ten.host.ptr;
        f.drop_copy(ten);
        let mut others = Vec::new();
        for at in [12usize, 9] {
            let c = f.save(at).unwrap();
            assert!(c.host.ptr != buffer && c.host.len == f.bytes(at as u32));
            assert!(f.t.borrow().spares.n() == 1 && f.t.borrow().spares.fits(f.bytes(10)));
            others.push(c);
        }
        assert_eq!(3, f.mock.pins());
        let again = f.save(10).unwrap();
        assert_eq!(buffer, again.host.ptr);
        assert_eq!(3, f.mock.pins());
        for c in others {
            f.drop_copy(c);
        }
        f.drop_copy(again);
        f.deinit();
    }

    /// Mirrors `cuda_spares_test.zig:141  test "Qwen kept spares: the list keeps the newest two buffers and frees the oldest"`.
    #[test]
    fn qwen_kept_spares_the_list_keeps_the_newest_two_buffers_and_frees_the_oldest() {
        let mut f = Fixture::init(false, false);
        f.fill(12, 4);
        for at in [10usize, 11, 12] {
            let c = f.save(at).unwrap();
            f.drop_copy(c);
        }
        assert_eq!(CAP, f.t.borrow().spares.n());
        assert_eq!(1, f.mock.unpins());
        assert!(
            !reuses(&f.t.borrow(), 10)
                && reuses(&f.t.borrow(), 11)
                && reuses(&f.t.borrow(), 12)
        );
        assert_eq!(
            (f.bytes(11) + f.bytes(12)) as u64,
            spare(&f.t.borrow())
        );
        f.deinit();
    }

    /// Mirrors `cuda_spares_test.zig:157  test "Qwen kept spares: trim frees the largest first down to the cache's room, and teardown frees every one"`.
    #[test]
    fn qwen_kept_spares_trim_frees_the_largest_first_down_to_the_caches_room_and_teardown_frees_every_one()
    {
        let mut f = Fixture::init(false, false);
        f.fill(12, 5);
        let a = f.save(10).unwrap();
        let b = f.save(12).unwrap();
        f.drop_copy(a);
        f.drop_copy(b);
        let room12 = f.bytes(12) as u64;
        trim(&mut f.t.borrow_mut(), room12); // both pass the room: the larger goes, the smaller fits it
        assert!(
            reuses(&f.t.borrow(), 10) && !reuses(&f.t.borrow(), 12)
        );
        assert_eq!(1, f.mock.unpins());
        let room10 = f.bytes(10) as u64;
        trim(&mut f.t.borrow_mut(), room10); // within the room: nothing goes
        assert_eq!(1, f.mock.unpins());
        let c = f.save(12).unwrap();
        f.drop_copy(c);
        f.deinit();
        assert_eq!(0, spare(&f.t.borrow()));
        assert_eq!(f.mock.pins(), f.mock.unpins());
    }

    /// Mirrors `cuda_spares_test.zig:178  test "Qwen kept spares: a save into a reused buffer holds a new buffer's bytes, and restores them, every layout"`.
    #[test]
    fn qwen_kept_spares_a_save_into_a_reused_buffer_holds_a_new_buffers_bytes_and_restores_them_every_layout()
    {
        for shape in [
            [false, false],
            [true, false],
            [false, true],
            [true, true],
        ] {
            let mut f = Fixture::init(shape[0], shape[1]);
            let at = 40; // two full pages and a part, under pages
            f.fill(at, 6);
            let c = f.save(at).unwrap();
            f.drop_copy(c);
            let ptr = f.t.borrow().spares.bufs[0].ptr;
            f.mock.fill_region(ptr, 0xc3);
            f.fill(at, 7);
            let kept = f.save(at).unwrap();
            assert_eq!(1, f.mock.pins());
            let mut fresh = reuse::save_cache(
                &f.e,
                &mut f.cache.borrow_mut(),
                at,
                &[],
                false,
                None,
            )
            .unwrap();
            assert_eq!(
                f.mock.region(fresh.host.ptr, fresh.len as usize),
                f.mock.region(kept.host.ptr, kept.len as usize)
            );
            let other = f.save(at).unwrap(); // the list gave its one buffer away: a second state never shares it
            assert!(other.host.ptr != kept.host.ptr);
            f.fill(at, 8);
            f.drop_copy(other);
            let mut kept = kept;
            f.restore(&mut kept).unwrap();
            f.cache.borrow_mut().len = at;
            let mut back = reuse::save_cache(
                &f.e,
                &mut f.cache.borrow_mut(),
                at,
                &[],
                false,
                None,
            )
            .unwrap();
            assert_eq!(
                f.mock.region(fresh.host.ptr, fresh.len as usize),
                f.mock.region(back.host.ptr, back.len as usize)
            );
            reuse::drop_copy(&f.e, &mut fresh);
            reuse::drop_copy(&f.e, &mut back);
            f.drop_copy(kept);
            f.deinit();
        }
    }

    /// Mirrors `cuda_spares_test.zig:199  test "Qwen kept spares: a disk recall's blank takes a spare of its size, and a full read writes every byte"`.
    #[test]
    fn qwen_kept_spares_a_disk_recalls_blank_takes_a_spare_of_its_size_and_a_full_read_writes_every_byte()
    {
        let mut f = Fixture::init(true, false);
        let at = 40;
        f.fill(at, 9);
        let src = f.save(at).unwrap();
        let parts = cuda_disk::parts_of(&f.e, at as u32);
        let img_len = cuda_disk::image_bytes(&parts);
        let mut img = vec![0u8; img_len];
        cuda_disk::gather(
            &f.t.borrow(),
            &src,
            &[Range {
                off: 0,
                len: img_len as u64,
            }],
            &mut img,
        )
        .unwrap();
        f.fill(at, 10);
        let c = f.save(at).unwrap();
        f.drop_copy(c); // a spare of the recall's size, holding another state's bytes
        let pins = f.mock.pins();
        let mut back = cuda_disk::blank(&mut f.t.borrow_mut(), at as u32).unwrap();
        assert_eq!(pins, f.mock.pins());
        cuda_disk::scatter(
            &f.t.borrow(),
            &mut back,
            &[Range {
                off: 0,
                len: img_len as u64,
            }],
            &img,
        )
        .unwrap();
        assert_eq!(
            f.mock.region(src.host.ptr, src.host.len),
            f.mock.region(back.host.ptr, back.host.len)
        );
        f.drop_copy(back);
        let short = cuda_disk::blank(&mut f.t.borrow_mut(), at as u32 - 1).unwrap();
        assert_eq!(pins + 1, f.mock.pins()); // another size pins its own
        f.drop_copy(short);
        f.drop_copy(src);
        f.deinit();
    }

    /// Mirrors `cuda_spares_test.zig:232  test "Qwen kept spares: a full prompt cache's next state takes the buffer of the state it evicts"`.
    #[test]
    fn qwen_kept_spares_a_full_prompt_caches_next_state_takes_the_buffer_of_the_state_it_evicts() {
        let mut f = Fixture::init(false, false);
        let at = 10u32;
        let budget = 2 * f.bytes(at) as u64;
        let mut store = Store::new(
            crate::cuda_native::Snaps {
                target: f.t.clone(),
            },
            Rules {
                lookahead: 0,
                min_prompt: 0,
                ..Rules::default()
            },
            budget,
        );
        let mut prompt = vec![0u32; at as usize + 4];
        let owner = OWNER as usize as *mut c_void;
        for i in 0..3u32 {
            // three conversations, room for two
            for (j, x) in prompt.iter_mut().enumerate() {
                *x = 1000 * (i + 1) + j as u32;
            }
            f.fill(at as usize, i as u8);
            assert!(store.keep(&prompt, at, owner, &[], &[]));
        }
        assert_eq!(2, store.entries().len());
        assert_eq!(1, store.counts.evicted);
        assert_eq!(2, f.mock.pins());
        assert_eq!(0, f.mock.unpins());
        assert!(store.held() + store.spare() <= store.budget());
        store.clear(); // its states' buffers go to the list, freed with the engine
        assert_eq!(0, f.mock.unpins());
        f.deinit();
        assert_eq!(2, f.mock.unpins());
    }

    /// Mirrors `cuda_spares_test.zig:265  test "Qwen kept spares: both Qwen entry points hand the prompt cache every spare hook"`.
    #[test]
    fn qwen_kept_spares_both_qwen_entry_points_hand_the_prompt_cache_every_spare_hook() {
        let spare1: fn(&Target) -> u64 = crate::cuda_native::snap_spare;
        let spare2: fn(&Target) -> u64 = crate::cuda_native_moe::snap_spare;
        let trim1: fn(&mut Target, u64) = crate::cuda_native::snap_trim;
        let trim2: fn(&mut Target, u64) = crate::cuda_native_moe::snap_trim;
        let reuses1: fn(&Target, u32) -> bool = crate::cuda_native::snap_reuses;
        let reuses2: fn(&Target, u32) -> bool = crate::cuda_native_moe::snap_reuses;
        assert_eq!(spare1 as usize, spare2 as usize);
        assert_eq!(trim1 as usize, trim2 as usize);
        assert_eq!(reuses1 as usize, reuses2 as usize);
        assert_eq!(0, crate::cuda_native_moe::snap_lookahead);
        assert_eq!(4096, crate::cuda_native_moe::snap_grid);
    }
}
