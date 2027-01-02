//! A host-memory snapshot family shared by the prompt cache's tests and
//! the learned-disk fault tests.
//!
//! Port of `zig/src/core/prompt_cache_fake.zig` (208 lines): its live
//! state is a position and a running sum of the prompt's tokens; the
//! learned slots (`learned()` upstream, the `disk` flag here) write a
//! state as one file under the imprint directory, the single-rank helpers
//! checking and reclaiming it. The peer pair (`paired()` upstream — the
//! fabric's rank 1 with its reservations and ACK failures) rides here too:
//! its need/reclaim/reserve/finish hooks and write faults mirror the
//! paired learned walks.

#![cfg(test)]

use crate::prompt_cache::{
    single_forget_checked, single_reclaim, Plan, Saved, Snapshots, Store, StoreError,
};
use crate::rows_store::{Error as RowsError, RowsImage};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use tensorfold_core::rows_image::{Part, Range};

/// A family over host memory for tests: its live state is a position
/// and a running sum of the prompt's tokens. Upstream:
/// `prompt_cache_fake.zig`'s `Fake` — the store's vtable points at the
/// same object the test drives, so the port's fake shares its state
/// through a handle.
#[derive(Clone, Default)]
pub struct Fake(pub(crate) Rc<RefCell<FakeInner>>);

#[derive(Default)]
pub struct FakeInner {
    /// The learned slots stand (upstream's `learned()`/`paired()`
    /// vtables).
    pub disk: bool,
    pub at: u32,
    pub sum: u64,
    pub fail_save: bool,
    pub fail_restore: bool,
    /// A test's restore refusal for the state kept at this position
    /// (upstream `refuse_at`).
    pub refuse_at: Option<u32>,
    pub live: usize,
    pub fail_write: bool,
    pub fail_delete: bool,
    pub writes: usize,
    pub disk_forgets: usize,
    /// The peer rank (`paired()` upstream): its disk need, reservation,
    /// finish and write-fault counters.
    pub paired: bool,
    pub disk_need_bytes: u64,
    pub disk_queries: usize,
    pub disk_reserved: bool,
    pub disk_peer_writes: usize,
    pub disk_fail_peer: bool,
    pub disk_fail_delete: bool,
    pub disk_fail_reserve_ack: bool,
    /// A test's step when a learned state is forgotten (upstream
    /// `disk_release`), freeing the peer's promised bytes as it goes.
    pub disk_release: Option<fn()>,
    pub disk_finishes: usize,
    /// A test's step once a learned payload is on disk (upstream
    /// `after_write`).
    pub after_write: Option<Box<dyn FnMut()>>,
    /// The pooled storage model (upstream's `pooled()` vtable): a kept
    /// state is charged `90 + at` bytes and an evicted one leaves its
    /// storage spare.
    pub pooled: bool,
    /// A pooled family with no `trim` hook (upstream's `table.trim = null`).
    pub trim_removed: bool,
    /// A pooled family whose `blank` saves new storage without taking spare
    /// (upstream's `Fresh` image in the pool selection walk).
    pub fresh_blank: bool,
    /// The pool's free spare storage.
    pub spare_bytes: u64,
    /// A reuse hook that is present (upstream vtable slot non-null) but
    /// never accepts: used by the promised-room spare walk.
    pub silent_reuses: bool,
}

/// The fake's saved state: a position and the running sum.
///
/// Interior mutability lets `RowsImage::gather`/`scatter` (which see
/// `&Saved`) read and write the state through the family's box.
pub struct State {
    at: Cell<u32>,
    sum: Cell<u64>,
}

impl State {
    /// The saved state's position and running sum (the snapshot-index
    /// duplicate walk copies a kept state's saved sum into a fresh save).
    pub fn at_sum(&self) -> (u32, u64) {
        (self.at.get(), self.sum.get())
    }
}

impl Snapshots for Fake {
    fn bytes(&self, _at: u32) -> u64 {
        100 + _at as u64
    }
    fn charged(&mut self, saved: &Saved, at: u32) -> u64 {
        if self.0.borrow().pooled {
            let st = saved.downcast_ref::<State>().expect("the fake's state");
            90 + st.at.get() as u64
        } else {
            100 + at as u64
        }
    }
    fn has_charged(&self) -> bool {
        // Upstream's snapshots() vtable has no charged slot; pooled() does.
        self.0.borrow().pooled
    }
    fn save(
        &mut self,
        _owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<Saved, StoreError> {
        let mut f = self.0.borrow_mut();
        if f.fail_save {
            return Err(StoreError::CopyFailed);
        }
        if at != f.at {
            return Err(StoreError::NotAtMark);
        }
        f.live += 1;
        if f.pooled && f.spare_bytes >= 90 + at as u64 {
            f.spare_bytes -= 90 + at as u64; // the spare storage took it
        }
        Ok(Box::new(State {
            at: Cell::new(f.at),
            sum: Cell::new(f.sum),
        }))
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        saved: &Saved,
    ) -> Result<(), StoreError> {
        let mut f = self.0.borrow_mut();
        if f.fail_restore {
            return Err(StoreError::CopyFailed);
        }
        let st = saved.downcast_ref::<State>().expect("the fake's state");
        if f.refuse_at == Some(st.at.get()) {
            return Err(StoreError::CopyFailed);
        }
        f.at = st.at.get();
        f.sum = st.sum.get();
        Ok(())
    }
    fn drop_saved(&mut self, saved: Saved) {
        {
            let mut f = self.0.borrow_mut();
            if f.pooled {
                let st = saved.downcast_ref::<State>().expect("the fake's state");
                f.spare_bytes += 90 + st.at.get() as u64;
            }
            f.live -= 1;
        }
        drop(saved);
    }
    fn spare(&mut self) -> u64 {
        let f = self.0.borrow();
        if f.pooled { f.spare_bytes } else { 0 }
    }
    fn trim(&mut self, room: u64) {
        let mut f = self.0.borrow_mut();
        if f.pooled && !f.trim_removed {
            f.spare_bytes = f.spare_bytes.min(room);
        }
    }
    fn reuses(&mut self, at: u32) -> bool {
        let f = self.0.borrow();
        !f.silent_reuses && f.pooled && f.spare_bytes >= 90 + at as u64
    }
    fn has_spare(&self) -> bool {
        self.0.borrow().pooled
    }
    fn has_trim(&self) -> bool {
        let f = self.0.borrow();
        f.pooled && !f.trim_removed
    }
    fn has_reuses(&self) -> bool {
        let f = self.0.borrow();
        f.pooled || f.silent_reuses
    }
    fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
        Some(self)
    }
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let st = saved.downcast_ref::<State>().expect("the fake's state");
        st as *const State as *mut core::ffi::c_void
    }
    fn writes_learned(&self) -> bool {
        self.0.borrow().disk
    }
    fn reads_learned(&self) -> bool {
        self.0.borrow().disk
    }
    fn peer_need(&mut self, _saved: &Saved, _extra: u64) -> Option<Result<u64, StoreError>> {
        let mut f = self.0.borrow_mut();
        if !f.paired {
            return None;
        }
        f.disk_queries += 1;
        Some(Ok(f.disk_need_bytes))
    }
    fn peer_reclaim(&mut self, _dir: &str, _key: u64) -> Option<Result<u64, StoreError>> {
        self.0.borrow().paired.then_some(Ok(16))
    }
    fn peer_reserve(
        &mut self,
        _saved: &Saved,
        _key: u64,
        _extra: u64,
    ) -> Option<Result<(), StoreError>> {
        let mut f = self.0.borrow_mut();
        if !f.paired {
            return None;
        }
        if f.disk_reserved || f.disk_need_bytes > 0 {
            return Some(Err(StoreError::WriteFailed));
        }
        f.disk_reserved = true;
        if f.disk_fail_reserve_ack {
            return Some(Err(StoreError::WriteFailed));
        }
        Some(Ok(()))
    }
    fn peer_finish(&mut self, _key: u64, _success: bool) -> Option<Result<(), StoreError>> {
        let mut f = self.0.borrow_mut();
        if !f.paired {
            return None;
        }
        if !f.disk_reserved {
            return Some(Err(StoreError::WriteFailed));
        }
        f.disk_reserved = false;
        f.disk_finishes += 1;
        Some(Ok(()))
    }
    fn write(
        &mut self,
        saved: &Saved,
        dir: &str,
        key: u64,
    ) -> Option<Result<(), StoreError>> {
        let mut f = self.0.borrow_mut();
        if !f.disk {
            return None;
        }
        f.writes += 1;
        if f.fail_write {
            return Some(Err(StoreError::WriteFailed));
        }
        let st = saved.downcast_ref::<State>().expect("the fake's state");
        let mut data = Vec::with_capacity(12);
        data.extend_from_slice(&st.at.get().to_le_bytes());
        data.extend_from_slice(&st.sum.get().to_le_bytes());
        let path = format!("{dir}/{key:016x}.bin");
        if std::fs::write(&path, &data).is_err() {
            return Some(Err(StoreError::WriteFailed));
        }
        if let Some(hook) = f.after_write.as_mut() {
            hook();
        }
        if f.paired {
            if !f.disk_reserved {
                return Some(Err(StoreError::WriteFailed));
            }
            f.disk_peer_writes += 1;
            if f.disk_fail_peer {
                return Some(Err(StoreError::WriteFailed));
            }
        }
        Some(Ok(()))
    }
    fn read(&mut self, dir: &str, key: u64, at: u32) -> Option<Result<Saved, StoreError>> {
        let mut f = self.0.borrow_mut();
        if !f.disk {
            return None;
        }
        let path = format!("{dir}/{key:016x}.bin");
        let data = match std::fs::read(&path) {
            Ok(d) => d,
            Err(_) => return Some(Err(StoreError::ReadFailed)),
        };
        if data.len() != 12 {
            return Some(Err(StoreError::ReadFailed));
        }
        let st = State {
            at: Cell::new(u32::from_le_bytes(data[0..4].try_into().unwrap())),
            sum: Cell::new(u64::from_le_bytes(data[4..12].try_into().unwrap())),
        };
        if st.at.get() != at {
            return Some(Err(StoreError::ReadFailed));
        }
        f.live += 1;
        Some(Ok(Box::new(st)))
    }
    fn forget(&mut self, dir: &str, key: u64) {
        let mut f = self.0.borrow_mut();
        if !f.disk {
            return;
        }
        f.disk_forgets += 1;
        if let Some(release) = f.disk_release {
            release();
            f.disk_need_bytes = f.disk_need_bytes.saturating_sub(16);
        }
        let _ = std::fs::remove_file(format!("{dir}/{key:016x}.bin"));
    }
    fn forget_checked(&mut self, dir: &str, key: u64) -> Option<Result<(), StoreError>> {
        let mut f = self.0.borrow_mut();
        if !f.disk {
            return None;
        }
        if f.fail_delete || f.disk_fail_delete {
            return Some(Err(StoreError::DeleteFailed));
        }
        let checked = single_forget_checked(dir, key);
        // Upstream's checkedForgetFn counts the forget and unlinks again
        // through forgetFn (the idempotent second pass)
        f.disk_forgets += 1;
        if let Some(release) = f.disk_release {
            release();
            f.disk_need_bytes = f.disk_need_bytes.saturating_sub(16);
        }
        let _ = std::fs::remove_file(format!("{dir}/{key:016x}.bin"));
        Some(checked)
    }
    fn reclaim(&mut self, dir: &str, key: u64) -> Option<Result<u64, StoreError>> {
        let f = self.0.borrow();
        if !f.disk {
            return None;
        }
        Some(single_reclaim(dir, key))
    }
}

/// The sum a fresh pass over `prompt` gives. Upstream: `fresh`.
pub fn fresh(prompt: &[u32]) -> u64 {
    let mut sum: u64 = 0;
    for &t in prompt {
        sum = sum.wrapping_mul(31).wrapping_add(t as u64);
    }
    sum
}

impl Fake {
    /// The learned-disk slots stand (upstream's `learned()`).
    pub fn learned(self) -> Fake {
        self.0.borrow_mut().disk = true;
        self
    }

    /// The paired family (upstream's `paired()`): learned files plus the
    /// rank-1 peer's need, reclaim, reservation and finish slots.
    pub fn paired(self) -> Fake {
        let mut f = self.0.borrow_mut();
        f.disk = true;
        f.paired = true;
        drop(f);
        self
    }

    /// A prompt pass from `plan.from`, keeping at each mark; returns the
    /// sum the pass gives. Upstream: `Fake.pass`.
    pub fn pass(&mut self, s: &mut Store<Fake>, prompt: &[u32], plan: &Plan) -> u64 {
        if plan.from == 0 {
            // Upstream's pass reset keeps the live count, the failure flags
            // and the write counter (prompt_cache_fake.zig:181) — and the
            // port's disk flag, which rides where upstream's vtable
            // choice does
            let (live, fail_save, fail_restore, fail_write, writes, disk, pooled, trim_removed, fresh_blank, spare_bytes, silent_reuses) = {
                let f = self.0.borrow();
                (
                    f.live,
                    f.fail_save,
                    f.fail_restore,
                    f.fail_write,
                    f.writes,
                    f.disk,
                    f.pooled,
                    f.trim_removed,
                    f.fresh_blank,
                    f.spare_bytes,
                    f.silent_reuses,
                )
            };
            *self.0.borrow_mut() = FakeInner {
                live,
                fail_save,
                fail_restore,
                fail_write,
                writes,
                disk,
                pooled,
                trim_removed,
                fresh_blank,
                spare_bytes,
                silent_reuses,
                ..FakeInner::default()
            };
        }
        let mut mi = 0;
        for &t in &prompt[plan.from as usize..] {
            let at_now = {
                let mut f = self.0.borrow_mut();
                f.sum = f.sum.wrapping_mul(31).wrapping_add(t as u64);
                f.at += 1;
                f.at
            };
            if mi < plan.marks.len() && plan.marks[mi] == at_now {
                s.keep(prompt, at_now, std::ptr::null_mut(), &[], &[]);
                mi += 1;
            }
        }
        self.0.borrow().sum
    }
}

impl RowsImage for Fake {
    fn parts(&mut self, _at: u32) -> Result<Vec<Part>, RowsError> {
        Ok(vec![Part { bytes: 16, row: 0, per: 1, window: 0 }])
    }

    fn gather(
        &mut self,
        saved: &Saved,
        ranges: &[Range],
        out: &mut [u8],
    ) -> Result<(), RowsError> {
        let st = saved.downcast_ref::<State>().ok_or(RowsError::RowsWrite)?;
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&u64::from(st.at.get()).to_le_bytes());
        buf[8..16].copy_from_slice(&st.sum.get().to_le_bytes());
        let mut o = 0usize;
        for r in ranges {
            let off = r.off as usize;
            let len = r.len as usize;
            let src = buf.get(off..off + len).ok_or(RowsError::RowsWrite)?;
            let dst = out.get_mut(o..o + len).ok_or(RowsError::RowsWrite)?;
            dst.copy_from_slice(src);
            o += len;
        }
        Ok(())
    }

    fn blank(&mut self, at: u32) -> Result<Saved, RowsError> {
        let mut f = self.0.borrow_mut();
        if f.fail_save {
            return Err(RowsError::RowsWrite);
        }
        // Upstream's Image.blank temporarily stands at `at` and calls the
        // pooled save; Fresh.blank calls the plain save instead.
        if !f.fresh_blank && f.pooled && f.spare_bytes >= 90 + at as u64 {
            f.spare_bytes -= 90 + at as u64;
        }
        f.live += 1;
        Ok(Box::new(State {
            at: Cell::new(at),
            sum: Cell::new(f.sum),
        }))
    }

    fn scatter(
        &mut self,
        saved: &Saved,
        ranges: &[Range],
        input: &[u8],
    ) -> Result<(), RowsError> {
        let st = saved.downcast_ref::<State>().ok_or(RowsError::RowsWrite)?;
        let mut buf = [0u8; 16];
        let mut o = 0usize;
        for r in ranges {
            let off = r.off as usize;
            let len = r.len as usize;
            let src = input.get(o..o + len).ok_or(RowsError::RowsWrite)?;
            let dst = buf.get_mut(off..off + len).ok_or(RowsError::RowsWrite)?;
            dst.copy_from_slice(src);
            o += len;
        }
        let at = u64::from_le_bytes(buf[..8].try_into().expect("8 bytes")) as u32;
        let sum = u64::from_le_bytes(buf[8..16].try_into().expect("8 bytes"));
        st.at.set(at);
        st.sum.set(sum);
        Ok(())
    }
}

