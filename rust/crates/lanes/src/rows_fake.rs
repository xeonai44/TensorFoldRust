//! A host-memory family for the rows store's tests: its image has keys, a
//! pooled index, MTP rows, a ring and own words.
//!
//! Port of `zig/src/core/rows_fake.zig` (195 lines). The Zig pointer is the
//! port's shared `Rc<RefCell<Inner>>`, like `prompt_cache_fake::Fake`.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_core::rows_image::{Part, Range};
use tensorfold_core::rows_chain::Span;

use crate::prompt_cache::{Plan, Saved, Snapshots, Store, StoreError};
use crate::rows_store::{Error, RowsImage};

/// The ring's positions: wider than a block, so a ring has blocks of its own.
///
/// Upstream: `rows_fake.zig:7  pub const window`.
pub const WINDOW: u32 = 600;
const KEY_ROW: u32 = 8;
const POOL_ROW: u32 = 6;
const MTP_ROW: u32 = 4;
const RING_ROW: u32 = 4;

/// A kept state: its position and image.
///
/// Upstream: `rows_fake.zig:15  pub const Kept`.
#[derive(Clone, Debug)]
pub struct Kept {
    pub at: u32,
    pub img: RefCell<Vec<u8>>,
}

/// The error every copy fails with once `after` of them have succeeded.
///
/// Upstream: `rows_fake.zig:18  pub const Fault`.
#[derive(Clone, Debug)]
pub struct Fault {
    pub after: usize,
    pub err: Error,
}

/// The family's state.
///
/// Upstream: `rows_fake.zig:21  pub const Fake`'s fields.
#[derive(Debug)]
pub struct Inner {
    pub prompt: Vec<u32>,
    pub spans: Vec<Span>,
    pub starts: Vec<u32>,
    pub planned: bool,
    pub at: u32,
    pub sum: u64,
    /// Every restore so far equalled the image a fresh pass gives.
    pub restored_ok: bool,
    /// Every restore of a kept state fails, as a backend's copy refusal.
    pub refuse: bool,
    pub live: usize,
    pub blanks: usize,
    /// A test's blank refusal at or past this position (upstream's image
    /// hook swap); every blank call's position is recorded.
    pub blank_limit: Option<u32>,
    pub blank_calls: Vec<u32>,
    /// A saved state the family reports as no longer whole (upstream's
    /// `img.whole` hook swap in the cadence walk).
    pub stale_saved: Option<usize>,
    /// States at or past this position are transient (mutable rows), as the
    /// expiry walks' swapped `img.transient` hook reports.
    pub transient_from: Option<u32>,
    /// A small resident record size (upstream's `vtable.bytes = small`).
    pub small_bytes: Option<u64>,
    /// Charge the saved image's actual bytes (upstream's `vtable.charged`).
    pub actual_charged: bool,
    /// Report the whole image as the blank size (upstream's `rows.blank_bytes`).
    pub blank_bytes_actual: bool,
    /// A family whose states each take one of so many slots (past them, none).
    pub slots: Option<usize>,
    /// Copies out of kept states that succeed before every later one fails.
    pub gathers: Option<usize>,
    /// A test's gather refusal (the port's stand-in for upstream's failing
    /// payload allocator): returned once the copy would start.
    pub gather_error: Option<Error>,
    /// Copies into new states that succeed before every later one fails.
    pub scatters: Option<Fault>,
    /// Copies out of kept states made so far.
    pub gathered: usize,
    /// The optional Snapshots slots, for the selection tests.
    pub has_spare: bool,
    pub has_trim: bool,
    pub has_reuses: bool,
}

impl Default for Inner {
    fn default() -> Inner {
        Inner {
            prompt: Vec::new(),
            spans: Vec::new(),
            starts: Vec::new(),
            planned: false,
            at: 0,
            sum: 0,
            restored_ok: true,
            refuse: false,
            live: 0,
            blanks: 0,
            blank_limit: None,
            blank_calls: Vec::new(),
            stale_saved: None,
            transient_from: None,
            small_bytes: None,
            actual_charged: false,
            blank_bytes_actual: false,
            slots: None,
            gathers: None,
            gather_error: None,
            scatters: None,
            gathered: 0,
            has_spare: false,
            has_trim: false,
            has_reuses: false,
        }
    }
}

/// A shared handle to the family.
///
/// Upstream: `rows_fake.zig:21  pub const Fake` (the pointer is this Rc).
#[derive(Clone, Default, Debug)]
pub struct Fake(pub Rc<RefCell<Inner>>);

impl Fake {
    /// The image's parts at `at`.
    ///
    /// Upstream: `rows_fake.zig:48  pub fn layout`.
    pub fn layout(&self, at: u32) -> Vec<Part> {
        vec![
            Part { bytes: 16, row: 0, per: 1, window: 0 },
            Part { bytes: u64::from(at) * u64::from(KEY_ROW), row: KEY_ROW, per: 1, window: 0 },
            Part {
                bytes: u64::from(at / 4 + 1) * u64::from(POOL_ROW),
                row: POOL_ROW,
                per: 4,
                window: 0,
            },
            Part { bytes: u64::from(at) * u64::from(MTP_ROW), row: MTP_ROW, per: 1, window: 0 },
            Part {
                bytes: u64::from(at.min(WINDOW)) * u64::from(RING_ROW),
                row: RING_ROW,
                per: 1,
                window: WINDOW,
            },
            Part { bytes: 12, row: 0, per: 1, window: 0 },
        ]
    }

    fn image_bytes(at: u32) -> usize {
        16 + at as usize * KEY_ROW as usize
            + (at / 4 + 1) as usize * POOL_ROW as usize
            + at as usize * MTP_ROW as usize
            + at.min(WINDOW) as usize * RING_ROW as usize
            + 12
    }

    fn arithmetic(f: &Inner, p: u32) -> u64 {
        let mut x: u64 = 0;
        for s in &f.spans {
            if p >= s[0] && p < s[1] {
                x = 0xdec0;
            }
        }
        if f.planned {
            let mut lo: u32 = 0;
            let mut hi: u32 = f.prompt.len() as u32;
            for s in &f.starts {
                if *s <= p && *s > lo {
                    lo = *s;
                }
                if *s > p && *s < hi {
                    hi = *s;
                }
            }
            x = x.wrapping_add(u64::from(hi - lo) << 20);
        }
        x
    }

    fn hash(seed: u64, words: &[u32]) -> u64 {
        let mut h = tensorfold_core::wyhash::Wyhash::init(seed);
        for w in words {
            h.update(&w.to_le_bytes());
        }
        h.final_()
    }

    /// The image a fresh pass leaves at `at` (the MTP rows read one token on).
    ///
    /// Upstream: `rows_fake.zig:80  pub fn build`.
    pub fn build(f: &Inner, at: u32, out: &mut [u8]) {
        out.fill(0);
        let p_ = &f.prompt;
        let mut sum: u64 = 0;
        for &t in &p_[..at as usize] {
            sum = sum.wrapping_mul(31).wrapping_add(u64::from(t));
        }
        out[..8].copy_from_slice(&u64::from(at).to_le_bytes());
        out[8..16].copy_from_slice(&sum.to_le_bytes());
        let mut off = 16usize;
        for p in 0..at as usize {
            let h = Self::hash(1, &p_[..p + 1]) ^ Self::arithmetic(f, p as u32);
            out[off + p * KEY_ROW as usize..][..8].copy_from_slice(&h.to_le_bytes());
        }
        off += at as usize * KEY_ROW as usize;
        for u in 0..(at / 4 + 1) as usize {
            let end = std::cmp::min((u + 1) * 4, at as usize);
            let h = Self::hash(2, &p_[..end])
                ^ Self::arithmetic(f, (end.saturating_sub(1)) as u32);
            let hb = h.to_le_bytes();
            out[off + u * POOL_ROW as usize..][..POOL_ROW as usize]
                .copy_from_slice(&hb[..POOL_ROW as usize]);
        }
        off += (at / 4 + 1) as usize * POOL_ROW as usize;
        for p in 0..at as usize {
            let end = std::cmp::min(p + 2, p_.len());
            let h = Self::hash(3, &p_[..end]) as u32;
            out[off + p * MTP_ROW as usize..][..4]
                .copy_from_slice(&h.to_le_bytes());
        }
        off += at as usize * MTP_ROW as usize;
        for p in at.saturating_sub(WINDOW)..at {
            let v = p_.get(p as usize).copied().unwrap_or(0)
                .wrapping_mul(7)
                .wrapping_add(p);
            out[off + (p % WINDOW) as usize * RING_ROW as usize..][..4]
                .copy_from_slice(&v.to_le_bytes());
        }
        off += at.min(WINDOW) as usize * RING_ROW as usize;
        out[off..][..12].copy_from_slice(b"family words");
    }

    /// A prompt pass of `prompt` from `plan.from`, keeping at its marks; the
    /// running sum a fresh pass would give.
    ///
    /// Upstream: `rows_fake.zig:175  pub fn pass`.
    pub fn pass(&mut self, s: &mut Store<Fake>, plan: &Plan) -> u64 {
        let prompt = self.0.borrow().prompt.clone();
        let starts = self.0.borrow().starts.clone();
        let spans = self.0.borrow().spans.clone();
        if plan.from == 0 {
            let mut f = self.0.borrow_mut();
            f.at = 0;
            f.sum = 0;
        }
        let mut mi: usize = 0;
        for &t in &prompt[plan.from as usize..] {
            let at = {
                let mut f = self.0.borrow_mut();
                f.sum = f.sum.wrapping_mul(31).wrapping_add(u64::from(t));
                f.at += 1;
                f.at
            };
            while mi < plan.marks.len() && plan.marks[mi] < at {
                mi += 1;
            }
            if mi < plan.marks.len() && plan.marks[mi] == at {
                let _ = s.keep(&prompt, at, std::ptr::null_mut(), &starts, &spans);
            }
        }
        self.0.borrow().sum
    }

    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        f(&mut self.0.borrow_mut())
    }
}

/// The running sum a fresh pass of `prompt` gives.
///
/// Upstream: `rows_fake.zig:191  pub fn fresh`.
pub fn fresh(prompt: &[u32]) -> u64 {
    let mut sum: u64 = 0;
    for &t in prompt {
        sum = sum.wrapping_mul(31).wrapping_add(u64::from(t));
    }
    sum
}

impl Snapshots for Fake {
    fn bytes(&self, at: u32) -> u64 {
        if let Some(n) = self.0.borrow().small_bytes {
            return n;
        }
        Fake::image_bytes(at) as u64
    }

    fn charged(&mut self, saved: &Saved, at: u32) -> u64 {
        if self.0.borrow().actual_charged
            && let Some(k) = saved.downcast_ref::<Kept>()
        {
            return k.img.borrow().len() as u64;
        }
        self.bytes(at)
    }
    fn has_charged(&self) -> bool {
        true
    }

    fn save(
        &mut self,
        _owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<Saved, StoreError> {
        let mut f = self.0.borrow_mut();
        if at != f.at {
            return Err(StoreError::NotAtMark);
        }
        if let Some(n) = f.slots
            && f.live >= n
        {
            return Err(StoreError::CopyFailed);
        }
        let mut img = vec![0u8; Fake::image_bytes(at)];
        Fake::build(&f, at, &mut img);
        f.live += 1;
        Ok(Box::new(Kept { at, img: RefCell::new(img) }))
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        saved: &Saved,
    ) -> Result<(), StoreError> {
        let mut f = self.0.borrow_mut();
        if f.refuse {
            return Err(StoreError::CopyFailed);
        }
        let k = saved
            .downcast_ref::<Kept>()
            .expect("the fake's kept state");
        let mut want = vec![0u8; Fake::image_bytes(k.at)];
        Fake::build(&f, k.at, &mut want);
        let img = k.img.borrow();
        f.restored_ok = f.restored_ok && want == *img;
        f.at = k.at;
        f.sum = u64::from_le_bytes(img[8..16].try_into().expect("8 bytes"));
        Ok(())
    }

    fn drop_saved(&mut self, saved: Saved) {
        let live = self.0.borrow().live.saturating_sub(1);
        self.0.borrow_mut().live = live;
        drop(saved);
    }

    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let k = saved
            .downcast_ref::<Kept>()
            .expect("the fake's kept state");
        k as *const Kept as *mut Kept as *mut core::ffi::c_void
    }

    fn has_spare(&self) -> bool {
        self.0.borrow().has_spare
    }

    fn has_trim(&self) -> bool {
        self.0.borrow().has_trim
    }

    fn has_reuses(&self) -> bool {
        self.0.borrow().has_reuses
    }

    fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
        Some(self)
    }
}

impl RowsImage for Fake {
    fn blank_bytes(&self, at: u32) -> Option<u64> {
        if self.0.borrow().blank_bytes_actual {
            Some(Fake::image_bytes(at) as u64)
        } else {
            None
        }
    }

    fn transient(&self, saved: &Saved) -> bool {
        let Some(from) = self.0.borrow().transient_from else {
            return false;
        };
        saved
            .downcast_ref::<Kept>()
            .is_some_and(|k| k.at >= from)
    }

    fn has_transient(&self) -> bool {
        self.0.borrow().transient_from.is_some()
    }

    fn whole(&self, saved: &Saved) -> bool {
        if let Some(stale) = self.0.borrow().stale_saved {
            return Fake::saved_ptr(saved) as usize != stale;
        }
        true
    }

    fn parts(&mut self, at: u32) -> Result<Vec<Part>, Error> {
        Ok(self.layout(at))
    }

    fn gather(
        &mut self,
        saved: &Saved,
        ranges: &[Range],
        out: &mut [u8],
    ) -> Result<(), Error> {
        self.with(|f| {
            f.gathered += 1;
            if let Some(err) = &f.gather_error {
                return Err(err.clone());
            }
            if let Some(n) = &mut f.gathers {
                if *n == 0 {
                    return Err(Error::GatherFailed);
                }
                *n -= 1;
            }
            Ok(())
        })?;
        let k = saved
            .downcast_ref::<Kept>()
            .ok_or(Error::RowsWrite)?;
        let img = k.img.borrow();
        let mut o = 0usize;
        for r in ranges {
            let len = r.len as usize;
            let off = r.off as usize;
            out[o..o + len].copy_from_slice(&img[off..off + len]);
            o += len;
        }
        Ok(())
    }

    fn blank(&mut self, at: u32) -> Result<Saved, Error> {
        let mut f = self.0.borrow_mut();
        f.blank_calls.push(at);
        if let Some(limit) = f.blank_limit
            && at >= limit
        {
            return Err(Error::RowsStage);
        }
        if let Some(n) = f.slots
            && f.live >= n
        {
            return Err(Error::RowsWrite);
        }
        f.live += 1;
        f.blanks += 1;
        Ok(Box::new(Kept {
            at,
            img: RefCell::new(vec![0xaa; Fake::image_bytes(at)]),
        }))
    }

    fn scatter(
        &mut self,
        saved: &Saved,
        ranges: &[Range],
        input: &[u8],
    ) -> Result<(), Error> {
        {
            let mut f = self.0.borrow_mut();
            if let Some(fault) = &mut f.scatters {
                if fault.after == 0 {
                    return Err(fault.err.clone());
                }
                fault.after -= 1;
            }
        }
        let k = saved
            .downcast_ref::<Kept>()
            .ok_or(Error::RowsWrite)?;
        let mut img = k.img.borrow_mut();
        let mut o = 0usize;
        for r in ranges {
            let len = r.len as usize;
            let off = r.off as usize;
            img[off..off + len].copy_from_slice(&input[o..o + len]);
            o += len;
        }
        Ok(())
    }
}
