//! The drafted family's test fixtures (upstream `drafted_test.zig`): a fake
//! drafter that rebuilds a stream's history from the target's features and
//! drafts its next tokens, now and then wrong.
//!
//! Port of the `FakeDrafter` half of `zig/src/core/lanes/drafted_test.zig`
//! (599 lines with its walks). The `Strict` backend and the walks follow.

use std::collections::HashMap;

use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{
    Backend as DrafterBackend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window,
};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::fake::{self, Fake, next};
use tensorfold_lanes::stream::{Reuse, Spec, Stream};

/// What a lane keeps: the history rebuilt from the target's rows and the
/// drafts held (drafted_test.zig:37 Lane).
#[derive(Default)]
struct Lane {
    history: Vec<u32>,
    held: Vec<u32>,
}

/// How a fake call fails (drafted_test.zig:21).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fail {
    #[default]
    None,
    Open,
    Absorb,
}

/// The taps the fake drafter reads (drafted_test.zig:38).
const TAPS: [u32; 3] = [44, 47, 49];
/// A row the drafter has no state for (restored by prompt reuse)
/// (drafted_test.zig:39).
const UNSEEN: u32 = fake::VOCAB + 1;

/// Rebuilds a stream's history from the target's features and drafts its next
/// tokens, now and then wrong (drafted_test.zig:19 FakeDrafter).
pub struct FakeDrafter {
    lanes: HashMap<usize, Lane>,
    pub fail: Fail,
    facts: Facts<'static>,
    pub opens: u32,
    pub absorbs: u32,
    pub proposed_absorbs: u32,
    pub holds: u32,
    pub helds: u32,
    pub releases: u32,
    pub widest_hold: usize,
    pub rows: u64,
    pub prompt_rows: u64,
    pub live_rows: u64,
    /// A flag the hold sets when the first stream's order is as expected
    /// (drafted_test.zig:33).
    pub observe_first: Option<*mut bool>,
    pub ordered: bool,
    /// The last opened stream's first absorbed row (drafted_test.zig:35).
    pub first_start: Option<u64>,
}

impl Default for FakeDrafter {
    fn default() -> Self {
        FakeDrafter {
            lanes: HashMap::new(),
            fail: Fail::None,
            facts: Facts {
                depth: 6,
                step_ms: 0.5,
                ..Facts::default()
            },
            opens: 0,
            absorbs: 0,
            proposed_absorbs: 0,
            holds: 0,
            helds: 0,
            releases: 0,
            widest_hold: 0,
            rows: 0,
            prompt_rows: 0,
            live_rows: 0,
            observe_first: None,
            ordered: true,
            first_start: None,
        }
    }
}

impl FakeDrafter {
    /// A fake with one failure knob set (drafted_test.zig:21).
    #[must_use]
    pub fn with_fail(fail: Fail) -> FakeDrafter {
        FakeDrafter {
            fail,
            ..FakeDrafter::default()
        }
    }
}

fn injected(name: &str) -> Error {
    Error::Backend(name.to_owned())
}

impl Drafter for FakeDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }

    fn facts(&self) -> Facts<'_> {
        self.facts
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.opens += 1;
        if self.fail == Fail::Open {
            return Err(injected("Injected"));
        }
        if self.lanes.contains_key(&(s as usize)) {
            return Err(injected("OpenedTwice"));
        }
        self.lanes.insert(s as usize, Lane::default());
        self.first_start = None;
        Ok(())
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.absorbs += 1;
        if self.fail == Fail::Absorb {
            return Err(injected("Injected"));
        }
        for it in items {
            if it.propose {
                self.proposed_absorbs += 1;
            }
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            let f = it.features;
            if f.space != Space::Host
                || f.dtype != Dtype::U32
                || f.row_bytes != 4
                || it.follow.len() != f.rows as usize
                || f.ready.is_some()
            {
                return Err(injected("Shape"));
            }
            // SAFETY: the feature view is the target's live mapped rows, as
            // Features promises.
            let rows: &[u32] = unsafe {
                std::slice::from_raw_parts((f.buffer + f.offset) as *const u32, f.rows as usize)
            };
            if self.first_start.is_none() {
                self.first_start = Some(it.start);
            }
            while l.history.len() < it.start as usize {
                l.history.push(UNSEEN);
            }
            l.history.truncate(it.start as usize);
            l.history.extend_from_slice(rows);
            for (a, b) in it.follow[..it.follow.len() - 1].iter().zip(&rows[1..]) {
                if a != b {
                    return Err(injected("FollowMismatch"));
                }
            }
            self.rows += u64::from(f.rows);
            if it.prompt {
                self.prompt_rows += u64::from(f.rows);
            } else {
                self.live_rows += u64::from(f.rows);
            }
        }
        Ok(())
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        if let Some(seen) = self.observe_first {
            // SAFETY: the caller keeps the flag alive for the walk.
            let seen = unsafe { *seen };
            // SAFETY: the hold's stream is live under the crate's invariants.
            let first = unsafe { &*items[0].stream }.emitted().len() == 1;
            self.ordered = seen && first;
        }
        self.holds += 1;
        self.widest_hold = self.widest_hold.max(items.len());
        for it in items {
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            // the row before `pending` must be one it absorbed (hold's
            // contract): no drafting from nothing
            if l.history.len() + 1 != it.position as usize {
                return Err(injected("PositionMismatch"));
            }
            if l.history.is_empty() || l.history.last() == Some(&UNSEEN) {
                return Err(injected("NoRowToDraftFrom"));
            }
            let mut guess = l.history.clone();
            guess.push(it.pending);
            l.held.clear();
            for j in 0..it.depth {
                let at = it.position + u64::from(j);
                // SAFETY: the hold's stream is live under the crate's
                // invariants.
                let sampling: Option<Sampling> = unsafe { (*it.stream).sampling };
                let mut t = next(&guess, sampling, at);
                if at.wrapping_mul(2654435761).wrapping_add(u64::from(j)) % 5 == 0 {
                    t = (t + 1) % fake::VOCAB;
                }
                l.held.push(t);
                guess.push(t);
            }
        }
        Ok(())
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        self.helds += 1;
        for (s, o) in streams.iter().zip(out.iter_mut()) {
            let l = self
                .lanes
                .get(&(*s as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            if l.held.len() < o.len() {
                return Err(injected("TooFewDrafts"));
            }
            o.copy_from_slice(&l.held[..o.len()]);
        }
        Ok(())
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.releases += 1;
        self.lanes.remove(&(s as usize));
    }
}

/// The fake target holding features as `Features` promises (a keep overwrites
/// what it drops), refusing anything else (drafted_test.zig:144 Strict).
pub struct Strict {
    inner: tensorfold_lanes::fake::Fake,
    snaps: HashMap<usize, Snap>,
    /// Feature reads outside the valid rows.
    pub refused: u32,
    taps: [u32; 8],
    tap_count: usize,
}

/// One stream's held rows: where they start, the rows, and how many are valid.
#[derive(Default)]
struct Snap {
    start: u64,
    rows: Vec<u32>,
    valid: usize,
}

/// A row a keep dropped.
const POISON: u32 = 0xdead;

impl Default for Strict {
    fn default() -> Self {
        Strict {
            inner: tensorfold_lanes::fake::Fake::new(),
            snaps: HashMap::new(),
            refused: 0,
            taps: [0; 8],
            tap_count: 0,
        }
    }
}

impl Strict {
    /// A strict target over a fresh fake.
    #[must_use]
    pub fn new() -> Strict {
        Strict::default()
    }

    fn snap(&mut self, s: *mut Stream<'_>) -> &mut Snap {
        self.snaps.entry(s as usize).or_default()
    }
}

impl DrafterBackend for Strict {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.prefill(s)?;
        // SAFETY: the caller passes a live stream.
        let stream = unsafe { &*s };
        let sn = self.snap(s);
        sn.start = u64::from(stream.cached);
        sn.rows.clear();
        sn.rows
            .extend_from_slice(&stream.prompt()[stream.cached as usize..]);
        sn.valid = sn.rows.len();
        Ok(())
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.snap(s).valid = 0;
        self.inner.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.inner.verify(windows, out)?;
        for w in windows {
            // Drafted hands host tokens, never held drafts.
            if w.held != 0 {
                return Err(injected("HeldReachedTarget"));
            }
            let sn = self.snap(w.stream);
            sn.start = w.positions[0] - 1;
            sn.rows.clear();
            sn.rows.push(w.pending);
            sn.rows.extend_from_slice(w.tokens);
            sn.valid = sn.rows.len();
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)?;
        for (w, path) in windows.iter().zip(paths) {
            let sn = self.snap(w.stream);
            sn.valid = sn.valid.min(path.len());
            sn.rows[sn.valid..].fill(POISON);
        }
        Ok(())
    }

    fn draft(&mut self, _requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        Err(injected("TargetDraftCalled"))
    }

    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        if !self.snaps.is_empty() {
            return Err(injected("PreparedAfterForward"));
        }
        self.taps[..taps.len()].copy_from_slice(taps);
        self.tap_count = taps.len();
        Ok(())
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        if taps != &self.taps[..self.tap_count] {
            return Err(injected("TapsNotPrepared"));
        }
        let Some(sn) = self.snaps.get(&(s as usize)) else {
            return Err(injected("UnknownStream"));
        };
        if start < sn.start || start + u64::from(count) > sn.start + sn.valid as u64 {
            self.refused += 1;
            return Err(injected("RowsNotHeld"));
        }
        Ok(Features {
            buffer: sn.rows.as_ptr() as u64,
            offset: (start - sn.start) * 4,
            rows: count,
            row_bytes: 4,
            space: Space::Host,
            dtype: Dtype::U32,
            device: 0,
            ready: None,
        })
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s);
        self.snaps.remove(&(s as usize));
    }
}

/// A twenty-token prompt the walks share (drafted_test.zig:342).
pub const LONG: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4];

/// The wrapper over the strict target, streaming [`LONG`] restored whole from
/// a kept state: the head has no row yet (drafted_test.zig:475 Restored).
pub struct Restored {
    pub wrapped: Drafted<'static>,
    pub s: Box<Stream<'static>>,
}

impl Restored {
    /// Opens the target, saves the whole prompt, and streams it restored.
    ///
    /// # Panics
    /// The fake target's refusal.
    #[must_use]
    pub fn new() -> Restored {
        let mut target = Fake::new();
        let mut early = Stream::init(Spec::new("early", LONG, 1));
        target.prefill(&mut early).unwrap();
        // SAFETY: the early stream is live and owned here; the saved state is
        // left to the test's end, as tests may.
        let saved = unsafe { target.save_for_test(&mut early, LONG.len() as u32) }.unwrap();
        target.release(&mut early);
        let strict = Strict {
            inner: target,
            ..Strict::new()
        };
        let head = FakeDrafter::default();
        let mut wrapped = Drafted::init(Box::new(strict), Box::new(head)).unwrap();
        // boxed before the prefill: the fake keys its lanes by the stream's
        // address, which a move would change
        let mut s = Box::new(Stream::init(Spec {
            reuse: Reuse {
                saved: saved as *mut core::ffi::c_void,
                at: LONG.len() as u32,
                ..Reuse::default()
            },
            ..Spec::new("s", LONG, 32)
        }));
        wrapped.prefill(&mut *s).unwrap();
        Restored { wrapped, s }
    }
}
