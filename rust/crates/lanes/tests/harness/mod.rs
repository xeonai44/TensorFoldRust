//! The drafted family's test fixtures (upstream `drafted_test.zig`): a fake
//! drafter that rebuilds a stream's history from the target's features and
//! drafts its next tokens, now and then wrong.
//!
//! Port of the `FakeDrafter` half of `zig/src/core/lanes/drafted_test.zig`
//! (599 lines with its walks). The `Strict` backend and the walks follow.

use std::collections::HashMap;

use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{Dtype, Space};
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::fake::{self, next};
use tensorfold_lanes::stream::Stream;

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
