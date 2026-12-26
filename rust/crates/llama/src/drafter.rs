//! A smaller Llama drafting host side: its fixed bytes, a slot's growth
//! accounting, the common prefix, acceptance history and probe schedule.
//!
//! Port of `zig/src/families/llama/drafter.zig` (566 lines) — the host math
//! and request accounting. The Metal buffers, chained GPU steps and slot
//! caches stay device-bound gaps.

use crate::config::Config;
use crate::pricing::{self, Fit};
use crate::snapshot;
use crate::state;

/// Token slots the chained steps draw into (drafter.zig:27 `ring`).
pub const RING: usize = 4096;
/// Drafts a round until the rates are measured (drafter.zig:29 `first_depth`).
pub const FIRST_DEPTH: usize = 6;
/// The acceptance prior (drafter.zig:31 `prior_kept`).
pub const PRIOR_KEPT: f64 = 2.0;
const PRIOR_TRIED: f64 = 3.0;
const DECAY: f64 = 0.9;
/// While a request stands aside a round drafts after `probe_every`, then
/// twice as many each time, up to `probe_most` (drafter.zig:35).
pub const PROBE_EVERY: u32 = 64;
pub const PROBE_MOST: u32 = 1024;

/// Up to `capacity` tokens for each of `streams` caches, in the target's
/// ledger (drafter.zig:20 `Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub capacity: usize,
    pub streams: u32,
    pub copy_min_match: i64,
    pub copy_enter_match: i64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            capacity: 0,
            streams: 0,
            copy_min_match: 4,
            copy_enter_match: 8,
        }
    }
}

/// What a slot's cache holds now: its capacity and the rows written
/// (drafter.zig:385 `Held`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub capacity: usize,
    pub len: usize,
}

/// Bytes a slot holding `have` takes to grow to `rows`: the new cache, and
/// the old state's copy while it moves (drafter.zig:389 `growth`).
#[must_use]
pub fn growth(c: &Config, have: Option<Held>, rows: usize) -> u64 {
    if let Some(h) = have {
        if h.capacity >= rows {
            return 0;
        }
    }
    state::cache_bytes(c, rows) as u64
        + have.map_or(0, |h| snapshot::bytes(c, h.len))
}

/// The common prefix's length of two token slices (drafter.zig:416
/// `commonPrefix`).
#[must_use]
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Bytes the drafter holds beside its weights and caches: its scratches and
/// token slots (drafter.zig:88 `fixedBytes`). `scratch_bytes` is the host
/// scratch plan for `rows` rows.
#[must_use]
pub fn fixed_bytes(c: &Config, scratch_bytes: impl Fn(&Config, usize) -> u64) -> u64 {
    scratch_bytes(c, state::BATCH_ROWS)
        + scratch_bytes(c, state::PROMPT_ROWS)
        + (RING * 4) as u64
}

/// A warmed value freed when its warm-up fails: nothing made before the
/// warm-up outlives a failed start (drafter.zig:401 `started`).
pub trait Warm {
    type Error;
    fn warm(&mut self) -> Result<(), Self::Error>;
    fn deinit(&mut self);
}

/// Runs `d.warm()`, calling `d.deinit()` on failure (drafter.zig:401).
///
/// # Errors
/// The warm-up's own error.
pub fn started<D: Warm>(d: &mut D) -> Result<(), D::Error> {
    match d.warm() {
        Ok(()) => Ok(()),
        Err(e) => {
            d.deinit();
            Err(e)
        }
    }
}

/// The host drafter state the request accounting reads (drafter.zig:41
/// `Drafter`'s host fields; the Metal buffers, caches and scratch stay gaps).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drafter {
    pub options: Options,
    /// Taken slots (upstream `slots` where `.taken`).
    pub taken: usize,
    pub step_ms: Option<f64>,
    pub kept: f64,
    pub tried: f64,
    pub rounds: Fit,
}

impl Drafter {
    /// The streams holding a slot (drafter.zig:180 `sharers`).
    #[must_use]
    pub fn sharers(&self) -> usize {
        self.taken
    }

    /// Rows a stream of `capacity` tokens drafts within: its context, a
    /// window of drafts and the draw after them (drafter.zig:200 `rowsFor`).
    #[must_use]
    pub fn rows_for(&self, capacity: usize) -> usize {
        (capacity + state::WINDOW_ROWS).min(self.options.capacity)
    }

    /// A slot holding `capacity`/`len` grows to `rows` (drafter.zig:246
    /// `growthFn`).
    #[must_use]
    pub fn growth(&self, c: &Config, have: Option<Held>, rows: usize) -> u64 {
        if self.taken == 0 {
            return 0;
        }
        growth(c, have, rows)
    }
}

/// One stream's proposal's host accounting (drafter.zig:424 `Request`'s
/// pure fields; the suffix lookup and output buffer stay lane-host gaps).
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub asked: Option<Asked>,
    pub returned: Option<f64>,
    pub kept: f64,
    pub tried: f64,
    pub rounds: u64,
    pub offered: u64,
    pub landed: u64,
    pub unfit: bool,
    pub alone: bool,
    pub aside: u32,
    pub gap: u32,
    pub probing: bool,
    pub unverified: u8,
    pub copied: bool,
}

/// What the last proposal asked (drafter.zig:430).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked {
    pub len: usize,
    pub max_draft: i64,
}

impl Default for Request {
    fn default() -> Self {
        Request {
            asked: None,
            returned: None,
            kept: PRIOR_KEPT,
            tried: PRIOR_TRIED,
            rounds: 0,
            offered: 0,
            landed: 0,
            unfit: false,
            alone: true,
            aside: 0,
            gap: PROBE_EVERY,
            probing: false,
            unverified: 0,
            copied: false,
        }
    }
}

impl Request {
    /// Drafts at the measured rates (first_depth before); 0 where a plain
    /// round lands more; a probe drafts anyway (drafter.zig:478 `want`).
    #[must_use]
    pub fn want(&self, d: &Drafter, max_draft: i64, probe: bool) -> usize {
        let most = max_draft.min((state::WINDOW_ROWS - 1) as i64) as usize;
        let Some(step) = d.step_ms else {
            return FIRST_DEPTH.min(most);
        };
        if d.rounds.samples == 0 {
            return FIRST_DEPTH.min(most);
        }
        if probe {
            return if most == 0 {
                0
            } else {
                pricing::depth_drafting(self.kept / self.tried, d.rounds, step, most)
            };
        }
        let streams = d.sharers();
        if streams > 1 {
            return pricing::depth_shared(self.kept / self.tried, d.rounds, step, most, streams);
        }
        pricing::depth(self.kept / self.tried, d.rounds, step, most)
    }

    /// The round's outcome: `rows` the window's rows, `kept` its drafts
    /// landed (no ask this round: a plain step) (drafter.zig:546 `round`).
    pub fn round(&mut self, d: &mut Drafter, rows: u32, kept: u32, now: impl FnOnce() -> f64) {
        self.rounds += 1;
        let asked = self.asked.take();
        if asked.is_none() {
            return;
        }
        if self.copied {
            // the suffix lookup's own observation (lane host) is a gap
            return;
        }
        if rows < 2 {
            if !self.probing {
                return;
            }
            self.unverified += 1;
            if self.unverified < 2 {
                return;
            }
            self.gap = (2 * self.gap).min(PROBE_MOST);
            self.aside = 0;
            self.probing = false;
            return;
        }
        self.gap = if self.probing {
            (2 * self.gap).min(PROBE_MOST)
        } else {
            PROBE_EVERY
        };
        self.aside = 0;
        self.probing = false;
        if let Some(t) = self.returned {
            if self.alone {
                d.rounds.add(rows as f64, now() - t);
            }
        }
        let offered = rows - 1;
        self.offered += offered as u64;
        self.landed += kept as u64;
        let k = kept as f64;
        let judged = k + if kept < offered { 1.0 } else { 0.0 };
        self.kept = DECAY * self.kept + k;
        self.tried = DECAY * self.tried + judged;
        d.kept = DECAY * d.kept + k;
        d.tried = DECAY * d.tried + judged;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../fixtures/drafter_config.json");

    /// Mirrors drafter.zig:543: a warm-up that fails frees the drafter it was
    /// made for.
    #[test]
    fn llama_drafter_a_warm_up_that_fails_frees_the_drafter_it_was_made_for() {
        struct Fake<'a> {
            freed: &'a mut bool,
        }
        impl Warm for Fake<'_> {
            type Error = &'static str;
            fn warm(&mut self) -> Result<(), Self::Error> {
                Err("WarmUpFailed")
            }
            fn deinit(&mut self) {
                *self.freed = true;
            }
        }
        let mut freed = false;
        let mut f = Fake { freed: &mut freed };
        assert_eq!(Err("WarmUpFailed"), started(&mut f));
        assert!(freed);
    }

    /// Mirrors drafter.zig:552: a slot's growth counts the new cache and the
    /// old state's copy, nothing when it holds enough.
    #[test]
    fn llama_drafter_a_slots_growth_counts_the_new_cache_and_the_old_states_copy_nothing_when_it_holds_enough()
    {
        let c = crate::config::parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(
            state::cache_bytes(&c, 9000) as u64,
            growth(&c, None, 9000)
        );
        assert_eq!(
            state::cache_bytes(&c, 9000) as u64 + snapshot::bytes(&c, 3000),
            growth(
                &c,
                Some(Held {
                    capacity: 4096,
                    len: 3000
                }),
                9000
            )
        );
        assert_eq!(
            0,
            growth(
                &c,
                Some(Held {
                    capacity: 9000,
                    len: 3000
                }),
                9000
            )
        );
    }

    /// Mirrors drafter.zig:559: the common prefix and the acceptance history.
    #[test]
    fn llama_drafter_the_common_prefix_and_the_acceptance_history() {
        assert_eq!(3, common_prefix(&[1, 2, 3, 4], &[1, 2, 3, 9, 9]));
        assert_eq!(2, common_prefix(&[1, 2], &[1, 2, 3]));
        assert_eq!(0, common_prefix(&[], &[1]));
        let mut d = Drafter::default();
        let mut r = Request {
            asked: Some(Asked {
                len: 10,
                max_draft: 15,
            }),
            ..Request::default()
        };
        r.round(&mut d, 7, 6, || 0.0); // six drafts, all landed: no break counted
        assert!((r.kept - (DECAY * PRIOR_KEPT + 6.0)).abs() < 1e-9);
        assert!((r.tried - (DECAY * PRIOR_TRIED + 6.0)).abs() < 1e-9);
        assert!((d.kept - 6.0).abs() < 1e-9); // the next request's prior
        assert!(r.asked.is_none());
        r.asked = Some(Asked {
            len: 17,
            max_draft: 15,
        });
        r.round(&mut d, 7, 2, || 0.0); // two of six: the third broke
        assert_eq!(12, r.offered);
        assert_eq!(8, r.landed);
        r.round(&mut d, 1, 0, || 0.0); // a plain step: no history
        assert_eq!(3, r.rounds);
        assert_eq!(12, r.offered);
    }

    /// Port-added mirror of drafter_test.zig's stand-aside case: a stream
    /// stands aside where drafts cost, and a probe drafts again.
    #[test]
    fn port_added_a_stream_stands_aside_where_drafts_cost_and_a_probe_drafts_again() {
        let mut d = Drafter {
            taken: 1,
            step_ms: Some(30.0),
            kept: 0.0,
            tried: 0.0,
            ..Drafter::default()
        };
        for i in 0..20u32 {
            let rows = 2 + i % 6;
            d.rounds.add(rows as f64, 60.0 + 5.0 * rows as f64);
        }
        let mut r = Request {
            kept: 0.5,
            tried: 5.0,
            ..Request::default()
        };
        assert_eq!(0, r.want(&d, 15, false));
        assert!(r.want(&d, 15, true) >= 1);
        r.asked = Some(Asked {
            len: 10,
            max_draft: 15,
        });
        r.round(&mut d, 1, 0, || 0.0);
        assert!((r.kept - 0.5).abs() < 1e-9);
        assert_eq!(0, r.offered);
        r.kept = 9.0;
        r.tried = 10.0;
        d.step_ms = Some(3.0);
        assert!(r.want(&d, 15, false) >= 4);
    }

    /// Port-added mirror of drafter_test.zig's probe-gap cases.
    #[test]
    fn port_added_a_probe_stays_armed_until_verified_and_disarms_after_one_more_plain_round() {
        let mut d = Drafter::default();
        let mut r = Request {
            aside: 7,
            gap: 8,
            probing: true,
            ..Request::default()
        };
        r.asked = Some(Asked {
            len: 10,
            max_draft: 15,
        });
        r.round(&mut d, 1, 0, || 0.0);
        assert_eq!(7, r.aside);
        assert_eq!(8, r.gap);
        assert!(r.probing);
        r.asked = Some(Asked {
            len: 11,
            max_draft: 15,
        });
        r.round(&mut d, 3, 1, || 0.0);
        assert_eq!(0, r.aside);
        assert_eq!(16, r.gap);
        assert!(!r.probing);
        r.asked = Some(Asked {
            len: 13,
            max_draft: 15,
        });
        r.round(&mut d, 4, 3, || 0.0);
        assert_eq!(64, r.gap);
    }
}
