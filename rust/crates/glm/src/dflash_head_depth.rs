//! The MTP head's depth for a GLM stream drafting with it beside DFlash2:
//! main's own rule, so its rounds cost main's.
//!
//! Port of `zig/src/families/glm/metal_dflash_head_depth.zig` (208 lines,
//! including its four inline walks). `Stream` holds the rule's own state and
//! the last head round's ask, first flag, window outcome and waiting cost;
//! `Head` owns main's facts (a lanes `Config`) and the depth rule built from
//! them. The wrapper maps upstream's `lanes.depth` calls onto the ported
//! `tensorfold_lanes::depth::Rule` methods (`depth`, `observe_cost`,
//! `observe_depth`); upstream's `observeShared` updates acceptance without a
//! stream cost through `observe_depth`, not the rule's unrelated
//! `observe_shared` round-price observer. The wrapper's errors are its own
//! [`Error`]: rule refusals carry `tensorfold_lanes::Error` and a malformed
//! shared call reports [`Error::BadDraftOptions`].

use std::ffi::c_void;

use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::depth::{Probe, Rule, State, Who};

/// The family's window width (`state.zig:8  pub const max_rows`).
pub const MAX_ROWS: u32 = 16;

/// The wrapper's refusals: the rule's own, or a shared call whose stream and
/// option slices disagree or exceed one window.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Rule(tensorfold_lanes::Error),
    BadDraftOptions,
}

impl From<tensorfold_lanes::Error> for Error {
    fn from(e: tensorfold_lanes::Error) -> Error {
        Error::Rule(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Rule(e) => e.fmt(f),
            Error::BadDraftOptions => f.write_str("BadDraftOptions"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Rule(e) => Some(e),
            Error::BadDraftOptions => None,
        }
    }
}

/// A stream's head rounds: the rule's state, and what its last head round
/// asked and its window verified.
///
/// Upstream: `metal_dflash_head_depth.zig:7  pub const Stream`.
#[derive(Default)]
pub struct Stream {
    pub state: Option<State>,
    /// The drafts its last round asked of the head (None: that round was not
    /// the head's).
    pub asked: Option<u32>,
    /// That round was the prompt's first: its time carries the
    /// prefill-to-decode switch.
    pub first: bool,
    /// The drafts the window after it verified.
    pub held: Option<u32>,
    /// That round's time, priced after the next depth as main's round loop
    /// prices it.
    pub cost: Option<Cost>,
}

impl Stream {
    /// Drops the rule's state and clears the last round (upstream's `deinit`
    /// frees the state and resets the stream; Rust's drops do the freeing).
    pub fn deinit(&mut self) {
        *self = Stream::default();
    }
}

/// A head round's time waiting for the rule: main observes it after it has
/// chosen the next round's depth.
///
/// Upstream: `metal_dflash_head_depth.zig:21  pub const Cost`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub held: u32,
    pub ms: f64,
    pub first: bool,
}

/// Main's depth rule, made from main's facts (no drafter loaded): its prior,
/// window costs, head step and probes.
///
/// Upstream: `metal_dflash_head_depth.zig:24  pub const Head`.
pub struct Head {
    /// The config tables `rule` points into; boxed so the rule's raw table
    /// pointers stay valid if the head moves.
    cfg: Box<Config>,
    rule: Rule,
}

impl Head {
    /// Builds main's config over [`MAX_ROWS`] and the rule over main's facts.
    ///
    /// Upstream: `metal_dflash_head_depth.zig:29  pub fn init`.
    ///
    /// # Errors
    /// [`tensorfold_lanes::Error`] from the config's derivation.
    pub fn init(m: &Model<'_>) -> Result<Box<Head>, Error> {
        let cfg = Box::new(Config::new(m, MAX_ROWS, MAX_ROWS - 1)?);
        let mut rule = Rule::new(
            cfg.k.clone(),
            &cfg.depth_prior,
            cfg.most_drafts,
            &cfg.family_costs,
            &cfg.shared_costs,
            cfg.mtp_step_ms,
            cfg.plain_guard,
            false,
            cfg.batch_rows,
        );
        rule.draft_step_ms = cfg.draft_step_ms;
        rule.batched_heads = cfg.draft_streams;
        Ok(Box::new(Head { cfg, rule }))
    }

    /// The derived main facts the rule prices from.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn who(s: &mut Stream, room: i64) -> Who {
        Who {
            state: &mut s.state,
            sampled: false,
            draft_room: room,
            finished: false,
            forced: false,
            granted: None,
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        }
    }

    /// The last head round's outcome: `accepted` of its window's drafts kept
    /// now, its `ms` once the next depth is set.
    ///
    /// Upstream: `metal_dflash_head_depth.zig:50  pub fn observe`.
    ///
    /// # Errors
    /// The rule's own refusal.
    pub fn observe(
        &mut self,
        s: &mut Stream,
        accepted: u32,
        ms: f64,
    ) -> Result<(), Error> {
        self.price(s)?;
        let (Some(asked), Some(held)) = (s.asked, s.held) else {
            return Ok(());
        };
        s.asked = None;
        s.held = None;
        if held > asked || accepted > held {
            return Ok(()); // a copy window: the core prices copies, not the head
        }
        if held > 0 {
            self.rule.observe_depth(
                Self::who(s, i64::from(MAX_ROWS)),
                i64::from(held),
                i64::from(accepted),
            )?;
        }
        if ms > 0.0 {
            s.cost = Some(Cost {
                held,
                ms,
                first: s.first,
            });
        }
        Ok(())
    }

    /// The waiting round time goes into the rule (main's order: conclude,
    /// next depth, then the round's cost).
    ///
    /// Upstream: `metal_dflash_head_depth.zig:62  pub fn price`.
    ///
    /// # Errors
    /// The rule's own refusal.
    pub fn price(&mut self, s: &mut Stream) -> Result<(), Error> {
        let Some(c) = s.cost.take() else {
            return Ok(());
        };
        self.rule.observe_cost(
            i64::from(c.held),
            c.ms,
            c.first,
            Some(Self::who(s, i64::from(MAX_ROWS))),
        )?;
        Ok(())
    }

    /// The head's drafts this round: main's priced depth, within what the
    /// core asked (`asked` 0: none).
    ///
    /// Upstream: `metal_dflash_head_depth.zig:69  pub fn depth`.
    ///
    /// # Errors
    /// The rule's own refusal.
    pub fn depth(&mut self, s: &mut Stream, asked: u32, first: bool) -> Result<u32, Error> {
        if asked == 0 {
            return Ok(0);
        }
        // the core asks min(7, room - 1), or one with a copy ahead: only 2..6
        // says the cache's room binds
        let room: i64 = if (2..7).contains(&asked) {
            i64::from(asked) + 1
        } else {
            i64::from(MAX_ROWS)
        };
        let d = self.rule.depth(Self::who(s, room))?.max(0) as u32;
        self.price(s)?;
        let out = asked.min(d);
        s.asked = Some(out);
        s.first = first;
        s.held = None;
        Ok(out)
    }

    /// Updates the head's acceptance without a stream cost (a shared window).
    ///
    /// Upstream: `metal_dflash_head_depth.zig:82  pub fn observeShared`.
    ///
    /// # Errors
    /// The rule's own refusal.
    pub fn observe_shared(&mut self, s: &mut Stream, accepted: u32) -> Result<(), Error> {
        self.price(s)?;
        let (Some(asked), Some(held)) = (s.asked, s.held) else {
            return Ok(());
        };
        s.asked = None;
        s.held = None;
        if held > asked || accepted > held {
            return Ok(());
        }
        if held > 0 {
            self.rule.observe_depth(
                Self::who(s, i64::from(MAX_ROWS)),
                i64::from(held),
                i64::from(accepted),
            )?;
        }
        Ok(())
    }

    /// Prices each stream's waiting round, budgets the head's drafts across
    /// the streams and records what each asked; the rule sets no stream cost
    /// here.
    ///
    /// Upstream: `metal_dflash_head_depth.zig:96  pub fn sharedDepths`.
    ///
    /// # Errors
    /// [`Error::BadDraftOptions`] when the stream or option slices disagree
    /// or exceed one window, else the rule's own refusal.
    pub fn shared_depths(
        &mut self,
        streams: &mut [&mut Stream],
        asks: &[u32],
        firsts: &[bool],
        sampled: bool,
        total_streams: usize,
        out: &mut [u32],
    ) -> Result<(), Error> {
        let n = streams.len();
        if n == 0 || n > MAX_ROWS as usize || asks.len() != n || firsts.len() != n || out.len() != n
        {
            return Err(Error::BadDraftOptions);
        }
        let mut whos = Vec::with_capacity(n);
        for (s, &asked) in streams.iter_mut().zip(asks) {
            let room: i64 = if (2..7).contains(&asked) {
                i64::from(asked) + 1
            } else {
                i64::from(MAX_ROWS)
            };
            whos.push(Who {
                state: &mut s.state,
                sampled,
                draft_room: room,
                finished: false,
                forced: false,
                granted: None,
                gain: None,
                grant_short: false,
                lone: false,
                stream: None,
            });
        }
        let mut unused: u8 = 0;
        let probe = Probe {
            ptr: &mut unused as *mut u8 as *mut c_void,
            copy: no_copy,
        };
        let mut raw = vec![0i64; n];
        self.rule
            .budgets_for(&whos, probe, sampled, &mut raw, total_streams)?;
        for i in 0..n {
            let s = &mut *streams[i];
            self.price(s)?;
            let picked: u32 = if asks[i] == 0 {
                0
            } else {
                asks[i].min(raw[i].max(0) as u32)
            };
            s.asked = Some(picked);
            s.first = firsts[i];
            s.held = None;
            out[i] = picked;
        }
        Ok(())
    }
}

/// The copy-ahead probe for a shared head budget: never a copy.
unsafe fn no_copy(_: *mut c_void, _: *mut Who) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::contract::zig_random::Random;

    /// Upstream's test model (`metal_dflash_head_depth.zig:118`).
    fn test_model(costs: &[tensorfold_lanes::Cost]) -> Model<'_> {
        Model {
            exact_width: MAX_ROWS,
            mtp: true,
            speculate: true,
            plain_guard: true,
            drafts: 4,
            window_costs: costs,
            mtp_step_ms: 1.3,
            depth_rate: 0.08,
            hidden_rows: true,
            batch_rows: MAX_ROWS,
            ..Model::default()
        }
    }

    /// Upstream's test costs (`metal_dflash_head_depth.zig:122`).
    fn test_costs() -> [tensorfold_lanes::Cost; MAX_ROWS as usize] {
        std::array::from_fn(|i| tensorfold_lanes::Cost {
            width: (i as u32) + 1,
            ms: 13.0 + 4.1 * i as f64,
        })
    }

    /// Upstream: `metal_dflash_head_depth.zig:128`. The seeded random draws
    /// use the same Zig `DefaultPrng` stream (`zig_random::Random`).
    #[test]
    fn the_heads_depth_is_mains_the_same_rule_facts_and_order_a_round_priced_after_the_next_depth_round_by_round(
    ) {
        let costs = test_costs();
        let mut h = Head::init(&test_model(&costs)).unwrap();
        let main_cfg = Config::new(&test_model(&costs), MAX_ROWS, MAX_ROWS - 1).unwrap();
        let mut main_rule = Rule::new(
            main_cfg.k,
            &main_cfg.depth_prior,
            main_cfg.most_drafts,
            &main_cfg.family_costs,
            &main_cfg.shared_costs,
            main_cfg.mtp_step_ms,
            true,
            false,
            MAX_ROWS,
        );
        let mut s = Stream::default();
        let mut main_state: Option<State> = None;
        let mw = Who {
            state: &mut main_state,
            sampled: false,
            draft_room: 8,
            finished: false,
            forced: false,
            granted: None,
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        };
        let mut prng = Random::new(7);
        let mut last = Cost {
            held: 0,
            ms: 0.0,
            first: false,
        };
        for i in 0..200 {
            let d = h.depth(&mut s, 7, i == 0).unwrap();
            let want = main_rule.depth(mw).unwrap();
            assert_eq!(i64::from(d), want);
            assert!(d <= 4); // main's facts hold four at most, not the drafter's seven
            let kept: u32 = d.min(prng.uint_less_than_u32(4));
            let ms = 13.0 + 5.4 * f64::from(d) + 8.0 * prng.float(); // jittered timing
            if i > 0 {
                main_rule
                    .observe_cost(i64::from(last.held), last.ms, last.first, Some(mw))
                    .unwrap(); // main prices next depth
            }
            s.held = Some(d);
            h.observe(&mut s, kept, ms).unwrap();
            if d > 0 {
                main_rule
                    .observe_depth(mw, i64::from(d), i64::from(kept))
                    .unwrap();
            }
            last = Cost {
                held: d,
                ms,
                first: i == 0,
            };
        }
    }

    /// Upstream: `metal_dflash_head_depth.zig:159`.
    #[test]
    fn the_cores_ask_bounds_the_head_none_when_it_asks_none_one_when_a_copy_is_ahead() {
        let costs = test_costs();
        let mut h = Head::init(&test_model(&costs)).unwrap();
        let mut s = Stream::default();
        assert_eq!(0, h.depth(&mut s, 0, false).unwrap());
        assert!(h.depth(&mut s, 1, false).unwrap() <= 1);
        assert!(h.depth(&mut s, 7, false).unwrap() >= 1); // the prior pays for a draft at these costs
    }

    /// Upstream: `metal_dflash_head_depth.zig:171`.
    #[test]
    fn a_window_holding_more_than_the_head_asked_is_a_copy_it_moves_neither_acceptance_nor_cost() {
        let costs = test_costs();
        let mut h = Head::init(&test_model(&costs)).unwrap();
        let mut s = Stream::default();
        let _ = h.depth(&mut s, 7, false).unwrap();
        let before = s.state.as_ref().unwrap().p.clone();
        s.held = Some(9);
        h.observe(&mut s, 9, 60.0).unwrap();
        assert_eq!(s.state.as_ref().unwrap().p, before);
        if let Some(t) = s.state.as_ref().unwrap().ms.as_ref() {
            assert_eq!(t.get(9), None);
        }
        assert_eq!(None, s.asked);
    }

    /// Upstream: `metal_dflash_head_depth.zig:188`. Upstream's streams are
    /// pointers; the port takes mutable stream references (adapted).
    #[test]
    fn shared_depths_budgets_across_streams_and_observe_shared_updates_acceptance_without_stream_cost(
    ) {
        let costs = test_costs();
        let mut h = Head::init(&test_model(&costs)).unwrap();
        let mut s0 = Stream::default();
        let mut s1 = Stream::default();
        let mut out = [0u32; 2];
        h.shared_depths(
            &mut [&mut s0, &mut s1],
            &[7, 3],
            &[true, false],
            false,
            3,
            &mut out,
        )
        .unwrap();
        assert!(out[0] <= 4 && out[1] <= 3);
        s0.held = Some(out[0]);
        s1.held = Some(out[1]);
        let p0 = s0.state.as_ref().unwrap().p.clone();
        h.observe_shared(&mut s0, out[0].min(1)).unwrap();
        h.observe_shared(&mut s1, out[1]).unwrap();
        assert!(s0.cost.is_none() && s0.asked.is_none() && s0.held.is_none());
        if out[0] > 0 {
            assert_ne!(p0, s0.state.as_ref().unwrap().p);
        }
    }
}
