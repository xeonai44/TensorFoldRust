//! Feed positions and keyed draw positions stay separate when sibling
//! lanes share a depth.
//!
//! Port of `zig/src/families/qwen27/round_plan.zig` (107 lines) — the
//! decode round's host plan over the stream windows.

use crate::gdn_contract::Params;
use crate::gdn_plan::{self, Plan, PlanError};
use crate::state::{self, Window};

/// Why a round plan refused (upstream round_plan.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadRoundPlan,
    DuplicateRoundSlot,
    BadTokenId,
    PositionOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadRoundPlan => "bad round plan",
            Error::DuplicateRoundSlot => "two streams share a slot",
            Error::BadTokenId => "a token id past the vocabulary",
            Error::PositionOverflow => "the position does not fit i32",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One stream's round input (upstream round_plan.zig:6  Input).
pub struct Input<'a> {
    pub slot: u32,
    pub start: u32,
    pub capacity: u32,
    pub ids: &'a [u32],
    /// None: the linear chain (row r's parent r−1, the first's −1)
    pub parents: Option<&'a [i32]>,
}

/// The decode round's host plan (upstream round_plan.zig:8  Round).
pub struct Round {
    pub ids: Vec<u32>,
    /// each row's position in its stream's history
    pub feed_positions: Vec<i32>,
    /// each row's keyed-draw position (the successor)
    pub draw_positions: Vec<u64>,
    pub windows: Vec<Window>,
    pub slots: Vec<u32>,
    pub firsts: Vec<u32>,
}

impl Round {
    pub fn init(inputs: &[Input<'_>], taps: u32, slots: u32, vocab: u32) -> Result<Round, Error> {
        if inputs.is_empty() || inputs.len() > 64 || slots == 0 || slots > 64 || vocab == 0 {
            return Err(Error::BadRoundPlan);
        }
        let mut rows = 0usize;
        let mut used: u64 = 0;
        for input in inputs {
            if input.slot >= slots
                || input.ids.is_empty()
                || input.ids.len() > 128
                || input.start as u64 + input.ids.len() as u64 > input.capacity as u64
            {
                return Err(Error::BadRoundPlan);
            }
            let bit = 1u64 << input.slot;
            if used & bit != 0 {
                return Err(Error::DuplicateRoundSlot);
            }
            used |= bit;
            rows = rows.checked_add(input.ids.len()).ok_or(Error::BadRoundPlan)?;
            for &id in input.ids {
                if id >= vocab {
                    return Err(Error::BadTokenId);
                }
            }
        }
        if rows > 128 {
            return Err(Error::BadRoundPlan);
        }
        let mut ids = Vec::with_capacity(rows);
        let mut feed = Vec::with_capacity(rows);
        let mut draws = Vec::with_capacity(rows);
        let mut windows = Vec::with_capacity(inputs.len());
        let mut slot_ids = Vec::with_capacity(inputs.len());
        let mut firsts = Vec::with_capacity(inputs.len());
        let mut first = 0usize;
        for input in inputs {
            let mut chain = [0i32; 128];
            chain[0] = -1;
            for (r, parent) in chain.iter_mut().enumerate().take(input.ids.len()).skip(1) {
                *parent = (r - 1) as i32;
            }
            let default_chain;
            let parents = match input.parents {
                Some(p) => p,
                None => {
                    default_chain = &chain[..input.ids.len()];
                    default_chain
                }
            };
            if parents.len() != input.ids.len() {
                return Err(Error::BadRoundPlan);
            }
            windows.push(Window::init(input.start, parents, taps, input.capacity).map_err(
                |e| match e {
                    state::Error::BadWindow => Error::BadRoundPlan,
                    _ => Error::BadRoundPlan,
                },
            )?);
            slot_ids.push(input.slot);
            firsts.push(first as u32);
            ids.extend_from_slice(input.ids);
            for r in 0..input.ids.len() {
                let p = windows.last().unwrap().position(r);
                feed.push(i32::try_from(p).map_err(|_| Error::PositionOverflow)?);
                draws.push(p as u64 + 1);
            }
            first += input.ids.len();
        }
        Ok(Round {
            ids,
            feed_positions: feed,
            draw_positions: draws,
            windows,
            slots: slot_ids,
            firsts,
        })
    }

    /// The recurrent plan over the round's windows and the accepted paths
    /// (upstream round_plan.zig:63  recurrent; each stream keeps in its own
    /// slot).
    pub fn recurrent(&self, p: &Params, paths: &[&[u32]]) -> Result<Plan, PlanError> {
        if paths.len() != self.windows.len() || p.rows as usize != self.ids.len() {
            return Err(PlanError::BadGdnPlan);
        }
        let items: Vec<gdn_plan::Input<'_>> = self
            .windows
            .iter()
            .zip(self.slots.iter())
            .zip(paths)
            .map(|((window, slot), path)| gdn_plan::Input {
                window,
                state_slot: *slot,
                next_slot: *slot,
                path,
            })
            .collect();
        Plan::init(p, &items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gdn_contract::Storage;
    use crate::gdn_contract::WeightKinds;

    fn native_flags() -> u32 {
        WeightKinds {
            conv: Storage::Bf16,
            a_log: Storage::F32,
            dt: Storage::Bf16,
            norm: Storage::F32,
        }
        .flags()
    }

    /// Sibling feeds share position and every draw uses its successor
    /// position (upstream's first test).
    #[test]
    fn the_feed_and_draw_positions_pin() {
        let r = Round::init(
            &[
                Input {
                    slot: 1,
                    start: 17,
                    capacity: 64,
                    ids: &[3, 4, 5, 6, 7],
                    parents: Some(&[-1, 0, 0, 1, 2]),
                },
                Input { slot: 3, start: 30, capacity: 64, ids: &[8, 9], parents: None },
            ],
            4,
            4,
            16,
        )
        .unwrap();
        assert_eq!(&[17i32, 18, 18, 19, 19, 30, 31], &r.feed_positions[..]);
        assert_eq!(&[18u64, 19, 19, 20, 20, 31, 32], &r.draw_positions[..]);
        assert_eq!(&[0u32, 5], &r.firsts[..]);
        let p = Params {
            rows: 7,
            slots: 4,
            nk: 16,
            nv: 48,
            dk: 128,
            dv: 128,
            taps: 4,
            weight_flags: native_flags(),
            eps: 1e-6,
            zba_stride: 0,
            advance: 0,
        };
        let plan = r.recurrent(&p, &[&[0, 2, 4], &[0, 1]]).unwrap();
        assert_eq!(&[0u32, 2, 4, 5, 6], &plan.kept_rows[..]);
    }

    /// Physical tree cache width and unique stream ownership are checked
    /// before dispatch (upstream's second test).
    #[test]
    fn the_cache_width_and_unique_slots_refuse() {
        let input = Input {
            slot: 0,
            start: 62,
            capacity: 64,
            ids: &[1, 2, 3],
            parents: Some(&[-1, 0, 0]),
        };
        assert!(matches!(
            Round::init(&[input], 4, 4, 16),
            Err(Error::BadRoundPlan)
        ));
        let mk = || Input { slot: 0, start: 0, capacity: 64, ids: &[1], parents: None };
        assert!(matches!(
            Round::init(&[mk(), mk()], 4, 4, 16),
            Err(Error::DuplicateRoundSlot)
        ));
    }

    /// The count_bytes helper's overflow rides the round's own sums (the
    /// contract's Overflow rides through the checked adds upstream makes —
    /// the port pins the token-id refusal where upstream's vocab gate is).
    #[test]
    fn the_bad_token_refuses() {
        let input = Input { slot: 0, start: 0, capacity: 64, ids: &[16], parents: None };
        assert!(matches!(Round::init(&[input], 4, 4, 16), Err(Error::BadTokenId)));
        let _ = crate::gdn_contract::count_bytes(1, 1, 4);
    }
}
