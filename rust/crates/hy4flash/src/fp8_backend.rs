//! Hy4-flash behind `lanes.Backend`: host constants, measured verify/shared
//! cost tables, lane bookkeeping and the capacity fit check.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/backend.zig` (562 lines). The `Backend`
//! vtable, device streams, snapshots and `scoreLogprobs` (group A's
//! `logprobs.zig`) stay gaps.

use crate::fp8_dfly::MAX_DRAFTS;
use crate::fp8_model::{MAX_BATCH, MAX_SLOTS, MAX_WINDOW, PROMPT_ROWS, ROUND_ROWS};

/// Upstream: `backend.zig:20  pub const prompt_rows`.
pub const PROMPT_ROWS_U32: u32 = PROMPT_ROWS as u32;
/// Upstream: `backend.zig:21  pub const max_window`.
pub const MAX_WINDOW_U32: u32 = MAX_WINDOW as u32;
/// Upstream: `backend.zig:22  pub const max_batch`.
pub const MAX_BATCH_U32: u32 = MAX_BATCH as u32;
/// Upstream: `backend.zig:23  pub const round_rows`.
pub const ROUND_ROWS_U32: u32 = ROUND_ROWS as u32;
/// Upstream: `backend.zig:24  const handle_ring`.
pub const HANDLE_RING: usize = 1024;

/// A width's cost (`lanes.config.Cost`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub width: u32,
    pub ms: f64,
}

/// Measured TP=2 verify(R) curve (`backend.zig:27  hy4_window_costs`).
pub const HY4_WINDOW_COSTS: [Cost; MAX_WINDOW] = [
    Cost { width: 1, ms: 38.0 },
    Cost { width: 2, ms: 50.0 },
    Cost { width: 3, ms: 57.5 },
    Cost { width: 4, ms: 64.5 },
    Cost { width: 5, ms: 73.5 },
    Cost { width: 6, ms: 79.0 },
    Cost { width: 7, ms: 86.5 },
    Cost { width: 8, ms: 92.5 },
    Cost { width: 9, ms: 97.5 },
    Cost { width: 10, ms: 102.5 },
    Cost { width: 11, ms: 107.0 },
    Cost { width: 12, ms: 111.5 },
    Cost { width: 13, ms: 116.0 },
    Cost { width: 14, ms: 120.0 },
    Cost { width: 15, ms: 124.0 },
    Cost { width: 16, ms: 128.0 },
];

/// Measured TP=4 verify(R) on the four-rank ring
/// (`backend.zig:35  hy4_window_costs_w4`).
pub const HY4_WINDOW_COSTS_W4: [Cost; MAX_WINDOW] = [
    Cost { width: 1, ms: 25.9 },
    Cost { width: 2, ms: 29.9 },
    Cost { width: 3, ms: 33.4 },
    Cost { width: 4, ms: 37.8 },
    Cost { width: 5, ms: 40.4 },
    Cost { width: 6, ms: 45.1 },
    Cost { width: 7, ms: 48.5 },
    Cost { width: 8, ms: 51.8 },
    Cost { width: 9, ms: 53.5 },
    Cost { width: 10, ms: 56.0 },
    Cost { width: 11, ms: 58.5 },
    Cost { width: 12, ms: 61.0 },
    Cost { width: 13, ms: 63.3 },
    Cost { width: 14, ms: 65.6 },
    Cost { width: 15, ms: 67.9 },
    Cost { width: 16, ms: 70.1 },
];

/// A shared round's cost by rows: `base` ms at one row, then `slopes` ms a row
/// up to 8, 16, 32 rows and past 32.
///
/// Upstream: `backend.zig:45  fn sharedCostTable`.
#[must_use]
pub fn shared_cost_table(base: f64, slopes: [f64; 4]) -> [Cost; MAX_BATCH] {
    let mut c = [Cost { width: 0, ms: 0.0 }; MAX_BATCH];
    let at8 = base + slopes[0] * 7.0;
    let at16 = at8 + slopes[1] * 8.0;
    let at32 = at16 + slopes[2] * 16.0;
    for (i, x) in c.iter_mut().enumerate() {
        let w = i + 1;
        let wf = w as f64;
        let ms = if w <= 8 {
            base + slopes[0] * (wf - 1.0)
        } else if w <= 16 {
            at8 + slopes[1] * (wf - 8.0)
        } else if w <= 32 {
            at16 + slopes[2] * (wf - 16.0)
        } else {
            at32 + slopes[3] * (wf - 32.0)
        };
        *x = Cost {
            width: w as u32,
            ms,
        };
    }
    c
}

/// Upstream: `backend.zig:63  const hy4_shared_costs`.
#[must_use]
pub fn hy4_shared_costs() -> [Cost; MAX_BATCH] {
    shared_cost_table(38.0, [7.8, 4.4, 3.7, 2.7])
}

/// Upstream: `backend.zig:64  const hy4_shared_costs_w4`.
#[must_use]
pub fn hy4_shared_costs_w4() -> [Cost; MAX_BATCH] {
    shared_cost_table(26.0, [4.0, 2.6, 2.0, 1.6])
}

/// Upstream: `backend.zig:66  pub const Lane` (owned host bookkeeping; the
/// device `last_logits` slice and `rows` list stay Vecs here).
#[derive(Clone, Debug, PartialEq)]
pub struct Lane {
    pub slot: usize,
    pub len: u64,
    pub base: u64,
    pub fill: Option<usize>,
    pub first_tok: Option<u32>,
    pub rows: Vec<u32>,
    pub last_logits: Vec<f32>,
    pub held: [u32; MAX_DRAFTS],
    pub held_n: usize,
    pub marks: Vec<u32>,
    pub kept: u32,
    pub share_from: u32,
}

impl Lane {
    /// A fresh lane with the defaults of `backend.zig:66-79`.
    #[must_use]
    pub fn new(slot: usize) -> Lane {
        Lane {
            slot,
            len: 0,
            base: 0,
            fill: None,
            first_tok: None,
            rows: Vec::new(),
            last_logits: Vec::new(),
            held: [0; MAX_DRAFTS],
            held_n: 0,
            marks: Vec::new(),
            kept: 0,
            share_from: 0,
        }
    }
}

/// Upstream: `backend.zig:81  pub fn fits`.
#[must_use]
pub fn fits(physical: usize, prompt: usize, reply: usize) -> bool {
    prompt <= physical
        && reply <= physical - prompt
        && MAX_WINDOW <= physical - prompt - reply
}

/// Host slot count check (`Backend.free: [max_slots]bool`).
pub const FREE_SLOTS: usize = MAX_SLOTS;

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from `backend.zig:560` "cuda_backend declarations compile on
    /// host": only the host declarations exist in the port, so this pins the
    /// constants, cost curves, lane defaults and `fits` refusal boundary.
    #[test]
    fn cuda_backend_host_declarations_and_costs() {
        assert_eq!(PROMPT_ROWS_U32, 4096);
        assert_eq!(MAX_WINDOW_U32, 16);
        assert_eq!(MAX_BATCH_U32, 64);
        assert_eq!(ROUND_ROWS_U32, 128);
        assert_eq!(HANDLE_RING, 1024);
        assert_eq!(FREE_SLOTS, 32);
        assert_eq!(HY4_WINDOW_COSTS[0], Cost { width: 1, ms: 38.0 });
        assert_eq!(
            HY4_WINDOW_COSTS[15],
            Cost {
                width: 16,
                ms: 128.0
            }
        );
        assert_eq!(
            HY4_WINDOW_COSTS_W4[0],
            Cost {
                width: 1,
                ms: 25.9
            }
        );
        assert_eq!(
            HY4_WINDOW_COSTS_W4[15],
            Cost {
                width: 16,
                ms: 70.1
            }
        );
        let s = hy4_shared_costs();
        assert_eq!(s[0], Cost { width: 1, ms: 38.0 });
        assert!((s[7].ms - (38.0 + 7.8 * 7.0)).abs() < 1e-12);
        assert!((s[15].ms - (38.0 + 7.8 * 7.0 + 4.4 * 8.0)).abs() < 1e-12);
        assert!(
            (s[31].ms - (38.0 + 7.8 * 7.0 + 4.4 * 8.0 + 3.7 * 16.0)).abs() < 1e-12
        );
        assert!(
            (s[63].ms - (38.0 + 7.8 * 7.0 + 4.4 * 8.0 + 3.7 * 16.0 + 2.7 * 32.0)).abs()
                < 1e-12
        );
        let w4 = hy4_shared_costs_w4();
        assert_eq!(w4[0], Cost { width: 1, ms: 26.0 });
        assert!((w4[63].ms - (26.0 + 4.0 * 7.0 + 2.6 * 8.0 + 2.0 * 16.0 + 1.6 * 32.0)).abs() < 1e-12);

        assert!(fits(4608, 4096, 496));
        // leaves fewer than max_window rows for the window
        assert!(!fits(4608, 4096, 497));
        assert!(!fits(100, 101, 0));
        assert!(!fits(100, 90, 11));
        assert!(!fits(3, 0, 0));

        let lane = Lane::new(3);
        assert_eq!(lane.slot, 3);
        assert_eq!(lane.held, [0; 5]);
        assert!(lane.rows.is_empty() && lane.last_logits.is_empty());
        assert_eq!(lane.fill, None);
    }
}
