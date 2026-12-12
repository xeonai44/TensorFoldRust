//! MiniMax-M3 Metal's timed rounds: a window of 1-8 rows, and shared rounds of
//! 12-32 rows as several streams' windows.
//!
//! Port of `zig/src/families/minimax_m3/round_costs.zig` (63 lines).

use tensorfold_lanes::allocate::Cost;
use tensorfold_lanes::config::Model;

/// Shared rounds' total rows that measure() times beside the 1-8 row windows
/// (32 is a round's most rows).
pub const SHARED_WIDTHS: [u32; 4] = [12, 16, 24, 32];

/// A shared round of `total` rows as streams' windows of `window` rows, the
/// last the remainder; `out` holds them.
///
/// Upstream: `round_costs.zig:10  pub fn windows`.
pub fn windows(total: usize, window: usize, out: &mut [usize]) -> &[usize] {
    let mut n: usize = 0;
    let mut left = total;
    while left > 0 {
        out[n] = left.min(window);
        left -= out[n];
        n += 1;
    }
    &out[..n]
}

/// Timed shared segments use the real verification-window limit, capped by the
/// throwaway cache's context.
///
/// Upstream: `round_costs.zig:21  pub fn measurementWindows`.
pub fn measurement_windows(
    total: usize,
    window_rows: usize,
    capacity: usize,
    out: &mut [usize],
) -> &[usize] {
    windows(total, window_rows.min(capacity), out)
}

/// The lane facts: `window` prices one stream's window by rows, `shared` a
/// shared round by its total rows.
///
/// Upstream: `round_costs.zig:26  pub fn facts`.
pub fn facts<'a>(
    window_rows: u32,
    batch_rows: u32,
    streams: u32,
    drafts: bool,
    window: &'a [Cost],
    shared: &'a [Cost],
) -> Model<'a> {
    // rows are independent in every decode kernel, so any width, alone or
    // beside other streams, gives one-row bits
    Model {
        exact_width: window_rows,
        gpu_tokens: !drafts,
        hidden_rows: true,
        batch_rows,
        mtp: false,
        speculate: false,
        speculate_early: false,
        drafts: 1,
        max_streams: streams,
        streams_exact: true,
        window_costs: window,
        shared_costs: shared,
        ..Model::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::config::Config;

    /// Mirrors round_costs.zig:31: timed segments match real 16-row windows,
    /// capped by measurement capacity.
    #[test]
    fn timed_segments_match_real_windows_capped_by_capacity() {
        let mut buf = [0usize; 4];
        assert_eq!(measurement_windows(12, 16, 256, &mut buf), [12]);
        assert_eq!(measurement_windows(16, 16, 256, &mut buf), [16]);
        assert_eq!(measurement_windows(24, 16, 256, &mut buf), [16, 8]);
        assert_eq!(measurement_windows(32, 16, 256, &mut buf), [16, 16]);
        for w in SHARED_WIDTHS {
            assert!(measurement_windows(w as usize, 16, 256, &mut buf).len() <= buf.len());
        }
        assert_eq!(measurement_windows(12, 16, 8, &mut buf), [8, 4]);
        assert_eq!(measurement_windows(16, 16, 8, &mut buf), [8, 8]);
        assert_eq!(measurement_windows(24, 16, 8, &mut buf), [8, 8, 8]);
        assert_eq!(measurement_windows(32, 16, 8, &mut buf), [8, 8, 8, 8]);
        for w in SHARED_WIDTHS {
            assert!(measurement_windows(w as usize, 16, 8, &mut buf).len() <= buf.len());
        }
    }

    /// Mirrors round_costs.zig:45: 16 and 32 rows are priced from the timed
    /// rounds, not at 2x and 4x the 8-row window.
    #[test]
    fn timed_rounds_price_wide_rows() {
        let mut window = [Cost { width: 0, ms: 0.0 }; 8];
        for (i, c) in window.iter_mut().enumerate() {
            let r = i + 1;
            *c = Cost {
                width: r as u32,
                ms: 10.0 + 0.5 * r as f64,
            }; // 8 rows: 14 ms
        }
        // what wide rounds cost on the device, about 1.2-1.4x and 1.5-2x the
        // 8-row window
        let shared = [
            Cost {
                width: 12,
                ms: 15.5,
            },
            Cost {
                width: 16,
                ms: 17.5,
            },
            Cost {
                width: 24,
                ms: 21.0,
            },
            Cost {
                width: 32,
                ms: 24.5,
            },
        ];
        let timed = Config::new(&facts(16, 32, 4, false, &window, &shared), 16, 15)
            .expect("the timed facts");
        assert_eq!(timed.shared_costs.get(8), Some(14.0));
        assert_eq!(timed.shared_costs.get(16), Some(17.5));
        assert_eq!(timed.shared_costs.get(32), Some(24.5));
        assert_eq!(timed.shared_costs.get(20), Some(19.25)); // between 16 and 24
        assert_eq!(timed.shared_costs.get(10), Some(14.75)); // between 8 and 12
        // main's facts timed windows alone: past 8 rows, the 8-row window's ms
        // a row, so 16 rows at 2x and 32 at 4x
        let guessed =
            Config::new(&facts(16, 32, 4, false, &window, &[]), 16, 15).expect("the guessed facts");
        assert_eq!(guessed.shared_costs.get(16), Some(28.0));
        assert_eq!(guessed.shared_costs.get(32), Some(56.0));
    }
}
