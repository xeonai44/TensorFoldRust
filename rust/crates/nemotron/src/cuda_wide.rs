//! `TF_NEMOTRON_WIDE_ROUNDS`: shared rounds of up to 16 streams and 32 rows
//! where each row keeps its 16-row bits.
//!
//! Port of `zig/src/families/nemotron/cuda_wide.zig` (166 lines) and its
//! host tests, plus the host row helpers `window_rows`/`shared_rows` from
//! `cuda_state.zig` that the policy reads. The engine call sites and source
//! text checks stay runtime/device integration gaps.

use crate::config::Config;

/// Streams a shared round holds: today's 8, or 16 with the switch
/// (`cuda_wide.zig:5  pub const narrow_streams`).
pub const NARROW_STREAMS: usize = 8;
/// (`cuda_wide.zig:6  pub const wide_streams`).
pub const WIDE_STREAMS: usize = 16;
/// A verify window's rows at most (`cuda_state.zig:15  pub const max_rows`).
pub const MAX_ROWS: usize = 32;
/// The affine-4 row tile (`affine4_kernels.zig:29  Affine4Kernels.max_rows`).
pub const AFFINE4_MAX_ROWS: usize = 16;

/// The flag rule's parse: only exact `"1"` turns the switch on; `"0"` and
/// everything else stay off (`platform/environment.zig:371` `.flag`).
#[must_use]
pub fn switch_from(value: Option<&str>) -> bool {
    matches!(value, Some("1"))
}

/// The switch; default off (`cuda_wide.zig:10  pub fn on`).
#[must_use]
pub fn on() -> bool {
    switch_from(std::env::var("TF_NEMOTRON_WIDE_ROUNDS").ok().as_deref())
}

/// Upstream: `cuda_state.zig:33  pub fn windowRows`.
#[must_use]
pub fn window_rows(c: &Config) -> usize {
    if c.latent > 0 && !c.bolt {
        MAX_ROWS
    } else {
        AFFINE4_MAX_ROWS
    }
}

/// Upstream: `cuda_state.zig:38  pub fn sharedRows`.
#[must_use]
pub fn shared_rows(c: &Config) -> usize {
    if c.wide_rounds {
        MAX_ROWS
    } else {
        window_rows(c)
    }
}

/// Where a 17-32-row round keeps each row's bits: GB10, one rank,
/// non-latent, not Bolt, no e4m3/bf16 experts, no slide
/// (`cuda_wide.zig:15  pub fn allowed`).
#[must_use]
pub fn allowed(c: &Config, gb10: bool, slide: bool) -> bool {
    refusal(c, gb10, slide).is_none()
}

/// Why the switch leaves rounds at 8 streams here (null: it applies), for
/// the line the engine logs when it is set (`cuda_wide.zig:20  pub fn refusal`).
#[must_use]
pub fn refusal(c: &Config, gb10: bool, slide: bool) -> Option<&'static str> {
    if !gb10 {
        return Some("only GB10's affine-4 has the 32-row verify");
    }
    if c.latent > 0 {
        return Some("a latent checkpoint keeps its own 32-row window");
    }
    if c.bolt || c.ck || c.salm {
        return Some("Bolt, e4m3 checkpoint rows and bf16 experts are not proved at 17-32 rows");
    }
    if c.world != 1 {
        return Some("it runs on one rank only");
    }
    if slide {
        return Some("Sliding Weights route lessons to 8 streams a pass");
    }
    None
}

/// Lessons attached after init (saved ones, which load without `--slide`):
/// rounds back to 8 streams, and why; else null
/// (`cuda_wide.zig:30  pub fn withLessons`).
pub fn with_lessons(c: &mut Config) -> Option<&'static str> {
    if !c.wide_rounds {
        return None;
    }
    c.wide_rounds = false; // every buffer was sized for 16 streams: 8 use less of each
    Some("saved lessons route to 8 streams a pass")
}

/// Whether a shared window of `rows` rows fits (its streams' Mamba rows stay
/// at `window_rows` each, the scan's stride) (`cuda_wide.zig:37  pub fn windowFits`).
#[must_use]
pub fn window_fits(c: &Config, rows: usize) -> bool {
    rows <= shared_rows(c)
}

/// The shared check's rows for stream `k`: uneven splits, within the round's
/// room and the stream's own window (`cuda_wide.zig:42  pub fn checkRows`).
#[must_use]
pub fn check_rows(
    round: usize,
    k: usize,
    room: usize,
    waiting: usize,
    window: usize,
    left: usize,
) -> usize {
    let cap = (room - waiting).min(window);
    (1 + (round * 7 + k * 5 + round / 3) % cap).min(left)
}

/// Whether `Head.chains` batches one more stream of `more` rows: the
/// switch's streams (main's 8 off) and shared rows
/// (`cuda_wide.zig:48  pub fn batches`).
#[must_use]
pub fn batches(c: &Config, batched: usize, rows: usize, more: usize) -> bool {
    batched < streams(c) && rows + more <= shared_rows(c)
}

/// A shared round's streams at most (`cuda_wide.zig:53  pub fn streams`).
#[must_use]
pub fn streams(c: &Config) -> usize {
    if c.wide_rounds {
        WIDE_STREAMS
    } else {
        NARROW_STREAMS
    }
}

/// The shared expert's 16-row items at `rows` (1-32), halves at members 0
/// and `half`; then (items, experts) (`cuda_wide.zig:58  pub fn sharedItems`).
#[must_use]
pub fn shared_items(experts: u32, half: u32, rows: usize) -> [u32; 14] {
    let mut w = [0u32; 14];
    let lo = rows.min(16) as u32;
    let hi = (rows - lo as usize) as u32;
    if hi == 0 {
        w[0..6].copy_from_slice(&[experts, 0, lo, experts + 1, half, lo]);
        w[12..14].copy_from_slice(&[2, 2]);
    } else {
        w[0..12].copy_from_slice(&[
            experts,
            0,
            16,
            experts,
            16,
            hi,
            experts + 1,
            half,
            16,
            experts + 1,
            half + 16,
            hi,
        ]);
        w[12..14].copy_from_slice(&[4, 2]);
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Config {
        let mut c = Config::new_for_tests();
        c.hidden = 8;
        c.vocab = 16;
        c.layers = 2;
        c.mamba_heads = 2;
        c.mamba_head_dim = 4;
        c.groups = 1;
        c.state = 4;
        c.conv_kernel = 4;
        c.heads = 2;
        c.kv_heads = 1;
        c.head_dim = 4;
        c.experts = 4;
        c.top_k = 2;
        c.expert_width = 4;
        c.shared_width = 8;
        c.routed_scaling = 1.0;
        c.eps = 1e-5;
        c
    }

    /// Mirrors `cuda_wide.zig:72` test "wide rounds: shared plan items keep
    /// 16-row tiles, today's two items at 16 rows or fewer".
    #[test]
    fn shared_items_keep_16_row_tiles() {
        for rows in 1..17usize {
            let w = shared_items(40, 32, rows);
            let n = rows as u32;
            assert_eq!(&[40, 0, n, 41, 32, n], &w[0..6]);
            assert_eq!(&[2, 2], &w[12..14]);
        }
        for rows in 17..33usize {
            let w = shared_items(40, 32, rows);
            let hi = (rows - 16) as u32;
            assert_eq!(
                &[40, 0, 16, 40, 16, hi, 41, 32, 16, 41, 48, hi, 4, 2],
                &w
            );
        }
    }

    /// Mirrors `cuda_wide.zig:88` test "wide rounds: 16 streams only with the
    /// switch, and only where each row's kernels are proved".
    #[test]
    fn streams_and_allowed_follow_switch_and_proofs() {
        let mut c = small();
        assert_eq!(8, streams(&c));
        c.wide_rounds = true;
        assert_eq!(16, streams(&c));
        let base = small();
        assert!(allowed(&base, true, false));
        assert!(!allowed(&base, false, false)); // off GB10 affine-4 has no 32-row verify
        for field in ["bolt", "ck", "salm"] {
            let mut x = small();
            match field {
                "bolt" => x.bolt = true,
                "ck" => x.ck = true,
                _ => x.salm = true,
            }
            assert!(!allowed(&x, true, false));
        }
        let mut lat = small();
        lat.latent = 1024;
        assert!(!allowed(&lat, true, false)); // Super keeps its own 32-row window
        let mut tp = small();
        tp.world = 2;
        assert!(!allowed(&tp, true, false));
        assert!(!allowed(&base, true, true)); // lessons reach 8 streams' rows a pass (REV60 2)
    }

    /// Mirrors `cuda_wide.zig:110` test "wide rounds: the shared-widths
    /// check's rounds reach 17 to 32 rows with the switch, a stream's within
    /// 16 (REV60 5)".
    #[test]
    fn shared_check_rounds_reach_wide_rows() {
        for switched in [false, true] {
            let mut c = small();
            c.wide_rounds = switched;
            let room = shared_rows(&c);
            let window = window_rows(&c);
            for n in 2..streams(&c) + 1 {
                let mut widest = 0usize;
                for round in 0..64usize {
                    let mut left = room;
                    let mut total = 0usize;
                    for k in 0..n {
                        let rows = check_rows(round, k, left, n - 1 - k, window, 1000);
                        assert!(rows >= 1 && rows <= window);
                        if !switched {
                            // as before
                            assert_eq!(
                                1 + (round * 7 + k * 5 + round / 3) % (left - (n - 1 - k)),
                                rows
                            );
                        }
                        left -= rows;
                        total += rows;
                    }
                    assert!(total <= room);
                    widest = widest.max(total);
                }
                if switched {
                    assert!(widest > window); // the check now sends the rounds the switch allows
                }
            }
        }
    }

    /// Mirrors `cuda_wide.zig:136` test "wide rounds: the switch set where it
    /// cannot apply says why, so it is never silently ignored (REV60 7)".
    /// The upstream source-text check for the engine call site is omitted
    /// (the CUDA engine loop is not ported).
    #[test]
    fn refusal_reasons_are_named() {
        let base = small();
        assert!(refusal(&base, true, false).is_none());
        assert!(refusal(&base, false, false).is_some());
        assert!(refusal(&base, true, true).is_some());
        for field in ["bolt", "ck", "salm"] {
            let mut x = small();
            match field {
                "bolt" => x.bolt = true,
                "ck" => x.ck = true,
                _ => x.salm = true,
            }
            assert!(refusal(&x, true, false).is_some());
        }
    }

    /// Mirrors `cuda_wide.zig:148` test "wide rounds: saved lessons loaded
    /// after init put rounds back at 8 streams and say why (REV74 1)". The
    /// upstream source-text check for the slide call site is omitted.
    #[test]
    fn saved_lessons_reset_to_narrow_streams() {
        let mut c = small();
        assert!(with_lessons(&mut c).is_none()); // the switch off: nothing to undo
        c.wide_rounds = true;
        assert!(with_lessons(&mut c).is_some());
        assert!(!c.wide_rounds);
        assert_eq!(8, streams(&c));
    }

    /// Mirrors `cuda_wide.zig:158` test "wide rounds: a draft call batches the
    /// switch's streams, main's 8 with it off (REV83 1)". The upstream
    /// source-text check for the lanes call site is omitted.
    #[test]
    fn draft_batches_follow_stream_switch() {
        let mut c = small();
        assert!(batches(&c, 7, 0, 1));
        assert!(!batches(&c, 8, 0, 1)); // the ninth drafts alone, as on main
        assert!(!batches(&c, 0, 16, 1)); // and past the shared rows
        c.wide_rounds = true;
        assert!(batches(&c, 15, 0, 1) && !batches(&c, 16, 0, 1));
    }

    /// Port-added: `shared_rows`/`window_rows` split latent windows from
    /// affine-4 windows and follow the switch.
    #[test]
    fn row_limits_follow_latent_and_switch() {
        let mut c = small();
        assert_eq!(16, window_rows(&c));
        assert_eq!(16, shared_rows(&c));
        c.wide_rounds = true;
        assert_eq!(16, window_rows(&c));
        assert_eq!(32, shared_rows(&c));
        let mut lat = small();
        lat.latent = 1024;
        assert_eq!(32, window_rows(&lat));
        assert_eq!(32, shared_rows(&lat));
        lat.bolt = true;
        assert_eq!(16, window_rows(&lat));
        assert!(window_fits(&c, 32));
        assert!(!window_fits(&c, 33));
        // the switch follows the .flag rule: only exact "1" is on
        assert!(switch_from(Some("1")));
        for v in [None, Some("0"), Some("true"), Some("yes"), Some("on"), Some(" 1")] {
            assert!(!switch_from(v), "{v:?}");
        }
    }
}
