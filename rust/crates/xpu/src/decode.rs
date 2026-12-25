//! Serial greedy decode over any family's engine on the Intel GPU: prompt row
//! by row, then a token a step or forced.
//!
//! Port of `zig/src/xpu/decode.zig` (119 lines), including its top5 test.
//! `generate` is a hardware engine walk (needs `Runner`/`Dev`); the pure
//! options, result shapes, clock helper and `top5` selection are ported.

/// Upstream: `decode.zig:6  pub const Options`.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub stop_eos: bool,
    /// Teacher forcing: feed these tokens after the prompt instead of the
    /// model's own; the end token never stops.
    pub force: Option<Vec<u32>>,
    /// Keep each step's five largest logits.
    pub top5: bool,
    /// Engines with `prefillWindows` run the prompt head in windows of this
    /// many rows (`--prefill`).
    pub prefill_rows: u32,
}

impl Options {
    /// Upstream's defaults: stop_eos true, no forcing, no top5, no windows.
    pub fn new() -> Options {
        Options {
            stop_eos: true,
            force: None,
            top5: false,
            prefill_rows: 0,
        }
    }
}

/// Upstream: `decode.zig:16  pub const Top`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Top {
    pub id: u32,
    pub v: f32,
}

/// Upstream: `decode.zig:18  pub const Result`.
#[derive(Clone, Debug, Default)]
pub struct Result {
    pub tokens: Vec<u32>,
    /// Per produced token, when asked for.
    pub top5: Vec<[Top; 5]>,
    /// Forced runs with top5: per step the log-probability of the forced
    /// token and of our top-1 (log-softmax, fp32).
    pub lpf: Vec<[f64; 2]>,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub rounds: usize,
    /// A stop was asked for (SIGINT, SIGTERM or the stop file): the tokens so
    /// far, every launch finished.
    pub interrupted: bool,
}

/// Elapsed seconds since an awake-clock timestamp.
///
/// Upstream: `decode.zig:31  pub fn seconds`.
pub fn seconds(since: std::time::Instant) -> f64 {
    since.elapsed().as_secs_f64()
}

/// The five largest logits, best first; the lowest index wins a tie.
///
/// Upstream: `decode.zig:37  pub fn top5`.
pub fn top5(logits: &[f32]) -> [Top; 5] {
    let mut best = [Top {
        id: 0,
        v: f32::NEG_INFINITY,
    }; 5];
    for (i, &v) in logits.iter().enumerate() {
        if v <= best[4].v {
            continue;
        }
        let mut j: usize = 4;
        while j > 0 && v > best[j - 1].v {
            best[j] = best[j - 1];
            j -= 1;
        }
        best[j] = Top { id: i as u32, v };
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors decode.zig:111: top5 keeps the lowest index among equal logits.
    #[test]
    fn top5_keeps_the_lowest_index_among_equal_logits() {
        let l = [1.0f32, 3.0, 3.0, 2.0, 3.0, 0.0, 2.5];
        let t = top5(&l);
        assert_eq!(t[0].id, 1);
        assert_eq!(t[1].id, 2);
        assert_eq!(t[2].id, 4);
        assert_eq!(t[3].id, 6);
        assert_eq!(t[4].id, 3);
    }
}
