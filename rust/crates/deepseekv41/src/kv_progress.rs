//! Progress-line timing for the round planner: admission waits and long
//! prefills, first and then every `EVERY_S` seconds.
//!
//! Port of `zig/src/families/deepseek_v41/kv/progress.zig` (96 lines). The
//! Zig `AutoArrayHashMapUnmanaged` becomes an owned `Vec`-backed lookup map
//! with swap-remove semantics, so iteration/removal order matches.

use std::collections::HashMap;

/// Seconds between a request's repeated lines.
///
/// Upstream: `progress.zig:5  pub const every_s`.
pub const EVERY_S: f64 = 30.0;
/// Prompts with fewer tokens to prefill than this get no progress lines.
///
/// Upstream: `progress.zig:7  pub const long_tokens`.
pub const LONG_TOKENS: u64 = 16384;

/// Requests the planner keeps queued: since when, and when their wait was last logged.
///
/// Upstream: `progress.zig:10  pub const Waits`.
#[derive(Debug, Default)]
pub struct Waits {
    map: HashMap<usize, [f64; 2]>,
}

impl Waits {
    /// A fresh waits table.
    #[must_use]
    pub fn new() -> Waits {
        Waits::default()
    }

    /// `key` waits at `now`: the seconds it has waited when a line is due (its
    /// first wait, then every [`EVERY_S`]).
    ///
    /// Upstream: `progress.zig:17  Waits.waiting`.
    pub fn waiting(&mut self, key: usize, now: f64) -> Option<f64> {
        match self.map.get_mut(&key) {
            None => {
                self.map.insert(key, [now, now]);
                Some(0.0)
            }
            Some(v) => {
                if now - v[1] < EVERY_S {
                    None
                } else {
                    v[1] = now;
                    Some(now - v[0])
                }
            }
        }
    }

    /// `key` was admitted or left: the seconds it waited, if it waited at all.
    ///
    /// Upstream: `progress.zig:29  Waits.done`.
    pub fn done(&mut self, key: usize, now: f64) -> Option<f64> {
        self.map.remove(&key).map(|kv| now - kv[0])
    }
}

/// A long prompt's prefill: its length, where it started, and its last logged point.
///
/// Upstream: `progress.zig:36  const Run`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    n: u64,
    from: u64,
    start: f64,
    at: f64,
    done: u64,
}

/// One prefill progress line.
///
/// Upstream: `progress.zig:39  pub const Line`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub done: u64,
    pub n: u64,
    pub seconds: f64,
    pub rate: f64,
}

/// Long-prompt prefills in flight.
///
/// Upstream: `progress.zig:41  pub const Prefills`.
#[derive(Debug, Default)]
pub struct Prefills {
    map: HashMap<usize, Run>,
}

impl Prefills {
    /// A fresh prefill table.
    #[must_use]
    pub fn new() -> Prefills {
        Prefills::default()
    }

    /// `key`'s prompt holds `done` of `n` tokens at `now`: a line when one is
    /// due (tokens a second since the last).
    ///
    /// Upstream: `progress.zig:48  Prefills.at`.
    pub fn at(&mut self, key: usize, n: u64, done: u64, now: f64) -> Option<Line> {
        let r = match self.map.get_mut(&key) {
            // a damaged saved entry restarts its prompt from 0: a new run
            Some(r) if done >= r.done => r,
            _ => {
                let run = Run {
                    n,
                    from: done,
                    start: now,
                    at: now,
                    done,
                };
                self.map.insert(key, run);
                self.map.get_mut(&key).expect("inserted")
            }
        };
        if r.n.saturating_sub(r.from) < LONG_TOKENS || now - r.at < EVERY_S {
            return None;
        }
        let line = Line {
            done,
            n,
            seconds: now - r.start,
            rate: (done - r.done) as f64 / (now - r.at),
        };
        r.at = now;
        r.done = done;
        Some(line)
    }

    /// `key`'s prompt is in (or it left): the whole prefill's line for a long
    /// prompt.
    ///
    /// Upstream: `progress.zig:70  Prefills.end`.
    pub fn end(&mut self, key: usize, done: u64, now: f64) -> Option<Line> {
        let r = self.map.remove(&key)?;
        if r.n.saturating_sub(r.from) < LONG_TOKENS || now <= r.start {
            return None;
        }
        Some(Line {
            done,
            n: r.n,
            seconds: now - r.start,
            rate: done.saturating_sub(r.from) as f64 / (now - r.start),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `progress.zig:86`: a wait's lines come first and then every 30
    /// s; a long prefill's lines carry its rate.
    #[test]
    fn progress_waits_and_long_prefill_rates() {
        let mut w = Waits::new();
        assert_eq!(w.waiting(7, 100.0), Some(0.0));
        assert_eq!(w.waiting(7, 110.0), None);
        assert_eq!(w.waiting(7, 130.0), Some(30.0));
        assert_eq!(w.done(7, 145.0), Some(45.0));
        assert_eq!(w.done(7, 146.0), None); // logged once

        let mut p = Prefills::new();
        // a 183K prompt from 0: a line every 30 s with the rows since the last
        assert_eq!(p.at(1, 183_154, 0, 0.0), None);
        assert_eq!(p.at(1, 183_154, 8192, 10.0), None);
        let l = p.at(1, 183_154, 73_728, 30.0).expect("line");
        assert_eq!(l.done, 73_728);
        assert!((l.rate - 2457.6).abs() < 0.01);
        let end = p.end(1, 183_153, 75.0).expect("end line");
        assert!((end.rate - 2442.04).abs() < 0.01);

        // a short prompt (or a resumed one with little left) gets none
        assert_eq!(p.at(2, 9000, 0, 0.0), None);
        assert_eq!(p.at(2, 9000, 8999, 40.0), None);
        assert_eq!(p.end(2, 8999, 41.0), None);

        // a restart from 0 (a damaged entry) is a new run, not a negative rate
        assert_eq!(p.at(3, 100_000, 40_000, 0.0), None);
        assert_eq!(p.at(3, 100_000, 0, 31.0), None);
        assert_eq!(p.at(3, 100_000, 61_440, 61.0).expect("line").done, 61_440);
    }
}
