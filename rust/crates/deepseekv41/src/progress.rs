//! When the round planner's log lines are due: admission waits and long
//! prefills, first and then every [`EVERY_S`].
//!
//! Port of `zig/src/families/deepseek_v41/kv/progress.zig` (96 lines).

use std::collections::HashMap;

/// Seconds between a request's repeated lines.
pub const EVERY_S: f64 = 30.0;
/// Prompts with fewer tokens to prefill than this get no progress lines.
pub const LONG_TOKENS: u64 = 16384;

/// Requests the planner keeps queued: since when, and when their wait was last
/// logged.
///
/// Upstream: `progress.zig:10  pub const Waits`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Waits {
    pub map: HashMap<usize, [f64; 2]>,
}

impl Waits {
    /// `key` waits at `now`: the seconds it has waited when a line is due (its
    /// first wait, then every [`EVERY_S`]).
    ///
    /// Upstream: `progress.zig:18  pub fn waiting`.
    pub fn waiting(&mut self, key: usize, now: f64) -> Option<f64> {
        match self.map.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert([now, now]);
                Some(0.0)
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let v = o.get_mut();
                if now - v[1] < EVERY_S {
                    return None;
                }
                v[1] = now;
                Some(now - v[0])
            }
        }
    }

    /// `key` was admitted or left: the seconds it waited, if it waited at all.
    ///
    /// Upstream: `progress.zig:30  pub fn done`.
    pub fn done(&mut self, key: usize, now: f64) -> Option<f64> {
        self.map.remove(&key).map(|v| now - v[0])
    }
}

/// A long prompt's prefill: its length, where it started, and its last logged
/// point.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    n: u64,
    from: u64,
    start: f64,
    at: f64,
    done: u64,
}

/// One progress line.
///
/// Upstream: `progress.zig:39  pub const Line`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub done: u64,
    pub n: u64,
    pub seconds: f64,
    pub rate: f64,
}

/// The long prompts being prefilled.
///
/// Upstream: `progress.zig:41  pub const Prefills`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prefills {
    map: HashMap<usize, Run>,
}

impl Prefills {
    /// `key`'s prompt holds `done` of `n` tokens at `now`: a line when one is
    /// due (tokens a second since the last).
    ///
    /// Upstream: `progress.zig:49  pub fn at`.
    pub fn at(&mut self, key: usize, n: u64, done: u64, now: f64) -> Option<Line> {
        let r = self.map.entry(key).or_insert(Run {
            n,
            from: done,
            start: now,
            at: now,
            done,
        });
        // a damaged saved entry restarts its prompt from 0: a new run
        if done < r.done {
            *r = Run {
                n,
                from: done,
                start: now,
                at: now,
                done,
            };
        }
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
    /// Upstream: `progress.zig:62  pub fn end`.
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

    /// Mirrors progress.zig:70: a wait's lines come first and then every 30 s;
    /// a long prefill's lines carry its rate.
    #[test]
    fn waits_and_prefills_report_their_lines() {
        let mut w = Waits::default();
        assert_eq!(w.waiting(7, 100.0), Some(0.0));
        assert_eq!(w.waiting(7, 110.0), None);
        assert_eq!(w.waiting(7, 130.0), Some(30.0));
        assert_eq!(w.done(7, 145.0), Some(45.0));
        assert_eq!(w.done(7, 146.0), None); // logged once

        let mut p = Prefills::default();
        // a 183K prompt from 0: a line every 30 s with the rows since the last
        assert_eq!(p.at(1, 183154, 0, 0.0), None);
        assert_eq!(p.at(1, 183154, 8192, 10.0), None);
        let l = p.at(1, 183154, 73728, 30.0).expect("a line");
        assert_eq!(l.done, 73728);
        assert!((l.rate - 2457.6).abs() < 0.01);
        assert!((p.end(1, 183153, 75.0).expect("the whole line").rate - 2442.04).abs() < 0.01);
        // a short prompt (or a resumed one with little left) gets none
        assert_eq!(p.at(2, 9000, 0, 0.0), None);
        assert_eq!(p.at(2, 9000, 8999, 40.0), None);
        assert_eq!(p.end(2, 8999, 41.0), None);
        // a restart from 0 (a damaged entry) is a new run, not a negative rate
        let _ = p.at(3, 100000, 40000, 0.0);
        assert_eq!(p.at(3, 100000, 0, 31.0), None);
        assert_eq!(p.at(3, 100000, 61440, 61.0).expect("a line").done, 61440);
    }
}
