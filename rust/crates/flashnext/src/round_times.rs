//! `FZ_ROUND_TIMES=1`: a shared round's host, GPU and idle milliseconds,
//! averaged and logged every 128 rounds.
//!
//! Port of `zig/src/families/flashnext/round_times.zig` (82 lines): the
//! `RoundTimes` phase state machine, the eleven slot sums, the 128-verify
//! log line and the `FZ_ROUND_TIMES` switch.
//!
//! Labelled adaptations: upstream reads `mtl.clock.seconds()` and the
//! Metal `CommandBuffer`'s `gpuStart`/`gpuEnd` directly; the host port takes
//! the host clock and GPU span as arguments so the phase arithmetic is
//! testable without Metal, and `end` returns the log line when a block of 128
//! verify rounds closes (upstream prints it with `std.log.info`). The
//! environment read uses core `environment_read::raw_text` with the first
//! byte checked for `'1'`, as upstream's `std.c.getenv`.

use tensorfold_core::environment_read;

/// Upstream: `round_times.zig:5  const EVERY`.
pub const EVERY: u64 = 128;

/// Upstream: `round_times.zig:6  const names`.
pub const NAMES: [&str; 11] = [
    "settle",
    "verify encode",
    "verify wait",
    "verify gpu",
    "host to draft",
    "draft encode",
    "draft wait",
    "draft gpu",
    "host to verify",
    "gpu idle verify-draft",
    "gpu idle draft-verify",
];

/// Upstream: `round_times.zig:8  pub const RoundTimes`.
#[derive(Clone, Debug, PartialEq)]
pub struct RoundTimes {
    pub on: bool,
    pub n: u64,
    pub rows: u64,
    pub streams: u64,
    pub t0: f64,
    pub ts: f64,
    pub tc: f64,
    pub verify_end: f64,
    pub draft_end: f64,
    pub gpu_verify_end: f64,
    pub gpu_draft_end: f64,
    pub sum: [f64; 11],
}

impl Default for RoundTimes {
    fn default() -> RoundTimes {
        RoundTimes {
            on: false,
            n: 0,
            rows: 0,
            streams: 0,
            t0: 0.0,
            ts: 0.0,
            tc: 0.0,
            verify_end: 0.0,
            draft_end: 0.0,
            gpu_verify_end: 0.0,
            gpu_draft_end: 0.0,
            sum: [0.0; 11],
        }
    }
}

impl RoundTimes {
    /// `on` when `FZ_ROUND_TIMES`'s first byte is `'1'` (upstream
    /// `round_times.zig:22  init`).
    #[must_use]
    pub fn init() -> RoundTimes {
        RoundTimes::from_raw(environment_read::raw_text("FZ_ROUND_TIMES").as_deref())
    }

    fn from_raw(raw: Option<&str>) -> RoundTimes {
        RoundTimes {
            on: raw
                .and_then(|v| v.as_bytes().first())
                .is_some_and(|b| *b == b'1'),
            ..Default::default()
        }
    }

    /// Upstream: `round_times.zig:26  begin`.
    pub fn begin(&mut self, drafting: bool, now: f64) {
        if !self.on {
            return;
        }
        self.t0 = now;
        self.ts = now;
        if drafting {
            if self.verify_end > 0.0 {
                self.sum[4] += self.t0 - self.verify_end;
            }
        } else if self.draft_end > 0.0 {
            self.sum[8] += self.t0 - self.draft_end;
        }
    }

    /// Upstream: `round_times.zig:35  settled`.
    pub fn settled(&mut self, now: f64) {
        if self.on {
            self.ts = now;
        }
    }

    /// Upstream: `round_times.zig:39  commit`.
    pub fn commit(&mut self, now: f64) {
        if self.on {
            self.tc = now;
        }
    }

    /// Upstream: `round_times.zig:43  end`, with the command buffer's GPU
    /// span (`gpu_start`, `gpu_end`) and the host clock passed in. Returns
    /// the log line when a 128-verify-round block closes.
    pub fn end(
        &mut self,
        drafting: bool,
        rows: usize,
        streams: usize,
        now: f64,
        gpu_start: f64,
        gpu_end: f64,
    ) -> Option<String> {
        if !self.on {
            return None;
        }
        let t = now;
        let g0 = gpu_start;
        let g1 = gpu_end;
        if drafting {
            self.sum[5] += self.tc - self.t0;
            self.sum[6] += t - self.tc;
            self.sum[7] += g1 - g0;
            if self.gpu_verify_end > 0.0 {
                self.sum[9] += g0 - self.gpu_verify_end;
            }
            self.draft_end = t;
            self.gpu_draft_end = g1;
            return None;
        }
        self.sum[0] += self.ts - self.t0;
        self.sum[1] += self.tc - self.ts;
        self.sum[2] += t - self.tc;
        self.sum[3] += g1 - g0;
        if self.gpu_draft_end > 0.0 {
            self.sum[10] += g0 - self.gpu_draft_end;
        }
        self.verify_end = t;
        self.gpu_verify_end = g1;
        self.n += 1;
        self.rows += rows as u64;
        self.streams += streams as u64;
        if self.n % EVERY == 0 {
            Some(self.log())
        } else {
            None
        }
    }

    /// Build the log line and clear the block's sums, rows and streams
    /// (upstream `round_times.zig:70  fn log`; `n` stays the running count).
    fn log(&mut self) -> String {
        let mut text = String::new();
        for (name, s) in NAMES.iter().zip(self.sum.iter()) {
            text.push_str(&format!(" {name} {:.2}", s * 1e3 / EVERY as f64));
        }
        let line = format!(
            "flashnext rounds: streams {:.1} rows {:.1} ms:{text}",
            self.streams as f64 / EVERY as f64,
            self.rows as f64 / EVERY as f64
        );
        self.sum = [0.0; 11];
        self.rows = 0;
        self.streams = 0;
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }

    /// Port-added: the environment switch reads only the first byte.
    #[test]
    fn the_environment_switch_is_the_first_byte_one() {
        assert!(RoundTimes::from_raw(Some("1")).on);
        assert!(RoundTimes::from_raw(Some("1abc")).on);
        assert!(!RoundTimes::from_raw(Some("0")).on);
        assert!(!RoundTimes::from_raw(Some("true")).on);
        assert!(!RoundTimes::from_raw(Some("")).on);
        assert!(!RoundTimes::from_raw(None).on);
    }

    /// Port-added: off is a no-op and never logs.
    #[test]
    fn off_is_a_no_op_and_never_logs() {
        let mut r = RoundTimes::default();
        r.begin(false, 1.0);
        r.settled(2.0);
        r.commit(3.0);
        assert_eq!(r.end(false, 4, 2, 5.0, 1.0, 2.0), None);
        assert_eq!(r, RoundTimes::default());
    }

    /// Port-added: the eleven phase slots, idle gaps and round totals.
    #[test]
    fn verify_and_draft_phases_accumulate_with_their_idle_gaps() {
        let mut r = RoundTimes {
            on: true,
            ..Default::default()
        };
        // verify 1: settle [10, 10.25], encode [10.25, 10.5], wait [10.5, 11],
        // GPU [10.2, 10.8]
        r.begin(false, 10.0);
        r.settled(10.25);
        r.commit(10.5);
        assert_eq!(r.end(false, 8, 4, 11.0, 10.2, 10.8), None);
        close(r.sum[0], 0.25);
        close(r.sum[1], 0.25);
        close(r.sum[2], 0.5);
        close(r.sum[3], 0.6);
        close(r.sum[10], 0.0);
        assert_eq!((r.n, r.rows, r.streams), (1, 8, 4));
        assert_eq!((r.verify_end, r.gpu_verify_end), (11.0, 10.8));
        // draft 1: host to draft 0.5, encode 0.25, wait 0.25, GPU 0.4,
        // idle verify-draft 11.3 - 10.8 = 0.5
        r.begin(true, 11.5);
        r.commit(11.75);
        assert_eq!(r.end(true, 0, 0, 12.0, 11.3, 11.7), None);
        close(r.sum[4], 0.5);
        close(r.sum[5], 0.25);
        close(r.sum[6], 0.25);
        close(r.sum[7], 0.4);
        close(r.sum[9], 0.5);
        assert_eq!((r.draft_end, r.gpu_draft_end), (12.0, 11.7));
        // verify 2: host to verify 0.25, draft-verify idle 12.1 - 11.7 = 0.4
        r.begin(false, 12.25);
        r.settled(12.3);
        r.commit(12.4);
        assert_eq!(r.end(false, 2, 1, 12.5, 12.1, 12.45), None);
        close(r.sum[8], 0.25);
        close(r.sum[10], 0.4);
        close(r.sum[0], 0.25 + 0.05);
        close(r.sum[3], 0.6 + 0.35);
        assert_eq!((r.n, r.rows, r.streams), (2, 10, 5));
    }

    /// Port-added: every 128 verify rounds logs the eleven averages and
    /// clears the block sums, rows and streams while `n` keeps counting.
    #[test]
    fn every_128th_verify_round_logs_and_resets_the_block() {
        let mut r = RoundTimes {
            on: true,
            ..Default::default()
        };
        let mut logged = None;
        for round in 0..EVERY {
            r.begin(false, 0.0);
            r.settled(0.128);
            r.commit(0.384);
            let line = r.end(false, 1, 2, 0.512, 0.0, 1.28);
            if round + 1 < EVERY {
                assert_eq!(line, None);
            } else {
                logged = line;
            }
        }
        assert_eq!(
            logged.as_deref(),
            Some(
                "flashnext rounds: streams 2.0 rows 1.0 ms: settle 128.00 verify encode 256.00 verify wait 128.00 verify gpu 1280.00 host to draft 0.00 draft encode 0.00 draft wait 0.00 draft gpu 0.00 host to verify 0.00 gpu idle verify-draft 0.00 gpu idle draft-verify 0.00"
            )
        );
        assert_eq!(r.sum, [0.0; 11]);
        assert_eq!((r.rows, r.streams), (0, 0));
        assert_eq!(r.n, EVERY);
        // the next verify round starts a fresh block and does not log
        r.begin(false, 0.0);
        r.settled(0.128);
        r.commit(0.384);
        assert_eq!(r.end(false, 1, 2, 0.512, 0.0, 1.28), None);
        assert_eq!(r.n, EVERY + 1);
        assert_eq!((r.rows, r.streams), (1, 2));
        close(r.sum[0], 0.128);
    }
}
