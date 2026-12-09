//! The ring's keep-alive as pure state: rank 0 sends an empty plan once 2 s
//! pass without one; a stage missing 3 dies.
//!
//! Port of `zig/src/fabric/stage/keepalive.zig` (101 lines).

/// The keep-alive interval.
pub const INTERVAL_NS: u64 = 2_000_000_000;
/// The beats a stage may miss.
pub const MOST_MISSED: u64 = 3;

/// Rank 0's side: when the next keep-alive is due, from the last plan it sent
/// (upstream keepalive.zig:8 Beat).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Beat {
    pub last_ns: u64,
    pub interval_ns: u64,
}

impl Beat {
    pub fn init(now_ns: u64) -> Beat {
        Beat {
            last_ns: now_ns,
            interval_ns: INTERVAL_NS,
        }
    }

    /// True once a whole interval has passed at `now_ns` without a plan sent.
    pub fn due(&self, now_ns: u64) -> bool {
        now_ns.saturating_sub(self.last_ns) >= self.interval_ns
    }

    /// A plan of any kind sent at `now_ns` (an earlier time never moves the
    /// beat back).
    pub fn sent(&mut self, now_ns: u64) {
        self.last_ns = self.last_ns.max(now_ns);
    }
}

/// A stage's side: the ring is dead once the third keep-alive due since the
/// last frame heard has not come (upstream keepalive.zig:28 Watch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watch {
    pub last_ns: u64,
    pub interval_ns: u64,
    pub most_missed: u64,
}

/// The ring's death (upstream's `error.RingDead`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingDead;

impl std::fmt::Display for RingDead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RingDead")
    }
}

impl std::error::Error for RingDead {}

impl Watch {
    pub fn init(now_ns: u64) -> Watch {
        Watch {
            last_ns: now_ns,
            interval_ns: INTERVAL_NS,
            most_missed: MOST_MISSED,
        }
    }

    /// A frame of any kind heard at `now_ns`.
    pub fn heard(&mut self, now_ns: u64) {
        self.last_ns = self.last_ns.max(now_ns);
    }

    /// The keep-alives due strictly before `now_ns` and not heard: one due
    /// exactly now is not missed yet.
    pub fn missed(&self, now_ns: u64) -> u64 {
        let quiet = now_ns.saturating_sub(self.last_ns);
        if quiet == 0 {
            0
        } else {
            (quiet - 1) / self.interval_ns
        }
    }

    /// RingDead once `most_missed` keep-alives are missed.
    pub fn check(&self, now_ns: u64) -> Result<(), RingDead> {
        if self.missed(now_ns) >= self.most_missed {
            return Err(RingDead);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;

    #[test]
    fn rank_0_beats_once_2_s_pass_without_a_plan_idle_or_mid_round_and_any_plan_resets_the_beat() {
        // upstream keepalive.zig:56's test
        let mut b = Beat::init(10 * S);
        assert!(!b.due(10 * S));
        assert!(!b.due(12 * S - 1));
        assert!(b.due(12 * S));
        b.sent(11 * S); // a round's plan
        assert!(!b.due(12 * S));
        assert!(b.due(13 * S));
        b.sent(5 * S); // an earlier time never moves the beat back
        assert!(b.due(13 * S));
        assert!(!b.due(0)); // a clock before the last send is not due
    }

    #[test]
    fn a_stage_dies_after_three_missed_beats_not_before_and_any_frame_revives_the_count() {
        // upstream keepalive.zig:69's test
        let mut w = Watch::init(100 * S);
        assert_eq!(w.missed(102 * S), 0);
        assert_eq!(w.missed(102 * S + 1), 1);
        assert_eq!(w.missed(106 * S), 2);
        assert_eq!(w.check(106 * S), Ok(()));
        assert_eq!(w.check(106 * S + 1), Err(RingDead));
        w.heard(105 * S);
        assert_eq!(w.check(111 * S), Ok(()));
        assert_eq!(w.check(111 * S + 1), Err(RingDead));
        w.heard(S); // a stale time is ignored
        assert_eq!(w.check(111 * S + 1), Err(RingDead));
        assert_eq!(w.check(0), Ok(()));
    }

    #[test]
    fn a_beat_and_a_watch_on_one_clock_keep_the_ring_alive_and_a_silent_rank_0_ends_it() {
        // upstream keepalive.zig:84's test
        let mut b = Beat::init(0);
        let mut w = Watch::init(0);
        let mut now: u64 = 0;
        while now < 60 * S {
            if b.due(now) {
                b.sent(now);
                w.heard(now + 3_000_000); // the wire's delay
            }
            w.check(now).unwrap();
            now += 100_000_000;
        }
        let silent = now;
        while now < silent + 7 * S {
            if w.check(now).is_err() {
                break;
            }
            now += 100_000_000;
        }
        assert_eq!(w.check(now), Err(RingDead));
        assert!(now > silent + 4 * S && now <= silent + 6 * S + 100_000_000);
    }
}
