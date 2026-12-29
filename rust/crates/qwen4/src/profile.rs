//! TF_QWEN4_PROFILE: decode-token GPU and host-encode times per layer
//! part; it splits command buffers, never kernels.
//!
//! Port of `zig/src/families/qwen4/profile.zig` (76 lines). The clock and the
//! GPU's span read are the [`Profiler`] trait (upstream's `anytype`).

/// The layer parts the profile groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Group {
    Embed,
    Ple,
    HcAttention,
    Gdn,
    Qsa,
    HcMlp,
    Router,
    SharedExpert,
    Experts,
    Readout,
    Head,
    Draw,
}

/// Every group, in the enum's order (`std.enums.values`).
pub const GROUPS: [Group; 12] = [
    Group::Embed,
    Group::Ple,
    Group::HcAttention,
    Group::Gdn,
    Group::Qsa,
    Group::HcMlp,
    Group::Router,
    Group::SharedExpert,
    Group::Experts,
    Group::Readout,
    Group::Head,
    Group::Draw,
];

const GROUP_COUNT: usize = GROUPS.len();

/// TF_QWEN4_PROFILE's tokens between reports: 0 is off, 1 is every 64, N
/// is every N (upstream profile.zig:4 every).
pub fn every(n: u64) -> Option<u64> {
    match n {
        0 => None,
        1 => Some(64),
        n => Some(n),
    }
}

/// The clock a profile walks: the host's now and the GPU's elapsed span
/// since the last cut (upstream's `g.profileNow()` / `g.profileCut()`).
pub trait Profiler {
    type Error;
    fn profile_now(&mut self) -> f64;
    fn profile_cut(&mut self) -> Result<f64, Self::Error>;
}

/// The running profile.
#[derive(Clone, Debug)]
pub struct Profile {
    pub every: u64,
    pub current: Option<Group>,
    pub since: f64,
    pub spans: [u64; GROUP_COUNT],
    pub gpu: [f64; GROUP_COUNT],
    pub host: [f64; GROUP_COUNT],
    pub tokens: u64,
    /// seconds between consecutive profiled tokens' first encodes
    pub wall: f64,
    pub gaps: u64,
    pub last: Option<f64>,
}

impl Profile {
    /// A profile reporting every `every` tokens (0: never).
    pub fn new(every: u64) -> Profile {
        Profile {
            every,
            current: None,
            since: 0.0,
            spans: [0; GROUP_COUNT],
            gpu: [0.0; GROUP_COUNT],
            host: [0.0; GROUP_COUNT],
            tokens: 0,
            wall: 0.0,
            gaps: 0,
            last: None,
        }
    }

    /// A part's first operation closes the previous part: `g` commits that
    /// buffer, waits, and opens the next one (upstream profile.zig:22
    /// enter).
    pub fn enter<P: Profiler>(
        &mut self,
        g: &mut P,
        group: Group,
    ) -> Result<(), P::Error> {
        if self.current == Some(group) {
            return Ok(());
        }
        self.close(g)?;
        let now = g.profile_now();
        if group == Group::Embed {
            if let Some(last) = self.last {
                self.wall += now - last;
                self.gaps += 1;
            }
            self.last = Some(now);
        }
        self.current = Some(group);
        self.since = now;
        Ok(())
    }

    fn close<P: Profiler>(&mut self, g: &mut P) -> Result<(), P::Error> {
        let Some(group) = self.current else {
            return Ok(());
        };
        let i = group as usize;
        let host = g.profile_now() - self.since;
        let gpu = g.profile_cut()?;
        self.host[i] += host;
        self.gpu[i] += gpu;
        self.spans[i] += 1;
        self.current = None;
        Ok(())
    }

    /// The token's last part closes before the caller submits; every
    /// `every` tokens the totals go to the log (upstream profile.zig:33
    /// token).
    pub fn token<P: Profiler>(&mut self, g: &mut P) -> Result<(), P::Error> {
        self.close(g)?;
        self.tokens += 1;
        if self.every > 0 && self.tokens % self.every == 0 {
            self.report();
        }
        Ok(())
    }

    /// Abandons an open part after a failed forward; its partial times are
    /// not counted.
    pub fn drop_open(&mut self) {
        self.current = None;
        self.last = None;
    }

    /// The totals per token, to the log.
    pub fn report(&self) {
        if self.tokens == 0 {
            return;
        }
        let n = self.tokens as f64;
        let mut gpu: f64 = 0.0;
        let mut host: f64 = 0.0;
        for (x, y) in self.gpu.iter().zip(&self.host) {
            gpu += x;
            host += y;
        }
        let wall = if self.gaps == 0 {
            0.0
        } else {
            self.wall * 1e3 / self.gaps as f64
        };
        eprintln!(
            "qwen4 profile: {} decode tokens, gpu {:.3} ms/token, host encode {:.3} ms/token, profiled wall {:.3} ms/token",
            self.tokens,
            gpu * 1e3 / n,
            host * 1e3 / n,
            wall
        );
        for (i, group) in GROUPS.iter().enumerate() {
            if self.spans[i] == 0 {
                continue;
            }
            eprintln!(
                "qwen4 profile: {:<14} {:>6.1} spans/token gpu {:>8.3} ms/token host {:>8.3} ms/token",
                format!("{group:?}"),
                self.spans[i] as f64 / n,
                self.gpu[i] * 1e3 / n,
                self.host[i] * 1e3 / n
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clock that advances 1.0 a read and cuts 0.5 a span.
    struct Fake {
        now: f64,
    }

    impl Profiler for Fake {
        type Error = std::convert::Infallible;
        fn profile_now(&mut self) -> f64 {
            self.now += 1.0;
            self.now
        }
        fn profile_cut(&mut self) -> Result<f64, Self::Error> {
            Ok(0.5)
        }
    }

    /// Upstream `profile_test.zig:98` Clock: 1.0 per host read, 0.25 per
    /// cut, and a plantable cut failure.
    struct Clock {
        now: f64,
        cut: f64,
        fail: bool,
    }

    impl Profiler for Clock {
        type Error = &'static str;
        fn profile_now(&mut self) -> f64 {
            self.now += 1.0;
            self.now
        }
        fn profile_cut(&mut self) -> Result<f64, Self::Error> {
            if self.fail {
                return Err("PlantedCut");
            }
            Ok(self.cut)
        }
    }

    /// Mirrors `profile_test.zig:98` test "Qwen4 profile: parts sum host and
    /// GPU time, wall counts between token starts, a failed cut is not
    /// counted": two tokens walk embed, two hc_attention enters (the repeat
    /// is one span), gdn and token; the failed cut from embed to ple leaves
    /// embed's spans and host unchanged and drop_open() clears the open part.
    #[test]
    fn qwen4_profile_parts_sum_host_and_gpu_time_wall_counts_between_token_starts_a_failed_cut_is_not_counted() {
        let mut k = Clock {
            now: 0.0,
            cut: 0.25,
            fail: false,
        };
        let mut p = Profile::new(0);
        for _ in 0..2 {
            p.enter(&mut k, Group::Embed).unwrap();
            p.enter(&mut k, Group::HcAttention).unwrap();
            p.enter(&mut k, Group::HcAttention).unwrap();
            p.enter(&mut k, Group::Gdn).unwrap();
            p.token(&mut k).unwrap();
        }
        assert_eq!(2, p.tokens);
        assert_eq!(2, p.spans[Group::HcAttention as usize]);
        assert_eq!(0.5, p.gpu[Group::Gdn as usize]);
        assert_eq!(2.0, p.host[Group::Embed as usize]);
        assert_eq!(1, p.gaps);
        assert_eq!(6.0, p.wall);
        p.enter(&mut k, Group::Embed).unwrap();
        k.fail = true;
        assert_eq!(Err("PlantedCut"), p.enter(&mut k, Group::Ple));
        p.drop_open();
        assert_eq!(2, p.spans[Group::Embed as usize]);
        assert_eq!(2.0, p.host[Group::Embed as usize]);
        assert!(p.current.is_none() && p.last.is_none());
    }

    #[test]
    fn the_profile_accumulates_spans_and_reports_on_its_cadence() {
        // upstream carries no test in the file; the walk pins the counters
        assert_eq!(every(0), None);
        assert_eq!(every(1), Some(64));
        assert_eq!(every(10), Some(10));
        assert_eq!(every(256), Some(256));
        let mut g = Fake { now: 0.0 };
        let mut p = Profile::new(0);
        p.enter(&mut g, Group::Embed).unwrap();
        p.enter(&mut g, Group::Embed).unwrap(); // the same part: no second span
        p.enter(&mut g, Group::HcAttention).unwrap();
        assert_eq!(p.spans[Group::Embed as usize], 1);
        assert_eq!(p.host[Group::Embed as usize], 1.0);
        assert_eq!(p.gpu[Group::Embed as usize], 0.5);
        p.token(&mut g).unwrap();
        assert_eq!(p.tokens, 1);
        assert_eq!(p.spans[Group::HcAttention as usize], 1);
        // the next token's embed measures the wall gap
        p.enter(&mut g, Group::Embed).unwrap();
        assert_eq!(p.gaps, 1);
        // a failed forward abandons the open part
        p.drop_open();
        assert_eq!(p.current, None);
        assert_eq!(p.last, None);
        // the report runs without a panic (its lines go to the log)
        p.report();
    }
}
