//! `TF_DSV41_WIN_PROF`: host time of a row window's steps and keeps.
//!
//! Port of `zig/src/families/deepseek_v41/batch_prof.zig` (77 lines). The
//! clock is `phases.zig`'s monotonic ns; here `SystemTime` since the Unix
//! epoch supplies a monotonic-enough host counter for the pure timer, and
//! `from_env` reads the same `TF_DSV41_WIN_PROF` switch.

use std::time::{SystemTime, UNIX_EPOCH};

/// The upstream clock's reading in nanoseconds (`phases.zig:nowNs`).
fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// Why `from_env` fails (process environment refusal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::environment::Error> for Error {
    fn from(_: tensorfold_core::environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// `TF_DSV41_WIN_PROF=1` (`Batch.prof`): host time of a row window's steps
/// and keeps, summed; logged by every rank (`batch_prof.zig:7`).
#[derive(Clone, Debug, Default)]
pub struct WinProf {
    /// Time in each [`Step`]'s slot, in ns.
    pub ns: [u64; Step::COUNT],
    /// Calls booked to each step.
    pub n: [u64; Step::COUNT],
    pub windows: u64,
}

/// Upstream: `batch_prof.zig:8  WinProf.Step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Send,
    Tables,
    Program,
    Rowtab,
    Engram,
    Bookkeep,
    Fingerprint,
    LaunchHead,
    LaunchTail,
    Rest,
    Keep,
}

impl Step {
    /// Upstream `std.enums.values(Step).len`.
    pub const COUNT: usize = 11;
    /// Every variant in declaration order.
    pub const ALL: [Step; Step::COUNT] = [
        Step::Send,
        Step::Tables,
        Step::Program,
        Step::Rowtab,
        Step::Engram,
        Step::Bookkeep,
        Step::Fingerprint,
        Step::LaunchHead,
        Step::LaunchTail,
        Step::Rest,
        Step::Keep,
    ];

    fn index(self) -> usize {
        self as usize
    }

    /// The upstream enum tag text.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Step::Send => "send",
            Step::Tables => "tables",
            Step::Program => "program",
            Step::Rowtab => "rowtab",
            Step::Engram => "engram",
            Step::Bookkeep => "bookkeep",
            Step::Fingerprint => "fingerprint",
            Step::LaunchHead => "launch_head",
            Step::LaunchTail => "launch_tail",
            Step::Rest => "rest",
            Step::Keep => "keep",
        }
    }
}

impl WinProf {
    /// Upstream: `batch_prof.zig:16  WinProf.fromEnv`.
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed value.
    pub fn from_env() -> Result<bool, Error> {
        Ok(tensorfold_core::environment_read::value(
            "TF_DSV41_WIN_PROF",
            tensorfold_core::environment_read::raw_text("TF_DSV41_WIN_PROF").as_deref(),
            false,
        )?)
    }

    /// A timer from now (no clock read when profiling is off)
    /// (`batch_prof.zig:21  WinProf.start`).
    pub fn start(p: Option<&mut WinProf>) -> Timer<'_> {
        let last = if p.is_some() { now_ns() } else { 0 };
        Timer { p, last }
    }

    /// Upstream: `batch_prof.zig:48  WinProf.log`: the formatted line without
    /// the logger prefix. Each step with calls shows `" <step> <us a call>"`.
    #[must_use]
    pub fn log_line(&self, rank: u32) -> String {
        let mut out = format!(
            "window host steps (rank {rank}, {} windows, us a call):",
            self.windows
        );
        for st in Step::ALL {
            let i = st.index();
            if self.n[i] > 0 {
                let avg = self.ns[i] as f64 / 1e3 / self.n[i] as f64;
                out.push_str(&format!(" {} {avg:.1}", st.tag()));
            }
        }
        out
    }
}

/// Upstream: `batch_prof.zig:25  WinProf.Timer`.
#[derive(Debug)]
pub struct Timer<'a> {
    p: Option<&'a mut WinProf>,
    last: u64,
}

impl Timer<'_> {
    /// The time since the last mark (or the start) booked to `s`
    /// (`batch_prof.zig:31  Timer.mark`).
    pub fn mark(&mut self, s: Step) {
        let Some(p) = self.p.as_deref_mut() else {
            return;
        };
        let x = now_ns();
        let i = s.index();
        p.ns[i] = p.ns[i].wrapping_add(x.wrapping_sub(self.last));
        p.n[i] += 1;
        self.last = x;
    }

    /// Upstream: `batch_prof.zig:39  Timer.end`.
    pub fn end(&mut self) {
        if self.p.is_none() {
            return;
        }
        self.mark(Step::Rest);
        if let Some(p) = self.p.as_deref_mut() {
            p.windows += 1;
        }
    }

    /// Upstream: `batch_prof.zig:46  Timer.endAs`.
    pub fn end_as(&mut self, s: Step) {
        if self.p.is_none() {
            return;
        }
        self.mark(s);
    }

    /// The last clock reading (0 when profiling is off).
    #[must_use]
    pub fn last(&self) -> u64 {
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: batch_prof.zig:59 "TF_DSV41_WIN_PROF: marks book each step's
    /// time once, the rest at the end, keeps on their own".
    #[test]
    fn win_prof_marks_book_each_step_once_rest_at_end_keeps_on_their_own() {
        let mut p = WinProf::default();
        {
            let mut t = WinProf::start(Some(&mut p));
            t.mark(Step::Send);
            t.mark(Step::Engram);
            t.end();
            let mut k = WinProf::start(Some(&mut p));
            k.end_as(Step::Keep);
        }
        assert_eq!(p.windows, 1);
        assert_eq!(p.n[Step::Send.index()], 1);
        assert_eq!(p.n[Step::Engram.index()], 1);
        assert_eq!(p.n[Step::Rest.index()], 1);
        assert_eq!(p.n[Step::Keep.index()], 1);
        assert_eq!(p.n[Step::Tables.index()], 0);
        let mut off = WinProf::start(None);
        off.mark(Step::Send);
        off.end();
        assert_eq!(off.last(), 0);
    }

    /// Port-added: the log line names every booked step and its average.
    #[test]
    fn port_added_log_line_lists_booked_steps_only() {
        let mut p = WinProf::default();
        p.n[Step::Send.index()] = 1;
        p.ns[Step::Send.index()] = 1_500;
        let line = p.log_line(3);
        assert!(line.starts_with("window host steps (rank 3, 0 windows, us a call): send 1.5"));
        assert!(!line.contains("keep"));
    }
}
