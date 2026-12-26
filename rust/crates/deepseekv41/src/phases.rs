//! TF_DSV41_PHASES (0 | 1 | sync, _OUT=<file>): where every millisecond of a
//! serving round goes, by named phase.
//!
//! Port of `zig/src/families/deepseek_v41/phases.zig` (214 lines). The
//! upstream opaque callbacks become owned closures and the counter arrays sit
//! behind cells so a [`Timer`] can hold a shared reference while nested phases
//! start (upstream took `*Phases`).

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::time::Instant;

/// Upstream: `phases.zig:5  pub const Name`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Name {
    Prefill,
    Draft,
    DraftPass,
    Window,
    Forward,
    GraphStage,
    GraphReplay,
    GraphCapture,
    EngramWait,
    Prefetch,
    Candidates,
    Commit,
    Spec,
    Host,
    DraftWait,
    DraftChain,
    DraftHost,
    Grammar,
}

impl Name {
    pub const ALL: [Name; 18] = [
        Name::Prefill,
        Name::Draft,
        Name::DraftPass,
        Name::Window,
        Name::Forward,
        Name::GraphStage,
        Name::GraphReplay,
        Name::GraphCapture,
        Name::EngramWait,
        Name::Prefetch,
        Name::Candidates,
        Name::Commit,
        Name::Spec,
        Name::Host,
        Name::DraftWait,
        Name::DraftChain,
        Name::DraftHost,
        Name::Grammar,
    ];

    /// The report's key (upstream's `@tagName`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Name::Prefill => "prefill",
            Name::Draft => "draft",
            Name::DraftPass => "draft.pass",
            Name::Window => "window",
            Name::Forward => "forward",
            Name::GraphStage => "graph.stage",
            Name::GraphReplay => "graph.replay",
            Name::GraphCapture => "graph.capture",
            Name::EngramWait => "engram.wait",
            Name::Prefetch => "prefetch",
            Name::Candidates => "candidates",
            Name::Commit => "commit",
            Name::Spec => "spec",
            Name::Host => "host",
            Name::DraftWait => "draft.wait",
            Name::DraftChain => "draft.chain",
            Name::DraftHost => "draft.host",
            Name::Grammar => "grammar",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// A gap between top-level phases this long or longer is idle (no live
/// stream), not a round's host time (`phases.zig:31  pub const idle_ns`).
pub const IDLE_NS: u64 = 50 * 1_000_000;

const COUNT: usize = Name::ALL.len();

/// Upstream: `phases.zig:35  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Wall,
    Sync,
}

/// The module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPhasesMode,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadPhasesMode")
    }
}

impl std::error::Error for Error {}

fn invalid_legacy_blank(raw: Option<&str>) -> bool {
    matches!(raw, Some(s) if !s.is_empty() && s.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).is_empty())
}

/// The monotonic clock's nanoseconds (upstream `nowNs`).
#[must_use]
pub fn now_ns() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    const EPOCH: u64 = 1_000_000_000_000;
    EPOCH + BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

type SyncFn = Box<dyn FnMut()>;
type ExtraFn = Box<dyn FnMut(&mut String)>;

/// Upstream: `phases.zig:45  pub const Phases`.
pub struct Phases {
    pub mode: Mode,
    sync: RefCell<Option<SyncFn>>,
    extra: RefCell<Option<ExtraFn>>,
    ns: RefCell<[u64; COUNT]>,
    n: RefCell<[u64; COUNT]>,
    pub rounds: Cell<u64>,
    pub tokens: Cell<u64>,
    t0: Cell<u64>,
    pub path: Option<String>,
    reported: Cell<u64>,
    depth: Cell<u32>,
    pub last_end: Cell<u64>,
}

impl std::fmt::Debug for Phases {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Phases")
            .field("mode", &self.mode)
            .field("rounds", &self.rounds.get())
            .field("tokens", &self.tokens.get())
            .finish_non_exhaustive()
    }
}

impl Phases {
    /// A fresh phase table with the given mode and no callbacks.
    #[must_use]
    pub fn new(mode: Mode) -> Phases {
        Phases {
            mode,
            sync: RefCell::new(None),
            extra: RefCell::new(None),
            ns: RefCell::new([0; COUNT]),
            n: RefCell::new([0; COUNT]),
            rounds: Cell::new(0),
            tokens: Cell::new(0),
            t0: Cell::new(now_ns()),
            path: None,
            reported: Cell::new(0),
            depth: Cell::new(0),
            last_end: Cell::new(0),
        }
    }

    /// Installs the `sync` mode's stream wait callback.
    pub fn set_sync(&mut self, run: Box<dyn FnMut()>) {
        *self.sync.borrow_mut() = Some(run);
    }

    /// Installs the extra report fragment writer (an object without `"ms"`).
    pub fn set_extra(&mut self, write: Box<dyn FnMut(&mut String)>) {
        *self.extra.borrow_mut() = Some(write);
    }

    /// Upstream: `phases.zig:68  pub fn parseMode`.
    ///
    /// # Errors
    /// [`Error::BadPhasesMode`] for anything but `""`, `"0"`, `"1"` or
    /// `"sync"`.
    pub fn parse_mode(v: &str) -> Result<Mode, Error> {
        if v.is_empty() || v == "0" {
            return Ok(Mode::Off);
        }
        if v == "1" {
            return Ok(Mode::Wall);
        }
        if v == "sync" {
            return Ok(Mode::Sync);
        }
        Err(Error::BadPhasesMode)
    }

    /// From TF_DSV41_PHASES / TF_DSV41_PHASES_OUT; `None` when off
    /// (`phases.zig:77  pub fn fromEnv`).
    ///
    /// # Errors
    /// [`Error::BadPhasesMode`] for a blank legacy value or an unknown mode.
    pub fn from_env() -> Result<Option<Phases>, Error> {
        let raw = std::env::var("TF_DSV41_PHASES").ok();
        if invalid_legacy_blank(raw.as_deref()) {
            return Err(Error::BadPhasesMode);
        }
        let mode = Self::parse_mode(raw.as_deref().unwrap_or(""))?;
        if mode == Mode::Off {
            return Ok(None);
        }
        let mut p = Phases::new(mode);
        p.path = std::env::var("TF_DSV41_PHASES_OUT").ok();
        Ok(Some(p))
    }

    pub fn reset(&self) {
        *self.ns.borrow_mut() = [0; COUNT];
        *self.n.borrow_mut() = [0; COUNT];
        self.rounds.set(0);
        self.tokens.set(0);
        self.t0.set(now_ns());
        self.depth.set(0);
        self.last_end.set(0);
    }

    fn settle(&self) {
        if self.mode != Mode::Sync {
            return;
        }
        if let Some(run) = self.sync.borrow_mut().as_mut() {
            run();
        }
    }

    pub fn add(&self, name: Name, ns: u64) {
        self.ns.borrow_mut()[name.index()] += ns;
        self.n.borrow_mut()[name.index()] += 1;
    }

    /// The report: {name: {ms, n, ms_avg}} plus wall_ms, mode, rounds, tokens
    /// (`phases.zig:106  pub fn write`).
    pub fn write(&self, w: &mut impl std::fmt::Write) -> std::fmt::Result {
        let wall = (now_ns().saturating_sub(self.t0.get())) as f64 / 1e6;
        write!(
            w,
            "{{\"mode\": \"{}\", \"wall_ms\": {:.2}, \"rounds\": {}, \"tokens\": {}",
            if self.mode == Mode::Sync { "sync" } else { "1" },
            wall,
            self.rounds.get(),
            self.tokens.get()
        )?;
        let ns = *self.ns.borrow();
        let n = *self.n.borrow();
        for (i, name) in Name::ALL.iter().enumerate() {
            if n[i] == 0 {
                continue;
            }
            let ms = ns[i] as f64 / 1e6;
            write!(
                w,
                ", \"{}\": {{\"ms\": {:.2}, \"n\": {}, \"ms_avg\": {:.3}}}",
                name.as_str(),
                ms,
                n[i],
                ms / n[i] as f64
            )?;
        }
        if let Some(x) = self.extra.borrow_mut().as_mut() {
            let mut fragment = String::new();
            x(&mut fragment);
            w.write_str(&fragment)?;
        }
        w.write_str("}\n")
    }

    /// The report into TF_DSV41_PHASES_OUT (when set).
    pub fn flush(&self) {
        let Some(path) = self.path.as_deref() else {
            return;
        };
        let mut s = String::new();
        if self.write(&mut s).is_ok() {
            let _ = std::fs::write(path, s.as_bytes());
        }
        self.reported.set(self.rounds.get());
    }

    /// A verify window's round finished with `kept` tokens committed; the
    /// report is rewritten every 64 rounds (`phases.zig:135  pub fn round`).
    pub fn round(&self, kept: usize) {
        self.rounds.set(self.rounds.get() + 1);
        self.tokens.set(self.tokens.get() + kept as u64);
        if self.rounds.get() - self.reported.get() >= 64 {
            self.flush();
        }
    }
}

/// One phase's timer: `let t = phases::start(p, Name::Window); t.stop();`
/// (`phases.zig:144  pub const Timer`).
pub struct Timer<'a> {
    p: Option<&'a Phases>,
    name: Name,
    t0: u64,
}

impl Timer<'_> {
    pub fn stop(self) {
        let Some(p) = self.p else { return };
        p.settle();
        let now = now_ns();
        p.add(self.name, now.saturating_sub(self.t0));
        p.depth.set(p.depth.get().saturating_sub(1));
        if p.depth.get() == 0 {
            p.last_end.set(now);
        }
    }
}

/// Upstream: `phases.zig:161  pub fn start`.
#[must_use]
pub fn start(p: Option<&Phases>, name: Name) -> Timer<'_> {
    let Some(x) = p else {
        return Timer { p: None, name, t0: 0 };
    };
    if x.depth.get() == 0 && x.last_end.get() != 0 {
        let gap = now_ns().saturating_sub(x.last_end.get());
        if gap < IDLE_NS {
            x.add(Name::Host, gap);
        }
    }
    x.depth.set(x.depth.get() + 1);
    x.settle();
    Timer {
        p: Some(x),
        name,
        t0: now_ns(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// Mirrors `phases.zig:167  test "phases: the reference engine's names and
    /// report shape; sync mode syncs at both ends"`.
    #[test]
    fn phases_the_reference_engines_names_and_report_shape_sync_mode_syncs_at_both_ends() {
        let count = Rc::new(Cell::new(0u32));
        let c2 = Rc::clone(&count);
        let mut p = Phases::new(Mode::Sync);
        p.set_sync(Box::new(move || c2.set(c2.get() + 1)));
        {
            let t = start(Some(&p), Name::DraftPass);
            t.stop();
        }
        let off = start(None, Name::Window);
        off.stop();
        assert_eq!(2, count.get());
        {
            // a second top-level phase: one `host` gap before it; the nested
            // phase opens none
            let t = start(Some(&p), Name::Window);
            let n = start(Some(&p), Name::Forward);
            n.stop();
            t.stop();
        }
        assert_eq!(1, p.n.borrow()[Name::Host.index()]);
        p.last_end.set(now_ns() - IDLE_NS); // an idle gap: not counted
        start(Some(&p), Name::Commit).stop();
        assert_eq!(1, p.n.borrow()[Name::Host.index()]);
        p.add(Name::EngramWait, 1_500_000);
        p.add(Name::EngramWait, 500_000);
        p.rounds.set(2);
        p.tokens.set(7);
        let mut w = String::new();
        p.write(&mut w).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&w).unwrap();
        let o = parsed.as_object().unwrap();
        assert_eq!("sync", o.get("mode").unwrap().as_str().unwrap());
        assert_eq!(7, o.get("tokens").unwrap().as_i64().unwrap());
        let ew = o.get("engram.wait").unwrap().as_object().unwrap();
        assert_eq!(2, ew.get("n").unwrap().as_i64().unwrap());
        assert_eq!(2.0, ew.get("ms").unwrap().as_f64().unwrap());
        assert!(o.get("draft.pass").is_some() && o.get("window").is_some());
        assert!(o.get("host").is_some());
        assert_eq!(Ok(Mode::Off), Phases::parse_mode("0"));
        assert_eq!(Err(Error::BadPhasesMode), Phases::parse_mode("nvtx"));
    }
}
