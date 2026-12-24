//! OS memory pressure as the lane host acts on it: a rise takes effect at
//! once, a fall only after a calm spell.
//!
//! Port of `zig/src/core/memory_pressure.zig` (140 lines). Upstream's raw
//! `ctx` pointers and function pointers are safe closures/enums here: the
//! governor owns its reading source and its line sink.

use crate::{environment_read, memory_policy};
use std::sync::Arc;

/// The pressure levels, in ascending order.
///
/// Upstream: `memory_pressure.zig:6  pub const Level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Level {
    Normal = 0,
    Warning = 1,
    Critical = 2,
}

/// The kernel's level for its sysctl value: 4 and up critical, 2 and 3
/// warning, anything else normal.
///
/// Upstream: `memory_pressure.zig:9  pub fn ofKernel`.
#[must_use]
pub fn of_kernel(v: u32) -> Level {
    if v >= 4 {
        Level::Critical
    } else if v >= 2 {
        Level::Warning
    } else {
        Level::Normal
    }
}

/// Where readings come from: the kernel's metrics, or a test's fake (None:
/// no reading, taken as normal).
///
/// Upstream: `memory_pressure.zig:14  pub const Source`.
#[derive(Default)]
pub enum Source {
    /// The kernel's pressure metric (`memory_policy::pressure`).
    #[default]
    Kernel,
    /// A test's reading, or any host-supplied reading.
    Fake(Arc<dyn Fn() -> Option<Level> + Send + Sync>),
}

impl Source {
    /// The shared reading source where kernel metrics are available.
    ///
    /// Upstream: `memory_pressure.zig:18  pub const kernel`.
    #[must_use]
    pub const fn kernel() -> Source {
        Source::Kernel
    }

    /// A reading source backed by `read`.
    #[must_use]
    pub fn from_fn(read: impl Fn() -> Option<Level> + Send + Sync + 'static) -> Source {
        Source::Fake(Arc::new(read))
    }

    /// One reading, or None when the kernel gives none.
    ///
    /// Upstream: `memory_pressure.zig:20  fn readKernel`.
    #[must_use]
    pub fn read(&self) -> Option<Level> {
        match self {
            Source::Kernel => memory_policy::pressure().map(of_kernel),
            Source::Fake(read) => read(),
        }
    }
}

/// A change of the governed level, reported once.
///
/// Upstream: `memory_pressure.zig:26  pub const Change`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    pub from: Level,
    pub to: Level,
}

/// A change's line on the engine's log; tests record it instead.
///
/// Upstream: `memory_pressure.zig:29  pub const Log`. A set `line` closure
/// hears `(change, mark)`; without one the default line is written (quiet
/// under tests, as upstream's `builtin.is_test`).
pub type LineSink = Box<dyn Fn(Change, Option<u64>) + Send + Sync>;

/// Where a change's one log line goes.
///
/// Upstream: `memory_pressure.zig:29  pub const Log`.
#[derive(Default)]
pub struct Log {
    pub line: Option<LineSink>,
}

impl Log {
    /// A log whose lines go to `line` (a test recorder).
    #[must_use]
    pub fn record(line: impl Fn(Change, Option<u64>) + Send + Sync + 'static) -> Log {
        Log {
            line: Some(Box::new(line)),
        }
    }

    /// Hand one change to the line sink, or the default writer.
    pub fn write(&self, change: Change, mark: Option<u64>) {
        if let Some(line) = &self.line {
            line(change, mark);
        } else {
            write(change, mark);
        }
    }
}

/// `TENSORFOLD_MEMORY_PRESSURE` (0 or off: no governor) and
/// `TENSORFOLD_PRESSURE_CACHE_PERCENT` (the soft watermark).
///
/// Upstream: `memory_pressure.zig:35  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub on: bool,
    pub percent: u8,
}

impl Settings {
    /// The default soft watermark, as a percentage of the cache budget.
    ///
    /// Upstream: `memory_pressure.zig:39  pub const default_percent`.
    pub const DEFAULT_PERCENT: u8 = 50;

    /// The default settings: on, with [`Settings::DEFAULT_PERCENT`].
    #[must_use]
    pub const fn new() -> Settings {
        Settings {
            on: true,
            percent: Settings::DEFAULT_PERCENT,
        }
    }

    /// Settings from their texts: 0 or off turns it off; a whole percent in
    /// [0, 100], else the default.
    ///
    /// Upstream: `memory_pressure.zig:42  pub fn fromText`.
    #[must_use]
    pub fn from_text(switch_text: Option<&str>, percent_text: Option<&str>) -> Settings {
        let switch = switch_text.unwrap_or("").trim_matches([' ', '\t']);
        let off = switch == "0" || switch.eq_ignore_ascii_case("off");
        let percent_text = percent_text.unwrap_or("").trim_matches([' ', '\t']);
        let parsed = percent_text.parse::<u8>().unwrap_or(Settings::DEFAULT_PERCENT);
        Settings {
            on: !off,
            percent: if parsed <= 100 {
                parsed
            } else {
                Settings::DEFAULT_PERCENT
            },
        }
    }

    /// Linux is experimental and explicitly enabled; macOS keeps its existing
    /// default and switch behavior.
    ///
    /// Upstream: `memory_pressure.zig:50  pub fn forOs`.
    #[must_use]
    pub fn for_os(
        os: Os,
        switch_text: Option<&str>,
        percent_text: Option<&str>,
    ) -> Option<Settings> {
        let s = Settings::from_text(switch_text, percent_text);
        if !s.on {
            return None;
        }
        if os == Os::MacOs {
            return Some(s);
        }
        if os != Os::Linux {
            return None;
        }
        let text = switch_text.unwrap_or("").trim_matches([' ', '\t']);
        if text == "1" || text.eq_ignore_ascii_case("on") {
            Some(s)
        } else {
            None
        }
    }
}

impl Default for Settings {
    fn default() -> Settings {
        Settings::new()
    }
}

/// The host OS tags the settings switch on.
///
/// Upstream: `std.Target.Os.Tag` at `memory_pressure.zig:50`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    MacOs,
    Linux,
    Windows,
    Other,
}

impl Os {
    /// The compiled host's OS tag (`builtin.os.tag` upstream).
    #[must_use]
    pub const fn current() -> Os {
        if cfg!(target_os = "macos") {
            Os::MacOs
        } else if cfg!(target_os = "linux") {
            Os::Linux
        } else if cfg!(windows) {
            Os::Windows
        } else {
            Os::Other
        }
    }
}

/// Upstream's `std.time.ns_per_s` and `std.time.ns_per_ms`.
const NS_PER_S: i128 = 1_000_000_000;
const NS_PER_MS: i128 = 1_000_000;

/// The memory-pressure governor: a rise takes effect at once, a fall only
/// after a calm spell.
///
/// Upstream: `memory_pressure.zig:60  pub const Governor`.
pub struct Governor {
    pub source: Source,
    pub percent: u8,
    /// A lower level holds this long before the governed level falls to it.
    pub calm_ns: i128,
    /// At most one reading this often, however often the host asks.
    pub every_ns: i128,
    pub log: Log,
    pub level: Level,
    pub read_at: Option<i128>,
    /// The first reading below `level` in the current calm spell.
    pub calm_since: Option<i128>,
}

impl Default for Governor {
    fn default() -> Governor {
        Governor {
            source: Source::kernel(),
            percent: Settings::DEFAULT_PERCENT,
            calm_ns: 5 * NS_PER_S,
            every_ns: 250 * NS_PER_MS,
            log: Log::default(),
            level: Level::Normal,
            read_at: None,
            calm_since: None,
        }
    }
}

impl Governor {
    /// The shared governor where kernel metrics are available; Linux requires
    /// explicit enablement.
    ///
    /// Upstream: `memory_pressure.zig:71  pub fn fromEnv`.
    #[must_use]
    pub fn from_env() -> Option<Governor> {
        if cfg!(test) {
            return None; // host tests give their own source
        }
        let switch_text = environment_read::raw_text("TENSORFOLD_MEMORY_PRESSURE");
        let mut s = Settings::for_os(Os::current(), switch_text.as_deref(), None)?;
        s.percent = environment_read::read::<u64>(
            "TENSORFOLD_PRESSURE_CACHE_PERCENT",
            u64::from(Settings::DEFAULT_PERCENT),
        )
        .ok()
        .and_then(|n| u8::try_from(n).ok())
        .unwrap_or(Settings::DEFAULT_PERCENT);
        Source::kernel().read()?;
        Some(Governor {
            source: Source::kernel(),
            percent: s.percent,
            ..Governor::default()
        })
    }

    /// The soft watermark the prompt cache sheds toward under pressure, in
    /// bytes of its budget.
    ///
    /// Upstream: `memory_pressure.zig:80  pub fn mark`.
    #[must_use]
    pub fn mark(&self, budget: u64) -> u64 {
        let percent = u64::from(self.percent);
        budget / 100 * percent + budget % 100 * percent / 100
    }

    /// A reading at `now` unless one was taken within `every_ns`; the
    /// governed level's change, once.
    ///
    /// Upstream: `memory_pressure.zig:85  pub fn poll`.
    pub fn poll(&mut self, now: i128) -> Option<Change> {
        if let Some(t) = self.read_at {
            if now - t < self.every_ns {
                return None;
            }
        }
        self.read_at = Some(now);
        let raw = self.source.read().unwrap_or(Level::Normal);
        self.observe(raw, now)
    }

    /// The governed level after `raw` at `now`: up at once, down after
    /// `calm_ns` of lower readings.
    ///
    /// Upstream: `memory_pressure.zig:92  pub fn observe`.
    pub fn observe(&mut self, raw: Level, now: i128) -> Option<Change> {
        let from = self.level;
        if raw >= from {
            self.calm_since = None;
            if raw == from {
                return None;
            }
        } else {
            let since = self.calm_since.unwrap_or(now);
            self.calm_since = Some(since);
            if now - since < self.calm_ns {
                return None;
            }
            self.calm_since = None;
        }
        self.level = raw;
        Some(Change { from, to: raw })
    }
}

/// The exact line one change logs.
///
/// Upstream: `memory_pressure.zig:109  fn write`.
fn line_text(c: Change, mark: Option<u64>) -> String {
    let cache = mark.map(|m| m >> 20).unwrap_or(0);
    match c.to {
        Level::Normal => {
            "memory pressure: normal again: streams are admitted and prompt states kept as before"
                .to_string()
        }
        Level::Warning => {
            if c.from == Level::Critical {
                "memory pressure: eased to warning: new requests are queued again, one more stream only when none runs"
                    .to_string()
            } else {
                format!(
                    "memory pressure: warning: one more stream only when none runs, no new kept prompt states, the prompt cache sheds toward {cache} MiB"
                )
            }
        }
        Level::Critical => format!(
            "memory pressure: critical: new requests are refused with 503 until it eases; the prompt cache sheds toward {cache} MiB"
        ),
    }
}

/// A change's line on the engine's log; tests stay quiet (the build runner
/// fails a test that writes to stderr).
///
/// Upstream: `memory_pressure.zig:109  fn write`.
fn write(c: Change, mark: Option<u64>) {
    if cfg!(test) {
        return;
    }
    eprintln!("{}", line_text(c, mark));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_pressure_linux as linux;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const S_NS: i128 = 1_000_000_000;
    const MS_NS: i128 = 1_000_000;

    /// A pressure source a test sets, counting its reads.
    struct Dial {
        level: Mutex<Option<Level>>,
        reads: AtomicUsize,
    }

    impl Dial {
        fn new(level: Option<Level>) -> Arc<Dial> {
            Arc::new(Dial {
                level: Mutex::new(level),
                reads: AtomicUsize::new(0),
            })
        }

        fn set(&self, level: Option<Level>) {
            *self.level.lock().unwrap() = level;
        }

        fn read(&self) -> Option<Level> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            *self.level.lock().unwrap()
        }

        fn reads(&self) -> usize {
            self.reads.load(Ordering::Relaxed)
        }

        fn source(self: &Arc<Dial>) -> Source {
            let dial = self.clone();
            Source::from_fn(move || dial.read())
        }
    }

    /// Upstream: `memory_pressure_test.zig:20  test "memory pressure: a rise
    /// takes effect at once, a fall only after a calm spell, each change
    /// reported once"`.
    #[test]
    fn a_rise_takes_effect_at_once_a_fall_only_after_a_calm_spell_each_change_reported_once() {
        let dial = Dial::new(Some(Level::Normal));
        let mut g = Governor {
            source: dial.source(),
            every_ns: 0,
            ..Governor::default()
        };
        struct Step {
            at_ms: i128,
            raw: Level,
            governed: Level,
            change: bool,
        }
        let steps = [
            Step { at_ms: 0, raw: Level::Normal, governed: Level::Normal, change: false },
            Step { at_ms: 1000, raw: Level::Warning, governed: Level::Warning, change: true },
            Step { at_ms: 1250, raw: Level::Warning, governed: Level::Warning, change: false },
            Step { at_ms: 2000, raw: Level::Normal, governed: Level::Warning, change: false },
            Step { at_ms: 3000, raw: Level::Warning, governed: Level::Warning, change: false },
            Step { at_ms: 4000, raw: Level::Normal, governed: Level::Warning, change: false },
            Step { at_ms: 8999, raw: Level::Normal, governed: Level::Warning, change: false },
            Step { at_ms: 9000, raw: Level::Normal, governed: Level::Normal, change: true },
            Step { at_ms: 10000, raw: Level::Critical, governed: Level::Critical, change: true },
            Step { at_ms: 11000, raw: Level::Warning, governed: Level::Critical, change: false },
            Step { at_ms: 16000, raw: Level::Warning, governed: Level::Warning, change: true },
            Step { at_ms: 17000, raw: Level::Critical, governed: Level::Critical, change: true },
            Step { at_ms: 18000, raw: Level::Normal, governed: Level::Critical, change: false },
            Step { at_ms: 20000, raw: Level::Warning, governed: Level::Critical, change: false },
            Step { at_ms: 23000, raw: Level::Normal, governed: Level::Normal, change: true },
            Step { at_ms: 24000, raw: Level::Normal, governed: Level::Normal, change: false },
        ];
        let mut changes: usize = 0;
        for st in steps {
            dial.set(Some(st.raw));
            let c = g.poll(st.at_ms * MS_NS);
            assert_eq!(st.governed, g.level);
            assert_eq!(st.change, c.is_some());
            if let Some(x) = c {
                assert_ne!(x.from, x.to);
                assert_eq!(st.governed, x.to);
                changes += 1;
            }
        }
        assert_eq!(changes, 6);
    }

    /// Upstream: `memory_pressure_test.zig:58  test "memory pressure: the
    /// kernel is read at most once an interval, and no reading counts as
    /// normal"`.
    #[test]
    fn the_kernel_is_read_at_most_once_an_interval_and_no_reading_counts_as_normal() {
        let dial = Dial::new(Some(Level::Warning));
        let mut g = Governor {
            source: dial.source(),
            calm_ns: 0,
            ..Governor::default()
        };
        for ms in [0i128, 100, 249, 250, 400, 500] {
            let _ = g.poll(ms * MS_NS);
        }
        assert_eq!(dial.reads(), 3);
        assert_eq!(g.level, Level::Warning);
        dial.set(None); // the sysctl failed
        let _ = g.poll(S_NS);
        assert_eq!(g.level, Level::Normal);
    }

    /// Upstream: `memory_pressure_test.zig:69  test "memory pressure:
    /// settings, the watermark and the kernel's levels"`.
    #[test]
    fn settings_the_watermark_and_the_kernels_levels() {
        assert_eq!(
            Settings::from_text(None, None),
            Settings {
                on: true,
                percent: 50
            }
        );
        for t in ["0", "off", "OFF", " off "] {
            assert!(!Settings::from_text(Some(t), None).on);
        }
        for t in ["1", "on", ""] {
            assert!(Settings::from_text(Some(t), None).on);
        }
        for (text, want) in [
            ("30", 30u8),
            ("0", 0),
            ("100", 100),
            ("101", 50),
            ("-5", 50),
            ("x", 50),
        ] {
            assert_eq!(want, Settings::from_text(None, Some(text)).percent);
        }
        let dial = Dial::new(Some(Level::Normal));
        let mut g = Governor {
            source: dial.source(),
            percent: 50,
            ..Governor::default()
        };
        assert_eq!(g.mark(1000), 500);
        g.percent = 0;
        assert_eq!(g.mark(1000), 0);
        g.percent = 100;
        assert_eq!(g.mark(u64::MAX), u64::MAX);
        assert_eq!(of_kernel(1), Level::Normal);
        assert_eq!(of_kernel(2), Level::Warning);
        assert_eq!(of_kernel(4), Level::Critical);
        assert!(Governor::from_env().is_none()); // host tests never read the kernel's level
        let raw = memory_policy::pressure();
        if cfg!(target_os = "macos") {
            assert!(raw.is_some());
        } else if !cfg!(target_os = "linux") {
            assert!(raw.is_none());
        }
    }

    /// The port adds this walk: the four upstream log lines, exact text.
    #[test]
    fn a_changes_default_line_names_the_state_and_the_cache_watermark() {
        let normal = Change {
            from: Level::Warning,
            to: Level::Normal,
        };
        assert_eq!(
            line_text(normal, Some(3 << 20)),
            "memory pressure: normal again: streams are admitted and prompt states kept as before"
        );
        let eased = Change {
            from: Level::Critical,
            to: Level::Warning,
        };
        assert_eq!(
            line_text(eased, Some(3 << 20)),
            "memory pressure: eased to warning: new requests are queued again, one more stream only when none runs"
        );
        let warning = Change {
            from: Level::Normal,
            to: Level::Warning,
        };
        assert_eq!(
            line_text(warning, Some((512 + 1) << 20)),
            "memory pressure: warning: one more stream only when none runs, no new kept prompt states, the prompt cache sheds toward 513 MiB"
        );
        let critical = Change {
            from: Level::Warning,
            to: Level::Critical,
        };
        assert_eq!(
            line_text(critical, None),
            "memory pressure: critical: new requests are refused with 503 until it eases; the prompt cache sheds toward 0 MiB"
        );
        // a recorder hears the change once, the mark as given
        let heard = Arc::new(Mutex::new(Vec::new()));
        let sink = heard.clone();
        let log = Log::record(move |c, m| sink.lock().unwrap().push((c, m)));
        log.write(warning, Some(42));
        assert_eq!(heard.lock().unwrap().as_slice(), [(warning, Some(42))]);
    }

    // ------------------------------------------------------------------
    // The Linux reader walks (memory_pressure_linux_test.zig)

    const QUIET: &str = "some avg10=0.00 avg60=0 avg300=0 total=0\nfull avg10=0.00 avg60=0 avg300=0 total=0\n";
    const HEALTHY: &str = "MemTotal: 1000000 kB\nMemFree: 1 kB\nMemAvailable: 400000 kB\nCached: 500000 kB\n";

    static NEXT_ROOT: AtomicUsize = AtomicUsize::new(0);

    /// A unique temporary proc root, removed on drop.
    struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        fn new(name: &str) -> TempRoot {
            let n = NEXT_ROOT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-memory-pressure-{}-{}-{name}",
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp root");
            TempRoot {
                path: std::fs::canonicalize(path).expect("real root"),
            }
        }

        fn root(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn psi(some: f64, full: f64) -> String {
        format!(
            "some avg10={some:.3} total=0\nfull avg10={full:.3} total=0\n"
        )
    }

    fn mem(available: u64) -> String {
        format!("MemTotal: 1000000 kB\nMemAvailable: {available} kB\n")
    }

    fn plant(root: &Path, p: &[u8], m: &[u8]) {
        std::fs::create_dir_all(root.join("pressure")).expect("pressure dir");
        std::fs::write(root.join("pressure/memory"), p).expect("pressure/memory");
        std::fs::write(root.join("meminfo"), m).expect("meminfo");
    }

    struct Files {
        root: PathBuf,
        reads: AtomicUsize,
    }

    impl Files {
        fn read(&self) -> Option<Level> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let reading = linux::read_at(&self.root)?;
            Some(of_kernel(reading.level()))
        }
    }

    /// Upstream: `memory_pressure_linux_test.zig:30  test "memory pressure: a
    /// normally budgeted Linux host at low MemAvailable stays normal"`.
    #[test]
    #[cfg(not(windows))]
    fn a_normally_budgeted_linux_host_at_low_memavailable_stays_normal() {
        let tmp = TempRoot::new("low-avail");
        let root = tmp.root();
        let full = "MemTotal: 126877696 kB\nMemAvailable: 4194304 kB\nMemFree: 1 kB\nCached: 2097152 kB\n";
        plant(root, QUIET.as_bytes(), full.as_bytes());
        let reading = linux::read_at(root).expect("reading");
        assert_eq!(reading.available, 4u64 << 30);
        assert_eq!(reading.level(), 1);
        let files = Arc::new(Files {
            root: root.to_path_buf(),
            reads: AtomicUsize::new(0),
        });
        let f = files.clone();
        let mut g = Governor {
            source: Source::from_fn(move || f.read()),
            ..Governor::default()
        };
        assert!(g.poll(0).is_none());
        assert_eq!(g.level, Level::Normal);
    }

    /// Upstream: `memory_pressure_linux_test.zig:48  test "memory pressure:
    /// Linux planted files classify PSI boundaries and retain
    /// available-memory diagnostics"`.
    #[test]
    #[cfg(not(windows))]
    fn linux_planted_files_classify_psi_boundaries_and_retain_available_memory_diagnostics() {
        let tmp = TempRoot::new("boundaries");
        let root = tmp.root();
        plant(root, QUIET.as_bytes(), HEALTHY.as_bytes());
        assert_eq!(linux::read_at(root).expect("reading").level(), 1);
        struct Case {
            available: u64,
            some: f64,
            full: f64,
            want: Option<u32>,
            p: Option<&'static str>,
            m: Option<&'static str>,
        }
        let c = |available: u64, want: Option<u32>| Case {
            available,
            some: 0.0,
            full: 0.0,
            want,
            p: None,
            m: None,
        };
        let cases = [
            c(100001, Some(1)),
            c(100000, Some(1)),
            c(50001, Some(1)),
            c(50000, Some(1)),
            c(0, Some(1)),
            c(1000000, Some(1)),
            Case {
                available: 400000,
                some: 9.999,
                ..c(400000, Some(1))
            },
            Case {
                available: 400000,
                some: 10.0,
                ..c(400000, Some(2))
            },
            Case {
                available: 400000,
                full: 0.999,
                ..c(400000, Some(1))
            },
            Case {
                available: 400000,
                full: 1.0,
                ..c(400000, Some(2))
            },
            Case {
                available: 400000,
                full: 9.999,
                ..c(400000, Some(2))
            },
            Case {
                available: 400000,
                full: 10.0,
                ..c(400000, Some(4))
            },
            Case {
                available: 400000,
                want: Some(4),
                p: Some("some avg10=12.34 avg60=5.67 avg300=1.23 total=987654321\nfull avg60=5.67 total=987654321 avg300=1.23 avg10=12.34\n"),
                ..c(400000, Some(4))
            },
            Case {
                available: 400000,
                want: None,
                p: Some("some avg10=0.00 avg60=0.00 avg300=0.00 total=987654321\n"),
                ..c(400000, None)
            },
            Case {
                available: 400000,
                want: None,
                m: Some("MemTotal: 1000000 kB\nMemFree: 1 kB\nBuffers: 500 kB\nCached: 500000 kB\n"),
                ..c(400000, None)
            },
        ];
        for case in cases {
            let p_text = case.p.map(str::to_string).unwrap_or_else(|| psi(case.some, case.full));
            let m_text = case
                .m
                .map(str::to_string)
                .unwrap_or_else(|| mem(case.available));
            plant(root, p_text.as_bytes(), m_text.as_bytes());
            let reading = linux::read_at(root);
            match case.want {
                Some(want) => {
                    let got = reading.expect("reading");
                    assert_eq!(want, got.level());
                    assert_eq!(case.available * 1024, got.available);
                }
                None => assert!(reading.is_none()),
            }
        }
    }

    /// Upstream: `memory_pressure_linux_test.zig:77  test "memory pressure:
    /// Linux malformed, missing, truncated and oversized proc files never
    /// reuse a prior level"`.
    #[test]
    #[cfg(not(windows))]
    fn linux_malformed_missing_truncated_and_oversized_proc_files_never_reuse_a_prior_level() {
        let tmp = TempRoot::new("malformed");
        let root = tmp.root();
        assert!(linux::read_at(root).is_none());
        let good_pressure = b"some avg10=10\nfull avg10=10\n";
        for bad in [
            b"".as_slice(),
            b"some avg10=1\n".as_slice(),
            b"some avg10=1\nfull total=0\n".as_slice(),
            b"some avg10=nan\nfull avg10=0\n".as_slice(),
            b"some avg10=inf\nfull avg10=0\n".as_slice(),
            b"some avg10=-1\nfull avg10=0\n".as_slice(),
            b"some avg10=101\nfull avg10=0\n".as_slice(),
            b"some avg10=0 avg10=1\nfull avg10=0\n".as_slice(),
            b"some avg10=0\nsome avg10=1\nfull avg10=0\n".as_slice(),
        ] {
            plant(root, good_pressure, HEALTHY.as_bytes());
            assert_eq!(linux::read_at(root).expect("reading").level(), 4);
            plant(root, bad, HEALTHY.as_bytes());
            assert!(linux::read_at(root).is_none());
        }
        for bad in [
            b"".as_slice(),
            b"MemTotal: 100 kB\n".as_slice(),
            b"MemTotal: 0 kB\nMemAvailable: 0 kB\n".as_slice(),
            b"MemTotal: 100 kB\nMemAvailable: 101 kB\n".as_slice(),
            b"MemTotal: 100 MB\nMemAvailable: 1 kB\n".as_slice(),
            b"MemTotal: 100 kB\nMemAvailable: -1 kB\n".as_slice(),
            b"MemTotal: 18446744073709551615 kB\nMemAvailable: 1 kB\n".as_slice(),
            b"MemTotal: 100 kB\nMemAvailable: 1 kB\nMemAvailable: 2 kB\n".as_slice(),
        ] {
            plant(root, QUIET.as_bytes(), bad);
            assert!(linux::read_at(root).is_none());
        }
        let mut huge = [b' '; 16385];
        huge[..HEALTHY.len()].copy_from_slice(HEALTHY.as_bytes());
        plant(root, QUIET.as_bytes(), &huge);
        assert!(linux::read_at(root).is_none());
        huge.fill(b' ');
        huge[..QUIET.len()].copy_from_slice(QUIET.as_bytes());
        plant(root, &huge[..1025], HEALTHY.as_bytes());
        assert!(linux::read_at(root).is_none());
        plant(root, QUIET.as_bytes(), HEALTHY.as_bytes());
        assert_eq!(linux::read_at(root).expect("reading").level(), 1);
        std::fs::remove_file(root.join("pressure/memory")).expect("delete pressure/memory");
        assert!(linux::read_at(root).is_none());
    }

    /// Upstream: `memory_pressure_linux_test.zig:111  test "memory pressure:
    /// Linux is explicitly enabled while macOS and disabled/unsupported paths
    /// keep their settings"`.
    #[test]
    fn linux_is_explicitly_enabled_while_macos_and_disabled_unsupported_paths_keep_their_settings() {
        assert!(Settings::for_os(Os::Linux, None, None).is_none());
        for v in [Some("0"), Some("off"), Some("OFF"), Some(""), Some("true"), Some("2")] {
            assert!(Settings::for_os(Os::Linux, v, None).is_none());
        }
        for v in ["1", "on", "ON", " on "] {
            let s = Settings::for_os(Os::Linux, Some(v), Some("25")).expect("enabled");
            assert!(s.on && s.percent == 25);
        }
        assert_eq!(
            Settings::from_text(None, None),
            Settings::for_os(Os::MacOs, None, None).expect("macOS default")
        );
        assert!(Settings::for_os(Os::MacOs, Some("off"), None).is_none());
        assert!(Settings::for_os(Os::Windows, Some("1"), None).is_none());
        assert!(Governor::from_env().is_none());
    }
}
