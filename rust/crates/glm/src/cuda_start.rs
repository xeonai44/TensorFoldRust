//! Connect rank liveness before resolving page settings or constructing the engine.
//!
//! Port of `zig/src/families/glm/cuda_start.zig` (58 lines). The liveness
//! peers and the construction callback are generic host seams; the port takes
//! them as closures/parameters instead of Zig's comptime `after`/`report`.

/// A configuration selection, before construction; the resolved boolean is the one passed to the engine.
///
/// Upstream: `cuda_start.zig:34  pub const Report`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub text: Option<String>,
    pub rank: usize,
    pub world: usize,
    pub kv8: bool,
    pub pages: bool,
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = self.text.as_deref().unwrap_or("auto");
        let mode = if v == "auto" {
            "auto"
        } else if v == "off" || v == "0" {
            "off"
        } else {
            "on"
        };
        write!(
            f,
            "{}; TF_KV_PAGES={} ({}); rank {} of {}; cache {}",
            if self.pages {
                "pool pages"
            } else {
                "window per stream"
            },
            mode,
            if self.text.is_none() { "default" } else { "env" },
            self.rank,
            self.world,
            if self.kv8 { "fp8" } else { "bf16" }
        )
    }
}

/// The log line for a selection (upstream `log`).
pub fn log(selection: &Report) -> String {
    format!("glm kv selection: {selection}")
}

/// Why paging settings refused (cuda_start.zig's error name).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagingError {
    Fp8OnPages,
}

impl std::fmt::Display for PagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Fp8OnPages")
    }
}

impl std::error::Error for PagingError {}

/// TF_KV_PAGES keeps FP8 on whole windows; explicit pages with FP8 are refused on every rank.
///
/// Upstream: `cuda_start.zig:48  pub fn paging`.
pub fn paging(text: Option<&str>, world: usize, kv8: bool) -> Result<bool, PagingError> {
    let v = text.unwrap_or("auto");
    if v == "auto" {
        return Ok(world >= 2 && !kv8);
    }
    if v == "0" || v == "off" {
        return Ok(false);
    }
    if kv8 {
        return Err(PagingError::Fp8OnPages);
    }
    Ok(true)
}

/// A rank's initial settings the startup boundary resolves (upstream's
/// `anytype initial` with a `pages` field).
pub trait PageSettings {
    fn kv8(&self) -> bool;
    fn set_pages(&mut self, pages: bool);
    fn pages(&self) -> bool;
}

/// The liveness watch's error must carry its diagnostic name (upstream
/// `@errorName(err)`) and be constructible from [`PagingError`].
pub trait StartError: Sized {
    fn from_paging(e: PagingError) -> Self;
    fn name(&self) -> String;
}

/// Where this rank sits in the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub rank: usize,
    pub world: usize,
}

/// Every rank resolves its page mode within the same watched failure boundary as engine construction.
///
/// Upstream: `cuda_start.zig:7  pub fn open`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn open<E: StartError, S: PageSettings, A>(
    place: Place,
    text: Option<&str>,
    mut initial: S,
    start: impl FnOnce(usize, usize) -> Result<(), E>,
    fail: impl FnOnce(&str),
    args: A,
    after: impl FnOnce(A, S) -> Result<(), E>,
    report: impl FnOnce(&A, Report),
) -> Result<(), E> {
    if place.world > 1 {
        start(place.rank, place.world)?;
    }
    let pages = match paging(text, place.world, initial.kv8()) {
        Ok(p) => p,
        Err(e) => {
            let err = E::from_paging(e);
            fail(&err.name());
            return Err(err);
        }
    };
    initial.set_pages(pages);
    report(
        &args,
        Report {
            text: text.map(str::to_owned),
            rank: place.rank,
            world: place.world,
            kv8: initial.kv8(),
            pages: initial.pages(),
        },
    );
    after(args, initial).inspect_err(|e| fail(&e.name()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Settings {
        kv8: bool,
        pages: bool,
        marker: u32,
    }
    impl PageSettings for Settings {
        fn kv8(&self) -> bool {
            self.kv8
        }
        fn set_pages(&mut self, pages: bool) {
            self.pages = pages;
        }
        fn pages(&self) -> bool {
            self.pages
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Err {
        Paging(PagingError),
        InjectedConnectFailure,
        InjectedEngineFailure,
    }
    impl StartError for Err {
        fn from_paging(e: PagingError) -> Err {
            Err::Paging(e)
        }
        fn name(&self) -> String {
            match self {
                Err::Paging(e) => e.to_string(),
                Err::InjectedConnectFailure => "InjectedConnectFailure".into(),
                Err::InjectedEngineFailure => "InjectedEngineFailure".into(),
            }
        }
    }

    struct World {
        connected: [bool; 2],
        waiting: [bool; 2],
        refused: [Option<String>; 2],
        constructed: [bool; 2],
        settings: [Option<Settings>; 2],
        starts: usize,
        notifications: usize,
        fail_start: bool,
        fail_engine: bool,
        expected_world: usize,
        reports: usize,
        report: String,
    }

    impl Default for World {
        fn default() -> World {
            World {
                connected: [false; 2],
                waiting: [false; 2],
                refused: [None, None],
                constructed: [false; 2],
                settings: [None, None],
                starts: 0,
                notifications: 0,
                fail_start: false,
                fail_engine: false,
                expected_world: 2,
                reports: 0,
                report: String::new(),
            }
        }
    }

    fn run(
        world: Rc<RefCell<World>>,
        rank: usize,
        w: usize,
        text: Option<&str>,
        kv8: bool,
    ) -> Result<(), Err> {
        let w1 = world.clone();
        let w2 = world.clone();
        let w3 = world.clone();
        let w4 = world.clone();
        open(
            Place { rank, world: w },
            text,
            Settings {
                kv8,
                pages: false,
                marker: 37,
            },
            move |r, ww| {
                let mut w = w1.borrow_mut();
                assert_eq!(rank, r);
                assert_eq!(w.expected_world, ww);
                w.starts += 1;
                if w.fail_start {
                    return Err(Err::InjectedConnectFailure);
                }
                w.connected[r] = true;
                Ok(())
            },
            move |name| {
                let mut w = w2.borrow_mut();
                w.notifications += 1;
                let peer = 1 - rank;
                if w.connected[rank] && w.connected[peer] {
                    w.refused[peer] = Some(name.to_owned());
                    w.waiting[peer] = false;
                }
            },
            (),
            move |_, settings| {
                let mut w = w3.borrow_mut();
                assert!(w.reports > 0);
                w.constructed[rank] = true;
                w.settings[rank] = Some(settings);
                if w.fail_engine {
                    return Err(Err::InjectedEngineFailure);
                }
                w.waiting[rank] = true;
                Ok(())
            },
            move |_, selection| {
                let mut w = w4.borrow_mut();
                w.report = log(&selection);
                w.reports += 1;
            },
        )
    }

    fn refusal(rank: usize) {
        for mode in ["on", "all", "1"] {
            let w = Rc::new(RefCell::new(World::default()));
            let peer = 1 - rank;
            run(w.clone(), peer, 2, Some("auto"), true).unwrap();
            assert!(w.borrow().waiting[peer]);
            assert_eq!(
                Err(Err::Paging(PagingError::Fp8OnPages)),
                run(w.clone(), rank, 2, Some(mode), true)
            );
            assert_eq!("Fp8OnPages", w.borrow().refused[peer].as_deref().unwrap());
            assert!(!w.borrow().waiting[peer]);
            assert!(w.borrow().connected[rank] && w.borrow().connected[peer]);
            assert!(!w.borrow().constructed[rank]);
            assert_eq!(2, w.borrow().starts);
            assert_eq!(1, w.borrow().notifications);
            assert_eq!(1, w.borrow().reports);
        }
    }

    #[test]
    fn glm_startup_refusing_rank_zero_promptly_tells_the_waiting_follower_fp8_on_pages() {
        // upstream cuda_start_test.zig:105
        refusal(0);
    }

    #[test]
    fn glm_startup_refusing_follower_promptly_tells_waiting_rank_zero_fp8_on_pages() {
        // upstream cuda_start_test.zig:110
        refusal(1);
    }

    #[test]
    fn glm_startup_valid_modes_reach_construction_with_every_other_setting_intact() {
        // upstream cuda_start_test.zig:115
        for kv8 in [false, true] {
            for mode in ["auto", "off", "0", "on", "all"] {
                if kv8 && (mode == "on" || mode == "all") {
                    continue;
                }
                let w = Rc::new(RefCell::new(World::default()));
                run(w.clone(), 0, 2, Some(mode), kv8).unwrap();
                assert!(w.borrow().connected[0]);
                assert!(w.borrow().constructed[0]);
                let s = w.borrow().settings[0].unwrap();
                assert_eq!(paging(Some(mode), 2, kv8).unwrap(), s.pages);
                assert_eq!(kv8, s.kv8);
                assert_eq!(37, s.marker);
                assert_eq!(0, w.borrow().notifications);
            }
        }
        let lone = Rc::new(RefCell::new(World::default()));
        run(lone.clone(), 0, 1, Some("all"), false).unwrap();
        assert!(lone.borrow().settings[0].unwrap().pages);
        assert_eq!(0, lone.borrow().starts);
    }

    #[test]
    fn glm_startup_construction_errors_notify_peers_and_preserve_their_actual_name() {
        // upstream cuda_start_test.zig:134
        for rank in 0..2 {
            let w = Rc::new(RefCell::new(World::default()));
            let peer = 1 - rank;
            run(w.clone(), peer, 2, Some("off"), false).unwrap();
            w.borrow_mut().fail_engine = true;
            assert_eq!(
                Err(Err::InjectedEngineFailure),
                run(w.clone(), rank, 2, Some("on"), false)
            );
            assert_eq!(
                "InjectedEngineFailure",
                w.borrow().refused[peer].as_deref().unwrap()
            );
            assert!(w.borrow().settings[rank].unwrap().pages);
            assert!(!w.borrow().waiting[peer]);
        }
    }

    #[test]
    fn glm_startup_failed_liveness_connection_never_resolves_settings_or_constructs_an_engine() {
        // upstream cuda_start_test.zig:149
        let w = Rc::new(RefCell::new(World::default()));
        w.borrow_mut().fail_start = true;
        assert_eq!(
            Err(Err::InjectedConnectFailure),
            run(w.clone(), 0, 2, Some("on"), true)
        );
        assert!(!w.borrow().constructed[0]);
        assert_eq!(0, w.borrow().notifications);
        assert_eq!(0, w.borrow().reports);
    }

    #[test]
    fn glm_startup_legacy_paging_matrix_preserves_settings_and_reports_each_rank_before_construction() {
        // upstream cuda_start_test.zig:157
        struct Case {
            raw: Option<&'static str>,
            single: bool,
            multi: bool,
            fp8_refuses: bool,
            mode: &'static str,
        }
        let cases = [
            Case { raw: None, single: false, multi: true, fp8_refuses: false, mode: "auto" },
            Case { raw: Some("auto"), single: false, multi: true, fp8_refuses: false, mode: "auto" },
            Case { raw: Some("off"), single: false, multi: false, fp8_refuses: false, mode: "off" },
            Case { raw: Some("0"), single: false, multi: false, fp8_refuses: false, mode: "off" },
            Case { raw: Some("on"), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some("1"), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some("all"), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some(""), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some("false"), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some("AUTO"), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some("00"), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some(" 0 "), single: true, multi: true, fp8_refuses: true, mode: "on" },
            Case { raw: Some("off\n\x1b[31m"), single: true, multi: true, fp8_refuses: true, mode: "on" },
        ];
        for c in cases {
            for world in 1..17usize {
                for kv8 in [false, true] {
                    let last_rank = world.min(2);
                    for rank in 0..last_rank {
                        let w = Rc::new(RefCell::new(World {
                            expected_world: world,
                            ..World::default()
                        }));
                        if kv8 && c.fp8_refuses {
                            assert_eq!(
                                Err(Err::Paging(PagingError::Fp8OnPages)),
                                run(w.clone(), rank, world, c.raw, kv8)
                            );
                            assert!(!w.borrow().constructed[rank]);
                            assert_eq!(0, w.borrow().reports);
                            assert_eq!(1, w.borrow().notifications);
                            continue;
                        }
                        let pages = !kv8 && (if world == 1 { c.single } else { c.multi });
                        run(w.clone(), rank, world, c.raw, kv8).unwrap();
                        assert_eq!(
                            Settings {
                                kv8,
                                pages,
                                marker: 37
                            },
                            w.borrow().settings[rank].unwrap()
                        );
                        assert_eq!(1, w.borrow().reports);
                        let expected = format!(
                            "glm kv selection: {}; TF_KV_PAGES={} ({}); rank {} of {}; cache {}",
                            if pages { "pool pages" } else { "window per stream" },
                            c.mode,
                            if c.raw.is_none() { "default" } else { "env" },
                            rank,
                            world,
                            if kv8 { "fp8" } else { "bf16" }
                        );
                        assert_eq!(expected, w.borrow().report);
                    }
                }
            }
        }
    }

    #[test]
    fn glm_startup_reports_use_the_passed_selection_and_never_echo_arbitrary_environment_bytes() {
        // upstream cuda_start_test.zig:203
        let raw = "\n".repeat(4096);
        let report = Report {
            text: Some(raw),
            rank: 15,
            world: 16,
            kv8: false,
            pages: false,
        };
        assert_eq!(
            "window per stream; TF_KV_PAGES=on (env); rank 15 of 16; cache bf16",
            report.to_string()
        );
    }
}
