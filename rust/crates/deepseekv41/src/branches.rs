//! TF_DSV41_BRANCHES / TF_DSV41_MHC_DEFER: side-stream call-list validation
//! and the host metadata the prefill/decode emitters' branch walks check.
//!
//! Host subset of `zig/src/families/deepseek_v41/branches.zig` (204 lines):
//! [`Prio`], [`Settings`], the environment readers (`settings_of`,
//! `mhc_defer`, `defer_at`, `coef_late`, `defer_at_rows`), [`shared`] and
//! [`shared_deferred`] with their [`roles`] helper. The device half
//! (`Branches`, `sideOf`, `sideWithMarks`, `install`, `closeFn`,
//! `hooks_table`) needs the unported CUDA driver streams/events/runner and
//! stays a device blocker. `branches_test.zig:10` drives the unported decode
//! emitter (`block.emit`), so its host observation is represented by
//! port-added call-list walks here.
//!
//! Labelled adaptations: upstream's `std.StringHashMapUnmanaged` /
//! `StringArrayHashMapUnmanaged` become `HashMap`/`HashSet` and an ordered
//! `Vec`; returned roles borrow the call list (`&'a str`) instead of a copied
//! allocator slice.

use std::collections::{HashMap, HashSet};

use crate::block_calls::{Arg, Call, Role};
use crate::serve_knobs::{Error as KnobError, Get};

/// `run.Runner.max_marks` (`run.zig:97`): the mark slots a side stream has.
pub const MAX_MARKS: usize = 8;

/// Upstream: `branches.zig:12  pub const Prio`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prio {
    Main,
    Side,
    Equal,
}

impl Prio {
    fn from_index(n: u64) -> Result<Prio, KnobError> {
        match n {
            0 => Ok(Prio::Main),
            1 => Ok(Prio::Side),
            2 => Ok(Prio::Equal),
            _ => Err(KnobError::InvalidEnvironment),
        }
    }
}

/// Upstream: `branches.zig:15  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub on: bool,
    pub rows: i64,
    pub prio: Prio,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            on: false,
            rows: 64,
            prio: Prio::Main,
        }
    }
}

fn value<T: tensorfold_core::environment_read::Plain>(
    get: &Get<'_>,
    name: &str,
    default: T,
) -> Result<T, KnobError> {
    let raw = get(name);
    Ok(tensorfold_core::environment_read::value::<T>(
        name,
        raw.as_deref(),
        default,
    )?)
}

/// `branches.settings` (`branches.zig:26`): TF_DSV41_BRANCHES,
/// _ROWS (1..4096, default 64) and _PRIO (main | side | equal).
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for a malformed value.
pub fn settings_of(get: &Get<'_>) -> Result<Settings, KnobError> {
    Ok(Settings {
        on: value(get, "TF_DSV41_BRANCHES", false)?,
        rows: value::<u32>(get, "TF_DSV41_BRANCHES_ROWS", 64)? as i64,
        prio: Prio::from_index(
            tensorfold_core::environment_read::value::<u32>(
                "TF_DSV41_BRANCHES_PRIO",
                get("TF_DSV41_BRANCHES_PRIO").as_deref(),
                0,
            )? as u64,
        )?,
    })
}

/// TF_DSV41_MHC_DEFER: on unless unset / 0 (`branches.zig:61  mhcDefer`).
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for a malformed value.
pub fn mhc_defer(get: &Get<'_>) -> Result<bool, KnobError> {
    value(get, "TF_DSV41_MHC_DEFER", false)
}

/// TF_DSV41_MHC_DEFER_AT: `exchange` holds each deferred launch to the next
/// exchange; unset / 0 / off: after site (`branches.zig:66  deferAt`).
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for a malformed value.
pub fn defer_at(v: Option<&str>) -> Result<bool, KnobError> {
    Ok(tensorfold_core::environment_read::value::<bool>(
        "TF_DSV41_MHC_DEFER_AT",
        v,
        false,
    )?)
}

/// TF_DSV41_COEF_LATE (ours, default off; needs MHC_DEFER): block.Options.coef_late
/// (`branches.zig:71  coefLate`).
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for a malformed value.
pub fn coef_late(get: &Get<'_>) -> Result<bool, KnobError> {
    value(get, "TF_DSV41_COEF_LATE", false)
}

/// TF_DSV41_MHC_DEFER_AT_ROWS: hold only in programs of at most this many rows
/// (0-64); unset / 0: every program (`branches.zig:76  deferAtRows`).
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for a malformed value.
pub fn defer_at_rows(get: &Get<'_>) -> Result<i64, KnobError> {
    Ok(value::<u64>(get, "TF_DSV41_MHC_DEFER_AT_ROWS", 0)? as i64)
}

/// What a call-list branch check refuses (`branches.zig`'s inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    JoinWithoutFork,
    WaitWithoutMark,
    SideOutsideFork,
    OpenFork,
    DeferredTwice,
}

impl Error {
    /// The upstream error's name.
    pub fn name(self) -> &'static str {
        match self {
            Error::JoinWithoutFork => "JoinWithoutFork",
            Error::WaitWithoutMark => "WaitWithoutMark",
            Error::SideOutsideFork => "SideOutsideFork",
            Error::OpenFork => "OpenFork",
            Error::DeferredTwice => "DeferredTwice",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn roles_side<'a>(
    arg: Arg<'a>,
    mine: &mut HashMap<&'a str, u32>,
    val: u32,
    other: &HashMap<&'a str, u32>,
    out: &mut Vec<&'a str>,
) {
    match arg {
        Arg::T(t) | Arg::OpaqueTable(t) => {
            if let Role::Buf(b) = t.role {
                mine.insert(b, val);
                if other.contains_key(b) && !out.contains(&b) {
                    out.push(b);
                }
            }
        }
        Arg::List(items) => {
            for y in items {
                roles_side(*y, mine, val, other, out);
            }
        }
        _ => {}
    }
}

/// Roles both streams touch inside one fork region of `cs`, weights left out;
/// also checks the fork / join marks (`branches.zig:107  shared`).
///
/// # Errors
/// The first structural mark/fork violation, in call order.
pub fn shared<'a>(cs: &[Call<'a>]) -> Result<Vec<&'a str>, Error> {
    let mut main_t: HashMap<&'a str, u32> = HashMap::new();
    let mut side_t: HashMap<&'a str, u32> = HashMap::new();
    let mut out: Vec<&'a str> = Vec::new();
    let mut marks: [Option<u32>; MAX_MARKS] = [None; MAX_MARKS];
    let mut seq: u32 = 0;
    let mut open = false;
    for c in cs {
        if c.join {
            if !open {
                return Err(Error::JoinWithoutFork);
            }
            open = false;
            side_t.clear();
            marks = [None; MAX_MARKS];
        }
        if c.wait > 0 {
            let w = usize::from(c.wait);
            if !open || c.side || w > marks.len() {
                return Err(Error::WaitWithoutMark);
            }
            let at = marks[w - 1].ok_or(Error::WaitWithoutMark)?;
            side_t.retain(|_, v| *v > at);
        }
        if c.fork {
            open = true;
            main_t.clear();
        }
        if c.side && !open {
            return Err(Error::SideOutsideFork);
        }
        if c.side {
            seq += 1;
            for x in c.args {
                roles_side(x.arg, &mut side_t, seq, &main_t, &mut out);
            }
            if c.mark > 0 {
                let m = usize::from(c.mark);
                if m > marks.len() {
                    return Err(Error::WaitWithoutMark);
                }
                marks[m - 1] = Some(seq);
            }
        } else {
            for x in c.args {
                roles_side(x.arg, &mut main_t, 0, &side_t, &mut out);
            }
        }
    }
    if open {
        return Err(Error::OpenFork);
    }
    Ok(out)
}

fn roles_deferred<'a>(
    arg: Arg<'a>,
    mine: &mut HashSet<&'a str>,
    other: &HashSet<&'a str>,
    out: &mut Vec<&'a str>,
) {
    match arg {
        Arg::T(t) | Arg::OpaqueTable(t) => {
            if let Role::Buf(b) = t.role {
                mine.insert(b);
                if other.contains(b) && !out.contains(&b) {
                    out.push(b);
                }
            }
        }
        Arg::List(items) => {
            for y in items {
                roles_deferred(*y, mine, other, out);
            }
        }
        _ => {}
    }
}

/// Roles the deferred coefficient launches share with main before their join
/// (MHC_DEFER); checks the marks' structure (`branches.zig:152  sharedDeferred`).
///
/// # Errors
/// The first structural deferred-stream violation.
pub fn shared_deferred<'a>(cs: &[Call<'a>]) -> Result<Vec<&'a str>, Error> {
    let mut main_t: HashSet<&'a str> = HashSet::new();
    let mut side_t: HashSet<&'a str> = HashSet::new();
    let mut out: Vec<&'a str> = Vec::new();
    let mut open = false;
    for c in cs {
        if c.defer_join {
            if !open {
                return Err(Error::JoinWithoutFork);
            }
            open = false;
            side_t.clear();
        }
        if c.defer_side {
            if open {
                return Err(Error::DeferredTwice);
            }
            open = true;
            main_t.clear();
        }
        let (mine, other) = if c.defer_side {
            (&mut side_t, &main_t)
        } else {
            (&mut main_t, &side_t)
        };
        for x in c.args {
            roles_deferred(x.arg, mine, other, &mut out);
        }
    }
    if open {
        return Err(Error::OpenFork);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Dt, Named, Tensor};

    fn table<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn tensor<'a>(role: &'a str) -> Arg<'a> {
        Arg::T(Tensor {
            role: Role::Buf(role),
            dt: Dt::Bf16,
            shape: &[],
            stride: &[],
            offset: 0,
        })
    }

    /// Port-added: fork/join/mark/wait validation and shared-role ordering
    /// (`branches.zig:107`), the same structural observation the emitter's
    /// prefill walks (`pfovl_test.zig`, `pftbo_test.zig`) make without the
    /// unported emitter.
    #[test]
    fn shared_reports_roles_both_streams_touch_in_a_fork_region() {
        let a = [Named { name: "x", arg: tensor("w.a") }];
        let b = [Named { name: "x", arg: tensor("w.b") }];
        let s = [Named { name: "x", arg: tensor("L.part") }];
        let s2 = [Named { name: "x", arg: tensor("w.b") }];
        let main_part = [Named { name: "x", arg: tensor("L.part") }];
        let f = Call {
            fork: true,
            args: &a,
            ..Call::default()
        };
        let main_touch = Call {
            args: &b,
            ..Call::default()
        };
        let side_touch = Call {
            side: true,
            args: &s,
            ..Call::default()
        };
        let side_other = Call {
            side: true,
            args: &s2,
            ..Call::default()
        };
        let join = Call {
            join: true,
            ..Call::default()
        };
        let part_call = Call {
            args: &main_part,
            ..Call::default()
        };
        let cs = [f, main_touch, part_call, side_touch, side_other, join];
        assert_eq!(shared(&cs).unwrap(), vec!["L.part", "w.b"]);
    }

    /// Port-added: every structural refusal of `shared` (`branches.zig:107`):
    /// join without fork, wait without mark/on a side call/past the mark
    /// count, side outside a fork, an open fork at the end; marks record and
    /// waits clear stale side touches.
    #[test]
    fn shared_checks_fork_marks_and_waits() {
        let join = Call {
            join: true,
            ..Call::default()
        };
        assert_eq!(shared(&[join]), Err(Error::JoinWithoutFork));
        let wait = Call {
            wait: 1,
            ..Call::default()
        };
        assert_eq!(shared(&[wait]), Err(Error::WaitWithoutMark));
        let side = Call {
            side: true,
            ..Call::default()
        };
        assert_eq!(shared(&[side]), Err(Error::SideOutsideFork));
        let fork = Call {
            fork: true,
            ..Call::default()
        };
        assert_eq!(shared(&[fork]), Err(Error::OpenFork));
        let fork_wait_side = Call {
            side: true,
            wait: 1,
            ..Call::default()
        };
        assert_eq!(
            shared(&[fork, fork_wait_side]),
            Err(Error::WaitWithoutMark)
        );
        let mark_nine = Call {
            side: true,
            mark: 9,
            ..Call::default()
        };
        assert_eq!(shared(&[fork, mark_nine]), Err(Error::WaitWithoutMark));
        let wait_nine = Call {
            wait: 9,
            ..Call::default()
        };
        assert_eq!(shared(&[fork, wait_nine]), Err(Error::WaitWithoutMark));
        // a side mark then a main wait past it: side roles are cleared before
        // the next main touch, so a role read afterwards is not reported.
        let a = [Named { name: "x", arg: tensor("L.x") }];
        let side_mark = Call {
            side: true,
            mark: 1,
            args: &a,
            ..Call::default()
        };
        let main_wait = Call {
            wait: 1,
            args: &a,
            ..Call::default()
        };
        let cs = [fork, side_mark, main_wait, join];
        assert!(shared(&cs).unwrap().is_empty());
        let x = [Named { name: "x", arg: tensor("L.part") }];
        let side_mark_x = Call {
            side: true,
            mark: 1,
            args: &x,
            ..Call::default()
        };
        let main_x = Call {
            args: &x,
            ..Call::default()
        };
        let cs = [fork, side_mark_x, main_x, join];
        assert_eq!(shared(&cs).unwrap(), vec!["L.part"]);
    }

    /// Port-added: deferred coefficient stream structure
    /// (`branches.zig:152`): one pending set at a time, joins, open refusal,
    /// and roles shared before the join.
    #[test]
    fn shared_deferred_checks_the_deferred_stream() {
        let a = [Named { name: "x", arg: tensor("L.coef") }];
        let b = [Named { name: "x", arg: tensor("w.in") }];
        let join = Call {
            defer_join: true,
            ..Call::default()
        };
        assert_eq!(
            shared_deferred(&[join]),
            Err(Error::JoinWithoutFork)
        );
        let side = Call {
            defer_side: true,
            args: &a,
            ..Call::default()
        };
        assert_eq!(shared_deferred(&[side]), Err(Error::OpenFork));
        assert_eq!(
            shared_deferred(&[side, side]),
            Err(Error::DeferredTwice)
        );
        let main_in = Call {
            args: &b,
            ..Call::default()
        };
        let side_in = Call {
            defer_side: true,
            args: &b,
            ..Call::default()
        };
        let cs = [side_in, main_in, join];
        assert_eq!(shared_deferred(&cs).unwrap(), vec!["w.in"]);
        assert!(shared_deferred(&[side, join]).unwrap().is_empty());
    }

    /// Mirrors the host assertions of the knob readers in `branches.zig`
    /// (`settings`/`mhcDefer`/`deferAt`/`coefLate`/`deferAtRows`) against the
    /// DeepSeek environment rules: defaults, valid forms, malformed refusals.
    #[test]
    fn branch_knob_readers_validate_against_the_deepseek_rules() {
        assert_eq!(settings_of(&table(&[])), Ok(Settings::default()));
        let on = [
            ("TF_DSV41_BRANCHES", "streams"),
            ("TF_DSV41_BRANCHES_ROWS", "512"),
            ("TF_DSV41_BRANCHES_PRIO", "equal"),
        ];
        assert_eq!(
            settings_of(&table(&on)),
            Ok(Settings {
                on: true,
                rows: 512,
                prio: Prio::Equal
            })
        );
        let side = [
            ("TF_DSV41_BRANCHES", "1"),
            ("TF_DSV41_BRANCHES_PRIO", "side"),
        ];
        assert_eq!(settings_of(&table(&side)).unwrap().prio, Prio::Side);
        assert_eq!(
            settings_of(&table(&[("TF_DSV41_BRANCHES_ROWS", "0")])),
            Err(KnobError::InvalidEnvironment)
        );
        assert_eq!(
            settings_of(&table(&[("TF_DSV41_BRANCHES_ROWS", "4097")])),
            Err(KnobError::InvalidEnvironment)
        );
        assert_eq!(
            settings_of(&table(&[("TF_DSV41_BRANCHES_PRIO", "high")])),
            Err(KnobError::InvalidEnvironment)
        );
        assert_eq!(mhc_defer(&table(&[])), Ok(false));
        assert_eq!(
            mhc_defer(&table(&[("TF_DSV41_MHC_DEFER", "1")])),
            Ok(true)
        );
        assert_eq!(defer_at(None), Ok(false));
        assert_eq!(defer_at(Some("exchange")), Ok(true));
        assert_eq!(defer_at(Some("0")), Ok(false));
        assert_eq!(defer_at(Some("2")), Err(KnobError::InvalidEnvironment));
        assert_eq!(coef_late(&table(&[])), Ok(false));
        assert_eq!(
            coef_late(&table(&[("TF_DSV41_COEF_LATE", "1")])),
            Ok(true)
        );
        assert_eq!(defer_at_rows(&table(&[])), Ok(0));
        assert_eq!(
            defer_at_rows(&table(&[("TF_DSV41_MHC_DEFER_AT_ROWS", "64")])),
            Ok(64)
        );
        assert_eq!(
            defer_at_rows(&table(&[("TF_DSV41_MHC_DEFER_AT_ROWS", "65")])),
            Err(KnobError::InvalidEnvironment)
        );
    }
}
