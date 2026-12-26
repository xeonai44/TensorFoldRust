//! `TF_DSV41_ARENA` (default off): device buffers carved from a few large
//! chunks instead of one `cuMemAlloc` each.
//!
//! Port of the pure knob readers and their host tests in
//! `zig/src/families/deepseek_v41/dev_arena.zig` (166 lines): [`schedule`],
//! [`mode`] and [`Mode`]. The CUDA VMM/plain/pack arena install and
//! `applySchedule` are device-only and are not ported; callers inject the
//! environment through a `get` closure as upstream does.

/// Why a knob is refused (`BadKnob`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadKnob,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadKnob")
    }
}

impl std::error::Error for Error {}

/// `TF_CUDA_SCHED`'s value (`cuda.Context.Schedule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Auto,
    Spin,
    Yield,
    Blocking,
}

/// Upstream: `dev_arena.zig:16  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Vmm,
    Plain,
    Pack,
}

fn trim(raw: &str) -> &str {
    raw.trim_matches([' ', '\t'])
}

/// `TF_CUDA_SCHED` (unset: driver `auto`): how the host waits for the GPU;
/// host scheduling only, same launches and bits
/// (`dev_arena.zig:18  pub fn schedule`).
///
/// # Errors
/// [`Error::BadKnob`] for any word but `auto`, `spin`, `yield`, `blocking`
/// (blank trims to null).
pub fn schedule(get: &dyn Fn(&str) -> Option<String>) -> Result<Option<Schedule>, Error> {
    let Some(value) = get("TF_CUDA_SCHED") else {
        return Ok(None);
    };
    let raw = trim(&value);
    if raw.is_empty() {
        return Ok(None);
    }
    match raw {
        "auto" => Ok(Some(Schedule::Auto)),
        "spin" => Ok(Some(Schedule::Spin)),
        "yield" => Ok(Some(Schedule::Yield)),
        "blocking" => Ok(Some(Schedule::Blocking)),
        _ => Err(Error::BadKnob),
    }
}

/// `TF_DSV41_ARENA`: `0`/unset/blank off, `1`/`vmm` VMM, `plain` one
/// `cuMemAlloc` a chunk, `pack` boot's permanent buffers packed
/// (`dev_arena.zig:35  pub fn mode`).
///
/// # Errors
/// [`Error::BadKnob`] for any other word.
pub fn mode(get: &dyn Fn(&str) -> Option<String>) -> Result<Mode, Error> {
    let Some(value) = get("TF_DSV41_ARENA") else {
        return Ok(Mode::Off);
    };
    let raw = trim(&value);
    if raw.is_empty() || raw == "0" {
        return Ok(Mode::Off);
    }
    if raw == "1" || raw == "vmm" {
        return Ok(Mode::Vmm);
    }
    if raw == "plain" {
        return Ok(Mode::Plain);
    }
    if raw == "pack" {
        return Ok(Mode::Pack);
    }
    Err(Error::BadKnob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Fixture {
        v: RefCell<Option<String>>,
    }

    impl Fixture {
        fn get(&self, _: &str) -> Option<String> {
            self.v.borrow().clone()
        }
    }

    /// Upstream: dev_arena.zig:126 "TF_CUDA_SCHED reader".
    #[test]
    fn tf_cuda_sched_reader() {
        let f = Fixture {
            v: RefCell::new(None),
        };
        assert_eq!(schedule(&|n| f.get(n)).unwrap(), None);
        *f.v.borrow_mut() = Some("blocking".to_owned());
        assert_eq!(schedule(&|n| f.get(n)).unwrap(), Some(Schedule::Blocking));
        *f.v.borrow_mut() = Some(" yield ".to_owned());
        assert_eq!(schedule(&|n| f.get(n)).unwrap(), Some(Schedule::Yield));
        *f.v.borrow_mut() = Some("sleep".to_owned());
        assert_eq!(schedule(&|n| f.get(n)), Err(Error::BadKnob));
    }

    /// Upstream: dev_arena.zig:144 "TF_DSV41_ARENA reader".
    #[test]
    fn tf_dsv41_arena_reader() {
        let f = Fixture {
            v: RefCell::new(None),
        };
        for v in [None, Some("0"), Some("")] {
            *f.v.borrow_mut() = v.map(str::to_owned);
            assert_eq!(mode(&|n| f.get(n)).unwrap(), Mode::Off);
        }
        *f.v.borrow_mut() = Some("1".to_owned());
        assert_eq!(mode(&|n| f.get(n)).unwrap(), Mode::Vmm);
        *f.v.borrow_mut() = Some(" vmm ".to_owned());
        assert_eq!(mode(&|n| f.get(n)).unwrap(), Mode::Vmm);
        *f.v.borrow_mut() = Some("plain".to_owned());
        assert_eq!(mode(&|n| f.get(n)).unwrap(), Mode::Plain);
        *f.v.borrow_mut() = Some("pack".to_owned());
        assert_eq!(mode(&|n| f.get(n)).unwrap(), Mode::Pack);
        *f.v.borrow_mut() = Some("yes".to_owned());
        assert_eq!(mode(&|n| f.get(n)), Err(Error::BadKnob));
    }

    /// Port-added: `auto` and `spin` schedule words are accepted.
    #[test]
    fn port_added_auto_and_spin_schedules() {
        assert_eq!(
            schedule(&|_| Some("auto".to_owned())).unwrap(),
            Some(Schedule::Auto)
        );
        assert_eq!(
            schedule(&|_| Some("spin".to_owned())).unwrap(),
            Some(Schedule::Spin)
        );
        assert_eq!(schedule(&|_| Some("  ".to_owned())).unwrap(), None);
    }
}
