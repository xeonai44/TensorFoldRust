//! `TF_DSV41_ROUND_GRAPH`: the decode round's launches without the host's
//! idle gap before the next window's graph.
//!
//! Port of `zig/src/families/deepseek_v41/round_graph.zig` (137 lines) and
//! both its tests. `Settings` mirrors `forward_types.zig:70 RoundGraph`.

use std::cell::OnceCell;

/// Upstream: `forward_types.zig:70  pub const RoundGraph`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub split: bool,
    pub gate: bool,
    /// Layers in the head graph (upstream default 1).
    pub head: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            split: false,
            gate: false,
            head: 1,
        }
    }
}

/// The module's refusal (upstream `error.InvalidEnvironment`).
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

/// A variable's getter (upstream's `Get`).
pub type Get<'a> = dyn Fn(&str) -> Option<String> + 'a;

/// Upstream: `round_graph.zig:10  pub fn env`.
#[must_use]
pub fn env(name: &str) -> Option<String> {
    let raw = std::env::var(name).ok()?;
    let v = raw.trim_matches([' ', '\t']);
    if v.is_empty() {
        None
    } else {
        Some(v.to_string())
    }
}

/// `TF_DSV41_ROUND_GRAPH = 0 | 1 | words from {split, gate} (comma
/// separated); TF_DSV41_ROUND_GRAPH_HEAD = layers >= 1`.
///
/// Upstream: `round_graph.zig:16  pub fn settings`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed switch or head count.
pub fn settings(get: &Get<'_>) -> Result<Settings, Error> {
    let mut s = Settings::default();
    let raw = get("TF_DSV41_ROUND_GRAPH");
    let bits = tensorfold_core::environment_read::value::<u64>(
        "TF_DSV41_ROUND_GRAPH",
        raw.as_deref(),
        0,
    )?;
    s.split = bits & 1 != 0;
    s.gate = bits & 2 != 0;
    let head_raw = get("TF_DSV41_ROUND_GRAPH_HEAD");
    s.head = tensorfold_core::environment_read::value::<u32>(
        "TF_DSV41_ROUND_GRAPH_HEAD",
        head_raw.as_deref(),
        s.head,
    )?;
    Ok(s)
}

thread_local! {
    static CACHED: OnceCell<Settings> = const { OnceCell::new() };
}

/// The process's settings (read once; every rank reads the same
/// environment).
///
/// Upstream: `round_graph.zig:34  pub fn current`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed switch or head count.
pub fn current() -> Result<Settings, Error> {
    CACHED.with(|cell| {
        if let Some(s) = cell.get() {
            return Ok(*s);
        }
        let s = settings(&|name| env(name))?;
        let _ = cell.set(s);
        Ok(s)
    })
}

/// Where a window's program splits: the first call of layer `head`, moved to
/// one with no side stream open; null: none.
///
/// Upstream: `round_graph.zig:44  pub fn splitAt`.
#[must_use]
pub fn split_at(cs: &[crate::block_calls::Call<'_>], head: u32) -> Option<usize> {
    let mut layer: u32 = 0;
    let mut side = false;
    let mut dfr = false;
    let mut due = false;
    for (i, c) in cs.iter().enumerate() {
        if c.begin == crate::block_calls::Begin::Layer {
            layer += 1;
            if layer == head {
                due = true;
            }
        }
        if due && !side && !dfr {
            return if i == 0 { None } else { Some(i) };
        }
        if c.join {
            side = false;
        }
        if c.fork {
            side = true;
        }
        if c.defer_join {
            dfr = false;
        }
        if c.defer_side {
            dfr = true;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Begin, Call};
    use std::cell::RefCell;

    /// Mirrors `round_graph.zig:58 test "the knob's words"`.
    #[test]
    fn round_graph_the_knobs_words() {
        let v: RefCell<Option<&str>> = RefCell::new(None);
        let h: RefCell<Option<&str>> = RefCell::new(None);
        let get = |name: &str| -> Option<String> {
            let slot = if name == "TF_DSV41_ROUND_GRAPH" {
                &v
            } else {
                &h
            };
            slot.borrow().map(str::to_string)
        };
        assert_eq!(settings(&get), Ok(Settings::default()));
        *v.borrow_mut() = Some("1");
        assert_eq!(
            settings(&get),
            Ok(Settings {
                split: true,
                gate: true,
                head: 1
            })
        );
        *v.borrow_mut() = Some("gate");
        assert_eq!(
            settings(&get),
            Ok(Settings {
                split: false,
                gate: true,
                head: 1
            })
        );
        *v.borrow_mut() = Some("split, gate");
        *h.borrow_mut() = Some("3");
        assert_eq!(
            settings(&get),
            Ok(Settings {
                split: true,
                gate: true,
                head: 3
            })
        );
        *v.borrow_mut() = Some("0");
        *h.borrow_mut() = None;
        assert_eq!(settings(&get), Ok(Settings::default()));
        *v.borrow_mut() = Some("chain");
        assert_eq!(settings(&get), Err(Error::InvalidEnvironment));
        *v.borrow_mut() = Some("1");
        *h.borrow_mut() = Some("0");
        assert_eq!(settings(&get), Err(Error::InvalidEnvironment));
    }

    fn call(
        begin: Begin,
        fork: bool,
        join: bool,
        defer_side: bool,
        defer_join: bool,
    ) -> Call<'static> {
        Call {
            triton: false,
            name: "x.y",
            args: &[],
            begin,
            fork,
            join,
            side: fork,
            defer_side,
            defer_join,
            ..Call::default()
        }
    }

    /// Mirrors `round_graph.zig:84 test "the split: the head's layers, never
    /// inside an open side or deferred fork"`.
    #[test]
    fn round_graph_the_split_waits_for_open_side_and_deferred_forks() {
        // layer 0: 0..2, layer 1: 3..6 (its side fork 3 joined at 5), layer 2: 7..
        let cs = [
            call(Begin::Window, false, false, false, false),
            call(Begin::None, false, false, false, false),
            call(Begin::None, false, false, false, false),
            call(Begin::Layer, false, false, false, false),
            call(Begin::None, true, false, false, false),
            call(Begin::None, false, true, false, false),
            call(Begin::None, false, false, false, false),
            call(Begin::Layer, false, false, false, false),
            call(Begin::None, false, false, false, false),
        ];
        assert_eq!(split_at(&cs, 1), Some(3));
        assert_eq!(split_at(&cs, 2), Some(7));
        assert_eq!(split_at(&cs, 3), None);
        // a side fork opened in layer 0 and joined in layer 1: the split waits
        // for its join
        let mut c2 = cs;
        c2[2] = call(Begin::None, true, false, false, false);
        c2[3] = call(Begin::Layer, false, false, false, false);
        c2[4] = call(Begin::None, false, true, false, false);
        assert_eq!(split_at(&c2, 1), Some(5));
        // the deferred mHC stream likewise
        let mut c3 = cs;
        c3[1] = call(Begin::None, false, false, true, false);
        c3[3] = call(Begin::Layer, false, false, false, false);
        c3[6] = call(Begin::None, false, false, false, true);
        assert_eq!(split_at(&c3, 1), Some(7));
        // a join and a fork on one call (the join first, as runner.issue): open
        // after it, until layer 1's join at 5
        let mut c4 = cs;
        c4[2] = call(Begin::None, true, true, false, false);
        assert_eq!(split_at(&c4, 1), Some(6));
    }
}
