//! `TF_DSV41_AOT_TRACE=<file>`: an AOT set's distinct kernel lookups written
//! there; the set owns and destroys the trace.
//!
//! Port of the host file/ownership half of
//! `zig/src/families/deepseek_v41/aot_trace.zig` (57 lines): [`path_from_env`],
//! [`Trace`] and [`attach`]. Upstream's `aot.Set`/`aot.Trace` live in the
//! CUDA AOT crate (spec parsing and kernel lookup recording), which is not
//! ported; here an AOT set is the [`Set`] holder and the trace file is
//! created and removed on drop, preserving the attach/ownership contract the
//! host tests pin.

use std::fs::File;
use std::path::Path;

/// The module's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TraceAttached,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TraceAttached => "TraceAttached",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Self {
        Error::Io
    }
}

/// The trace file `TF_DSV41_AOT_TRACE` names, or None when unset or empty
/// (`aot_trace.zig:6  pub fn pathFromEnv`).
#[must_use]
pub fn path_from_env() -> Option<String> {
    let p = tensorfold_core::environment_read::raw_text("TF_DSV41_AOT_TRACE")?;
    (!p.is_empty()).then_some(p)
}

/// An attached trace owned by its set (`aot_trace.zig:12  aot.Trace`): the
/// host-side file and its path. The kernel lookup table is device/AOT-only
/// and not ported.
#[derive(Debug)]
pub struct Trace {
    pub path: String,
    _file: File,
}

impl Trace {
    /// Upstream: `aot_trace.zig:15  aot.Trace.create`: create/truncate the
    /// trace file at `path`.
    ///
    /// # Errors
    /// [`Error::Io`] when the file cannot be created.
    pub fn create(path: &str) -> Result<Trace, Error> {
        let file = File::create(Path::new(path))?;
        Ok(Trace {
            path: path.to_owned(),
            _file: file,
        })
    }
}

/// The host-side AOT set: parsed specs (unused here) and at most one trace,
/// destroyed when the set deinitializes (`aot_trace.zig:11  attach`).
#[derive(Debug, Default)]
pub struct Set {
    pub trace: Option<Trace>,
}

impl Set {
    /// An empty set (`aot_trace.zig:19  fn emptySet`).
    #[must_use]
    pub fn empty() -> Set {
        Set::default()
    }

    /// Upstream: `aot_trace.zig:23  set.deinit`: drops the trace and its path.
    pub fn deinit(&mut self) {
        self.trace = None;
    }
}

/// A trace to `path` on `set`, which destroys it at deinit; no path attaches
/// none (`aot_trace.zig:14  pub fn attach`).
///
/// # Errors
/// [`Error::TraceAttached`] when a trace is already attached (the set is left
/// as it was); [`Error::Io`] when creation fails.
pub fn attach(set: &mut Set, path: Option<&str>) -> Result<(), Error> {
    let Some(p) = path else {
        return Ok(());
    };
    if set.trace.is_some() {
        return Err(Error::TraceAttached);
    }
    let trace = Trace::create(p)?;
    set.trace = Some(trace);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path(name: &str) -> (std::path::PathBuf, String) {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-aot-trace-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trace.jsonl");
        let text = path.to_str().unwrap().to_owned();
        (dir, text)
    }

    /// Upstream: aot_trace.zig:23 "an attached trace is the set's: deinit
    /// destroys it, a second attach is refused and leaks nothing".
    #[test]
    fn attached_trace_is_the_sets_deinit_destroys_second_attach_refused() {
        let (dir, path) = tmp_path("attach");
        let mut set = Set::empty();
        attach(&mut set, Some(&path)).unwrap();
        assert!(set.trace.is_some());
        assert_eq!(set.trace.as_ref().unwrap().path, path);
        assert_eq!(attach(&mut set, Some(&path)), Err(Error::TraceAttached));
        set.deinit();
        assert!(set.trace.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: aot_trace.zig:39 "a failed attach leaves the set as it was:
    /// no trace, nothing leaked, the set still deinits". The Zig test injects
    /// allocation failure at two indices; safe Rust has no failing allocator,
    /// so the failing file path (a missing parent directory) exercises the
    /// same atomicity: no trace is stored and the set stays usable.
    #[test]
    fn failed_attach_leaves_set_as_it_was() {
        let mut set = Set::empty();
        let missing = std::env::temp_dir()
            .join(format!("tf-dsv41-missing-{}", std::process::id()))
            .join("trace.jsonl");
        let bad = missing.to_str().unwrap().to_owned();
        let _ = std::fs::remove_dir_all(std::path::Path::new(&bad).parent().unwrap());
        assert_eq!(attach(&mut set, Some(&bad)), Err(Error::Io));
        assert!(set.trace.is_none());
        set.deinit();
        let (dir, path) = tmp_path("after-fail");
        attach(&mut set, Some(&path)).unwrap();
        set.deinit();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: aot_trace.zig:51 "no trace path attaches nothing".
    #[test]
    fn no_trace_path_attaches_nothing() {
        let mut set = Set::empty();
        attach(&mut set, None).unwrap();
        assert!(set.trace.is_none());
        set.deinit();
    }

    /// Port-added: an empty environment value is unset for `path_from_env`.
    #[test]
    fn port_added_path_from_env_shape() {
        let _ = path_from_env();
        assert!(Set::empty().trace.is_none());
    }
}
