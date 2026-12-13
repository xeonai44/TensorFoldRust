//! Expected checkpoint diagnostics are counted narrowly; every other error
//! still fails the dedicated test runner.
//!
//! Port of `zig/src/vision/qwen_cuda_weights_logs.zig` (26 lines). Zig's
//! comptime log shim becomes explicit functions: the level and scope are
//! arguments and the format text is matched as written. The globals are
//! atomics because Rust tests run in parallel.

use std::sync::atomic::{AtomicUsize, Ordering};

static COUNT: AtomicUsize = AtomicUsize::new(0);
static UNEXPECTED: AtomicUsize = AtomicUsize::new(0);

/// The log levels the shim passes through.
///
/// Upstream: `std.log.Level`, its `level` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Err,
    Warn,
    Info,
    Debug,
}

/// The diagnostics the Qwen vision weights loader expects.
///
/// Upstream: `qwen_cuda_weights_logs.zig:9  const known`.
pub const KNOWN: &[&str] = &[
    "checkpoint has no tensor {s}",
    "{s}: {t} {any}, expected {t} {any}",
    "unused checkpoint tensor {s}",
    "{s}: not a ModelOpt {t} vision linear of the tower's shape",
];

/// Whether an error-level line is one the loader expects.
pub fn known(scope: &str, format: &str) -> bool {
    scope == "default" && KNOWN.contains(&format)
}

/// Prints a line; an error-level line is counted first, and counted as
/// unexpected when its format is not known.
///
/// Upstream: `qwen_cuda_weights_logs.zig:6  pub fn log`.
pub fn log(level: Level, scope: &str, format: &str, message: &str) {
    if level == Level::Err {
        COUNT.fetch_add(1, Ordering::Relaxed);
        if !known(scope, format) {
            UNEXPECTED.fetch_add(1, Ordering::Relaxed);
        }
    }
    eprintln!("{message}");
}

/// Takes the counts, resets them, and checks them.
///
/// Upstream: `qwen_cuda_weights_logs.zig:18  pub fn expect`.
///
/// # Errors
/// The expected count differs, or an unexpected diagnostic was logged.
pub fn expect(want: usize) -> Result<(), String> {
    let got = COUNT.swap(0, Ordering::Relaxed);
    let other = UNEXPECTED.swap(0, Ordering::Relaxed);
    if got != want {
        return Err(format!("expected {want} diagnostics, got {got}"));
    }
    if other != 0 {
        return Err(format!("{other} unexpected diagnostics"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the narrow counting, the scope
    /// rule and the reset. It is the only test touching the globals.
    #[test]
    fn known_diagnostics_are_counted_narrowly() {
        assert!(known("default", "checkpoint has no tensor {s}"));
        assert!(!known("other", "checkpoint has no tensor {s}"));
        assert!(!known("default", "something else"));

        log(
            Level::Err,
            "default",
            "checkpoint has no tensor {s}",
            "checkpoint has no tensor w",
        );
        log(Level::Err, "default", "something else", "something else");
        log(Level::Warn, "default", "anything", "anything");
        // Two errors were counted, one unexpected: the count matches but the
        // run still fails, and the counts are reset either way.
        assert!(expect(2).is_err());
        assert!(expect(0).is_ok());

        log(
            Level::Err,
            "default",
            "unused checkpoint tensor {s}",
            "unused checkpoint tensor w",
        );
        assert!(expect(1).is_ok());
        assert!(expect(0).is_ok());
    }
}
