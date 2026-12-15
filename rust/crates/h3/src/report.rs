//! The CUDA H3 library's stderr reports; a test build keeps the latest line
//! for its test to check instead of printing.
//!
//! Port of `zig/src/families/h3/report.zig` (37 lines): Zig's fixed 256-byte
//! buffer and comptime format string become a locked byte buffer and
//! [`fmt::Arguments`].

use std::fmt;
use std::sync::Mutex;

/// The longest report a test keeps, as upstream's fixed buffer is.
///
/// Upstream: `report.zig:4  var kept`.
const MAX: usize = 256;

/// The latest report in a test build.
static KEPT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// One report line (no trailing newline in `args`).
///
/// Upstream: `report.zig:7  pub fn say`. A test build keeps the line; another
/// prints it to stderr, as `std.debug.print` does.
pub fn say(args: fmt::Arguments<'_>) {
    if cfg!(test) {
        let line = fmt::format(args);
        let mut kept = KEPT.lock().expect("the H3 report lock");
        kept.clear();
        kept.extend_from_slice(line.as_bytes());
        // upstream's fixed buffer holds 256 bytes; the rest is cut
        kept.truncate(MAX);
    } else {
        eprintln!("{args}");
    }
}

/// The latest report since [`clear`] (test builds only).
///
/// Upstream: `report.zig:15  pub fn latest`.
#[cfg(test)]
pub fn latest() -> String {
    String::from_utf8_lossy(&KEPT.lock().expect("the H3 report lock")).into_owned()
}

/// Upstream: `report.zig:20  pub fn clear`.
pub fn clear() {
    KEPT.lock().expect("the H3 report lock").clear();
}

/// Fails unless the latest report is `call: err`, then clears it.
///
/// Upstream: `report.zig:24  pub fn expect`.
///
/// # Panics
/// When the latest report differs, or the lock is poisoned.
#[cfg(test)]
pub fn expect(call: &str, err: impl fmt::Display) {
    assert_eq!(format!("{call}: {err}"), latest());
    clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for Zig's error set: its Display is the error name.
    #[derive(Debug)]
    enum Missing {
        MissingTensor,
    }

    impl fmt::Display for Missing {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(match self {
                Missing::MissingTensor => "MissingTensor",
            })
        }
    }

    /// Upstream: `report.zig:30  test "a test build keeps the report line
    /// instead of printing it"`.
    #[test]
    fn a_test_build_keeps_the_report_line() {
        clear();
        say(format_args!(
            "tensor {}: {}",
            "a.weight",
            Missing::MissingTensor
        ));
        expect("tensor a.weight", Missing::MissingTensor);
        assert_eq!(latest(), "");
    }
}
