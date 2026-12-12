//! Target verification width is independent of the unchanged masked drafter
//! block and its selected tree.
//!
//! Port of `zig/src/native/qwen27_window.zig` (155 lines).

/// Rows the narrow window keeps.
pub const CAPACITY: u32 = 64;

/// The tree's draft nodes for a window (the copy flag is kept for upstream's
/// shape; rows are the same either way).
///
/// Upstream: `qwen27_window.zig:4  pub fn nodes`.
pub fn nodes(window: u32, _copies: bool) -> u32 {
    window.saturating_sub(1).min(CAPACITY - 1)
}

/// A lone stream prices its full tree; shared grants and zero-grant pauses
/// keep their existing limits.
///
/// Upstream: `qwen27_window.zig:8  pub fn proposal`.
pub fn proposal(window: u32, copies: bool, granted: u32, room: u32, lone: bool) -> u32 {
    if granted == 0 || room < 2 {
        return 0;
    }
    let cap = if lone {
        nodes(window, copies)
    } else {
        granted.min(if copies { 15 } else { 31 })
    };
    cap.min(window.saturating_sub(1)).min(room - 1)
}

/// Whether copy drafts are on: the fallback is the wide tensor window.
///
/// Upstream: `qwen27_window.zig:13  pub fn copyPolicy`.
///
/// # Errors
/// [`Error::BadQwenCopies`] for text other than `0` or `1`.
pub fn copy_policy(tensor_units: bool, window: u32, value: Option<&str>) -> Result<bool, Error> {
    flag(value, tensor_units && window > 16, Error::BadQwenCopies)
}

/// The narrow window's row count.
///
/// Upstream: `qwen27_window.zig:16  pub fn rows`.
pub fn rows(_tensor_units: bool) -> u32 {
    16
}

/// Both projection paths admit explicit wider windows with their measured
/// costs.
///
/// Upstream: `qwen27_window.zig:21  pub fn requested`.
///
/// # Errors
/// [`Error::BadQwenWindow`] for text that is not 16, 32 or 64.
pub fn requested(tensor_units: bool, value: Option<&str>) -> Result<u32, Error> {
    let Some(v) = value else {
        return Ok(rows(tensor_units));
    };
    let n: u32 = v.parse().map_err(|_| Error::BadQwenWindow)?;
    if n == 16 || n == 32 || n == 64 {
        Ok(n)
    } else {
        Err(Error::BadQwenWindow)
    }
}

fn flag(value: Option<&str>, fallback: bool, bad: Error) -> Result<bool, Error> {
    let Some(v) = value else {
        return Ok(fallback);
    };
    if v == "0" {
        return Ok(false);
    }
    if v == "1" {
        return Ok(true);
    }
    Err(bad)
}

/// The narrow tensor window keeps the lone greedy copy tail; shared and
/// sampled rounds still use lanes.
///
/// Upstream: `qwen27_window.zig:58  pub fn serial`.
///
/// # Errors
/// [`Error::BadQwenLanes`] for text other than `0` or `1`.
pub fn serial(tensor_units: bool, window: u32, value: Option<&str>) -> Result<bool, Error> {
    Ok(!flag(
        value,
        !(tensor_units && window == 16),
        Error::BadQwenLanes,
    )?)
}

/// [`serial`] at the narrow window.
///
/// Upstream: `qwen27_window.zig:61  pub fn serialPolicy`.
///
/// # Errors
/// [`Error::BadQwenLanes`] for text other than `0` or `1`.
pub fn serial_policy(tensor_units: bool, value: Option<&str>) -> Result<bool, Error> {
    serial(tensor_units, 16, value)
}

/// The narrow tensor-unit serial path uses its existing verify tail for
/// dependent picks.
///
/// Upstream: `qwen27_window.zig:65  pub fn serialTail`.
pub fn serial_tail(tensor_units: bool, window: u32) -> bool {
    tensor_units && window == 16
}

/// The default narrow tensor stream requires a long suffix; explicit serial
/// overrides retain their copy policy.
///
/// Upstream: `qwen27_window.zig:69  pub fn serialCopyMatch`.
pub fn serial_copy_match(tensor_units: bool, window: u32, lanes_value: Option<&str>) -> i64 {
    if tensor_units && window == 16 && lanes_value.is_none() {
        24
    } else {
        5
    }
}

/// The window's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadQwenWindow,
    BadQwenCopies,
    BadQwenLanes,
}

impl Error {
    /// The startup variable's message.
    pub fn message(self) -> &'static str {
        match self {
            Error::BadQwenWindow => "TF_QWEN27_WINDOW must be 16, 32 or 64",
            Error::BadQwenCopies => "TF_QWEN27_COPIES must be 0 or 1",
            Error::BadQwenLanes => "TF_QWEN27_LANES must be 0 or 1",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Error {}

/// The startup message of a refusal (upstream's `?[]const u8`; this closed set
/// always has one).
///
/// Upstream: `qwen27_window.zig:78  pub fn problem`.
pub fn problem(err: Error) -> Option<&'static str> {
    Some(err.message())
}

/// The startup line: the lone loop's effective width beside the lane policy.
///
/// Upstream: `qwen27_window.zig:100  pub fn describe` (which writes into a
/// caller buffer; the port returns the owned line).
pub fn describe(serial_loop: bool, window: u32, drafting: bool, copies: bool) -> String {
    format!(
        "lone loop={} width={}; lane window={window}, lane copies={}",
        if !drafting {
            "plain"
        } else if serial_loop {
            "serial"
        } else {
            "lanes"
        },
        if !drafting {
            1
        } else if serial_loop {
            16
        } else {
            window
        },
        if copies { "on" } else { "off" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors qwen27_window.zig:26: both device classes retain narrow
    /// defaults and admit explicit wide windows.
    #[test]
    fn both_device_classes_retain_narrow_defaults() {
        assert_eq!(requested(false, None), Ok(16));
        assert_eq!(requested(false, Some("32")), Ok(32));
        assert_eq!(requested(false, Some("64")), Ok(64));
        assert_eq!(requested(true, None), Ok(16));
        assert_eq!(requested(false, Some("48")), Err(Error::BadQwenWindow));
        assert_eq!(requested(true, Some("64")), Ok(64));
        assert!(rows(false) <= CAPACITY && rows(true) <= CAPACITY);
    }

    /// Mirrors qwen27_window.zig:35: head plus copies matches the 64-row serial
    /// layout without enlarging the masked block.
    #[test]
    fn head_plus_copies_matches_the_serial_layout() {
        assert_eq!(nodes(64, false), 63);
        assert_eq!(nodes(32, false), 31);
        assert_eq!(nodes(64, true), 63);
        assert_eq!(nodes(32, true), 31);
        assert_eq!(nodes(16, false), 15);
        assert_eq!(nodes(16, true), 15);
    }

    /// Mirrors qwen27_window.zig:44: copies remain off until explicitly
    /// requested.
    #[test]
    fn copies_remain_off_until_requested() {
        assert!(!copy_policy(false, 16, None).expect("off"));
        assert!(!copy_policy(true, 16, None).expect("off"));
        assert!(!copy_policy(false, 16, Some("0")).expect("off"));
        assert!(copy_policy(true, 16, Some("1")).expect("on"));
    }

    /// Mirrors qwen27_window.zig:72: only the narrow tensor serial driver fuses
    /// its dependent picks.
    #[test]
    fn only_the_narrow_tensor_serial_driver_fuses() {
        for width in [16u32, 32, 64] {
            assert_eq!(serial_tail(true, width), width == 16);
            assert!(!serial_tail(false, width));
        }
    }

    /// Mirrors qwen27_window.zig:86: unknown switches refuse by their startup
    /// variable names.
    #[test]
    fn unknown_switches_refuse_by_variable_name() {
        for v in ["true", "on", "yes", "", "2"] {
            assert_eq!(copy_policy(false, 16, Some(v)), Err(Error::BadQwenCopies));
            assert_eq!(serial_policy(false, Some(v)), Err(Error::BadQwenLanes));
        }
        assert_eq!(
            problem(Error::BadQwenCopies),
            Some("TF_QWEN27_COPIES must be 0 or 1")
        );
        assert!(
            problem(Error::BadQwenWindow)
                .expect("a message")
                .starts_with("TF_QWEN27_WINDOW")
        );
        assert!(
            problem(Error::BadQwenLanes)
                .expect("a message")
                .starts_with("TF_QWEN27_LANES")
        );
        assert!(serial_policy(true, None).expect("on"));
        assert!(!serial_policy(false, None).expect("off"));
        assert!(serial_policy(false, Some("0")).expect("on"));
        assert!(!serial_policy(true, Some("1")).expect("off"));
    }

    /// Mirrors qwen27_window.zig:108: startup reports the effective lone width
    /// beside the lane policy.
    #[test]
    fn startup_reports_the_lone_width_beside_the_lane_policy() {
        assert_eq!(
            describe(true, 64, true, true),
            "lone loop=serial width=16; lane window=64, lane copies=on"
        );
        assert_eq!(
            describe(false, 32, true, false),
            "lone loop=lanes width=32; lane window=32, lane copies=off"
        );
        assert_eq!(
            describe(serial(true, 16, None).expect("serial"), 16, true, false),
            "lone loop=serial width=16; lane window=16, lane copies=off"
        );
        assert!(describe(false, 64, false, false).starts_with("lone loop=plain width=1;"));
    }

    /// Mirrors qwen27_window.zig:116: default lone copies return only on the
    /// narrow tensor window.
    #[test]
    fn default_lone_copies_return_only_on_the_narrow_tensor_window() {
        assert!(serial(true, 16, None).expect("serial"));
        assert!(!copy_policy(true, 16, None).expect("no copies"));
        for width in [16u32, 32, 64] {
            assert_eq!(serial(true, width, None).expect("serial"), width == 16);
            assert!(!serial(false, width, None).expect("lanes"));
            assert!(!serial(true, width, Some("1")).expect("lanes"));
            assert!(serial(true, width, Some("0")).expect("serial"));
            assert_eq!(serial(true, width, Some("on")), Err(Error::BadQwenLanes));
        }
    }

    /// Mirrors qwen27_window.zig:128: preserve each device class's qualified
    /// default and checked copy overrides.
    #[test]
    fn device_class_defaults_and_copy_overrides_are_preserved() {
        for units in [false, true] {
            for width in [16u32, 32, 64] {
                assert_eq!(
                    copy_policy(units, width, None).expect("a policy"),
                    units && width > 16
                );
                assert!(!copy_policy(units, width, Some("0")).expect("off"));
                assert!(copy_policy(units, width, Some("1")).expect("on"));
                assert_eq!(
                    copy_policy(units, width, Some("on")),
                    Err(Error::BadQwenCopies)
                );
            }
        }
        assert_eq!(requested(false, None), Ok(16));
        assert_eq!(requested(true, None), Ok(16));
        assert!(!copy_policy(false, requested(false, None).expect("16"), None).expect("off"));
        assert!(!copy_policy(true, requested(true, None).expect("16"), None).expect("off"));
    }

    /// Mirrors qwen27_window.zig:141: the tree can use every draft row even
    /// beside copies.
    #[test]
    fn the_tree_uses_every_draft_row_beside_copies() {
        for copies in [false, true] {
            for width in [16u32, 32, 64] {
                assert_eq!(nodes(width, copies), width - 1);
            }
        }
    }

    /// Mirrors qwen27_window.zig:147: a lone tree escapes the chain prior but
    /// shared and paused grants remain bounded.
    #[test]
    fn a_lone_tree_escapes_the_chain_prior() {
        assert_eq!(proposal(64, true, 3, 100, true), 63);
        assert_eq!(proposal(32, true, 3, 100, true), 31);
        assert_eq!(proposal(16, false, 3, 100, true), 15);
        assert_eq!(proposal(64, true, 3, 100, false), 3);
        assert_eq!(proposal(64, true, 63, 100, false), 15);
        assert_eq!(proposal(64, true, 0, 100, true), 0);
        assert_eq!(proposal(64, true, 63, 3, true), 2);
    }
}
