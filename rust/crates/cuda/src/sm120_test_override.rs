//! Experimental SM120 tile overrides; automatic dispatch remains limited to
//! each tile's measured device classes.
//!
//! Port of `zig/src/cuda/sm120_test_override.zig` (75 lines).

/// The override's refusal (upstream's `error.InvalidTestOverride`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidTestOverride;

impl std::fmt::Display for InvalidTestOverride {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidTestOverride")
    }
}

impl std::error::Error for InvalidTestOverride {}

/// SM counts a tile is selected on without an override: the measured 82-SM
/// class.
pub const MEASURED: [usize; 1] = [82];

/// MT2 row-tile decode attention's classes: the 82-SM class and the 170-SM
/// RTX 5090 (#5727).
pub const MT2: [usize; 2] = [82, 170];

/// Whether the measured class enables the tile.
pub fn enabled(sm: u32, sms: usize, setting: Option<&str>) -> bool {
    enabled_on(&MEASURED, sm, sms, setting)
}

/// [`enabled`] with the tile's own measured SM counts.
pub fn enabled_on(classes: &[usize], sm: u32, sms: usize, setting: Option<&str>) -> bool {
    if sm != 120 {
        return false;
    }
    if let Some(value) = setting {
        if value == "0" {
            return false;
        }
        if value == "1" {
            return true;
        }
    }
    classes.contains(&sms)
}

/// An override is "0" or "1"; anything else is refused rather than silently
/// falling back to automatic selection.
///
/// # Errors
/// [`InvalidTestOverride`] for any other non-empty setting.
pub fn check(setting: Option<&str>) -> Result<(), InvalidTestOverride> {
    let Some(value) = setting else {
        return Ok(());
    };
    if value != "0" && value != "1" {
        return Err(InvalidTestOverride);
    }
    Ok(())
}

/// The tile choice for the environment variable `name` on this device, given
/// the tile's measured SM counts.
///
/// Upstream: `sm120_test_override.zig:33  pub fn select`.
///
/// # Errors
/// [`InvalidTestOverride`] for a setting other than 0 or 1.
pub fn select(
    name: &str,
    classes: &[usize],
    sm: u32,
    sms: usize,
) -> Result<bool, InvalidTestOverride> {
    let setting = std::env::var(name).ok();
    if let Err(err) = check(setting.as_deref()) {
        eprintln!(
            "{name} must be 0 or 1, not '{}'",
            setting.as_deref().expect("a setting")
        );
        return Err(err);
    }
    let on = enabled_on(classes, sm, sms, setting.as_deref());
    if let Some(v) = &setting {
        eprintln!("experimental {name}={v}, enabled={on}");
    }
    Ok(on)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors sm120_test_override.zig:44: overrides preserve automatic
    /// selection and cannot enable another architecture.
    #[test]
    fn overrides_preserve_automatic_selection() {
        assert!(enabled(120, 82, None));
        assert!(!enabled(120, 170, None));
        assert!(!enabled(120, 82, Some("0")));
        assert!(enabled(120, 170, Some("1")));
        assert!(enabled(120, 188, Some("1")));
        assert!(!enabled(89, 128, Some("1")));
        assert!(!enabled(121, 48, Some("1")));
    }

    /// Mirrors sm120_test_override.zig:54: MT2 is selected on the 82-SM and
    /// 170-SM classes, and the override still forces either way.
    #[test]
    fn mt2_is_selected_on_its_classes() {
        for sms in [82usize, 170] {
            assert!(enabled_on(&MT2, 120, sms, None));
            assert!(!enabled_on(&MT2, 120, sms, Some("0")));
            assert!(enabled_on(&MT2, 120, sms, Some("1")));
        }
        for sms in [48usize, 84, 188] {
            assert!(!enabled_on(&MT2, 120, sms, None));
            assert!(enabled_on(&MT2, 120, sms, Some("1")));
        }
        assert!(!enabled_on(&MT2, 121, 170, None));
        assert!(!enabled_on(&MT2, 121, 170, Some("1")));
        assert!(!enabled(120, 170, None)); // every other tile keeps the 82-SM class
    }

    /// Mirrors sm120_test_override.zig:69: an override other than 0 or 1 is
    /// refused.
    #[test]
    fn other_overrides_are_refused() {
        check(None).expect("unset");
        check(Some("0")).expect("off");
        check(Some("1")).expect("on");
        for bad in ["", "2", "true", "01", "invalid", "1 "] {
            assert_eq!(check(Some(bad)), Err(InvalidTestOverride), "{bad:?}");
        }
    }
}
