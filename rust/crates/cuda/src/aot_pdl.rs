//! A captured launch may overlap only with the synchronization its compiled
//! variant expects.
//!
//! Port of `zig/src/cuda/aot_pdl.zig` (17 lines).

use serde::Deserialize;
use std::collections::HashMap;

/// One captured constexpr: an integer value or an f32 bit pattern.
///
/// Upstream: `aot_pdl.zig:4  pub const Const`.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct Const {
    #[serde(default)]
    pub int: Option<i64>,
    #[serde(default)]
    pub f32: Option<u32>,
}

/// The captured launch's compiled PDL constexpr disagrees with the launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdlMismatch;

impl std::fmt::Display for PdlMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("pdl mismatch")
    }
}

impl std::error::Error for PdlMismatch {}

/// Checks the launch's PDL flag against the kernel's compiled PDL constexpr:
/// an integer constexpr must equal the flag, and a kernel without one keeps
/// ordinary stream ordering (which only a non-PDL launch accepts).
///
/// Upstream: `aot_pdl.zig:7  pub fn validate`.
///
/// # Errors
/// [`PdlMismatch`] when the launch asks for PDL and the kernel has no PDL
/// constexpr, or the constexpr is an f32 (or absent) rather than the flag's
/// integer value.
pub fn validate(
    name: &str,
    launch_pdl: bool,
    consts: &HashMap<String, Const>,
) -> Result<(), PdlMismatch> {
    if let Some(c) = consts.get("PDL") {
        if c.f32.is_none() {
            if let Some(value) = c.int {
                if value == i64::from(launch_pdl) {
                    return Ok(());
                }
            }
        }
    } else if !launch_pdl {
        return Ok(());
    }
    eprintln!(
        "aot: kernel {name}: launch pdl={launch_pdl} requires constexpr PDL={}",
        u8::from(launch_pdl)
    );
    Err(PdlMismatch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn consts(pdl: Option<Const>) -> HashMap<String, Const> {
        let mut map = HashMap::new();
        if let Some(c) = pdl {
            map.insert("PDL".into(), c);
        }
        map
    }

    fn int(value: i64) -> Option<Const> {
        Some(Const {
            int: Some(value),
            f32: None,
        })
    }

    /// Upstream has no walk; the port pins the absent-constexpr rule, the
    /// integer match, and the f32 constexpr that never validates.
    #[test]
    fn the_launch_flag_must_match_the_integer_constexpr() {
        assert_eq!(validate("k", false, &consts(None)), Ok(()));
        assert_eq!(validate("k", true, &consts(None)), Err(PdlMismatch));

        assert_eq!(validate("k", true, &consts(int(1))), Ok(()));
        assert_eq!(validate("k", false, &consts(int(0))), Ok(()));
        assert_eq!(validate("k", false, &consts(int(1))), Err(PdlMismatch));
        assert_eq!(validate("k", true, &consts(int(0))), Err(PdlMismatch));

        let f32_only = Some(Const {
            int: Some(1),
            f32: Some(0),
        });
        assert_eq!(validate("k", true, &consts(f32_only)), Err(PdlMismatch));

        let empty = Some(Const {
            int: None,
            f32: None,
        });
        assert_eq!(validate("k", false, &consts(empty)), Err(PdlMismatch));
    }
}
