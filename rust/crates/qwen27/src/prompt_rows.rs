//! Prompt frame capacity follows the chip and an optional validated row count.
//!
//! Port of `zig/src/families/qwen27/prompt_rows.zig` (28 lines).

use crate::attention_plan as planning;
use crate::gpu_frame as frame;

/// With experts, 1,024 on every chip: a chunk reads every expert once, and
/// Ornith's numbers were measured there.
pub fn requested(generation: u32, routed: bool, value: Option<&str>) -> u32 {
    requested_model(generation, routed, false, value)
}

/// SenseNova-Loop opens 2,048-row prompt chunks from M3 (gen 15); Qwen3.5
/// keeps 2,048 on gen 17 and 512 elsewhere.
pub fn requested_model(generation: u32, routed: bool, looped: bool, value: Option<&str>) -> u32 {
    let wide = if looped {
        generation >= 15
    } else {
        generation == 17
    };
    let default: u32 = if routed {
        1024
    } else if wide {
        2048
    } else {
        512
    };
    override_rows(value).unwrap_or(default)
}

/// The frame's request: an override or a routed chunk is taken as is, else
/// the memory-aware default is raised to the plan's rows.
pub fn frame_requested(
    generation: u32,
    routed: bool,
    value: Option<&str>,
    geometry: planning::Geometry,
) -> u32 {
    let wanted = requested(generation, routed, value);
    if override_rows(value).is_some() || routed {
        return wanted;
    }
    (planning::MAX_ROWS as u32).max(geometry.prompt_rows(wanted))
}

/// Only validated values override the memory-aware default: 16 to the
/// frame's rows in steps of 16.
pub fn override_rows(value: Option<&str>) -> Option<u32> {
    let text = value?;
    let n: u32 = text.parse().ok()?;
    if (16..=frame::MAX_ROWS as u32).contains(&n) && n % 16 == 0 {
        Some(n)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chip family decides the default rows: 2,048 on gen 17 (or a looped
    /// M3), 512 elsewhere, 1,024 routed; only a validated value overrides.
    #[test]
    fn the_default_rows_follow_the_chip_and_a_validated_override() {
        assert_eq!(requested(17, false, None), 2048);
        assert_eq!(requested(16, false, None), 512);
        assert_eq!(requested_model(15, false, true, None), 2048);
        assert_eq!(requested(17, true, None), 1024);
        assert_eq!(requested(16, false, Some("1024")), 1024);
        for bad in ["15", "17", "2050", "abc", "1023"] {
            assert_eq!(requested(16, false, Some(bad)), 512, "{bad}");
        }
    }

    /// The frame request keeps an override or a routed chunk and raises the
    /// default to the plan's rows.
    #[test]
    fn the_frame_request_keeps_an_override_and_raises_the_default() {
        let geometry = planning::Geometry::default();
        assert_eq!(frame_requested(16, true, None, geometry), 1024);
        assert_eq!(frame_requested(16, false, Some("64"), geometry), 64);
        assert_eq!(
            frame_requested(16, false, None, geometry),
            (planning::MAX_ROWS as u32).max(geometry.prompt_rows(512))
        );
        // the override's bounds
        assert_eq!(override_rows(Some("16")), Some(16));
        assert_eq!(override_rows(Some("2048")), Some(2048));
        assert_eq!(override_rows(Some("8")), None);
        assert_eq!(override_rows(Some("24")), None);
        assert_eq!(override_rows(Some("2064")), None);
        assert_eq!(override_rows(None), None);
    }
}
