//! The 27B's late Neural Engine budget, with optional guards that can only
//! make admission stricter.
//!
//! Port of `zig/src/native/qwen27_share_fit.zig` (91 lines).

use crate::cache_fit::{MARGIN, SHARE_PERCENT};

/// Optional guards on the real readings.
///
/// Upstream: `qwen27_share_fit.zig:5  pub const Guards`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Guards {
    pub ram_cap: Option<u64>,
    pub footprint_floor: Option<u64>,
}

/// Why a guard variable was refused (upstream's `error.BadShareGuard`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadShareGuard;

impl std::fmt::Display for BadShareGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadShareGuard")
    }
}

impl std::error::Error for BadShareGuard {}

impl Guards {
    /// Reads `TF_QWEN27_FIT_RAM_BYTES` and `TF_QWEN27_FIT_FOOTPRINT_BYTES`.
    ///
    /// Upstream: `qwen27_share_fit.zig:10  pub fn read`.
    ///
    /// # Errors
    /// [`BadShareGuard`] for a malformed, zero or overflowing value.
    pub fn read() -> Result<Guards, BadShareGuard> {
        Ok(Guards {
            ram_cap: parse_bytes(env("TF_QWEN27_FIT_RAM_BYTES").as_deref())?,
            footprint_floor: parse_bytes(env("TF_QWEN27_FIT_FOOTPRINT_BYTES").as_deref())?,
        })
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Upstream: `qwen27_share_fit.zig:19  fn parseBytes`.
fn parse_bytes(text: Option<&str>) -> Result<Option<u64>, BadShareGuard> {
    let Some(s) = text else {
        return Ok(None);
    };
    let n: u64 = s.parse().map_err(|_| BadShareGuard)?;
    if n == 0 {
        return Err(BadShareGuard);
    }
    Ok(Some(n))
}

/// Ready bytes already include the drafter and residency; `later` contains
/// only buffers not allocated yet.
///
/// Upstream: `qwen27_share_fit.zig:28  pub fn room`.
#[must_use]
pub fn room(total: Option<u64>, ready: Option<u64>, later: u64, guards: Guards) -> u64 {
    let Some(ram) = total else {
        return 0;
    };
    let Some(used) = ready else {
        return 0;
    };
    if ram == 0 || used == 0 {
        return 0;
    }
    let bounded = match guards.ram_cap {
        Some(cap) => ram.min(cap),
        None => ram,
    };
    let held = match guards.footprint_floor {
        Some(floor) => used.max(floor),
        None => used,
    };
    (bounded / 100 * SHARE_PERCENT)
        .saturating_sub(held)
        .saturating_sub(later)
        .saturating_sub(MARGIN)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    /// Upstream: `qwen27_share_fit.zig` "the share fits before the drafter and
    /// wiring, but is refused by the finished 32 GiB server".
    #[test]
    fn share_fits_before_the_drafter_and_wiring_but_is_refused_by_the_finished_32_gib_server() {
        let share: u64 = 5760 * MIB;
        let early: u64 = 14 * GIB;
        let ready: u64 = 19 * GIB + GIB / 2;
        assert!(share <= room(Some(32 * GIB), Some(early), 0, Guards::default()));
        assert!(share > room(Some(32 * GIB), Some(ready), 0, Guards::default()));
        assert!(share <= room(Some(48 * GIB), Some(ready), 0, Guards::default()));
    }

    /// Upstream: `qwen27_share_fit.zig` "later slots and image buffers reduce
    /// room, while the exact edge remains usable".
    #[test]
    fn later_slots_and_image_buffers_reduce_room_while_the_exact_edge_remains_usable() {
        let total: u64 = 32 * GIB;
        let later: u64 = 2 * GIB;
        let edge = total / 100 * SHARE_PERCENT - MARGIN;
        let ready = edge - later - 512 * MIB;
        assert_eq!(room(Some(total), Some(ready), later, Guards::default()), 512 * MIB);
        assert_eq!(room(Some(total), Some(ready + 1), later, Guards::default()), 512 * MIB - 1);
        assert_eq!(
            room(Some(total), Some(ready), later + 256 * MIB, Guards::default()),
            256 * MIB
        );
        assert_eq!(room(Some(total), Some(ready), later + GIB, Guards::default()), 0);
    }

    /// Upstream: `qwen27_share_fit.zig` "unknown or zero OS readings never
    /// admit a share, even with guards".
    #[test]
    fn unknown_or_zero_os_readings_never_admit_a_share_even_with_guards() {
        let g = Guards {
            ram_cap: Some(32 * GIB),
            footprint_floor: Some(19 * GIB),
        };
        for unread in [None, Some(0)] {
            assert_eq!(room(unread, Some(14 * GIB), 0, g), 0);
            assert_eq!(room(Some(32 * GIB), unread, 0, g), 0);
        }
    }

    /// Upstream: `qwen27_share_fit.zig` "guard variables only reduce the real
    /// budget".
    #[test]
    fn guard_variables_only_reduce_the_real_budget() {
        let real = room(Some(256 * GIB), Some(14 * GIB), 0, Guards::default());
        let limited = room(
            Some(256 * GIB),
            Some(14 * GIB),
            0,
            Guards {
                ram_cap: Some(32 * GIB),
                footprint_floor: Some(20 * GIB),
            },
        );
        assert!(limited < 5760 * MIB && limited < real);
        assert_eq!(
            real,
            room(
                Some(256 * GIB),
                Some(14 * GIB),
                0,
                Guards {
                    ram_cap: Some(512 * GIB),
                    footprint_floor: Some(GIB),
                },
            )
        );
    }

    /// Upstream: `qwen27_share_fit.zig` "oversized readings and later
    /// allocations saturate to no room".
    #[test]
    fn oversized_readings_and_later_allocations_saturate_to_no_room() {
        let most = u64::MAX;
        assert_eq!(room(Some(32 * GIB), Some(most), most, Guards::default()), 0);
        assert_eq!(room(Some(most), Some(most - 1), most, Guards::default()), 0);
    }

    /// Upstream: `qwen27_share_fit.zig` "guard byte counts reject malformed,
    /// zero, negative and overflowing values".
    #[test]
    fn guard_byte_counts_reject_malformed_zero_negative_and_overflowing_values() {
        assert_eq!(parse_bytes(None), Ok(None));
        assert_eq!(parse_bytes(Some("34359738368")), Ok(Some(32 * GIB)));
        for s in ["", "0", "-1", "x", "18446744073709551616"] {
            assert_eq!(parse_bytes(Some(s)), Err(BadShareGuard), "{s}");
        }
    }
}
