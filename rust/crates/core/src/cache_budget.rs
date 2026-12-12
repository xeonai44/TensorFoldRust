//! The shared single-host cache rule, independent of OS readings and GPU
//! modules.
//!
//! Port of `zig/src/native/cache_budget.zig` (12 lines).

/// One GiB in bytes.
///
/// Upstream: `cache_budget.zig:3  pub const GiB`.
pub const GIB: u64 = 1 << 30;

/// A cache budget decision: what to use, what room exists, and the cap.
///
/// Upstream: `cache_budget.zig:4  pub const Fit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub budget: u64,
    pub room: u64,
    pub cap: u64,
}

/// The admission policy's margin and ceiling.
///
/// Upstream: `cache_budget.zig:5  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub margin: u64,
    pub ceiling: u64,
}

/// The wanted cache budget passes the room and the caller did not override it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheOverCap;

impl std::fmt::Display for CacheOverCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cache over cap")
    }
}

impl std::error::Error for CacheOverCap {}

/// The cache budget under `cap` with `ready` already used: a given GiB value
/// wins (zero for a non-positive one), else the smaller of the room and the
/// ceiling; a wanted budget past the room refuses unless `over`.
///
/// Upstream: `cache_budget.zig:6  pub fn fitUnder`.
///
/// # Errors
/// [`CacheOverCap`] when the wanted budget passes the room and `over` is
/// false.
pub fn fit_under(
    cap: u64,
    ready: u64,
    gib: Option<f64>,
    over: bool,
    policy: Policy,
) -> Result<Fit, CacheOverCap> {
    let room = cap.saturating_sub(ready).saturating_sub(policy.margin);
    let want = match gib {
        Some(g) => {
            if g > 0.0 {
                (g * GIB as f64) as u64
            } else {
                0
            }
        }
        None => room.min(policy.ceiling),
    };
    if want > room && !over {
        return Err(CacheOverCap);
    }
    Ok(Fit {
        budget: want,
        room,
        cap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the room's saturating subtraction,
    /// the ceiling, a given budget, and the refusal with its override.
    #[test]
    fn the_budget_is_the_room_ceiling_or_given_value() {
        let policy = Policy {
            margin: 10,
            ceiling: 1000,
        };
        assert_eq!(
            fit_under(100, 0, None, false, policy),
            Ok(Fit {
                budget: 90,
                room: 90,
                cap: 100
            })
        );
        assert_eq!(
            fit_under(100, 95, None, false, policy),
            Ok(Fit {
                budget: 0,
                room: 0,
                cap: 100
            })
        );
        assert_eq!(
            fit_under(1000, 0, None, false, policy),
            Ok(Fit {
                budget: 990,
                room: 990,
                cap: 1000
            })
        );
        let tight = Policy {
            margin: 0,
            ceiling: 200,
        };
        assert_eq!(
            fit_under(1000, 0, None, false, tight),
            Ok(Fit {
                budget: 200,
                room: 1000,
                cap: 1000
            })
        );

        let given = Policy {
            margin: 0,
            ceiling: 0,
        };
        assert_eq!(
            fit_under(4 * GIB, 0, Some(2.0), false, given),
            Ok(Fit {
                budget: 2 * GIB,
                room: 4 * GIB,
                cap: 4 * GIB
            })
        );
        assert_eq!(
            fit_under(4 * GIB, 0, Some(0.0), false, given)
                .expect("zero")
                .budget,
            0
        );
        assert_eq!(
            fit_under(4 * GIB, 0, Some(-1.0), false, given)
                .expect("negative")
                .budget,
            0
        );
        assert_eq!(
            fit_under(GIB, 0, Some(2.0), false, given),
            Err(CacheOverCap)
        );
        assert_eq!(
            fit_under(GIB, 0, Some(2.0), true, given)
                .expect("over")
                .budget,
            2 * GIB
        );
    }
}
