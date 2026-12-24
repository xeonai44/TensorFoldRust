//! Opt-in SSD admission: a chained page key must be kept twice before its
//! first write.
//!
//! Port of `zig/src/core/rows_second_sight.zig` (53 lines).

use crate::rows_chain::Name;

/// The bounded ledger of first sights: the first keep of a name stays in RAM,
/// the second and later sights admit it, and the oldest key is evicted past
/// the capacity.
///
/// Upstream: `rows_second_sight.zig:6  pub const SecondSight`.
#[derive(Clone, Debug)]
pub struct SecondSight {
    entries: [Option<Seen>; CAPACITY],
    clock: u64,
    configured: bool,
    enabled: bool,
}

const CAPACITY: usize = 256;

/// One seen name and its last-use clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    name: Name,
    used: u64,
}

impl Default for SecondSight {
    fn default() -> SecondSight {
        SecondSight {
            entries: [None; CAPACITY],
            clock: 0,
            configured: false,
            enabled: false,
        }
    }
}

impl SecondSight {
    /// The test seam for upstream's field write: configured and enabled.
    #[doc(hidden)]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.configured = true;
        self.enabled = enabled;
    }

    /// The default returns false before any key accounting or allocation.
    ///
    /// Upstream: `rows_second_sight.zig:15  pub fn enabledNow`.
    pub fn enabled_now(&mut self) -> bool {
        if !self.configured {
            self.configured = true;
            self.enabled =
                crate::environment_read::read::<bool>("TENSORFOLD_ROWS_SECOND_SIGHT", false)
                    .unwrap_or(false);
        }
        self.enabled
    }

    /// First sight stays in RAM; second and later sights are admissible. The
    /// oldest key is bounded out.
    ///
    /// Upstream: `rows_second_sight.zig:24  pub fn admit`.
    pub fn admit(&mut self, name: Name) -> bool {
        debug_assert!(self.enabled_now());
        self.clock = self.clock.wrapping_add(1);
        let mut oldest: usize = 0;
        let mut oldest_used: u64 = u64::MAX;
        let mut empty: Option<usize> = None;
        for (i, slot) in self.entries.iter_mut().enumerate() {
            if let Some(seen) = slot {
                if seen.name == name {
                    seen.used = self.clock;
                    return true;
                }
                if seen.used < oldest_used {
                    oldest = i;
                    oldest_used = seen.used;
                }
            } else if empty.is_none() {
                empty = Some(i);
            }
        }
        self.entries[empty.unwrap_or(oldest)] = Some(Seen {
            name,
            used: self.clock,
        });
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `rows_second_sight.zig:48`: one keep is RAM-only, the second
    /// writes, and the ledger is bounded.
    #[test]
    fn one_keep_is_ram_only_and_the_ledger_is_bounded() {
        let mut s = SecondSight {
            configured: true,
            enabled: true,
            ..SecondSight::default()
        };
        let a: Name = [1; 32];
        let b: Name = [2; 32];
        assert!(!s.admit(a));
        assert!(!s.admit(b));
        assert!(s.admit(a));
        assert!(s.admit(a));
        assert!(s.admit(b));
        for i in 0..CAPACITY {
            let mut name: Name = [0; 32];
            name[..8].copy_from_slice(&(i as u64 + 3).to_le_bytes());
            let _ = s.admit(name);
        }
        assert!(!s.admit(a));
    }

    /// Mirrors `rows_second_sight.zig:70`: the full page name isolates the
    /// checkpoint, arithmetic, salt and starts.
    #[test]
    fn the_full_page_name_isolates_its_components() {
        let mut s = SecondSight {
            configured: true,
            enabled: true,
            ..SecondSight::default()
        };
        let tokens = [4u32, 8, 15, 16];
        let starts = [2u32];
        let one = crate::rows_chain::state(
            crate::rows_chain::Keying {
                identity: 1,
                block: 256,
                lookahead: 0,
                planned: true,
                ..crate::rows_chain::Keying::default()
            },
            &tokens,
            &[],
            &starts,
            4,
        );
        let other = crate::rows_chain::state(
            crate::rows_chain::Keying {
                identity: 2,
                block: 256,
                lookahead: 0,
                planned: true,
                ..crate::rows_chain::Keying::default()
            },
            &tokens,
            &[],
            &starts,
            4,
        );
        assert_ne!(one, other);
        assert!(!s.admit(one));
        assert!(!s.admit(other));
        assert!(s.admit(one));
        assert!(s.admit(other));
    }
}
