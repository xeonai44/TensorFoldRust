//! The prompt-session store: RAM entries and their NVMe park.
//!
//! Port of `zig/src/sessions/store.zig` (579 lines): this is the plain-types
//! slice; `Bounded`, `Extra` and the `Store` follow.

/// What the RAM tier and the park policy keep.
///
/// Upstream: `store.zig:34  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Bounded state the RAM tier keeps (least recently used entries go past
    /// it).
    pub ram_bytes: u64,
    /// Idle chats and entry-only pool bytes: None is unlimited; zero retains no
    /// idle residency.
    pub chats: Option<u32>,
    pub resident_bytes: Option<u64>,
    /// Park an evicted chat's older turns too (default: drop them, the leaf's
    /// file covers them).
    pub park_prefixes: bool,
    /// Drop, never write, an entry a newer entry of its chain covers.
    pub skip_covered: bool,
    /// Write a newer turn as a delta on the file its leading pages came from.
    pub delta: bool,
    /// Parks and restores on the tier thread (settled by the plan).
    pub async_io: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            ram_bytes: 512 << 20,
            chats: None,
            resident_bytes: None,
            park_prefixes: false,
            skip_covered: true,
            delta: true,
            async_io: false,
        }
    }
}

/// One lookup's hit: the entry's id, whether its pages are in RAM, and its
/// position.
///
/// Upstream: `store.zig:69  pub const Hit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hit {
    pub id: u32,
    pub ram: bool,
    pub pos: u64,
}

/// The store's counters.
///
/// Upstream: `store.zig:80  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub saves: u64,
    pub dups: u64,
    pub hits_ram: u64,
    pub hits_disk: u64,
    pub parks: u64,
    pub delta_parks: u64,
    pub drops: u64,
    pub covered_drops: u64,
    pub chat_evictions: u64,
    pub park_ns: u64,
    pub restore_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream has none): the policy defaults the
    /// admission relies on and the zeroed counters.
    #[test]
    fn the_policy_defaults_and_counters_pin() {
        let p = Policy::default();
        assert_eq!(p.ram_bytes, 512 << 20);
        assert_eq!(p.chats, None);
        assert_eq!(p.resident_bytes, None);
        assert!(!p.park_prefixes);
        assert!(p.skip_covered && p.delta && !p.async_io);
        assert_eq!(Stats::default(), Stats { saves: 0, dups: 0, hits_ram: 0, hits_disk: 0, parks: 0, delta_parks: 0, drops: 0, covered_drops: 0, chat_evictions: 0, park_ns: 0, restore_ns: 0 });
        assert_eq!(Hit::default(), Hit { id: 0, ram: false, pos: 0 });
    }
}
