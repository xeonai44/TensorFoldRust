//! Opt-in RAM copies of checked SSD payloads; low or unknown free memory
//! drops every copy.
//!
//! Port of `zig/src/core/rows_read_cache.zig` (130 lines).

use std::collections::HashMap;

use crate::rows_chain::{Name, Stem};
use crate::rows_file::Kind;

/// A cache key: the full file name and its kind.
///
/// Upstream: `rows_read_cache.zig:9  const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    name: Name,
    kind: Kind,
}

/// One cached payload, owned.
///
/// Upstream: `rows_read_cache.zig:10  const Entry`.
struct Entry {
    payload: Vec<u8>,
}

/// The opt-in RAM cache of checked SSD payloads.
///
/// Upstream: `rows_read_cache.zig:8  pub const Cache`.
#[derive(Default)]
pub struct Cache {
    entries: HashMap<Key, Entry>,
    configured: bool,
    floor_bytes: u64,
    test_gauge: Option<fn() -> Option<u64>>,
}

impl Cache {
    /// The test seam for upstream's field writes: the floor and free-memory
    /// gauge, already configured.
    #[doc(hidden)]
    pub fn configure_test(&mut self, floor_bytes: u64, gauge: fn() -> Option<u64>) {
        self.configured = true;
        self.floor_bytes = floor_bytes;
        self.test_gauge = Some(gauge);
    }

    /// Frees every cached payload and the map.
    ///
    /// Upstream: `rows_read_cache.zig:16  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.clear();
    }

    /// Only payload allocations are counted; a missing gauge conservatively
    /// keeps no cache.
    ///
    /// Upstream: `rows_read_cache.zig:23  pub fn get`.
    pub fn get(&mut self, name: Name, kind: Kind) -> Option<&[u8]> {
        self.configure();
        if self.floor_bytes == 0 || !self.room() {
            return None;
        }
        self.entries
            .get(&Key { name, kind })
            .map(|entry| entry.payload.as_slice())
    }

    /// Cache failures never fail a correct SSD restore.
    ///
    /// Upstream: `rows_read_cache.zig:30  pub fn remember`.
    pub fn remember(&mut self, name: Name, kind: Kind, payload: &[u8]) {
        self.configure();
        if self.floor_bytes == 0 || !self.room() {
            return;
        }
        let key = Key { name, kind };
        if self.entries.contains_key(&key) {
            return;
        }
        self.entries.insert(
            key,
            Entry {
                payload: payload.to_vec(),
            },
        );
        let _ = self.room();
    }

    /// Drops one cached payload.
    ///
    /// Upstream: `rows_read_cache.zig:42  pub fn invalidate`.
    pub fn invalidate(&mut self, name: Name, kind: Kind) {
        self.entries.remove(&Key { name, kind });
    }

    /// A removed block file can have many full names sharing its stem; remove
    /// every one.
    ///
    /// Upstream: `rows_read_cache.zig:47  pub fn invalidateStem`.
    pub fn invalidate_stem(&mut self, stem: Stem) {
        let gone: Vec<Key> = self
            .entries
            .keys()
            .filter(|key| key.kind == Kind::Block && key.name[..16] == stem)
            .copied()
            .collect();
        for key in gone {
            self.entries.remove(&key);
        }
    }

    /// The floor is checked before each lookup/copy and after each allocation.
    ///
    /// Upstream: `rows_read_cache.zig:59  pub fn enforce`.
    pub fn enforce(&mut self) {
        let _ = self.room();
    }

    /// Reads `TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB` once, as bytes.
    ///
    /// Upstream: `rows_read_cache.zig:63  fn configure`.
    fn configure(&mut self) {
        if self.configured {
            return;
        }
        self.configured = true;
        let mib = crate::environment_read::read::<u64>("TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB", 0)
            .unwrap_or(0);
        self.floor_bytes = mib.saturating_mul(1024 * 1024);
    }

    /// Free memory this host reports, or None where it gives no reading.
    ///
    /// Upstream: `rows_read_cache.zig:71  fn available`.
    fn available(&self) -> Option<u64> {
        if let Some(gauge) = self.test_gauge {
            return gauge();
        }
        #[cfg(target_os = "linux")]
        {
            crate::memory_pressure_linux::read_at(std::path::Path::new("/proc"))
                .map(|reading| reading.available)
        }
        #[cfg(target_os = "macos")]
        {
            crate::paced_read::memory().map(|reading| reading.room())
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            None
        }
    }

    /// Whether the floor still permits cached copies; a short or unreadable
    /// gauge clears every copy.
    ///
    /// Upstream: `rows_read_cache.zig:80  fn room`.
    fn room(&mut self) -> bool {
        if self.floor_bytes == 0 {
            return false;
        }
        let Some(free) = self.available() else {
            self.clear();
            return false;
        };
        if free < self.floor_bytes {
            self.clear();
            return false;
        }
        true
    }

    /// Drops every cached payload and the map.
    ///
    /// Upstream: `rows_read_cache.zig:93  pub fn clear`.
    pub fn clear(&mut self) {
        self.entries = HashMap::new();
    }

    /// The cached payload count (for the walks).
    pub fn count(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_FREE: AtomicU64 = AtomicU64::new(0);

    fn test_available() -> Option<u64> {
        Some(TEST_FREE.load(Ordering::Relaxed))
    }

    /// Mirrors `rows_read_cache.zig:106`: owned exact bytes, key isolation,
    /// and floor eviction.
    #[test]
    fn owned_exact_bytes_key_isolation_and_floor_eviction() {
        let mut c = Cache {
            configured: true,
            floor_bytes: 64,
            test_gauge: Some(test_available),
            ..Cache::default()
        };
        TEST_FREE.store(128, Ordering::Relaxed);
        let name: Name = [7; 32];
        let mut original = [1u8, 2, 3, 4, 5];
        c.remember(name, Kind::State, &original);
        c.remember(name, Kind::Block, &original);
        assert_eq!(c.get(name, Kind::State).unwrap(), &original[..]);
        let stem: Stem = name[..16].try_into().expect("16 bytes");
        c.invalidate_stem(stem);
        assert_eq!(c.count(), 1);
        assert!(c.get(name, Kind::Block).is_none());
        c.remember(name, Kind::Block, &original);
        assert_eq!(c.count(), 2);
        original[0] = 9;
        assert_eq!(
            c.get(name, Kind::State).unwrap(),
            &[1u8, 2, 3, 4, 5][..]
        );
        TEST_FREE.store(63, Ordering::Relaxed);
        assert!(c.get(name, Kind::State).is_none());
        assert_eq!(c.count(), 0);
        TEST_FREE.store(128, Ordering::Relaxed);
        c.remember(name, Kind::State, &original);
        c.invalidate(name, Kind::State);
        assert_eq!(c.count(), 0);
        c.deinit();
    }
}
