//! Captured graphs by shape: a launch sequence recorded the second time its
//! shape is met, replayed on every later one.
//!
//! Port of `zig/src/hip/graph_cache.zig` (132 lines): the generic keyed cache
//! over a replayable executable. The HIP graph capture/instantiate/upload
//! calls stay with the recorded device walks.

/// Shapes kept at once; the least recently used one is dropped for a new one.
///
/// Upstream: `graph_cache.zig:7  const max_entries`.
pub const MAX_ENTRIES: usize = 64;

/// Upstream: `graph_cache.zig:9  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Seen,
    Ready,
    Failed,
}

/// A replayable executable the cache owns and releases.
///
/// Upstream's `Exec` has `deinit`; the safe Rust shape is this trait.
pub trait Exec {
    fn deinit(&mut self);
}

/// Upstream: `graph_cache.zig:16  Cache(Key, Out)` over `hip_graph.Exec`.
pub type Cache<Key, Out> = CacheOf<Key, Out, NoExec>;

/// Placeholder executable for callers that only name `Cache`; a device
/// `hip_graph::Exec` port will replace it.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoExec;

impl Exec for NoExec {
    fn deinit(&mut self) {}
}

/// Upstream: `graph_cache.zig:21  pub fn CacheOf`.
pub struct CacheOf<Key, Out, E: Exec> {
    pub entries: Vec<Entry<Key, Out, E>>,
    clock: u64,
    /// Launches run, replayed and captured; the host's nanoseconds from a
    /// launch's start to its work queued.
    pub rounds: u64,
    pub submit_ns: u64,
    /// The host's nanoseconds recording and instantiating graphs.
    pub capture_ns: u64,
    pub replayed: u64,
    pub captured: u64,
}

/// Upstream: `graph_cache.zig:27  pub const Entry`.
pub struct Entry<Key, Out, E: Exec> {
    pub key: Key,
    pub state: State,
    pub exec: Option<E>,
    pub out: Option<Out>,
    pub tick: u64,
}

impl<Key: Clone + Eq, Out, E: Exec> CacheOf<Key, Out, E> {
    /// Upstream: `graph_cache.zig:42  pub fn init`.
    pub fn new() -> CacheOf<Key, Out, E> {
        CacheOf {
            entries: Vec::new(),
            clock: 0,
            rounds: 0,
            submit_ns: 0,
            capture_ns: 0,
            replayed: 0,
            captured: 0,
        }
    }

    /// Upstream: `graph_cache.zig:46  pub fn deinit`.
    pub fn deinit(&mut self) {
        for entry in &mut self.entries {
            if let Some(exec) = entry.exec.as_mut() {
                exec.deinit();
            }
        }
        self.entries.clear();
    }

    /// The index of the entry for `key`, made (state `Seen`) if new.
    ///
    /// Upstream: `graph_cache.zig:52  pub fn find` (returns `*Entry`; the
    /// port returns the entry's index so the cache stays borrowed exclusively).
    pub fn find(&mut self, key: &Key) -> usize {
        self.clock += 1;
        for (i, entry) in self.entries.iter_mut().enumerate() {
            if entry.key == *key {
                entry.tick = self.clock;
                return i;
            }
        }
        if self.entries.len() >= MAX_ENTRIES {
            let mut oldest = 0usize;
            for (i, entry) in self.entries.iter().enumerate() {
                if entry.tick < self.entries[oldest].tick {
                    oldest = i;
                }
            }
            if let Some(exec) = self.entries[oldest].exec.as_mut() {
                exec.deinit();
            }
            self.entries.swap_remove(oldest);
        }
        self.entries.push(Entry {
            key: key.clone(),
            state: State::Seen,
            exec: None,
            out: None,
            tick: self.clock,
        });
        self.entries.len() - 1
    }

    /// Drops a shape's graph (a rank could not capture it): the shape runs
    /// eagerly from now on.
    ///
    /// Upstream: `graph_cache.zig:68  pub fn revoke`.
    pub fn revoke(&mut self, index: usize) {
        if let Some(entry) = self.entries.get_mut(index) {
            if let Some(exec) = entry.exec.as_mut() {
                exec.deinit();
            }
            entry.exec = None;
            entry.state = State::Failed;
            if self.captured > 0 {
                self.captured -= 1;
            }
        }
    }

    /// Keeps `exec`, made by the caller, as the shape's replay with its
    /// outputs.
    ///
    /// Upstream: `graph_cache.zig:87  pub fn hold`.
    pub fn hold(&mut self, index: usize, exec: E, out: Out) {
        if let Some(entry) = self.entries.get_mut(index) {
            entry.exec = Some(exec);
            entry.out = Some(out);
            entry.state = State::Ready;
            self.captured += 1;
        }
    }
}

impl<Key: Clone + Eq, Out, E: Exec> Default for CacheOf<Key, Out, E> {
    fn default() -> CacheOf<Key, Out, E> {
        CacheOf::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake<'a> {
        drops: &'a std::cell::Cell<usize>,
    }

    impl Exec for Fake<'_> {
        fn deinit(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    /// Mirrors graph_cache.zig:99: a held replay is the shape's until the
    /// cache drops it.
    #[test]
    fn a_held_replay_is_the_shapes_until_the_cache_drops_it() {
        let drops = std::cell::Cell::new(0usize);
        let mut c: CacheOf<u32, u8, Fake<'_>> = CacheOf::new();
        let e = c.find(&7);
        c.hold(e, Fake { drops: &drops }, 3);
        let again = c.find(&7);
        assert_eq!(c.entries[again].state, State::Ready);
        assert_eq!(c.entries[again].out, Some(3));
        c.revoke(again);
        assert_eq!(drops.get(), 1);
        let failed = c.find(&7);
        assert_eq!(c.entries[failed].state, State::Failed);
        c.deinit();
    }

    /// Port-added: the 64-entry cap evicts the least recently used entry and
    /// calls its `deinit` once.
    #[test]
    fn port_added_the_cap_evicts_the_least_recently_used_entry() {
        let drops = std::cell::Cell::new(0usize);
        let mut c: CacheOf<u32, u8, Fake<'_>> = CacheOf::new();
        for k in 0..MAX_ENTRIES as u32 {
            let e = c.find(&k);
            c.hold(e, Fake { drops: &drops }, k as u8);
        }
        let touched = c.find(&0);
        assert_eq!(touched, 0);
        let new = c.find(&(MAX_ENTRIES as u32));
        assert_eq!(c.entries.len(), MAX_ENTRIES);
        assert!(c.entries.iter().all(|e| e.key != 1));
        assert_eq!(c.entries[new].key, MAX_ENTRIES as u32);
        assert_eq!(drops.get(), 1);
        c.deinit();
        assert_eq!(drops.get(), MAX_ENTRIES);
    }
}
