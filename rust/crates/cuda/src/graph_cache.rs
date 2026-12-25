//! Keyed CUDA graphs for any family: one captured executable per key,
//! launched again when the key comes back.
//!
//! Port of `zig/src/cuda/graph_cache.zig` (594 lines) and its host tests
//! `graph_cache_ranks_test.zig`, `graph_cache_refresh_test.zig`,
//! `graph_cache_shapes_test.zig` and `graph_cache_regression_test.zig`.
//! The live `CudaEngine` over the driver's capture API is the FFI half and
//! is not ported; here an [`Engine`] trait stands in for capture, launch,
//! refresh, wait and free, and every policy walk runs in-process.

use crate::graph_registry as registry;

/// A cache's failures: the engine's, or the ranks' agreement walk's.
///
/// Upstream: `anyerror` through the `Engine`, `Agree`, `run` signatures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// A capture, launch, refresh or wait error (upstream `anyerror`).
    Engine(String),
    /// The ranks' verdict walk failed (upstream `anyerror`).
    Agree(String),
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CacheError::Engine(s) => write!(f, "{s}"),
            CacheError::Agree(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for CacheError {}

pub type Result<T> = std::result::Result<T, CacheError>;

/// One step's launches on `stream`; it must not synchronize, allocate
/// device memory or read the device on the host.
///
/// Upstream: `graph_cache.zig:10  pub const Body`.
pub type Body<'s, S> = dyn FnMut(&S) -> Result<()> + 's;

/// What a refresh did to an executable: kept it, or replaced it (a
/// reshape's new graph; the old one is already freed by the engine).
///
/// Upstream: `Engine.refresh` returning the replacement `*anyopaque`.
pub enum Refresh<Exec> {
    Unchanged,
    Replaced(Exec),
}

/// Capture a body into an executable graph, launch it, free it: a fake
/// engine runs the policy in host tests.
///
/// Upstream: `graph_cache.zig:20  pub const Engine` (callbacks + ctx);
/// here a trait over an owned executable handle and a caller-chosen stream
/// type so no raw pointers cross the boundary.
pub trait Engine {
    /// The executable graph handle the engine owns.
    type Exec;
    /// The stream type (unit in policy walks, `crate::stream::Stream` live).
    type Stream;

    fn capture(
        &mut self,
        stream: &Self::Stream,
        body: &mut Body<'_, Self::Stream>,
    ) -> Result<Self::Exec>;

    fn launch(&mut self, exec: &Self::Exec, stream: &Self::Stream) -> Result<()>;

    fn free(&mut self, exec: Self::Exec);

    /// Before an eviction frees: `stream`'s pending work completes.
    ///
    /// Upstream: `Engine.wait` (null by default: free at once).
    fn wait(&mut self, _stream: &Self::Stream) -> Result<()> {
        Ok(())
    }

    /// Whether the engine supports refresh mode; when false hits replay
    /// directly, as upstream's null `Engine.refresh` does.
    fn refresh_supported(&self) -> bool {
        false
    }

    /// A hit records the body again with this step's arguments into `exec`
    /// (or its replacement).
    ///
    /// Upstream: `Engine.refresh`.
    fn refresh(
        &mut self,
        _exec: &mut Self::Exec,
        _stream: &Self::Stream,
        _body: &mut Body<'_, Self::Stream>,
    ) -> Result<Refresh<Self::Exec>> {
        Ok(Refresh::Unchanged)
    }
}

impl<T: Engine + ?Sized> Engine for &mut T {
    type Exec = T::Exec;
    type Stream = T::Stream;

    fn capture(
        &mut self,
        stream: &Self::Stream,
        body: &mut Body<'_, Self::Stream>,
    ) -> Result<Self::Exec> {
        (**self).capture(stream, body)
    }

    fn launch(&mut self, exec: &Self::Exec, stream: &Self::Stream) -> Result<()> {
        (**self).launch(exec, stream)
    }

    fn free(&mut self, exec: Self::Exec) {
        (**self).free(exec);
    }

    fn wait(&mut self, stream: &Self::Stream) -> Result<()> {
        (**self).wait(stream)
    }

    fn refresh_supported(&self) -> bool {
        (**self).refresh_supported()
    }

    fn refresh(
        &mut self,
        exec: &mut Self::Exec,
        stream: &Self::Stream,
        body: &mut Body<'_, Self::Stream>,
    ) -> Result<Refresh<Self::Exec>> {
        (**self).refresh(exec, stream, body)
    }
}

/// The cache's settings.
///
/// Upstream: `graph_cache.zig:32  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Off: every step runs eagerly.
    pub on: bool,
    /// Graphs held at most.
    pub max: u32,
    /// Under the memory floor the cache evicts down to this many, then
    /// stops capturing.
    pub min_keep: u32,
    /// Under the floor a miss runs eagerly with no eviction: held graphs
    /// cost next to no memory.
    pub hold: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            on: true,
            max: 48,
            min_keep: 8,
            hold: false,
        }
    }
}

impl Settings {
    /// These settings under the operator's TF_GRAPH_CACHE value: `0` or
    /// `off` runs every step eagerly; else unchanged.
    ///
    /// Upstream: `Settings.operator` (graph_cache.zig:41).
    pub fn operator(self, value: Option<&str>) -> Settings {
        let mut out = self;
        if let Some(v) = value {
            if v == "0" || v.eq_ignore_ascii_case("off") {
                out.on = false;
            }
        }
        out
    }

    /// What a cache runs with: the operator's value, min_keep under max
    /// (0 with hold), and every off cache one value.
    ///
    /// Upstream: `Settings.effective` (graph_cache.zig:49).
    pub fn effective(self, value: Option<&str>) -> Settings {
        let mut out = self.operator(value);
        if !out.on || out.max == 0 {
            return Settings {
                on: false,
                max: 0,
                min_keep: 0,
                hold: false,
            };
        }
        out.min_keep = if out.hold { 0 } else { out.min_keep.min(out.max) };
        out
    }

    /// `effective` under this process's TF_GRAPH_CACHE.
    ///
    /// Upstream: `Settings.fromEnv` (graph_cache.zig:57).
    pub fn from_env(self) -> Settings {
        let value = std::env::var_os("TF_GRAPH_CACHE");
        let text = value.as_ref().map(|v| v.to_string_lossy());
        self.effective(text.as_deref())
    }

    /// The effective settings as bytes for ranks to compare at start (a
    /// family's bootstrap agreement), never per step.
    ///
    /// Upstream: `Settings.digest` (graph_cache.zig:62).
    pub fn digest(self) -> [u8; 10] {
        let e = self.effective(None);
        let mut out = [0u8; 10];
        out[0] = u8::from(e.on);
        out[1] = u8::from(e.hold);
        out[2..6].copy_from_slice(&e.max.to_le_bytes());
        out[6..10].copy_from_slice(&e.min_keep.to_le_bytes());
        out
    }
}

/// What one step did.
///
/// Upstream: `graph_cache.zig:78  pub const Outcome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Replayed,
    Captured,
    Eager,
}

/// Eager steps under the floor between two "still under" lines.
///
/// Upstream: `graph_cache.zig:81  pub const report_every`.
pub const REPORT_EVERY: u64 = 256;

/// One cache's name and counts as other threads read them (/health).
///
/// Upstream: `graph_cache.zig:84  pub const Snapshot`.
pub type Snapshot = registry::Snapshot;

/// Copies the caches in use.
///
/// Upstream: `graph_cache.zig:85  pub const snapshots`.
pub fn snapshots(out: &mut [Snapshot]) -> usize {
    registry::snapshots(out)
}

/// The cache's running counts.
///
/// Upstream: the anonymous `stats` struct in `Cache` (graph_cache.zig:105).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub replayed: u64,
    pub captured: u64,
    pub eager: u64,
    pub evicted: u64,
    pub dropped: u64,
    pub floor_hits: u64,
    pub capture_mib: f64,
}

struct Entry<Key, Exec> {
    key: Key,
    exec: Exec,
    used: u64,
}

/// One cache's named key->graph table and its policy.
///
/// Upstream: `Cache(comptime Key: type)` (graph_cache.zig:87). Entries are
/// an owned `Vec` searched linearly (upstream's `AutoArrayHashMapUnmanaged`,
/// bounded by the small `max`); closures replace upstream's ctx/function
/// pointers.
pub struct Cache<'a, Key: Eq, E: Engine> {
    engine: E,
    settings: Settings,
    agree: Option<Box<dyn FnMut(bool) -> Result<bool> + 'a>>,
    /// False when this rank is below its memory floor; None: always room.
    pub room: Option<Box<dyn FnMut() -> bool + 'a>>,
    /// MemAvailable now in GiB, to log a capture's cost; None: not
    /// measured.
    pub meter: Option<Box<dyn FnMut() -> Option<f64> + 'a>>,
    /// The cache's name in its log lines and snapshot.
    pub name: String,
    entries: Vec<Entry<Key, E::Exec>>,
    cap: u32,
    tick: u64,
    fingerprint: Option<u64>,
    /// A capture failed on some rank: eager from here on.
    pub failed: bool,
    /// The last miss met no room on some rank.
    pub under: bool,
    /// Eager steps since `under` began.
    pub under_eager: u64,
    /// This cache's registry slot, claimed at its first step.
    slot: Option<usize>,
    claimed: bool,
    /// Running counts.
    pub stats: Stats,
    /// Test seam for a failed local reservation (upstream's failing
    /// allocator): when set to false, the next miss's map growth reports
    /// no room. Absent in release builds.
    #[cfg(test)]
    reserve_ok: Option<bool>,
}

impl<'a, Key: Eq, E: Engine> Cache<'a, Key, E> {
    /// The cache with `settings.from_env()`: every rank sharing an agree
    /// must hold an equal `Settings::digest`.
    ///
    /// Upstream: `Cache.init` (graph_cache.zig:118).
    pub fn init(engine: E, settings: Settings) -> Self {
        let s = settings.from_env();
        Cache {
            engine,
            settings: s,
            agree: None,
            room: None,
            meter: None,
            name: "graphs".to_string(),
            entries: Vec::new(),
            cap: s.max,
            tick: 0,
            fingerprint: None,
            failed: false,
            under: false,
            under_eager: 0,
            slot: None,
            claimed: false,
            stats: Stats::default(),
            #[cfg(test)]
            reserve_ok: None,
        }
    }

    /// Frees the registry slot and every graph.
    ///
    /// Upstream: `Cache.deinit` (graph_cache.zig:126).
    pub fn deinit(&mut self) {
        if let Some(i) = self.slot {
            registry::release(i);
        }
        self.drop_all();
        self.entries.clear();
    }

    /// The engine behind this cache (a handle to inspect a fake in tests).
    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// Mutable access to the engine behind this cache.
    pub fn engine_mut(&mut self) -> &mut E {
        &mut self.engine
    }

    /// Upstream: `Cache.count` (graph_cache.zig:133).
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// Upstream: `Cache.has` (graph_cache.zig:137).
    pub fn has(&self, key: &Key) -> bool {
        self.entries.iter().any(|e| &e.key == key)
    }

    /// The current cap (upstream's `cap` field, dropped under pressure).
    ///
    /// Upstream: `graph_cache.zig:101  cap: u32`.
    pub fn cap(&self) -> u32 {
        self.cap
    }

    /// A snapshot of the running counts (upstream's `stats` field).
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Every graph freed (a fingerprint change, a shutdown).
    ///
    /// Upstream: `Cache.dropAll` (graph_cache.zig:142).
    pub fn drop_all(&mut self) {
        self.stats.dropped += self.entries.len() as u64;
        for entry in self.entries.drain(..) {
            self.engine.free(entry.exec);
        }
    }

    fn agreed(&mut self, ok: bool) -> Result<bool> {
        match self.agree.as_mut() {
            Some(a) => a(ok),
            None => Ok(ok),
        }
    }

    fn evict_oldest(&mut self, stream: &E::Stream) -> Result<()> {
        let mut at: Option<usize> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if at.is_none() || e.used < self.entries[at.unwrap()].used {
                at = Some(i);
            }
        }
        let Some(i) = at else {
            return Ok(());
        };
        self.engine.wait(stream)?;
        let entry = self.entries.remove(i);
        self.engine.free(entry.exec);
        self.stats.evicted += 1;
        Ok(())
    }

    fn publish(&mut self) {
        if !self.claimed {
            self.claimed = true;
            self.slot = registry::claim(self.name.as_bytes());
        }
        let Some(i) = self.slot else {
            return;
        };
        registry::publish(
            i,
            registry::Counts {
                held: self.entries.len() as u32,
                captured: self.stats.captured,
                replayed: self.stats.replayed,
                eager: self.stats.eager,
                floor_hits: self.stats.floor_hits,
                under: self.under,
            },
        );
    }

    fn avail(&mut self) -> Option<f64> {
        match self.meter.as_mut() {
            Some(m) => m(),
            None => None,
        }
    }

    /// A miss without room on some rank: the floor entered (logged), or a
    /// "still under" line every `REPORT_EVERY`.
    ///
    /// Upstream: `Cache.underFloor` (graph_cache.zig:168).
    fn under_floor(&mut self, _room_here: bool) {
        self.stats.floor_hits += 1;
        self.under_eager += 1;
        if !self.under {
            self.under = true;
            self.under_eager = 1;
        }
    }

    fn eager(&mut self, stream: &E::Stream, body: &mut Body<'_, E::Stream>) -> Result<Outcome> {
        body(stream)?;
        self.stats.eager += 1;
        Ok(Outcome::Eager)
    }

    /// One step: the key's graph, captured first on a miss; a new
    /// `fingerprint` (same step on all ranks) drops all.
    ///
    /// Upstream: `Cache.run` (graph_cache.zig:190).
    pub fn run(
        &mut self,
        key: Key,
        stream: &E::Stream,
        fingerprint: u64,
        body: &mut Body<'_, E::Stream>,
    ) -> Result<Outcome> {
        if !self.settings.on || self.failed || self.settings.max == 0 {
            let outcome = self.eager(stream, body);
            self.publish();
            return outcome;
        }
        if let Some(fp) = self.fingerprint {
            if fp != fingerprint {
                self.drop_all();
            }
        }
        self.fingerprint = Some(fingerprint);
        self.tick += 1;

        if let Some(idx) = self.entries.iter().position(|e| e.key == key) {
            self.entries[idx].used = self.tick;
            if self.engine.refresh_supported() {
                let entry = &mut self.entries[idx];
                let res = self.engine.refresh(&mut entry.exec, stream, body);
                let fresh = match res {
                    Ok(Refresh::Unchanged) => true,
                    Ok(Refresh::Replaced(new)) => {
                        entry.exec = new;
                        true
                    }
                    Err(_) => false,
                };
                let verdict = match self.agreed(fresh) {
                    Ok(v) => v,
                    Err(e) => {
                        self.publish();
                        return Err(e);
                    }
                };
                if !verdict {
                    self.failed = true;
                    self.drop_all();
                    let outcome = self.eager(stream, body);
                    self.publish();
                    return outcome;
                }
            }
            let launched = self.engine.launch(&self.entries[idx].exec, stream);
            match launched {
                Ok(()) => {
                    self.stats.replayed += 1;
                    self.publish();
                    Ok(Outcome::Replayed)
                }
                Err(e) => {
                    self.publish();
                    Err(e)
                }
            }
        } else {
            let outcome = self.miss(key, stream, fingerprint, body);
            self.publish();
            outcome
        }
    }

    fn miss(
        &mut self,
        key: Key,
        stream: &E::Stream,
        _fingerprint: u64,
        body: &mut Body<'_, E::Stream>,
    ) -> Result<Outcome> {
        // A miss: room on every rank (a host map that cannot grow is none),
        // else shed a quarter and lower the cap.
        let reserved = self.entries.try_reserve(1).is_ok() && {
            #[cfg(test)]
            {
                self.reserve_ok.unwrap_or(true)
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        let room_here = reserved && match self.room.as_mut() {
            Some(f) => f(),
            None => true,
        };
        let verdict = self.agreed(room_here)?;
        if !verdict {
            self.under_floor(room_here);
            if self.settings.hold {
                return self.eager(stream, body);
            }
            if self.entries.len() > self.settings.min_keep as usize {
                let drop = (self.entries.len() / 4).max(1);
                for _ in 0..drop {
                    if self.entries.len() > self.settings.min_keep as usize {
                        self.evict_oldest(stream)?;
                    }
                }
            }
            self.cap = self.entries.len().max(self.settings.min_keep as usize) as u32;
            return self.eager(stream, body);
        }
        if self.under {
            self.under = false;
        }
        if self.cap < self.settings.max {
            self.cap = self.settings.max;
        }
        while self.entries.len() >= self.cap as usize {
            self.evict_oldest(stream)?;
        }
        let before = self.avail();
        let captured = self.engine.capture(stream, body);
        let mut owned = captured.ok();
        let verdict = match self.agreed(owned.is_some()) {
            Ok(v) => v,
            Err(e) => {
                if let Some(exec) = owned {
                    self.engine.free(exec);
                }
                return Err(e);
            }
        };
        if !verdict {
            if let Some(exec) = owned {
                self.engine.free(exec);
            }
            self.failed = true;
            self.drop_all();
            return self.eager(stream, body);
        }
        let Some(exec) = owned.take() else {
            self.failed = true;
            self.drop_all();
            return self.eager(stream, body);
        };
        let tick = self.tick;
        self.entries.push(Entry {
            key,
            exec,
            used: tick,
        });
        self.engine.launch(&self.entries.last().expect("just pushed").exec, stream)?;
        self.stats.captured += 1;
        if let Some(b) = before {
            if let Some(a) = self.avail() {
                self.stats.capture_mib = (b - a) * 1024.0;
            }
        }
        Ok(Outcome::Captured)
    }
}

/// FNV-1a over the addresses a body captures (buffer bases, sizes): the
/// fingerprint `run` compares, on one rank only.
///
/// Upstream: `graph_cache.zig:313  pub fn fingerprintOf`.
pub fn fingerprint_of(words: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &w in words {
        let mut x = w;
        for _ in 0..8 {
            h = (h ^ (x & 0xff)).wrapping_mul(0x100000001b3);
            x >>= 8;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    use std::rc::Rc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    type TestResult<T = ()> = std::result::Result<T, CacheError>;

    fn err(msg: &str) -> CacheError {
        CacheError::Engine(msg.to_string())
    }

    /// Upstream's `Fake` engine (graph_cache.zig:322).
    struct Fake {
        captures: u32,
        launches: u32,
        live: u32,
        fail_capture: bool,
        slots: Vec<u8>,
    }

    impl Fake {
        fn new() -> Self {
            Fake {
                captures: 0,
                launches: 0,
                live: 0,
                fail_capture: false,
                slots: vec![0; 64],
            }
        }
    }

    impl Engine for Fake {
        type Exec = usize;
        type Stream = ();

        fn capture(
            &mut self,
            _stream: &(),
            _body: &mut Body<'_, ()>,
        ) -> Result<usize> {
            if self.fail_capture {
                return Err(err("CaptureFailed"));
            }
            self.captures += 1;
            self.live += 1;
            Ok((self.captures as usize) % self.slots.len())
        }

        fn launch(&mut self, _exec: &usize, _stream: &()) -> Result<()> {
            self.launches += 1;
            Ok(())
        }

        fn free(&mut self, _exec: usize) {
            self.live -= 1;
        }
    }

    /// Upstream's `Ran` body (graph_cache.zig:354).
    struct Ran {
        n: Rc<Cell<u32>>,
    }

    impl Ran {
        fn new() -> (Self, Rc<Cell<u32>>) {
            let n = Rc::new(Cell::new(0));
            (Ran { n: Rc::clone(&n) }, n)
        }

        fn body<'s>(&'s mut self) -> impl FnMut(&()) -> TestResult + 's {
            let n = Rc::clone(&self.n);
            move |_| {
                n.set(n.get() + 1);
                Ok(())
            }
        }
    }

    /// Upstream: `graph_cache.zig:393` "capture on first use, replay after,
    /// LRU at the cap".
    #[test]
    fn capture_on_first_use_replay_after_lru_at_the_cap() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, ran) = Ran::new();
        let mut c = Cache::init(&mut f, Settings { max: 2, ..Settings::default() });
        assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Replayed);
        assert_eq!(c.run(2u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        let _ = c.run(1u32, &(), 7, &mut r.body()); // 1 is now the most recent
        assert_eq!(c.run(3u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        assert!(c.has(&1) && c.has(&3) && !c.has(&2));
        assert_eq!(ran.get(), 0); // the body never ran eagerly
        assert_eq!(c.engine().live, 2);
        assert_eq!(c.engine().launches, 5);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:410` "a new fingerprint drops every graph".
    #[test]
    fn a_new_fingerprint_drops_every_graph() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let mut c = Cache::init(&mut f, Settings::default());
        let _ = c.run(1u32, &(), 7, &mut r.body()).unwrap();
        let _ = c.run(2u32, &(), 7, &mut r.body()).unwrap();
        assert_eq!(c.run(1u32, &(), 8, &mut r.body()).unwrap(), Outcome::Captured);
        assert_eq!(c.count(), 1);
        assert_eq!(c.engine().live, 1);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:432` "a capture failing on another rank
    /// turns graphs off here too".
    #[test]
    fn a_capture_failing_on_another_rank_turns_graphs_off_here_too() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let mut peer = vec![true, true, true, false].into_iter();
        let mut c = Cache::init(&mut f, Settings::default());
        c.agree = Some(Box::new(move |ok| Ok(ok && peer.next().unwrap_or(false))));
        assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        assert_eq!(c.run(2u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        assert!(c.failed);
        assert_eq!(c.engine().live, 0); // this rank's good graphs are freed as well
        assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        assert_eq!(r.n.get(), 2);
        c.deinit();
    }

    struct RoomFlag(Rc<Cell<bool>>);
    impl RoomFlag {
        fn new(on: bool) -> Self {
            RoomFlag(Rc::new(Cell::new(on)))
        }
        fn room(&self) -> impl FnMut() -> bool + 'static {
            let flag = Rc::clone(&self.0);
            move || flag.get()
        }
        fn set(&self, on: bool) {
            self.0.set(on);
        }
    }

    /// Upstream: `graph_cache.zig:461` "below the memory floor the least
    /// recent quarter goes, the cap follows, the step runs eagerly".
    #[test]
    fn below_the_memory_floor_the_least_recent_quarter_goes() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let flag = RoomFlag::new(true);
        let mut c = Cache::init(&mut f, Settings { max: 48, min_keep: 2, ..Settings::default() });
        c.room = Some(Box::new(flag.room()));
        for k in 0..8u32 {
            let _ = c.run(k, &(), 7, &mut r.body()).unwrap();
        }
        flag.set(false);
        assert_eq!(c.run(100u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        assert_eq!(c.count(), 6);
        assert_eq!(c.cap(), 6);
        assert!(!c.has(&0) && !c.has(&1) && c.has(&7));
        flag.set(true);
        // room again: the cap is back to max, the miss captures without evicting
        assert_eq!(c.run(100u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        assert_eq!(c.count(), 7);
        assert_eq!(c.cap(), 48);
        assert!(c.has(&7) && c.has(&2));
        assert_eq!(c.stats.floor_hits, 1);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:485` "a dip under the floor does not
    /// leave later keys churning once memory is back".
    #[test]
    fn a_dip_under_the_floor_does_not_leave_later_keys_churning() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let flag = RoomFlag::new(true);
        let mut c = Cache::init(&mut f, Settings { max: 16, min_keep: 2, ..Settings::default() });
        c.room = Some(Box::new(flag.room()));
        for k in 0..12u32 {
            let _ = c.run(k, &(), 7, &mut r.body()).unwrap();
        }
        flag.set(false); // a long prompt's workspace held
        let _ = c.run(200u32, &(), 7, &mut r.body()).unwrap();
        flag.set(true); // freed: the decode after it meets 12 new keys, then replays them
        let before = c.stats.evicted;
        for k in 0..12u32 {
            let _ = c.run(300 + k, &(), 7, &mut r.body()).unwrap();
        }
        for k in 0..12u32 {
            assert_eq!(c.run(300 + k, &(), 7, &mut r.body()).unwrap(), Outcome::Replayed);
        }
        assert_eq!(c.cap(), 16);
        // only what the cap of 16 forces: 9 left after the dip + 12 new = 21 -> 5 evictions
        assert_eq!(c.stats.evicted, before + 5);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:507` "hold - below the floor a miss runs
    /// eagerly, nothing is evicted, the held keys replay".
    #[test]
    fn hold_below_the_floor_runs_eagerly_and_held_keys_replay() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let flag = RoomFlag::new(true);
        let mut c = Cache::init(
            &mut f,
            Settings { max: 48, min_keep: 2, hold: true, ..Settings::default() },
        );
        c.room = Some(Box::new(flag.room()));
        for k in 0..8u32 {
            let _ = c.run(k, &(), 7, &mut r.body()).unwrap();
        }
        flag.set(false);
        assert_eq!(c.run(100u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        assert_eq!(c.run(101u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        assert_eq!(c.count(), 8);
        assert_eq!(c.cap(), 48);
        for k in 0..8u32 {
            assert_eq!(c.run(k, &(), 7, &mut r.body()).unwrap(), Outcome::Replayed);
        }
        assert_eq!(c.stats.evicted, 0);
        assert_eq!(c.stats.floor_hits, 2);
        flag.set(true);
        assert_eq!(c.run(100u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        assert_eq!(c.count(), 9);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:528` "the floor's enter / under / leave
    /// state and its counts, as /health reads them".
    #[test]
    fn the_floors_enter_under_leave_state_and_its_counts_as_health_reads_them() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let flag = RoomFlag::new(true);
        let mut c = Cache::init(
            &mut f,
            Settings { max: 48, hold: true, ..Settings::default() },
        );
        c.room = Some(Box::new(flag.room()));
        c.name = "test floor".to_string();
        for k in 0..4u32 {
            let _ = c.run(k, &(), 7, &mut r.body()).unwrap();
        }
        assert!(!c.under);
        flag.set(false);
        for k in 0..(REPORT_EVERY + 3) {
            let _ = c.run(1000 + k as u32, &(), 7, &mut r.body()).unwrap();
        }
        assert!(c.under);
        assert_eq!(c.under_eager, REPORT_EVERY + 3);
        // the held keys replay under the floor and leave the state alone
        assert_eq!(c.run(2u32, &(), 7, &mut r.body()).unwrap(), Outcome::Replayed);
        assert!(c.under);
        let mut out = [Snapshot::default(); 8];
        let n = snapshots(&mut out);
        let mine = out[..n]
            .iter()
            .find(|x| x.name() == b"test floor")
            .expect("published");
        assert_eq!(
            mine.counts,
            registry::Counts {
                held: 4,
                captured: 4,
                replayed: 1,
                eager: REPORT_EVERY + 3,
                floor_hits: REPORT_EVERY + 3,
                under: true,
            }
        );
        // room again: the next miss captures and the floor is left; the counts keep their totals
        flag.set(true);
        assert_eq!(c.run(2000u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
        assert!(!c.under);
        assert_eq!(c.stats.floor_hits, REPORT_EVERY + 3);
        // a second dip starts its own count
        flag.set(false);
        let _ = c.run(3000u32, &(), 7, &mut r.body()).unwrap();
        assert_eq!(c.under_eager, 1);
        flag.set(true);
        c.deinit();
    }

    /// Upstream: `meterFn` (graph_cache.zig:572): each read sees a quarter
    /// GiB less, so a capture's before and after differ by that.
    struct Meter {
        gib: Rc<Cell<f64>>,
        reads: Rc<Cell<u32>>,
    }

    impl Meter {
        fn new() -> Self {
            Meter {
                gib: Rc::new(Cell::new(100.0)),
                reads: Rc::new(Cell::new(0)),
            }
        }
        fn meter(&self) -> impl FnMut() -> Option<f64> + 'static {
            let gib = Rc::clone(&self.gib);
            let reads = Rc::clone(&self.reads);
            move || {
                reads.set(reads.get() + 1);
                let seen = gib.get();
                gib.set(seen - 0.25);
                Some(seen)
            }
        }
    }

    /// Upstream: `graph_cache.zig:583` "the meter prices a capture, replays
    /// never read it, a freed cache leaves the snapshots".
    #[test]
    fn the_meter_prices_a_capture_replays_never_read_it_and_freed_cache_leaves_snapshots() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let meter = Meter::new();
        let mut out = [Snapshot::default(); 8];
        let others = snapshots(&mut out);
        {
            let mut c = Cache::init(&mut f, Settings { max: 4, ..Settings::default() });
            c.meter = Some(Box::new(meter.meter()));
            c.name = "metered".to_string();
            meter.reads.set(0);
            assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Captured);
            assert_eq!(c.stats.capture_mib, 256.0);
            assert_eq!(meter.reads.get(), 2);
            assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Replayed);
            assert_eq!(meter.reads.get(), 2);
            assert_eq!(snapshots(&mut out), others + 1);
            let mine = out[..others + 1]
                .iter()
                .find(|x| x.name() == b"metered")
                .expect("published");
            assert_eq!(mine.counts.replayed, 1);
            c.deinit();
        }
        assert_eq!(snapshots(&mut out), others);
    }

    /// Upstream: `graph_cache.zig:606` "off runs every step eagerly".
    #[test]
    fn off_runs_every_step_eagerly() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let mut c = Cache::init(&mut f, Settings { on: false, ..Settings::default() });
        assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        assert_eq!(c.engine().captures, 0);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:616` "TF_GRAPH_CACHE=0 or off turns a
    /// family's cache off without a rebuild; anything else leaves it".
    #[test]
    fn tf_graph_cache_0_or_off_turns_a_cache_off_without_a_rebuild() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let on = Settings::default();
        for v in ["0", "off", "OFF"] {
            assert!(!on.operator(Some(v)).on);
        }
        for v in [None, Some("1"), Some("on"), Some("")] {
            assert!(on.operator(v).on);
        }
        // the operator only turns a cache off
        assert!(!Settings { on: false, ..Settings::default() }.operator(Some("1")).on);
        let mut f = Fake::new();
        let (mut r, _) = Ran::new();
        let mut c = Cache::init(&mut f, on.operator(Some("off")));
        for _ in 0..3 {
            assert_eq!(c.run(1u32, &(), 7, &mut r.body()).unwrap(), Outcome::Eager);
        }
        assert_eq!(c.engine().captures, 0);
        c.deinit();
    }

    /// Upstream: `graph_cache.zig:635` "fingerprint".
    #[test]
    fn fingerprint_of_words_differs_when_order_differs() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        assert_ne!(fingerprint_of(&[1, 2]), fingerprint_of(&[2, 1]));
    }

    // -- graph_cache_ranks_test.zig --------------------------------------------------------

    struct Board {
        votes: Mutex<[[bool; 16]; 2]>,
        cast: [AtomicU32; 2],
        wait: Duration,
    }

    impl Board {
        fn new(wait: Duration) -> Self {
            Board {
                votes: Mutex::new([[false; 16]; 2]),
                cast: [AtomicU32::new(0), AtomicU32::new(0)],
                wait,
            }
        }

        fn vote(&self, rank: usize, ok: bool) -> TestResult<bool> {
            let r = self.cast[rank].load(Ordering::Relaxed) as usize;
            if r == 16 {
                return Err(CacheError::Agree("TooManyVotes".to_string()));
            }
            self.votes.lock().unwrap()[rank][r] = ok;
            self.cast[rank].store((r + 1) as u32, Ordering::Release);
            let other = 1 - rank;
            let deadline = Instant::now() + self.wait;
            while (self.cast[other].load(Ordering::Acquire) as usize) <= r {
                if Instant::now() > deadline {
                    return Err(CacheError::Agree("PeerNeverVoted".to_string()));
                }
                std::thread::yield_now();
            }
            Ok(ok && self.votes.lock().unwrap()[other][r])
        }

        fn cast_of(&self, rank: usize) -> u32 {
            self.cast[rank].load(Ordering::Acquire)
        }
    }

    struct RankEngine {
        captures: u32,
        live: u32,
    }

    impl RankEngine {
        fn new() -> Self {
            RankEngine { captures: 0, live: 0 }
        }
    }

    impl Engine for RankEngine {
        type Exec = usize;
        type Stream = ();

        fn capture(&mut self, _: &(), _: &mut Body<'_, ()>) -> Result<usize> {
            self.captures += 1;
            self.live += 1;
            Ok(self.captures as usize)
        }
        fn launch(&mut self, _: &usize, _: &()) -> Result<()> {
            Ok(())
        }
        fn free(&mut self, _: usize) {
            self.live -= 1;
        }
    }

    struct Rank<'b> {
        board: &'b Board,
        id: usize,
        engine: RankEngine,
        outcomes: Vec<Outcome>,
        err: Option<CacheError>,
    }

    impl<'b> Rank<'b> {
        fn new(board: &'b Board, id: usize) -> Self {
            Rank {
                board,
                id,
                engine: RankEngine::new(),
                outcomes: Vec::new(),
                err: None,
            }
        }

        fn steps(&mut self, settings: Settings, keys: &[u32]) {
            let mut c = Cache::init(&mut self.engine, settings);
            let board = self.board;
            let id = self.id;
            c.agree = Some(Box::new(move |ok| board.vote(id, ok)));
            for &k in keys {
                match c.run(k, &(), 7, &mut |_| Ok(())) {
                    Ok(o) => self.outcomes.push(o),
                    Err(e) => {
                        self.err = Some(e);
                        break;
                    }
                }
            }
            c.deinit();
        }
    }

    const RANK_KEYS: [u32; 5] = [1, 2, 1, 2, 1];

    /// Upstream: `graph_cache_ranks_test.zig:83` "equal enabled settings
    /// capture together and vote on each miss, never on a hit".
    #[test]
    fn ranks_equal_enabled_settings_capture_together_and_vote_only_on_misses() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let board = Board::new(Duration::from_secs(5));
        let s = Settings { max: 4, ..Settings::default() }.effective(None);
        let mut r0 = Rank::new(&board, 0);
        std::thread::scope(|scope| {
            let h = scope.spawn(|| {
                let mut r = Rank::new(&board, 1);
                r.steps(s, &RANK_KEYS);
                r
            });
            r0.steps(s, &RANK_KEYS);
            let r1 = h.join().unwrap();
            let want = [
                Outcome::Captured,
                Outcome::Captured,
                Outcome::Replayed,
                Outcome::Replayed,
                Outcome::Replayed,
            ];
            for r in [&r0, &r1] {
                assert!(r.err.is_none());
                assert_eq!(r.outcomes, want);
                assert_eq!(board.cast_of(r.id), 4); // two misses: room and capture each, hits none
                assert_eq!(r.engine.live, 0);
            }
        });
    }

    /// Upstream: `graph_cache_ranks_test.zig:101` "TF_GRAPH_CACHE 0, off
    /// and OFF are one effective setting, and an off cache never votes".
    #[test]
    fn ranks_tf_graph_cache_0_off_and_off_are_one_effective_setting_and_off_never_votes() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let d = Settings::default();
        let off = d.effective(Some("0")).digest();
        assert_eq!(off, d.effective(Some("off")).digest());
        assert_eq!(off, d.effective(Some("OFF")).digest());
        assert_eq!(
            off,
            Settings { max: 0, hold: true, ..Settings::default() }.digest()
        );
        assert_ne!(off, d.effective(None).digest());
        let held = Settings { hold: true, min_keep: 2, ..Settings::default() };
        assert_eq!(
            held.digest(),
            Settings { hold: true, min_keep: 30, ..Settings::default() }.digest()
        );
        assert_eq!(d.effective(Some("1")).digest(), d.effective(None).digest());
        let board = Board::new(Duration::ZERO);
        let mut r0 = Rank::new(&board, 0);
        let mut r1 = Rank::new(&board, 1);
        r0.steps(d.effective(Some("0")), &RANK_KEYS);
        r1.steps(d.effective(Some("OFF")), &RANK_KEYS);
        for r in [&r0, &r1] {
            assert!(r.err.is_none());
            assert_eq!(r.outcomes, vec![Outcome::Eager; RANK_KEYS.len()]);
            assert_eq!(board.cast_of(r.id), 0);
            assert_eq!(r.engine.captures, 0);
        }
    }

    /// Upstream: `graph_cache_ranks_test.zig:125` "one rank switched off
    /// leaves the other waiting at its first miss; digests show it first".
    #[test]
    fn ranks_one_rank_switched_off_leaves_the_other_waiting_at_its_first_miss() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let d = Settings::default();
        assert_ne!(d.effective(None).digest(), d.effective(Some("off")).digest());
        let board = Board::new(Duration::from_millis(50));
        let mut off = Rank::new(&board, 1);
        off.steps(d.effective(Some("off")), &RANK_KEYS);
        assert!(off.err.is_none());
        assert_eq!(board.cast_of(1), 0); // the off rank ran every step eagerly without a vote
        let mut on = Rank::new(&board, 0);
        on.steps(d.effective(None), &RANK_KEYS);
        assert_eq!(on.err, Some(CacheError::Agree("PeerNeverVoted".to_string())));
        assert_eq!(board.cast_of(0), 1);
        assert_eq!(on.engine.live, 0);
    }

    // -- graph_cache_refresh_test.zig ------------------------------------------------------

    struct RefreshEngine {
        captures: u32,
        refreshes: u32,
        launched: Option<usize>,
        launches: u32,
        live: u32,
        fail_refresh: bool,
        reshape: bool,
        slots: u32,
    }

    impl RefreshEngine {
        fn new() -> Self {
            RefreshEngine {
                captures: 0,
                refreshes: 0,
                launched: None,
                launches: 0,
                live: 0,
                fail_refresh: false,
                reshape: false,
                slots: 8,
            }
        }
    }

    impl Engine for RefreshEngine {
        type Exec = usize;
        type Stream = ();

        fn capture(&mut self, _: &(), body: &mut Body<'_, ()>) -> Result<usize> {
            // a capture records the body: its host side runs, nothing launches
            body(&())?;
            self.captures += 1;
            self.live += 1;
            Ok((self.live as usize) % self.slots as usize)
        }

        fn refresh(
            &mut self,
            exec: &mut usize,
            _: &(),
            body: &mut Body<'_, ()>,
        ) -> Result<Refresh<usize>> {
            if self.fail_refresh {
                return Err(err("CaptureFailed"));
            }
            body(&())?;
            self.refreshes += 1;
            if !self.reshape {
                return Ok(Refresh::Unchanged);
            }
            self.reshape = false;
            self.live -= 1;
            self.live += 1;
            let new = (self.live as usize + 3) % self.slots as usize;
            *exec = new;
            Ok(Refresh::Replaced(new))
        }

        fn launch(&mut self, exec: &usize, _: &()) -> Result<()> {
            self.launched = Some(*exec);
            self.launches += 1;
            Ok(())
        }

        fn free(&mut self, _: usize) {
            self.live -= 1;
        }

        fn refresh_supported(&self) -> bool {
            true
        }
    }

    /// Upstream: `graph_cache_refresh_test.zig:47` "each hit records the
    /// body once, votes and launches what the refresh returned".
    #[test]
    fn refresh_each_hit_records_the_body_once_votes_and_launches_what_refresh_returns() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut f = RefreshEngine::new();
        let vertices = Rc::new(Cell::new(0u32));
        let v2 = Rc::clone(&vertices);
        let mut c = Cache::init(&mut f, Settings { on: true, max: 4, ..Settings::default() });
        c.agree = Some(Box::new(move |ok| {
            v2.set(v2.get() + 1);
            Ok(ok)
        }));
        let runs = Rc::new(Cell::new(0u32));
        let mut body = {
            let runs = Rc::clone(&runs);
            move |_: &()| {
                runs.set(runs.get() + 1);
                Ok(())
            }
        };
        assert_eq!(c.run(7u32, &(), 1, &mut body).unwrap(), Outcome::Captured);
        for _ in 0..3 {
            assert_eq!(c.run(7u32, &(), 1, &mut body).unwrap(), Outcome::Replayed);
        }
        assert_eq!(
            [c.engine().captures, c.engine().refreshes, c.engine().launches, runs.get()],
            [1, 3, 4, 4]
        );
        assert_eq!(vertices.get(), 1 + 1 + 3); // the miss's room and capture, then every hit
        // launches of another shape: the refresh's new executable is the one launched and held
        c.engine_mut().reshape = true;
        let _ = c.run(7u32, &(), 1, &mut body).unwrap();
        let swapped = c.engine().launched;
        let _ = c.run(7u32, &(), 1, &mut body).unwrap();
        assert_eq!(c.engine().launched, swapped);
        assert_eq!(c.engine().live, 1);
        c.deinit();
    }

    /// Upstream: `graph_cache_refresh_test.zig:76` "a failed record on any
    /// rank sends every rank eager, the graphs freed, for good".
    #[test]
    fn refresh_a_failed_record_on_any_rank_sends_every_rank_eager_for_good() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        for here in [true, false] {
            let mut f = RefreshEngine::new();
            let votes = Rc::new(Cell::new((true, 0u32))); // others, taken
            let v = Rc::clone(&votes);
            let mut c = Cache::init(&mut f, Settings { on: true, max: 4, ..Settings::default() });
            c.agree = Some(Box::new(move |ok| {
                let (others, taken) = v.get();
                v.set((others, taken + 1));
                Ok(ok && others)
            }));
            let runs = Rc::new(Cell::new(0u32));
            let r2 = Rc::clone(&runs);
            let mut body = move |_: &()| {
                r2.set(r2.get() + 1);
                Ok(())
            };
            let _ = c.run(3u32, &(), 1, &mut body).unwrap();
            if here {
                c.engine_mut().fail_refresh = true;
            } else {
                votes.set((false, votes.get().1)); // another rank's
            }
            assert_eq!(c.run(3u32, &(), 1, &mut body).unwrap(), Outcome::Eager);
            assert_eq!(c.engine().live, 0);
            c.engine_mut().fail_refresh = false;
            votes.set((true, votes.get().1));
            let taken = votes.get().1;
            assert_eq!(c.run(3u32, &(), 1, &mut body).unwrap(), Outcome::Eager);
            assert_eq!(votes.get().1, taken); // an off cache never votes again
            assert_eq!(c.engine().launches, 1); // only the capture's launch ever ran a graph
            c.deinit();
        }
    }

    /// Upstream: `graph_cache_refresh_test.zig:105` "an engine without
    /// refresh replays as captured, as before".
    #[test]
    fn refresh_an_engine_without_refresh_replays_as_captured() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        struct NoRefresh(RefreshEngine);
        impl Engine for NoRefresh {
            type Exec = usize;
            type Stream = ();
            fn capture(&mut self, s: &(), b: &mut Body<'_, ()>) -> Result<usize> {
                self.0.capture(s, b)
            }
            fn launch(&mut self, e: &usize, s: &()) -> Result<()> {
                self.0.launch(e, s)
            }
            fn free(&mut self, e: usize) {
                self.0.free(e)
            }
        }
        let mut f = NoRefresh(RefreshEngine::new());
        let mut c = Cache::init(&mut f, Settings { on: true, max: 4, ..Settings::default() });
        let runs = Rc::new(Cell::new(0u32));
        let r2 = Rc::clone(&runs);
        let mut body = move |_: &()| {
            r2.set(r2.get() + 1);
            Ok(())
        };
        let _ = c.run(1u32, &(), 1, &mut body).unwrap();
        for _ in 0..3 {
            assert_eq!(c.run(1u32, &(), 1, &mut body).unwrap(), Outcome::Replayed);
        }
        assert_eq!([c.engine().0.captures, c.engine().0.refreshes, runs.get()], [1, 0, 1]);
        c.deinit();
    }

    /// Recording-launches engine for upstream `graph_cache_refresh_test.zig:133`.
    struct RecordingEngine {
        sink: Rc<std::cell::RefCell<Rc<std::cell::RefCell<Vec<u64>>>>>,
        log: Rc<std::cell::RefCell<Vec<u64>>>,
        recorded: Vec<Rc<std::cell::RefCell<Vec<u64>>>>,
        live: Vec<bool>,
    }

    impl RecordingEngine {
        fn new() -> Self {
            let log = Rc::new(std::cell::RefCell::new(Vec::new()));
            RecordingEngine {
                sink: Rc::new(std::cell::RefCell::new(Rc::clone(&log))),
                log,
                recorded: Vec::new(),
                live: Vec::new(),
            }
        }
    }

    impl Engine for RecordingEngine {
        type Exec = usize;
        type Stream = ();

        fn capture(&mut self, _: &(), body: &mut Body<'_, ()>) -> Result<usize> {
            let r = Rc::new(std::cell::RefCell::new(Vec::new()));
            *self.sink.borrow_mut() = Rc::clone(&r);
            body(&())?;
            *self.sink.borrow_mut() = Rc::clone(&self.log);
            self.recorded.push(r);
            self.live.push(true);
            Ok(self.recorded.len() - 1)
        }

        fn refresh(
            &mut self,
            exec: &mut usize,
            _: &(),
            body: &mut Body<'_, ()>,
        ) -> Result<Refresh<usize>> {
            let r = Rc::clone(&self.recorded[*exec]);
            r.borrow_mut().clear();
            *self.sink.borrow_mut() = Rc::clone(&r);
            body(&())?;
            *self.sink.borrow_mut() = Rc::clone(&self.log);
            Ok(Refresh::Unchanged)
        }

        fn launch(&mut self, exec: &usize, _: &()) -> Result<()> {
            self.log
                .borrow_mut()
                .extend_from_slice(&self.recorded[*exec].borrow());
            Ok(())
        }

        fn free(&mut self, exec: usize) {
            self.live[exec] = false;
        }

        fn refresh_supported(&self) -> bool {
            true
        }
    }

    /// Upstream: `graph_cache_refresh_test.zig:160` "eager and graphed
    /// steps launch the same kernels with each step's own arguments".
    #[test]
    fn refresh_eager_and_graphed_steps_launch_the_same_kernels_with_each_steps_arguments() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut logs: Vec<Vec<u64>> = Vec::new();
        for graphed in [false, true] {
            let mut e = RecordingEngine::new();
            let mut c = Cache::init(&mut e, Settings { on: graphed, max: 4, ..Settings::default() });
            for step in 0..6u64 {
                let pos = 100 + step;
                let sink = Rc::clone(&c.engine().sink);
                let mut body = move |_: &()| {
                    let target = Rc::clone(&sink.borrow());
                    target.borrow_mut().extend_from_slice(&[1, 0, 2, pos, 3, 0]);
                    Ok(())
                };
                let _ = c.run((step % 2) as u32, &(), 1, &mut body).unwrap();
            }
            logs.push(c.engine().log.borrow().clone());
            c.deinit();
        }
        assert_eq!(logs[0], logs[1]);
        assert_eq!(logs[1].len(), 6 * 6);
        assert_eq!(logs[1][logs[1].len() - 3], 105); // the last step's own position
    }

    // -- graph_cache_shapes_test.zig -------------------------------------------------------

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Shape {
        rows: u8,
        ctx: u8,
    }

    const SHAPES: [Shape; 12] = [
        Shape { rows: 1, ctx: 0 },
        Shape { rows: 4, ctx: 0 },
        Shape { rows: 8, ctx: 0 },
        Shape { rows: 1, ctx: 1 },
        Shape { rows: 4, ctx: 1 },
        Shape { rows: 16, ctx: 1 },
        Shape { rows: 2, ctx: 2 },
        Shape { rows: 3, ctx: 2 },
        Shape { rows: 5, ctx: 3 },
        Shape { rows: 7, ctx: 3 },
        Shape { rows: 12, ctx: 4 },
        Shape { rows: 16, ctx: 4 },
    ];

    /// Upstream `word` (graph_cache_shapes_test.zig:18): what row `r` of a
    /// step of `s` writes under fingerprint `fp`. Upstream hashes with
    /// Wyhash; any fixed keyed hash separates rows/shapes the same way.
    fn word(s: Shape, r: usize, fp: u64) -> u64 {
        let mut h = DefaultHasher::new();
        fp.hash(&mut h);
        s.rows.hash(&mut h);
        s.ctx.hash(&mut h);
        (r as u8).hash(&mut h);
        h.finish()
    }

    struct Graph {
        rows: usize,
        words: [u64; 16],
        live: bool,
    }

    struct Device {
        out: [u64; 16],
        recording: Option<usize>,
        graphs: Vec<Graph>,
        live: usize,
        eager_steps: usize,
        replays: usize,
    }

    impl Device {
        fn new() -> Self {
            Device {
                out: [0; 16],
                recording: None,
                graphs: Vec::new(),
                live: 0,
                eager_steps: 0,
                replays: 0,
            }
        }

        fn emit(&mut self, r: usize, w: u64) {
            if let Some(i) = self.recording {
                self.graphs[i].words[r] = w;
                self.graphs[i].rows = r + 1;
            } else {
                self.out[r] = w;
            }
        }
    }

    #[derive(Clone)]
    struct ShapeEngine {
        dev: Rc<std::cell::RefCell<Device>>,
    }

    impl Engine for ShapeEngine {
        type Exec = usize;
        type Stream = ();

        fn capture(&mut self, _: &(), body: &mut Body<'_, ()>) -> Result<usize> {
            let idx = {
                let mut d = self.dev.borrow_mut();
                let idx = d.graphs.len();
                d.graphs.push(Graph {
                    rows: 0,
                    words: [0; 16],
                    live: true,
                });
                d.live += 1;
                d.recording = Some(idx);
                idx
            };
            let res = body(&());
            {
                let mut d = self.dev.borrow_mut();
                d.recording = None;
                if res.is_err() {
                    d.graphs[idx].live = false;
                    d.live -= 1;
                }
            }
            res?;
            Ok(idx)
        }

        fn launch(&mut self, exec: &usize, _: &()) -> Result<()> {
            let mut d = self.dev.borrow_mut();
            let g = &d.graphs[*exec];
            assert!(g.live);
            let rows = g.rows;
            let words = g.words;
            for (r, w) in words[..rows].iter().enumerate() {
                d.out[r] = *w;
            }
            d.replays += 1;
            Ok(())
        }

        fn free(&mut self, exec: usize) {
            let mut d = self.dev.borrow_mut();
            assert!(d.graphs[exec].live);
            d.graphs[exec].live = false;
            d.live -= 1;
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    /// Upstream: `replayAfterOthers` (graph_cache_shapes_test.zig:136).
    fn replay_after_others(
        settings: Settings,
        seed: u64,
        steps: usize,
        pressure: bool,
    ) -> Stats {
        let dev = Rc::new(std::cell::RefCell::new(Device::new()));
        let engine = ShapeEngine { dev: Rc::clone(&dev) };
        let room = Rc::new(Cell::new(true));
        let mut c = Cache::init(engine, settings);
        {
            let room = Rc::clone(&room);
            c.room = Some(Box::new(move || room.get()));
        }
        let mut rng = Rng(seed.max(1));
        let mut fp: u64 = 7;
        let mut prev: Option<Shape> = None;
        let mut switched = 0usize;
        for _ in 0..steps {
            if rng.next() % 97 == 0 {
                fp += 1; // buffers moved: every graph goes
            }
            if pressure {
                room.set(rng.next() % 9 != 0);
            }
            let s = SHAPES[(rng.next() as usize) % SHAPES.len()];
            let dev_in = Rc::clone(&dev);
            {
                let mut d = dev_in.borrow_mut();
                d.out = [0xdead; 16]; // a predecessor's rows are no help
            }
            let mut body = move |_: &()| {
                if dev_in.borrow().recording.is_none() {
                    dev_in.borrow_mut().eager_steps += 1;
                }
                for r in 0..s.rows as usize {
                    dev_in.borrow_mut().emit(r, word(s, r, fp));
                }
                Ok(())
            };
            let outcome = c.run(s, &(), fp, &mut body).unwrap();
            {
                let d = dev.borrow();
                for (r, &x) in d.out[..s.rows as usize].iter().enumerate() {
                    assert_eq!(word(s, r, fp), x);
                }
            }
            assert_eq!(c.count(), dev.borrow().live);
            if let Some(p) = prev {
                if p != s {
                    switched += 1;
                }
            }
            prev = Some(s);
            let _ = outcome;
        }
        assert!(switched > steps / 2);
        let stats = c.stats();
        c.drop_all();
        assert_eq!(dev.borrow().live, 0);
        c.deinit();
        stats
    }

    /// Upstream: `graph_cache_shapes_test.zig:170` "a replay after a
    /// predecessor of another shape writes its own shape's eager rows".
    #[test]
    fn shapes_replay_after_a_predecessor_of_another_shape_writes_its_own_eager_rows() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let st = replay_after_others(Settings { max: 48, ..Settings::default() }, 2138, 4000, false);
        assert!(st.replayed > 3000 && st.captured >= SHAPES.len() as u64 && st.eager == 0);
        assert!(st.dropped > 0); // fingerprint changes recaptured every shape
    }

    /// Upstream: `graph_cache_shapes_test.zig:177` "under a cap smaller than
    /// the shapes, evicted keys recapture and never replay another's graph".
    #[test]
    fn shapes_under_a_cap_smaller_than_the_shapes_recaptures_and_never_replays_anothers_graph() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        for max in [1u32, 2, 5] {
            let st = replay_after_others(
                Settings { max, min_keep: 1, ..Settings::default() },
                2138 + max as u64,
                4000,
                false,
            );
            assert!(st.evicted > 100 && st.replayed > 0);
        }
    }

    /// Upstream: `graph_cache_shapes_test.zig:187` "under the memory floor,
    /// shed or held, eager and replayed steps write the same rows".
    #[test]
    fn shapes_under_the_memory_floor_shed_or_held_write_the_same_rows() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        for hold in [false, true] {
            let st = replay_after_others(
                Settings { max: 6, min_keep: 2, hold, ..Settings::default() },
                2138 + u64::from(hold),
                4000,
                true,
            );
            assert!(st.eager > 100 && st.replayed > 100 && st.floor_hits > 100);
        }
    }

    // -- graph_cache_regression_test.zig ---------------------------------------------------

    struct RegEngine {
        captures: usize,
        live: usize,
        launches: usize,
    }

    impl RegEngine {
        fn new() -> Self {
            RegEngine { captures: 0, live: 0, launches: 0 }
        }
    }

    impl Engine for RegEngine {
        type Exec = usize;
        type Stream = ();
        fn capture(&mut self, _: &(), _: &mut Body<'_, ()>) -> Result<usize> {
            self.captures += 1;
            self.live += 1;
            Ok(self.captures)
        }
        fn launch(&mut self, _: &usize, _: &()) -> Result<()> {
            self.launches += 1;
            Ok(())
        }
        fn free(&mut self, _: usize) {
            assert!(self.live > 0);
            self.live -= 1;
        }
    }

    struct PeerState {
        verdicts: Vec<bool>,
        at: usize,
        throw_at: Option<usize>,
    }

    fn peer_agreement(
        state: Rc<std::cell::RefCell<PeerState>>,
    ) -> Box<dyn FnMut(bool) -> TestResult<bool>> {
        Box::new(move |ok| {
            let mut p = state.borrow_mut();
            let at = p.at;
            p.at += 1;
            if p.throw_at == Some(at) {
                return Err(CacheError::Agree("CollectiveFailed".to_string()));
            }
            if at >= p.verdicts.len() {
                return Err(CacheError::Agree("UnexpectedCollective".to_string()));
            }
            let verdict = p.verdicts[at];
            Ok(ok && verdict)
        })
    }

    /// Upstream: `graph_cache_regression_test.zig:62` "capture agreement
    /// throw frees the not-yet-inserted executable".
    #[test]
    fn regression_capture_agreement_throw_frees_the_not_yet_inserted_executable() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let p = Rc::new(std::cell::RefCell::new(PeerState {
            verdicts: vec![true, true],
            at: 0,
            throw_at: Some(1),
        }));
        let mut c = Cache::init(&mut e, Settings::default());
        c.agree = Some(peer_agreement(Rc::clone(&p)));
        let res = c.run(1u32, &(), 7, &mut |_| Ok(()));
        assert_eq!(res, Err(CacheError::Agree("CollectiveFailed".to_string())));
        assert_eq!(c.engine().captures, 1);
        assert_eq!(c.engine().live, 0);
        assert_eq!(c.count(), 0);
        assert_eq!(p.borrow().at, 2);
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:78` "local map OOM
    /// declines before any capture and can recover". The failing allocator
    /// is modelled by the test reservation seam.
    #[test]
    fn regression_local_map_oom_declines_before_any_capture_and_can_recover() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let mut c = Cache::init(&mut e, Settings::default());
        c.reserve_ok = Some(false);
        assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Eager);
        c.reserve_ok = None;
        assert_eq!(c.engine().captures, 0);
        assert_eq!(c.engine().live, 0);
        assert!(!c.failed);
        assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Captured);
        assert_eq!(c.engine().live, 1);
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:93` "peer map OOM makes a
    /// locally prepared rank eager before capture".
    #[test]
    fn regression_peer_map_oom_makes_a_locally_prepared_rank_eager_before_capture() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let p = Rc::new(std::cell::RefCell::new(PeerState {
            verdicts: vec![false],
            at: 0,
            throw_at: None,
        }));
        let mut c = Cache::init(&mut e, Settings::default());
        c.agree = Some(peer_agreement(Rc::clone(&p)));
        let bodies = Rc::new(Cell::new(0u32));
        let b2 = Rc::clone(&bodies);
        assert_eq!(
            c.run(1u32, &(), 7, &mut |_| {
                b2.set(b2.get() + 1);
                Ok(())
            })
            .unwrap(),
            Outcome::Eager
        );
        assert_eq!(p.borrow().at, 1);
        assert_eq!(c.engine().captures, 0);
        assert_eq!(bodies.get(), 1);
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:105` "local OOM still
    /// contributes the room verdict".
    #[test]
    fn regression_local_oom_still_contributes_the_room_verdict() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let p = Rc::new(std::cell::RefCell::new(PeerState {
            verdicts: vec![true],
            at: 0,
            throw_at: None,
        }));
        let mut c = Cache::init(&mut e, Settings::default());
        c.agree = Some(peer_agreement(Rc::clone(&p)));
        c.reserve_ok = Some(false);
        assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Eager);
        assert_eq!(p.borrow().at, 1);
        assert_eq!(c.engine().captures, 0);
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:116` "hits make no
    /// collective; a fingerprint change shared by every rank recaptures".
    #[test]
    fn regression_hits_make_no_collective_and_a_shared_fingerprint_change_recaptures() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let p = Rc::new(std::cell::RefCell::new(PeerState {
            verdicts: vec![true; 6],
            at: 0,
            throw_at: None,
        }));
        let mut c = Cache::init(&mut e, Settings::default());
        c.agree = Some(peer_agreement(Rc::clone(&p)));
        let _ = c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap();
        let _ = c.run(2u32, &(), 7, &mut |_| Ok(())).unwrap();
        assert_eq!(p.borrow().at, 4);
        for _ in 0..4 {
            assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Replayed);
        }
        assert_eq!(p.borrow().at, 4);
        // a new layout generation on every rank: both graphs go, the next miss agrees twice as any other
        assert_eq!(c.run(1u32, &(), 8, &mut |_| Ok(())).unwrap(), Outcome::Captured);
        assert_eq!(p.borrow().at, 6);
        assert_eq!(c.stats.dropped, 2);
        assert_eq!(c.count(), 1);
        assert_eq!(c.engine().live, 1);
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:142` "zero maximum
    /// remains eager across pressure recovery, with no collective".
    #[test]
    fn regression_zero_maximum_remains_eager_across_pressure_recovery_with_no_collective() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let p = Rc::new(std::cell::RefCell::new(PeerState {
            verdicts: vec![],
            at: 0,
            throw_at: None,
        }));
        let room = Rc::new(Cell::new(true));
        let mut c = Cache::init(&mut e, Settings { max: 0, ..Settings::default() });
        {
            let room = Rc::clone(&room);
            c.room = Some(Box::new(move || room.get()));
        }
        c.agree = Some(peer_agreement(Rc::clone(&p)));
        for ok in [false, true, false, true] {
            room.set(ok);
            assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Eager);
            assert_eq!(c.cap(), 0);
            assert_eq!(c.count(), 0);
        }
        assert_eq!(c.engine().captures, 0);
        assert_eq!(p.borrow().at, 0);
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:158` "default floor
    /// cannot enlarge a two-entry maximum".
    #[test]
    fn regression_default_floor_cannot_enlarge_a_two_entry_maximum() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let room = Rc::new(Cell::new(true));
        let mut c = Cache::init(&mut e, Settings { max: 2, ..Settings::default() });
        {
            let room = Rc::clone(&room);
            c.room = Some(Box::new(move || room.get()));
        }
        assert_eq!(c.settings.min_keep, 2);
        room.set(false);
        let _ = c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap();
        room.set(true);
        for key in 0..8u32 {
            let _ = c.run(key, &(), 7, &mut |_| Ok(())).unwrap();
            assert!(c.count() <= 2 && c.cap() <= 2 && c.engine().live <= 2);
        }
        c.deinit();
    }

    /// Upstream: `graph_cache_regression_test.zig:173` "zero keep floor
    /// recovers after reducing the cap to zero".
    #[test]
    fn regression_zero_keep_floor_recovers_after_reducing_the_cap_to_zero() {
        let _turn = registry::TEST_LOCK.lock().expect("test lock");
        let mut e = RegEngine::new();
        let room = Rc::new(Cell::new(true));
        let mut c = Cache::init(
            &mut e,
            Settings { max: 2, min_keep: 0, ..Settings::default() },
        );
        {
            let room = Rc::clone(&room);
            c.room = Some(Box::new(move || room.get()));
        }
        room.set(false);
        assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Eager);
        assert_eq!(c.cap(), 0);
        room.set(true);
        assert_eq!(c.run(1u32, &(), 7, &mut |_| Ok(())).unwrap(), Outcome::Captured);
        assert_eq!(c.cap(), 2);
        c.deinit();
    }
}
