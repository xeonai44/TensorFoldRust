//! The libraries one load builds while it is watched: each one's source or
//! metallib and its compile options, hashed.
//!
//! Port of `zig/src/metal/built.zig` (285 lines). The Zig build's global
//! watcher (`owner: ?*Built` under a spin lock) is represented safely here
//! with a shared `Arc<Mutex<BuiltData>>` and a unique watcher id; the
//! process-wide state is one `Mutex`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

/// One load's builds, in any order.
///
/// Upstream: `built.zig:11  pub const Built`.
#[derive(Clone)]
pub struct Built {
    id: u64,
    data: Arc<Mutex<BuiltData>>,
}

struct BuiltData {
    thread: Option<ThreadId>,
    digests: Vec<[u8; 32]>,
    missed: bool,
}

struct Owner {
    id: u64,
    thread: ThreadId,
    data: Arc<Mutex<BuiltData>>,
}

static STATE: Mutex<Option<Owner>> = Mutex::new(None);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static PAUSED: Mutex<Option<fn()>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<Owner>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Default for Built {
    fn default() -> Built {
        Built::new()
    }
}

impl Built {
    /// One load's builds, in any order.
    ///
    /// Upstream: `built.zig:19  pub fn init`.
    pub fn new() -> Built {
        Built {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            data: Arc::new(Mutex::new(BuiltData {
                thread: None,
                digests: Vec::new(),
                missed: false,
            })),
        }
    }

    /// Watches this thread's builds from now; false (and void) while another
    /// load is watched.
    ///
    /// Upstream: `built.zig:28  pub fn watch`.
    pub fn watch(&mut self) -> bool {
        let mut guard = state();
        let current = std::thread::current().id();
        if let Some(first) = guard.as_ref() {
            self.lock_data().missed = true;
            // a nested load on the owner's thread: its builds would pass as
            // the first's, so both are void
            if first.thread == current {
                first.data.lock().unwrap_or_else(|e| e.into_inner()).missed = true;
            }
            return false;
        }
        {
            let mut data = self.lock_data();
            data.thread = Some(current);
        }
        *guard = Some(Owner {
            id: self.id,
            thread: current,
            data: Arc::clone(&self.data),
        });
        true
    }

    /// Stops watching, after any report in flight; every distinct build in
    /// one digest, none when void.
    ///
    /// Upstream: `built.zig:41  pub fn stop`.
    pub fn stop(&mut self) -> Option<[u8; 32]> {
        let mut guard = state();
        if guard.as_ref().is_some_and(|owner| owner.id == self.id) {
            *guard = None;
        } else {
            self.lock_data().missed = true;
        }
        drop(guard);
        let mut data = self.lock_data();
        if data.missed {
            return None;
        }
        data.digests.sort_unstable();
        let mut hasher = Sha256::new();
        for (i, digest) in data.digests.iter().enumerate() {
            if i > 0 && digest == &data.digests[i - 1] {
                continue;
            }
            hasher.update(digest);
        }
        Some(hasher.finalize())
    }

    /// The number of digests reported while this load was watched.
    pub fn digest_count(&self) -> usize {
        self.lock_data().digests.len()
    }

    /// Whether this load's digest became void.
    pub fn is_missed(&self) -> bool {
        self.lock_data().missed
    }

    fn lock_data(&self) -> std::sync::MutexGuard<'_, BuiltData> {
        self.data.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn watched_owner(state: &mut Option<Owner>) -> Option<Owner> {
    let paused = *PAUSED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pause) = paused {
        pause();
    }
    let owner = state.as_ref()?;
    if owner.thread != std::thread::current().id() {
        owner.data.lock().unwrap_or_else(|e| e.into_inner()).missed = true;
        return None;
    }
    Some(Owner {
        id: owner.id,
        thread: owner.thread,
        data: Arc::clone(&owner.data),
    })
}

/// Tells the watched load about a build (bytes, a source's options), locked
/// from entry so a stop waits for it.
///
/// Upstream: `built.zig:65  pub fn report`.
pub fn report(bytes: &[u8], options: Option<[u64; 3]>) {
    let mut guard = state();
    let Some(owner) = watched_owner(&mut guard) else {
        return;
    };
    let mut hasher = Sha256::new();
    match options {
        Some(option) => {
            let mut raw = [0u8; 24];
            for (i, word) in option.iter().enumerate() {
                raw[i * 8..i * 8 + 8].copy_from_slice(&word.to_ne_bytes());
            }
            field(&mut hasher, &raw);
        }
        None => field(&mut hasher, b"metallib"),
    }
    field(&mut hasher, bytes);
    let digest = hasher.finalize();
    let mut data = owner.data.lock().unwrap_or_else(|e| e.into_inner());
    if data.digests.try_reserve(1).is_ok() {
        data.digests.push(digest);
    } else {
        data.missed = true;
    }
}

/// Tells the watched load about a compiled pipeline selection (kernel name
/// and indirect flag).
///
/// Upstream: `built.zig:80  pub fn reportPipeline`.
pub fn report_pipeline(name: &str, indirect: bool) {
    let mut guard = state();
    let Some(owner) = watched_owner(&mut guard) else {
        return;
    };
    let mut hasher = Sha256::new();
    field(&mut hasher, b"pipeline");
    field(&mut hasher, name.as_bytes());
    field(&mut hasher, &[u8::from(indirect)]);
    let digest = hasher.finalize();
    let mut data = owner.data.lock().unwrap_or_else(|e| e.into_inner());
    if data.digests.try_reserve(1).is_ok() {
        data.digests.push(digest);
    } else {
        data.missed = true;
    }
}

/// Tells the watched load, if there is one, about a build it cannot hash.
///
/// Upstream: `built.zig:97  pub fn missed`.
pub fn missed() {
    let guard = state();
    if let Some(owner) = guard.as_ref() {
        owner.data.lock().unwrap_or_else(|e| e.into_inner()).missed = true;
    }
}

#[cfg(test)]
fn set_paused(hook: Option<fn()>) {
    *PAUSED.lock().unwrap_or_else(|e| e.into_inner()) = hook;
}

#[cfg(test)]
fn hold_state_for_test() -> std::sync::MutexGuard<'static, Option<Owner>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// The watched-load result for a list of source builds.
#[cfg(test)]
fn watched(sources: &[&str], options: [u64; 3]) -> Option<[u8; 32]> {
    let mut built = Built::new();
    assert!(built.watch());
    for source in sources {
        report(source.as_bytes(), Some(options));
    }
    built.stop()
}

// ---------------------------------------------------------------------------
// SHA-256 (upstream hashes with Zig's `std.crypto.hash.sha2.Sha256`).
// ---------------------------------------------------------------------------

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffered: usize,
    total: u64,
}

impl Sha256 {
    fn new() -> Sha256 {
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0; 64],
            buffered: 0,
            total: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        while !data.is_empty() {
            let take = (64 - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffered = 0;
            }
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        self.buffer[self.buffered] = 0x80;
        self.buffered += 1;
        if self.buffered > 56 {
            for byte in &mut self.buffer[self.buffered..] {
                *byte = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffered = 0;
        }
        for byte in &mut self.buffer[self.buffered..56] {
            *byte = 0;
        }
        self.buffer[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = self.state[0];
        let mut b = self.state[1];
        let mut c = self.state[2];
        let mut d = self.state[3];
        let mut e = self.state[4];
        let mut f = self.state[5];
        let mut g = self.state[6];
        let mut h = self.state[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    fn lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Upstream: `built.zig:137  test "built: the digest ignores build order
    /// and repeats, and changes with a source or its options"`.
    #[test]
    fn the_digest_ignores_order_and_repeats_and_changes_with_source_or_options() {
        let _guard = lock();
        let x = watched(&["kernel a", "kernel b"], [0, 1, 2]).expect("digest");
        assert_eq!(x, watched(&["kernel b", "kernel a", "kernel a"], [0, 1, 2]).expect("digest"));
        assert_ne!(x, watched(&["kernel a", "kernel b"], [0, 1, 3]).expect("digest"));
        assert_ne!(x, watched(&["kernel a"], [0, 1, 2]).expect("digest"));
    }

    /// Upstream: `built.zig:146  test "built: builds count only while watched;
    /// a build it cannot hash voids the digest"`.
    #[test]
    fn builds_count_only_while_watched_and_missed_voids_the_digest() {
        let _guard = lock();
        let mut b = Built::new();
        report(b"before", Some([0, 0, 0]));
        assert!(b.watch());
        report(b"during", Some([0, 0, 0]));
        assert_eq!(1, b.digest_count());
        missed();
        assert_eq!(None, b.stop());
        report(b"after", Some([0, 0, 0]));
        assert_eq!(1, b.digest_count());
    }

    /// Upstream: `built.zig:159  test "built: pipeline selections hash
    /// distinctly, ignore order, and void on another thread"`.
    #[test]
    fn pipeline_selections_hash_distinctly_ignore_order_and_void_on_another_thread() {
        let _guard = lock();
        let mut first = Built::new();
        report_pipeline("ignored", false);
        assert!(first.watch());
        report(b"kernel a", Some([0, 1, 2]));
        report_pipeline("k1", false);
        report_pipeline("k2", true);
        let d1 = first.stop().expect("digest");
        let mut reordered = Built::new();
        assert!(reordered.watch());
        report_pipeline("k2", true);
        report_pipeline("k1", false);
        report_pipeline("k1", false);
        report(b"kernel a", Some([0, 1, 2]));
        assert_eq!(d1, reordered.stop().expect("digest"));
        let mut changed = Built::new();
        assert!(changed.watch());
        report(b"kernel a", Some([0, 1, 2]));
        report_pipeline("k1", true);
        report_pipeline("k2", true);
        assert_ne!(d1, changed.stop().expect("digest"));
        let mut race = Built::new();
        assert!(race.watch());
        std::thread::spawn(|| report_pipeline("foreign", false))
            .join()
            .expect("join");
        assert_eq!(None, race.stop());
    }

    /// Upstream: `built.zig:185  test "built: another thread's second watch is
    /// refused and void, and the first keeps only its own builds"`.
    #[test]
    fn another_threads_second_watch_is_refused_and_void() {
        let _guard = lock();
        let mut first = Built::new();
        let mut second = Built::new();
        assert!(first.watch());
        let got = std::thread::spawn(move || {
            let ok = second.watch();
            (ok, second)
        })
        .join()
        .expect("join");
        assert!(!got.0);
        let mut second = got.1;
        report(b"first's build", Some([0, 0, 0]));
        assert_eq!(None, second.stop());
        assert_eq!(0, second.digest_count());
        assert!(first.stop().is_some());
        assert_eq!(None, second.stop());
    }

    /// Upstream: `built.zig:203  test "built: another thread's build during a
    /// watched load voids it"`.
    #[test]
    fn another_threads_build_during_watched_load_voids_it() {
        let _guard = lock();
        let mut b = Built::new();
        assert!(b.watch());
        std::thread::spawn(|| report(b"another thread's build", Some([0, 0, 0])))
            .join()
            .expect("join");
        assert_eq!(0, b.digest_count());
        assert_eq!(None, b.stop());
    }

    /// Upstream: `built.zig:215  test "built: a stop waits for a report that
    /// holds the watcher, so no append outlives it"`.
    #[test]
    fn stop_waits_for_a_report_holding_the_watcher() {
        let _guard = lock();
        let mut b = Built::new();
        assert!(b.watch());
        let held = hold_state_for_test();
        let done = Arc::new(AtomicBool::new(false));
        let got = Arc::new(Mutex::new(None));
        let done_thread = Arc::clone(&done);
        let got_thread = Arc::clone(&got);
        let stopper = std::thread::spawn(move || {
            let result = b.stop();
            *got_thread.lock().expect("lock") = result;
            done_thread.store(true, Ordering::Release);
        });
        for _ in 0..1_000_000 {
            std::hint::spin_loop();
        }
        assert!(!done.load(Ordering::Acquire));
        // the held report's append
        let mut data = held.as_ref().expect("owner").data.lock().expect("lock");
        data.digests.push([7; 32]);
        drop(data);
        drop(held);
        stopper.join().expect("join");
        assert!(done.load(Ordering::Acquire));
        assert!(got.lock().expect("lock").is_some());
        assert!(state().is_none());
    }

    /// Upstream: `built.zig:237  test "built: a nested watch on the owner's
    /// thread voids both, so its builds never join the first's digest"`.
    #[test]
    fn nested_watch_on_owners_thread_voids_both() {
        let _guard = lock();
        let mut first = Built::new();
        let mut second = Built::new();
        assert!(first.watch());
        assert!(!second.watch());
        report(b"the nested load's build", Some([0, 0, 0]));
        assert_eq!(None, second.stop());
        assert_eq!(None, first.stop());
    }

    static HELD_AT: AtomicBool = AtomicBool::new(false);
    static HELD_GO: AtomicBool = AtomicBool::new(false);

    fn held_pause() {
        HELD_AT.store(true, Ordering::Release);
        while !HELD_GO.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    /// Upstream: `built.zig:255  test "built: a stop waits for a report already
    /// under way, and another thread's overlapping build voids the digest"`.
    #[test]
    fn stop_waits_for_a_report_under_way_and_foreign_overlap_voids() {
        let _guard = lock();
        let mut b = Built::new();
        assert!(b.watch());
        HELD_AT.store(false, Ordering::Release);
        HELD_GO.store(false, Ordering::Release);
        set_paused(Some(held_pause));
        let reporter = std::thread::spawn(|| report(b"another thread's build", Some([0, 0, 0])));
        while !HELD_AT.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        let done = Arc::new(AtomicBool::new(false));
        let got = Arc::new(Mutex::new(Some([0u8; 32])));
        let done_thread = Arc::clone(&done);
        let got_thread = Arc::clone(&got);
        let stopper = std::thread::spawn(move || {
            let result = b.stop();
            *got_thread.lock().expect("lock") = result;
            done_thread.store(true, Ordering::Release);
        });
        for _ in 0..1_000_000 {
            std::hint::spin_loop();
        }
        let waited = !done.load(Ordering::Acquire);
        HELD_GO.store(true, Ordering::Release);
        reporter.join().expect("join");
        stopper.join().expect("join");
        set_paused(None);
        assert!(waited);
        assert!(got.lock().expect("lock").is_none());
    }

    /// Port-added: SHA-256 matches the standard test vector that upstream's
    /// `std.crypto.hash.sha2.Sha256` produces.
    #[test]
    fn sha256_matches_the_standard_abc_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        let got = h.finalize();
        let mut want = [0u8; 32];
        for (i, byte) in want.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"[i * 2..i * 2 + 2], 16).expect("hex");
        }
        assert_eq!(got, want);
    }
}
