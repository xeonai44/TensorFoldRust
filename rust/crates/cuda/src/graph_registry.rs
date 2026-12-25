//! The graph caches' counts as other threads read them (/health): fixed
//! slots under one lock, each name copied in.
//!
//! Port of `zig/src/cuda/graph_registry.zig` (141 lines). Upstream's global
//! atomic mutex and function-pointer test seams are a `Mutex` over the slots
//! and a private closure parameter here.

use std::sync::{Mutex, OnceLock};

/// A name's bytes kept per slot; a longer name is cut to this many.
///
/// Upstream: `graph_registry.zig:6  pub const name_max`.
pub const NAME_MAX: usize = 32;

/// The fixed slot count.
const SLOTS: usize = 8;

/// One cache's counters.
///
/// Upstream: `graph_registry.zig:8  pub const Counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub held: u32,
    pub captured: u64,
    pub replayed: u64,
    pub eager: u64,
    pub floor_hits: u64,
    pub under: bool,
}

/// One cache's name and counts at one instant; it owns its name, so it
/// outlives the cache it was taken from.
///
/// Upstream: `graph_registry.zig:11  pub const Snapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    name_buf: [u8; NAME_MAX],
    name_len: u8,
    pub counts: Counts,
}

impl Snapshot {
    /// The cache's name.
    ///
    /// Upstream: `graph_registry.zig:16  pub fn name`.
    pub fn name(&self) -> &[u8] {
        &self.name_buf[..self.name_len as usize]
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    taken: bool,
    snap: Snapshot,
}

/// The registry is one global; the walks take turns (shared by graph_cache tests).
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

fn slots() -> &'static Mutex<[Slot; SLOTS]> {
    static SLOTS_STATE: OnceLock<Mutex<[Slot; SLOTS]>> = OnceLock::new();
    SLOTS_STATE.get_or_init(|| Mutex::new(std::array::from_fn(|_| Slot::default())))
}

/// A free slot holding a copy of `name_text`, or none when all are taken
/// (that cache is then not reported).
///
/// Upstream: `graph_registry.zig:37  pub fn claim`.
pub fn claim(name_text: &[u8]) -> Option<usize> {
    let mut slots = slots().lock().expect("registry lock poisoned");
    for (i, s) in slots.iter_mut().enumerate() {
        if !s.taken {
            let n = name_text.len().min(NAME_MAX);
            *s = Slot {
                taken: true,
                ..Slot::default()
            };
            s.snap.name_buf[..n].copy_from_slice(&name_text[..n]);
            s.snap.name_len = n as u8;
            return Some(i);
        }
    }
    None
}

/// Stores `c` in the taken slot `i`.
///
/// Upstream: `graph_registry.zig:50  pub fn publish`.
///
/// # Panics
/// When `i` is past the slots (upstream indexes unchecked too).
pub fn publish(i: usize, c: Counts) {
    let mut slots = slots().lock().expect("registry lock poisoned");
    slots[i].snap.counts = c;
}

/// Frees slot `i`.
///
/// Upstream: `graph_registry.zig:56  pub fn release`.
///
/// # Panics
/// When `i` is past the slots.
pub fn release(i: usize) {
    let mut slots = slots().lock().expect("registry lock poisoned");
    slots[i] = Slot::default();
}

/// The slots in use, at most `out.len`; returns how many it filled. Each copy
/// is one cache's name and counts.
///
/// Upstream: `graph_registry.zig:63  pub fn snapshots`.
pub fn snapshots(out: &mut [Snapshot]) -> usize {
    snapshots_reading(out, &mut || {})
}

/// `snapshots` with upstream's `reading` seam: the closure runs between a
/// slot's name and counts copies, while the registry stays locked.
fn snapshots_reading(out: &mut [Snapshot], reading: &mut dyn FnMut()) -> usize {
    let slots = slots().lock().expect("registry lock poisoned");
    let mut n = 0;
    for s in slots.iter() {
        if n == out.len() {
            break;
        }
        if !s.taken {
            continue;
        }
        out[n].name_buf = s.snap.name_buf;
        out[n].name_len = s.snap.name_len;
        reading();
        out[n].counts = s.snap.counts;
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    /// Mirrors graph_registry.zig:108: a snapshot overlapping its slot's
    /// release and reuse copies one cache's name and counts, never a mix.
    #[test]
    fn a_snapshot_overlapping_its_slots_release_and_reuse_copies_one_cache() {
        let _turn = TEST_LOCK.lock().expect("test lock");

        let slot = claim(b"first").expect("first slot");
        publish(
            slot,
            Counts {
                captured: 1,
                ..Counts::default()
            },
        );
        let blocked = Arc::new(AtomicBool::new(false));
        let reused = Arc::new(AtomicUsize::new(usize::MAX));
        let mut handle: Option<thread::JoinHandle<()>> = None;
        let mut out = [Snapshot::default(); 8];
        let n = snapshots_reading(&mut out, &mut || {
            if handle.is_some() {
                return;
            }
            let blocked_in = Arc::clone(&blocked);
            let reused_in = Arc::clone(&reused);
            handle = Some(thread::spawn(move || {
                blocked_in.store(true, Ordering::Release);
                release(slot);
                let i = claim(b"second").expect("second slot");
                publish(
                    i,
                    Counts {
                        captured: 2,
                        ..Counts::default()
                    },
                );
                reused_in.store(i, Ordering::Release);
            }));
            while !blocked.load(Ordering::Acquire) {
                thread::yield_now();
            }
        });
        handle.expect("spawned").join().expect("other thread");

        let reused = reused.load(Ordering::Acquire);
        assert_eq!(n, 1);
        assert_eq!(out[0].name(), b"first");
        assert_eq!(out[0].counts.captured, 1);
        // After the release and reuse: the new cache, with its own name and
        // counts.
        assert_eq!(snapshots(&mut out), 1);
        assert_eq!(out[0].name(), b"second");
        assert_eq!(out[0].counts.captured, 2);
        release(reused);
        assert_eq!(snapshots(&mut out), 0);
    }

    /// Mirrors graph_registry.zig:132: a long name is cut to `NAME_MAX` and
    /// the copy outlives the caller's buffer.
    #[test]
    fn a_long_name_is_cut_to_name_max_and_the_copy_outlives_the_buffer() {
        let _turn = TEST_LOCK.lock().expect("test lock");

        let mut buf = [b'n'; 40];
        let i = claim(&buf).expect("slot");
        buf.fill(b'x');
        let mut out = [Snapshot::default(); 8];
        assert_eq!(snapshots(&mut out), 1);
        assert_eq!(out[0].name(), &[b'n'; NAME_MAX]);
        release(i);
    }
}
