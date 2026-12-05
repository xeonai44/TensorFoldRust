//! The round barrier: each rank writes its finished round into a word at
//! every peer (one-sided, no remote atomics).
//!
//! Port of `zig/src/cluster/barrier.zig` (176 lines). One word slot per
//! rank at every peer; MCDMA posts are RC writes, so a word lands after
//! the data posted before it. Upstream's ctx-pointer `Words` becomes the
//! port's trait, the test's in-process fake rides the Arc'd words.

use tensorfold_fabric::words as fabric_words;

/// The barrier's failures (upstream barrier.zig:4 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierError {
    PeerTimeout,
    LinkDown,
}

/// One word slot per rank at every peer (upstream barrier.zig:7 Words —
/// the port's trait, the ctx pointer is `self`).
pub trait Words {
    fn rank(&self) -> u32;
    fn size(&self) -> u32;
    fn post(&mut self, peer: u32, slot: u32, value: u64) -> Result<(), BarrierError>;
    /// An acquire load of this rank's own slot (where peer `slot`
    /// posts).
    fn load(&self, slot: u32) -> u64;
}

/// Rounds in lockstep with one round of overlap: round N+1's data may go
/// out once every rank finished round N-1 (upstream barrier.zig:21
/// Lockstep).
pub struct Lockstep<'w> {
    w: &'w mut dyn Words,
    /// The wait's deadline (upstream's field default 10 s).
    pub timeout_ns: u64,
}

impl<'w> Lockstep<'w> {
    pub fn new(w: &'w mut dyn Words) -> Lockstep<'w> {
        Lockstep {
            w,
            timeout_ns: 10 * 1_000_000_000,
        }
    }

    fn word(&self, slot: u32) -> u64 {
        self.w.load(slot)
    }

    /// This rank's GPU work for round `r` is done (its buffers for r may
    /// be reused): tell every peer (upstream barrier.zig:38 arrive).
    pub fn arrive(&mut self, r: u64) -> Result<(), BarrierError> {
        let me = self.w.rank();
        for p in 0..self.w.size() {
            self.w.post(p, me, r)?;
        }
        Ok(())
    }

    /// Wait until every rank has arrived at round `r` (monotonic words:
    /// a later round counts too) (upstream barrier.zig:44 wait).
    pub fn wait(&mut self, r: u64) -> Result<(), BarrierError> {
        let start = fabric_words::now_ns();
        let mut spins: u32 = 0;
        while self.late_count(r) > 0 {
            spins += 1;
            if spins % 256 == 0 {
                std::thread::yield_now();
                if fabric_words::now_ns() - start > self.timeout_ns {
                    return Err(BarrierError::PeerTimeout);
                }
            } else {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Before writing round `r`'s data into the peers' buffers of parity
    /// r % 2: everyone is done with round r - 2 (upstream barrier.zig:57
    /// mayWrite).
    pub fn may_write(&mut self, r: u64) -> Result<(), BarrierError> {
        if r >= 2 {
            self.wait(r - 1)?;
        }
        Ok(())
    }

    fn late_count(&self, r: u64) -> usize {
        (0..self.w.size()).filter(|p| self.word(*p) < r).count()
    }

    /// The ranks that have not arrived at `r`, for the membership's
    /// suspicion and the status page (upstream barrier.zig:68 late).
    pub fn late(&self, r: u64, out: &mut [u32]) -> usize {
        let mut n = 0usize;
        for p in 0..self.w.size() {
            if self.word(p) >= r || n == out.len() {
                continue;
            }
            out[n] = p;
            n += 1;
        }
        n
    }
}

/// In-process words for tests: words[dst * n + slot] (upstream
/// barrier.zig:84 MemWords — the port's Arc'd words where upstream
/// shares the one allocation through pointers).
pub struct MemWords {
    n: u32,
    words: Vec<std::sync::atomic::AtomicU64>,
}

/// One rank's end of the fake (upstream's End).
pub struct MemEnd {
    m: std::sync::Arc<MemWords>,
    me: u32,
}

impl MemWords {
    pub fn init(n: u32) -> std::sync::Arc<MemWords> {
        let m = MemWords {
            n,
            words: (0..n * n)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        };
        std::sync::Arc::new(m)
    }

    /// Rank `r`'s end (upstream barrier.zig:106 endpoint).
    pub fn endpoint(self: &std::sync::Arc<Self>, r: u32) -> MemEnd {
        MemEnd {
            m: std::sync::Arc::clone(self),
            me: r,
        }
    }
}

impl Words for MemEnd {
    fn rank(&self) -> u32 {
        self.me
    }

    fn size(&self) -> u32 {
        self.m.n
    }

    fn post(&mut self, peer: u32, slot: u32, value: u64) -> Result<(), BarrierError> {
        use std::sync::atomic::Ordering;
        self.m.words[(peer * self.m.n + slot) as usize].store(value, Ordering::Release);
        Ok(())
    }

    fn load(&self, slot: u32) -> u64 {
        use std::sync::atomic::Ordering;
        self.m.words[(self.me * self.m.n + slot) as usize].load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_ranks_stay_within_one_round_of_each_other_while_the_host_runs_a_round_ahead() {
        // upstream barrier.zig:133's test — the drift contract
        let m = MemWords::init(4);
        let started: Vec<std::sync::atomic::AtomicU64> =
            (0..4).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        let finished: Vec<std::sync::atomic::AtomicU64> =
            (0..4).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        let worst = std::sync::atomic::AtomicU64::new(0);
        let go = |w: MemEnd,
                  me: usize,
                  s: &Vec<std::sync::atomic::AtomicU64>,
                  f: &Vec<std::sync::atomic::AtomicU64>,
                  bad: &std::sync::atomic::AtomicU64| {
            use std::sync::atomic::Ordering;
            let mut w = w;
            let mut l = Lockstep::new(&mut w);
            // the prng's stand-in: a splitmix64 walk for the spin counts
            let mut state: u64 = (me + 1) as u64;
            let mut next = move || {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                ((z ^ (z >> 31)) % 3001) as u32
            };
            for r in 1..60u64 {
                l.may_write(r).expect("the barrier holds");
                s[me].store(r, Ordering::Release);
                for x in f.iter() {
                    let lag = r.saturating_sub(x.load(Ordering::Acquire));
                    if lag > bad.load(Ordering::Acquire) {
                        bad.store(lag, Ordering::Release);
                    }
                }
                for _ in 0..next() {
                    std::hint::spin_loop();
                }
                f[me].store(r, Ordering::Release);
                l.arrive(r).expect("the posts land");
            }
            l.wait(59).expect("the barrier closes");
        };
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for i in 0..4u64 {
                let w = m.endpoint(i as u32);
                // w moves into its thread; the counters ride by
                // reference (the scope joins before they drop)
                handles.push(s.spawn({
                    let started = &started;
                    let finished = &finished;
                    let worst = &worst;
                    move || go(w, i as usize, started, finished, worst)
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        use std::sync::atomic::Ordering;
        assert!(worst.load(Ordering::Acquire) <= 2);
    }

    #[test]
    fn a_silent_rank_times_out_the_barrier_and_is_named_late() {
        // upstream barrier.zig:164's test
        let m = MemWords::init(3);
        let mut wa = m.endpoint(0);
        let mut wb = m.endpoint(1);
        let mut a = Lockstep::new(&mut wa);
        a.timeout_ns = 20 * 1_000_000;
        let mut b = Lockstep::new(&mut wb);
        a.arrive(1).unwrap();
        b.arrive(1).unwrap();
        assert_eq!(a.wait(1), Err(BarrierError::PeerTimeout));
        let mut who = [0u32; 3];
        assert_eq!(a.late(1, &mut who), 1);
        assert_eq!(who[0], 2);
    }
}
