//! In-process toy clusters for tests: rank 0 leads in the caller's
//! thread, the others follow on threads.
//!
//! Port of `zig/src/cluster/toy_cluster.zig` (118 lines). The Shard
//! vtable becomes the port's trait impl over the toy rank; the cluster
//! owns the exchange ends (the memory exchange, the fabric's links, or
//! Thunderbolt's two-sided) and the follower threads. The weights box
//! leaks for the process life (upstream's test allocator frees it at the
//! arena's deinit; the port's leaked box is the same test-only shape),
//! so the ranks' borrows are 'static.

use crate::backend::{self, Leader, Shard};
use crate::exchange::{self, Exchange};
use crate::fabric_link::{self, Layout};
use crate::round;
use crate::toy;
use tensorfold_fabric::fake;
use tensorfold_fabric::sendrecv_fake;

/// How the ranks compute and exchange: every variant but `naive` gives
/// the same bits (upstream toy_cluster.zig:11 Variant).
#[derive(Clone, Copy, Debug, Default)]
pub struct Variant {
    pub naive: bool,
    pub split_sums: bool,
    pub by_streams: bool,
    pub fabric: bool,
    /// Thunderbolt's two-sided links (the fabric's fake, messages
    /// delivered in random interleavings by a pump thread).
    pub two_sided: bool,
    pub split_experts: bool,
}

/// The toy rank's Shard impl (upstream's shardOf + the vtable fns).
impl Shard for toy::Rank<'_> {
    fn forward(
        &mut self,
        x: &mut dyn Exchange,
        rows: &[round::Row],
        logits: Option<&mut [f32]>,
    ) -> Result<(), tensorfold_lanes::Error> {
        toy::Rank::forward(self, x, rows, logits)
            .map_err(|e| tensorfold_lanes::Error::Backend(format!("{e:?}")))
    }

    fn keep(&mut self, slot: u32, len: u32) {
        toy::Rank::keep(self, slot, len);
    }

    fn release(&mut self, slot: u32) {
        toy::Rank::release(self, slot);
    }

    fn vocab(&self) -> u32 {
        self.w.dims.vocab
    }
}

/// The leader's shard over rank 0 (upstream's `shardOf(&c.ranks[0])` —
/// the port's raw pointer, the aliasing the leader's walks rely on).
struct LeaderShard(*mut toy::Rank<'static>);

impl Shard for LeaderShard {
    fn forward(
        &mut self,
        x: &mut dyn Exchange,
        rows: &[round::Row],
        logits: Option<&mut [f32]>,
    ) -> Result<(), tensorfold_lanes::Error> {
        // the leader's forward runs through the leader's run; the shard's
        // own walk rides the rank
        unsafe { (*self.0).forward(x, rows, logits) }
            .map_err(|e| tensorfold_lanes::Error::Backend(format!("{e:?}")))
    }

    fn keep(&mut self, slot: u32, len: u32) {
        unsafe { (*self.0).keep(slot, len) };
    }

    fn release(&mut self, slot: u32) {
        unsafe { (*self.0).release(slot) };
    }

    fn vocab(&self) -> u32 {
        unsafe { (*self.0).w.dims.vocab }
    }
}

/// The in-process toy cluster (upstream toy_cluster.zig:45 Cluster).
pub struct Cluster {
    /// the pieces every variant holds beside the ranks (the mem
    /// exchange's ends, the fabric's cluster, the two-sided fake and its
    /// stop flag; the exactness tests' deinit walk consumes them)
    #[allow(dead_code)]
    mem: exchange::Mem,
    #[allow(dead_code)]
    fab: Option<std::sync::Arc<fake::Cluster>>,
    #[allow(dead_code)]
    sr: Option<Box<sendrecv_fake::Cluster>>,
    #[allow(dead_code)]
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub ranks: Vec<toy::Rank<'static>>,
    /// the exchange ends (rank 0's rides the leader, the followers' the
    /// threads)
    #[allow(dead_code)]
    exchanges: Vec<Box<dyn Exchange>>,
    pub leader: Leader,
    follower_threads: Vec<std::thread::JoinHandle<()>>,
}

impl Cluster {
    /// `n` ranks over the weights with `v`'s exchange and compute flags
    /// (upstream toy_cluster.zig:63 init).
    pub fn new(w: toy::Weights, n: u32, v: Variant) -> Box<Cluster> {
        // the weights leak (test-only; the ranks borrow them 'static as
        // upstream's allocator-backed pointers do)
        let weights: &'static toy::Weights = Box::leak(Box::new(w));
        let ranks: Vec<toy::Rank<'static>> = (0..n)
            .map(|i| {
                let mut r = toy::Rank::init(weights, i, n);
                r.naive = v.naive;
                r.split_sums = v.split_sums;
                r.by_streams = v.by_streams;
                r.split_experts = v.split_experts;
                r
            })
            .collect();
        let mem = exchange::Mem::init(n);
        let mut exchanges: Vec<Box<dyn Exchange>> = (0..n)
            .map(|i| Box::new(mem.endpoint(i)) as Box<dyn Exchange>)
            .collect();
        let mut fab: Option<std::sync::Arc<fake::Cluster>> = None;
        let sr: Option<Box<sendrecv_fake::Cluster>> = None;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        if v.fabric {
            let layout = Layout::init(n, 1 << 20, 4096);
            let cluster = std::sync::Arc::new(fake::Cluster::init(
                n,
                layout.total,
                fake::Mode::Immediate,
                None,
            ));
            for i in 0..n {
                let ep = cluster.endpoint(i);
                // the endpoint's Arc holds the cluster; the Link's raw
                // endpoint rides the leaked box (freed with the cluster)
                // Safety: the leaked endpoint lives for the process; the
                // links' walks are the cluster's workers
                exchanges[i as usize] = Box::new(unsafe {
                    fabric_link::Link::new(
                        Box::leak(Box::new(ep)) as *mut dyn tensorfold_fabric::rdma::Rdma,
                        layout,
                    )
                });
            }
            fab = Some(cluster);
        }
        if v.two_sided {
            // the two-sided fake leaks beside its pump thread (the
            // upstream deinit frees it; the test cluster lives as long)
            let sr_cluster: &'static sendrecv_fake::Cluster =
                Box::leak(Box::new(sendrecv_fake::Cluster::init(n, true)));
            for i in 0..n {
                let data = sr_cluster.link(i);
                let control = sr_cluster.link(i);
                exchanges[i as usize] =
                    Box::new(fabric_link::TwoSided::new(Box::new(data), Box::new(control)));
            }
            let stop = std::sync::Arc::clone(&stop);
            std::thread::spawn(move || sr_cluster.pump(&stop));
        }
        // SAFETY: each follower thread owns its exchange end and rank
        // for the cluster's life (the stop's join below); upstream's
        // threads take the same pointers
        struct Follower(Box<dyn Exchange>, *mut toy::Rank<'static>);
        unsafe impl Send for Follower {}
        impl Follower {
            fn run(self) {
                let mut x = self.0;
                // Safety: the Follower's pointer is the cluster's own
                // rank, alive through the stop's join.
                let rank: &mut toy::Rank<'static> = unsafe { &mut *self.1 };
                if let Err(err) = backend::follow(x.as_mut(), rank) {
                    panic!("follower: {err:?}");
                }
            }
        }
        let follower_threads: Vec<std::thread::JoinHandle<()>> = (1..n as usize)
            .map(|i| {
                let x = take_exchange(&mut exchanges[i]);
                let rank_ptr: *mut toy::Rank<'static> = &ranks[i] as *const _ as *mut _;
                let f = Follower(x, rank_ptr);
                // the whole Follower moves into the thread (the disjoint
                // capture would otherwise split its raw-pointer field out)
                std::thread::spawn(move || f.run())
            })
            .collect();
        let leader_x = take_exchange(&mut exchanges[0]);
        let rank0: *mut toy::Rank<'static> = &ranks[0] as *const _ as *mut _;
        let leader = Leader::new(leader_x, Box::new(LeaderShard(rank0)));
        Box::new(Cluster {
            mem,
            fab,
            sr,
            stop,
            ranks,
            exchanges,
            leader,
            follower_threads,
        })
    }

    /// The leader's run (one broadcast command and one round on every
    /// rank; sampled rows' logits back).
    pub fn run(&mut self, rows: &[round::Row]) -> Vec<f32> {
        self.leader.run(rows).unwrap()
    }

    /// The leader's stop (ends every follower's loop).
    pub fn stop(&mut self) {
        self.leader.stop().unwrap();
        for t in self.follower_threads.drain(..) {
            t.join().unwrap();
        }
    }
}

impl Drop for Cluster {
    /// Upstream's deinit (toy_cluster.zig:96): the leader's stop ends the
    /// followers before the ranks' memory frees.
    fn drop(&mut self) {
        // a stop failure means the exchange is already dead; the joins
        // still wait for the threads
        let _ = self.leader.stop();
        for t in self.follower_threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn take_exchange(slot: &mut Box<dyn Exchange>) -> Box<dyn Exchange> {
    std::mem::replace(slot, Box::new(NullExchange))
}

/// The vacuous exchange (the taken slots' placeholder).
struct NullExchange;

impl Exchange for NullExchange {
    fn rank(&self) -> u32 {
        0
    }

    fn size(&self) -> u32 {
        1
    }

    fn exchange(
        &mut self,
        _chunks: &[&[u8]],
        _out: &mut [Vec<u8>],
    ) -> Result<(), exchange::ExchangeError> {
        Ok(())
    }
}
