//! Multi-rank NVMe restart reconcile: keep only conversations whose shards
//! every rank holds.
//!
//! Port of `zig/src/sessions/reconcile_split.zig` (287 lines): the consensus
//! and the `reconcile` over the Store (the threaded test hub follows).

use crate::session_disk::Found;
use crate::session_prefix::Digest;
use crate::session_store::{Extra, Store};
use std::collections::{HashMap, HashSet};

/// A collective transport's refusal.
///
/// Upstream: the peer callbacks' `anyerror`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportError(pub String);

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TransportError {}

/// Collective transport for split restart reconciliation (rank 0 proposes
/// candidates; every rank votes).
///
/// Upstream: `reconcile_split.zig:15  pub const Peer` (a context and two
/// callbacks; the port's trait).
pub trait Peer {
    fn rank(&self) -> u32;
    fn world(&self) -> u32;
    /// Copies rank 0's bytes into `buf` on every rank (identical `buf.len`
    /// across all ranks).
    fn broadcast(&mut self, buf: &mut [u8]) -> Result<(), TransportError>;
    /// Element-wise logical AND across all ranks (0 or 1 per byte, updated in
    /// place).
    fn all_and(&mut self, vals: &mut [u8]) -> Result<(), TransportError>;
}

/// Wire-stable summary of one local shard: identical fields across every rank
/// confirm one shared conversation.
///
/// Upstream: `reconcile_split.zig:26  pub const Candidate` (an extern struct
/// whose bytes are the wire form; the fields here carry no padding).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Candidate {
    pub key: [u8; 16],
    pub base: [u8; 16],
    pub pos: u64,
    pub charge: u64,
    pub tag: u32,
    pub kind: u32,
    pub first_page: u32,
    pub npages: u32,
}

impl Candidate {
    /// Whether it stacks on another file.
    ///
    /// Upstream: `reconcile_split.zig:36  pub fn hasBase`.
    pub fn has_base(&self) -> bool {
        self.base.iter().any(|&b| b != 0)
    }

    /// Byte equality, as the transport compares them.
    ///
    /// Upstream: `reconcile_split.zig:40  pub fn eql`.
    pub fn eql(&self, b: &Candidate) -> bool {
        self == b
    }

    /// The candidate a found file makes, with its charge.
    ///
    /// Upstream: `reconcile_split.zig:44  pub fn fromFound`.
    pub fn from_found(f: &Found, charge: u64) -> Candidate {
        Candidate {
            key: f.head.key,
            base: f.head.base,
            pos: f.head.pos,
            charge,
            tag: f.head.tag,
            kind: f.head.kind,
            first_page: f.head.first_page,
            npages: f.head.npages,
        }
    }
}

/// The candidates' bytes, the transport's wire form.
fn candidates_bytes(cands: &mut [Candidate]) -> &mut [u8] {
    // SAFETY: Candidate is repr(C) plain data with no padding (64 bytes of
    // fields), and the slice is exclusive for the borrow.
    unsafe {
        std::slice::from_raw_parts_mut(
            cands.as_mut_ptr().cast(),
            std::mem::size_of_val(cands),
        )
    }
}

/// Agreed candidate list in rank 0 order, cascading drops from missing bases
/// to their deltas.
///
/// Upstream: `reconcile_split.zig:59  pub fn agreeCandidates`.
///
/// # Errors
/// The transport's refusal.
pub fn agree_candidates(
    local: &[Candidate],
    peer: &mut dyn Peer,
) -> Result<Vec<Candidate>, TransportError> {
    let local_map: HashMap<Digest, Candidate> =
        local.iter().map(|c| (c.key, *c)).collect();

    let mut hdr = [0u8; 4];
    if peer.rank() == 0 {
        hdr.copy_from_slice(&(local.len() as u32).to_le_bytes());
    }
    peer.broadcast(&mut hdr)?;
    let n = u32::from_le_bytes(hdr) as usize;
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut cands = vec![Candidate::default(); n];
    if peer.rank() == 0 {
        cands.copy_from_slice(&local[..n]);
    }
    peer.broadcast(candidates_bytes(&mut cands))?;

    let mut have = vec![0u8; n];
    for (i, c) in cands.iter().enumerate() {
        have[i] = match local_map.get(&c.key) {
            Some(mine) => u8::from(mine.eql(c)),
            None => 0,
        };
    }
    peer.all_and(&mut have)?;

    let mut kept: HashSet<Digest> = HashSet::new();
    let mut agreed = Vec::new();
    for (c, h) in cands.iter().zip(have) {
        if h == 0 {
            continue;
        }
        if c.has_base() && !kept.contains(&c.base) {
            continue;
        }
        kept.insert(c.key);
        agreed.push(*c);
    }
    Ok(agreed)
}

/// Why a split reconcile refused.
#[derive(Debug)]
pub enum Error {
    /// The tier's own refusal.
    Disk(crate::session_disk::Error),
    /// The transport's.
    Transport(TransportError),
    /// A split tier with no peer transport.
    SplitReconcileRequiresPeer,
    /// The transport's rank or world differs from the tier's.
    InvalidRank,
    /// An agreed delta's base is not in the index.
    NoBase,
    /// An agreed delta's base has no anchor node at its first page.
    BadChain,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Disk(e) => write!(f, "{e}"),
            Error::Transport(e) => write!(f, "{e}"),
            Error::SplitReconcileRequiresPeer => f.write_str("SplitReconcileRequiresPeer"),
            Error::InvalidRank => f.write_str("InvalidRank"),
            Error::NoBase => f.write_str("NoBase"),
            Error::BadChain => f.write_str("BadChain"),
        }
    }
}

impl std::error::Error for Error {}

/// Rebuilds NVMe entries on restart for single-rank or split tiers; split
/// ranks agree and drop unshared shards.
///
/// Upstream: `reconcile_split.zig:97  pub fn reconcile`.
///
/// # Errors
/// [`Error`].
pub fn reconcile(s: &mut Store<'_>, peer: Option<&mut dyn Peer>) -> Result<u32, Error> {
    let Some(d) = s.disk.as_ref() else {
        return Ok(0);
    };
    let (world, rank) = (d.opts.world, d.opts.rank);
    if world <= 1 {
        return s.reconcile().map_err(Error::Disk);
    }
    let peer = peer.ok_or(Error::SplitReconcileRequiresPeer)?;
    if peer.world() != world || peer.rank() != rank {
        return Err(Error::InvalidRank);
    }
    let mut found: Vec<Found> = Vec::new();
    s.disk
        .as_mut()
        .expect("checked above")
        .scan(&mut found)
        .map_err(Error::Disk)?;
    let local: Vec<Candidate> = found
        .iter()
        .map(|f| {
            let rec_charge = s
                .disk
                .as_ref()
                .and_then(|d| d.get(f.head.key))
                .map(|r| r.charge)
                .unwrap_or(f.head.charge);
            Candidate::from_found(f, rec_charge)
        })
        .collect();
    let mut by_key: HashMap<Digest, usize> = HashMap::new();
    for (i, f) in found.iter().enumerate() {
        by_key.insert(f.head.key, i);
    }

    let agreed = agree_candidates(&local, peer).map_err(Error::Transport)?;
    let kept_set: HashSet<Digest> = agreed.iter().map(|c| c.key).collect();

    // Drop unagreed shards deltas-first (reverse scan order) so bases have
    // zero dependents when removed.
    for f in found.iter().rev() {
        if !kept_set.contains(&f.head.key) {
            s.disk
                .as_mut()
                .expect("checked above")
                .remove(f.head.key)
                .map_err(Error::Disk)?;
        }
    }

    // Insert agreed shards in rank 0's canonical order so index ids and LRU
    // order match on every rank.
    for c in &agreed {
        let f = &found[by_key[&c.key]];
        let mut anchor: u32 = crate::session_disk::NONE;
        if f.head.has_base() {
            let b = s.index.lookup(&f.head.base).ok_or(Error::NoBase)?;
            anchor = s.index.node_at(b, f.head.first_page).ok_or(Error::BadChain)?;
        }
        let r = s.index.insert_from(
            f.head.tag,
            anchor,
            &f.ids,
            Extra { file: true, kind: f.head.kind, ..Extra::default() },
        );
        s.clock += 1;
        s.index.entries[r.id as usize].extra.used = s.clock;
        s.disk
            .as_mut()
            .expect("checked above")
            .reorder(f.head.key);
    }
    Ok(agreed.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(k: u8, b: u8) -> Candidate {
        Candidate {
            key: [k; 16],
            base: [b; 16],
            pos: 1024,
            charge: 5000,
            tag: 1,
            kind: 0,
            first_page: if b == 0 { 0 } else { 4 },
            npages: 8,
        }
    }

    /// One rank: the broadcast is rank 0's own list and the vote is unanimous.
    struct Fake {
        rank: u32,
        world: u32,
        votes: Vec<u8>,
        shared: Vec<u8>,
    }

    impl Peer for Fake {
        fn rank(&self) -> u32 {
            self.rank
        }
        fn world(&self) -> u32 {
            self.world
        }
        fn broadcast(&mut self, buf: &mut [u8]) -> Result<(), TransportError> {
            if self.rank == 0 {
                self.shared = buf.to_vec();
            } else {
                buf.copy_from_slice(&self.shared[..buf.len()]);
            }
            Ok(())
        }
        fn all_and(&mut self, vals: &mut [u8]) -> Result<(), TransportError> {
            for (v, w) in vals.iter_mut().zip(&self.votes) {
                *v &= *w;
            }
            Ok(())
        }
    }

    /// The port adds this walk (upstream's needs its threaded hub): rank 0's
    /// order is kept, a missing base cascades to its delta, and a rank's vote
    /// drops a shard everywhere.
    #[test]
    fn agreement_keeps_rank_zero_order_and_cascades_missing_bases() {
        let mut peer = Fake { rank: 0, world: 1, votes: Vec::new(), shared: Vec::new() };
        // the delta of 2 is present but 2 is not: it drops
        let local = [cand(1, 0), cand(3, 2), cand(4, 0), cand(5, 4)];
        let agreed = agree_candidates(&local, &mut peer).unwrap();
        assert_eq!(agreed, [cand(1, 0), cand(4, 0), cand(5, 4)]);

        // another rank lacks the second shard: its zero vote drops it
        let mut peer = Fake { rank: 0, world: 2, votes: vec![1, 0], shared: Vec::new() };
        let local = [cand(1, 0), cand(2, 0)];
        let agreed = agree_candidates(&local, &mut peer).unwrap();
        assert_eq!(agreed, [cand(1, 0)]);
    }
    /// The port adds this walk (upstream's uses its threaded hub): a two-rank
    /// tier's parked files reconcile back on rank 0 in agreement, and a peer
    /// of another world refuses.
    #[test]
    fn a_split_restart_reconciles_the_agreed_files() {
        use crate::session_disk::{Disk, Options};
        use crate::session_pagestore::{Error as StoreError, PageStore};
        use crate::session_pool::{Family, Layout, Pool};
        use crate::session_disk::OwnedBlob;
        use crate::session_store::{Bounded, BoundedError, Policy};
        struct NoStore;
        impl PageStore for NoStore {
            fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), StoreError> { Ok(()) }
            fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), StoreError> { Ok(()) }
            fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), StoreError> { Ok(()) }
            fn fence(&mut self) -> Result<u64, StoreError> { Ok(0) }
            fn wait_fence(&mut self, _: u64) -> Result<(), StoreError> { Ok(()) }
            fn publish(&mut self) -> Result<(), StoreError> { Ok(()) }
        }
        struct FakeState;
        impl Bounded for FakeState {
            fn nbytes(&self) -> u64 { 8 }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> { Ok(Vec::new()) }
            fn release(&mut self) {}
            // Split-world parks require a logical charge (upstream HostBounded).
            fn logical_bytes(&self) -> Option<u64> { Some(8) }
        }
        let root = std::env::temp_dir().join(format!("tf-split-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let compat = [3u8; 16];
        {
            let fams: [Family; 0] = [];
            let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
            let disk = Disk::open(Options { root: &root_text, compat, world: 2, rank: 0, min_tokens: 0, ..Options::default() }).unwrap();
            let mut s = Store::new(pool, Policy::default()).with_tier(disk).with_pages(Box::new(NoStore));
            let slot = s.pool.new_slot(16).unwrap();
            s.pool.ensure(slot, 4).unwrap();
            let id = s.save(slot, Box::new(FakeState), &[1, 2, 3, 4], 0, 0).unwrap().unwrap();
            s.evict(id).unwrap();
            s.pool.ensure(slot, 8).unwrap();
            let id = s.save(slot, Box::new(FakeState), &[1, 2, 3, 4, 5, 6, 7, 8], 0, 0).unwrap().unwrap();
            s.evict(id).unwrap();
        }
        let fams: [Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let disk = Disk::open(Options { root: &root_text, compat, world: 2, rank: 0, min_tokens: 0, ..Options::default() }).unwrap();
        let mut s = Store::new(pool, Policy::default()).with_tier(disk).with_pages(Box::new(NoStore));
        let mut peer = Fake { rank: 0, world: 2, votes: Vec::new(), shared: Vec::new() };
        assert_eq!(reconcile(&mut s, Some(&mut peer)).unwrap(), 2);
        assert_eq!(s.index.entries.len(), 2);
        assert!(s.index.entries.iter().all(|e| e.extra.file));
        let mut other = Fake { rank: 0, world: 4, votes: Vec::new(), shared: Vec::new() };
        assert!(matches!(reconcile(&mut s, Some(&mut other)), Err(Error::InvalidRank)));
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

}
