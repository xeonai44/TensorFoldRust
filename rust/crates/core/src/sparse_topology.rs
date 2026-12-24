//! Which layer owns what in a sparse-attention model: KV, selection, pool,
//! cache slot, index keys; from explicit lists.
//!
//! Port of `zig/src/core/sparse_topology.zig` (115 lines). The port drops the
//! allocator arguments: the built table and follows own their storage
//! (`Vec`), and upstream's `OutOfMemory` refusal leaves the error set because
//! Rust allocation failure does not return through this API.

use crate::sparse_index::Reuse;

/// One layer's owners (layer numbers); `None` where the layer has none of
/// that kind (upstream sparse_topology.zig:6 Entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Scores and selects keys (else dense or sliding).
    pub sparse: bool,
    /// Whose KV cache it reads: itself or its source.
    pub kv_owner: u32,
    /// Its own cache's index among the KV owners; `None` for a borrower.
    pub cache_slot: Option<u32>,
    /// Whose selection it uses: itself (an indexer) or the owner it follows.
    pub select_owner: Option<u32>,
    /// Whose candidate pool it rescores (pool reuse), or itself.
    pub pool_owner: Option<u32>,
    /// Whose cache holds the keys its scores read.
    pub index_key_owner: Option<u32>,
}

/// A KV source list entry (upstream sparse_topology.zig:15 Source).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub layer: u32,
    pub source: u32,
}

/// A follow list entry (upstream sparse_topology.zig:16 Follow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Follow {
    pub layer: u32,
    pub owner: u32,
}

/// A config's explicit lists; `select_from` names each sparse non-indexer's
/// owner (none inferred: [`Error::UnsettledSelectOwner`]) (upstream
/// sparse_topology.zig:19 Lists).
#[derive(Clone, Copy, Debug)]
pub struct Lists<'a> {
    pub layers: usize,
    pub sparse: &'a [u32],
    pub kv_source: &'a [Source],
    pub index_owners: &'a [u32],
    pub select_from: &'a [Follow],
    /// An indexer whose index keys live in another layer's index cache (else
    /// its KV's).
    pub index_cache: &'a [Source],
    pub reuse: Reuse,
}

impl Default for Lists<'_> {
    fn default() -> Lists<'static> {
        Lists {
            layers: 0,
            sparse: &[],
            kv_source: &[],
            index_owners: &[],
            select_from: &[],
            index_cache: &[],
            reuse: Reuse::Final,
        }
    }
}

/// A topology refusal (upstream sparse_topology.zig:29 Error, without its
/// allocator's `OutOfMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LayerOutOfRange,
    Repeated,
    LaterSource,
    ChainedSource,
    OwnerNotSparse,
    FollowerOfNonOwner,
    LaterOwner,
    FollowerIsOwner,
    FollowerNotSparse,
    UnsettledSelectOwner,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::LayerOutOfRange => "LayerOutOfRange",
            Error::Repeated => "Repeated",
            Error::LaterSource => "LaterSource",
            Error::ChainedSource => "ChainedSource",
            Error::OwnerNotSparse => "OwnerNotSparse",
            Error::FollowerOfNonOwner => "FollowerOfNonOwner",
            Error::LaterOwner => "LaterOwner",
            Error::FollowerIsOwner => "FollowerIsOwner",
            Error::FollowerNotSparse => "FollowerNotSparse",
            Error::UnsettledSelectOwner => "UnsettledSelectOwner",
        })
    }
}

impl std::error::Error for Error {}

fn has(xs: &[u32], x: u32) -> bool {
    xs.contains(&x)
}

/// The table, validated once: sources and owners earlier than their users,
/// no chains, every sparse layer settled (upstream sparse_topology.zig:36
/// build).
///
/// # Errors
/// Any refusal in [`Error`], checked in upstream's order.
pub fn build(l: Lists<'_>) -> Result<Vec<Entry>, Error> {
    let mut t = vec![
        Entry {
            sparse: false,
            kv_owner: 0,
            cache_slot: None,
            select_owner: None,
            pool_owner: None,
            index_key_owner: None,
        };
        l.layers
    ];
    for (i, e) in t.iter_mut().enumerate() {
        e.kv_owner = i as u32;
    }
    for (i, &s) in l.sparse.iter().enumerate() {
        if s as usize >= l.layers {
            return Err(Error::LayerOutOfRange);
        }
        if has(&l.sparse[..i], s) {
            return Err(Error::Repeated);
        }
        t[s as usize].sparse = true;
    }
    for (i, s) in l.kv_source.iter().enumerate() {
        if s.layer as usize >= l.layers || s.source as usize >= l.layers {
            return Err(Error::LayerOutOfRange);
        }
        for o in &l.kv_source[..i] {
            if o.layer == s.layer {
                return Err(Error::Repeated);
            }
        }
        if s.source >= s.layer {
            return Err(Error::LaterSource);
        }
        t[s.layer as usize].kv_owner = s.source;
    }
    for s in l.kv_source {
        if t[s.source as usize].kv_owner != s.source {
            return Err(Error::ChainedSource);
        }
    }
    let mut slot: u32 = 0;
    for (i, e) in t.iter_mut().enumerate() {
        if e.kv_owner == i as u32 {
            e.cache_slot = Some(slot);
            slot += 1;
        }
    }
    for (i, &o) in l.index_owners.iter().enumerate() {
        if o as usize >= l.layers {
            return Err(Error::LayerOutOfRange);
        }
        if has(&l.index_owners[..i], o) {
            return Err(Error::Repeated);
        }
        if !t[o as usize].sparse {
            return Err(Error::OwnerNotSparse);
        }
        let e = &mut t[o as usize];
        e.select_owner = Some(o);
        e.pool_owner = Some(o);
        let kv = e.kv_owner;
        e.index_key_owner = Some(kv);
    }
    for (i, x) in l.index_cache.iter().enumerate() {
        // An index cache apart from the KV cache: named, never inferred.
        if x.layer as usize >= l.layers || x.source as usize >= l.layers {
            return Err(Error::LayerOutOfRange);
        }
        for o in &l.index_cache[..i] {
            if o.layer == x.layer {
                return Err(Error::Repeated);
            }
        }
        if !has(l.index_owners, x.layer) {
            return Err(Error::OwnerNotSparse);
        }
        if x.source > x.layer {
            return Err(Error::LaterSource);
        }
        t[x.layer as usize].index_key_owner = Some(x.source);
    }
    for (i, f) in l.select_from.iter().enumerate() {
        if f.layer as usize >= l.layers || f.owner as usize >= l.layers {
            return Err(Error::LayerOutOfRange);
        }
        for o in &l.select_from[..i] {
            if o.layer == f.layer {
                return Err(Error::Repeated);
            }
        }
        if !t[f.layer as usize].sparse {
            return Err(Error::FollowerNotSparse);
        }
        if has(l.index_owners, f.layer) {
            return Err(Error::FollowerIsOwner);
        }
        if !has(l.index_owners, f.owner) {
            return Err(Error::FollowerOfNonOwner);
        }
        if f.owner >= f.layer {
            return Err(Error::LaterOwner);
        }
        let owner_key = t[f.owner as usize].index_key_owner;
        let e = &mut t[f.layer as usize];
        e.select_owner = Some(f.owner);
        // Final reuse takes the owner's picks (scored on its keys); pool
        // reuse rescores the pool on its own keys.
        e.pool_owner = if l.reuse == Reuse::Pool {
            Some(f.owner)
        } else {
            None
        };
        e.index_key_owner = if l.reuse == Reuse::Pool {
            Some(e.kv_owner)
        } else {
            owner_key
        };
    }
    for e in &t {
        if e.sparse && e.select_owner.is_none() {
            return Err(Error::UnsettledSelectOwner);
        }
    }
    Ok(t)
}

/// A candidate follow rule, for tests and oracle runs only: each sparse
/// non-owner follows the latest owner before it (upstream
/// sparse_topology.zig:90 followLatest).
pub fn follow_latest(sparse: &[u32], owners: &[u32]) -> Vec<Follow> {
    let mut out = Vec::new();
    for &s in sparse {
        if !has(owners, s) {
            let mut best: Option<u32> = None;
            for &o in owners {
                if o < s && (best.is_none() || o > best.expect("a best owner")) {
                    best = Some(o);
                }
            }
            if let Some(b) = best {
                out.push(Follow { layer: s, owner: b });
            }
        }
    }
    out
}

/// Bytes a selecting layer keeps for `rows` queries: its picks (budget each)
/// and, when followers rescore it, its pool (upstream sparse_topology.zig:104
/// keptBytes).
pub fn kept_bytes(rows: usize, budget: usize, pool: usize) -> usize {
    rows * (budget + pool) * std::mem::size_of::<u32>()
}

/// Query rows a scores launch may take over `keys` fp32 scores a row within
/// `max_bytes` (at least one) (upstream sparse_topology.zig:109 tileRows).
pub fn tile_rows(keys: usize, max_bytes: usize) -> usize {
    1.max(max_bytes / (keys * std::mem::size_of::<f32>()).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Config at e9515166: sparse layers 4, 9, ..., 49; KV sources
    // 9/14/49 -> 4, 34/39/44 -> 29; index owners 4, 14, 19, 29.
    const SPARSE: [u32; 10] = [4, 9, 14, 19, 24, 29, 34, 39, 44, 49];
    const SOURCES: [Source; 6] = [
        Source { layer: 9, source: 4 },
        Source { layer: 14, source: 4 },
        Source { layer: 49, source: 4 },
        Source { layer: 34, source: 29 },
        Source { layer: 39, source: 29 },
        Source { layer: 44, source: 29 },
    ];
    const OWNERS: [u32; 4] = [4, 14, 19, 29];

    fn base_lists<'a>(follow: &'a [Follow]) -> Lists<'a> {
        Lists {
            layers: 50,
            sparse: &SPARSE,
            kv_source: &SOURCES,
            index_owners: &OWNERS,
            select_from: follow,
            index_cache: &[],
            reuse: Reuse::Final,
        }
    }

    /// Upstream: `sparse_topology_test.zig:12  test "sparse topology: KV,
    /// selection and index-key owners stay apart (layers 14, 24, 49)"`.
    #[test]
    fn kv_selection_and_index_key_owners_stay_apart() {
        let follow = follow_latest(&SPARSE, &OWNERS);
        let t = build(base_lists(&follow)).expect("build");
        // 14: its own indexer on borrowed KV.
        assert_eq!(t[14].kv_owner, 4);
        assert_eq!(t[14].select_owner, Some(14));
        assert_eq!(t[14].cache_slot, None);
        // 24: its own KV, no indexer: it follows an owner.
        assert_eq!(t[24].kv_owner, 24);
        assert!(t[24].cache_slot.is_some());
        assert_eq!(t[24].select_owner, Some(19));
        // 49: KV from 4, selection from 29 under "latest owner": the two maps
        // differ, and the table keeps both.
        assert_eq!(t[49].kv_owner, 4);
        assert_eq!(t[49].select_owner, Some(29));
        assert_eq!(t[49].index_key_owner, Some(29)); // final reuse: the owner scored on its own cache
        // Dense and sliding layers: no selection; one slot each KV owner.
        assert_eq!(t[0].select_owner, None);
        let slots = t.iter().filter(|e| e.cache_slot.is_some()).count();
        assert_eq!(slots, 50 - SOURCES.len());
    }

    /// Upstream: `sparse_topology_test.zig:36  test "sparse topology: the
    /// follow rule is a parameter; leaving one sparse layer out is refused,
    /// not guessed"`.
    #[test]
    fn the_follow_rule_is_a_parameter_leaving_one_sparse_layer_out_is_refused() {
        // The other candidate for 49: follow its KV source's indexer (4).
        let mut follow = follow_latest(&SPARSE, &OWNERS);
        for f in follow.iter_mut() {
            if f.layer == 49 {
                f.owner = 4;
            }
        }
        let t = build(base_lists(&follow)).expect("build");
        assert_eq!(t[49].select_owner, Some(4));
        assert_eq!(
            build(base_lists(&follow[..follow.len() - 1])).map(|_| ()),
            Err(Error::UnsettledSelectOwner)
        );
    }

    /// Upstream: `sparse_topology_test.zig:49  test "sparse topology: planted
    /// bad lists are refused by name"`.
    #[test]
    fn planted_bad_lists_are_refused_by_name() {
        let base = base_lists(&[]);
        let later = [Source { layer: 4, source: 9 }];
        let l = Lists {
            kv_source: &later,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::LaterSource));
        let chained = [
            Source { layer: 9, source: 4 },
            Source { layer: 14, source: 9 },
        ];
        let l = Lists {
            kv_source: &chained,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::ChainedSource));
        let bad_owners = [4, 5];
        let l = Lists {
            index_owners: &bad_owners,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::OwnerNotSparse));
        let non_owner = [Follow { layer: 9, owner: 24 }];
        let l = Lists {
            select_from: &non_owner,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::FollowerOfNonOwner));
        let later_owner = [Follow { layer: 9, owner: 14 }];
        let l = Lists {
            select_from: &later_owner,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::LaterOwner));
        let follower_owner = [Follow { layer: 14, owner: 4 }];
        let l = Lists {
            select_from: &follower_owner,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::FollowerIsOwner));
        let not_sparse = [Follow { layer: 10, owner: 4 }];
        let l = Lists {
            select_from: &not_sparse,
            ..base
        };
        assert_eq!(build(l).map(|_| ()), Err(Error::FollowerNotSparse));
    }

    /// Upstream: `sparse_topology_test.zig:74  test "sparse topology: pool
    /// reuse rescores on the follower's own keys; sizes per owner and row
    /// tiles"`.
    #[test]
    fn pool_reuse_rescores_on_the_followers_own_keys_sizes_per_owner_and_row_tiles() {
        let follow = follow_latest(&SPARSE, &OWNERS);
        let t = build(Lists {
            reuse: Reuse::Pool,
            ..base_lists(&follow)
        })
        .expect("build");
        assert_eq!(t[49].pool_owner, Some(29));
        assert_eq!(t[49].index_key_owner, Some(4));
        // 8,192 prompt rows over 65,536 keys would be 2 GiB of fp32 scores:
        // 256 MiB tiles take 1,024 rows.
        assert_eq!(tile_rows(65536, 256 << 20), 1024);
        assert_eq!(tile_rows(1 << 30, 16), 1);
        assert_eq!(kept_bytes(8192, 2184, 16384), 8192 * (2184 + 16384) * 4);
    }

    /// Upstream: `sparse_topology_test.zig:87  test "sparse topology: an index
    /// cache apart from the KV cache is named, and followers read their
    /// owner's"`.
    #[test]
    fn an_index_cache_apart_from_the_kv_cache_is_named_and_followers_read_their_owners() {
        let follow = follow_latest(&SPARSE, &OWNERS);
        // Layer 19 keeps its index keys in layer 14's index cache (a model
        // that shares index caches but not KV).
        let cache = [Source {
            layer: 19,
            source: 14,
        }];
        let t = build(Lists {
            index_cache: &cache,
            ..base_lists(&follow)
        })
        .expect("build");
        assert_eq!(t[19].index_key_owner, Some(14));
        assert_eq!(t[19].kv_owner, 19); // its KV stays its own
        assert_eq!(t[24].index_key_owner, Some(14)); // 24 follows 19: final picks scored on 14's cache
        // Planted: a later layer's index cache, a non-indexer, the same layer
        // twice.
        let later = [Source {
            layer: 19,
            source: 29,
        }];
        let non_owner = [Source {
            layer: 24,
            source: 4,
        }];
        let twice = [
            Source {
                layer: 19,
                source: 4,
            },
            Source {
                layer: 19,
                source: 14,
            },
        ];
        let bad: [&[Source]; 3] = [&later, &non_owner, &twice];
        let want = [Error::LaterSource, Error::OwnerNotSparse, Error::Repeated];
        for (b, w) in bad.into_iter().zip(want) {
            let l = Lists {
                index_cache: b,
                ..base_lists(&follow)
            };
            assert_eq!(build(l).map(|_| ()), Err(w));
        }
    }
}
