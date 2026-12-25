//! Kolibri 1.1's indexer as core's policy and layer roles; each rule names its
//! source (L: transformers kolibri1_1).
//!
//! Port of `zig/src/families/kolibri1/sparse.zig` (120 lines).

use tensorfold_core::sparse_index::{Phi, Policy, Reuse, Reduce};
use tensorfold_core::sparse_topology::{self as topo, Entry, Lists, Source};

use crate::config::Config;
#[cfg(test)]
use crate::config::{self, Why};
#[cfg(test)]
use tensorfold_core::sparse_index::{self as si, Query};

/// Keys a query attends at most: `index_topk` picks, with sinks and local on
/// top (L155, L165-170 @3df5bbbfa2).
///
/// Upstream: `sparse.zig:10  pub fn capacity`.
#[must_use]
pub fn capacity(c: &Config) -> usize {
    c.index.topk + c.index.local + c.index.sink
}

/// The longest context one scoring stage covers: `index_pool_size` (config).
/// Past it the two stages are not wired yet.
///
/// Upstream: `sparse.zig:16  pub fn flatCeiling`.
#[must_use]
pub fn flat_ceiling(c: &Config) -> usize {
    c.index.pool
}

/// One stage (`topk`, `local`, `sink`; T1): ReLU of the heads' logits on key
/// head 0, averaged; every key up to the budget.
///
/// Upstream: `sparse.zig:20  pub fn policy`.
#[must_use]
pub fn policy(c: &Config) -> Policy {
    let mean = 1.0 / c.index.heads as f64;
    Policy {
        topk: c.index.topk,
        sink: c.index.sink,
        local: c.index.local,
        mandatory_in_topk: false,
        dense: true,
        phi: Phi::Relu,
        reduce: Reduce::Sum,
        key_heads: 1,
        scale: mean,
        ..Policy::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexHeads;

impl std::fmt::Display for IndexHeads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IndexHeads")
    }
}

impl std::error::Error for IndexHeads {}

/// Score heads: the first `index_num_heads` on key head 0 (L161-162), KV group
/// 0 (L231, L244); other counts we refuse.
///
/// Upstream: `sparse.zig:32  pub fn indexHeads`.
///
/// # Errors
/// [`IndexHeads`] when the configured head count disagrees with one KV group.
pub fn index_heads(c: &Config) -> Result<usize, IndexHeads> {
    if c.index.heads == 0 || c.index.heads != c.heads / c.kv_heads {
        return Err(IndexHeads);
    }
    Ok(c.index.heads)
}

/// Layer roles (config); other indexed layers rescore the closest preceding
/// indexer's pool on the keys they attend.
///
/// Upstream: `sparse.zig:39  pub fn roles`.
///
/// # Errors
/// A topology refusal from [`topo::build`].
pub fn roles(c: &Config) -> Result<Vec<Entry>, topo::Error> {
    let mut sparse: Vec<u32> = Vec::new();
    let mut owners: Vec<u32> = Vec::new();
    let mut sources: Vec<Source> = Vec::new();
    for i in 0..c.layers {
        let l = i as u32;
        if c.full[i] {
            sparse.push(l);
        }
        if c.index.owners[i] {
            owners.push(l);
        }
        if let Some(s) = c.kv_from[i] {
            sources.push(Source {
                layer: l,
                source: u32::from(s),
            });
        }
    }
    let follow = topo::follow_latest(&sparse, &owners);
    topo::build(Lists {
        layers: c.layers,
        sparse: &sparse,
        kv_source: &sources,
        index_owners: &owners,
        select_from: &follow,
        reuse: Reuse::Pool,
        ..Lists::default()
    })
}

#[cfg(test)]
fn pinned() -> Config {
    let mut why = Why::default();
    let c = config::parse(crate::config_v11::PINNED, &mut why).unwrap();
    config::check_shapes(&c, &mut why).unwrap();
    c
}

#[cfg(test)]
fn members(p: Policy) -> si::Selection {
    let n = 2185usize;
    let mut keys = vec![0f64; n];
    for (i, k) in keys.iter_mut().enumerate() {
        *k = 10.0 + i as f64 / 4096.0;
    }
    keys[2176] = 1.0;
    keys[2056] = 2.0;
    let q = [1.0];
    si::select(
        p,
        Query::new(&q, 1),
        si::Keys { k: &keys, dim: 1 },
        n - 1,
        None,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use tensorfold_core::sparse_index::{self as si};

    /// Upstream: `sparse.zig:56  test "kolibri1_1 sparse: capacity 2,184, one stage to 16,384, twelve index heads, from the pinned config"`.
    #[test]
    fn kolibri1_1_sparse_capacity_2184_one_stage_to_16384_twelve_index_heads_from_the_pinned_config() {
        let c = pinned();
        assert_eq!(capacity(&c), 2184);
        assert_eq!(flat_ceiling(&c), 16384);
        assert_eq!(index_heads(&c), Ok(12));
        let p = policy(&c);
        assert_eq!(p.topk, 2048);
        assert_eq!(p.scale, 1.0 / 12.0);
        assert_eq!(si::budget(p, 5000), 2184);
        assert!(si::budget(p, 99) >= 100);
        let mut odd = c;
        odd.index.heads = 16;
        assert_eq!(index_heads(&odd), Err(IndexHeads));
    }

    /// Upstream: `sparse.zig:71  test "kolibri1_1 sparse roles: reindexers rescore their indexer's pool on the keys they attend; 49 reads 4, pool of 29"`.
    #[test]
    fn kolibri1_1_sparse_roles_reindexers_rescore_their_indexers_pool_on_the_keys_they_attend_49_reads_4_pool_of_29()
    {
        let c = pinned();
        let t = roles(&c).unwrap();
        let want: [(usize, u32, u32, u32); 9] = [
            (4, 4, 4, 4),
            (9, 4, 4, 4),
            (14, 4, 14, 4),
            (19, 19, 19, 19),
            (24, 24, 19, 24),
            (29, 29, 29, 29),
            (34, 29, 29, 29),
            (44, 29, 29, 29),
            (49, 4, 29, 4),
        ];
        for (layer, kv, pool, index_key) in want {
            let e = t[layer];
            assert!(e.sparse);
            assert_eq!(e.kv_owner, kv);
            assert_eq!(e.pool_owner, Some(pool));
            assert_eq!(e.index_key_owner, Some(index_key));
        }
        assert!(!t[5].sparse && t[5].select_owner.is_none());
    }

    /// Upstream: `sparse.zig:89  test "kolibri1_1 sparse: index_layers naming a sliding layer is refused by name"`.
    #[test]
    fn kolibri1_1_sparse_index_layers_naming_a_sliding_layer_is_refused_by_name() {
        let bad = crate::config_v11::PINNED.replace(
            "\"index_layers\": [4, 14, 19, 29]",
            "\"index_layers\": [4, 5]",
        );
        let mut why = Why::default();
        assert_eq!(
            config::parse(&bad, &mut why),
            Err(config::ConfigError::BadConfig)
        );
        assert!(why.text().contains("index_layers names layer 5"));
    }

    /// Upstream: `sparse.zig:108  test "kolibri1_1 selection at 2,185 keys: local 2176 kept though lowest, 2056 the one key left out; swapped local and sink differ"`.
    #[test]
    fn kolibri1_1_selection_at_2185_keys_local_2176_kept_though_lowest_2056_the_one_key_left_out_swapped_local_and_sink_differ()
    {
        let mut p = policy(&pinned());
        p.scale = 1.0;
        let sel = members(p);
        assert_eq!(sel.keys.len(), 2184);
        assert!(sel.keys.contains(&2176) && !sel.keys.contains(&2056));
        std::mem::swap(&mut p.local, &mut p.sink);
        let swapped = members(p);
        assert!(!swapped.keys.contains(&2176) && swapped.keys.contains(&2056));
    }
}
