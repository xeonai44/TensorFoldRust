//! Kolibri-1's paged full-layer caches: page geometry, the host pool's
//! layout, and the window/tree page views.
//!
//! Port of the host half of `zig/src/families/kolibri1/paging.zig`
//! (`perSlot` `:13`, `pageElems` `:18`, `fullLayers` `:23`, `pageBytes`
//! `:30`, `layout` `:35`, `slotCap` `:53`, `pagesFor` `:58`, `treePages`
//! `:64`, `offsets` `:71`). Device table uploads and kernels are excluded.

use tensorfold_core::kv_groups::{Group, Kind};
use tensorfold_core::kv_pool;

use crate::config::MAX_LAYERS;
use crate::forward::{Chain, Model, PAGE_TOKENS, ROUND_ROWS, elements_from};

/// A window's view over a slot's page table.
///
/// Upstream: `cuda.window_attention.Pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pages {
    pub table: u64,
    pub page_elems: usize,
    pub tokens: usize,
    pub stride: usize,
}

/// Tree attention's pages over a call's table.
///
/// Upstream: `cuda.tree_attention.Pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreePages {
    pub table: u64,
    pub page: usize,
    pub tok: usize,
    pub stride: usize,
}

/// Table entries a slot: the pages its context takes.
///
/// Upstream: `paging.zig:13  pub fn perSlot`.
#[must_use]
pub fn per_slot(m: &Model) -> usize {
    m.context.div_ceil(PAGE_TOKENS)
}

/// bf16 elements a page id steps in one full layer's K (or V) region:
/// `page_tokens` rows of its kv heads.
///
/// Upstream: `paging.zig:18  pub fn pageElems`.
#[must_use]
pub fn page_elems(m: &Model) -> usize {
    PAGE_TOKENS * m.c.kv_heads * m.c.head_dim
}

/// Full layers with a cache of their own (a layer on another's cache,
/// `kv_source_layers`, takes none).
///
/// Upstream: `paging.zig:23  pub fn fullLayers`.
#[must_use]
pub fn full_layers(m: &Model) -> usize {
    (0..m.c.layers.min(MAX_LAYERS))
        .filter(|&i| m.c.full[i] && m.c.kv_from[i].is_none())
        .count()
}

/// Bytes a page holds over every full layer's K and V.
///
/// Upstream: `paging.zig:30  pub fn pageBytes`.
#[must_use]
pub fn page_bytes(m: &Model) -> u64 {
    (full_layers(m) * 2 * page_elems(m) * 2) as u64
}

/// What the host's pool plans: a stream's sliding rings and table row fixed,
/// a token its full layers' rows.
///
/// Upstream: `paging.zig:35  pub fn layout`.
#[must_use]
pub fn layout(m: &Model) -> kv_pool::Layout {
    let c = &m.c;
    let layers = c.layers.min(MAX_LAYERS);
    let mut fixed: u64 = (per_slot(m) * 4) as u64;
    let mut sliding: usize = 0;
    for i in 0..layers {
        if !c.full[i] {
            fixed += (2 * m.ring * c.kv_heads * c.head_dim * 2) as u64;
            sliding += 1;
        }
    }
    // K and V a layer, full and sliding alike
    let row: u64 = (2 * c.kv_heads * c.head_dim * 2) as u64;
    let n = full_layers(m) as u32;
    let mut l = kv_pool::Layout::of_rows(
        Group {
            kind: Kind::Full,
            row,
            layers: n,
        },
        PAGE_TOKENS as u32,
        fixed,
        0,
    );
    if sliding > 0 {
        l.window = Some(Group {
            kind: Kind::Window,
            row,
            layers: sliding as u32,
        });
    }
    l
}

/// Slots a backend holds: the model's, or (paged) as many as a round takes.
///
/// Upstream: `paging.zig:53  pub fn slotCap`.
#[must_use]
pub fn slot_cap(m: &Model) -> usize {
    if m.paged { ROUND_ROWS } else { m.slots }
}

/// The full layers' pages as a window reads them (a prompt's slot: its own
/// table row); `None`: linear caches.
///
/// Upstream: `paging.zig:58  pub fn pagesFor`.
#[must_use]
pub fn pages_for(m: &Model, prompt_slot: Option<usize>) -> Option<Pages> {
    if !m.paged {
        return None;
    }
    Some(Pages {
        table: m.table + (prompt_slot.unwrap_or(0) * per_slot(m) * 4) as u64,
        page_elems: page_elems(m),
        tokens: PAGE_TOKENS,
        stride: per_slot(m),
    })
}

/// Tree attention's pages over `table`: a row of page ids for each stream
/// of the call, in its order.
///
/// Upstream: `paging.zig:64  pub fn treePages`.
#[must_use]
pub fn tree_pages(m: &Model, table: u64) -> Option<TreePages> {
    if !m.paged {
        return None;
    }
    Some(TreePages {
        table,
        page: page_elems(m),
        tok: PAGE_TOKENS,
        stride: per_slot(m),
    })
}

/// Each full layer's cache offsets a chain, K then V, in bf16 elements from
/// `origin`: `[layer][chain][2]`.
///
/// Upstream: `paging.zig:71  pub fn offsets`. The host returns the owned
/// offsets table instead of uploading it.
#[must_use]
pub fn offsets(m: &Model, chains: &[Chain<'_>]) -> Vec<i64> {
    let c = &m.c;
    let layers = c.layers.min(MAX_LAYERS);
    let per = m.context * c.kv_heads * c.head_dim * 2;
    let mut offs = vec![0i64; layers * 2 * chains.len()];
    for i in 0..layers {
        for (j, ch) in chains.iter().enumerate() {
            // paged: the layer's region, the table's rows
            let at = if m.paged && c.full[i] {
                0
            } else {
                ch.slot * per
            };
            let k = m.k.get(i).copied().unwrap_or(0);
            let v = m.v.get(i).copied().unwrap_or(0);
            offs[(i * chains.len() + j) * 2] = elements_from(m.origin, k.wrapping_add(at as u64));
            offs[(i * chains.len() + j) * 2 + 1] =
                elements_from(m.origin, v.wrapping_add(at as u64));
        }
    }
    offs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use crate::config_v11;

    fn pinned_v11() -> config::Config {
        let mut why = Why::default();
        config::parse(config_v11::PINNED, &mut why).expect("pinned 1.1 config")
    }

    /// Upstream has no walk; this one pins the paged host views over the
    /// pinned 1.1 geometry: slot tables, window/tree page views and offsets.
    #[test]
    fn the_paged_host_views_follow_the_slot_tables_and_layer_regions() {
        let c = pinned_v11();
        let mut m = Model::host(c, 3072, 4, ROUND_ROWS, true);
        assert_eq!(slot_cap(&m), 64);
        assert_eq!(per_slot(&m), 6); // ceil(3072 / 512)
        assert_eq!(page_elems(&m), 512 * 4 * 128);
        // ten full layers, six of them reading another's cache
        assert_eq!(full_layers(&m), 4);
        let l = layout(&m);
        assert_eq!(l.full_layers, 4);
        assert!(l.window.is_some());
        assert_eq!(page_bytes(&m), l.page_bytes());
        m.paged = false;
        assert_eq!(slot_cap(&m), 4);
        assert!(pages_for(&m, Some(1)).is_none());
        assert!(tree_pages(&m, 0x2000).is_none());
        m.paged = true;
        m.table = 0x1000;
        let pg = pages_for(&m, Some(2)).expect("pages");
        assert_eq!(pg.table, 0x1000 + (2 * 6 * 4) as u64);
        assert_eq!(pg.stride, 6);
        assert_eq!(pages_for(&m, None).expect("default slot").table, 0x1000);
        let tp = tree_pages(&m, 0x9000).expect("tree pages");
        assert_eq!(
            tp,
            TreePages {
                table: 0x9000,
                page: page_elems(&m),
                tok: 512,
                stride: 6,
            }
        );

        m.origin = 0x1000;
        for i in 0..m.c.layers {
            m.k[i] = 0x1100 + (i as u64) * 0x1000;
            m.v[i] = 0x1200 + (i as u64) * 0x1000;
        }
        let ids = [7u32, 8];
        let ch = [
            Chain {
                slot: 0,
                p0: 10,
                tokens: &ids,
            },
            Chain {
                slot: 2,
                p0: 20,
                tokens: &ids,
            },
        ];
        let offs = offsets(&m, &ch);
        let per = m.context * 4 * 128 * 2;
        // layer 0 is sliding: slot offsets; layer 4 is indexed full: region 0
        assert_eq!(offs[0], elements_from(0x1000, 0x1100));
        assert_eq!(offs[1], elements_from(0x1000, 0x1200));
        assert_eq!(offs[2], elements_from(0x1000, 0x1100 + (2 * per) as u64));
        assert_eq!(
            offs[4 * 2 * 2],
            elements_from(0x1000, 0x1100 + (4u64) * 0x1000)
        );
        assert_eq!(offsets(&m, &ch).len(), 50 * 2 * 2);
    }
}
