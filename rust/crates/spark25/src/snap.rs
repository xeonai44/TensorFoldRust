//! A stream's caches at a prompt position: full layers' `[0, at)`, each sliding layer's
//! last window - 1 positions.
//!
//! Port of `zig/src/families/spark25/snap.zig` (211 lines, host run planning: `tail`,
//! `rowBytes`, `bytes`, `each`) and the pure cache geometry tests of `forward.zig`
//! (lines 463-475).

use crate::config::{full, Geometry, WINDOW};

/// Rows a prompt chunk takes (CUDA forward).
pub const PROMPT_ROWS: usize = 512;
/// Rows a decode forward takes over every stream's window.
pub const ROUND_ROWS: usize = 128;
/// A sliding layer's ring: the window and a prompt chunk.
pub const RING: usize = WINDOW + PROMPT_ROWS;
/// Positions a full layer's page holds (`window_attention.chunk_keys`).
pub const PAGE_TOKENS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapError {
    KeptPagesUnpaged,
}

impl std::fmt::Display for SnapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KeptPagesUnpaged")
    }
}

impl std::error::Error for SnapError {}

/// One copy a run: device address, snapshot offset and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub dev: u64,
    pub off: usize,
    pub len: usize,
}

/// The model facts `bytes` and `each` read (`fwd.Model`'s fields).
pub struct ModelView<'a> {
    pub geo: Geometry,
    pub layers: usize,
    pub context: usize,
    pub paged: bool,
    pub kc: &'a [u64],
    pub vc: &'a [u64],
    pub ids: &'a [u32],
}

impl ModelView<'_> {
    #[must_use]
    pub fn per_slot(&self) -> usize {
        self.context.div_ceil(PAGE_TOKENS)
    }

    #[must_use]
    pub fn cache_len(&self, i: usize) -> usize {
        if full(i) {
            self.context
        } else {
            RING
        }
    }
}

/// Positions a sliding layer keeps at `at`: the keys the next row's window reaches
/// back to.
/// Upstream: `snap.zig:22  pub fn tail`.
#[must_use]
pub fn tail(at: usize) -> usize {
    at.min(WINDOW - 1)
}

/// Bytes a state at `at` copies, its full layers' positions below `from` held as pages.
/// Upstream: `snap.zig:30  pub fn bytes`.
#[must_use]
pub fn bytes(m: &ModelView<'_>, at: usize, from: usize) -> u64 {
    let rb = m.geo.kv_width() * 2;
    let mut n: usize = 0;
    for i in 0..m.layers {
        n += 2 * (if full(i) { at - from } else { tail(at) }) * rb;
    }
    n as u64
}

/// Each layer's cache, K then V, positions `[first, at)` of `slot` (full: from `from`),
/// one copy a run, in order.
/// Upstream: `snap.zig:38  pub fn each`.
pub fn each(
    m: &ModelView<'_>,
    slot: usize,
    at: usize,
    from: usize,
) -> Result<Vec<Run>, SnapError> {
    if from > 0 && (!m.paged || from % PAGE_TOKENS != 0 || from > at) {
        return Err(SnapError::KeptPagesUnpaged);
    }
    let mut runs = Vec::new();
    let mut off = 0usize;
    let rb = m.geo.kv_width() * 2;
    for i in 0..m.layers {
        for cache in [m.kc, m.vc] {
            if full(i) && m.paged {
                let mut p = from;
                while p < at {
                    let into = p % PAGE_TOKENS;
                    let run = (at - p).min(PAGE_TOKENS - into);
                    let row = m.ids[slot * m.per_slot() + p / PAGE_TOKENS] as usize
                        * PAGE_TOKENS
                        + into;
                    runs.push(Run {
                        dev: cache[i].wrapping_add((row * rb) as u64),
                        off,
                        len: run * rb,
                    });
                    off += run * rb;
                    p += run;
                }
                continue;
            }
            let len = m.cache_len(i);
            let base = cache[i].wrapping_add((slot * len * rb) as u64);
            let mut p = if full(i) { 0 } else { at - tail(at) };
            while p < at {
                let row = p % len;
                let run = (at - p).min(len - row);
                runs.push(Run {
                    dev: base.wrapping_add((row * rb) as u64),
                    off,
                    len: run * rb,
                });
                off += run * rb;
                p += run;
            }
        }
    }
    Ok(runs)
}

/// Bytes one stream's caches take.
/// Upstream: `forward.zig:81  Model.streamBytes`.
#[must_use]
pub fn stream_bytes(geo: Geometry, layers: usize, context: usize) -> usize {
    let mut total = 0usize;
    for i in 0..layers {
        total += 2 * (if full(i) { context } else { RING }) * geo.kv_width() * 2;
    }
    total
}

/// Full attention layers among `layers` (`forward.zig:118  fn fullLayers`).
#[must_use]
pub fn full_layers(layers: usize) -> usize {
    (0..layers).filter(|&i| full(i)).count()
}

/// bf16 elements a page id steps in one full layer's K (or V) region: page
/// tokens rows of its kv heads (`forward.zig:114  pub fn pageElems`).
#[must_use]
pub fn page_elems(geo: Geometry) -> usize {
    PAGE_TOKENS * geo.kv_width()
}

/// Bytes a page holds over every full layer's K and V
/// (`forward.zig:125  pub fn pageBytes`).
#[must_use]
pub fn page_bytes(geo: Geometry, layers: usize) -> u64 {
    (full_layers(layers) * 2 * page_elems(geo) * 2) as u64
}

/// The pool layout's bytes one token adds across every full layer
/// (`forward.zig:130  Model.layout`'s full group row).
#[must_use]
pub fn layout_token_bytes(geo: Geometry, layers: usize) -> u64 {
    (2 * geo.kv_width() * 2 * full_layers(layers)) as u64
}

/// Bytes a page holds under that layout (`Layout.pageBytes`).
#[must_use]
pub fn layout_page_bytes(geo: Geometry, layers: usize) -> u64 {
    layout_token_bytes(geo, layers) * PAGE_TOKENS as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SPARK4B;

    /// Mirrors snap.zig:157 "a state holds full layers' positions and each sliding ring's
    /// last window - 1, wrapped runs in order".
    #[test]
    fn state_holds_full_positions_and_sliding_ring_tail_runs_in_order() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30];
        let m = ModelView {
            geo: SPARK4B,
            layers: 4,
            context: 4096,
            paged: false,
            kc: &k,
            vc: &v,
            ids: &[],
        };
        let at = 1500usize;
        let rb = 4 * 256 * 2;
        assert_eq!(
            bytes(&m, at, 0),
            (3 * 2 * 511 * rb + 2 * at * rb) as u64
        );
        let runs = each(&m, 1, at, 0).unwrap();
        assert_eq!(runs.len(), 3 * 2 * 2 + 2);
        assert_eq!(
            runs[0],
            Run {
                dev: (1u64 << 30) + ((RING + 989) * rb) as u64,
                off: 0,
                len: (RING - 989) * rb
            }
        );
        assert_eq!(
            runs[1],
            Run {
                dev: (1u64 << 30) + (RING * rb) as u64,
                off: (RING - 989) * rb,
                len: 476 * rb
            }
        );
        let last = runs[runs.len() - 1];
        assert_eq!(
            last,
            Run {
                dev: (10u64 << 30) + (4096 * rb) as u64,
                off: 2 * 3 * 511 * rb + at * rb,
                len: at * rb
            }
        );
    }

    /// Mirrors snap.zig:180 "a paged state takes a full layer's positions through the
    /// slot's pages, a run a page, in position order".
    #[test]
    fn paged_state_takes_full_layer_positions_through_slot_pages() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30];
        let ids = [0u32, 0, 0, 0, 7, 2, 9, 0];
        let m = ModelView {
            geo: SPARK4B,
            layers: 4,
            context: 4 * PAGE_TOKENS,
            paged: true,
            kc: &k,
            vc: &v,
            ids: &ids,
        };
        let at = 2 * PAGE_TOKENS + 10;
        let rb = 4 * 256 * 2;
        let runs = each(&m, 1, at, 0).unwrap();
        assert_eq!(runs.len(), 3 * 2 + 2 * 3);
        let pt = PAGE_TOKENS;
        let kr = &runs[runs.len() - 6..runs.len() - 3];
        assert_eq!(
            kr[0],
            Run {
                dev: (4u64 << 30) + (7 * pt * rb) as u64,
                off: kr[0].off,
                len: pt * rb
            }
        );
        assert_eq!(
            kr[1],
            Run {
                dev: (4u64 << 30) + (2 * pt * rb) as u64,
                off: kr[0].off + pt * rb,
                len: pt * rb
            }
        );
        assert_eq!(
            kr[2],
            Run {
                dev: (4u64 << 30) + (9 * pt * rb) as u64,
                off: kr[0].off + 2 * pt * rb,
                len: 10 * rb
            }
        );
        let last = runs[runs.len() - 1];
        assert_eq!(
            bytes(&m, at, 0),
            (last.off + last.len) as u64
        );
        // pages 7 and 2 held by reference: only page 9's 10 rows are copied
        let runs = each(&m, 1, at, 2 * pt).unwrap();
        assert_eq!(runs.len(), 3 * 2 + 2);
        let tk = runs[runs.len() - 2];
        assert_eq!(
            tk,
            Run {
                dev: (4u64 << 30) + (9 * pt * rb) as u64,
                off: tk.off,
                len: 10 * rb
            }
        );
        let last = runs[runs.len() - 1];
        assert_eq!(bytes(&m, at, 2 * pt), (last.off + last.len) as u64);
        assert_eq!(
            each(&m, 1, at, pt + 1).unwrap_err(),
            SnapError::KeptPagesUnpaged
        );
    }

    /// Mirrors forward.zig:463 "a stream's caches: three rings of 1,024 a full layer's
    /// context".
    #[test]
    fn stream_bytes_uses_three_rings_and_a_full_layer_context() {
        assert_eq!(RING, 1024);
        let one = stream_bytes(SPARK4B, 4, 4096);
        assert_eq!(one, 2 * (3 * 1024 + 4096) * 1024 * 2);
    }

    /// Mirrors forward.zig:469 "a page's bytes: the pool's layout and the kernels' stride agree".
    #[test]
    fn page_bytes_match_the_pool_layout_and_the_kernels_stride() {
        let geo = SPARK4B;
        let layers = geo.layers;
        assert_eq!(page_bytes(geo, layers), layout_page_bytes(geo, layers));
    }
}
