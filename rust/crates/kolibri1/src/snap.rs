//! A stream's cache state at a prompt position, for the core prompt cache: full
//! layers' keys, sliding layers' window.
//!
//! Port of the host byte/run planning of `zig/src/families/kolibri1/snap.zig`
//! (`tail`, `bytes`, run planning of `each`). Device buffers and blob copies
//! need CUDA and a live model and are not part of this slice.

use crate::config::MAX_LAYERS;

/// Rows a page of keys/values holds (`fwd.page_tokens`).
pub const PAGE_TOKENS: usize = 512;

/// A model's cache shape as the snapshot planner reads it.
#[derive(Clone, Debug)]
pub struct ModelShape {
    pub layers: usize,
    pub full: [bool; MAX_LAYERS],
    pub kv_from: [Option<u8>; MAX_LAYERS],
    pub window: usize,
    pub context: usize,
    pub ring: usize,
    pub paged: bool,
    pub ids: Vec<u32>,
    pub per_slot: usize,
    pub page_tokens: usize,
    pub k: Vec<u64>,
    pub v: Vec<u64>,
    /// Bytes of one row of keys or values for one layer.
    pub row_bytes: usize,
}

impl ModelShape {
    #[must_use]
    pub fn per_slot(&self) -> usize {
        self.per_slot
    }

    /// Upstream: `fwd.page_elems` for a layer's pages (tokens x hidden elems).
    #[must_use]
    pub fn page_elems(&self) -> usize {
        self.page_tokens * self.row_bytes / 2
    }

    /// Bytes a page holds in one full layer's K or V region.
    #[must_use]
    pub fn chunk(&self) -> u64 {
        (self.page_elems() * 2) as u64
    }

    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.page_elems() * 2
    }
}

/// One copy run: device address, snapshot offset, byte length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub dev: u64,
    pub off: usize,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapError {
    KeptPagesUnpaged,
    PastContext,
    NotAtMark,
}

impl std::fmt::Display for SnapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SnapError {}

/// Positions a sliding layer keeps at `at`: the next row reads
/// `(at - window, at]`, so `window - 1` before it.
///
/// Upstream: `snap.zig:23  fn tail`.
fn tail(m: &ModelShape, at: usize) -> usize {
    at.min(m.window - 1)
}

/// Bytes a state at `at` copies, its full layers' positions below `from` held
/// as pages.
///
/// Upstream: `snap.zig:31  pub fn bytes`.
#[must_use]
pub fn bytes(m: &ModelShape, at: usize, from: usize) -> u64 {
    let mut n: usize = 0;
    for i in 0..m.layers {
        if m.kv_from[i].is_some() {
            continue;
        }
        n += 2 * if m.full[i] {
            at - from
        } else {
            tail(m, at)
        };
    }
    n as u64 * m.row_bytes as u64
}

/// Each layer's cache, K then V, and positions `[first, at)` of `slot` (full:
/// from `from`), one copy a run, in order.
///
/// Upstream: `snap.zig:39  fn each`.
///
/// # Errors
/// [`SnapError::KeptPagesUnpaged`] when `from` is nonzero on an unpaged model,
/// off a page boundary or past `at`.
pub fn plan_runs(
    m: &ModelShape,
    slot: usize,
    at: usize,
    from: usize,
) -> Result<Vec<Run>, SnapError> {
    if from > 0 && (!m.paged || from % m.page_tokens != 0 || from > at) {
        return Err(SnapError::KeptPagesUnpaged);
    }
    let rb = m.row_bytes;
    let mut out = Vec::new();
    let mut off: usize = 0;
    for i in 0..m.layers {
        if m.kv_from[i].is_some() {
            continue; // its source's cache, kept once there
        }
        let full = m.full[i];
        for cache in [&m.k, &m.v] {
            if full && m.paged {
                // pages: p in page p / page_tokens of the slot's row, a copy a run within one
                let mut p = from;
                while p < at {
                    let into = p % m.page_tokens;
                    let run = (at - p).min(m.page_tokens - into);
                    let page = m.ids[slot * m.per_slot() + p / m.page_tokens] as usize;
                    let row = page * m.page_tokens + into;
                    out.push(Run {
                        dev: cache[i] + (row * rb) as u64,
                        off,
                        len: run * rb,
                    });
                    off += run * rb;
                    p += run;
                }
                continue;
            }
            let len = if full { m.context } else { m.ring };
            let base = cache[i] + slot as u64 * len as u64 * rb as u64;
            let mut p = if full { 0 } else { at - tail(m, at) };
            while p < at {
                let row = p % len;
                let run = (at - p).min(len - row);
                out.push(Run {
                    dev: base + (row * rb) as u64,
                    off,
                    len: run * rb,
                });
                off += run * rb;
                p += run;
            }
        }
    }
    Ok(out)
}

/// Pages a state at `at` (full layers from `from`) takes when its copied rows
/// are kept in pool pages: `Blob.pagesFor(bytes, chunk, regions)`.
///
/// Upstream: `snap.zig:144  pub fn blobPages`.
#[must_use]
pub fn blob_pages(m: &ModelShape, at: usize, from: usize) -> usize {
    let chunk = m.chunk();
    let regions = (m.page_bytes() as u64 / chunk) as usize;
    let bytes = bytes(m, at, from);
    let per = (chunk * regions.max(1) as u64).max(1);
    (bytes.div_ceil(per) as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(full1: bool, paged: bool) -> ModelShape {
        let mut full = [false; MAX_LAYERS];
        full[1] = full1;
        ModelShape {
            layers: 2,
            full,
            kv_from: [None; MAX_LAYERS],
            window: 5,
            context: if paged { 3 * PAGE_TOKENS } else { 64 },
            ring: 8,
            paged,
            ids: if paged {
                vec![0, 0, 0, 5, 1, 0]
            } else {
                Vec::new()
            },
            per_slot: if paged { 3 } else { 0 },
            page_tokens: PAGE_TOKENS,
            k: if paged {
                vec![1 << 30, 2 << 30]
            } else {
                vec![1 << 20, 2 << 20]
            },
            v: if paged {
                vec![3 << 30, 4 << 30]
            } else {
                vec![3 << 20, 4 << 20]
            },
            row_bytes: 256,
        }
    }

    /// Upstream: `snap.zig:152  test "a state holds full layers' positions and each sliding ring's window, wrapped runs in position order"`.
    #[test]
    fn a_state_holds_full_layers_positions_and_each_sliding_rings_window_wrapped_runs_in_position_order()
    {
        let m = shape(true, false);
        let rb = 256;
        assert_eq!(bytes(&m, 10, 0), 2 * (4 + 10) * rb as u64);
        let runs = plan_runs(&m, 1, 10, 0).unwrap();
        let want: [[usize; 3]; 6] = [
            [((1u64 << 20) + (8 + 6) * 256) as usize, 0, 2 * rb],
            [((1u64 << 20) + 8 * 256) as usize, 2 * rb, 2 * rb],
            [((3u64 << 20) + (8 + 6) * 256) as usize, 4 * rb, 2 * rb],
            [((3u64 << 20) + 8 * 256) as usize, 6 * rb, 2 * rb],
            [((2u64 << 20) + 64 * 256) as usize, 8 * rb, 10 * rb],
            [((4u64 << 20) + 64 * 256) as usize, 18 * rb, 10 * rb],
        ];
        let got: Vec<[usize; 3]> = runs
            .iter()
            .map(|r| [r.dev as usize, r.off, r.len])
            .collect();
        assert_eq!(got, want);
    }

    /// Upstream: `snap.zig:179  test "a paged state takes a full layer's positions through the slot's pages, a run a page, in position order"`.
    #[test]
    fn a_paged_state_takes_a_full_layers_positions_through_the_slots_pages_a_run_a_page_in_position_order()
    {
        let m = shape(true, true);
        let rb = 256;
        let pt = PAGE_TOKENS;
        let at = pt + 7; // page 5 whole, then 7 rows of page 1
        let runs = plan_runs(&m, 1, at, 0).unwrap();
        assert_eq!(runs.len(), 2 + 2 * 2); // sliding K and V: one run each
        let kr = &runs[2..4];
        assert_eq!(
            [kr[0].dev as usize, kr[0].off, kr[0].len],
            [((2u64 << 30) + 5 * pt as u64 * rb as u64) as usize, 8 * rb, pt * rb]
        );
        assert_eq!(
            [kr[1].dev as usize, kr[1].off, kr[1].len],
            [
                ((2u64 << 30) + pt as u64 * rb as u64) as usize,
                8 * rb + pt * rb,
                7 * rb
            ]
        );
        assert_eq!(
            [runs[5].dev as usize, runs[5].off, runs[5].len],
            [
                ((4u64 << 30) + pt as u64 * rb as u64) as usize,
                bytes(&m, at, 0) as usize - 7 * rb,
                7 * rb
            ]
        );
        // page 5 held by reference: only page 1's 7 rows are copied
        let runs = plan_runs(&m, 1, at, pt).unwrap();
        assert_eq!(runs.len(), 2 + 2);
        assert_eq!(
            [runs[2].dev as usize, runs[2].off, runs[2].len],
            [
                ((2u64 << 30) + pt as u64 * rb as u64) as usize,
                runs[2].off,
                7 * rb
            ]
        );
        assert_eq!(
            bytes(&m, at, pt) as usize,
            runs[3].off + runs[3].len
        );
        assert_eq!(
            plan_runs(&m, 1, at, pt + 1),
            Err(SnapError::KeptPagesUnpaged)
        );
        assert!(blob_pages(&m, at, pt) >= 1);
    }
}
