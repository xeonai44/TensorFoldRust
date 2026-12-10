//! A test check of attention plans: whether the prefix kernel would read a
//! key some live row must not see.
//!
//! Port of `zig/src/families/qwen27/attention_plan_masks.zig` (43 lines).

use crate::attention_plan::{GLOBAL_WORDS, NODE_WORDS, Plan, STREAM_WORDS};

/// Whether `q27_attn_prefix`, reading this plan, has a key in its range that
/// some live row of the tile must not see (attention_plan_masks.zig:10
/// prefixMasks).
pub fn prefix_masks(p: &Plan) -> bool {
    let g = p.geometry.group() as usize;
    for t in 0..p.tiles as usize {
        let st = p.tile_stream[t] as usize;
        let at = GLOBAL_WORDS + st * STREAM_WORDS;
        let rows = p.meta[at + 2] as usize;
        let lt = t - p.meta[at + 3] as usize;
        let first = p.meta[at + 6] as usize;
        let start = p.meta[at + 4] as u32;
        let limit = p.meta[at + 9] as u32;
        for c in 0..p.meta[at + 1] as usize {
            for widest in [false, true] {
                let mut wa = u32::MAX;
                let mut wb = 0u32;
                for i in 0..16 {
                    let ck = p.nodes[(first + (lt * 16 + i).min(g * rows - 1) / g) * NODE_WORDS + 2]
                        as u32;
                    wa = wa.min(ck);
                    wb = wb.max(ck);
                }
                let w = if widest { wb } else { wa };
                let mut seen = u32::MAX;
                for i in 0..16 {
                    let q = lt * 16 + i;
                    if q >= g * rows {
                        continue;
                    }
                    let ck = p.nodes[(first + q / g) * NODE_WORDS + 2] as u32;
                    seen = seen.min(if ck == w {
                        limit.min(start + (q / g) as u32 + 1)
                    } else {
                        0
                    });
                }
                let kbeg = c as u32 * w;
                if seen.max(kbeg) < (kbeg + w).min(limit) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_plan::{Geometry, Window};

    /// The check: a chain of rows at different positions has keys in the
    /// prefix kernel's range that an earlier row must not see; one row has
    /// none.
    #[test]
    fn a_chain_masks_and_a_single_row_does_not() {
        let chain = [Window {
            parents: &[-1, 0, 1, 2],
            start: 600,
            capacity: 1024,
        }];
        let p = Plan::init(&chain, Geometry::default()).unwrap();
        assert!(prefix_masks(&p));
        let single = [Window {
            parents: &[-1],
            start: 600,
            capacity: 1024,
        }];
        let p = Plan::init(&single, Geometry::default()).unwrap();
        assert!(!prefix_masks(&p));
    }
}
