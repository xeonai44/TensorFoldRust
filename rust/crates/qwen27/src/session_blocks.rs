//! Top two over a rank's vocabulary blocks, shifted by each block's first
//! global token id.
//!
//! Port of `zig/src/families/qwen27/session.zig` `Block` `:139` and
//! `topTwoBlocks` `:142`-`:161` (plus the inline walk `:162`).
//!
//! Labelled adaptations: a block's `lo + id` global id is guarded with
//! `checked_add` returning `BadLogits` instead of trapping on overflow; the
//! top-two values and tie rule are `session::top_two`'s.

use crate::session::{Error, TopTwo, top_two};

/// One rank's block of the vocabulary: `values` are its local logits rows,
/// `lo` its first global token id (upstream session.zig:139  Block).
#[derive(Clone, Copy, Debug)]
pub struct Block<'a> {
    pub values: &'a [u16],
    pub lo: u32,
}

/// Top two over the ranks' blocks, shifted by `lo`: a cross-block tie keeps
/// the lower id, as `argmax`/`pair_pick` do (upstream session.zig:142
/// `topTwoBlocks`).
///
/// # Errors
/// [`Error::BadLogits`] for no blocks, a block with fewer than two values,
/// or a global id overflow; [`Error::NonfiniteLogits`] for a non-finite
/// score in any block.
pub fn top_two_blocks(blocks: &[Block<'_>]) -> Result<TopTwo, Error> {
    if blocks.is_empty() {
        return Err(Error::BadLogits);
    }
    let mut result = TopTwo {
        ids: [0, 1],
        logits: [f32::NEG_INFINITY; 2],
    };
    for block in blocks {
        let one = top_two(block.values)?;
        for (id, value) in one.ids.into_iter().zip(one.logits) {
            let global = block.lo.checked_add(id).ok_or(Error::BadLogits)?;
            if value > result.logits[0] {
                result.logits[1] = result.logits[0];
                result.ids[1] = result.ids[0];
                result.logits[0] = value;
                result.ids[0] = global;
            } else if value > result.logits[1] {
                result.logits[1] = value;
                result.ids[1] = global;
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream `session.zig:162`: a pair's merged top two shifts each
    /// block to global ids and a cross-block tie keeps the lower id.
    #[test]
    fn a_pairs_merged_top_two_shifts_blocks_and_keeps_the_lower_tie() {
        let top = top_two_blocks(&[
            Block {
                values: &[0x3f80, 0x4000, 0x4040],
                lo: 0,
            },
            Block {
                values: &[0x4040, 0xbf80],
                lo: 4,
            },
        ])
        .unwrap();
        assert_eq!([2u32, 4], top.ids);
        assert_eq!([3.0f32, 3.0], top.logits);
        assert_eq!(
            Err(Error::NonfiniteLogits),
            top_two_blocks(&[Block {
                values: &[0x3f80, 0x7fc0],
                lo: 0
            }])
        );
        assert_eq!(Err(Error::BadLogits), top_two_blocks(&[]));
    }

    /// Port-added: three blocks widen the global shift, a one-value block
    /// refuses, and an id past `u32::MAX` refuses instead of wrapping.
    #[test]
    fn blocks_refuse_short_values_and_overflowing_ids() {
        let top = top_two_blocks(&[
            Block {
                values: &[0x4000, 0x3f80],
                lo: 100,
            },
            Block {
                values: &[0x4040, 0x4000],
                lo: 200,
            },
            Block {
                values: &[0xc000, 0x3f00],
                lo: 300,
            },
        ])
        .unwrap();
        assert_eq!([200u32, 100], top.ids);
        assert_eq!([3.0f32, 2.0], top.logits);
        assert_eq!(
            Err(Error::BadLogits),
            top_two_blocks(&[Block {
                values: &[0x3f80],
                lo: 0
            }])
        );
        assert_eq!(
            Err(Error::BadLogits),
            top_two_blocks(&[Block {
                values: &[0x4000, 0x3f80],
                lo: u32::MAX
            }])
        );
    }
}
