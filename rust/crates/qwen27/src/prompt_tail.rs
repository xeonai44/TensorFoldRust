//! A prompt pass's last layer past its keys and values: none of its rows
//! (`keysOnly`), or the kept row's block (`first`).
//!
//! Port of the host planning half of `zig/src/families/qwen27/prompt_tail.zig`
//! (142 lines). The Metal `keysForward` body and the runner-coupled `facts` /
//! `on` accessors need the GPU runner and are device tranche gaps.

use tensorfold_core::lane_projection::REG_ROWS;
use tensorfold_core::prompt_tail;

/// The tail starts on a lane block, so its q, o and MLP dispatches are the
/// ones a whole pass makes there.
///
/// Upstream: `prompt_tail.zig:11  pub const block`.
pub const BLOCK: usize = REG_ROWS;

/// The last layer's schedule constants agree (upstream's comptime assert).
pub const TAIL_ROWS: usize = prompt_tail::ROWS;

/// What reads the last layer's rows besides the head, and whether the pass
/// keeps a row at all.
///
/// Upstream: `prompt_tail.zig:16  pub const Facts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    /// The pass keeps no row's logits (a prompt chunk before the last).
    pub keeps_none: bool,
    /// Decoded rows (no prompt kernels), a verify that is not an accepted
    /// chain, or a head other than the last row.
    pub plain: bool,
    /// A drafter's or MTP head's tap on the last layer's rows.
    pub last_tapped: bool,
    /// A tensor-parallel pair: each layer's seams are counted on both ranks.
    pub pair: bool,
    /// The Neural Engine's MLP share steps through every layer.
    pub ane: bool,
    pub images: bool,
    pub moe: bool,
    /// A last-layer projection whose dispatches depend on the row count past
    /// a 128-row block (raw or long rows).
    pub unaligned: bool,
    pub last_attention: bool,
}

impl Default for Facts {
    fn default() -> Facts {
        Facts {
            keeps_none: false,
            plain: false,
            last_tapped: false,
            pair: false,
            ane: false,
            images: false,
            moe: false,
            unaligned: false,
            last_attention: true,
        }
    }
}

/// Whether the last layer runs its keys and values alone.
///
/// Upstream: `prompt_tail.zig:34  pub fn keysOnly`.
#[must_use]
pub fn keys_only(f: Facts) -> bool {
    f.keeps_none && !f.last_tapped && !f.pair && !f.ane && f.last_attention
}

/// The tail's first row: the last lane block of the chunk's rows, or None
/// when every row runs the last layer.
///
/// Upstream: `prompt_tail.zig:39  pub fn first`.
#[must_use]
pub fn first(f: Facts, total: usize, nseg: usize) -> Option<u32> {
    let readers =
        f.keeps_none || f.plain || f.pair || f.ane || f.images || f.last_tapped;
    prompt_tail::start(prompt_tail::Facts {
        total,
        nseg,
        readers,
        fits: !f.moe && !f.unaligned,
    })?;
    Some((BLOCK * ((total - 1) / BLOCK)) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors prompt_tail.zig:107: each planted reader of the last layer's
    /// rows refuses it.
    #[test]
    fn each_planted_reader_of_the_last_layers_rows_refuses_it() {
        let open = Facts {
            keeps_none: true,
            ..Default::default()
        };
        assert!(keys_only(open));
        let mut refused = 0usize;
        for f in [
            Facts {
                last_tapped: true,
                ..open
            },
            Facts { pair: true, ..open },
            Facts { ane: true, ..open },
        ] {
            if !keys_only(f) {
                refused += 1;
            }
        }
        for f in [
            Facts {
                keeps_none: false,
                ..Default::default()
            },
            Facts {
                keeps_none: true,
                last_attention: false,
                ..Default::default()
            },
        ] {
            if !keys_only(f) {
                refused += 1;
            }
        }
        assert_eq!(5, refused);
    }

    /// Mirrors prompt_tail.zig:122: a plain chunk past one block starts on its
    /// last lane block.
    #[test]
    fn a_plain_chunk_past_one_block_starts_on_its_last_lane_block() {
        assert_eq!(BLOCK, TAIL_ROWS);
        for total in [129usize, 256, 257, 300, 2048] {
            let s = first(
                Facts {
                    keeps_none: false,
                    ..Default::default()
                },
                total,
                1,
            )
            .expect("a tail");
            let s = s as usize;
            assert!(s % BLOCK == 0 && s < total && total - s <= BLOCK);
        }
        assert_eq!(
            None,
            first(
                Facts {
                    keeps_none: false,
                    ..Default::default()
                },
                BLOCK,
                1
            )
        );
    }

    /// Mirrors prompt_tail.zig:130: each planted reader or misfit refuses the
    /// block.
    #[test]
    fn each_planted_reader_or_misfit_refuses_the_block() {
        let open = Facts {
            keeps_none: false,
            ..Default::default()
        };
        assert!(first(open, 4096, 1).is_some());
        let mut refused = 0usize;
        for f in [
            Facts {
                keeps_none: true,
                ..open
            },
            Facts { plain: true, ..open },
            Facts { pair: true, ..open },
            Facts { ane: true, ..open },
            Facts { images: true, ..open },
            Facts {
                last_tapped: true,
                ..open
            },
            Facts { moe: true, ..open },
            Facts { unaligned: true, ..open },
        ] {
            if first(f, 4096, 1).is_none() {
                refused += 1;
            }
        }
        assert_eq!(8, refused);
        assert_eq!(None, first(open, 4096, 2));
    }
}
