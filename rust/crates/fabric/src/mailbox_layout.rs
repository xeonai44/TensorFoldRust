//! The mailbox region for 2 to 8 ranks on one host: control words, then
//! one inbox a rank.
//!
//! Port of `zig/src/fabric/tp/mailbox_layout.zig` (242 lines).

/// The most ranks one region serves (the kernel's tables are this long).
pub const MAX_WORLD: u32 = 8;
/// The largest grid; one flag line a block.
pub const MAX_BLOCKS: u32 = 16;
/// One flag a cache line, so pollers of different flags never share one.
pub const LINE_BYTES: usize = 128;
/// Shared control words at the start: `[0]` abort, a failure record a rank
/// at word 16 + 8 r.
pub const CTRL_BYTES: usize = 4096;
/// Slots are whole pages: 16-byte vector copies and page-sized host
/// registration.
pub const SLOT_ALIGN: usize = 4096;
/// The page of copy-engine flag lines a source has in a destination's
/// inbox (data line, ack line).
pub const CE_FLAG_BYTES: usize = 4096;
/// One source's flags in an inbox: both parities, one line a block.
pub const SOURCE_FLAG_BYTES: usize = 2 * MAX_BLOCKS as usize * LINE_BYTES;

const _: () = assert!(4 * (16 + 8 * MAX_WORLD as usize) <= CTRL_BYTES);

/// The layout's refusal (upstream's `error.Unsupported`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsupported;

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unsupported")
    }
}

impl std::error::Error for Unsupported {}

/// Round `n` up to a multiple of the power-of-two `align`.
fn align_forward(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

/// Grid for `n` bytes a rank: one block per 16 KiB, a power of two, at most
/// `MAX_BLOCKS` (every rank picks the same) (upstream mailbox_layout.zig:25
/// blocksFor).
pub fn blocks_for(n: usize) -> u32 {
    let want = n.max(1).div_ceil(16 * 1024) as u32;
    want.next_power_of_two().min(MAX_BLOCKS)
}

/// One host's mailbox region geometry (upstream mailbox_layout.zig:38
/// Layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub world: u32,
    /// Bytes of one data slot: the largest shard a rank sends, rounded up to
    /// whole pages.
    pub slot_bytes: usize,
    /// Bytes of one LL slot (two ranks' small calls), after the data slots;
    /// 0: none.
    pub ll_bytes: usize,
    /// Bytes of one copy-engine slot, after the LL slots; 0: none.
    pub ce_bytes: usize,
}

impl Layout {
    /// The layout for `world` ranks sending at most `max_bytes` each
    /// (upstream mailbox_layout.zig:48 init).
    pub fn init(world: u32, max_bytes: usize) -> Result<Layout, Unsupported> {
        Layout::init_full(world, max_bytes, 0, false)
    }

    /// `init` with LL slots for shards of at most `ll_max` bytes (two ranks
    /// only) (upstream mailbox_layout.zig:53 initLL).
    pub fn init_ll(world: u32, max_bytes: usize, ll_max: usize) -> Result<Layout, Unsupported> {
        Layout::init_full(world, max_bytes, ll_max, false)
    }

    /// `initLL` and, for two ranks with `ce`, a copy-engine slot of a data
    /// slot's size (upstream mailbox_layout.zig:58 initFull).
    pub fn init_full(
        world: u32,
        max_bytes: usize,
        ll_max: usize,
        ce: bool,
    ) -> Result<Layout, Unsupported> {
        if !(2..=MAX_WORLD).contains(&world) {
            return Err(Unsupported);
        }
        let ll: usize = if world == 2 && ll_max > 0 {
            align_forward(2 * ll_max, SLOT_ALIGN)
        } else {
            0
        };
        let slot_size = align_forward(max_bytes.max(1), SLOT_ALIGN);
        Ok(Layout {
            world,
            slot_bytes: slot_size,
            ll_bytes: ll,
            ce_bytes: if world == 2 && ce { slot_size } else { 0 },
        })
    }

    /// Bytes of one rank's inbox: a flag block, two data slots and two LL
    /// slots for each of the other ranks, then the copy-engine area
    /// (upstream mailbox_layout.zig:66 inboxBytes).
    pub fn inbox_bytes(self) -> usize {
        (self.world - 1) as usize
            * (SOURCE_FLAG_BYTES + 2 * self.slot_bytes + 2 * self.ll_bytes)
            + self.ce_area()
    }

    /// Bytes of the whole region: ctrl + world * inbox (upstream
    /// mailbox_layout.zig:71 len).
    pub fn len(self) -> usize {
        CTRL_BYTES + self.world as usize * self.inbox_bytes()
    }

    /// A region is never empty (the control page alone is bytes).
    pub fn is_empty(self) -> bool {
        false
    }

    /// Where rank `dst`'s inbox starts (upstream mailbox_layout.zig:76
    /// inbox).
    pub fn inbox(self, dst: u32) -> usize {
        assert!(dst < self.world, "a rank of the world");
        CTRL_BYTES + dst as usize * self.inbox_bytes()
    }

    /// `src`'s place among `dst`'s sources: the ranks other than `dst`, in
    /// rank order (upstream mailbox_layout.zig:82 source).
    pub fn source(src: u32, dst: u32) -> usize {
        assert!(src != dst, "a source is not its destination");
        if src < dst {
            src as usize
        } else {
            (src - 1) as usize
        }
    }

    /// The flag line `src` stores `seq` into for `block` of a launch of
    /// `parity`, in `dst`'s inbox (upstream mailbox_layout.zig:88 flag).
    pub fn flag(self, src: u32, dst: u32, parity: u32, block: u32) -> usize {
        assert!(src < self.world && block < MAX_BLOCKS, "a rank and a block");
        self.inbox(dst)
            + ((Layout::source(src, dst) * 2 + parity as usize) * MAX_BLOCKS as usize + block as usize)
                * LINE_BYTES
    }

    /// The data slot `src` writes its shard into for a launch of `parity`,
    /// in `dst`'s inbox (upstream mailbox_layout.zig:94 slot).
    pub fn slot(self, src: u32, dst: u32, parity: u32) -> usize {
        assert!(src < self.world, "a rank");
        self.inbox(dst)
            + (self.world - 1) as usize * SOURCE_FLAG_BYTES
            + (Layout::source(src, dst) * 2 + parity as usize) * self.slot_bytes
    }

    /// The LL slot `src` writes into for a launch of `parity`, in `dst`'s inbox
    /// (ll_bytes > 0) (upstream mailbox_layout.zig:100 llSlot).
    pub fn ll_slot(self, src: u32, dst: u32, parity: u32) -> usize {
        assert!(src < self.world && self.ll_bytes > 0, "a rank and an LL area");
        self.inbox(dst)
            + (self.world - 1) as usize * (SOURCE_FLAG_BYTES + 2 * self.slot_bytes)
            + (Layout::source(src, dst) * 2 + parity as usize) * self.ll_bytes
    }

    /// The page of flag lines `src` writes into `dst`'s inbox for the
    /// copy-engine protocol (upstream mailbox_layout.zig:106 ceFlags).
    pub fn ce_flags(self, src: u32, dst: u32) -> usize {
        assert!(src < self.world && self.ce_bytes > 0, "a rank and a CE area");
        self.inbox(dst)
            + (self.world - 1) as usize
                * (SOURCE_FLAG_BYTES + 2 * self.slot_bytes + 2 * self.ll_bytes)
            + Layout::source(src, dst) * CE_FLAG_BYTES
    }

    /// The copy-engine slot `src` writes its shard into, in `dst`'s inbox
    /// (upstream mailbox_layout.zig:112 ceSlot).
    pub fn ce_slot(self, src: u32, dst: u32) -> usize {
        assert!(src < self.world && self.ce_bytes > 0, "a rank and a CE area");
        self.inbox(dst)
            + (self.world - 1) as usize
                * (SOURCE_FLAG_BYTES + 2 * self.slot_bytes + 2 * self.ll_bytes + CE_FLAG_BYTES)
            + Layout::source(src, dst) * self.ce_bytes
    }

    fn ce_area(self) -> usize {
        if self.ce_bytes > 0 {
            (self.world - 1) as usize * (CE_FLAG_BYTES + self.ce_bytes)
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_grow_with_the_shard_and_stay_powers_of_two() {
        // upstream mailbox_layout.zig:30's test
        assert_eq!(blocks_for(4096), 1);
        assert_eq!(blocks_for(16 * 1024), 1);
        assert_eq!(blocks_for(16 * 1024 + 1), 2);
        assert_eq!(blocks_for(64 * 1024), 4);
        assert_eq!(blocks_for(4 << 20), 16);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Span {
        at: usize,
        len: usize,
    }

    #[test]
    fn every_flag_line_and_slot_once_tiling_the_region() {
        // upstream mailbox_layout.zig:129's test
        let sizes = [1usize, 16, 4096, 4097, 64 * 1024, 256 * 1024, 1 << 20, 16 << 20];
        let mut spans: Vec<Span> = Vec::new();
        for w in 2..=MAX_WORLD as usize {
            for max_bytes in sizes {
                let world = w as u32;
                let l = Layout::init(world, max_bytes).unwrap();
                assert!(l.slot_bytes >= max_bytes && l.slot_bytes.is_multiple_of(SLOT_ALIGN));
                assert_eq!(
                    l.len(),
                    CTRL_BYTES + world as usize * (world - 1) as usize * (SOURCE_FLAG_BYTES + 2 * l.slot_bytes)
                );
                spans.clear();
                spans.push(Span { at: 0, len: CTRL_BYTES });
                for d in 0..world {
                    for s in 0..world {
                        if s == d {
                            continue;
                        }
                        for parity in [0u32, 1] {
                            let at = l.slot(s, d, parity);
                            assert_eq!(at % SLOT_ALIGN, 0);
                            spans.push(Span { at, len: l.slot_bytes });
                            for b in 0..MAX_BLOCKS {
                                let f = l.flag(s, d, parity, b);
                                assert_eq!(f % LINE_BYTES, 0);
                                // the kernel steps from the parity-0, block-0 line by whole lines
                                assert_eq!(l.flag(s, d, 0, 0) + (parity as usize * MAX_BLOCKS as usize + b as usize) * LINE_BYTES, f);
                                spans.push(Span { at: f, len: LINE_BYTES });
                            }
                        }
                        assert_eq!(l.slot(s, d, 0) + l.slot_bytes, l.slot(s, d, 1));
                    }
                }
                // sorted, each span starts where the last ended and the last ends at len
                spans.sort_by_key(|x| x.at);
                let mut end: usize = 0;
                for sp in &spans {
                    assert_eq!(end, sp.at, "a gap or overlap");
                    end = sp.at + sp.len;
                }
                assert_eq!(l.len(), end);
                assert_eq!(
                    spans.len(),
                    (2 + 2 * MAX_BLOCKS as usize) * world as usize * (world - 1) as usize + 1
                );
            }
        }
    }

    #[test]
    fn two_ranks_keep_the_two_rank_kernels_region_and_offsets() {
        // upstream mailbox_layout.zig:170's test
        for max_bytes in [4096usize, 256 * 1024, 1 << 20] {
            let l = Layout::init(2, max_bytes).unwrap();
            let slot = align_forward(max_bytes, 4096);
            assert_eq!(l.len(), CTRL_BYTES + 2 * (SOURCE_FLAG_BYTES + 2 * slot));
            for me in [0u32, 1] {
                let peer = 1 - me;
                assert_eq!(l.flag(me, peer, 0, 0), CTRL_BYTES + peer as usize * (SOURCE_FLAG_BYTES + 2 * slot));
                assert_eq!(l.slot(me, peer, 0), CTRL_BYTES + peer as usize * (SOURCE_FLAG_BYTES + 2 * slot) + SOURCE_FLAG_BYTES);
                assert_eq!(l.flag(peer, me, 0, 0), CTRL_BYTES + me as usize * (SOURCE_FLAG_BYTES + 2 * slot));
                assert_eq!(l.slot(peer, me, 0), CTRL_BYTES + me as usize * (SOURCE_FLAG_BYTES + 2 * slot) + SOURCE_FLAG_BYTES);
            }
        }
    }

    #[test]
    fn two_ranks_ll_slots_follow_each_inboxs_data_slots_tile_it_and_move_no_flag_or_data_slot() {
        // upstream mailbox_layout.zig:186's test
        for max_bytes in [4096usize, 4 << 20] {
            for ll_max in [8usize, 40 * 1024, 64 * 1024 + 8] {
                let plain = Layout::init(2, max_bytes).unwrap();
                let l = Layout::init_ll(2, max_bytes, ll_max).unwrap();
                assert!(l.ll_bytes >= 2 * ll_max && l.ll_bytes.is_multiple_of(SLOT_ALIGN));
                assert_eq!(l.len(), plain.len() + 2 * 2 * l.ll_bytes);
                for dst in [0u32, 1] {
                    let src = 1 - dst;
                    // inbox dst: [flags][data 0][data 1][ll 0][ll 1], nothing past it
                    assert_eq!(l.flag(src, dst, 0, 0), l.inbox(dst));
                    assert_eq!(l.slot(src, dst, 0), l.inbox(dst) + SOURCE_FLAG_BYTES);
                    assert_eq!(l.ll_slot(src, dst, 0), l.slot(src, dst, 1) + l.slot_bytes);
                    assert_eq!(l.ll_slot(src, dst, 1), l.ll_slot(src, dst, 0) + l.ll_bytes);
                    assert_eq!(l.ll_slot(src, dst, 1) + l.ll_bytes, l.inbox(dst) + l.inbox_bytes());
                    assert_eq!(l.ll_slot(src, dst, 0) % SLOT_ALIGN, 0);
                }
            }
        }
        // above two ranks the LL ask is ignored
        let four = Layout::init_ll(4, 4096, 40 * 1024).unwrap();
        assert_eq!(four.ll_bytes, 0);
        assert_eq!(four.len(), Layout::init(4, 4096).unwrap().len());
    }

    #[test]
    fn two_ranks_copy_engine_flags_and_slot_close_each_inbox_after_the_ll_slots() {
        // upstream mailbox_layout.zig:209's test
        for max_bytes in [4096usize, 4 << 20] {
            for ll_max in [0usize, 24 * 1024] {
                let before = Layout::init_ll(2, max_bytes, ll_max).unwrap();
                let l = Layout::init_full(2, max_bytes, ll_max, true).unwrap();
                assert_eq!(l.ce_bytes, before.slot_bytes);
                assert_eq!(l.len(), before.len() + 2 * (CE_FLAG_BYTES + l.ce_bytes));
                for dst in [0u32, 1] {
                    let src = 1 - dst;
                    // inside its own inbox every earlier offset is where it was
                    assert_eq!(l.slot(src, dst, 0) - l.inbox(dst), before.slot(src, dst, 0) - before.inbox(dst));
                    assert_eq!(l.flag(src, dst, 1, 3) - l.inbox(dst), before.flag(src, dst, 1, 3) - before.inbox(dst));
                    if ll_max > 0 {
                        assert_eq!(l.ll_slot(src, dst, 1) - l.inbox(dst), before.ll_slot(src, dst, 1) - before.inbox(dst));
                    }
                    // inbox dst: [..before..][ce flags page][ce slot], ending at its end
                    assert_eq!(l.ce_flags(src, dst) - l.inbox(dst), before.inbox_bytes());
                    assert_eq!(l.ce_slot(src, dst), l.ce_flags(src, dst) + CE_FLAG_BYTES);
                    assert_eq!(l.ce_slot(src, dst) + l.ce_bytes, l.inbox(dst) + l.inbox_bytes());
                    assert_eq!(l.ce_slot(src, dst) % SLOT_ALIGN, 0);
                    const { assert!(LINE_BYTES * 2 <= CE_FLAG_BYTES) }; // the data and ack lines fit the page
                }
            }
        }
        // more than two ranks: no copy-engine area
        let four = Layout::init_full(4, 4096, 0, true).unwrap();
        assert_eq!(four.ce_bytes, 0);
        assert_eq!(four.len(), Layout::init(4, 4096).unwrap().len());
    }

    #[test]
    fn one_rank_and_more_than_eight_are_refused() {
        // upstream mailbox_layout.zig:235's test
        assert_eq!(Layout::init(0, 4096), Err(Unsupported));
        assert_eq!(Layout::init(1, 4096), Err(Unsupported));
        assert_eq!(Layout::init(MAX_WORLD + 1, 4096), Err(Unsupported));
        assert_eq!(Layout::source(0, 3), 0);
        assert_eq!(Layout::source(2, 3), 2);
        assert_eq!(Layout::source(4, 3), 3);
    }
}
