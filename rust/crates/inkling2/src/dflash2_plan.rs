//! Host launch plans, ABI structs and arithmetic checks for DFlash2 batch
//! attend, fast top-k and Q4/Q8 linears.
//!
//! Port of `zig/src/families/inkling2/dflash2_plan.zig` (570 lines), the plan
//! and ABI half: the sizing rules, the kernel argument records, the block
//! descriptor, the Q8 schedules and the bit selector. The bitonic top-k and
//! the 4-bit quantizer follow.

pub const Q8_GROUP: usize = 64;
pub const Q8_REG_ROWS: usize = 128;
pub const TG_MEM_LIMIT: usize = 32768;
pub const MAX_HELD_SLOTS: usize = 64;
pub const SEQ_SLOT_STRIDE: usize = 16;

/// Logits scratch width: shortlist rows aligned to 32 when set, else the full
/// padded vocabulary (dflash2_plan.zig:11 logitsVocab).
pub fn logits_vocab(vocab: usize, unpadded_vocab: usize, shortlist: Option<usize>) -> usize {
    match shortlist {
        Some(k) => k.next_multiple_of(32),
        None => vocab.max(unpadded_vocab.next_multiple_of(32)),
    }
}

/// Byte offset of `slot`'s first drafted token
/// (dflash2_plan.zig:17 heldDraftsByteOffset).
pub fn held_drafts_byte_offset(slot: usize) -> usize {
    (slot * SEQ_SLOT_STRIDE + 1) * std::mem::size_of::<u32>()
}

/// Byte offset of `slot_base`'s block input ids
/// (dflash2_plan.zig:22 idsPassByteOffset).
pub fn ids_pass_byte_offset(slot_base: usize, block_rows: usize) -> usize {
    slot_base * block_rows * std::mem::size_of::<u32>()
}

/// Per-block attention descriptor (dflash2_plan.zig:27 BlkDesc).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlkDesc {
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub anchor: u32,
    pub first: u32,
    pub blocks: u32,
    pub hi: u32,
    pub from: u32,
    pub row_base: u32,
}

/// (dflash2_plan.zig:38).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrepBatchArgs {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub stride: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub ring: u32,
    pub n_blocks: u32,
    pub eps: f32,
    pub theta: f32,
}

/// (dflash2_plan.zig:52).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DvecBatchArgs {
    pub rows: u32,
    pub heads: u32,
    pub groups: u32,
    pub max_blocks: u32,
    pub window: u32,
    pub ring: u32,
    pub n_blocks: u32,
    pub scale: f32,
}

/// (dflash2_plan.zig:63).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MvecBatchArgs {
    pub rows: u32,
    pub heads: u32,
    pub max_blocks: u32,
    pub n_blocks: u32,
}

/// (dflash2_plan.zig:70).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopkShardArgs {
    pub n: u32,
    pub stride: u32,
    pub shards: u32,
    pub from_map: u32,
}

/// (dflash2_plan.zig:71).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopkMergeArgs {
    pub shards: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BlkDesc>() == 40);
    assert!(std::mem::offset_of!(BlkDesc, anchor) == 16);
    assert!(std::mem::offset_of!(BlkDesc, row_base) == 36);
    assert!(std::mem::size_of::<PrepBatchArgs>() == 44);
    assert!(std::mem::size_of::<DvecBatchArgs>() == 32);
    assert!(std::mem::size_of::<MvecBatchArgs>() == 16);
    assert!(std::mem::size_of::<TopkShardArgs>() == 16);
    assert!(std::mem::size_of::<TopkMergeArgs>() == 4);
    // a 12-lane multi-pass fits the held slots
    assert!(12 <= MAX_HELD_SLOTS);
};

/// One block descriptor matching serial attend's exact ring bounds
/// (dflash2_plan.zig:83 blkDesc).
#[allow(clippy::too_many_arguments)]
pub fn blk_desc(
    k_ptr: u64,
    v_ptr: u64,
    anchor: u64,
    lane_from: u64,
    block_rows: usize,
    window: u32,
    from_clamp: bool,
    row_base: usize,
) -> BlkDesc {
    let lo = (anchor + 1)
        .saturating_sub(u64::from(window))
        .max(lane_from);
    let hi = anchor + block_rows as u64;
    let first = lo / 128;
    let last = (hi - 1) / 128;
    let blocks = if last >= first { last - first + 1 } else { 1 };
    BlkDesc {
        k_ptr,
        v_ptr,
        anchor: anchor as u32,
        first: first as u32,
        blocks: blocks as u32,
        hi: hi as u32,
        from: if from_clamp { lane_from as u32 } else { 0 },
        row_base: row_base as u32,
    }
}

/// The shard count for the top-k kernel: one up to 2,048 columns, sixteen to
/// 32K, thirty-two above, capped by `max_chunks`
/// (dflash2_plan.zig:102 topkShards).
pub fn topk_shards(n: u32, max_chunks: u32) -> u32 {
    let want: u32 = if n <= 2048 {
        1
    } else if n <= 32768 {
        16
    } else {
        32
    };
    want.min(max_chunks.max(1))
}

/// Whether `[n, k]` satisfies the MLX affine-8 g64 tensor-unit and portable
/// alignment (dflash2_plan.zig:108 q8Eligible).
pub fn q8_eligible(n: usize, k: usize) -> bool {
    n > 0 && n % 32 == 0 && k > 0 && k % Q8_GROUP == 0
}

/// The schedule parameters for one MLX affine-8 g64 DFlash2 linear or head
/// projection (dflash2_plan.zig:113 Q8Plan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8Plan {
    pub n_pad: usize,
    pub k: usize,
    pub sk: usize,
    pub inline_sums: bool,
    pub rows: usize,
}

impl Q8Plan {
    pub fn threadgroup_bytes(self) -> usize {
        let part = self.sk.saturating_sub(1).max(1) * 16 * 32 * std::mem::size_of::<f32>();
        let xs = if self.inline_sums {
            self.sk * (self.k / Q8_GROUP).div_ceil(self.sk) * 16 * std::mem::size_of::<f32>()
        } else {
            0
        };
        part + xs
    }

    pub fn lane_check_bytes(self) -> usize {
        self.sk * 32 * Q8_GROUP
            + self.sk.saturating_sub(1).max(1) * 16 * 32 * std::mem::size_of::<f32>()
    }
}

/// The linear projection schedule: split-K matches the store and enables
/// inline sums within 32 KB threadgroup RAM (dflash2_plan.zig:132
/// q8LinearPlan).
pub fn q8_linear_plan(n: usize, k: usize) -> Q8Plan {
    let sk: usize = if k < 2048 {
        2
    } else if k <= 4096 {
        4
    } else {
        8
    };
    let kg = k / Q8_GROUP;
    let xs = sk * kg.div_ceil(sk) * 16 * std::mem::size_of::<f32>();
    let part = sk.saturating_sub(1).max(1) * 16 * 32 * std::mem::size_of::<f32>();
    Q8Plan {
        n_pad: n,
        k,
        sk,
        inline_sums: xs + part <= TG_MEM_LIMIT,
        rows: Q8_REG_ROWS,
    }
}

/// The head projection schedule: `sk = 1` with precomputed sums shared across
/// every vocabulary tile (dflash2_plan.zig:141 q8HeadPlan).
pub fn q8_head_plan(vocab: usize, k: usize, tensor_units: bool) -> Q8Plan {
    let align_n: usize = if tensor_units { 32 } else { 8 };
    Q8Plan {
        n_pad: vocab.next_multiple_of(align_n),
        k,
        sk: 1,
        inline_sums: false,
        rows: Q8_REG_ROWS,
    }
}

/// The quantized bit width from the default-off switches; 4-bit wins
/// (dflash2_plan.zig:147 selectBits).
pub fn select_bits(q4_on: bool, q8_on: bool) -> Option<u8> {
    if q4_on {
        return Some(4);
    }
    if q8_on {
        return Some(8);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's block-descriptor walk (dflash2_plan.zig:362): the ring
    /// bounds with and without `from_clamp`.
    #[test]
    fn the_block_descriptor_matches_the_ring_bounds() {
        let d0 = blk_desc(0x1000, 0x2000, 50, 0, 8, 1024, false, 0);
        assert_eq!((d0.first, d0.blocks, d0.hi, d0.from), (0, 1, 58, 0));
        let d1 = blk_desc(0x3000, 0x4000, 1500, 1200, 8, 1024, true, 16);
        assert_eq!((d1.first, d1.blocks, d1.hi), (9, 3, 1508));
        assert_eq!((d1.from, d1.row_base), (1200, 16));
        let d2 = blk_desc(0x5000, 0x6000, 2048, 0, 8, 1024, false, 8);
        assert_eq!((d2.first, d2.blocks, d2.hi), (8, 9, 2056));
    }

    /// Upstream's shard walk (dflash2_plan.zig:382).
    #[test]
    fn the_topk_shards_stay_within_the_scratch_chunks() {
        assert_eq!(topk_shards(1024, 1), 1);
        assert_eq!(topk_shards(2048, 98), 1);
        assert_eq!(topk_shards(32768, 98), 16);
        assert_eq!(topk_shards(200058, 98), 32);
        assert_eq!(topk_shards(32768, 4), 4);
    }

    /// Upstream's Q8 schedule walk (dflash2_plan.zig:439).
    #[test]
    fn the_q8_schedules_fit_threadgroup_memory() {
        for (n, k) in [
            (2304usize, 9216usize),
            (10240, 2304),
            (5120, 2304),
            (2304, 3072),
            (12288, 2304),
            (2304, 6144),
            (256, 2304),
        ] {
            assert!(q8_eligible(n, k));
            let p = q8_linear_plan(n, k);
            assert!(p.inline_sums);
            assert!(p.threadgroup_bytes() <= TG_MEM_LIMIT);
            assert!(p.lane_check_bytes() <= TG_MEM_LIMIT);
        }
        assert!(!q8_eligible(144, 2304));
        assert!(!q8_eligible(2304, 96));
        let h_short = q8_head_plan(32768, 2304, true);
        assert_eq!(h_short.n_pad, 32768);
        assert!(!h_short.inline_sums);
        assert_eq!(q8_head_plan(200058, 2304, true).n_pad, 200064);
        assert_eq!(q8_head_plan(200058, 2304, false).n_pad, 200064);
    }

    /// Upstream's sizing walk (dflash2_plan.zig:459): the logits width and
    /// the disjoint multi-pass slot offsets.
    #[test]
    fn the_shortlist_sizing_and_slot_offsets_stay_disjoint() {
        assert_eq!(logits_vocab(200064, 200058, None), 200064);
        assert_eq!(logits_vocab(200064, 200058, Some(32768)), 32768);
        assert_eq!(ids_pass_byte_offset(0, 8), 0);
        assert_eq!(ids_pass_byte_offset(8, 8), 256);
        assert_eq!(held_drafts_byte_offset(0), 4);
        assert_eq!(held_drafts_byte_offset(11), 11 * 64 + 4);
        // 12-lane multi-pass (8 + 4): pass 0 and pass 1 spans never overlap
        assert!(ids_pass_byte_offset(0, 8) + 8 * 8 * 4 <= ids_pass_byte_offset(8, 8));
        assert!(held_drafts_byte_offset(7) + 7 * 4 <= held_drafts_byte_offset(8));
    }

    /// Upstream's selector walk (dflash2_plan.zig:472).
    #[test]
    fn the_bit_selector_prefers_q4() {
        assert_eq!(select_bits(false, false), None);
        assert_eq!(select_bits(false, true), Some(8));
        assert_eq!(select_bits(true, false), Some(4));
        assert_eq!(select_bits(true, true), Some(4));
    }
}
