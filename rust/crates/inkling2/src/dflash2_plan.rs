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

fn bf16_value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn bf16_round(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

fn rint(x: f32) -> f32 {
    if (x - x.trunc()).abs() == 0.5 {
        return 2.0 * (x / 2.0).round();
    }
    x.round()
}

/// `mx.quantize(group_size=64, bits=4)` of a BF16 `[n, k]` matrix: eight codes
/// a word, low nibble first; BF16 scale/bias (dflash2_plan.zig:168
/// quantize4).
pub fn quantize4(
    src: &[u16],
    n: usize,
    k: usize,
    words: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
) {
    let groups = k / Q8_GROUP;
    for r in 0..n {
        for g in 0..groups {
            let base = r * k + g * Q8_GROUP;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for h in &src[base..][..Q8_GROUP] {
                let v = bf16_value(*h);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let mut scale = ((hi - lo) / 15.0).max(1e-7);
            let side = lo.abs() > hi.abs();
            if !side {
                scale = -scale;
            }
            let edge = if side { lo } else { hi };
            let q0 = rint(edge / scale);
            let mut bias: f32 = 0.0;
            if q0 != 0.0 {
                scale = edge / q0;
                bias = edge;
            }
            scales[r * groups + g] = bf16_round(scale);
            biases[r * groups + g] = bf16_round(bias);
            let row_words = r * (k / 8) + g * (Q8_GROUP / 8);
            for wi in 0..Q8_GROUP / 8 {
                let mut word: u32 = 0;
                for ni in 0..8 {
                    let v = bf16_value(src[base + wi * 8 + ni]);
                    let code = rint((v - bias) / scale).clamp(0.0, 15.0) as u32;
                    word |= code << (4 * ni);
                }
                words[row_words + wi] = word;
            }
        }
    }
}

/// One 32-row tile to 4-bit g64 tile order `[ng][32][8]` words and
/// interleaved `[ng][n_pad][2]` metadata (dflash2_plan.zig:205 packTile4).
#[allow(clippy::too_many_arguments)]
pub fn pack_tile4(
    src: &[u16],
    vocab: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: &mut [u16],
    tile_words: &mut [u32],
    tile_scales: &mut [u16],
    tile_biases: &mut [u16],
    out_tiled: &mut [u32],
    out_sb: &mut [u16],
) {
    let ng = k / Q8_GROUP;
    let wp = Q8_GROUP / 8;
    let row_words = k / 8;
    let n0 = tile * 32;
    let live = 32.min(vocab.saturating_sub(n0));
    let tile_in: &[u16] = if live == 32 {
        &src[n0 * k..][..32 * k]
    } else {
        tile_src[..live * k].copy_from_slice(&src[n0 * k..][..live * k]);
        tile_src[live * k..32 * k].fill(0);
        &tile_src[..32 * k]
    };
    quantize4(tile_in, 32, k, tile_words, tile_scales, tile_biases);
    for g in 0..ng {
        for col in 0..32 {
            out_tiled[(g * 32 + col) * wp..][..wp]
                .copy_from_slice(&tile_words[col * row_words + g * wp..][..wp]);
            let sb = (g * n_pad + n0 + col) * 2;
            out_sb[sb] = tile_scales[col * ng + g];
            out_sb[sb + 1] = tile_biases[col * ng + g];
        }
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the top-k kernel launch binds it next")
)]
fn df_before(a: f32, ia: u32, b: f32, ib: u32) -> bool {
    a > b || (a == b && ia < ib)
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the top-k kernel launch binds it next")
)]
fn sim_bitonic_merge32(v: &mut [f32; 32], id: &mut [u32; 32], desc: bool) {
    let mut j: usize = 16;
    while j > 0 {
        let pv = *v;
        let pi = *id;
        for lane in 0..32 {
            let p = lane ^ j;
            let lo = (lane & j) == 0;
            let want = if desc { lo } else { !lo };
            let take = if want {
                df_before(pv[p], pi[p], pv[lane], pi[lane])
            } else {
                df_before(pv[lane], pi[lane], pv[p], pi[p])
            };
            if take {
                v[lane] = pv[p];
                id[lane] = pi[p];
            }
        }
        j >>= 1;
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the top-k kernel launch binds it next")
)]
fn sim_bitonic_sort32(v: &mut [f32; 32], id: &mut [u32; 32], desc: bool) {
    let mut k: usize = 2;
    while k <= 32 {
        let mut j: usize = k >> 1;
        while j > 0 {
            let pv = *v;
            let pi = *id;
            for lane in 0..32 {
                let dir = if (lane & k) == 0 { desc } else { !desc };
                let p = lane ^ j;
                let lo = (lane & j) == 0;
                let want = if dir { lo } else { !lo };
                let take = if want {
                    df_before(pv[p], pi[p], pv[lane], pi[lane])
                } else {
                    df_before(pv[lane], pi[lane], pv[p], pi[p])
                };
                if take {
                    v[lane] = pv[p];
                    id[lane] = pi[p];
                }
            }
            j >>= 1;
        }
        k <<= 1;
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the top-k kernel launch binds it next")
)]
fn sim_merge_top32(sv: &mut [f32; 32], si: &mut [u32; 32], nv: [f32; 32], ni: [u32; 32]) {
    for lane in 0..32 {
        if df_before(nv[lane], ni[lane], sv[lane], si[lane]) {
            sv[lane] = nv[lane];
            si[lane] = ni[lane];
        }
    }
    sim_bitonic_merge32(sv, si, true);
}

/// The sharded bitonic top-32 the kernel runs (dflash2_plan.zig:289
/// simFastTopk).
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the top-k kernel launch binds it next")
)]
fn sim_fast_topk(
    logits: &[f32],
    map: Option<&[u32]>,
    shards: u32,
    out_v: &mut [f32; 32],
    out_i: &mut [u32; 32],
) {
    let n = logits.len() as u32;
    let chunk = (n.div_ceil(shards) + 31) & !31u32;
    let mut sh_v = [[0f32; 32]; 32];
    let mut sh_i = [[0u32; 32]; 32];
    for shard in 0..shards as usize {
        let lo = shard as u32 * chunk;
        let hi = n.min(lo + chunk);
        let mut sg_v = [[f32::NEG_INFINITY; 32]; 8];
        let mut sg_i = [[0xffff_ffffu32; 32]; 8];
        for sg in 0..8 {
            let first_base = lo + sg as u32 * 32;
            if first_base < hi {
                for lane in 0..32 {
                    let col = first_base + lane as u32;
                    if col < hi && !logits[col as usize].is_nan() {
                        sg_v[sg][lane] = logits[col as usize];
                        sg_i[sg][lane] = col;
                    }
                }
                sim_bitonic_sort32(&mut sg_v[sg], &mut sg_i[sg], true);
            }
            let mut base = first_base + 256;
            while base < hi {
                let mut nv = [f32::NEG_INFINITY; 32];
                let mut ni = [0xffff_ffffu32; 32];
                let mut any = false;
                for lane in 0..32 {
                    let col = base + lane as u32;
                    if col < hi && !logits[col as usize].is_nan() {
                        nv[lane] = logits[col as usize];
                        ni[lane] = col;
                    }
                    if df_before(nv[lane], ni[lane], sg_v[sg][31], sg_i[sg][31]) {
                        any = true;
                    }
                }
                if !any {
                    base += 256;
                    continue;
                }
                sim_bitonic_sort32(&mut nv, &mut ni, false);
                sim_merge_top32(&mut sg_v[sg], &mut sg_i[sg], nv, ni);
                base += 256;
            }
        }
        for step in [4usize, 2, 1] {
            for sg in 0..step {
                let mut rev_v = [0f32; 32];
                let mut rev_i = [0u32; 32];
                for l in 0..32 {
                    rev_v[l] = sg_v[sg + step][31 - l];
                    rev_i[l] = sg_i[sg + step][31 - l];
                }
                sim_merge_top32(&mut sg_v[sg], &mut sg_i[sg], rev_v, rev_i);
            }
        }
        sh_v[shard] = sg_v[0];
        for l in 0..32 {
            let raw = sg_i[0][l];
            sh_i[shard][l] = match map {
                Some(m) => {
                    if raw != 0xffff_ffff {
                        m[raw as usize]
                    } else {
                        0xffff_ffff
                    }
                }
                None => raw,
            };
        }
    }
    let mut sv = sh_v[0];
    let mut si = sh_i[0];
    for sh in 1..shards as usize {
        let mut rev_v = [0f32; 32];
        let mut rev_i = [0u32; 32];
        for l in 0..32 {
            rev_v[l] = sh_v[sh][31 - l];
            rev_i[l] = sh_i[sh][31 - l];
        }
        if !df_before(rev_v[31], rev_i[31], sv[31], si[31]) {
            continue;
        }
        sim_merge_top32(&mut sv, &mut si, rev_v, rev_i);
    }
    *out_v = sv;
    *out_i = si;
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

    /// The port's SplitMix64 generator (Zig's DefaultPrng stream is not
    /// reproduced; these walks are properties, not frozen vectors).
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng {
            Rng(seed)
        }
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn less_than(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
        fn norm(&mut self) -> f32 {
            self.unit() * 2.0 - 1.0
        }
    }

    /// Upstream's bitonic walk (dflash2_plan.zig:390): the sharded top-32 is
    /// the exact sort across sizes, ties, maps and NaNs.
    #[test]
    fn the_sharded_topk_matches_the_exact_sort() {
        #[derive(Clone, Copy)]
        struct Pair {
            v: f32,
            id: u32,
        }
        let mut rng = Rng::new(0xdf2_229);
        for n in [17usize, 32, 97, 2048, 4113, 32768] {
            let mut logits = vec![0f32; n];
            let mut map = vec![0u32; n];
            for mode in 0..4 {
                for i in 0..n {
                    map[i] = (i * 5 + 3) as u32;
                    logits[i] = match mode {
                        0 => (rng.less_than(129) as f32 - 64.0) * 0.25,
                        1 => i as f32,
                        2 => (n - i) as f32,
                        _ => {
                            if i % 97 == 0 {
                                f32::NAN
                            } else if i % 31 == 0 {
                                f32::NEG_INFINITY
                            } else {
                                (i % 7) as f32 - 3.0
                            }
                        }
                    };
                }
                let use_map = if mode % 2 == 1 {
                    Some(map.as_slice())
                } else {
                    None
                };
                let mut reference: Vec<Pair> = (0..n)
                    .map(|i| {
                        let nan = logits[i].is_nan();
                        Pair {
                            v: if nan { f32::NEG_INFINITY } else { logits[i] },
                            id: if nan {
                                0xffff_ffff
                            } else if let Some(m) = use_map {
                                m[i]
                            } else {
                                i as u32
                            },
                        }
                    })
                    .collect();
                reference.sort_by(|a, b| {
                    if df_before(a.v, a.id, b.v, b.id) {
                        std::cmp::Ordering::Less
                    } else if df_before(b.v, b.id, a.v, a.id) {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });
                let shards = topk_shards(n as u32, n.div_ceil(2048) as u32);
                let mut got_v = [0f32; 32];
                let mut got_i = [0u32; 32];
                sim_fast_topk(&logits, use_map, shards, &mut got_v, &mut got_i);
                for j in 0..32 {
                    let want_v = if j < n {
                        reference[j].v
                    } else {
                        f32::NEG_INFINITY
                    };
                    let want_i = if j < n { reference[j].id } else { 0xffff_ffff };
                    assert_eq!(got_v[j], want_v, "n {n} mode {mode} j {j}");
                    assert_eq!(got_i[j], want_i, "n {n} mode {mode} j {j}");
                }
            }
        }
    }

    /// Upstream's quantizer walk (dflash2_plan.zig:479): exact for zero and
    /// constant groups, within a step for mixed and one-signed ones.
    #[test]
    fn the_quantizer_reconstructs_within_a_step() {
        let (n, k) = (4usize, 64usize);
        let mut rng = Rng::new(0xdf24_0004);
        let mut src = vec![0u16; n * k];
        for j in 0..k {
            src[j] = if j == 0 {
                0
            } else {
                bf16_round(rng.norm() * 0.08)
            };
            src[k + j] = 0;
            src[2 * k + j] = bf16_round(0.025);
            src[3 * k + j] = bf16_round(0.01 + j as f32 * 0.001);
        }
        let mut words = vec![0u32; n * (k / 8)];
        let mut scales = vec![0u16; n];
        let mut biases = vec![0u16; n];
        quantize4(&src, n, k, &mut words, &mut scales, &mut biases);
        for r in 0..n {
            let s = bf16_value(scales[r]);
            let b = bf16_value(biases[r]);
            for j in 0..k {
                let code = (words[r * 8 + j / 8] >> (4 * (j % 8))) & 0xf;
                let dq = s * code as f32 + b;
                let orig = bf16_value(src[r * k + j]);
                if r == 1 || r == 2 {
                    assert_eq!(orig, dq, "r {r} j {j}");
                } else {
                    assert!(
                        (dq - orig).abs() <= s.abs() * 0.8 + 1e-3,
                        "r {r} j {j}: {dq} vs {orig}"
                    );
                }
            }
        }
        let z_code = words[0] & 0xf;
        assert!((bf16_value(scales[0]) * z_code as f32 + bf16_value(biases[0])).abs() <= 1e-3);
    }

    /// Upstream's packer walk (dflash2_plan.zig:513): tiles pack with tail
    /// padding and reconstruct the matmul reference.
    #[test]
    fn the_packed_tiles_match_the_matmul_reference() {
        let vocab = 58usize;
        let n_pad = q8_head_plan(vocab, 128, true).n_pad;
        let k = 128usize;
        let ng = k / Q8_GROUP;
        assert_eq!(n_pad, 64);
        let mut rng = Rng::new(0xdf24_9ac0);
        let mut src = vec![0u16; vocab * k];
        for v in &mut src {
            *v = bf16_round(rng.norm() * 0.1);
        }
        let mut x = vec![0u16; k];
        for v in &mut x {
            *v = bf16_round(rng.norm() * 0.5);
        }
        let mut out_w = vec![0u32; (n_pad / 32) * ng * 256];
        let mut out_sb = vec![0u16; n_pad * ng * 2];
        let mut ts = vec![0u16; 32 * k];
        let mut tw = vec![0u32; 32 * (k / 8)];
        let mut tsc = vec![0u16; 32 * ng];
        let mut tb = vec![0u16; 32 * ng];
        for tile in 0..n_pad / 32 {
            pack_tile4(
                &src,
                vocab,
                n_pad,
                k,
                tile,
                &mut ts,
                &mut tw,
                &mut tsc,
                &mut tb,
                &mut out_w[tile * ng * 256..][..ng * 256],
                &mut out_sb,
            );
        }
        let mut max_err: f32 = 0.0;
        for row in 0..n_pad {
            let tile = row / 32;
            let col = row % 32;
            let mut q_acc = 0f32;
            let mut ref_acc = 0f32;
            for g in 0..ng {
                let s = bf16_value(out_sb[(g * n_pad + row) * 2]);
                let b = bf16_value(out_sb[(g * n_pad + row) * 2 + 1]);
                let base = (tile * ng + g) * 256 + col * 8;
                for j in 0..Q8_GROUP {
                    let code = (out_w[base + j / 8] >> (4 * (j % 8))) & 0xf;
                    let wq = s * code as f32 + b;
                    let xv = bf16_value(x[g * Q8_GROUP + j]);
                    q_acc += xv * wq;
                    if row < vocab {
                        ref_acc += xv * bf16_value(src[row * k + g * Q8_GROUP + j]);
                    }
                }
            }
            if row >= vocab {
                assert_eq!(q_acc, 0.0);
            } else {
                max_err = max_err.max((q_acc - ref_acc).abs());
            }
        }
        assert!(max_err < 0.25, "max error {max_err}");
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
