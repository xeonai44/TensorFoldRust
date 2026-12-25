//! GPTQ int4 routed experts and lm_head from AutoGPTQ v1 qweight int32
//! [K/8, N], fp16 scales and qzeros all 7.
//!
//! Port of `zig/src/cuda/int4.zig` (412 lines): the checkpoint format, the
//! host packers, the binary64 reference, the kernel names and the prompt
//! tile arithmetic. The kernel loader and launches stay with the recorded
//! device walks.

use crate::grouped;
use tensorfold_core::exl3_format::f64_of_f16_bits;
use tensorfold_core::tfq4_format::half_to_f32;

/// The group AutoGPTQ stores and this kernel reads.
///
/// Upstream: `int4.zig:10  pub const checkpoint_group`.
pub const CHECKPOINT_GROUP: usize = 128;
/// Pairs an item of a decode plan holds.
///
/// Upstream: `int4.zig:12  pub const plan_tile`.
pub const PLAN_TILE: usize = 16;
/// Pairs an item of a prompt plan holds, for the paired and the prompt
/// kernels alike.
///
/// Upstream: `int4.zig:14  pub const prompt_tile`.
pub const PROMPT_TILE: usize = 64;

/// One layer's routed experts: up = [E][gate, up] and down = [E] packed
/// matrices with their scales.
///
/// Upstream: `int4.zig:17  pub const Experts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Experts {
    pub up: u64,
    pub up_s: u64,
    pub down: u64,
    pub down_s: u64,
    /// the intermediate width (gate/up outputs, down inputs)
    pub width: u32,
    pub dims: u32,
}

/// One packed matrix [n outputs, k inputs] (the head).
///
/// Upstream: `int4.zig:26  pub const Mat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mat {
    pub w: u64,
    pub s: u64,
    pub n: u32,
    pub k: u32,
}

/// Why a GPTQ slice or buffer does not fit the dialect.
///
/// Upstream: `int4.zig:30`'s `error{BadSlice, BadLength}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSlice,
    BadLength,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSlice => "the slice is outside the GPTQ int4 dialect",
            Error::BadLength => "the tensor length does not match the GPTQ int4 source",
        })
    }
}

impl std::error::Error for Error {}

/// Words a packed [n, k] matrix holds (8 codes a word).
///
/// Upstream: `int4.zig:31  pub fn wordsOf`.
pub fn words_of(n: usize, k: usize) -> usize {
    n * k / 8
}

/// fp16 scales a packed [n, k] matrix holds: one a group of 128 inputs and
/// output column.
///
/// Upstream: `int4.zig:36  pub fn scalesOf`.
pub fn scales_of(n: usize, k: usize) -> usize {
    n * (k / CHECKPOINT_GROUP)
}

/// A GPTQ word's eight codes (input j at nibble j) reordered for the kernel:
/// nibble i = 2i and i + 4 = 2i + 1.
///
/// Upstream: `int4.zig:41  pub fn shuffle`.
pub fn shuffle(w: u32) -> u32 {
    let mut out: u32 = 0;
    for i in 0..4usize {
        let shift = 8 * i;
        out |= ((w >> shift) & 0xF) << (4 * i);
        out |= ((w >> (shift + 4)) & 0xF) << (4 * (i + 4));
    }
    out
}

/// One checkpoint matrix: qweight int32 [k_full / 8, n_full] and scales fp16
/// [k_full / 128, n_full], little-endian.
///
/// Upstream: `int4.zig:52  pub const Source`.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub qweight: &'a [u8],
    pub scales: &'a [u8],
    pub n_full: usize,
    pub k_full: usize,
}

/// Columns [n0, n0 + n) and inputs [k0, k0 + k) of a Source, in groups of
/// `gs` inputs.
///
/// Upstream: `int4.zig:55  pub const Slice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    pub n0: usize,
    pub n: usize,
    pub k0: usize,
    pub k: usize,
    pub gs: usize,
}

/// A slice the kernel takes: groups of 128 inside the source's groups of
/// 128, whole n8 tiles, in bounds.
///
/// Upstream: `int4.zig:59  pub fn checkSlice`.
pub fn check_slice(src: Source<'_>, sl: Slice) -> Result<(), Error> {
    if sl.gs != CHECKPOINT_GROUP {
        return Err(Error::BadSlice);
    }
    if sl.n == 0
        || sl.k == 0
        || sl.n % 8 != 0
        || sl.k % sl.gs != 0
        || sl.k0 % sl.gs != 0
    {
        return Err(Error::BadSlice);
    }
    if sl.n0 + sl.n > src.n_full
        || sl.k0 + sl.k > src.k_full
        || src.k_full % CHECKPOINT_GROUP != 0
    {
        return Err(Error::BadSlice);
    }
    if src.qweight.len() != src.k_full / 8 * src.n_full * 4
        || src.scales.len() != src.k_full / CHECKPOINT_GROUP * src.n_full * 2
    {
        return Err(Error::BadLength);
    }
    Ok(())
}

fn le_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn le_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().expect("2 bytes"))
}

/// Columns [n0, n0 + n) and inputs [k0, k0 + k) of `src` in the kernel's word
/// order: [n/8][k/gs][32][gs/32].
///
/// Upstream: `int4.zig:67  pub fn packWords`.
pub fn pack_words(src: Source<'_>, sl: Slice, out: &mut [u32]) -> Result<(), Error> {
    check_slice(src, sl)?;
    if out.len() != words_of(sl.n, sl.k) {
        return Err(Error::BadLength);
    }
    let kg = sl.k / sl.gs;
    let per = sl.gs / 32;
    let mut at: usize = 0;
    for nt in 0..sl.n / 8 {
        for g in 0..kg {
            for lane in 0..32 {
                let col = sl.n0 + nt * 8 + lane / 4;
                let t = lane % 4;
                for b in 0..per {
                    let kp = (sl.k0 + g * sl.gs + b * 32) / 8 + t;
                    out[at] = shuffle(le_u32(src.qweight, (kp * src.n_full + col) * 4));
                    at += 1;
                }
            }
        }
    }
    Ok(())
}

/// The scales of the same slice: fp16 bits [n/8][k/gs][8].
///
/// Upstream: `int4.zig:86  pub fn packScales`.
pub fn pack_scales(src: Source<'_>, sl: Slice, out: &mut [u16]) -> Result<(), Error> {
    check_slice(src, sl)?;
    let kg = sl.k / sl.gs;
    if out.len() != scales_of(sl.n, sl.k) {
        return Err(Error::BadLength);
    }
    let mut at: usize = 0;
    for nt in 0..sl.n / 8 {
        for g in 0..kg {
            for c in 0..8 {
                let col = sl.n0 + nt * 8 + c;
                let row = (sl.k0 + g * sl.gs) / CHECKPOINT_GROUP;
                out[at] = le_u16(src.scales, (row * src.n_full + col) * 2);
                at += 1;
            }
        }
    }
    Ok(())
}

/// AutoGPTQ v1 symmetric zero points: every nibble of qzeros
/// [k_full / 128, n_full / 8] is 7 (8 minus one).
///
/// Upstream: `int4.zig:104  pub fn zerosAreSymmetric`.
pub fn zeros_are_symmetric(qzeros: &[u8]) -> bool {
    let mut i: usize = 0;
    while i + 8 <= qzeros.len() {
        if u64::from_le_bytes(qzeros[i..i + 8].try_into().expect("8 bytes"))
            != 0x7777_7777_7777_7777
        {
            return false;
        }
        i += 8;
    }
    while i < qzeros.len() {
        if qzeros[i] != 0x77 {
            return false;
        }
        i += 1;
    }
    true
}

/// Code q of input k, column n of `src` (0..15; the weight is (q - 8) * scale).
///
/// Upstream: `int4.zig:112  pub fn code`.
pub fn code(src: Source<'_>, n: usize, k: usize) -> u8 {
    let w = le_u32(src.qweight, ((k / 8) * src.n_full + n) * 4);
    ((w >> (4 * (k % 8))) & 0xF) as u8
}

/// The fp16 scale of input k's group, column n, widened to f32.
///
/// Upstream: `int4.zig:118  pub fn scale`.
pub fn scale(src: Source<'_>, n: usize, k: usize) -> f32 {
    let bits = le_u16(
        src.scales,
        ((k / CHECKPOINT_GROUP) * src.n_full + n) * 2,
    );
    half_to_f32(bits)
}

/// The dequantized weight of input k, column n: (q - 8) * scale, exact in fp32.
///
/// Upstream: `int4.zig:125  pub fn weight`.
pub fn weight(src: Source<'_>, n: usize, k: usize) -> f32 {
    (i32::from(code(src, n, k)) - 8) as f32 * scale(src, n, k)
}

/// The same weight in binary64, the reference the device test compares
/// against: both factors are exact.
///
/// Upstream: `int4.zig:131  pub fn weight64`.
pub fn weight64(src: Source<'_>, n: usize, k: usize) -> f64 {
    let bits = le_u16(
        src.scales,
        ((k / CHECKPOINT_GROUP) * src.n_full + n) * 2,
    );
    let s = f64_of_f16_bits(bits);
    f64::from(i32::from(code(src, n, k)) - 8) * s
}

// ---- the kernels ---------------------------------------------------------

/// Upstream: `int4.zig:138  pub const warps`.
pub const WARPS: usize = 4;
/// Row tiles of 16 a pass: 1 (decode), 2 (prompt items of up to 64 pairs).
///
/// Upstream: `int4.zig:142  pub const nts` / `mts`.
pub const NTS: [usize; 3] = [1, 2, 4];
pub const MTS: [usize; 2] = [1, 2];

// One per kernel shape: the compiler's Itanium mangling of fn_int4.cu's two
// templates, as int4_test.zig lists them.
const SYMBOL_KERNELS: [[[&str; MTS.len()]; NTS.len()]; 3] = [
    [
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
    ],
    [
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi1ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
    ],
    [
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi2ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
        [
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi2ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
        ],
    ],
];

/// Every kept int4_kernel instantiation: [kind][n8 tiles a warp][row tiles a
/// pass], groups of 128 inputs.
///
/// Upstream: `int4.zig:160  pub const symbols`.
pub const SYMBOLS: [[[&str; MTS.len()]; NTS.len()]; 3] = SYMBOL_KERNELS;

/// The routed down of a prompt call: a block an (item of up to 64 pairs, 128
/// columns), 8 warps, by output type.
///
/// Upstream: `int4.zig:181  pub const prompt_symbols`.
pub const PROMPT_SYMBOLS: [&str; 2] = [
    "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi1ELi0ELi2ELi4ELi2ELi4ELi2EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi",
    "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi1ELi3ELi2ELi4ELi2ELi4ELi2EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi",
];

/// The routed gate/up of a prompt call: {row warps, column warps, row tiles a
/// warp, n8 tiles a warp, stages}.
///
/// Upstream: `int4.zig:184  pub const PromptGu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptGu {
    pub wr: usize,
    pub wc: usize,
    pub rt: usize,
    pub wn: usize,
    pub stages: usize,
}

/// Upstream: `int4.zig:185  pub const prompt_gu`.
pub const PROMPT_GU: PromptGu = PromptGu {
    wr: 2,
    wc: 4,
    rt: 2,
    wn: 4,
    stages: 3,
};

/// Upstream: `int4.zig:187  pub const prompt_gu_symbol`.
pub const PROMPT_GU_SYMBOL: &str = "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi2ELi2ELi2ELi4ELi2ELi4ELi3EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi";

/// int4_prompt_kernel's dynamic shared memory: stages x (rows of a group,
/// each matrix's words and scales).
///
/// Upstream: `int4.zig:190  pub fn promptSmemOf`.
pub fn prompt_smem_of(mats: usize, br: usize, bt: usize, stages: usize) -> u32 {
    let gs = CHECKPOINT_GROUP;
    (stages * (br * gs * 2 + mats * bt * 32 * (gs / 32) * 4 + mats * bt * 16)) as u32
}

/// The routed down's shared memory: `PROMPT_TILE` rows, 16 n8 tiles, one
/// matrix.
///
/// Upstream: `int4.zig:196  pub fn promptSmem`.
pub fn prompt_smem(stages: usize) -> u32 {
    prompt_smem_of(1, PROMPT_TILE, 16, stages)
}

/// Upstream: `int4.zig:200  pub fn promptGuRows`.
pub fn prompt_gu_rows(p: PromptGu) -> usize {
    p.wr * p.rt * 16
}

/// Upstream: `int4.zig:203  pub fn promptGuTiles`.
pub fn prompt_gu_tiles(p: PromptGu) -> usize {
    p.wc * p.wn
}

/// Upstream: `int4.zig:206  pub fn promptGuSmem`.
pub fn prompt_gu_smem(p: PromptGu) -> u32 {
    prompt_smem_of(2, prompt_gu_rows(p), prompt_gu_tiles(p), p.stages)
}

/// sm_121's (GB10's) opt-in shared memory a block.
///
/// Upstream: `int4.zig:211  pub const sm121_smem_optin`.
pub const SM121_SMEM_OPTIN: u32 = 101376;

const _: () = assert!(PROMPT_GU_SMEM <= SM121_SMEM_OPTIN);

// prompt_gu_smem is pure; keep the compile-time assertion in a const context
// without duplicating the formula.
const PROMPT_GU_SMEM: u32 = {
    let p = PROMPT_GU;
    let gs = CHECKPOINT_GROUP;
    let br = p.wr * p.rt * 16;
    let bt = p.wc * p.wn;
    (p.stages * (br * gs * 2 + 2 * bt * 32 * (gs / 32) * 4 + 2 * bt * 16)) as u32
};

/// Whether a block of prompt_gu fits a GPU: its dynamic plus `static` shared
/// memory within the opt-in limit.
///
/// Upstream: `int4.zig:215  pub fn promptGuFits`.
pub fn prompt_gu_fits(static_shared: usize, optin: usize) -> bool {
    prompt_gu_smem(PROMPT_GU) as usize + static_shared <= optin
}

/// Whether gateUpPrompt takes a call on `ex`: whole column blocks, K groups
/// of 128, aligned rows, words and stores.
///
/// Upstream: `int4.zig:219  pub fn gateUpPromptFits`.
pub fn gate_up_prompt_fits(
    ex: Experts,
    x: u64,
    x_stride: usize,
    out: u64,
) -> bool {
    let cols = 8 * prompt_gu_tiles(PROMPT_GU);
    ex.width as usize % cols == 0
        && ex.dims as usize % CHECKPOINT_GROUP == 0
        && x_stride % 8 == 0
        && x % 16 == 0
        && ex.up % 16 == 0
        && ex.up_s % 16 == 0
        && out % 8 == 0
}

/// The active context's device and the two limits `Kernels.load` sizes from.
///
/// Upstream: `int4.zig:225  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub device: i32,
    /// multiprocessor count: resident blocks are an occupancy times this
    pub sms: usize,
    /// max_shared_memory_per_block_optin: the prompt gate/up is admitted
    /// only when its block fits this
    pub optin: usize,
}

/// Resident blocks of a kernel on a device: its occupancy an SM (at least
/// one), times the device's SM count.
///
/// Upstream: `int4.zig:243  pub fn residentBlocks`.
pub fn resident_blocks(occupancy: u32, sms: usize) -> usize {
    occupancy.max(1) as usize * sms
}

/// A grouped-plan item count for `rows * slots` pairs, matching
/// `grouped::max_items`.
///
/// Upstream: `int4.zig:253`'s `grouped.maxItems` calls.
pub fn plan_items(rows: usize, slots: usize, plan_experts: usize, tile: usize) -> usize {
    grouped::max_items(rows * slots, plan_experts, tile)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The INT4-AutoRound checkpoint this kernel is for: hidden 2,560, experts
    /// of width 640, a head of 248,320 rows. Upstream: `int4_test.zig:9`.
    const CHECKPOINT_DIMS: usize = 2560;
    const CHECKPOINT_WIDTH: usize = 640;
    const CHECKPOINT_VOCAB: usize = 248320;

    struct Synth {
        qw: Vec<u8>,
        sc: Vec<u8>,
    }

    impl Synth {
        /// A synthetic matrix: `n` columns of `k` inputs, every code and scale
        /// drawn from `seed`. Upstream: `int4_test.zig:17  Synth.init`.
        fn new(n: usize, k: usize, seed: u64) -> Synth {
            let mut qw = vec![0u8; k / 8 * n * 4];
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            };
            for b in &mut qw {
                *b = next();
            }
            let mut sc = vec![0u8; k / 128 * n * 2];
            for i in 0..sc.len() / 2 {
                let bits = ((i as u64 * 977 + seed) % 4096) as u16;
                sc[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            }
            Synth { qw, sc }
        }

        fn source(&self, n: usize, k: usize) -> Source<'_> {
            Source {
                qweight: &self.qw,
                scales: &self.sc,
                n_full: n,
                k_full: k,
            }
        }
    }

    /// Mirrors int4_test.zig:38: shuffle puts input 2i at nibble i and
    /// 2i + 1 at nibble i + 4.
    #[test]
    fn int4_shuffle_puts_input_2i_at_nibble_i_and_2i_plus_1_at_nibble_i_plus_4() {
        let mut w: u32 = 0;
        for j in 0..8usize {
            w |= ((j + 1) as u32) << (4 * j);
        }
        let s = shuffle(w);
        for i in 0..4usize {
            assert_eq!((s >> (4 * i)) & 0xF, (2 * i + 1) as u32);
            assert_eq!((s >> (4 * (i + 4))) & 0xF, (2 * i + 2) as u32);
        }
    }

    /// Mirrors int4_test.zig:47: shuffle carries every code to its pair and
    /// reverses exactly.
    #[test]
    fn int4_shuffle_carries_every_code_to_its_pair_and_reverses_exactly() {
        let mut state: u64 = 11;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let w = (state >> 16) as u32;
            let s = shuffle(w);
            for i in 0..4usize {
                assert_eq!((w >> (8 * i)) & 0xF, (s >> (4 * i)) & 0xF);
                assert_eq!(
                    (w >> (8 * i + 4)) & 0xF,
                    (s >> (4 * (i + 4))) & 0xF
                );
            }
        }
    }

    /// Mirrors int4_test.zig:57: packWords keeps each lane's word at its
    /// column and inputs.
    #[test]
    fn int4_pack_words_keeps_each_lanes_word_at_its_column_and_inputs() {
        let s = Synth::new(16, 512, 7);
        let src = s.source(16, 512);
        let sl = Slice {
            n0: 8,
            n: 8,
            k0: 128,
            k: 256,
            gs: 128,
        };
        let mut out = vec![0u32; words_of(sl.n, sl.k)];
        pack_words(src, sl, &mut out).expect("pack");
        for g in 0..sl.k / sl.gs {
            for lane in 0..32usize {
                for b in 0..sl.gs / 32 {
                    let word = out[(g * 32 + lane) * (sl.gs / 32) + b];
                    for j in 0..8usize {
                        let nib = if j % 2 == 0 { j / 2 } else { j / 2 + 4 };
                        let got = ((word >> (4 * nib)) & 0xF) as u8;
                        let kin = sl.k0 + g * sl.gs + b * 32 + 8 * (lane % 4) + j;
                        assert_eq!(code(src, sl.n0 + lane / 4, kin), got);
                    }
                }
            }
        }
    }

    /// Mirrors int4_test.zig:76: a whole matrix packs once, and packScales
    /// carries each column's own group.
    #[test]
    fn int4_a_whole_matrix_packs_once_and_pack_scales_carries_each_columns_own_group() {
        let s = Synth::new(CHECKPOINT_WIDTH, CHECKPOINT_DIMS, 3);
        let src = s.source(CHECKPOINT_WIDTH, CHECKPOINT_DIMS);
        let sl = Slice {
            n0: 0,
            n: CHECKPOINT_WIDTH,
            k0: 0,
            k: CHECKPOINT_DIMS,
            gs: CHECKPOINT_GROUP,
        };
        let mut w = vec![0u32; words_of(sl.n, sl.k)];
        pack_words(src, sl, &mut w).expect("pack words");
        let mut sc = vec![0u16; scales_of(sl.n, sl.k)];
        pack_scales(src, sl, &mut sc).expect("pack scales");
        assert_eq!(w.len(), 204800);
        assert_eq!(sc.len(), 12800);
        let kg = sl.k / sl.gs;
        for col in [0usize, 1, 639] {
            for k in [0usize, 127, 128, 2559] {
                let want = ((((k / 128) * src.n_full + col) * 977 + 3) % 4096) as u16;
                assert_eq!(sc[(col / 8 * kg + k / 128) * 8 + col % 8], want);
            }
        }
        // one word of the last column and group, read back through code()
        let col = 637;
        let kin = 2559;
        let lane = 4 * (col % 8) + (kin % 32) / 8;
        let word = w[(col / 8 * kg + kin / 128) * 32 * 4 + lane * 4
            + (kin % CHECKPOINT_GROUP) / 32];
        let j = kin % 8;
        let nib = if j % 2 == 0 { j / 2 } else { j / 2 + 4 };
        assert_eq!(code(src, col, kin), ((word >> (4 * nib)) & 0xF) as u8);
    }

    /// Mirrors int4_test.zig:101: packScales copies the group's own fp16 bits,
    /// and both packers refuse a short buffer.
    #[test]
    fn int4_pack_scales_copies_the_groups_own_fp16_bits_and_both_packers_refuse_a_short_buffer() {
        let s = Synth::new(16, 512, 5);
        let src = s.source(16, 512);
        let sl = Slice {
            n0: 8,
            n: 8,
            k0: 256,
            k: 128,
            gs: 128,
        };
        let mut sc = [0u16; 8];
        pack_scales(src, sl, &mut sc).expect("scales");
        for (c, got) in sc.iter().enumerate() {
            let want = ((((sl.k0 / 128) * src.n_full + sl.n0 + c) * 977 + 5) % 4096) as u16;
            assert_eq!(*got, want);
        }
        let mut short = [0u16; 7];
        assert_eq!(pack_scales(src, sl, &mut short), Err(Error::BadLength));
        let mut words = [0u32; 5];
        assert_eq!(pack_words(src, sl, &mut words), Err(Error::BadLength));
    }

    /// Mirrors int4_test.zig:120: a slice outside the dialect is refused by
    /// name.
    #[test]
    fn int4_a_slice_outside_the_dialect_is_refused_by_name() {
        let s = Synth::new(16, 512, 9);
        let src = s.source(16, 512);
        let ok = Slice {
            n0: 0,
            n: 8,
            k0: 0,
            k: 128,
            gs: 128,
        };
        let mut out = vec![0u32; words_of(ok.n, ok.k)];
        pack_words(src, ok, &mut out).expect("ok");
        let bad = [
            Slice { n0: 0, n: 8, k0: 0, k: 128, gs: 64 },
            Slice { n0: 0, n: 7, k0: 0, k: 128, gs: 128 },
            Slice { n0: 0, n: 8, k0: 0, k: 96, gs: 128 },
            Slice { n0: 0, n: 8, k0: 64, k: 128, gs: 128 },
            Slice { n0: 8, n: 16, k0: 0, k: 128, gs: 128 },
            Slice { n0: 0, n: 8, k0: 384, k: 256, gs: 128 },
            Slice { n0: 0, n: 0, k0: 0, k: 128, gs: 128 },
        ];
        for sl in bad {
            assert_eq!(check_slice(src, sl), Err(Error::BadSlice), "{sl:?}");
        }
        let mut odd = src;
        odd.k_full = 384;
        assert_eq!(check_slice(odd, ok), Err(Error::BadLength));
        let mut qw = src;
        qw.qweight = &s.qw[..s.qw.len() - 1];
        assert_eq!(check_slice(qw, ok), Err(Error::BadLength));
        let mut sc = src;
        sc.scales = &s.sc[..s.sc.len() - 1];
        assert_eq!(check_slice(sc, ok), Err(Error::BadLength));
    }

    /// Mirrors int4_test.zig:152: stored codes, scales and the binary64
    /// reference are exact.
    #[test]
    fn int4_stored_codes_scales_and_the_binary64_reference_are_exact() {
        let n = 8;
        let k = 256;
        let mut qw = vec![0u8; k / 8 * n * 4];
        let mut sc = vec![0u8; k / 128 * n * 2];
        let mut w: u32 = 0;
        for j in 0..8usize {
            w |= (j as u32) << (4 * j);
        }
        qw[0..4].copy_from_slice(&w.to_le_bytes());
        qw[4..8].copy_from_slice(&((w & !0xFu32) | 8).to_le_bytes());
        qw[12..16].copy_from_slice(&9u32.to_le_bytes());
        // group 0: 1, 0.5, 0.1's fp16 bits, fp16's least subnormal, -2, +inf, 1024, 2^-14
        let s0: [u16; 8] = [
            0x3C00, 0x3800, 0x2E66, 0x0001, 0xC000, 0x7C00, 0x6400, 0x0400,
        ];
        // group 1: the same scales a column over
        for c in 0..n {
            sc[c * 2..][..2].copy_from_slice(&s0[c].to_le_bytes());
            sc[(n + c) * 2..][..2].copy_from_slice(&s0[n - 1 - c].to_le_bytes());
        }
        let src = Source {
            qweight: &qw,
            scales: &sc,
            n_full: n,
            k_full: k,
        };
        // codes 0..7 at column 0 under a scale of 1: the weight is the code minus 8, exactly
        for j in 0..8usize {
            assert_eq!(code(src, 0, j), j as u8);
            assert_eq!(scale(src, 0, j), 1.0);
            assert_eq!(weight(src, 0, j), (j as i32 - 8) as f32);
            assert_eq!(weight64(src, 0, j), f64::from(j as i32 - 8));
        }
        // the zero point itself: code 8 at column 1, and code 9 at column 3, are 0 and 1 times the scale
        assert_eq!(code(src, 1, 0), 8);
        assert_eq!(weight(src, 1, 0), 0.0);
        assert_eq!(weight64(src, 1, 0), 0.0);
        assert_eq!(code(src, 3, 0), 9);
        assert_eq!(weight64(src, 3, 0), 2f64.powi(-24));
        // 0.1 is fp16 0x2E66: the binary64 product is that widening times -8, and the f32 form rounds once
        let tenth = f64_of_f16_bits(0x2E66);
        assert_eq!(code(src, 2, 7), 0);
        assert_eq!(scale(src, 2, 7), tenth as f32);
        assert_eq!(weight64(src, 2, 7), -8.0 * tenth);
        assert_eq!(weight(src, 2, 7), (-8.0 * tenth) as f32);
        // a negative scale, fp16's least subnormal, an infinite scale and 1024 all survive exactly
        assert_eq!(code(src, 4, 0), 0);
        assert_eq!(scale(src, 4, 0), -2.0);
        assert_eq!(weight64(src, 4, 0), -8.0 * -2.0);
        assert_eq!(weight64(src, 3, 1), -8.0 * 2f64.powi(-24));
        assert!(weight(src, 5, 7).is_infinite());
        assert_eq!(weight64(src, 6, 0), -8.0 * 1024.0);
        // the second group's scales are its own: column 7's group-1 scale is group 0's column 0, 1.0
        assert_eq!(scale(src, 7, 128), 1.0);
        assert_eq!(weight64(src, 7, 255), -8.0);
    }

    /// Mirrors int4_test.zig:205: a packed matrix of the checkpoint's shapes
    /// is sized as the kernel reads it.
    #[test]
    fn int4_a_packed_matrix_of_the_checkpoints_shapes_is_sized_as_the_kernel_reads_it() {
        assert_eq!(words_of(CHECKPOINT_WIDTH, CHECKPOINT_DIMS), 204800);
        assert_eq!(scales_of(CHECKPOINT_WIDTH, CHECKPOINT_DIMS), 12800);
        assert_eq!(words_of(CHECKPOINT_DIMS, CHECKPOINT_WIDTH), 204800);
        assert_eq!(scales_of(CHECKPOINT_DIMS, CHECKPOINT_WIDTH), 12800);
        assert_eq!(CHECKPOINT_VOCAB % 8, 0); // the head's n8 tiles are whole
        assert_eq!(CHECKPOINT_DIMS % 128, 0); // and its groups too
        let mut z = [0x77u8; 20];
        assert!(zeros_are_symmetric(&z));
        z[19] = 0x87;
        assert!(!zeros_are_symmetric(&z));
        z[19] = 0x77;
        z[0] = 0x70;
        assert!(!zeros_are_symmetric(&z));
    }

    /// Mirrors int4_test.zig:222: every symbol is the compiler's mangling of
    /// a kept instantiation.
    #[test]
    fn int4_every_symbol_is_the_compilers_mangling_of_a_kept_instantiation() {
        // one per kernel shape, copied from a compiler's Itanium mangling of fn_int4.cu's two templates
        assert_eq!(
            SYMBOLS[0][2][0],
            "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi"
        );
        assert_eq!(
            SYMBOLS[1][1][1],
            "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi"
        );
        assert_eq!(
            SYMBOLS[2][0][0],
            "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi"
        );
        assert_eq!(
            PROMPT_SYMBOLS[0],
            "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi1ELi0ELi2ELi4ELi2ELi4ELi2EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi"
        );
        assert_eq!(
            PROMPT_SYMBOLS[1],
            "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi1ELi3ELi2ELi4ELi2ELi4ELi2EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi"
        );
        assert_eq!(
            PROMPT_GU_SYMBOL,
            "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi2ELi2ELi2ELi4ELi2ELi4ELi3EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi"
        );
        // every kept pairing present, distinct, and its own template arguments in it
        let mut seen: Vec<&str> = Vec::new();
        for row in &SYMBOLS {
            for col in row {
                for s in col {
                    seen.push(s);
                }
            }
        }
        for s in PROMPT_SYMBOLS {
            seen.push(s);
        }
        seen.push(PROMPT_GU_SYMBOL);
        assert_eq!(seen.len(), 21);
        for (i, s) in seen.iter().enumerate() {
            for t in &seen[i + 1..] {
                assert_ne!(s, t);
            }
            assert!(s.starts_with("_ZN10tf_fn_int41"));
            assert!(s.ends_with("Pvifi"));
        }
        assert!(SYMBOLS[1][2][1].contains("ILi128ELi4ELi2ELi1ELi0ELi4"));
        assert!(SYMBOLS[0][0][1].contains("ILi128ELi1ELi2ELi2ELi2ELi4"));
    }

    /// Mirrors int4_test.zig:258: prompt shared memory and the gate/up launch
    /// admit the checkpoint's shapes.
    #[test]
    fn int4_prompt_shared_memory_and_the_gate_up_launch_admit_the_checkpoints_shapes() {
        let sh = PROMPT_GU;
        assert_eq!(sh.wr * sh.wc * 32, 256);
        assert_eq!(prompt_gu_rows(sh), 64);
        assert_eq!(prompt_gu_tiles(sh), 16);
        assert!(prompt_gu_smem(sh) <= SM121_SMEM_OPTIN);
        assert!(prompt_gu_fits(0, SM121_SMEM_OPTIN as usize));
        assert!(!prompt_gu_fits(
            SM121_SMEM_OPTIN as usize,
            SM121_SMEM_OPTIN as usize
        ));
        // the exact bytes each prompt launch asks the driver for, as int4_records.zig declares them
        assert_eq!(prompt_smem(2), 49664);
        assert_eq!(prompt_gu_smem(sh), 99840);
        assert_eq!(prompt_smem_of(1, 64, 16, 2), prompt_smem(2));
        let ex = Experts {
            up: 4096,
            up_s: 2048,
            down: 4096,
            down_s: 2048,
            width: CHECKPOINT_WIDTH as u32,
            dims: CHECKPOINT_DIMS as u32,
        };
        assert!(gate_up_prompt_fits(
            ex,
            65536,
            CHECKPOINT_DIMS,
            8192
        ));
        for bad in [
            Experts { width: 648, ..ex },
            Experts { dims: 2561, ..ex },
            Experts { up: 8, ..ex },
            Experts { up_s: 2, ..ex },
        ] {
            assert!(!gate_up_prompt_fits(
                bad,
                65536,
                CHECKPOINT_DIMS,
                8192
            ));
        }
        assert!(!gate_up_prompt_fits(ex, 8, CHECKPOINT_DIMS, 8192));
        assert!(!gate_up_prompt_fits(ex, 65536, 7, 8192));
        assert!(!gate_up_prompt_fits(ex, 65536, CHECKPOINT_DIMS, 4));
    }

    /// Mirrors int4_test.zig:293: the module's constants are the checkpoint's
    /// dialect.
    #[test]
    fn int4_the_modules_constants_are_the_checkpoints_dialect() {
        assert_eq!(CHECKPOINT_GROUP, 128);
        assert_eq!(PLAN_TILE, 16);
        assert_eq!(PROMPT_TILE, 64);
        assert_eq!(WARPS, 4);
        assert_eq!(NTS, [1, 2, 4]);
        assert_eq!(MTS, [1, 2]);
    }

    /// Port-added: the pure planning helpers keep the upstream resident-block
    /// floor of one SM block and the plan tile's item count.
    #[test]
    fn port_added_resident_blocks_have_a_floor_of_one_and_plan_items_match_grouped() {
        assert_eq!(resident_blocks(0, 80), 80);
        assert_eq!(resident_blocks(2, 132), 264);
        assert_eq!(plan_items(2, 8, 16, PLAN_TILE), grouped::max_items(16, 16, PLAN_TILE));
    }
}
