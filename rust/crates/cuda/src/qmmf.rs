//! The lane matmul (qmmf.cu) for FP4, FP8, MXFP8, FP8G and BF16 weights,
//! with its kernel, tile and slices.
//!
//! Port of `zig/src/cuda/qmmf.zig` (594 lines): the pure host half — tiles,
//! K slices, plans, packed-weight helpers, kernel names and the BF16
//! packing. The loaded `Lane` and launches stay with the recorded device
//! walks.

/// Upstream: `qmmf.zig:13  pub const group`.
pub const GROUP: usize = 64; // inputs a kernel stage reads
/// Upstream: `qmmf.zig:14  pub const fused_rows`.
pub const FUSED_ROWS: usize = 256; // rows from which a projection's K slices meet in one block
/// Upstream: `qmmf.zig:15  const bn`.
pub const BN: u32 = 64;
/// Upstream: `qmmf.zig:16  const threads`.
const THREADS: u32 = 128; // WM 1 x WN 4 warps

/// The packed formats (qmmf.cu Mode): FP4 with e4m3 scales a 16, e4m3 with
/// one scale or fp32 a 64, and bf16.
///
/// Upstream: `qmmf.zig:19  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Fp4 = 0,
    Fp8 = 1,
    Mxfp8 = 2,
    Fp8g = 3,
    Bf16 = 4,
}

#[allow(dead_code)] // the loaded Lane's mode lookup
const MODES: [Mode; 5] = [Mode::Fp4, Mode::Fp8, Mode::Mxfp8, Mode::Fp8g, Mode::Bf16];

#[allow(dead_code)] // the loaded Lane's mode lookup
fn mode_index(mode: Mode) -> usize {
    MODES.iter().position(|m| *m == mode).expect("a mode")
}

/// The dynamic shared bytes of a BM-row tile
/// (qmmf.cu Tile<MODE, BM, 64, 1, 4, 4>::SMEM).
///
/// Upstream: `qmmf.zig:29  pub fn sharedBytes`.
pub fn shared_bytes(mode: Mode, bm: u32) -> u32 {
    let w: u32 = match mode {
        Mode::Fp4 => BN * GROUP as u32 / 2,
        Mode::Fp8 | Mode::Mxfp8 | Mode::Fp8g => BN * GROUP as u32,
        Mode::Bf16 => BN * GROUP as u32 * 2,
    };
    let s: u32 = if mode == Mode::Fp4 || mode == Mode::Fp8g {
        BN * 4
    } else if mode == Mode::Mxfp8 {
        BN * 2
    } else {
        0
    };
    let stage = (bm * GROUP as u32 * 2 + w + s).div_ceil(128) * 128;
    let partials = (bm / 16) * 2 * 4 * THREADS * 4;
    (4 * stage).max(partials)
}

/// K slices for an (n, k) weight, from the shape alone so a row's bits never
/// depend on the row count (qmm.split_k).
///
/// Upstream: `qmmf.zig:42  pub fn splitK`.
pub fn split_k(n: usize, k: usize) -> u32 {
    let tiles = n.div_ceil(BN as usize);
    let groups = k / GROUP;
    let mut sk: usize = 1;
    while sk < 8 && tiles * sk < 192 && groups % (sk * 2) == 0 && groups / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk as u32
}

/// The row tile: 16 or 32 rows, else 64-row tiles side by side (qmm.bucket).
///
/// Upstream: `qmmf.zig:51  pub fn bucket`.
pub fn bucket(m: usize) -> u32 {
    if m <= 16 {
        16
    } else if m <= 32 {
        32
    } else {
        64
    }
}

/// A packed projection on the device: codes or words, scale tiles, the tensor
/// scale, its shape, its input scale (act).
///
/// Upstream: `qmmf.zig:56  pub const Weight`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    pub mode: Mode,
    pub codes: u64,
    pub scales: u64,
    pub scale: f32,
    pub n: u32,
    pub k: u32,
    pub npad: u32,
    pub act: f32,
    pub sk: u32,
}

impl Weight {
    pub const fn new(mode: Mode, codes: u64, scales: u64, n: u32, k: u32, npad: u32) -> Weight {
        Weight {
            mode,
            codes,
            scales,
            scale: 1.0,
            n,
            k,
            npad,
            act: 0.0,
            sk: 0,
        }
    }
}

/// Why a pinned split does not divide the weight's groups.
///
/// Upstream: `qmmf.zig:61`'s `error{BadSplit}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSplit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSplit => "the split does not divide the weight's groups",
        })
    }
}

impl std::error::Error for Error {}

/// `w` with its K slices pinned to `sk`: 1, 2, 4 or 8, dividing its groups
/// and leaving at least 8 a slice.
///
/// Upstream: `qmmf.zig:62  pub fn pinned`.
pub fn pinned(w: Weight, sk: u32) -> Result<Weight, Error> {
    let groups = w.k as usize / GROUP;
    if sk == 0
        || sk > 8
        || sk & (sk - 1) != 0
        || groups % sk as usize != 0
        || (sk != 1 && groups / (sk as usize) < 8)
    {
        return Err(Error::BadSplit);
    }
    let mut out = w;
    out.sk = sk;
    Ok(out)
}

/// The base tile and slice meeting from shapes alone; Lane may enlarge a
/// BF16 prompt tile on sm_12x.
///
/// Upstream: `qmmf.zig:70  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub bm: u32,
    pub sk: u32,
    pub fused: bool,
    pub cluster: bool,
    pub reduce: bool,
}

/// Upstream: `qmmf.zig:73  pub fn plan`.
pub fn plan(m: usize, n: usize, k: usize, clusters: bool) -> Plan {
    plan_slices(m, split_k(n, k), clusters)
}

/// A packed weight's K slices: its pinned ones if any, else its shape's. Every
/// kernel that slices `w` takes these.
///
/// Upstream: `qmmf.zig:78  pub fn slices`.
pub fn slices(w: Weight) -> u32 {
    if w.sk != 0 {
        w.sk
    } else {
        split_k(w.n as usize, w.k as usize)
    }
}

/// `plan()` for a packed weight, on `slices(w)`.
///
/// Upstream: `qmmf.zig:83  pub fn planFor`.
pub fn plan_for(m: usize, w: Weight, clusters: bool) -> Plan {
    plan_slices(m, slices(w), clusters)
}

fn plan_slices(m: usize, sk: u32, clusters: bool) -> Plan {
    let fused = sk > 1 && m >= FUSED_ROWS;
    let cluster = !fused && sk > 1 && sk <= 8 && clusters;
    Plan {
        bm: if fused { 64 } else { bucket(m) },
        sk,
        fused,
        cluster,
        reduce: !fused && sk > 1 && !cluster,
    }
}

/// qmmf.cu's instance names, per mode: row tiles 16, 32, 64 (each plain,
/// then with a cluster), then the fused kernel.
///
/// Upstream: `qmmf.zig:92  fn symbol`.
pub fn symbol(mode: Mode, bm: u32, cluster: bool, fused: bool, wide: bool) -> String {
    format!(
        "_ZN7tf_qmmf11qmmf_kernelILi{}ELi{}ELi64ELi1ELi4ELi4ELb{}ELb{}ELb{}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        mode as u8,
        bm,
        u8::from(wide),
        u8::from(cluster),
        u8::from(fused)
    )
}

/// The 16-row tile at 32 columns a block (MXFP8 and BF16): plain, then with a
/// cluster.
///
/// Upstream: `qmmf.zig:108  pub fn halfSymbol`.
pub fn half_symbol(mode: Mode, cluster: bool, wide: bool) -> String {
    format!(
        "_ZN7tf_qmmf11qmmf_kernelILi{}ELi16ELi32ELi1ELi4ELi4ELb{}ELb{}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        mode as u8,
        u8::from(wide),
        u8::from(cluster)
    )
}

/// Dynamic shared bytes of the half tile: a stage holds half the weights (and
/// scales) of the 64-column tile's.
///
/// Upstream: `qmmf.zig:114  pub fn halfShared`.
pub fn half_shared(mode: Mode) -> u32 {
    let w: u32 = if mode == Mode::Bf16 {
        32 * GROUP as u32 * 2
    } else if mode == Mode::Fp4 {
        32 * GROUP as u32 / 2
    } else {
        32 * GROUP as u32
    };
    let s: u32 = if mode == Mode::Mxfp8 {
        32 * 2
    } else if mode == Mode::Fp4 || mode == Mode::Fp8g {
        32 * 4
    } else {
        0
    };
    let stage = (16 * GROUP as u32 * 2 + w + s).div_ceil(128) * 128;
    let partials = 4 * THREADS * 4;
    (4 * stage).max(partials)
}

/// MXFP8/BF16 decode calls take half tiles below this many 64-column blocks
/// (TF_QMMF_HALF_BELOW; 0 never): same sums.
///
/// Upstream: `qmmf.zig:121  pub const half_below_default`.
pub const HALF_BELOW_DEFAULT: usize = 96;

/// Upstream: `qmmf.zig:129  pub fn halfModeIndex`.
pub fn half_mode_index(mode: Mode) -> Option<usize> {
    match mode {
        Mode::Mxfp8 => Some(0),
        Mode::Bf16 => Some(1),
        _ => None,
    }
}

/// Upstream: `qmmf.zig:137  pub const reduce_symbols`.
pub const REDUCE_SYMBOLS: [&str; 2] = [
    "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif",
    "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif",
];

#[allow(dead_code)] // the loaded Lane tile table
const ROW_TILES: [u32; 3] = [16, 32, 64];

/// What a call writes: bf16 rows, or the fp32 sums unrounded (a
/// tensor-parallel rank's partial rows).
///
/// Upstream: `qmmf.zig:143  pub const Out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Bf16,
    F32,
}

impl Out {
    fn index(self) -> usize {
        match self {
            Out::Bf16 => 0,
            Out::F32 => 1,
        }
    }
}

/// BF16 prompt tile: 128x128, eight warps, three 32 KiB stages and one
/// barrier per stage.
///
/// Upstream: `qmmf.zig:161  pub const prompt_shared`.
pub const PROMPT_SHARED: u32 = 3 * (128 + 128) * GROUP as u32 * 2 + 128;
/// Upstream: `qmmf.zig:162  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 512;
/// Upstream: `qmmf.zig:163  pub const prompt_k32_shared`.
pub const PROMPT_K32_SHARED: u32 = 3 * (128 + 128) * 32 * 2;

/// Upstream: `qmmf.zig:165  pub fn promptK32Symbol`.
pub fn prompt_k32_symbol(out: Out) -> String {
    format!(
        "_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb{}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        u8::from(out == Out::F32)
    )
}

/// The prompt tile's blocks: its K slices meet inside a block, so one block
/// per 128 x 128 output tile.
///
/// Upstream: `qmmf.zig:168  pub fn promptBlocks`.
pub fn prompt_blocks(m: usize, n: usize) -> usize {
    m.div_ceil(128) * n.div_ceil(128)
}

/// FP4 and MXFP8 128x128 prompt symbols (qmmf_quant.zig's promptSymbol).
///
/// Upstream: `qmmf.zig:172  pub fn promptSymbol` -> `qmmf_quant.zig:10`.
pub fn prompt_symbol(out: Out, fused: bool) -> String {
    format!(
        "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb{}ELb0ELb{}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        out.index(),
        u8::from(fused)
    )
}

/// The FP4/MXFP8 prompt tile's dynamic shared bytes.
///
/// Upstream: `qmmf_quant.zig:14  pub fn promptShared`.
pub fn prompt_quant_shared(mode: Mode) -> u32 {
    let w: u32 = match mode {
        Mode::Fp4 => 128 * GROUP as u32 / 2,
        Mode::Mxfp8 => 128 * GROUP as u32,
        Mode::Bf16 => 128 * GROUP as u32 * 2,
        _ => unreachable!("only prompt modes"),
    };
    let s: u32 = match mode {
        Mode::Fp4 => 128 * 4,
        Mode::Mxfp8 => 128 * 2,
        _ => 0,
    };
    let stage = (128 * GROUP as u32 * 2 + w + s).div_ceil(128) * 128;
    let partials: u32 = 4 * 4 * 4 * 256 * 4;
    (3 * stage).max(partials) + if mode == Mode::Bf16 { 128 } else { 0 }
}

/// Large FP4, MXFP8 and BF16 grids use 128x128 prompt tiles; packed rows
/// align to 128 columns.
///
/// Upstream: `qmmf.zig:178  pub fn promptEligible`.
pub fn prompt_eligible(m: usize, w: Weight) -> bool {
    m >= PROMPT_ROWS
        && (w.mode == Mode::Bf16 || w.mode == Mode::Mxfp8 || w.mode == Mode::Fp4)
        && w.n >= 128
        && (w.k >= 512 || (w.n == 10240 && w.k == 320))
        && w.npad % 128 == 0
}

/// Whether the prompt tile would run for `m` rows on `w` with a prompt tile
/// present and `prompt_sms` device SMs (Lane.usesPrompt's decision).
///
/// Upstream: `qmmf.zig:338  Lane.usesPrompt`.
pub fn uses_prompt(
    m: usize,
    w: Weight,
    clusters: bool,
    prompt_present: bool,
    prompt_sms: usize,
) -> bool {
    let p = plan_for(m, w, clusters);
    prompt_eligible(m, w)
        && !p.cluster
        && !p.reduce
        && prompt_present
        && 2 * prompt_blocks(m, w.n as usize) > prompt_sms
}

/// bf16 [n, k] in the BF16 mode's order [npad/64][k/64][8][4][32][4]: n8
/// tile, k16 step, lane, b0 then b1 halves.
///
/// Upstream: `qmmf.zig:363  pub fn packBf16`.
pub fn pack_bf16(out: &mut [u16], w: &[u16], n: usize, k: usize) {
    let npad = n.div_ceil(128) * 128;
    assert!(out.len() == npad * k && w.len() == n * k && k % GROUP == 0);
    for (i, o) in out.iter_mut().enumerate() {
        let e = i % 4;
        let lane = (i / 4) % 32;
        let kt = (i / 128) % 4;
        let jj = (i / 512) % 8;
        let tg = i / 4096;
        let row = (tg / (k / GROUP)) * 64 + jj * 8 + lane / 4;
        let col = (tg % (k / GROUP)) * GROUP + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        *o = if row < n { w[row * k + col] } else { 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors qmmf.zig:378: bf16 packing puts each lane's b0 and b1 pairs
    /// where the m16n8k16 B fragment reads them.
    #[test]
    fn bf16_packing_puts_each_lanes_b0_and_b1_pairs_where_the_m16n8k16_b_fragment_reads_them() {
        let n = 70;
        let k = 128;
        let w: Vec<u16> = (0..n * k).map(|i| (i * 7 + 3) as u16).collect();
        let mut out = vec![0u16; 128 * k];
        pack_bf16(&mut out, &w, n, k);
        // tile 0, group 1, n8 tile 5, k16 step 2, lane 13: row 40 + 3 = 43, k0 = 64 + 32 + 2 * 1 = 98
        let at = (((8 + 5) * 4 + 2) * 32 + 13) * 4;
        assert_eq!(
            &out[at..at + 4],
            &[
                w[43 * k + 98],
                w[43 * k + 99],
                w[43 * k + 106],
                w[43 * k + 107]
            ]
        );
        assert_eq!(w[63 * k + 6], out[(((7) * 4) * 32 + 31) * 4]); // row 56 + 7 = 63
        assert_eq!(0, out[(((16 + 1) * 4) * 32 + 31) * 4]); // row 64 + 8 + 7: padding
    }

    /// Mirrors qmmf.zig:395: tile shared bytes, slices and row tiles as the
    /// Python host picks them.
    #[test]
    fn tile_shared_bytes_slices_and_row_tiles_as_the_python_host_picks_them() {
        assert_eq!(shared_bytes(Mode::Fp8g, 16), 25600);
        assert_eq!(shared_bytes(Mode::Fp8g, 32), 33792);
        assert_eq!(shared_bytes(Mode::Fp8g, 64), 50176);
        assert_eq!(shared_bytes(Mode::Mxfp8, 16), 25088);
        assert_eq!(shared_bytes(Mode::Mxfp8, 32), 33280);
        assert_eq!(shared_bytes(Mode::Mxfp8, 64), 49664);
        assert_eq!(shared_bytes(Mode::Fp4, 16), 17408);
        assert_eq!(shared_bytes(Mode::Fp4, 32), 25600);
        assert_eq!(shared_bytes(Mode::Fp4, 64), 41984);
        assert_eq!(shared_bytes(Mode::Fp8, 16), 24576); // no scale tile: 4 x (2048 + 4096)
        assert_eq!(shared_bytes(Mode::Bf16, 16), 40960); // 4 x (2048 + 8192)
        assert_eq!(shared_bytes(Mode::Bf16, 64), 65536);
        assert_eq!(split_k(7168, 2560), 2); // values from qmm.split_k itself
        assert_eq!(split_k(2560, 6144), 8);
        assert_eq!(split_k(512, 2560), 4);
        assert_eq!(split_k(2560, 512), 1);
        assert_eq!(split_k(32768, 2560), 1);
        assert_eq!(bucket(1), 16);
        assert_eq!(bucket(17), 32);
        assert_eq!(bucket(300), 64);
        let p = plan(300, 2560, 6144, true);
        assert!(p.fused && p.bm == 64 && !p.cluster && !p.reduce);
        let q = plan(3, 2560, 6144, true);
        assert!(!q.fused && q.cluster && q.bm == 16 && q.sk == 8);
        let r = plan(3, 2560, 6144, false);
        assert!(r.reduce && !r.cluster);
    }

    /// Mirrors qmmf.zig:424: instance names are qmmf.cu's.
    #[test]
    fn instance_names_are_qmmf_cus() {
        assert_eq!(
            symbol(Mode::Bf16, 64, false, true, true),
            "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            symbol(Mode::Mxfp8, 16, true, false, false),
            "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            symbol(Mode::Fp8g, 16, true, false, false),
            "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            symbol(Mode::Fp4, 64, false, true, false),
            "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            symbol(Mode::Fp4, 32, true, false, true),
            "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
    }

    /// Mirrors qmmf.zig:432: large BF16 tiles preserve pinned slices and
    /// leave decode and other formats unchanged.
    #[test]
    fn large_bf16_tiles_preserve_pinned_slices_and_leave_decode_and_other_formats_unchanged() {
        let w = pinned(
            Weight::new(Mode::Bf16, 0, 0, 8240, 2560, 8320),
            1,
        )
        .expect("pinned");
        for m in [1usize, 16, 64, 65, 511, 512, 1536, 4218] {
            assert_eq!(m >= PROMPT_ROWS, prompt_eligible(m, w));
            assert_eq!(plan_for(m, w, true).sk, 1);
        }
        let mut other = w;
        other.mode = Mode::Fp8;
        assert!(!prompt_eligible(4218, other));
        assert_eq!(PROMPT_SHARED, 98432);
        let hc_up = Weight::new(Mode::Bf16, 0, 0, 10240, 320, 10240);
        assert!(prompt_eligible(512, hc_up));
        assert!(!prompt_eligible(511, hc_up));
        let mut narrow_up = hc_up;
        narrow_up.n = 5120;
        narrow_up.npad = 5120;
        assert!(!prompt_eligible(512, narrow_up));
        let out = pinned(Weight::new(Mode::Bf16, 0, 0, 2560, 3072, 2560), 4).expect("pinned");
        let p = plan_for(4218, out, true);
        assert!(prompt_eligible(4218, out) && p.fused && p.sk == 4 && !p.reduce && !p.cluster);
    }

    /// Mirrors qmmf.zig:454: the prompt tile runs only where its blocks fill
    /// more than half the SMs.
    #[test]
    fn the_prompt_tile_runs_only_where_its_blocks_fill_more_than_half_the_sms() {
        let prompt_sms = 48;
        let hc_down = pinned(Weight::new(Mode::Bf16, 0, 0, 324, 10240, 384), 8).expect("pinned");
        let gate_up = pinned(Weight::new(Mode::Bf16, 0, 0, 640, 2560, 640), 4).expect("pinned");
        let gdn = pinned(Weight::new(Mode::Bf16, 0, 0, 16480, 2560, 16512), 1).expect("pinned");
        // a GB10's 48 SMs: HC down's 3 columns of blocks from 1,025 rows, shared gate/up's 5 from 513, wide ones from 512
        for (w, m, want) in [
            (hc_down, 1024usize, false),
            (hc_down, 1025, true),
            (gate_up, 512, false),
            (gate_up, 513, true),
            (gdn, 512, true),
        ] {
            assert_eq!(uses_prompt(m, w, false, true, prompt_sms), want);
        }
        // a mocked lane without a device: no floor
        assert!(uses_prompt(512, hc_down, false, true, 0));
    }

    /// Mirrors qmmf_quant.zig:55: prompt tile shared bytes and symbols match
    /// qmmf.cu.
    #[test]
    fn prompt_tile_shared_bytes_and_symbols_match_qmmf_cu() {
        assert_eq!(prompt_quant_shared(Mode::Bf16), 98432);
        assert_eq!(prompt_quant_shared(Mode::Fp4), 65536);
        assert_eq!(prompt_quant_shared(Mode::Mxfp8), 74496);
        assert_eq!(
            prompt_symbol(Out::Bf16, false),
            "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            prompt_symbol(Out::F32, true),
            "_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            prompt_k32_symbol(Out::F32),
            "_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(PROMPT_K32_SHARED, 3 * (128 + 128) * 32 * 2);
        assert_eq!(prompt_blocks(1025, 256), 9 * 2);
    }

    /// Mirrors qmmf_quant.zig:69: a cut weight pinned to the whole weight's K
    /// slices plans as the whole one at every row count.
    #[test]
    fn a_cut_weight_pinned_to_the_whole_weights_k_slices_plans_as_the_whole_one_at_every_row_count() {
        let whole = Weight::new(Mode::Bf16, 0, 0, 16480, 2560, 16512);
        let mut cut = whole;
        cut.n = 8240;
        cut.npad = 8320;
        assert_eq!(split_k(whole.n as usize, whole.k as usize), 1);
        assert_eq!(split_k(cut.n as usize, cut.k as usize), 2);
        let kept = pinned(cut, split_k(whole.n as usize, whole.k as usize)).expect("pinned");
        for m in [1usize, 16, 64, 1536] {
            for cl in [false, true] {
                assert_eq!(
                    plan(m, whole.n as usize, whole.k as usize, cl),
                    plan_for(m, kept, cl)
                );
                assert_eq!(
                    plan(m, cut.n as usize, cut.k as usize, cl),
                    plan_for(m, cut, cl)
                );
            }
        }
        assert_ne!(plan_for(1536, cut, false).sk, plan_for(1536, kept, false).sk);
        assert_eq!(split_k(whole.n as usize, whole.k as usize), slices(kept));
        assert_eq!(split_k(cut.n as usize, cut.k as usize), slices(cut));
        assert_eq!(pinned(cut, 4).expect("pinned").sk, 4);
        for bad in [0u32, 3, 8, 16] {
            assert_eq!(pinned(cut, bad), Err(Error::BadSplit), "{bad}");
        }
    }

    /// Port-added: the half-tile symbols and shared bytes keep qmmf.cu's
    /// formulas, and the mode table stays ordered.
    #[test]
    fn port_added_half_tiles_and_mode_indices_keep_their_enum_order() {
        assert_eq!(mode_index(Mode::Fp4), 0);
        assert_eq!(mode_index(Mode::Bf16), 4);
        assert_eq!(half_mode_index(Mode::Mxfp8), Some(0));
        assert_eq!(half_mode_index(Mode::Bf16), Some(1));
        assert_eq!(half_mode_index(Mode::Fp4), None);
        assert_eq!(half_symbol(Mode::Bf16, false, false), symbol(Mode::Bf16, 16, false, false, false).replace("ELi64ELi1", "ELi32ELi1"));
        assert_eq!(half_shared(Mode::Bf16), 24576);
        assert_eq!(ROW_TILES, [16, 32, 64]);
    }
}
