//! DeepSeek-V4.1's x3gm routed-expert GEMM: width and tile tables, v2/v3
//! shapes and tuning, args and launches.
//!
//! Port of `zig/src/cuda/exl3_block_x3gm.zig` (300 lines): the pure host half
//! — width/tile tables, shape and smem formulas, tuning, symbols and argument
//! layouts. The loaded functions and launches stay with the recorded device
//! walks.

use crate::exl3_block_exl3::Error;

/// x3gm's widths (x3gm.K2S) and tile tables (MTL, NG, KS, NSA, NGR) by
/// configuration id (x3gm.cu GM_GU* / GM_DN*).
///
/// Upstream: `exl3_block_x3gm.zig:13  pub const gm_k2s`.
pub const GM_K2S: [u32; 7] = [3, 4, 5, 6, 7, 8, 10];
/// Upstream: `exl3_block_x3gm.zig:14  pub const gu_tiles`.
pub const GU_TILES: [[u32; 5]; 6] = [
    [2, 8, 4, 3, 4],
    [2, 8, 2, 4, 4],
    [1, 16, 2, 4, 4],
    [1, 16, 4, 3, 4],
    [2, 16, 2, 3, 4],
    [2, 8, 2, 6, 4],
];
/// Upstream: `exl3_block_x3gm.zig:15  pub const dn_tiles`.
pub const DN_TILES: [[u32; 5]; 5] = [
    [2, 8, 4, 4, 8],
    [1, 8, 4, 4, 8],
    [1, 16, 4, 4, 8],
    [1, 16, 2, 6, 8],
    [2, 16, 4, 3, 16],
];
/// sm_121's opt-in dynamic shared memory a CTA (x3gm.SMEM_MAX).
///
/// Upstream: `exl3_block_x3gm.zig:17  pub const gm_smem_max`.
pub const GM_SMEM_MAX: usize = 101376;

/// Upstream: `exl3_block_x3gm.zig:19  pub fn gmK2Index`.
pub fn gm_k2_index(k2: u32) -> Option<usize> {
    GM_K2S.iter().position(|k| *k == k2)
}

/// x3gm.cu Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>: threads and dynamic
/// shared memory of one instance.
///
/// Upstream: `exl3_block_x3gm.zig:23  pub const GmShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmShape {
    pub threads: u32,
    pub smem: u32,
}

impl GmShape {
    /// Upstream: `exl3_block_x3gm.zig:27  pub fn of`.
    pub fn of(mats: u32, xm: u32, k2: u32, t: [u32; 5]) -> GmShape {
        let [mtl, ng, ks, nsa, ngr] = t;
        let bm = ng * 8;
        let w = mats * (8 / mtl);
        let a_bytes = xm as usize * bm as usize * (ks as usize * 16) * 2;
        let w_bytes = mats as usize * ks as usize * 8 * (4 * k2) as usize * 4;
        let ring = nsa as usize * (a_bytes + w_bytes);
        let epi = mats as usize * (ngr as usize * 8) * 132 * 4;
        GmShape {
            threads: w * 32,
            smem: ring.max(epi) as u32,
        }
    }
}

/// x3gm v2 (gm2_kernel): the tiles it is built at (V2_GU / V2_DN).
///
/// Upstream: `exl3_block_x3gm.zig:39-43`.
pub const V2_GU: [usize; 2] = [0, 1];
/// gate / up's 128-member tile (gu_tiles[2], NG 16) that x3gm3.cu builds
/// gm2_kernel at, two inputs only.
pub const GU2_CFG: usize = 2;
pub const V2_DN: [usize; 1] = [0];

/// x3gm.cu Smem2<MATS, XM, tile>: the widest width's dynamic shared memory;
/// rings cut (Ring2) to keep 2 CTAs an SM.
///
/// Upstream: `exl3_block_x3gm.zig:44  pub fn gm2Shape`.
pub fn gm2_shape(mats: u32, xm: u32, t: [u32; 5]) -> GmShape {
    let [mtl, ng, ks, nsa, ngr] = t;
    let four = GmShape::of(mats, xm, 4, t);
    let two_ctas =
        2 * (four.smem as usize + 1536) <= 102400 && four.threads <= 256 && mtl * ng <= 16;
    let mut smem: u32 = 0;
    for k2 in GM_K2S {
        let stage = xm as usize * (ng as usize * 8) * (ks as usize * 16) * 2
            + mats as usize * ks as usize * 8 * (4 * k2) as usize * 4;
        let mut ring = nsa;
        if two_ctas {
            while ring > 2 && 2 * (stage * ring as usize + 1536) > 102400 {
                ring -= 1;
            }
        }
        smem = smem.max(GmShape::of(mats, xm, k2, [mtl, ng, ks, ring, ngr]).smem);
    }
    GmShape {
        threads: four.threads,
        smem,
    }
}

/// x3gm v3 (x3gm3.cu's gm3_kernel): v2 plus next-item read-ahead and LEAN
/// reads; variants in its instance order.
///
/// Upstream: `exl3_block_x3gm.zig:63  pub const V3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V3 {
    pub mats: u32,
    pub xm: u32,
    pub t: [u32; 5],
    pub lean: u32,
}

/// Upstream: `exl3_block_x3gm.zig:65  pub const v3_variants`.
pub const V3_VARIANTS: [V3; 11] = [
    V3 { mats: 2, xm: 2, t: [2, 8, 2, 4, 4], lean: 0 },
    V3 { mats: 2, xm: 2, t: [2, 8, 2, 4, 4], lean: 1 },
    V3 { mats: 2, xm: 2, t: [1, 8, 2, 4, 4], lean: 1 },
    V3 { mats: 2, xm: 2, t: [1, 8, 4, 3, 4], lean: 1 },
    V3 { mats: 2, xm: 1, t: [2, 8, 4, 3, 4], lean: 1 },
    V3 { mats: 2, xm: 1, t: [1, 8, 4, 3, 4], lean: 1 },
    V3 { mats: 1, xm: 1, t: [2, 8, 4, 4, 8], lean: 0 },
    V3 { mats: 1, xm: 1, t: [2, 8, 4, 4, 8], lean: 1 },
    V3 { mats: 1, xm: 1, t: [1, 8, 4, 4, 8], lean: 0 },
    V3 { mats: 1, xm: 1, t: [1, 8, 4, 4, 8], lean: 1 },
    V3 { mats: 1, xm: 1, t: [1, 8, 2, 6, 8], lean: 1 },
];

/// Upstream: `exl3_block_x3gm.zig:81  pub fn gm3Symbol`.
pub fn gm3_symbol(v: V3) -> String {
    format!(
        "_ZN10dsv41_x3gm10gm3_kernelILi{}ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        v.mats, v.xm, v.t[0], v.t[1], v.t[2], v.t[3], v.t[4], v.lean
    )
}

/// v3's variants for one projection: gate / up at one or two inputs (xm), or
/// down.
///
/// Upstream: `exl3_block_x3gm.zig:87  pub fn v3Of`.
pub fn v3_of(mats: u32, xm: u32, out: &mut [usize]) -> usize {
    let mut n = 0usize;
    for (i, v) in V3_VARIANTS.iter().enumerate() {
        if v.mats == mats && v.xm == xm {
            if n < out.len() {
                out[n] = i;
            }
            n += 1;
        }
    }
    n
}

/// v3's default variant of a projection (from per-shape timing).
///
/// Upstream: `exl3_block_x3gm.zig:98  pub const v3_default`.
pub struct V3Default {
    pub gu: [usize; 2],
    pub dn: usize,
}

pub const V3_DEFAULT: V3Default = V3Default {
    gu: [4, 1],
    dn: 9,
};

/// x3gm.tuned2: (gate/up cfg, down cfg) of a v2 block: forced ids where built,
/// else 0 / 1 by rotated inputs; down 0.
///
/// Upstream: `exl3_block_x3gm.zig:102  pub fn gmTuned2`.
pub fn gm_tuned2(force_gu: Option<usize>, force_dn: Option<usize>, shx: bool) -> [usize; 2] {
    let gu = force_gu.and_then(|f| V2_GU.contains(&f).then_some(f));
    let dn = force_dn.and_then(|f| V2_DN.contains(&f).then_some(f));
    [gu.unwrap_or(if shx { 0 } else { 1 }), dn.unwrap_or(0)]
}

/// The host check before a v2 launch: every expert's width is one
/// gm2_kernel dispatches.
///
/// Upstream: `exl3_block_x3gm.zig:110  pub fn gm2WidthsOk`.
pub fn gm2_widths_ok(widths: &[u32]) -> bool {
    widths.iter().all(|w| gm_k2_index(*w).is_some())
}

/// Upstream: `exl3_block_x3gm.zig:115  pub fn gm2GuSymbol`.
pub fn gm2_gu_symbol(xm: u32, cfg: usize) -> String {
    let t = GU_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm10gm2_kernelILi2ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        xm, t[0], t[1], t[2], t[3], t[4]
    )
}

/// Upstream: `exl3_block_x3gm.zig:120  pub fn gm2DnSymbol`.
pub fn gm2_dn_symbol(cfg: usize) -> String {
    let t = DN_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm10gm2_kernelILi1ELi1ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        t[0], t[1], t[2], t[3], t[4]
    )
}

/// x3gm.smem_bytes: Cfg::SMEM plus the static rows / item words.
///
/// Upstream: `exl3_block_x3gm.zig:125  pub fn gmSmemBytes`.
pub fn gm_smem_bytes(t: [u32; 5], mats: u32, xm: u32, k2: u32) -> usize {
    GmShape::of(mats, xm, k2, t).smem as usize + 4 * 8 * t[1] as usize + 4
}

/// Upstream: `exl3_block_x3gm.zig:130  pub const GmKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmKind {
    Gu,
    Dn,
}

/// x3gm_plan.cu takes E < 512 experts.
///
/// Upstream: `exl3_block_x3gm.zig:133  pub const plan_max_experts`.
pub const PLAN_MAX_EXPERTS: usize = 512;

/// x3gm.plan's table length: P / bm + E + 1 passes at most.
///
/// Upstream: `exl3_block_x3gm.zig:136  pub fn planPasses`.
pub fn plan_passes(pairs: usize, experts: usize, bm: usize) -> usize {
    pairs / bm + experts + 1
}

/// x3gm.fits: whether a configuration builds a CTA at this width (gate/up:
/// `xm` rotated inputs) on sm_121.
///
/// Upstream: `exl3_block_x3gm.zig:140  pub fn gmFits`.
pub fn gm_fits(kind: GmKind, cfg: usize, k2: u32, xm: u32) -> bool {
    match kind {
        GmKind::Gu => {
            cfg < GU_TILES.len() && gm_smem_bytes(GU_TILES[cfg], 2, xm, k2) <= GM_SMEM_MAX
        }
        GmKind::Dn => {
            cfg < DN_TILES.len() && gm_smem_bytes(DN_TILES[cfg], 1, 1, k2) <= GM_SMEM_MAX
        }
    }
}

/// x3gm.bm_of: members a pass of a configuration.
///
/// Upstream: `exl3_block_x3gm.zig:148  pub fn gmMembers`.
pub fn gm_members(kind: GmKind, cfg: usize) -> u32 {
    let tile = match kind {
        GmKind::Gu => GU_TILES[cfg],
        GmKind::Dn => DN_TILES[cfg],
    };
    8 * tile[1]
}

/// x3gm.TUNE row: from `members` an expert on average, gate/up `gu` (None: by
/// shx; else one / two inputs), down `dn`.
///
/// Upstream: `exl3_block_x3gm.zig:154  pub const TuneRow`.
#[derive(Clone, Copy, Debug)]
pub struct TuneRow {
    pub members: f64,
    pub gu: Option<[u32; 2]>,
    pub dn: u32,
}

/// Upstream: `exl3_block_x3gm.zig:155  pub const tune_default`.
pub const TUNE_DEFAULT: [TuneRow; 2] = [
    TuneRow {
        members: 0.0,
        gu: None,
        dn: 0,
    },
    TuneRow {
        members: 48.0,
        gu: Some([3, 2]),
        dn: 2,
    },
];

/// x3gm.tuned: (gate/up cfg, down cfg) of a block of `rows` rows; `force_gu`
/// / `force_dn` are TF_DSV41_GM_CFG's ids.
///
/// Upstream: `exl3_block_x3gm.zig:159  pub fn gmTuned`.
#[allow(clippy::too_many_arguments)] // upstream's tuning table inputs
pub fn gm_tuned(
    table: &[TuneRow],
    force_gu: Option<usize>,
    force_dn: Option<usize>,
    rows: usize,
    slots: usize,
    experts: usize,
    shx: bool,
    k2gu: u32,
    k2d: u32,
) -> [usize; 2] {
    let m = (rows * slots) as f64 / experts.max(1) as f64;
    let mut ent = table[0];
    for r in table {
        if m > r.members || r.members == 0.0 {
            ent = *r;
        }
    }
    let mut gu = match ent.gu {
        Some(p) => {
            if shx {
                p[0] as usize
            } else {
                p[1] as usize
            }
        }
        None => {
            if shx {
                0
            } else {
                1
            }
        }
    };
    if let Some(f) = force_gu {
        gu = f;
    } else if !gm_fits(GmKind::Gu, gu, k2gu, if shx { 1 } else { 2 }) {
        gu = if shx { 0 } else { 1 };
    }
    let mut dn = ent.dn as usize;
    if let Some(f) = force_dn {
        dn = f;
    } else if !gm_fits(GmKind::Dn, dn, k2d, 1) {
        dn = 0;
    }
    [gu, dn]
}

/// Upstream: `exl3_block_x3gm.zig:184  pub fn gmGuSymbol`.
pub fn gm_gu_symbol(xm: u32, k2: u32, cfg: usize) -> String {
    let t = GU_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm9gm_kernelILi2ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        xm, k2, t[0], t[1], t[2], t[3], t[4]
    )
}

/// Upstream: `exl3_block_x3gm.zig:190  pub fn gmDnSymbol`.
pub fn gm_dn_symbol(k2: u32, cfg: usize) -> String {
    let t = DN_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        k2, t[0], t[1], t[2], t[3], t[4]
    )
}

/// Upstream: `exl3_block_x3gm.zig:196  pub fn gmDequantSymbol`.
pub fn gm_dequant_symbol(k2: u32) -> String {
    format!("_ZN10dsv41_x3gm14dequant_kernelILi{k2}EEEvPKjP6__halfi")
}

/// x3gm.cu's Args, passed by value.
///
/// Upstream: `exl3_block_x3gm.zig:201  pub const GmArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GmArgs {
    pub x0: u64,
    pub x1: u64,
    pub t0: u64,
    pub t1: u64,
    pub tp0: u64,
    pub tp1: u64,
    pub k2e: u64,
    pub order: u64,
    pub pe: u64,
    pub poff: u64,
    pub pcnt: u64,
    pub npass: u64,
    pub ticket: u64,
    pub sv0: u64,
    pub sv1: u64,
    pub sd: u64,
    pub xd: u64,
    pub y: u64,
    pub K: i32,
    pub N: i32,
    pub limit: f32,
}

impl Default for GmArgs {
    fn default() -> GmArgs {
        GmArgs {
            x0: 0,
            x1: 0,
            t0: 0,
            t1: 0,
            tp0: 0,
            tp1: 0,
            k2e: 0,
            order: 0,
            pe: 0,
            poff: 0,
            pcnt: 0,
            npass: 0,
            ticket: 0,
            sv0: 0,
            sv1: 0,
            sd: 0,
            xd: 0,
            y: 0,
            K: 0,
            N: 0,
            limit: 0.0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<GmArgs>() == 160);
const _: () = assert!(std::mem::offset_of!(GmArgs, k2e) == 48);
const _: () = assert!(std::mem::offset_of!(GmArgs, K) == 144);
const _: () = assert!(std::mem::offset_of!(GmArgs, limit) == 152);

/// x3gm's per-launch checks (launch<>): K in whole stages, N in 128-column
/// Hadamard blocks.
///
/// Upstream: `exl3_block_x3gm.zig:233  pub fn gmCheck`.
pub fn gm_check(kind: GmKind, cfg: usize, k: usize, n: usize) -> Result<(), Error> {
    let ks = match kind {
        GmKind::Gu => GU_TILES[cfg][2],
        GmKind::Dn => DN_TILES[cfg][2],
    };
    if (k / 16) % ks as usize != 0 || n % 128 != 0 {
        return Err(Error::Shape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: v3 variant selection and the symbol/args layout keep the
    /// upstream tables.
    #[test]
    fn port_added_v3_selection_and_symbols() {
        let mut out = [0usize; 8];
        assert_eq!(v3_of(2, 2, &mut out), 4);
        assert_eq!(&out[..4], &[0, 1, 2, 3]);
        assert_eq!(gm3_symbol(V3_DEFAULT_VARIANT), "_ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4ELi0EEEvNS_4ArgsE");
        assert_eq!(gm_smem_bytes(GU_TILES[0], 2, 1, 6), GmShape::of(2, 1, 6, GU_TILES[0]).smem as usize + 4 * 8 * 8 + 4);
        assert!(gm_check(GmKind::Gu, 0, 64 * 16, 128).is_ok());
        assert_eq!(gm_check(GmKind::Gu, 0, 16, 128), Err(Error::Shape));
        assert_eq!(gm_check(GmKind::Dn, 0, 64 * 16, 127), Err(Error::Shape));
        assert_eq!(gm_k2_index(10), Some(6));
        assert_eq!(gm_k2_index(9), None);
        assert_eq!(plan_passes(1000, 8, 64), 1000 / 64 + 8 + 1);
        assert_eq!(PLAN_MAX_EXPERTS, 512);
        assert_eq!(gm_dequant_symbol(6), "_ZN10dsv41_x3gm14dequant_kernelILi6EEEvPKjP6__halfi");
        assert_eq!(V3_DEFAULT.gu, [4, 1]);
        assert_eq!(V3_DEFAULT.dn, 9);
        let _ = gm_gu_symbol(1, 6, 0);
        let _ = gm_dn_symbol(6, 0);
        let _ = gm2_dn_symbol(0);
    }

    const V3_DEFAULT_VARIANT: V3 = V3_VARIANTS[0];
}
