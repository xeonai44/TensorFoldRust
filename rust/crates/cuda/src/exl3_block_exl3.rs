//! DeepSeek-V4.1's routed EXL3 expert kernels: x3ld, x3pf, x3gm and the
//! grouped kernel with its helpers.
//!
//! Port of `zig/src/cuda/exl3_block_exl3.zig` (552 lines): the pure host half
//! — instance ranges/configs, symbol names, checks, epilogue tickets and the
//! x3gm table re-exports. The loaded functions and launches stay with the
//! recorded device walks.

/// The (lo, hi) K2 ranges x3ld / x3pf are built for, tried in order
/// (expert_loads.RANGES / expert_prefill.RANGES).
///
/// Upstream: `exl3_block_exl3.zig:9  pub const ranges`.
pub const RANGES: [[u32; 2]; 3] = [[8, 8], [2, 10], [2, 12]];
/// Upstream's TF_RANGES: (8, 8), (2, 10), else (2, 16).
///
/// Upstream: `exl3_block_exl3.zig:11  pub const upstream_ranges`.
pub const UPSTREAM_RANGES: [[u32; 2]; 3] = [[8, 8], [2, 10], [2, 16]];

/// dispatch_ranges: the first instance whose range holds [lo, hi], or None
/// (the binding's "unsupported").
///
/// Upstream: `exl3_block_exl3.zig:14  pub fn rangeIndex`.
pub fn range_index(lo: u32, hi: u32) -> Option<usize> {
    if lo == 8 && hi == 8 {
        return Some(0);
    }
    if lo >= 2 && hi <= 10 {
        return Some(1);
    }
    if lo >= 2 && hi <= 12 {
        return Some(2);
    }
    None
}

/// grouped_launch's TF_RANGES (always an instance: 2..16 catches the rest).
///
/// Upstream: `exl3_block_exl3.zig:22  pub fn upstreamRangeIndex`.
pub fn upstream_range_index(lo: u32, hi: u32) -> usize {
    if lo == 8 && hi == 8 {
        return 0;
    }
    if lo >= 2 && hi <= 10 {
        return 1;
    }
    2
}

/// x3ld's (nt, pd) settings (expert_loads.CFGS); probe 3 (timing only) has
/// the first two.
///
/// Upstream: `exl3_block_exl3.zig:27  pub const ld_cfgs`.
pub const LD_CFGS: [[u32; 2]; 3] = [[8, 1], [8, 2], [4, 2]];
/// x3pf's (nt, mtl) settings.
///
/// Upstream: `exl3_block_exl3.zig:29  pub const pf_cfgs`.
pub const PF_CFGS: [[u32; 2]; 2] = [[4, 4], [8, 2]];
/// upstream grouped_kernel's (nt, warps, pf) settings.
///
/// Upstream: `exl3_block_exl3.zig:31  pub const grouped_cfgs`.
pub const GROUPED_CFGS: [[u32; 3]; 3] = [[8, 4, 1], [8, 4, 2], [4, 4, 2]];

fn cfg_index<const N: usize>(table: &[[u32; N]], want: [u32; N]) -> Option<usize> {
    table.iter().position(|c| *c == want)
}

const TAIL16: &str = "PK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii"; // (X0, X1, TP0, TP1, K2_0, K2_1, uids, ucount, members, Z, 6 ints)

/// Upstream: `exl3_block_exl3.zig:43  pub fn ldSymbol`.
pub fn ld_symbol(nt: u32, pd: u32, lo: u32, hi: u32, probe: u32) -> String {
    format!(
        "_ZN10dsv41_x3ld9ld_kernelILi2ELi{nt}ELi{pd}ELi{lo}ELi{hi}ELi{probe}EEEv{TAIL16}"
    )
}

/// TF_DSV41_X3LD_EPI (x3ld_epi.cu): x3ld (nt 8) with the gate/up (`gu`) or
/// down_combine (`dn` fp32, `dnb` bf16) tail.
///
/// Upstream: `exl3_block_exl3.zig:47  pub const EpiKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpiKind {
    Gu,
    Dn,
    Dnb,
}

impl EpiKind {
    fn tag(self) -> &'static str {
        match self {
            EpiKind::Gu => "gu",
            EpiKind::Dn => "dn",
            EpiKind::Dnb => "dnb",
        }
    }
}

/// Upstream: `exl3_block_exl3.zig:48  pub const epi_pds`.
pub const EPI_PDS: [u32; 2] = [1, 2];

/// Upstream: `exl3_block_exl3.zig:51  pub fn epiSymbol`.
pub fn epi_symbol(kind: EpiKind, pd: u32, lo: u32, hi: u32) -> String {
    format!("dsv41_x3ld_epi_{}_{pd}_{lo}_{hi}", kind.tag())
}

/// Upstream: `exl3_block_exl3.zig:55  pub fn pfSymbol`.
pub fn pf_symbol(nt: u32, mtl: u32, lo: u32, hi: u32) -> String {
    format!("_ZN10dsv41_x3pf9pf_kernelILi2ELi{nt}ELi{mtl}ELi{lo}ELi{hi}EEEv{TAIL16}")
}

/// Upstream: `exl3_block_exl3.zig:59  pub fn groupedSymbol`.
pub fn grouped_symbol(nt: u32, w: u32, pf: u32, lo: u32, hi: u32) -> String {
    format!(
        "_ZN8tf_exl3x14grouped_kernelILi2ELi{nt}ELi{w}ELi{pf}ELi{lo}ELi{hi}EEEv{TAIL16}"
    )
}

/// Upstream: `exl3_block_exl3.zig:63  pub fn dequantSymbol`.
pub fn dequant_symbol(k2: u32) -> String {
    format!("_ZN8tf_exl3x14dequant_kernelILi2ELi{k2}EEEvPKjP6__halfii")
}

/// The grouped experts symbols' helper names (upstream `up_sym`).
pub mod up_sym {
    pub const GROUP: &str = "_ZN15tf_exl3_experts12group_kernelEPKiPiS2_S2_iiii";
    pub const ROT_IN_BF16: &str =
        "_ZN15tf_exl3_experts13rot_in_kernelI13__nv_bfloat16EEvPKT_iPKiPK6__halfS9_PS7_SA_iii";
    pub const ROT_IN_F16: &str =
        "_ZN15tf_exl3_experts13rot_in_kernelI6__halfEEvPKT_iPKiPKS1_S8_PS1_S9_iii";
    pub const GATEUP_EPILOGUE: &str =
        "_ZN15tf_exl3_experts22gateup_epilogue_kernelEPKfPKiPK6__halfS6_S6_PS4_iiiifi";
    pub const DOWN_EPILOGUE: &str =
        "_ZN15tf_exl3_experts20down_epilogue_kernelEPKfPKiPK6__halfPfiiii";
    pub const COMBINE: &str = "_ZN15tf_exl3_experts14combine_kernelEPKfS1_Pfii";
    pub const COMBINE_ADD: &str =
        "_ZN15tf_exl3_experts18combine_add_kernelEPKfS1_S1_P13__nv_bfloat16ii";
    pub const DOWN_COMBINE_F32: &str =
        "_ZN15tf_exl3_experts19down_combine_kernelIfEEvPKfPKiPK6__halfPfS2_PT_iiiii";
    pub const DOWN_COMBINE_BF16: &str =
        "_ZN15tf_exl3_experts19down_combine_kernelI13__nv_bfloat16EEvPKfPKiPK6__halfPfS3_PT_iiiii";
}

pub use crate::exl3_block_x3gm::{
    DN_TILES as dn_tiles, GM_K2S as gm_k2s, GM_SMEM_MAX as gm_smem_max, GU2_CFG as gu2_cfg,
    GU_TILES as gu_tiles, TUNE_DEFAULT as tune_default, V3_DEFAULT as v3_default,
    gm2_dn_symbol, gm2_gu_symbol, gm2_shape, gm2_widths_ok, gm3_symbol,
    gm_check, gm_dequant_symbol, gm_dn_symbol, gm_fits, gm_gu_symbol, gm_k2_index,
    gm_members, gm_smem_bytes, gm_tuned, gm_tuned2,
    PLAN_MAX_EXPERTS as plan_max_experts, plan_passes, V2_DN as v2_dn, V2_GU as v2_gu, V3_VARIANTS as v3_variants, v3_of, GmArgs, GmKind,
    GmShape, TuneRow, V3,
};

/// The grouped call's forward arguments and plan shape.
///
/// Upstream: `exl3_block_exl3.zig:226  const Grouped` (public here).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grouped {
    pub x0: u64,
    pub x1: u64,
    pub tp0: u64,
    pub tp1: u64,
    pub k2_0: u64,
    pub k2_1: u64,
    pub uids: u64,
    pub ucount: u64,
    pub members: u64,
    pub z: u64,
    pub mats: usize,
    pub K: usize,
    pub N: usize,
    pub P: usize,
    pub SK: usize,
    pub slots: usize,
    pub maxm: usize,
    pub nexp: usize,
    pub lo: u32,
    pub hi: u32,
}

/// Why a routed EXL3 launch is refused.
///
/// Upstream: `exl3_block_exl3.zig:259  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unsupported,
    Shape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Unsupported => "unsupported EXL3 expert configuration",
            Error::Shape => "bad EXL3 expert shape",
        })
    }
}

impl std::error::Error for Error {}

/// The chosen config and range index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    pub cfg: usize,
    pub range: usize,
}

/// dsv41_x3ld_grouped_cuda's checks: mul1, even splits, the ring depth a
/// divisor of a warp's k steps.
///
/// Upstream: `exl3_block_exl3.zig:270  pub fn x3ldCheck`.
pub fn x3ld_check(g: Grouped, nt: u32, pd: u32, probe: u32) -> Result<Check, Error> {
    let cfg = cfg_index(&LD_CFGS, [nt, pd]).ok_or(Error::Unsupported)?;
    if probe != 0 && (probe != 3 || cfg >= 2) {
        return Err(Error::Unsupported);
    }
    let range = range_index(g.lo, g.hi).ok_or(Error::Unsupported)?;
    if g.SK == 0 || g.K % (16 * g.SK * 4) != 0 || g.N % (16 * nt as usize) != 0 {
        return Err(Error::Shape);
    }
    let per_warp = g.K / (16 * g.SK * 4);
    if per_warp < pd as usize || per_warp % pd as usize != 0 {
        return Err(Error::Shape);
    }
    Ok(Check { cfg, range })
}

/// dsv41_x3pf_grouped_cuda's checks.
///
/// Upstream: `exl3_block_exl3.zig:281  pub fn x3pfCheck`.
pub fn x3pf_check(g: Grouped, nt: u32, mtl: u32) -> Result<Check, Error> {
    let cfg = cfg_index(&PF_CFGS, [nt, mtl]).ok_or(Error::Unsupported)?;
    let range = range_index(g.lo, g.hi).ok_or(Error::Unsupported)?;
    if g.SK == 0 || g.K % (16 * g.SK * 4) != 0 || g.N % (16 * nt as usize) != 0 {
        return Err(Error::Shape);
    }
    Ok(Check { cfg, range })
}

/// x3ld_epi.cu's Epi (by value): the epilogue's operands, 0 where a kind
/// does not use one.
///
/// Upstream: `exl3_block_exl3.zig:292  pub const Epi`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Epi {
    pub pick: u64,
    pub sv0: u64,
    pub sv1: u64,
    pub sd: u64,
    pub xd: u64,
    pub y: u64,
    pub wts: u64,
    pub out: u64,
    pub ticket: u64,
    pub E: i32,
    pub limit: f32,
    pub act_mode: i32,
}

const _: () = assert!(std::mem::size_of::<Epi>() == 88);
const _: () = assert!(std::mem::offset_of!(Epi, E) == 72);

/// The ticket words a fused launch counts on (gate/up: expert x member tile
/// x 128 columns; down: row x 128 columns).
///
/// Upstream: `exl3_block_exl3.zig:309  pub fn epiTicketWords`.
pub fn epi_ticket_words(g: Grouped, kind: EpiKind) -> usize {
    if kind == EpiKind::Gu {
        g.nexp * g.maxm.div_ceil(16) * (g.N / 128)
    } else {
        (g.P / g.slots) * (g.N / 128)
    }
}

/// The epilogue check's indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpiCheck {
    pub pd: usize,
    pub range: usize,
}

/// TF_DSV41_X3LD_EPI's checks: x3ld's at nt 8 and pd 1 / 2, plus the fused
/// tails' shapes (down: one split).
///
/// Upstream: `exl3_block_exl3.zig:314  pub fn x3ldEpiCheck`.
pub fn x3ld_epi_check(g: Grouped, kind: EpiKind, pd: u32) -> Result<EpiCheck, Error> {
    let c = x3ld_check(g, 8, pd, 0)?;
    let pi = EPI_PDS
        .iter()
        .position(|p| *p == pd)
        .ok_or(Error::Unsupported)?;
    if g.N % 128 != 0 || g.slots == 0 || g.slots > 32 || g.P % g.slots != 0 {
        return Err(Error::Shape);
    }
    match kind {
        EpiKind::Gu => {
            if g.mats != 2 {
                return Err(Error::Shape);
            }
        }
        EpiKind::Dn | EpiKind::Dnb => {
            if g.mats != 1 || g.SK != 1 {
                return Err(Error::Shape);
            }
        }
    }
    Ok(EpiCheck {
        pd: pi,
        range: c.range,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exl3_block_exl3.zig:479: ranges as dispatch_ranges and
    /// TF_RANGES pick them.
    #[test]
    fn ranges_as_dispatch_ranges_and_tf_ranges_pick_them() {
        assert_eq!(range_index(8, 8), Some(0));
        assert_eq!(range_index(4, 10), Some(1));
        assert_eq!(range_index(8, 10), Some(1));
        assert_eq!(range_index(4, 12), Some(2));
        assert_eq!(range_index(4, 16), None);
        assert_eq!(range_index(1, 4), None);
        assert_eq!(upstream_range_index(4, 16), 2);
        assert_eq!(ld_symbol(8, 2, 2, 12, 0), format!("_ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi2ELi12ELi0EEEv{TAIL16}"));
        assert_eq!(pf_symbol(4, 4, 2, 10), format!("_ZN10dsv41_x3pf9pf_kernelILi2ELi4ELi4ELi2ELi10EEEv{TAIL16}"));
        assert_eq!(grouped_symbol(8, 4, 1, 2, 16), format!("_ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi1ELi2ELi16EEEv{TAIL16}"));
        assert_eq!(dequant_symbol(10), "_ZN8tf_exl3x14dequant_kernelILi2ELi10EEEvPKjP6__halfii");
        assert_eq!(up_sym::GROUP, "_ZN15tf_exl3_experts12group_kernelEPKiPiS2_S2_iiii");
    }

    /// Mirrors exl3_block_exl3.zig:489: x3ld checks mirror the binding's.
    #[test]
    fn x3ld_checks_mirror_the_bindings() {
        let g = Grouped {
            x0: 0,
            x1: 0,
            tp0: 0,
            tp1: 0,
            k2_0: 0,
            k2_1: 0,
            uids: 0,
            ucount: 0,
            members: 0,
            z: 0,
            mats: 2,
            K: 4096,
            N: 1024,
            P: 64,
            SK: 1,
            slots: 8,
            maxm: 64,
            nexp: 64,
            lo: 4,
            hi: 12,
        };
        let c = x3ld_check(g, 8, 2, 0).expect("check");
        assert_eq!(c.cfg, 1);
        assert_eq!(c.range, 2);
        assert_eq!(x3ld_check(g, 4, 2, 3), Err(Error::Unsupported));
        assert_eq!(x3ld_check(g, 4, 1, 0), Err(Error::Unsupported));
        let mut bad = g;
        bad.K = 4096 + 16; // not 16 x SK x 4 warps
        assert_eq!(x3ld_check(bad, 8, 1, 0), Err(Error::Shape));
        bad = g;
        bad.K = 16 * 4 * 3; // three k steps a warp: not a multiple of pd 2
        assert_eq!(x3ld_check(bad, 8, 2, 0), Err(Error::Shape));
        let pf = x3pf_check(g, 4, 4).expect("pf");
        assert_eq!(pf.cfg, 0);
        assert_eq!(pf.range, 2);
        assert_eq!(x3pf_check(g, 4, 2), Err(Error::Unsupported));
    }

    /// Mirrors exl3_block_exl3.zig:504: x3gm v2 shapes and tuning.
    #[test]
    fn x3gm_v2_shapes_and_tuning() {
        // gate/up cfg 0, one input: K2 10's ring cut from 3 to 2 stages keeps two CTAs an SM; the widest width sets SMEM
        let s = gm2_shape(2, 1, gu_tiles[0]);
        assert_eq!(s.threads, 256);
        assert!(2 * (s.smem as usize + 1536) <= 102400);
        assert_eq!(gm_tuned2(None, None, true), [0, 0]);
        assert_eq!(gm_tuned2(Some(3), Some(2), false), [1, 0]);
        assert!(gm2_widths_ok(&[3, 10, 6]));
        assert!(!gm2_widths_ok(&[2, 6]));
    }

    /// Mirrors exl3_block_exl3.zig:515: x3gm v2 at GU2 (TF_DSV41_GM_GU2,
    /// x3gm3.cu's instance): 512 threads, every width's ring in sm_121's
    /// opt-in memory.
    #[test]
    fn x3gm_v2_at_gu2_tf_dsv41_gm_gu2_x3gm3_cus_instance_512_threads_every_widths_ring_in_sm_121s_opt_in_memory() {
        let s = gm2_shape(2, 2, gu_tiles[gu2_cfg]);
        assert_eq!(s.threads, 512);
        assert!(s.smem > 0 && s.smem as usize + 4 * 8 * gu_tiles[gu2_cfg][1] as usize + 4 <= gm_smem_max);
        assert_eq!(
            gm2_gu_symbol(2, gu2_cfg),
            "_ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE"
        );
    }

    /// Mirrors exl3_block_exl3.zig:522: x3gm shapes, fits and tuning as the
    /// reference tuner.
    #[test]
    fn x3gm_shapes_fits_and_tuning_as_the_reference_tuner() {
        // G6 gate/up cfg 0 at K2 6, one input: 3 x (64 x 64 x 2 + 2 x 4 x 8 x 24 x 4) = 49,152 + 4,608 ... (smem_bytes)
        let s = GmShape::of(2, 1, 6, gu_tiles[0]);
        assert_eq!(s.threads, 256);
        assert_eq!(
            s.smem,
            3 * (64 * 64 * 2 + 2 * 4 * 8 * 24 * 4)
        );
        assert!(gm_fits(GmKind::Gu, 0, 10, 1));
        assert!(!gm_fits(GmKind::Gu, 3, 10, 2));
        assert_eq!(gm_members(GmKind::Dn, 2), 128);
        // 2,048 rows x 6 slots over 384 experts (32 members): G6's (0 / 1, 0)
        assert_eq!(
            gm_tuned(&tune_default, None, None, 2048, 6, 384, true, 6, 6),
            [0, 0]
        );
        assert_eq!(
            gm_tuned(&tune_default, None, None, 2048, 6, 384, false, 6, 6),
            [1, 0]
        );
        // 4,096 rows (64 members): the 4K entry, cfg 3 / 2 when it fits the width
        assert_eq!(
            gm_tuned(&tune_default, None, None, 4096, 6, 384, true, 6, 6),
            [3, 2]
        );
        assert_eq!(
            gm_tuned(&tune_default, None, None, 4096, 6, 384, false, 6, 6),
            [2, 2]
        );
        assert_eq!(
            gm_tuned(&tune_default, Some(5), Some(4), 4096, 6, 384, false, 6, 6),
            [5, 4]
        );
    }

    /// Mirrors exl3_block_exl3.zig:539: x3ld_epi checks.
    #[test]
    fn x3ld_epi_checks() {
        let g = Grouped {
            x0: 0,
            x1: 0,
            tp0: 0,
            tp1: 0,
            k2_0: 0,
            k2_1: 0,
            uids: 0,
            ucount: 0,
            members: 0,
            z: 0,
            mats: 2,
            K: 5120,
            N: 1152,
            P: 28,
            SK: 4,
            slots: 7,
            maxm: 4,
            nexp: 28,
            lo: 4,
            hi: 10,
        };
        x3ld_epi_check(g, EpiKind::Gu, 1).expect("gu");
        assert_eq!(x3ld_epi_check(g, EpiKind::Dn, 1), Err(Error::Shape));
        let mut d = g;
        d.mats = 1;
        d.K = 1152;
        d.N = 5120;
        d.SK = 1;
        x3ld_epi_check(d, EpiKind::Dnb, 1).expect("dnb");
        assert_eq!(epi_ticket_words(d, EpiKind::Dn), 4 * 40);
        assert_eq!(epi_ticket_words(g, EpiKind::Gu), 28 * 9);
        assert_eq!(epi_symbol(EpiKind::Dnb, 2, 2, 10), "dsv41_x3ld_epi_dnb_2_2_10");
    }

    /// Port-added: the epilogue ABI keeps its pinned size/offset and the
    /// default table sizing helpers follow the upstream tables.
    #[test]
    fn port_added_epi_layout_and_helpers() {
        assert_eq!(std::mem::size_of::<Epi>(), 88);
        assert_eq!(std::mem::offset_of!(Epi, E), 72);
        assert_eq!(epi_symbol(EpiKind::Gu, 1, 2, 12), "dsv41_x3ld_epi_gu_1_2_12");
        assert_eq!(gm_k2_index(10), Some(6));
        assert_eq!(gm_members(GmKind::Gu, 0), 64);
    }
}
