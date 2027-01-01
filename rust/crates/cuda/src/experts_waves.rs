//! NVFP4 experts' decode form in equal waves, or two warps a unit when every
//! half unit fits the grid: the host selection slice of
//! `zig/src/cuda/experts_waves.zig` (86 lines).
//!
//! The symbols, `pick` threshold and `decodeWarps` environment parsing are
//! pure host state; `run`/`entry` launch geometry and argument packing stay
//! with the unported CUDA experts runtime.

/// nvfp4_expert_waves<2, 2, 4> (SwiGLU gate-up), <1, 0, 4> (fp32 down),
/// nvfp4_expert_half<2, 2, 4>: fns 4, 5, 6.
///
/// Upstream: `experts_waves.zig:13  pub const symbols`.
pub const SYMBOLS: [&str; 3] = [
    "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
    "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
    "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
];

/// The first wave entry's index in `Nvfp4Experts.fns`.
///
/// Upstream: `experts_waves.zig:19  const first`.
pub const FIRST: usize = 4;

/// The entry: half while its units fit `half` warps, waves past one wave of
/// the classic kernel's `classic`, else `None`.
///
/// Upstream: `experts_waves.zig:22  pub fn pick`.
#[must_use]
pub fn pick(gate: bool, items: usize, nb: usize, half: usize, classic: usize) -> Option<usize> {
    if gate && 2 * items * nb <= half {
        return Some(FIRST + 2);
    }
    if items * nb <= classic {
        return None;
    }
    Some(FIRST + usize::from(!gate))
}

/// Refusal of an explicit `TF_NVFP4_DECODE_WARPS` value.
///
/// Upstream: `experts.zig:382  error.BadExpertWarps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadExpertWarps;

impl std::fmt::Display for BadExpertWarps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadExpertWarps")
    }
}

impl std::error::Error for BadExpertWarps {}

/// The NVFP4 decode warps a `TF_NVFP4_DECODE_WARPS` text selects: `1`, `4`,
/// or the default 4 when unset; every other value is refused.
///
/// Upstream: `experts.zig:382  pub fn decodeWarps`. The Zig side reads the
/// environment through `environment.parse` (words `"1"`/`"4"`, no blank
/// default); this host helper takes the raw text so tests stay deterministic.
///
/// # Errors
/// [`BadExpertWarps`] for any value other than the two accepted words.
pub fn decode_warps(value: Option<&str>) -> Result<usize, BadExpertWarps> {
    let Some(raw) = value else {
        return Ok(4);
    };
    match raw.trim() {
        "1" => Ok(1),
        "4" => Ok(4),
        _ => Err(BadExpertWarps),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `experts_waves.zig:60` "two warps a unit only while every half
    /// unit fits the resident warps".
    #[test]
    fn two_warps_a_unit_only_while_every_half_unit_fits_the_resident_warps() {
        // Flash Next gate-up on GB10: 20 column blocks, 768 resident warps; one
        // row's 11 items fit, two rows' 23 do not.
        assert_eq!(pick(true, 19, 20, 768, 768), Some(6));
        assert_eq!(pick(true, 46, 20, 768, 768), Some(4));
        assert_eq!(pick(false, 11, 80, 768, 768), Some(5));
        // one wave and no half fit: the classic kernel (rows 2 and 3 of Flash
        // Next: 23 and 35 items of 20 blocks).
        assert_eq!(pick(true, 23, 20, 768, 768), None);
        assert_eq!(pick(true, 35, 20, 768, 768), None);
        assert_eq!(pick(false, 1, 1, 768, 768), None);
    }

    /// Mirrors `experts_waves.zig:71` "the one-wave test uses the replaced
    /// classic kernel's resident warps, not the half kernel's".
    #[test]
    fn the_one_wave_test_uses_the_classic_kernels_resident_warps() {
        // 1 warp: four-row gate-up's 780 units fit half's ~1,000 warps but not
        // classic's 768, so waves, not classic.
        assert_eq!(pick(true, 39, 20, 1000, 768), Some(4));
        // 4 warps: one-row down's 880 units pass half's 768 warps but fit one
        // wave of a classic down holding 960.
        assert_eq!(pick(false, 11, 80, 768, 960), None);
        // the half test reads half's warps alone: 760 half units fit 768, 800
        // do not and one classic wave holds them.
        assert_eq!(pick(true, 19, 20, 768, 960), Some(6));
        assert_eq!(pick(true, 20, 20, 768, 960), None);
    }

    /// Mirrors `experts_waves.zig:81` "NVFP4 decode CTA geometry is explicit,
    /// bounded and defaults to four warps".
    #[test]
    fn nvfp4_decode_cta_geometry_defaults_to_four_warps_and_refuses_others() {
        assert_eq!(decode_warps(None), Ok(4));
        assert_eq!(decode_warps(Some("1")), Ok(1));
        assert_eq!(decode_warps(Some("4")), Ok(4));
        for v in ["0", "2", "8", "", "garbage"] {
            assert_eq!(decode_warps(Some(v)), Err(BadExpertWarps), "{v:?}");
        }
    }
}
