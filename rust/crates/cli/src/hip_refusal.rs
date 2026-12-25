//! The HIP host's pre-load flag admission: group/tensor-parallel flags, the
//! gfx12 matrix gate, cache flags and each family's reasoning/offer policy.
//!
//! Port of `zig/src/native/hip.zig`'s `checkGroup`, `cacheRefused`,
//! `matrixRefused`, `reasoning`, `rdna3_5Alone`, `kv8_refusal` and the pure
//! family-offer tests (lines 40-360). The live device/group/runtime walks
//! (`ready`, `join`, `open`, `follow`, `Host`) ride the HIP runtime layer.

use crate::hip_drafter;
use crate::hip_families::{mtp_most, HipFamily};
use tensorfold_engine::open::Open;
use tensorfold_hip::caps::{Caps, Generation, Matrix};
use tensorfold_hip::policy::{Choice, Policy};

/// Why the HIP engines cannot keep fp8 caches yet: every family's caches stay 16-bit.
///
/// Upstream: `hip.zig:94  const kv8_refusal`.
pub const KV8_REFUSAL: &str =
    "--kv-cache fp8 keeps fp8 caches on CUDA; the HIP engines keep 16-bit caches: serve without it";

/// Whether the run is one RDNA 3.5 GPU serving alone, where a family's measured draft defaults apply.
///
/// Upstream: `hip.zig:51  pub fn rdna3_5Alone`.
#[must_use]
pub fn rdna3_5_alone(caps: Caps, ranks: u32) -> bool {
    caps.generation == Generation::Rdna3_5 && ranks == 1
}

/// The family's `Info.reasoning`: false when it declares `pub const reasoning = false` (no reasoning block).
///
/// Upstream: `hip.zig:241  fn reasoning`.
#[must_use]
pub fn reasoning<F: HipFamily>() -> bool {
    F::REASONING
}

/// Why `matrix=on` cannot run on a GPU of `caps`, or None when its matrix-core tiles exist (gfx11's WMMA).
///
/// Upstream: `hip.zig:56  fn matrixRefused`.
#[must_use]
pub fn matrix_refused<F: HipFamily>(policy: &Policy, caps: Caps) -> Option<&'static str> {
    if policy.matrix != Choice::On {
        return None;
    }
    match caps.matrix {
        Matrix::Wmma11 => None,
        // a family whose products are all BF16 dense ones has gfx12 tiles; the MLX affine tiles have none yet
        Matrix::Wmma12 => {
            if F::MATRIX_WMMA12 {
                None
            } else {
                Some(
                    "the gfx12 matrix-core tiles (RDNA4's WMMA layout) are not implemented yet for this family",
                )
            }
        }
        Matrix::None => Some("this GPU has no matrix cores"),
    }
}

/// The cache flags this backend cannot honour, refused on every rank before a family loads.
///
/// Upstream: `hip.zig:99  fn cacheRefused`.
#[must_use]
pub fn cache_refused(o: &Open<'_>) -> Option<String> {
    if o.loops.is_some() {
        return Some(
            "--loops sets Dory's recurrent passes, served on CUDA: the HIP engines run no looped model"
                .into(),
        );
    }
    if o.kv8 {
        return Some(KV8_REFUSAL.into());
    }
    None
}

/// The tensor-parallel flags as the Python ROCm server checks them, and the flags this engine cannot take.
///
/// Upstream: `hip.zig:61  pub fn checkGroup`.
///
/// # Errors
/// The refusal message written into upstream's `problem` out-parameter.
pub fn check_group<F: HipFamily>(o: &Open<'_>) -> Result<(), String> {
    let refuse = |message: String| Err(message);
    if let Some(why) = hip_drafter::group_refusal(o) {
        return refuse(why);
    }
    if o.tp != 1 && o.tp != 2 && o.tp != 4 && o.tp != 8 {
        return refuse(format!(
            "--tp {} is not a supported ROCm world size; choose 1, 2, 4 or 8",
            o.tp
        ));
    }
    if o.tp > 1 && o.master.is_empty() {
        return refuse(
            "--tp > 1 needs --master: rank 0's address on the link between the machines".into(),
        );
    }
    // the two-Mac engines take their ranks from --speed-up's settings file; this engine takes them from --tp
    if o.speed_up.is_some() {
        return refuse(
            "--speed-up is the two-Mac engines' rank settings; the HIP engine takes its ranks from --tp"
                .into(),
        );
    }
    if o.tp == 1 && o.rank != 0 {
        return refuse("--rank must be 0 when --tp 1".into());
    }
    if o.rank >= o.tp {
        return refuse(format!("--rank {} not in [0, --tp {})", o.rank, o.tp));
    }
    if let Some(n) = o.keep {
        if n < 0 {
            return refuse("--checkpoint-slots must be 0 or more".into());
        }
    }
    if let Some(n) = o.mtp_drafts {
        if n > mtp_most::<F>(o.tp) {
            return refuse(format!(
                "--mtp-drafts {n}: the HIP engine drafts at most {}{}",
                mtp_most::<F>(o.tp),
                if mtp_most::<F>(o.tp) < mtp_most::<F>(1) {
                    " with --tp above 1"
                } else {
                    ""
                }
            ));
        }
    }
    if let Some(c) = o.mtp_confidence {
        if !(0.0..=1.0).contains(&c) {
            return refuse("--mtp-confidence must be from 0 to 1".into());
        }
    }
    if let Some(g) = o.prompt_cache_gib {
        if g < 0.0 {
            return refuse("--prompt-cache-gib must be 0 or more".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_drafter::flag_refused;
    use std::path::Path;

    struct Qwen35Native;
    impl HipFamily for Qwen35Native {
        const MODEL_TYPE: Option<&'static str> = Some("qwen3_5");
        const FORMATS: &'static [&'static str] = &[];
        const TAKES_DRAFTER: bool = true;
    }
    struct Qwen35Moe;
    impl HipFamily for Qwen35Moe {
        const MODEL_TYPE: Option<&'static str> = Some("qwen3_5_moe");
        const FORMATS: &'static [&'static str] = &[];
    }
    struct FlashNextNative;
    impl HipFamily for FlashNextNative {
        const MODEL_TYPE: Option<&'static str> = Some("qwen4_exp");
        const FORMATS: &'static [&'static str] = &[];
    }
    struct NemotronNative;
    impl HipFamily for NemotronNative {
        const MODEL_TYPE: Option<&'static str> = Some("nemotron_h");
        const FORMATS: &'static [&'static str] = &[];
    }
    struct Qwen3Native;
    impl HipFamily for Qwen3Native {
        const MODEL_TYPE: Option<&'static str> = Some("qwen3");
        const FORMATS: &'static [&'static str] = &[];
        const MATRIX_WMMA12: bool = true;
        const REASONING: bool = false;
    }

    fn open<'a>(model_type: &'a str) -> Open<'a> {
        Open::new(Path::new("d"), model_type)
    }

    /// Upstream: `hip.zig` "a HIP family declares replies without reasoning with `pub const reasoning = false`; others keep the default".
    #[test]
    fn a_hip_family_declares_replies_without_reasoning_with_pub_const_reasoning_false_others_keep_the_default() {
        struct Defaulted;
        impl HipFamily for Defaulted {
            const FORMATS: &'static [&'static str] = &[];
        }
        struct NoReason;
        impl HipFamily for NoReason {
            const FORMATS: &'static [&'static str] = &[];
            const REASONING: bool = false;
        }
        assert!(reasoning::<Defaulted>());
        assert!(!reasoning::<NoReason>());
        assert!(!reasoning::<Qwen3Native>());
    }

    /// Upstream: `hip.zig` "the group flags: one rank source, a supported world, a master past one rank, a rank inside the world".
    #[test]
    fn the_group_flags_one_rank_source_a_supported_world_a_master_past_one_rank_a_rank_inside_the_world() {
        let base = open("qwen3_5");
        assert!(check_group::<Qwen35Native>(&base).is_ok());
        let mut two = base.clone();
        two.tp = 2;
        two.master = "node0";
        assert!(check_group::<Qwen35Native>(&two).is_ok());
        let mut speed = base.clone();
        speed.speed_up = Some("settings.json");
        let why = check_group::<Qwen35Native>(&speed).unwrap_err();
        assert!(why.contains("--speed-up"));
        speed.tp = 2;
        speed.master = "node0";
        assert!(check_group::<Qwen35Native>(&speed).is_err());
        let mut three = two.clone();
        three.tp = 3;
        assert!(check_group::<Qwen35Native>(&three).is_err());
        let mut lone = two.clone();
        lone.master = "";
        assert!(check_group::<Qwen35Native>(&lone).is_err());
        let mut outside = two.clone();
        outside.rank = 2;
        assert!(check_group::<Qwen35Native>(&outside).is_err());
    }

    /// Upstream: `hip.zig` "--drafter on qwen3_5 passes the group check on one rank; a group, another family, and --mtp-drafts past three are refused".
    #[test]
    fn drafter_on_qwen35_passes_the_group_check_on_one_rank_a_group_another_family_and_mtp_drafts_past_three_are_refused() {
        let mut drafted = open("qwen3_5");
        drafted.drafter = Some("/models/drafter");
        assert!(flag_refused::<Qwen35Native>(&drafted).is_none());
        assert!(flag_refused::<Qwen35Moe>(&drafted).is_some());
        assert!(check_group::<Qwen35Native>(&drafted).is_ok());
        let mut follower = drafted.clone();
        follower.tp = 2;
        follower.rank = 1;
        follower.master = "node0";
        let why = check_group::<Qwen35Native>(&follower).unwrap_err();
        assert!(why.starts_with("--drafter with --tp 2:"));
        let mut o = open("qwen4_exp");
        o.mtp_drafts = Some(3);
        assert!(check_group::<FlashNextNative>(&o).is_ok());
        o.mtp_drafts = Some(4);
        assert_eq!(
            check_group::<FlashNextNative>(&o).unwrap_err(),
            "--mtp-drafts 4: the HIP engine drafts at most 3"
        );
    }

    /// Upstream: `hip.zig` "--kv-cache fp8 is refused by name on HIP; bf16 caches are not".
    #[test]
    fn kv_cache_fp8_is_refused_by_name_on_hip_bf16_caches_are_not() {
        let mut fp8 = open("qwen3_5");
        fp8.kv8 = true;
        assert_eq!(cache_refused(&fp8).as_deref(), Some(KV8_REFUSAL));
        assert!(cache_refused(&open("qwen3_5")).is_none());
        let mut loops = open("qwen3_5");
        loops.loops = Some(2);
        assert!(cache_refused(&loops).unwrap().starts_with("--loops sets Dory's"));
    }

    /// Upstream: `hip.zig` "matrix=on runs only where the matrix-core tiles exist; auto runs everywhere".
    #[test]
    fn matrix_on_runs_only_where_the_matrix_core_tiles_exist_auto_runs_everywhere() {
        let mut on = Policy::default();
        on.apply("matrix=on").expect("matrix=on");
        let caps = |name: &str| Caps::of(name).expect(name);
        assert!(matrix_refused::<Qwen35Native>(&on, caps("gfx1100")).is_none());
        assert!(matrix_refused::<Qwen35Native>(&on, caps("gfx1151")).is_none());
        assert!(
            matrix_refused::<Qwen35Native>(&on, caps("gfx1201"))
                .unwrap()
                .contains("not implemented")
        );
        // the families on MLX affine tiles keep the gfx12 refusal; qwen3's BF16 dense products have the WMMA tile
        for r in [
            matrix_refused::<Qwen35Native>(&on, caps("gfx1201")),
            matrix_refused::<Qwen35Moe>(&on, caps("gfx1201")),
            matrix_refused::<FlashNextNative>(&on, caps("gfx1201")),
            matrix_refused::<NemotronNative>(&on, caps("gfx1201")),
        ] {
            assert!(r.is_some());
        }
        assert!(matrix_refused::<Qwen3Native>(&on, caps("gfx1201")).is_none());
        assert!(matrix_refused::<Qwen3Native>(&on, caps("gfx1030")).is_some());
        assert!(matrix_refused::<Qwen35Native>(&on, caps("gfx1100")).is_none());
        assert!(matrix_refused::<Qwen3Native>(&on, caps("gfx1100")).is_none());
        assert!(matrix_refused::<Qwen35Native>(&on, caps("gfx1030")).is_some());
        let auto = Policy::default();
        for name in ["gfx1030", "gfx1100", "gfx1151", "gfx1200", "gfx1201"] {
            assert!(matrix_refused::<Qwen35Native>(&auto, caps(name)).is_none());
        }
    }

    /// Port-added: `rdna3_5_alone` applies only on one RDNA 3.5 GPU and never on another generation or rank count.
    #[test]
    fn port_added_rdna3_5_alone_is_one_rdna3_5_gpu_only() {
        assert!(rdna3_5_alone(Caps::of("gfx1151").unwrap(), 1));
        assert!(!rdna3_5_alone(Caps::of("gfx1151").unwrap(), 2));
        assert!(!rdna3_5_alone(Caps::of("gfx1100").unwrap(), 1));
        assert!(!rdna3_5_alone(Caps::of("gfx1201").unwrap(), 1));
    }
}
