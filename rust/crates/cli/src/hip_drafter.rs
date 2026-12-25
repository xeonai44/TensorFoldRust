//! --drafter on the HIP host: its refusals before any load, and the family's DFlash2 drafter behind Drafted.
//!
//! Port of `zig/src/native/hip_drafter.zig` (252 lines): the pure refusal,
//! selection and serving-line rules. The live `Drafted` wrapper attachment
//! (`attach`/`release`) rides the HIP family backends, which are not ported
//! in this slice; its two device tests are skipped precisely (see the test
//! module).

use crate::hip_families::{HipFamily, Offer};
use tensorfold_engine::open::Open;
use tensorfold_engine::{DraftNamed, DraftSources};

/// Why --drafter cannot run under tensor parallelism: the drafter and its taps live on one rank.
///
/// Upstream: `hip_drafter.zig:11  const tp_refusal`.
pub const TP_REFUSAL: &str = "--drafter with --tp {d}: the HIP engine runs its DFlash2 drafter on one rank; serve with --tp 1, or without --drafter";

/// Why --drafter-bits 0 is refused: the HIP drafter quantizes its weights to 4 bits.
///
/// Upstream: `hip_drafter.zig:13  const bits_refusal`.
pub const BITS_REFUSAL: &str = "--drafter-bits {d}: the HIP engine runs the DFlash2 drafter at 4 bits; serve with --drafter-bits 4";

/// Why the group cannot take --drafter, on every rank before any load: the drafter runs on one rank at 4 bits.
///
/// Upstream: `hip_drafter.zig:16  pub fn groupRefusal`.
#[must_use]
pub fn group_refusal(o: &Open<'_>) -> Option<String> {
    o.drafter?;
    if o.tp > 1 {
        return Some(TP_REFUSAL.replace("{d}", &o.tp.to_string()));
    }
    if o.drafter_bits != 4 {
        return Some(BITS_REFUSAL.replace("{d}", &o.drafter_bits.to_string()));
    }
    None
}

/// Why a HIP family without a DFlash2 drafter refuses --drafter.
///
/// Upstream: `hip_drafter.zig:25  fn familyRefusal`.
fn family_refusal<F: HipFamily>() -> String {
    let what = match F::MODEL_TYPE {
        Some(m) => format!("{m} checkpoints load"),
        None => "this family loads".into(),
    };
    format!("--drafter: {what} no DFlash2 drafter on HIP; serve without --drafter")
}

/// The family's refusal of --drafter before it loads: every family but one that declares `takes_drafter`.
///
/// Upstream: `hip_drafter.zig:31  fn refused`.
#[must_use]
pub fn refused<F: HipFamily>(o: &Open<'_>) -> Option<String> {
    if o.drafter.is_some() && !F::TAKES_DRAFTER {
        return Some(family_refusal::<F>());
    }
    None
}

/// The family's refusals before it loads or joins a group (hip_families.zig), then its refusal of --drafter.
///
/// Upstream: `hip_drafter.zig:37  pub fn flagRefused`.
#[must_use]
pub fn flag_refused<F: HipFamily>(o: &Open<'_>) -> Option<String> {
    crate::hip_families::refused::<F>(o).or_else(|| refused::<F>(o))
}

/// The drafter the family loads: --drafter's, none under --no-drafts, which serves the target alone (as on CUDA).
///
/// Upstream: `hip_drafter.zig:42  pub fn drafterOf`.
#[must_use]
pub fn drafter_of<'a>(o: &Open<'a>) -> Option<&'a str> {
    if o.drafts { o.drafter } else { None }
}

/// The serving line's drafter: the DFlash2 drafter --drafter attached, by the name it was given (as on CUDA).
///
/// Upstream: `hip_drafter.zig:47  pub fn draftSources`.
#[must_use]
pub fn draft_sources(o: &Open<'_>, drafted: bool) -> DraftSources {
    if !drafted {
        return DraftSources::default();
    }
    DraftSources {
        drafter: Some(DraftNamed {
            kind: "DFlash2".into(),
            name: o.drafter_name.or(o.drafter).unwrap_or("").into(),
        }),
        ..Default::default()
    }
}

/// What the host serves: the family's backend and facts as it loaded them, or behind Drafted over its drafter.
///
/// Upstream: `hip_drafter.zig:54  pub const Served`.
#[derive(Clone, Debug, Default)]
pub struct Served {
    /// Whether the lane core's `Drafted` wrapper stands over the family's backend (upstream's `drafted != null`).
    pub drafted: bool,
    /// The loaded family's serving offer, when it carries one.
    pub offer: Offer,
}

/// `loaded` behind Drafted when it loaded a drafter; the port keeps the attachment seam
/// documented as a gap (the HIP family backend wrappers are not part of this host slice).
///
/// Upstream: `hip_drafter.zig:63  pub fn attach`.
#[must_use]
pub fn served_as_loaded(drafter_loaded: bool, offer: Offer) -> Served {
    Served { drafted: drafter_loaded, offer }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn open<'a>(model_type: &'a str) -> Open<'a> {
        Open::new(std::path::Path::new("d"), model_type)
    }

    /// Upstream: `hip_drafter.zig` "--drafter with --tp > 1 is refused by name, on rank 0 and on the ranks that follow it".
    #[test]
    fn drafter_with_tp_gt_1_is_refused_by_name_on_rank_0_and_on_the_ranks_that_follow_it() {
        let mut group = open("qwen3_5");
        group.drafter = Some("/models/drafter");
        group.tp = 2;
        group.master = "node0";
        let tp = "--drafter with --tp 2: the HIP engine runs its DFlash2 drafter on one rank; serve with --tp 1, or without --drafter";
        assert_eq!(group_refusal(&group).as_deref(), Some(tp));
        let mut follower = group;
        follower.rank = 1;
        assert_eq!(group_refusal(&follower).as_deref(), Some(tp));
    }

    /// Upstream: `hip_drafter.zig` "--drafter passes the group check on one rank at 4 bits; --drafter-bits 0 is refused; no --drafter, nothing".
    #[test]
    fn drafter_passes_the_group_check_on_one_rank_at_4_bits_bits_0_is_refused_no_drafter_nothing() {
        let mut drafted = open("qwen3_5");
        drafted.drafter = Some("/models/drafter");
        assert!(group_refusal(&drafted).is_none());
        let mut bf16 = open("qwen3_5");
        bf16.drafter = Some("/models/drafter");
        bf16.drafter_bits = 0;
        let bits = "--drafter-bits 0: the HIP engine runs the DFlash2 drafter at 4 bits; serve with --drafter-bits 4";
        assert_eq!(group_refusal(&bf16).as_deref(), Some(bits));
        let mut no_drafter = open("qwen3_5");
        no_drafter.tp = 2;
        no_drafter.drafter_bits = 0;
        assert!(group_refusal(&no_drafter).is_none());
    }

    /// Upstream: `hip_drafter.zig` "--drafter loads on the dense qwen3_5 family; every other HIP family refuses it by name before it loads".
    #[test]
    fn drafter_loads_on_the_dense_qwen35_family_every_other_hip_family_refuses_it_by_name_before_it_loads() {
        let mut drafted = open("qwen3_5");
        drafted.drafter = Some("/models/drafter");
        assert!(refused::<Qwen35Native>(&drafted).is_none());
        assert_eq!(
            refused::<Qwen35Moe>(&drafted).as_deref(),
            Some("--drafter: qwen3_5_moe checkpoints load no DFlash2 drafter on HIP; serve without --drafter")
        );
        assert_eq!(
            refused::<FlashNextNative>(&drafted).as_deref(),
            Some("--drafter: qwen4_exp checkpoints load no DFlash2 drafter on HIP; serve without --drafter")
        );
        assert_eq!(
            refused::<NemotronNative>(&drafted).as_deref(),
            Some("--drafter: nemotron_h checkpoints load no DFlash2 drafter on HIP; serve without --drafter")
        );
        let plain = open("m");
        assert!(refused::<Qwen35Native>(&plain).is_none());
        assert!(refused::<Qwen35Moe>(&plain).is_none());
        assert!(refused::<FlashNextNative>(&plain).is_none());
        assert!(refused::<NemotronNative>(&plain).is_none());
    }

    /// Upstream: `hip_drafter.zig` "a plain serve and --no-drafts with --drafter load no drafter and serve as loaded; --drafter loads its own".
    #[test]
    fn a_plain_serve_and_no_drafts_with_drafter_load_no_drafter_and_serve_as_loaded_drafter_loads_its_own() {
        let plain = open("qwen3_5");
        assert_eq!(drafter_of(&plain), None);
        let mut serial = open("qwen3_5");
        serial.drafter = Some("/models/drafter");
        serial.drafts = false;
        assert_eq!(drafter_of(&serial), None);
        assert!(refused::<Qwen35Native>(&serial).is_none());
        let mut drafted = open("qwen3_5");
        drafted.drafter = Some("/models/drafter");
        assert_eq!(drafter_of(&drafted), Some("/models/drafter"));
        for drafter_loaded in [false, true] {
            let served = served_as_loaded(drafter_loaded, Offer::default());
            assert_eq!(served.drafted, drafter_loaded);
        }
        // Upstream's wrapper attachment (`attach`/`release`) is the skipped device walk:
        // it needs the HIP family backend vtable, which is not part of this host slice.
    }

    /// Upstream: `hip_drafter.zig` "draft sources: HIP names the DFlash2 drafter --drafter attached; without one the line is unchanged".
    #[test]
    fn draft_sources_hip_names_the_dflash2_drafter_attached_without_one_the_line_is_unchanged() {
        let plain = open("qwen3_5");
        assert_eq!(draft_sources(&plain, false).drafter, None);
        let mut named = open("qwen3_5");
        named.drafter = Some("/cache/drafter");
        assert_eq!(draft_sources(&named, false).drafter, None);
        let shown = draft_sources(&named, true).drafter.unwrap();
        assert_eq!(shown.kind, "DFlash2");
        assert_eq!(shown.name, "/cache/drafter");
        named.drafter_name = Some("z-lab/Qwen3.8-27B-DFlash2");
        let given = draft_sources(&named, true).drafter.unwrap();
        assert_eq!(given.name, "z-lab/Qwen3.8-27B-DFlash2");
    }
}
