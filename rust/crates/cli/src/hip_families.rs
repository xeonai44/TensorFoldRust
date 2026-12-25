//! What the HIP host reads from a family's namespace and its Loaded: names, refusals and its offer.
//!
//! Port of `zig/src/native/hip_families.zig` (136 lines). Zig's
//! `@hasDecl` comptime reflection becomes [`HipFamily`]'s associated constants;
//! `Offer` is the observable subset of upstream `hip_serve.offer` that these
//! rules read.

use tensorfold_engine::open::{Family, Open};

/// The offer fields `hip_families` reads (upstream `hip_serve.Offer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offer {
    pub text_generation: bool,
    pub warm_turns: bool,
    pub policy: Option<&'static str>,
    pub readouts: Option<Readouts>,
    pub vision: bool,
    pub cache: bool,
}

/// Upstream `lanes.readout.Info`'s shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Readouts {
    pub max_rows: u32,
    pub max_questions: u32,
    pub max_options: u32,
}

/// A family's namespace declarations (upstream `comptime F`).
pub trait HipFamily {
    const MODEL_TYPE: Option<&'static str> = None;
    const FORMATS: &'static [&'static str];
    const TAKES_DRAFTER: bool = false;
    const ALSO_MODEL_TYPES: &'static [&'static str] = &[];
    const RAW_TEXT: bool = true;
    const DECISION_FORMATS: &'static [&'static str] = &[];
    const SLIDE_REFUSAL: Option<&'static str> = None;
    const CONFIDENCE_REFUSAL: Option<&'static str> = None;
    const MTP_CONFIDENCE_RDNA3_5: Option<f64> = None;
    const MTP_MAX_DRAFTS: Option<u32> = None;
    /// A family whose products include gfx12's WMMA tiles (`matrix_wmma12`).
    const MATRIX_WMMA12: bool = false;
    /// A family that replies with a reasoning block (`reasoning`, default true).
    const REASONING: bool = true;

    /// The family's own refusal, before the shared ones.
    fn refusal(_o: &Open<'_>) -> Option<String> {
        None
    }
}

/// A capability declaration built from a family's constants.
#[derive(Clone, Copy, Debug)]
pub struct FamilyDecl {
    pub model_type: &'static str,
    pub formats: &'static [&'static str],
    pub also_model_types: &'static [&'static str],
    pub raw_text: bool,
    pub decision_formats: &'static [&'static str],
}

impl FamilyDecl {
    /// The declaration of family `F`.
    pub fn of<F: HipFamily>() -> FamilyDecl {
        FamilyDecl {
            model_type: F::MODEL_TYPE.unwrap_or(""),
            formats: F::FORMATS,
            also_model_types: F::ALSO_MODEL_TYPES,
            raw_text: F::RAW_TEXT,
            decision_formats: F::DECISION_FORMATS,
        }
    }
}

/// The offer a loaded engine carries through a trait rather than a duck-typed field.
pub trait Offered {
    fn offer(&self) -> Offer {
        Offer {
            text_generation: true,
            ..Offer::default()
        }
    }
}

/// Whether `F` reads `model_type`: its own, or one of its `also_model_types`.
///
/// Upstream: `hip_families.zig:6  pub fn reads`.
#[must_use]
pub fn reads<F: HipFamily>(model_type: &str) -> bool {
    F::MODEL_TYPE == Some(model_type) || F::ALSO_MODEL_TYPES.contains(&model_type)
}

/// One capability entry per model_type a family reads, aliases after its own, with `raw_text` and `decision_formats`.
///
/// Upstream: `hip_families.zig:15  pub fn list`.
#[must_use]
pub fn list(registry: &[FamilyDecl]) -> Vec<Family> {
    let mut out = Vec::new();
    for d in registry {
        out.push(Family {
            model_type: d.model_type,
            formats: d.formats,
            raw_text: d.raw_text,
            decision_formats: d.decision_formats,
        });
        for &alias in d.also_model_types {
            out.push(Family {
                model_type: alias,
                formats: d.formats,
                raw_text: d.raw_text,
                decision_formats: d.decision_formats,
            });
        }
    }
    out
}

/// Why `F` cannot take these flags, before any load or group join: its own `refusal(o)` first, then the shared ones.
///
/// Upstream: `hip_families.zig:40  pub fn refused`.
#[must_use]
pub fn refused<F: HipFamily>(o: &Open<'_>) -> Option<String> {
    if let Some(why) = F::refusal(o) {
        return Some(why);
    }
    if o.rope_yarn.is_some() {
        return Some(
            "--rope-yarn: the native HIP engine has no YaRN rope; serve without --rope-yarn, or on CUDA"
                .into(),
        );
    }
    if o.slide {
        if let Some(why) = F::SLIDE_REFUSAL {
            return Some(why.into());
        }
    }
    if o.mtp_confidence.is_some() {
        if let Some(why) = F::CONFIDENCE_REFUSAL {
            return Some(why.into());
        }
    }
    None
}

/// A run's MTP floor: the flag, else the family's `mtp_confidence_rdna3_5` on one RDNA 3.5 GPU, else `fallback`.
///
/// Upstream: `hip_families.zig:51  pub fn confidenceFloor`.
#[must_use]
pub fn confidence_floor<F: HipFamily>(
    o: &Open<'_>,
    rdna3_5_alone: bool,
    fallback: f64,
) -> f64 {
    if let Some(c) = o.mtp_confidence {
        return c;
    }
    match F::MTP_CONFIDENCE_RDNA3_5 {
        Some(v) if rdna3_5_alone => v,
        _ => fallback,
    }
}

/// Most `--mtp-drafts` the family's head takes at `tp` ranks: its `mtp_max_drafts` on one rank, else three.
///
/// Upstream: `hip_families.zig:59  pub fn mtpMost`.
#[must_use]
pub fn mtp_most<F: HipFamily>(tp: u32) -> u32 {
    match F::MTP_MAX_DRAFTS {
        Some(n) if tp == 1 => n,
        _ => 3,
    }
}

/// The family's offer, or the empty one (text, the host's defaults) when its Loaded carries none.
///
/// Upstream: `hip_families.zig:64  pub fn offerOf`.
#[must_use]
pub fn offer_of<L: Offered>(loaded: &L) -> Offer {
    loaded.offer()
}

/// Whether the family generates text: its offer says so and it answers no readouts.
///
/// Upstream: `hip_families.zig:69  pub fn generates`.
#[must_use]
pub fn generates(offer: Offer) -> bool {
    offer.text_generation && offer.readouts.is_none()
}

/// --vision asked of a model this family serves without images: it starts text-only and logs so.
///
/// Upstream: `hip_families.zig:74  pub fn textOnly`.
#[must_use]
pub fn text_only(o: &Open<'_>, offer: Offer) -> bool {
    o.vision.is_some() && !offer.vision
}

/// The empty offer used when a Loaded carries none (upstream `.{ .text_generation = true }`).
#[must_use]
pub fn empty_offer() -> Offer {
    Offer {
        text_generation: true,
        ..Offer::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Plain;
    impl HipFamily for Plain {
        const MODEL_TYPE: Option<&'static str> = Some("plain");
        const FORMATS: &'static [&'static str] = &["mlx"];
    }

    struct Aliased;
    impl HipFamily for Aliased {
        const MODEL_TYPE: Option<&'static str> = Some("first");
        const ALSO_MODEL_TYPES: &'static [&'static str] = &["second"];
        const FORMATS: &'static [&'static str] = &["bf16"];
        const DECISION_FORMATS: &'static [&'static str] = &["fp8"];
        const RAW_TEXT: bool = false;

        fn refusal(o: &Open<'_>) -> Option<String> {
            if o.tp > 1 {
                Some("--tp: this family serves one rank".into())
            } else {
                None
            }
        }
    }

    /// Upstream: `hip_families.zig` "a family reads its own model_type and its aliases; the list has one entry each, with raw_text and decisions".
    #[test]
    fn a_family_reads_its_own_model_type_and_its_aliases_the_list_has_one_entry_each_with_raw_text_and_decisions() {
        assert!(reads::<Plain>("plain") && !reads::<Plain>("first"));
        assert!(reads::<Aliased>("first") && reads::<Aliased>("second") && !reads::<Aliased>("plain"));
        let families = list(&[FamilyDecl::of::<Plain>(), FamilyDecl::of::<Aliased>()]);
        assert_eq!(families.len(), 3);
        assert_eq!(families[0].model_type, "plain");
        assert!(families[0].raw_text);
        assert_eq!(families[2].model_type, "second");
        assert_eq!(families[2].formats[0], "bf16");
        assert!(!families[1].raw_text && !families[2].raw_text);
        assert!(families[0].decision_formats.is_empty());
        assert_eq!(families[2].decision_formats[0], "fp8");
    }

    /// Upstream: `hip_families.zig` "a family's own refusal comes first; --vision alone refuses nothing".
    #[test]
    fn a_familys_own_refusal_comes_first_vision_alone_refuses_nothing() {
        let mut many = Open::new(std::path::Path::new("d"), "first");
        many.tp = 2;
        many.rope_yarn = Some(2.0);
        assert_eq!(refused::<Aliased>(&many).as_deref(), Some("--tp: this family serves one rank"));
        assert!(refused::<Plain>(&many).unwrap().starts_with("--rope-yarn"));
        let mut seen = Open::new(std::path::Path::new("d"), "plain");
        seen.vision = Some(tensorfold_engine::VisionOpen::default());
        assert!(refused::<Plain>(&seen).is_none() && refused::<Aliased>(&seen).is_none());
    }

    /// Upstream: `hip_families.zig` "a family that answers readouts generates no text".
    #[test]
    fn a_family_that_answers_readouts_generates_no_text() {
        let on = empty_offer();
        assert!(generates(on) && !generates(Offer { text_generation: false, ..Offer::default() }));
        assert!(!generates(Offer {
            readouts: Some(Readouts { max_rows: 16384, max_questions: 64, max_options: 1024 }),
            ..on
        }));
    }

    /// Upstream: `hip_families.zig` "a Loaded without an offer gives the empty one; --vision with no offered images is text-only".
    #[test]
    fn a_loaded_without_an_offer_gives_the_empty_one_vision_with_no_offered_images_is_text_only() {
        struct Bare {
            #[expect(dead_code)]
            streams: usize,
        }
        impl Offered for Bare {}
        struct Offering;
        impl Offered for Offering {
            fn offer(&self) -> Offer {
                Offer { text_generation: true, warm_turns: true, policy: Some("fixed"), ..Offer::default() }
            }
        }
        let empty = offer_of(&Bare { streams: 1 });
        assert!(!empty.vision && !empty.cache && empty.policy.is_none());
        let warm = offer_of(&Offering);
        assert!(warm.warm_turns);
        assert_eq!(warm.policy, Some("fixed"));
        let mut seen = Open::new(std::path::Path::new("d"), "plain");
        seen.vision = Some(tensorfold_engine::VisionOpen::default());
        assert!(text_only(&seen, empty));
        let plain = Open::new(std::path::Path::new("d"), "plain");
        assert!(!text_only(&plain, empty));
    }

    /// Upstream: `hip_families.zig` "a family takes three MTP drafts unless it declares mtp_max_drafts, and three past one rank".
    #[test]
    fn a_family_takes_three_mtp_drafts_unless_it_declares_mtp_max_drafts_and_three_past_one_rank() {
        struct Deep;
        impl HipFamily for Deep {
            const MODEL_TYPE: Option<&'static str> = Some("deep");
            const FORMATS: &'static [&'static str] = &[];
            const MTP_MAX_DRAFTS: Option<u32> = Some(7);
        }
        assert_eq!(mtp_most::<Plain>(1), 3);
        assert_eq!(mtp_most::<Deep>(1), 7);
        assert_eq!(mtp_most::<Deep>(2), 3);
        assert_eq!(mtp_most::<Plain>(2), 3);
        let o = Open::new(std::path::Path::new("d"), "deep");
        assert_eq!(confidence_floor::<Deep>(&o, true, 0.3), 0.3);
    }
}
