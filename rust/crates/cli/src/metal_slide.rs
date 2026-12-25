//! Per-family Metal learner registration: which families declare a learner and
//! therefore take `--slide` on Macs.
//!
//! Port of `zig/src/native/metal_slide.zig` (87 lines): `supported`,
//! `Registry.supports` and the pure registration shape. The adapter ownership,
//! `init` and mixed-width `slideWidths` admission ride the Metal/Living
//! runtime layer (`living::widths::other` holds the width comparison).

/// A family's Metal learner declarations (`@hasDecl` in the Zig comptime).
pub trait SlideFamily {
    const MODEL_TYPE: &'static str;
    const HAS_SLIDE: bool = false;
    const HAS_LEARN_MODEL: bool = false;
    const HAS_LINKED: bool = false;
}

/// A learner supplies all three declarations, just as the CUDA family registration does.
///
/// Upstream: `metal_slide.zig:10  pub fn supported`.
#[must_use]
pub fn supported<F: SlideFamily>() -> bool {
    F::HAS_SLIDE && F::HAS_LEARN_MODEL && F::HAS_LINKED
}

/// The families' model types that declare a learner: a model-name allowlist
/// is never read.
///
/// Upstream: `metal_slide.zig:17  pub fn Registry`.
#[must_use]
pub fn supports<F: SlideFamily>(model_type: &str) -> bool {
    F::MODEL_TYPE == model_type && supported::<F>()
}

/// Whether `--slide` reaches a registered learner for `model_type`, from the
/// family declarations in `modules`.
#[must_use]
pub fn registry_supports(model_type: &str, modules: &[(&str, bool)]) -> bool {
    modules
        .iter()
        .any(|(name, learner)| *name == model_type && *learner)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal_slide.zig` "Metal learner: a family's declarations register it, without a model-name allowlist".
    #[test]
    fn metal_learner_a_familys_declarations_register_it_without_a_model_name_allowlist() {
        struct Missing;
        impl SlideFamily for Missing {
            const MODEL_TYPE: &'static str = "missing";
        }
        struct Learns;
        impl SlideFamily for Learns {
            const MODEL_TYPE: &'static str = "future";
            const HAS_SLIDE: bool = true;
            const HAS_LEARN_MODEL: bool = true;
            const HAS_LINKED: bool = true;
        }
        assert!(!supported::<Missing>());
        assert!(supported::<Learns>());
        let modules = [("missing", supported::<Missing>()), ("future", supported::<Learns>())];
        assert!(!registry_supports("missing", &modules));
        assert!(!registry_supports("unknown", &modules));
        assert!(registry_supports("future", &modules));
        assert!(supports::<Learns>("future"));
        assert!(!supports::<Learns>("missing"));
    }

    /// Port-added: a family missing any one declaration is not a supported learner.
    #[test]
    fn port_added_supported_requires_all_three_declarations() {
        struct OnlySlide;
        impl SlideFamily for OnlySlide {
            const MODEL_TYPE: &'static str = "a";
            const HAS_SLIDE: bool = true;
        }
        struct NoLinked;
        impl SlideFamily for NoLinked {
            const MODEL_TYPE: &'static str = "b";
            const HAS_SLIDE: bool = true;
            const HAS_LEARN_MODEL: bool = true;
        }
        assert!(!supported::<OnlySlide>());
        assert!(!supported::<NoLinked>());
    }
}
