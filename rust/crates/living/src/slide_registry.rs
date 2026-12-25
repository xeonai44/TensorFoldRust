//! Per-family learner registration without a model-name allowlist.
//!
//! Port of the declaration/registration policy of `zig/src/native/metal_slide.zig`
//! (73 lines). The Metal adapter lifetime and live family contexts stay with
//! the recorded device walks.

/// What a family declares to host a Metal learner: its model_type and
/// whether it provides `slide`, `learnModel` and `linked` (Zig's comptime
/// declarations).
///
/// Upstream: `metal_slide.zig:9  pub fn supported`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlideDecl {
    pub model_type: &'static str,
    pub slide: bool,
    pub learn_model: bool,
    pub linked: bool,
    /// Upstream compile error when a family declares `slide` without the two
    /// companions: the port refuses the declaration instead.
    pub malformed: bool,
}

impl SlideDecl {
    pub const fn family(
        model_type: &'static str,
        slide: bool,
        learn_model: bool,
        linked: bool,
    ) -> SlideDecl {
        SlideDecl {
            model_type,
            slide,
            learn_model,
            linked,
            malformed: slide && !(learn_model && linked),
        }
    }
}

/// Whether a family's declarations register it as a slide family.
///
/// Upstream: `metal_slide.zig:9  pub fn supported`.
pub fn supported(f: &SlideDecl) -> bool {
    f.slide && f.learn_model && f.linked
}

/// The model types a registry declares as slide families: no model-name
/// allowlist, only each family's own declarations.
///
/// Upstream: `metal_slide.zig:17  pub fn Registry`.
pub fn supports(modules: &[SlideDecl], model_type: &str) -> bool {
    modules
        .iter()
        .find(|f| f.model_type == model_type)
        .is_some_and(supported)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `metal_slide.zig:73  test "Metal learner: a family's declarations register it, without a model-name allowlist"`.
    #[test]
    fn metal_learner_a_familys_declarations_register_it_without_a_model_name_allowlist() {
        let modules = [
            SlideDecl::family("missing", false, false, false),
            SlideDecl::family("future", true, true, true),
        ];
        assert!(!supports(&modules, "missing"));
        assert!(!supports(&modules, "unknown"));
        assert!(supports(&modules, "future"));
    }

    /// Port-added: a family declaring `slide` without its companion declarations
    /// is malformed and never registers.
    #[test]
    fn port_added_slide_without_companions_is_malformed_and_unregistered() {
        let bad = SlideDecl::family("broken", true, true, false);
        assert!(bad.malformed);
        assert!(!supported(&bad));
    }
}
