//! A native backend without a learner refuses the flag before opening a
//! device or checkpoint.
//!
//! Port of `zig/src/core/engine_slide.zig` (7 lines).

/// The options the refusal reads (upstream's `anytype`).
pub trait SlideOptions {
    fn slide(&self) -> bool;
    fn model_type(&self) -> &str;
}

/// The refusal's words when --slide rode a backend that does not learn, or
/// None (upstream engine_slide.zig:4 refusal).
pub fn refusal(o: &impl SlideOptions, backend: &str) -> Option<String> {
    if !o.slide() {
        return None;
    }
    Some(format!(
        "--slide: {} checkpoints do not learn on {backend} yet",
        o.model_type()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slide_refusal_names_the_model_and_backend() {
        struct O(bool);
        impl SlideOptions for O {
            fn slide(&self) -> bool {
                self.0
            }
            fn model_type(&self) -> &str {
                "qwen3_5"
            }
        }
        assert_eq!(refusal(&O(false), "metal"), None);
        assert_eq!(
            refusal(&O(true), "metal"),
            Some("--slide: qwen3_5 checkpoints do not learn on metal yet".to_string())
        );
    }
}
