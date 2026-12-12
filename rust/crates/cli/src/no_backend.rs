//! The refusal when no native backend serves a model_type: Python 0.6.6 is
//! named only for the types it serves.
//!
//! Port of `zig/src/native/no_backend.zig` (50 lines). The message text also
//! appears at existing call sites (`cli/serve.rs`, `engine/backend.rs`,
//! `server/state.rs`); this is the module itself, and routing them through it
//! is a separate cleanup.

/// The model types the Python engine 0.6.6 serves, as its own refusal lists
/// them.
///
/// Upstream: `no_backend.zig:5  pub const python_066`.
pub const PYTHON_066: [&str; 10] = [
    "deepseek_v4",
    "gemma4",
    "gemma4_text",
    "glm5_next",
    "nemotron_h",
    "prism_hadamard_qwen35",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_8_flash_next",
    "qwen4_exp",
];

/// Whether the Python engine 0.6.6 serves `model_type`.
///
/// Upstream: `no_backend.zig:19  pub fn pythonServes`.
pub fn python_serves(model_type: &str) -> bool {
    PYTHON_066.contains(&model_type)
}

/// What `open` says when no native backend serves `model_type`.
///
/// Upstream: `no_backend.zig:25  pub fn message`.
pub fn message(model_type: &str) -> String {
    if python_serves(model_type) {
        format!(
            "the native engine has no backend for {model_type} checkpoints yet; the Python engine 0.6.6 may serve them: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6"
        )
    } else {
        format!(
            "no TensorFold release serves {model_type} checkpoints yet. To run one, write a recipe with the recipe book (https://github.com/ashhart/TensorFold/blob/main/docs/recipes/README.md), and read the runbook first (https://github.com/ashhart/TensorFold/blob/main/RUNBOOK.md)"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors no_backend.zig:30: every model type 0.6.6 serves still gets its
    /// install hint, word for word.
    #[test]
    fn every_served_type_gets_its_install_hint() {
        for t in PYTHON_066 {
            let got = message(t);
            let want = format!(
                "the native engine has no backend for {t} checkpoints yet; the Python engine 0.6.6 may serve them: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6"
            );
            assert_eq!(want, got);
        }
    }

    /// Mirrors no_backend.zig:41: hy_v4_flash, which 0.6.6 also refuses, is
    /// pointed at the recipe book and runbook, not at 0.6.6.
    #[test]
    fn an_unserved_type_is_pointed_at_the_recipe_book() {
        let got = message("hy_v4_flash");
        assert!(got.starts_with("no TensorFold release serves hy_v4_flash checkpoints yet."));
        assert!(!got.contains("0.6.6"));
        assert!(!got.contains("pip install"));
        assert!(got.contains("docs/recipes/README.md"));
        assert!(got.contains("RUNBOOK.md"));
    }
}
