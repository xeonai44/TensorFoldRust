//! A family's context window: the model's own (config.json, read for Metal
//! too), and what --context makes of it.
//!
//! Port of `zig/src/native/cuda_window.zig` (67 lines).

use std::path::Path;

/// The model's window (config.json's max_position_embeddings, text_config's
/// first), 0 when it names none (upstream cuda_window.zig:5 modelContext).
pub fn model_context(dir: &Path) -> i64 {
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return 0;
    };
    if bytes.len() > 16 << 20 {
        return 0;
    }
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return 0;
    };
    let Some(root) = doc.as_object() else {
        return 0;
    };
    let text = match root.get("text_config") {
        Some(t @ serde_json::Value::Object(_)) => t.as_object().expect("object"),
        _ => root,
    };
    let limit = text
        .get("max_position_embeddings")
        .or_else(|| root.get("max_position_embeddings"));
    match limit.and_then(serde_json::Value::as_i64) {
        Some(n) if n > 0 => n,
        _ => 0,
    }
}

/// The raised window and the switch that names it (upstream cuda_window.zig:21
/// Ceiling).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ceiling {
    pub window: Option<u64>,
    pub switch_name: &'static str,
}

/// A family's window facts: the raised ceiling (none by default), the
/// message a refusal names, and the switch.
pub trait FamilyWindow {
    /// The family's raised ceiling, or the message its refusal names
    /// (upstream's optional `raisedCeiling`).
    fn raised_ceiling() -> Result<Option<u64>, String> {
        Ok(None)
    }

    /// The message for a ceiling failure (upstream's `explain`).
    fn explain(e: &str) -> Option<String> {
        let _ = e;
        None
    }

    /// The switch the ceiling belongs to (upstream's `ceiling_switch`).
    fn ceiling_switch() -> &'static str {
        ""
    }
}

/// The family's raised ceiling, read at its open; a malformed row is the
/// family's refusal (upstream cuda_window.zig:25 familyCeiling).
pub fn family_ceiling<F: FamilyWindow>(problem: &mut String) -> Result<Ceiling, Refused> {
    match F::raised_ceiling() {
        Ok(window) => Ok(Ceiling {
            window,
            switch_name: F::ceiling_switch(),
        }),
        Err(e) => {
            *problem = F::explain(&e).unwrap_or(e);
            Err(Refused)
        }
    }
}

/// The family's refusal (upstream's `error.Refused`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refused;

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Refused")
    }
}

impl std::error::Error for Refused {}

/// A --context past the window a family's switch raises its ceiling to: the
/// switch named (upstream cuda_window.zig:35 pastCeiling).
pub fn past_ceiling(requested: i64, ceiling: i64, switch_name: &str) -> String {
    format!("--context {requested} exceeds the {ceiling}-token window {switch_name} sets")
}

/// The startup line of a window past the checkpoint's trained one, which only the
/// family's switch serves (upstream cuda_window.zig:40 pastTrained).
pub fn past_trained(window: i64, trained: i64, switch_name: &str) -> String {
    format!("{switch_name}: a {window}-token window, past the checkpoint's trained {trained} tokens; past them the quality is the operator's to check")
}

/// The context window's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextError {
    Negative,
    NoNative,
    PastNative,
}

/// Prompt plus reply tokens a request may use: --context (0: the model's
/// window), else the family default within it (upstream cuda_window.zig:46
/// contextWindow).
pub fn context_window(
    requested: Option<i64>,
    native: i64,
    default: i64,
) -> Result<i64, ContextError> {
    let Some(r) = requested else {
        return Ok(if native > 0 { default.min(native) } else { default });
    };
    if r < 0 {
        return Err(ContextError::Negative);
    }
    if r == 0 {
        return if native > 0 { Ok(native) } else { Err(ContextError::NoNative) };
    }
    if native > 0 && r > native {
        return Err(ContextError::PastNative);
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_family_default_inside_the_models_0_for_the_models_never_past_it() {
        // upstream cuda_window.zig:56's test
        assert_eq!(context_window(None, 262144, 16384), Ok(16384));
        assert_eq!(context_window(None, 4096, 16384), Ok(4096));
        assert_eq!(context_window(Some(0), 262144, 16384), Ok(262144));
        assert_eq!(context_window(Some(65536), 262144, 16384), Ok(65536));
        assert_eq!(context_window(Some(300000), 262144, 16384), Err(ContextError::PastNative));
        assert_eq!(context_window(Some(-5), 262144, 16384), Err(ContextError::Negative));
        assert_eq!(context_window(Some(0), 0, 16384), Err(ContextError::NoNative));
    }

    #[test]
    fn past_a_familys_raised_ceiling_the_refusal_names_its_switch_and_the_startup_line_the_trained_window() {
        // upstream cuda_window.zig:69's test
        let past = past_ceiling(2097153, 2097152, "TF_GLM_CONTEXT_CEILING");
        assert_eq!(past, "--context 2097153 exceeds the 2097152-token window TF_GLM_CONTEXT_CEILING sets");
        let line = past_trained(2097152, 1048576, "TF_GLM_CONTEXT_CEILING");
        assert_eq!(line, "TF_GLM_CONTEXT_CEILING: a 2097152-token window, past the checkpoint's trained 1048576 tokens; past them the quality is the operator's to check");
    }

    #[test]
    fn the_model_context_reads_the_text_tower_then_the_root() {
        let dir = std::env::temp_dir().join(format!("tf-win-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"max_position_embeddings": 4096}"#).unwrap();
        assert_eq!(model_context(&dir), 4096);
        std::fs::write(
            dir.join("config.json"),
            r#"{"max_position_embeddings": 4096, "text_config": {"max_position_embeddings": 8192}}"#,
        )
        .unwrap();
        assert_eq!(model_context(&dir), 8192); // the text tower's wins
        std::fs::write(dir.join("config.json"), r#"{"max_position_embeddings": -1}"#).unwrap();
        assert_eq!(model_context(&dir), 0);
        std::fs::write(dir.join("config.json"), "not json").unwrap();
        assert_eq!(model_context(&dir), 0);
        std::fs::remove_file(dir.join("config.json")).unwrap();
        assert_eq!(model_context(&dir), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_family_ceiling_reads_the_switch_or_refuses_with_its_message() {
        struct WithCeiling;
        impl FamilyWindow for WithCeiling {
            fn raised_ceiling() -> Result<Option<u64>, String> {
                Ok(Some(2097152))
            }
            fn ceiling_switch() -> &'static str {
                "TF_GLM_CONTEXT_CEILING"
            }
        }
        struct NoCeiling;
        impl FamilyWindow for NoCeiling {}
        struct Bad;
        impl FamilyWindow for Bad {
            fn raised_ceiling() -> Result<Option<u64>, String> {
                Err("bad".into())
            }
            fn explain(e: &str) -> Option<String> {
                Some(format!("explained: {e}"))
            }
        }
        let mut problem = String::new();
        assert_eq!(
            family_ceiling::<WithCeiling>(&mut problem),
            Ok(Ceiling { window: Some(2097152), switch_name: "TF_GLM_CONTEXT_CEILING" })
        );
        assert_eq!(family_ceiling::<NoCeiling>(&mut problem), Ok(Ceiling::default()));
        assert_eq!(family_ceiling::<Bad>(&mut problem), Err(Refused));
        assert_eq!(problem, "explained: bad");
    }
}
