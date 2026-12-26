//! Host piece of `zig/src/cli/cuda_ricursive.zig`: the config sniffer for a
//! Ripple/ricursive checkpoint. The CUDA forward, kl row adapter and report
//! remain with the CUDA host.

use std::path::Path;

/// Ripple's model_type (upstream `ricursive_cuda.native.model_type`).
pub const MODEL_TYPE: &str = "ricursive";

/// The checkpoint at `dir` is a Ripple one: its config.json names model_type
/// ricursive. Upstream: `cuda_ricursive.zig:11  pub fn wants`.
#[must_use]
pub fn wants(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    value.get("model_type").and_then(serde_json::Value::as_str) == Some(MODEL_TYPE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `wants` selects ricursive configs and ignores malformed or
    /// missing ones.
    #[test]
    fn wants_reads_config_model_type_as_ricursive() {
        let dir = std::env::temp_dir().join(format!(
            "tf-cuda-ricursive-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!wants(&dir));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"ricursive"}"#).unwrap();
        assert!(wants(&dir));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"dory"}"#).unwrap();
        assert!(!wants(&dir));
        std::fs::write(dir.join("config.json"), "{").unwrap();
        assert!(!wants(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
