//! Host piece of `zig/src/cli/cuda_dory.zig`: the config sniffer that routes a
//! Dory checkpoint to its own family and loop count. The CUDA run loop stays
//! with the CUDA host.

use std::path::Path;

/// The checkpoint at `dir` is a Dory one: its config.json names model_type
/// dory. Upstream: `cuda_dory.zig:9  pub fn wants`.
#[must_use]
pub fn wants(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    value.get("model_type").and_then(serde_json::Value::as_str) == Some("dory")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `wants` reads only config.json's model_type, ignoring
    /// unknown fields and malformed or missing files.
    #[test]
    fn wants_reads_config_model_type_as_dory() {
        let dir = std::env::temp_dir().join(format!(
            "tf-cuda-dory-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!wants(&dir));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"dory","extra":1}"#).unwrap();
        assert!(wants(&dir));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        assert!(!wants(&dir));
        std::fs::write(dir.join("config.json"), "not json").unwrap();
        assert!(!wants(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
