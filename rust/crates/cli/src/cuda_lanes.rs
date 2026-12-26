//! Host piece of `zig/src/cli/cuda_lanes.zig`: the capture's `prompts.json`
//! reader (JSON object names to token ids, in file order). The live CUDA
//! lane core run stays with the CUDA host.

/// The capture's prompts.json: names to token ids, in file order.
/// Upstream: `cuda_lanes.zig:22  pub fn readPrompts`.
///
/// # Errors
/// Invalid JSON, a non-object root, or a value that is not a u32 array.
pub fn read_prompts(text: &str) -> Result<Vec<(String, Vec<u32>)>, String> {
    use serde_json::Value;
    let parsed: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let object = parsed.as_object().ok_or_else(|| "BadPrompts".to_string())?;
    let mut out = Vec::with_capacity(object.len());
    for (name, value) in object {
        let items = value.as_array().ok_or_else(|| "BadPrompts".to_string())?;
        let mut ids = Vec::with_capacity(items.len());
        for item in items {
            let id = item
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "BadPrompts".to_string())?;
            ids.push(id);
        }
        out.push((name.clone(), ids));
    }
    Ok(out)
}

/// The prompts file's text through [`read_prompts`].
///
/// # Errors
/// The file's I/O or a JSON refusal.
pub fn read_prompts_file(path: &std::path::Path) -> Result<Vec<(String, Vec<u32>)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    read_prompts(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: prompts keep file order (serde_json preserves map order in
    /// the workspace) and ill-shaped documents are refused.
    #[test]
    fn read_prompts_keeps_file_order_and_refuses_bad_shapes() {
        let prompts = read_prompts(r#"{"zeta": [1, 2], "alpha": [3], "mid": []}"#).unwrap();
        assert_eq!(
            prompts,
            vec![
                ("zeta".to_string(), vec![1, 2]),
                ("alpha".to_string(), vec![3]),
                ("mid".to_string(), vec![]),
            ]
        );
        assert!(read_prompts("[]").is_err());
        assert!(read_prompts(r#"{"a": ["x"]}"#).is_err());
        assert!(read_prompts(r#"{"a": [4294967296]}"#).is_err());
        assert!(read_prompts(r#"{"a": 1}"#).is_err());
        assert!(read_prompts("not json").is_err());
        let dir = std::env::temp_dir().join(format!(
            "tf-cuda-lanes-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("prompts.json");
        std::fs::write(&path, r#"{"p": [5, 6]}"#).unwrap();
        assert_eq!(
            read_prompts_file(&path).unwrap(),
            vec![("p".to_string(), vec![5, 6])]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
