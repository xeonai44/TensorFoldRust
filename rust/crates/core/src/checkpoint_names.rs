//! Shared checkpoint index schema and portable cache and shard-name
//! validation.
//!
//! Port of `zig/src/core/checkpoint_names.zig` (46 lines).

/// A branch, tag or SHA as one cache component: letters, digits, '-', '_'
/// and '.', with no leading dot or '..' (upstream checkpoint_names.zig:4
/// revisionOk).
pub fn revision_ok(text: &str) -> bool {
    if text.is_empty() || text.starts_with('.') || text.contains("..") {
        return false;
    }
    text.chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.')
}

/// A portable single path component (upstream checkpoint_names.zig:11
/// plainName).
pub fn plain_name(name: &str) -> bool {
    if name.is_empty() || name.ends_with('.') || name.ends_with(' ') {
        return false;
    }
    if name.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}') {
        return false;
    }
    if name.chars().any(|c| "/\\:<>\"|?*".contains(c)) {
        return false;
    }
    let stem = &name[..name.find('.').unwrap_or(name.len())];
    if ["CON", "PRN", "AUX", "NUL"]
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
    {
        return false;
    }
    if stem.len() == 4
        && stem.as_bytes()[3].is_ascii_digit()
        && stem.as_bytes()[3] != b'0'
        && (stem[..3].eq_ignore_ascii_case("COM") || stem[..3].eq_ignore_ascii_case("LPT"))
    {
        return false;
    }
    true
}

/// An index's shard: a plain name, or plain names joined by '/' with none
/// starting with '.', inside the model folder (upstream
/// checkpoint_names.zig:21 shardName).
pub fn shard_name(name: &str) -> bool {
    if !name.contains('/') {
        return plain_name(name);
    }
    name.split('/')
        .all(|part| plain_name(part) && !part.starts_with('.'))
}

/// The index's refusal (upstream's `error.BadIndex`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamesError {
    BadIndex,
}

impl std::fmt::Display for NamesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadIndex")
    }
}

impl std::error::Error for NamesError {}

/// The weight map of a parsed index, every shard name validated (upstream
/// checkpoint_names.zig:28 weightMap).
pub fn weight_map(
    root: &serde_json::Value,
) -> Result<serde_json::Map<String, serde_json::Value>, NamesError> {
    let Some(object) = root.as_object() else {
        return Err(NamesError::BadIndex);
    };
    let Some(map) = object.get("weight_map") else {
        return Err(NamesError::BadIndex);
    };
    let Some(map) = map.as_object() else {
        return Err(NamesError::BadIndex);
    };
    for value in map.values() {
        let Some(text) = value.as_str() else {
            return Err(NamesError::BadIndex);
        };
        if !shard_name(text) {
            return Err(NamesError::BadIndex);
        }
    }
    Ok(map.clone())
}

/// The weight map with each shard directly in the model folder, as writes
/// need (upstream checkpoint_names.zig:38 plainWeightMap).
pub fn plain_weight_map(
    root: &serde_json::Value,
) -> Result<serde_json::Map<String, serde_json::Value>, NamesError> {
    let map = weight_map(root)?;
    for value in map.values() {
        if !plain_name(value.as_str().expect("validated")) {
            return Err(NamesError::BadIndex);
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_names_validate_their_components_and_shard_lists() {
        // upstream carries no test in the file; the walk pins each rule
        assert!(revision_ok("main"));
        assert!(revision_ok("v1.0_rc-2"));
        assert!(!revision_ok(""));
        assert!(!revision_ok(".hidden"));
        assert!(!revision_ok("a..b"));
        assert!(!revision_ok("a b"));
        assert!(plain_name("model-00001-of-00002.safetensors"));
        assert!(!plain_name(""));
        assert!(!plain_name("ends."));
        assert!(!plain_name("ends "));
        assert!(!plain_name("bad:name"));
        assert!(!plain_name("CON"));
        assert!(!plain_name("com1.txt"));
        assert!(plain_name("com0.txt")); // only 1-9 are reserved
        assert!(shard_name("model.safetensors"));
        assert!(shard_name("sub/model.safetensors"));
        assert!(!shard_name("sub/.hidden.safetensors"));
        assert!(!shard_name("sub//model.safetensors"));
        let index = json!({"weight_map": {"a": "model.safetensors", "b": "sub/model.safetensors"}});
        assert_eq!(weight_map(&index).unwrap().len(), 2);
        assert_eq!(plain_weight_map(&index).err(), Some(NamesError::BadIndex));
        assert_eq!(weight_map(&json!({})).err(), Some(NamesError::BadIndex));
        assert_eq!(
            weight_map(&json!({"weight_map": {"a": "bad:name"}})).err(),
            Some(NamesError::BadIndex)
        );
    }

    #[test]
    fn portable_shard_names_exclude_path_and_windows_device_aliases() {
        // upstream checkpoint_index.zig's walk
        for name in [
            "", ".", "..", ".. ", "model.", "model ", "model\u{0}suffix", "model\nname",
            "../model", "sub/model", "..\\model", "C:model", "C:\\model", "model:stream", "CON",
            "nul.safetensors", "LPT1.safetensors", "com9", "file?", "file*",
        ] {
            assert!(!plain_name(name), "{name:?}");
        }
        for name in [
            "model.safetensors",
            "model-00001-of-00002.safetensors",
            "model.v1",
            "unicode-λ",
        ] {
            assert!(plain_name(name), "{name}");
        }
    }

    #[test]
    fn a_shard_name_may_name_a_folder_inside_the_model_folder_each_part_plain_and_none_starting_with_a_dot() {
        // upstream checkpoint_index.zig's walk
        for name in [
            "", "/model.safetensors", "sub/", "sub//model", "./model", "sub/./model",
            "sub/../model", "../sub", "sub/..", "sub\\model", "C:/model", "CON/model",
            "sub/CON", "sub./model", "sub /model", "sub/model ", "sub/m\u{0}x",
            "a/b/../../x", ".cache/model", "sub/.hid/model", "sub/.model",
            "tensors/native-QB.",
        ] {
            assert!(!shard_name(name), "{name:?}");
        }
        for name in [
            "model.safetensors",
            "tensors/native-QB.safetensors",
            "a/b/c.safetensors",
        ] {
            assert!(shard_name(name), "{name}");
        }
    }
}
