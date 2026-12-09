//! One bounded checkpoint-config reader for info, serve and benchmark
//! metadata.
//!
//! Port of `zig/src/core/checkpoint_config.zig` (81 lines).

use std::io::Read;
use std::path::Path;

/// The shared config read bound: 64 MiB.
pub const LIMIT: usize = 64 << 20;

/// The config read's refusals (upstream's `cause` set).
#[derive(Debug)]
pub enum ReadConfigError {
    Io(std::io::Error),
    ConfigNotFile,
    ConfigTooLarge,
}

impl std::fmt::Display for ReadConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadConfigError::Io(e) => write!(f, "{e}"),
            ReadConfigError::ConfigNotFile => f.write_str("ConfigNotFile"),
            ReadConfigError::ConfigTooLarge => f.write_str("ConfigTooLarge"),
        }
    }
}

impl std::error::Error for ReadConfigError {}

/// The error's short name, as the Zig diagnostic spelled it (Rust's kind
/// debug name is the closest stable one).
fn cause_name(e: &std::io::Error) -> String {
    format!("{:?}", e.kind())
}

fn failed(problem: &mut String, size: Option<u64>, cause: ReadConfigError) -> ReadConfigError {
    *problem = match (&cause, size) {
        (ReadConfigError::ConfigTooLarge, Some(n)) => {
            format!("config.json is {n} bytes, over the {LIMIT}-byte limit")
        }
        (_, Some(n)) => format!(
            "Cannot read config.json ({}; size {n} bytes; limit {LIMIT} bytes)",
            match &cause {
                ReadConfigError::Io(e) => cause_name(e),
                other => other.to_string(),
            }
        ),
        _ => format!(
            "Cannot read config.json ({}; size unknown; limit {LIMIT} bytes)",
            match &cause {
                ReadConfigError::Io(e) => cause_name(e),
                other => other.to_string(),
            }
        ),
    };
    cause
}

/// The config's bytes, None when absent, or the refusal with its diagnostic
/// (upstream checkpoint_config.zig:7 read). Missing is distinct from a
/// failed read.
pub fn read(dir: &Path, problem: &mut String) -> Result<Option<Vec<u8>>, ReadConfigError> {
    let path = dir.join("config.json");
    let mut file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            let size = std::fs::metadata(&path).ok().map(|m| m.len());
            return Err(failed(problem, size, ReadConfigError::Io(e)));
        }
    };
    let stat = match file.metadata() {
        Ok(stat) => stat,
        Err(e) => return Err(failed(problem, None, ReadConfigError::Io(e))),
    };
    if !stat.is_file() {
        return Err(failed(problem, Some(stat.len()), ReadConfigError::ConfigNotFile));
    }
    if stat.len() > LIMIT as u64 {
        return Err(failed(problem, Some(stat.len()), ReadConfigError::ConfigTooLarge));
    }
    let mut bytes = Vec::new();
    match (&mut file).take(LIMIT as u64 + 1).read_to_end(&mut bytes) {
        Ok(_) => {}
        Err(e) => {
            let size = file.metadata().map(|m| m.len()).unwrap_or(stat.len());
            return Err(failed(problem, Some(size), ReadConfigError::Io(e)));
        }
    }
    if bytes.len() > LIMIT {
        return Err(failed(problem, Some(bytes.len() as u64), ReadConfigError::ConfigTooLarge));
    }
    Ok(Some(bytes))
}

/// The model_type we dispatch on: transformers' qwen4_moe classes are its
/// qwen4_exp ones renamed, same weight names (upstream
/// checkpoint_config.zig:32 canonicalModelType).
pub fn canonical_model_type(model_type: &str) -> &str {
    const RENAMED: [(&str, &str); 3] = [
        ("qwen4_moe", "qwen4_exp"),
        ("qwen4_moe_text", "qwen4_exp_text"),
        ("qwen4_moe_vision", "qwen4_exp_vision"),
    ];
    for (from, to) in RENAMED {
        if model_type == from {
            return to;
        }
    }
    model_type
}

/// The metadata callers with an optional label: the same path and bound, a
/// failure as None (upstream checkpoint_config.zig:43 optional).
pub fn optional(dir: &Path) -> Option<Vec<u8>> {
    let mut problem = String::new();
    read(dir, &mut problem).ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_moe_the_official_names_map_to_qwen4_exps_and_every_other_model_type_passes_through_unchanged() {
        // upstream checkpoint_config.zig:57's test
        assert_eq!(canonical_model_type("qwen4_moe"), "qwen4_exp");
        assert_eq!(canonical_model_type("qwen4_moe_text"), "qwen4_exp_text");
        assert_eq!(canonical_model_type("qwen4_moe_vision"), "qwen4_exp_vision");
        for t in [
            "qwen4_exp",
            "qwen4_exp_text",
            "qwen4",
            "qwen4_text",
            "qwen3_5_moe",
            "qwen4_moe_draft",
            "Qwen4_moe",
            "",
        ] {
            assert_eq!(canonical_model_type(t), t);
        }
    }

    #[test]
    fn the_shared_config_bound_includes_exactly_64_mib() {
        // upstream checkpoint_config.zig:67's test (issue 934)
        let dir = std::env::temp_dir().join(format!("tf-cc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(LIMIT as u64).unwrap();
        drop(file);
        let mut problem = String::new();
        let bytes = read(&dir, &mut problem).unwrap().expect("read");
        assert_eq!(bytes.len(), LIMIT);
        assert_eq!(problem, "");
        // a missing config is None, not a failure
        std::fs::remove_file(&path).unwrap();
        assert!(read(&dir, &mut problem).unwrap().is_none());
        assert!(optional(&dir).is_none());
        // a directory named config.json is refused by name
        std::fs::create_dir_all(&path).unwrap();
        let err = read(&dir, &mut problem).unwrap_err();
        assert!(matches!(err, ReadConfigError::ConfigNotFile));
        assert!(problem.contains("ConfigNotFile"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
