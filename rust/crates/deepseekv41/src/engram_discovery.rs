//! Index-only Engram shard discovery; no config, tensor payload, device or
//! network is opened.
//!
//! Port of `families/deepseek_v41/engram_discovery.zig` (88 lines).

use serde_json::Value;
use std::io::Write;

/// Why a discovery is refused (the module's own set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadShardPrefix,
    BadIndex,
    BadShardPath,
    NoEngramTensors,
    DownloadModelSafetensorsIndexFirst,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadShardPrefix => "BadShardPrefix",
            Error::BadIndex => "BadIndex",
            Error::BadShardPath => "BadShardPath",
            Error::NoEngramTensors => "NoEngramTensors",
            Error::DownloadModelSafetensorsIndexFirst => "DownloadModelSafetensorsIndexFirst",
        })
    }
}

impl std::error::Error for Error {}

/// A repo-relative path: no root, no backslash, control or colon, no empty,
/// dot or dot-dot component (engram_discovery.zig:4).
fn safe_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains(['\\', '\r', '\n', '\0', ':']) {
        return false;
    }
    path.split('/')
        .all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Sorted unique repo-relative paths; a prefix resolves bare names only,
/// never already nested index paths (engram_discovery.zig:13).
///
/// # Errors
/// A bad prefix, a malformed index, a bad shard path, or no Engram tensors.
pub fn list(text: &str, bare_prefix: Option<&str>) -> Result<Vec<String>, Error> {
    if let Some(prefix) = bare_prefix
        && !safe_path(prefix)
    {
        return Err(Error::BadShardPrefix);
    }
    let root: Value = serde_json::from_str(text).map_err(|_| Error::BadIndex)?;
    let root = root.as_object().ok_or(Error::BadIndex)?;
    let map = root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or(Error::BadIndex)?;
    let mut paths: Vec<String> = Vec::new();
    for (key, value) in map {
        if !key.ends_with(".engram.embed.weight") && !key.ends_with(".engram.embed.scale") {
            continue;
        }
        let Some(path) = value.as_str() else {
            return Err(Error::BadShardPath);
        };
        if !safe_path(path) {
            return Err(Error::BadShardPath);
        }
        let resolved = match bare_prefix {
            Some(prefix) if !path.contains('/') => format!("{prefix}/{path}"),
            _ => path.to_owned(),
        };
        if !paths.contains(&resolved) {
            paths.push(resolved);
        }
    }
    if paths.is_empty() {
        return Err(Error::NoEngramTensors);
    }
    paths.sort();
    Ok(paths)
}

/// Why a run is refused: the discovery's or the file's.
#[derive(Debug)]
pub enum RunError {
    Discovery(Error),
    Io(std::io::Error),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Discovery(e) => e.fmt(f),
            RunError::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for RunError {}

impl From<Error> for RunError {
    fn from(e: Error) -> Self {
        RunError::Discovery(e)
    }
}

impl From<std::io::Error> for RunError {
    fn from(e: std::io::Error) -> Self {
        RunError::Io(e)
    }
}

/// Writes each discovered path, one a line (engram_discovery.zig:47).
///
/// # Errors
/// The file's read (a missing one names the download first) or the write.
pub fn run(
    index: &std::path::Path,
    prefix: Option<&str>,
    out: &mut dyn Write,
) -> Result<(), RunError> {
    let text = match std::fs::read_to_string(index) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Error::DownloadModelSafetensorsIndexFirst.into());
        }
        Err(e) => return Err(e.into()),
    };
    for path in list(&text, prefix)? {
        writeln!(out, "{path}")?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = r#"{"weight_map":{"layers.1.engram.embed.weight":"z.safetensors",
"layers.1.engram.embed.scale":"shards/a.safetensors",
"layers.2.engram.embed.weight":"z.safetensors","head":"ignored.safetensors"}}"#;

    /// Upstream's walk: discovery needs only the index, keeps nested paths and
    /// resolves flat names under an explicit prefix, every refusal named
    /// (engram_discovery.zig:56).
    #[test]
    fn the_discovery_reads_the_index_and_names_its_refusals() {
        let flat = list(TEXT, None).unwrap();
        assert_eq!(flat, ["shards/a.safetensors", "z.safetensors"]);
        let nested = list(TEXT, Some("shards")).unwrap();
        assert_eq!(nested, ["shards/a.safetensors", "shards/z.safetensors"]);
        assert_eq!(
            list(r#"{"weight_map":{}}"#, None).err(),
            Some(Error::NoEngramTensors)
        );
        assert_eq!(list("[]", None).err(), Some(Error::BadIndex));
        assert_eq!(
            list(r#"{"weight_map":{"l.engram.embed.weight":"../x"}}"#, None).err(),
            Some(Error::BadShardPath)
        );
        assert_eq!(
            list(TEXT, Some("../shards")).err(),
            Some(Error::BadShardPrefix)
        );

        // the run: missing index first, then the lines
        let dir = std::env::temp_dir().join(format!("fz-engram-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors.index.json");
        let mut out: Vec<u8> = Vec::new();
        assert!(matches!(
            run(&path, None, &mut out),
            Err(RunError::Discovery(
                Error::DownloadModelSafetensorsIndexFirst
            ))
        ));
        assert!(out.is_empty());
        std::fs::write(&path, TEXT).unwrap();
        run(&path, Some("shards"), &mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "shards/a.safetensors\nshards/z.safetensors\n"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
