//! Llama checkpoint directory discovery and directory config loading.
//!
//! Port of `Config.read` (`zig/src/families/llama/config.zig:99`-`:106`) and
//! `hasTfq5Dense` (`:310`-`:325`). Filesystem probes stay host-only (no
//! checkpoint mmap/NVMe load); `parse`/`parse_tfq5` remain the byte parsers.

use std::path::Path;

use crate::config::{self, Config};

/// Why reading a checkpoint directory's config refused.
#[derive(Debug)]
pub enum ReadError {
    Io(std::io::Error),
    Config(config::Error),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Io(e) => write!(f, "{e}"),
            ReadError::Config(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<std::io::Error> for ReadError {
    fn from(e: std::io::Error) -> Self {
        ReadError::Io(e)
    }
}

impl From<config::Error> for ReadError {
    fn from(e: config::Error) -> Self {
        ReadError::Config(e)
    }
}

/// Whether `dir` names a TFQ5 dense checkpoint: `pw_v5_tables.bin` is a file
/// and some `.tffp5` file in `dir` does not start with `moe_L`.
///
/// Upstream: `config.zig:310  pub fn hasTfq5Dense`. Any failure to probe the
/// directory answers `false`, as upstream does.
///
/// Labelled adaptation: non-UTF-8 entry names cannot match the upstream byte
/// suffix/prefix predicates without extra platform code and are ignored.
#[must_use]
pub fn has_tfq5_dense(dir: &Path) -> bool {
    if !dir.join("pw_v5_tables.bin").is_file() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !kind.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".tffp5") || name.starts_with("moe_L") {
            continue;
        }
        return true;
    }
    false
}

/// Read `dir/config.json`, choosing `parse_tfq5` when [`has_tfq5_dense`] holds
/// and `parse` otherwise, then checking the checkpoint's qualification.
///
/// Upstream: `config.zig:99  Config.read`.
///
/// Labelled adaptation: the upstream 4 MiB read cap is not enforced; read
/// errors map to [`ReadError::Io`] and parse/qualification refusals to
/// [`ReadError::Config`].
pub fn read_config_dir(dir: &Path) -> Result<Config, ReadError> {
    let bytes = std::fs::read(dir.join("config.json"))?;
    let c = if has_tfq5_dense(dir) {
        config::parse_tfq5(&bytes)?
    } else {
        config::parse(&bytes)?
    };
    c.qualification()?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const FIXTURE: &str = include_str!("../fixtures/config.json");

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tf-llama-config-dir-{}-{tag}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added: the table must be a file and a non-`moe_L` `.tffp5` file
    /// must exist; directories and `moe_L` shards do not count, and a missing
    /// directory answers false.
    #[test]
    fn port_added_has_tfq5_dense_follows_table_and_dense_shard_presence() {
        let dir = temp_dir("tfq5");
        assert!(!has_tfq5_dense(&dir));
        std::fs::write(dir.join("pw_v5_tables.bin"), b"tables").unwrap();
        assert!(!has_tfq5_dense(&dir));
        std::fs::write(dir.join("moe_L00.tffp5"), b"moe").unwrap();
        std::fs::write(dir.join("model.tffp5"), b"dense").unwrap();
        assert!(has_tfq5_dense(&dir));

        let only_moe = temp_dir("moe");
        std::fs::write(only_moe.join("pw_v5_tables.bin"), b"tables").unwrap();
        std::fs::write(only_moe.join("moe_L01.tffp5"), b"moe").unwrap();
        std::fs::write(only_moe.join("model.tffp5.txt"), b"text").unwrap();
        assert!(!has_tfq5_dense(&only_moe));

        let dir_entry = temp_dir("entry");
        std::fs::write(dir_entry.join("pw_v5_tables.bin"), b"tables").unwrap();
        std::fs::create_dir(dir_entry.join("shard.tffp5")).unwrap();
        assert!(!has_tfq5_dense(&dir_entry));

        let table_dir = temp_dir("table-dir");
        std::fs::create_dir(table_dir.join("pw_v5_tables.bin")).unwrap();
        std::fs::write(table_dir.join("model.tffp5"), b"dense").unwrap();
        assert!(!has_tfq5_dense(&table_dir));

        assert!(!has_tfq5_dense(&dir.join("absent")));
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&only_moe).unwrap();
        std::fs::remove_dir_all(&dir_entry).unwrap();
        std::fs::remove_dir_all(&table_dir).unwrap();
    }

    /// Port-added: a bf16 fixture directory reads and qualifies; a missing or
    /// malformed `config.json` maps to the matching error.
    #[test]
    fn port_added_read_config_dir_reads_qualifies_and_refuses() {
        let dir = temp_dir("read");
        std::fs::write(dir.join("config.json"), FIXTURE).unwrap();
        let c = read_config_dir(&dir).unwrap();
        assert_eq!((7168, 52), (c.hidden, c.layers));

        let absent = temp_dir("absent");
        assert!(matches!(read_config_dir(&absent), Err(ReadError::Io(_))));

        let bad = temp_dir("bad");
        std::fs::write(bad.join("config.json"), b"{\"model_type\":\"other\"}").unwrap();
        assert!(matches!(
            read_config_dir(&bad),
            Err(ReadError::Config(config::Error::BadLlamaConfig))
        ));

        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&absent).unwrap();
        std::fs::remove_dir_all(&bad).unwrap();
    }
}
