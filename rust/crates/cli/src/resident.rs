//! A checkpoint's bytes the engine holds in GPU memory: its files, less the
//! lookup tables it reads in place.
//!
//! Port of `zig/src/cli/resident.zig` (76 lines).

use std::path::Path;

/// Families whose per-layer n-gram tables stay memory-mapped (qwen4
/// device_weights `take` skips every table role).
///
/// Upstream: `resident.zig:6  const mapped_families`.
pub const MAPPED_FAMILIES: &[&str] = &["qwen4", "qwen4_text"];

/// The bytes of `dir`'s safetensors tensors that `model_type`'s engine leaves
/// in their files; 0 for other families or an unreadable directory.
///
/// Upstream: `resident.zig:10  pub fn mappedBytes`.
///
/// # Errors
/// An overflow summing the mapped table bytes.
pub fn mapped_bytes(dir: &Path, model_type: &str) -> Result<u64, String> {
    if !MAPPED_FAMILIES.contains(&model_type) {
        return Ok(0);
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(0);
    };
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with('.') || !name.ends_with(".safetensors") {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !kind.is_file() && !kind.is_symlink() {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = tensorfold_core::safetensors::safetensors::Metadata::read(&path) else {
            continue;
        };
        let header = meta
            .names
            .iter()
            .map(|(name, e)| (name.as_str(), (e.start as u64, e.end as u64)));
        let bytes =
            tensorfold_core::mapped_tables::bytes(header).map_err(|e| e.to_string())?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| "MappedTableOverflow".to_string())?;
    }
    Ok(total)
}

/// `on_disk` (the snapshot's size) less the tables left mapped: what
/// `tensorfold device` compares with the budget.
///
/// Upstream: `resident.zig:31  pub fn residentBytes`.
///
/// # Errors
/// [`mapped_bytes`]'s overflow.
pub fn resident_bytes(
    dir: &Path,
    model_type: &str,
    on_disk: u64,
) -> Result<u64, String> {
    Ok(on_disk.saturating_sub(mapped_bytes(dir, model_type)?))
}

/// Test fixture: writes `name`, a BF16 safetensors file holding `tensors`
/// (name, byte length) as zeros.
///
/// Upstream: `resident.zig:36  pub fn shard`.
///
/// # Errors
/// The file's I/O or header encoding.
#[allow(dead_code)] // test fixture shared by info and resident tests
pub fn shard(dir: &Path, name: &str, tensors: &[(&str, usize)]) -> std::io::Result<()> {
    let mut header = String::from("{");
    let mut at: usize = 0;
    for (i, (tensor, len)) in tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"{tensor}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            len / 2,
            at,
            at + len
        ));
        at += len;
    }
    header.push('}');
    let mut bytes = Vec::with_capacity(8 + header.len() + at);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(8 + header.len() + at, 0);
    std::fs::write(dir.join(name), bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-resident-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Upstream: `resident.zig:51  test "resident bytes: a Qwen4 pack's mapped PLE n-gram shards leave the budget, everything else stays"`.
    #[test]
    fn resident_bytes_qwen4_pack_mapped_ple_ngram_shards_leave_the_budget_everything_else_stays() {
        let dir = scratch("qwen4");
        let pre = "model.language_model.layers.1.ple.ple_embedding.";
        shard(
            &dir,
            "model-00001-of-00003.safetensors",
            &[
                (&format!("{pre}ngram_embedding.shard_0.weight"), 4096),
                (&format!("{pre}ngram_embedding.shard_1.weight"), 2048),
            ],
        )
        .unwrap();
        shard(
            &dir,
            "nonmoe-00001-of-00003.safetensors",
            &[
                ("model.language_model.embed_tokens.weight", 512),
                (&format!("{pre}ngram_heads_offsets"), 16),
                ("model.language_model.layers.1.ple.key_proj.weight", 256),
            ],
        )
        .unwrap();
        std::fs::write(dir.join("experts.tffp6"), "not a safetensors file").unwrap();
        std::fs::write(dir.join(".hidden.safetensors"), "skipped").unwrap();
        assert_eq!(mapped_bytes(&dir, "qwen4"), Ok(6144));
        assert_eq!(mapped_bytes(&dir, "qwen4_text"), Ok(6144));
        assert_eq!(resident_bytes(&dir, "qwen4", 10_000), Ok(10_000 - 6144));
        assert_eq!(mapped_bytes(&dir, "qwen4_exp"), Ok(0));
        assert_eq!(resident_bytes(&dir, "nemotron_h", 10_000), Ok(10_000));
        let missing = dir.join("missing-snapshot-dir");
        assert_eq!(mapped_bytes(&missing, "qwen4"), Ok(0));
        assert_eq!(resident_bytes(&dir, "qwen4", 100), Ok(0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
