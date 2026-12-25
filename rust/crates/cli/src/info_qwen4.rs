//! Inspect the Qwen4 TFQ5 export using its on-disk layout, independently of
//! GPU availability.
//!
//! Port of `zig/src/cli/info_qwen4.zig` (118 lines).

use std::io::Write;
use std::path::Path;

const TABLES: &str = "pw_v5_tables.bin";

/// A TFQ5 pack's header: PWV5 tables or a TFP5 routed-expert shard, little
/// endian magic then format version 5.
///
/// Upstream: `info_qwen4.zig:24  fn packedBytes`.
fn packed_bytes(dir: &Path, name: &str, magic: u32) -> Result<u64, &'static str> {
    let mut file = std::fs::File::open(dir.join(name)).map_err(io_name)?;
    use std::io::Read;
    let mut head = [0u8; 8];
    file.read_exact(&mut head)
        .map_err(|_| "InvalidTfq5Header")?;
    if u32::from_le_bytes(head[..4].try_into().expect("4 bytes")) != magic
        || u32::from_le_bytes(head[4..8].try_into().expect("4 bytes"))
            != tensorfold_core::tfq5_format::FORMAT_VERSION
    {
        return Err("InvalidTfq5Header");
    }
    Ok(file.metadata().map_err(io_name)?.len())
}

/// The Zig `@errorName` for an I/O error: FileNotFound for the missing-shard
/// case; other I/O keeps a readable suffix.
fn io_name(e: std::io::Error) -> &'static str {
    if e.kind() == std::io::ErrorKind::NotFound {
        "FileNotFound"
    } else {
        "Io"
    }
}

/// The checkpoint's shards, as `checkpoint.shardFiles` finds them: the
/// index's unique weight-map files, else every `model*.safetensors`.
///
/// Upstream: `checkpoint.zig:19  pub fn shardFiles`.
fn shard_files(dir: &Path) -> Result<Vec<String>, &'static str> {
    let index = dir.join("model.safetensors.index.json");
    if let Ok(text) = std::fs::read_to_string(&index) {
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|_| "Json")?;
        let map = value
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or("BadIndex")?;
        let mut names: Vec<String> = map
            .values()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_string)
            .collect();
        names.sort();
        names.dedup();
        if names.is_empty() {
            return Err("NoSafetensors");
        }
        return Ok(names);
    }
    let entries = std::fs::read_dir(dir).map_err(io_name)?;
    let mut names: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("model") && name.ends_with(".safetensors") {
            names.push(name);
        }
    }
    if names.is_empty() {
        return Err("NoSafetensors");
    }
    names.sort();
    Ok(names)
}

/// Returns null for checkpoints which belong to the ordinary Flash Next info path.
///
/// Upstream: `info_qwen4.zig:34  pub fn report`.
pub fn report(out: &mut dyn Write, path: &Path, bytes: &[u8]) -> Result<Option<u8>, std::io::Error> {
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return Ok(None);
    };
    let Some(text) = config.get("text_config").and_then(serde_json::Value::as_object) else {
        return Ok(None);
    };
    let hidden = text.get("hidden_size").and_then(serde_json::Value::as_u64).unwrap_or(0);
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if model_type != "qwen4_moe" || hidden != 2048 {
        return Ok(None);
    }
    let layers = text
        .get("num_hidden_layers")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let has_moe = path.join("moe_L00.tffp5").exists();
    let has_tables = path.join(TABLES).exists();
    if !has_moe && !has_tables {
        return Ok(None);
    }
    if layers == 0 {
        out.write_all(b"invalid text_config.num_hidden_layers for packed experts\n")?;
        return Ok(Some(1));
    }
    let mut total = match packed_bytes(
        path,
        TABLES,
        tensorfold_core::tfq5_format::MAGIC_PWV5,
    ) {
        Ok(n) => n,
        Err(name) => {
            writeln!(out, "{TABLES}: {name}")?;
            return Ok(Some(1));
        }
    };
    for layer in 0..layers {
        let name = format!("moe_L{layer:02}.tffp5");
        match packed_bytes(path, &name, tensorfold_core::tfq5_format::MAGIC_TFP5) {
            Ok(size) => {
                total = total
                    .checked_add(size)
                    .ok_or_else(|| std::io::Error::other("overflow"))?;
            }
            Err(why) => {
                writeln!(out, "{name}: {why}")?;
                return Ok(Some(1));
            }
        }
    }
    let shards = match shard_files(path) {
        Ok(s) => s,
        Err(name) => {
            writeln!(out, "{name}: {name}")?;
            return Ok(Some(1));
        }
    };
    for shard in shards {
        match std::fs::metadata(path.join(&shard)) {
            Ok(meta) => {
                total = total
                    .checked_add(meta.len())
                    .ok_or_else(|| std::io::Error::other("overflow"))?;
            }
            Err(e) => {
                writeln!(out, "{shard}: {}", io_name(e))?;
                return Ok(Some(1));
            }
        }
    }
    writeln!(
        out,
        "family: Qwen4 MoE (qwen4_moe)\nformat: TFQ5 ({layers} TFP5 routed-expert shards)"
    )?;
    if let Some(context) = text
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
    {
        writeln!(out, "context: {context}")?;
    }
    writeln!(
        out,
        "weights: {:.2} GiB ({total} bytes)",
        total as f64 / (1u64 << 30) as f64
    )?;
    out.write_all(b"startup budget: not priced (stored bytes include disk-backed embeddings)\n")?;
    Ok(Some(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("tf-info-qwen4-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Upstream: `info_qwen4.zig:86  test "info prints family, nested context and stored weights for packed Qwen4 experts"`.
    #[test]
    fn info_prints_family_nested_context_and_stored_weights_for_packed_qwen4_experts() {
        let dir = scratch("packed");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":2,"max_position_embeddings":1048576}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model.safetensors","b":"model.safetensors","c":"ngram.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), b"backbone").unwrap();
        std::fs::write(dir.join("ngram.safetensors"), b"ngram").unwrap();
        std::fs::write(dir.join("moe_L00.tffp5"), b"TFP5\x05\x00\x00\x00").unwrap();
        std::fs::write(dir.join("moe_L01.tffp5"), b"TFP5\x05\x00\x00\x00").unwrap();
        std::fs::write(dir.join("pw_v5_tables.bin"), b"PWV5\x05\x00\x00\x00").unwrap();
        let bytes = std::fs::read(dir.join("config.json")).unwrap();
        let mut out = Vec::new();
        assert_eq!(report(&mut out, &dir, &bytes).unwrap(), Some(0));
        let text = String::from_utf8(out).unwrap();
        for line in [
            "Qwen4 MoE (qwen4_moe)",
            "TFQ5 (2 TFP5 routed-expert shards)",
            "context: 1048576",
            "(37 bytes)",
            "startup budget: not priced",
        ] {
            assert!(text.contains(line), "missing {line:?} in:\n{text}");
        }

        std::fs::remove_file(dir.join("ngram.safetensors")).unwrap();
        let mut missing = Vec::new();
        assert_eq!(report(&mut missing, &dir, &bytes).unwrap(), Some(1));
        assert!(
            String::from_utf8(missing).unwrap().contains("ngram.safetensors: FileNotFound")
        );

        std::fs::write(dir.join("moe_L01.tffp5"), b"TFP5").unwrap();
        let mut truncated = Vec::new();
        assert_eq!(report(&mut truncated, &dir, &bytes).unwrap(), Some(1));
        assert!(
            String::from_utf8(truncated)
                .unwrap()
                .contains("moe_L01.tffp5: InvalidTfq5Header")
        );

        std::fs::remove_file(dir.join("moe_L01.tffp5")).unwrap();
        let mut incomplete = Vec::new();
        assert_eq!(report(&mut incomplete, &dir, &bytes).unwrap(), Some(1));
        assert!(String::from_utf8(incomplete).unwrap().contains("moe_L01.tffp5"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
