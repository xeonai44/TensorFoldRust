//! Pack bytes on disk carry a source identity, and a reader refuses a pack
//! from another checkpoint.
//!
//! Port of `zig/src/families/flashnext/pack_io.zig` (335 lines). The
//! upstream Io.Mapper shrinks to the port's reads through the file API —
//! the hashes see the same bytes.

use sha2::{Digest, Sha256};
use tensorfold_core::DType;
use tensorfold_safetensors::MAX_RANK;

/// Why a pack read refused.
#[derive(Debug, PartialEq)]
pub enum PackError {
    BadPack,
    Io,
    Json,
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PackError::BadPack => write!(f, "bad pack"),
            PackError::Io => write!(f, "the pack or shard would not read"),
            PackError::Json => write!(f, "bad pack json"),
        }
    }
}

impl std::error::Error for PackError {}

/// One file's tensors stay resident until written.
///
/// Upstream: pack_io.zig:7  Out.
#[derive(Default)]
pub struct Out {
    pub names: Vec<String>,
    pub dtypes: Vec<&'static str>,
    pub shapes: Vec<Vec<usize>>,
    pub blobs: Vec<Vec<u8>>,
}

impl Out {
    pub fn init() -> Out {
        Out::default()
    }

    /// Upstream: pack_io.zig:27  put.
    pub fn put(&mut self, name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.names.push(name.to_string());
        self.dtypes.push(dtype);
        self.shapes.push(shape.to_vec());
        self.blobs.push(bytes);
    }

    /// Writes the file with `source` recorded under __metadata__ so a
    /// reader can refuse a pack from another checkpoint.
    ///
    /// Upstream: pack_io.zig:37  write.
    pub fn write(&self, path: &str, source: &str) -> Result<(), PackError> {
        let mut head = String::from("{\"__metadata__\":{\"tf_source\":");
        head.push_str(&json_string(source));
        head.push('}');
        let mut at: usize = 0;
        for (((name, dtype), shape), bytes) in self
            .names
            .iter()
            .zip(self.dtypes.iter())
            .zip(self.shapes.iter())
            .zip(self.blobs.iter())
        {
            head.push_str(&format!(",\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":["));
            for (j, d) in shape.iter().enumerate() {
                head.push_str(&format!("{}{d}", if j == 0 { "" } else { "," }));
            }
            head.push_str(&format!("],\"data_offsets\":[{at},{}]}}", at + bytes.len()));
            at += bytes.len();
        }
        head.push('}');
        let mut file = std::fs::File::create(path).map_err(|_| PackError::Io)?;
        use std::io::Write;
        let mut len = [0u8; 8];
        len[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
        file.write_all(&len).map_err(|_| PackError::Io)?;
        file.write_all(head.as_bytes()).map_err(|_| PackError::Io)?;
        for b in &self.blobs {
            file.write_all(b).map_err(|_| PackError::Io)?;
        }
        Ok(())
    }
}

/// Upstream: pack_io.zig:70  writeJsonString.
fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One checkpoint shard's contribution to the pack's source identity.
///
/// Upstream: pack_io.zig:87  ShardId.
#[derive(Clone)]
pub struct ShardId {
    pub name: String,
    pub size: u64,
    pub header_sha256: [u8; 32],
}

/// A mapped shard's bytes with its true file size (a mapped region can
/// round up to the page).
///
/// Upstream: pack_io.zig:92  MappedShard.
pub struct MappedShard {
    pub name: String,
    pub size: u64,
    pub bytes: Vec<u8>,
}

/// A shard's true size and safetensors header, without its tensor payload.
#[derive(Clone, Debug)]
pub struct ShardHeader {
    pub name: String,
    pub size: u64,
    /// The eight-byte header length followed by exactly the JSON header bytes.
    pub head: Vec<u8>,
}

impl ShardHeader {
    /// Read only the header prefix needed by identity and pack-source checks.
    pub fn read(path: impl AsRef<std::path::Path>, name: &str) -> Result<ShardHeader, PackError> {
        use std::io::Read;

        let path = path.as_ref();
        let mut file = std::fs::File::open(path).map_err(|_| PackError::Io)?;
        let size = file.metadata().map_err(|_| PackError::Io)?.len();
        if size < 8 {
            return Err(PackError::BadPack);
        }
        let mut head = vec![0u8; 8];
        file.read_exact(&mut head).map_err(|_| PackError::Io)?;
        let header_bytes = u64::from_le_bytes(head[..8].try_into().unwrap()) as usize;
        let total = 8usize.checked_add(header_bytes).ok_or(PackError::BadPack)?;
        if total as u64 > size {
            return Err(PackError::BadPack);
        }
        head.resize(total, 0);
        file.read_exact(&mut head[8..]).map_err(|_| PackError::Io)?;
        Ok(ShardHeader {
            name: name.to_string(),
            size,
            head,
        })
    }

    /// The JSON header without its eight-byte length prefix.
    pub fn json(&self) -> &[u8] {
        &self.head[8..]
    }
}

/// Upstream: pack_io.zig:99  hashBytes.
pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

/// The identity's canonical text: the index file's hash, then each shard's
/// name, size and header hash by name.
///
/// Upstream: pack_io.zig:106  identityString.
pub fn identity_string(index_sha256: Option<[u8; 32]>, shards: &[ShardId]) -> String {
    let mut sorted = shards.to_vec();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let mut w = String::new();
    match index_sha256 {
        Some(h) => w.push_str(&format!("index {}\n", hex(&h))),
        None => w.push_str("index absent\n"),
    }
    for s in &sorted {
        w.push_str(&format!("shard {} {} {}\n", s.name, s.size, hex(&s.header_sha256)));
    }
    w
}

fn hex(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// The header length from a safetensors file's first eight bytes.
///
/// Upstream: pack_io.zig:130  headerLen.
fn header_len(memory: &[u8]) -> Result<usize, PackError> {
    if memory.len() < 8 {
        return Err(PackError::BadPack);
    }
    let hl = u64::from_le_bytes(memory[0..8].try_into().unwrap()) as usize;
    if hl > memory.len() - 8 {
        return Err(PackError::BadPack);
    }
    Ok(hl)
}

/// Canonical identity text comes from the index bytes and each shard's
/// bytes, shared by builder and engine.
///
/// Upstream: pack_io.zig:143  identityFromMapped.
pub fn identity_from_mapped(index_bytes: Option<&[u8]>, shards: &[MappedShard]) -> Result<String, PackError> {
    let mut ids: Vec<ShardId> = Vec::new();
    for s in shards {
        if s.size < 8 {
            return Err(PackError::BadPack);
        }
        let size = s.size as usize;
        if s.bytes.len() < size {
            return Err(PackError::BadPack);
        }
        let hl = header_len(&s.bytes[0..size]).map_err(|_| PackError::BadPack)?;
        ids.push(ShardId {
            name: s.name.clone(),
            size: s.size,
            header_sha256: hash_bytes(&s.bytes[8..8 + hl]),
        });
    }
    Ok(identity_string(index_bytes.map(hash_bytes), &ids))
}

/// Canonical identity text from header-only shard reads.
pub fn identity_from_headers(
    index_bytes: Option<&[u8]>,
    shards: &[ShardHeader],
) -> Result<String, PackError> {
    let mut ids = Vec::with_capacity(shards.len());
    for shard in shards {
        // `ShardHeader::read` has already checked the complete prefix bounds.
        ids.push(ShardId {
            name: shard.name.clone(),
            size: shard.size,
            header_sha256: hash_bytes(shard.json()),
        });
    }
    Ok(identity_string(index_bytes.map(hash_bytes), &ids))
}

/// A checkpoint identity is the index hash plus each shard size and header
/// hash.
///
/// Upstream: pack_io.zig:158  sourceIdentity — the port reads the files
/// through the fs (upstream maps them; the hashes see the same bytes).
pub fn source_identity(model_dir: &str) -> Result<String, PackError> {
    let index_path = format!("{model_dir}/model.safetensors.index.json");
    let index_bytes = match std::fs::read(&index_path) {
        Ok(bytes) => Some(bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => return Err(PackError::BadPack),
    };
    let Some(index_bytes) = index_bytes else {
        return identity_from_headers(None, &[]);
    };
    let parsed: serde_json::Value =
        serde_json::from_slice(&index_bytes).map_err(|_| PackError::BadPack)?;
    let weight_map = parsed
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or(PackError::BadPack)?;
    let mut names: Vec<&str> = Vec::new();
    for v in weight_map.values() {
        let name = v.as_str().ok_or(PackError::BadPack)?;
        if !names.contains(&name) {
            names.push(name);
        }
    }
    let mut shards = Vec::with_capacity(names.len());
    for name in &names {
        shards.push(ShardHeader::read(format!("{model_dir}/{name}"), name)?);
    }
    identity_from_headers(Some(&index_bytes), &shards)
}

/// Whether the pack file at `pack_path` carries `model_dir`'s identity.
///
/// Upstream: pack_io.zig:214  checkSource.
pub fn check_source(pack_path: &str, model_dir: &str) -> Result<(), PackError> {
    let header = ShardHeader::read(pack_path, "pack")?;
    let identity = source_identity(model_dir)?;
    check_source_mapped(&header.head, &identity, pack_path)
}

/// Upstream: pack_io.zig:233  checkSourceMapped — the pack's __metadata__
/// tf_source against the identity text.
pub fn check_source_mapped(pack_bytes: &[u8], identity: &str, name: &str) -> Result<(), PackError> {
    if pack_bytes.len() < 8 {
        return Err(PackError::BadPack);
    }
    let hl = header_len(pack_bytes).map_err(|_| PackError::BadPack)?;
    let recorded = recorded_source(&pack_bytes[8..8 + hl])?;
    let Some(recorded) = recorded else {
        // a pack with no recorded source loads with one warning (every dump
        // the Python tool makes has none)
        eprintln!("pack {name} has no recorded source; skipping the identity check");
        return Ok(());
    };
    if recorded != identity {
        eprintln!("flashnext: pack {name} is from another checkpoint");
        return Err(PackError::BadPack);
    }
    Ok(())
}

/// The pack header's recorded source: the __metadata__ tf_source string, or
/// None when the pack carries none (upstream pack_io.zig:76  recordedSource,
/// whose PackHasNoSource the checks turn into the warning path).
fn recorded_source(header_json: &[u8]) -> Result<Option<String>, PackError> {
    let text = std::str::from_utf8(header_json).map_err(|_| PackError::BadPack)?;
    let parsed: serde_json::Value = serde_json::from_str(text).map_err(|_| PackError::BadPack)?;
    let Some(meta) = parsed.get("__metadata__").and_then(|m| m.as_object()) else {
        return Ok(None);
    };
    match meta.get("tf_source").and_then(|s| s.as_str()) {
        Some(s) => Ok(Some(s.to_string())),
        None => Ok(None),
    }
}

/// The pack metadata's entry type (the port's own read-back type).
pub struct PackEntry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Reads a pack file's tensors (the port's read-back for the pack tests).
pub fn read_pack(pack_bytes: &[u8]) -> Result<(String, Vec<PackEntry>), PackError> {
    if pack_bytes.len() < 8 {
        return Err(PackError::BadPack);
    }
    let hl = header_len(pack_bytes).map_err(|_| PackError::BadPack)?;
    let head = &pack_bytes[8..8 + hl];
    let parsed: serde_json::Value = serde_json::from_slice(head).map_err(|_| PackError::BadPack)?;
    let source = parsed
        .get("__metadata__")
        .and_then(|m| m.get("tf_source"))
        .and_then(|v| v.as_str())
        .ok_or(PackError::BadPack)?
        .to_string();
    let mut entries = Vec::new();
    for (name, spec) in parsed.as_object().ok_or(PackError::BadPack)? {
        if name == "__metadata__" {
            continue;
        }
        let dtype = match spec.get("dtype").and_then(|d| d.as_str()) {
            Some("U32") => DType::U32,
            Some("BF16") => DType::BF16,
            Some("F32") => DType::F32,
            _ => return Err(PackError::BadPack),
        };
        let shape: Vec<usize> = spec
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or(PackError::BadPack)?
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect();
        if shape.len() > MAX_RANK {
            return Err(PackError::BadPack);
        }
        let offs = spec.get("data_offsets").and_then(|o| o.as_array()).ok_or(PackError::BadPack)?;
        let b: usize = offs[0].as_u64().ok_or(PackError::BadPack)? as usize;
        let e: usize = offs[1].as_u64().ok_or(PackError::BadPack)? as usize;
        if e < b || 8 + hl + e > pack_bytes.len() {
            return Err(PackError::BadPack);
        }
        entries.push(PackEntry {
            dtype,
            shape,
            data: pack_bytes[8 + hl + b..8 + hl + e].to_vec(),
        });
    }
    Ok((source, entries))
}

/// Whether the pack cache beside the checkpoint still serves: the decode
/// and mlx packs' heads check against `identity` (upstream pack_io.zig:307
/// packsReady).
pub fn packs_ready(cache_dir: &str, identity: &str) -> bool {
    for name in ["pack.safetensors", "pack_mlx.safetensors"] {
        let path = format!("{cache_dir}/{name}");
        let Ok(header) = ShardHeader::read(&path, name) else {
            return false;
        };
        if check_source_mapped(&header.head, identity, &path).is_err() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own pin: the pack write/read-back round-trips with the
    /// source recorded, and a pack from another checkpoint refuses.
    #[test]
    fn the_pack_round_trips_and_refuses_another_checkpoint() {
        let mut out = Out::init();
        out.put("head.wq", "U32", &[4, 8], (1..=32u8).collect());
        out.put("head.sbt", "BF16", &[2, 4, 2], vec![0x42u8; 16]);
        let dir = std::env::temp_dir().join(format!("flash-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pack.safetensors");
        out.write(path.to_str().unwrap(), "index absent\n").unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (source, entries) = read_pack(&bytes).unwrap();
        assert_eq!("index absent\n", source);
        assert_eq!(2, entries.len());
        assert_eq!(DType::U32, entries[0].dtype);
        assert_eq!(vec![4, 8], entries[0].shape);
        assert_eq!((1..=32u8).collect::<Vec<u8>>(), entries[0].data);
        // the identity check: same text passes, another refuses
        check_source_mapped(&bytes, "index absent\n", "pack").unwrap();
        assert!(check_source_mapped(&bytes, "index gone\n", "pack").is_err());
        // the json escapes
        assert_eq!("\"a\\\"b\"", json_string("a\"b"));
        assert_eq!("\"a\\\\b\\nc\"", json_string("a\\b\nc"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The identity text: the index hash first, then the shards by name.
    #[test]
    fn the_identity_text_sorts_and_hashes() {
        let shards = vec![
            ShardId { name: "b.safetensors".into(), size: 10, header_sha256: [1; 32] },
            ShardId { name: "a.safetensors".into(), size: 20, header_sha256: [2; 32] },
        ];
        let text = identity_string(Some([3; 32]), &shards);
        assert!(text.starts_with(&format!("index {}\n", hex(&[3; 32]))));
        assert!(text.contains("shard a.safetensors 20 "));
        assert!(text.contains("shard b.safetensors 10 "));
        let a = text.find("shard a.").unwrap();
        let b = text.find("shard b.").unwrap();
        assert!(a < b);
        // an absent index says so
        assert!(identity_string(None, &[]).starts_with("index absent\n"));
        // the mapped identity over the bytes matches the same path
        let mapped = MappedShard { name: "a.safetensors".into(), size: 8 + 2 + 4, bytes: {
            let mut v = vec![0u8; 8 + 2 + 4];
            v[..8].copy_from_slice(&2u64.to_le_bytes());
            v[8..10].copy_from_slice(b"{}");
            v
        } };
        let text2 = identity_from_mapped(None, &[mapped]).unwrap();
        assert!(text2.contains("shard a.safetensors "));
    }

    #[test]
    fn shard_header_reads_ignore_the_tensor_payload() {
        let json = br#"{"w":{"dtype":"U8","shape":[1048576],"data_offsets":[0,1048576]}}"#;
        let mut bytes = vec![0u8; 8 + json.len() + 1_048_576];
        bytes[..8].copy_from_slice(&(json.len() as u64).to_le_bytes());
        bytes[8..8 + json.len()].copy_from_slice(json);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-header-read-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let header = ShardHeader::read(&path, "a.safetensors").unwrap();
        let mapped = MappedShard {
            name: "a.safetensors".into(),
            size: bytes.len() as u64,
            bytes,
        };
        let expected = identity_from_mapped(None, std::slice::from_ref(&mapped)).unwrap();
        let actual = identity_from_headers(None, std::slice::from_ref(&header)).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(header.head.len(), 8 + json.len());
        assert_eq!(header.size, mapped.size);
        assert_eq!(actual, expected);
    }
}
