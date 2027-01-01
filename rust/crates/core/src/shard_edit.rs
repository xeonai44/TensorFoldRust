//! Replaced tensors written into a checkpoint's own shards, index and
//! config: in place when sizes hold, else by rename.
//!
//! Port of `zig/src/core/shard_edit.zig` (311 lines). The shard
//! headers parse through the safetensors reference crate (upstream's
//! own `safetensors.zig` File); the JSON walks keep the files' key
//! order (serde_json's preserve_order).

use memmap2::Mmap;
use serde_json::{json, Map, Value};
use std::fs;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use tensorfold_safetensors::{DType, SafeTensors};

/// A tensor written in place of `name`; `drop` names companions that
/// leave with it, such as an affine weight's scales (upstream
/// shard_edit.zig:8 Replacement).
pub struct Replacement<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
    pub drop: &'a [&'a str],
}

const INDEX_NAME: &str = "model.safetensors.index.json";
const SINGLE_NAME: &str = "model.safetensors";

/// The bake's failures (upstream's error set).
#[derive(Debug)]
pub enum ShardEditError {
    BadReplacement,
    BadIndex,
    BadConfig,
    BadSafetensors,
    MissingTensor,
    ShardWrite,
    SizeChanged,
    Io(std::io::Error),
}

impl From<std::io::Error> for ShardEditError {
    fn from(e: std::io::Error) -> ShardEditError {
        ShardEditError::Io(e)
    }
}

impl std::fmt::Display for ShardEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShardEditError::BadReplacement => write!(f, "a replacement's bytes do not fill its shape, or its name is not a weight"),
            ShardEditError::BadIndex => write!(f, "model.safetensors.index.json is not the expected shape"),
            ShardEditError::BadConfig => write!(f, "config.json is not the expected shape"),
            ShardEditError::BadSafetensors => write!(f, "a shard's header is not the expected shape"),
            ShardEditError::MissingTensor => write!(f, "a shard lacks a tensor an edit replaces"),
            ShardEditError::ShardWrite => write!(f, "a shard's write failed"),
            ShardEditError::SizeChanged => write!(f, "a replacement's dtype or size differs from the shard's tensor"),
            ShardEditError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ShardEditError {}

/// The first shard, index or config.json in `dir` that is a symlink or
/// has another hard link (a write in place would reach shared data), or
/// None (upstream shard_edit.zig:22 linked).
pub fn linked(dir: &Path) -> Result<Option<String>, ShardEditError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let ours =
            name.ends_with(".safetensors") || name == INDEX_NAME || name == "config.json";
        if !ours {
            continue;
        }
        let info = fs::symlink_metadata(entry.path())?;
        if info.file_type().is_symlink() || info.nlink() > 1 {
            return Ok(Some(name));
        }
    }
    Ok(None)
}

/// A shared expert's projection config.json keeps unquantized, as
/// releases up to 1.0.6 saved lessons, or None
/// (upstream `shard_edit.zig:31  pub fn plainShared`).
///
/// # Errors
/// An unreadable or malformed config.json.
pub fn plain_shared(dir: &Path) -> Result<Option<String>, ShardEditError> {
    let config_path = dir.join("config.json");
    let config: Value =
        serde_json::from_str(&fs::read_to_string(&config_path)?).map_err(|_| ShardEditError::BadConfig)?;
    for key in ["quantization", "quantization_config"] {
        let Some(q) = config.get(key).and_then(Value::as_object) else {
            continue;
        };
        for (name, value) in q {
            if name.contains("shared_experts.") && value.as_bool() == Some(false) {
                return Ok(Some(name.clone()));
            }
        }
    }
    Ok(None)
}

/// Applies `edits` at `dir`: the touched shards, then the index, then
/// config.json marks each module unquantized (upstream shard_edit.zig:35
/// bake).
pub fn bake(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), ShardEditError> {
    for r in edits {
        if r.bytes.len() != numel(r.shape) * r.dtype.size() || !r.name.ends_with(".weight") {
            return Err(ShardEditError::BadReplacement);
        }
    }
    let index_path = dir.join(INDEX_NAME);
    let index: Option<Value> = match fs::read_to_string(&index_path) {
        Ok(text) => {
            Some(serde_json::from_str(&text).map_err(|_| ShardEditError::BadIndex)?)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if let Some(ix) = &index {
        crate::checkpoint_names::plain_weight_map(ix).map_err(|_| ShardEditError::BadIndex)?;
    }
    // the edits grouped by their shard, in first-seen order (upstream's
    // insertion-ordered map)
    let mut shards: Vec<(String, Vec<&Replacement>)> = Vec::new();
    for r in edits {
        let shard = match &index {
            Some(ix) => field(field(ix, "weight_map")?, r.name)?
                .as_str()
                .ok_or(ShardEditError::BadIndex)?
                .to_string(),
            None => SINGLE_NAME.to_string(),
        };
        match shards.iter_mut().find(|(s, _)| *s == shard) {
            Some((_, list)) => list.push(r),
            None => shards.push((shard, vec![r])),
        }
    }
    let mut grown: i64 = 0;
    for (shard, list) in &shards {
        let path = dir.join(shard);
        if !in_place(&path, list)? {
            grown += rewrite_refs(&path, list)?;
        }
    }
    if let Some(ix) = &index {
        let mut root = ix.clone();
        let map = root
            .get_mut("weight_map")
            .ok_or(ShardEditError::BadIndex)?
            .as_object_mut()
            .ok_or(ShardEditError::BadIndex)?;
        for r in edits {
            for d in r.drop {
                map.remove(*d);
            }
        }
        if let Some(size) = root
            .get_mut("metadata")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.get_mut("total_size"))
        {
            if let Some(n) = size.as_i64() {
                *size = Value::from(n + grown);
            }
        }
        write_json(&index_path, &root)?;
    }
    let config_path = dir.join("config.json");
    let config: Value =
        serde_json::from_str(&fs::read_to_string(&config_path)?).map_err(|_| ShardEditError::BadConfig)?;
    if !config.is_object() {
        return Err(ShardEditError::BadConfig);
    }
    let mut config = config;
    for key in ["quantization", "quantization_config"] {
        if let Some(q) = config.get_mut(key).and_then(Value::as_object_mut) {
            for r in edits {
                q.insert(
                    r.name[..r.name.len() - ".weight".len()].to_string(),
                    Value::Bool(false),
                );
            }
        }
    }
    write_json(&config_path, &config)?;
    Ok(())
}

/// `edits` of any size into `dir`'s shards (in place if sizes hold, else
/// rewritten whole), the index total updated (upstream shard_edit.zig:105
/// grow).
///
/// # Errors
/// Malformed replacements, index or shard shape, a missing tensor, or I/O.
pub fn grow(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), ShardEditError> {
    for r in edits {
        if r.bytes.len() != numel(r.shape) * r.dtype.size() {
            return Err(ShardEditError::BadReplacement);
        }
    }
    let index_path = dir.join(INDEX_NAME);
    let index: Option<Value> = match fs::read_to_string(&index_path) {
        Ok(text) => Some(serde_json::from_str(&text).map_err(|_| ShardEditError::BadIndex)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if let Some(ix) = &index {
        crate::checkpoint_names::plain_weight_map(ix).map_err(|_| ShardEditError::BadIndex)?;
    }
    let mut shards: Vec<(String, Vec<&Replacement>)> = Vec::new();
    for r in edits {
        let shard = match &index {
            Some(ix) => field(field(ix, "weight_map")?, r.name)?
                .as_str()
                .ok_or(ShardEditError::BadIndex)?
                .to_string(),
            None => SINGLE_NAME.to_string(),
        };
        match shards.iter_mut().find(|(s, _)| *s == shard) {
            Some((_, list)) => list.push(r),
            None => shards.push((shard, vec![r])),
        }
    }
    let mut grown: i64 = 0;
    for (shard, list) in &shards {
        let path = dir.join(shard);
        if !in_place(&path, list)? {
            grown += rewrite_refs(&path, list)?;
        }
    }
    if let Some(ix) = &index {
        if grown != 0 {
            let mut root = ix.clone();
            if let Some(size) = root
                .get_mut("metadata")
                .and_then(Value::as_object_mut)
                .and_then(|m| m.get_mut("total_size"))
            {
                if let Some(n) = size.as_i64() {
                    *size = Value::from(n + grown);
                }
            }
            write_json(&index_path, &root)?;
        }
    }
    Ok(())
}

/// One shard rewritten with `edits`, tensors in their old order at
/// contiguous offsets; returns the bytes it gained (upstream
/// shard_edit.zig:246 rewrite).
///
/// # Errors
/// A missing tensor, a malformed shard, or the staged write's refusal.
pub fn rewrite(path: &Path, edits: &[Replacement<'_>]) -> Result<i64, ShardEditError> {
    let refs: Vec<&Replacement<'_>> = edits.iter().collect();
    rewrite_refs(path, &refs)
}

/// config.json in `dir` with each of `ints` set, every other key as it was
/// (upstream shard_edit.zig:140 setConfig).
///
/// # Errors
/// A malformed or missing config.json, or its write's refusal.
pub fn set_config(dir: &Path, ints: &[(&str, i64)]) -> Result<(), ShardEditError> {
    set_config_in(dir, None, ints)
}

/// config.json in `dir` with each of `ints` set inside the object `scope`
/// names (`None`: the top level), as [`set_config`] (upstream
/// shard_edit.zig:145 setConfigIn).
///
/// # Errors
/// A malformed or missing config.json, a missing scope, or its write's
/// refusal.
pub fn set_config_in(
    dir: &Path,
    scope: Option<&str>,
    ints: &[(&str, i64)],
) -> Result<(), ShardEditError> {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path)?;
    let mut config: Value = serde_json::from_str(&text).map_err(|_| ShardEditError::BadConfig)?;
    if !config.is_object() {
        return Err(ShardEditError::BadConfig);
    }
    let object = match scope {
        Some(name) => config
            .get_mut(name)
            .and_then(Value::as_object_mut)
            .ok_or(ShardEditError::BadConfig)?,
        None => config.as_object_mut().ok_or(ShardEditError::BadConfig)?,
    };
    for (key, value) in ints {
        object.insert((*key).to_string(), Value::from(*value));
    }
    write_json(&path, &config)
}

/// An integer of `dir`'s config.json, or None when it has none (upstream
/// shard_edit.zig:161 configInt).
///
/// # Errors
/// A malformed or missing config.json, or a non-integer value.
pub fn config_int(dir: &Path, key: &str) -> Result<Option<i64>, ShardEditError> {
    config_int_in(dir, None, key)
}

/// An integer of the object `scope` names in `dir`'s config.json (`None`:
/// the top level), or None when it has none (upstream shard_edit.zig:166
/// configIntIn).
///
/// # Errors
/// A malformed or missing config.json, a missing scope, or a non-integer
/// value.
pub fn config_int_in(
    dir: &Path,
    scope: Option<&str>,
    key: &str,
) -> Result<Option<i64>, ShardEditError> {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path)?;
    let config: Value = serde_json::from_str(&text).map_err(|_| ShardEditError::BadConfig)?;
    if !config.is_object() {
        return Err(ShardEditError::BadConfig);
    }
    let object = match scope {
        Some(name) => config
            .get(name)
            .and_then(Value::as_object)
            .ok_or(ShardEditError::BadConfig)?,
        None => config.as_object().ok_or(ShardEditError::BadConfig)?,
    };
    match object.get(key) {
        None => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or(ShardEditError::BadConfig),
    }
}

/// `edits` over their tensors in place, each keeping its dtype and size;
/// the index, config.json and all else stay (upstream shard_edit.zig:164
/// overwrite).
pub fn overwrite(dir: &Path, edits: &[Replacement<'_>]) -> Result<(), ShardEditError> {
    let index_path = dir.join(INDEX_NAME);
    let index: Option<Value> = match fs::read_to_string(&index_path) {
        Ok(text) => Some(serde_json::from_str(&text).map_err(|_| ShardEditError::BadIndex)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if let Some(ix) = &index {
        crate::checkpoint_names::plain_weight_map(ix).map_err(|_| ShardEditError::BadIndex)?;
    }
    for r in edits {
        let shard = match &index {
            Some(ix) => field(field(ix, "weight_map")?, r.name)?
                .as_str()
                .ok_or(ShardEditError::BadIndex)?
                .to_string(),
            None => SINGLE_NAME.to_string(),
        };
        let path = dir.join(shard);
        if !in_place(&path, &[r])? {
            return Err(ShardEditError::SizeChanged);
        }
    }
    Ok(())
}

/// A tensor of a file written whole by [`create`] (upstream shard_edit.zig:179
/// `New`).
pub struct New<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// A whole safetensors file at `path`, metadata first, published through
/// an exclusively created sibling file (upstream shard_edit.zig:182
/// `create`).
pub fn create(
    path: &Path,
    metadata: &[(&str, &str)],
    tensors: &[New<'_>],
) -> Result<(), ShardEditError> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta = Map::new();
        for (k, v) in metadata {
            meta.insert((*k).to_string(), Value::String((*v).to_string()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta));
    }
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut offset = 0usize;
    for t in tensors {
        if t.bytes.len() != numel(t.shape) * t.dtype.size() {
            return Err(ShardEditError::BadReplacement);
        }
        header.insert(
            t.name.to_string(),
            json!({
                "dtype": t.dtype.as_str(),
                "shape": t.shape,
                "data_offsets": [offset, offset + t.bytes.len()],
            }),
        );
        parts.push(t.bytes.to_vec());
        offset += t.bytes.len();
    }
    let text = Value::Object(header).to_string();
    let text_len = text.len();
    let padded = text_len.next_multiple_of(8);
    let mut head = [0u8; 8];
    head.copy_from_slice(&(padded as u64).to_le_bytes());
    let mut out: Vec<Vec<u8>> = vec![
        head.to_vec(),
        text.into_bytes(),
        vec![b' '; padded - text_len],
    ];
    out.extend(parts);
    // `write_file` takes owned parts; the file is staged and renamed.
    write_file(path, &out)
}

/// `edits` written over their tensors where they lie, if each keeps its
/// dtype and size (else false, nothing written) (upstream
/// shard_edit.zig:72 inPlace).
fn in_place(path: &Path, edits: &[&Replacement<'_>]) -> Result<bool, ShardEditError> {
    if edits.len() > 512 {
        return Ok(false);
    }
    let file = fs::File::open(path)?;
    let map = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::parse(&map).map_err(|_| ShardEditError::BadSafetensors)?;
    let data_start = data_start(&map);
    let mut places: Vec<usize> = Vec::with_capacity(edits.len());
    for r in edits {
        let Some((_, e)) = st.entries().iter().find(|(n, _)| n == r.name) else {
            return Ok(false);
        };
        if e.dtype != r.dtype || e.end - e.start != r.bytes.len() {
            return Ok(false);
        }
        for d in r.drop {
            if st.entries().iter().any(|(n, _)| n == d) {
                return Ok(false);
            }
        }
        places.push(data_start + e.start);
    }
    let fd = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|_| ShardEditError::ShardWrite)?;
    for (r, at) in edits.iter().zip(&places) {
        let mut done = 0usize;
        while done < r.bytes.len() {
            let n = fd
                .write_at(&r.bytes[done..], (at + done) as u64)
                .map_err(|_| ShardEditError::ShardWrite)?;
            if n == 0 {
                return Err(ShardEditError::ShardWrite);
            }
            done += n;
        }
    }
    fd.sync_all().map_err(|_| ShardEditError::ShardWrite)?;
    Ok(true)
}

/// One shard rewritten with `edits`, tensors in their old order at
/// contiguous offsets; returns the bytes it gained (upstream
/// shard_edit.zig:105 rewrite).
fn rewrite_refs(path: &Path, edits: &[&Replacement<'_>]) -> Result<i64, ShardEditError> {
    let file = fs::File::open(path)?;
    let map = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::parse(&map).map_err(|_| ShardEditError::BadSafetensors)?;
    let data_start = data_start(&map);
    for r in edits {
        if !st.entries().iter().any(|(n, _)| n == r.name) {
            return Err(ShardEditError::MissingTensor);
        }
    }
    let header_text =
        std::str::from_utf8(&map[8..data_start]).map_err(|_| ShardEditError::BadSafetensors)?;
    let original: Value =
        serde_json::from_str(header_text).map_err(|_| ShardEditError::BadSafetensors)?;
    if !original.is_object() {
        return Err(ShardEditError::BadSafetensors);
    }
    // the tensors in their old order (their places in the data region)
    let entries = st.entries();
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by_key(|&i| entries[i].1.start);
    let mut header = Map::new();
    if let Some(m) = original.get("__metadata__") {
        header.insert("__metadata__".to_string(), m.clone());
    }
    let mut pieces: Vec<Vec<u8>> = Vec::new();
    let mut offset = 0usize;
    let mut before = 0usize;
    for i in order {
        let (name, e) = &entries[i];
        before += e.end - e.start;
        if dropped(edits, name) {
            continue;
        }
        let r = find(edits, name);
        let (bytes, dtype, shape): (&[u8], DType, &[usize]) = match r {
            Some(x) => (x.bytes, x.dtype, x.shape),
            None => (
                &map[data_start + e.start..data_start + e.end],
                e.dtype,
                &e.shape,
            ),
        };
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype.as_str(),
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        pieces.push(bytes.to_vec());
        offset += bytes.len();
    }
    let text = Value::Object(header).to_string(); // compact, as upstream's stringify
    let text_len = text.len();
    let padded = text_len.next_multiple_of(8);
    let mut head = [0u8; 8];
    head.copy_from_slice(&(padded as u64).to_le_bytes());
    let mut out: Vec<Vec<u8>> = vec![
        head.to_vec(),
        text.into_bytes(),
        vec![b' '; padded - text_len],
    ];
    out.extend(pieces);
    write_file(path, &out)?;
    Ok(offset as i64 - before as i64)
}

/// The data region's first byte: the 8-byte header length, little
/// endian.
fn data_start(map: &[u8]) -> usize {
    8 + u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product() // the empty shape's product is 1, as upstream's
}

fn find<'a>(edits: &[&'a Replacement<'a>], name: &str) -> Option<&'a Replacement<'a>> {
    edits.iter().copied().find(|r| r.name == name)
}

fn dropped(edits: &[&Replacement<'_>], name: &str) -> bool {
    edits.iter().any(|r| r.drop.contains(&name))
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, ShardEditError> {
    v.as_object()
        .and_then(|o| o.get(key))
        .ok_or(ShardEditError::BadIndex)
}

fn write_json(path: &Path, v: &Value) -> Result<(), ShardEditError> {
    let text = serde_json::to_string_pretty(v).map_err(|_| ShardEditError::BadConfig)?;
    write_file(path, &[text.into_bytes(), b"\n".to_vec()])
}

/// `parts` to `path` through a staged sibling, synced, then renamed over
/// it; a reader sees the old file or the new one (upstream
/// shard_edit.zig:219 `const writeFile = atomic_file.replace`).
fn write_file(path: &Path, parts: &[Vec<u8>]) -> Result<(), ShardEditError> {
    let parts: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    crate::atomic_file::replace(path, &parts).map_err(|_| ShardEditError::ShardWrite)
}

#[cfg(test)]
mod tests {
    use super::{bake, linked, plain_shared, Replacement};
    use std::fs;
    use tensorfold_safetensors::{DType, SafeTensors};

    /// An affine weight becomes bf16 in its shard, its scales and
    /// biases leave the index, config marks it unquantized (upstream
    /// shard_edit.zig:236 — mirrored).
    #[test]
    fn the_bake_rewrites_a_shard_index_and_config() {
        let dir = std::env::temp_dir().join(format!("tf_shard_edit_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let head = r#"{"__metadata__":{"format":"mlx"},"a.weight":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]},
"a.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[16,20]},"a.biases":{"dtype":"BF16","shape":[2,1],
"data_offsets":[20,24]},"b.weight":{"dtype":"F32","shape":[3],"data_offsets":[24,36]}}"#;
        let mut shard = Vec::with_capacity(8 + head.len() + 36);
        shard.extend_from_slice(&(head.len() as u64).to_le_bytes());
        shard.extend_from_slice(head.as_bytes());
        shard.extend((0..36u8).collect::<Vec<_>>());
        fs::write(dir.join("model-00001-of-00001.safetensors"), &shard).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":36},"weight_map":{"a.weight":"model-00001-of-00001.safetensors",
"a.scales":"model-00001-of-00001.safetensors","a.biases":"model-00001-of-00001.safetensors",
"b.weight":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"x","quantization":{"group_size":64,"bits":4},"quantization_config":{"group_size":64,"bits":4}}"#,
        )
        .unwrap();

        let w: Vec<u8> = (0..32u8).map(|i| 100 + i).collect();
        let edit = Replacement {
            name: "a.weight",
            dtype: DType::BF16,
            shape: &[2, 8],
            bytes: &w,
            drop: &["a.scales", "a.biases"],
        };
        bake(&dir, &[edit]).unwrap();

        let shard_path = dir.join("model-00001-of-00001.safetensors");
        let bytes = fs::read(&shard_path).unwrap();
        let f = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(f.names().count(), 2);
        // the data region starts 8-aligned
        let data_start = 8 + u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!(data_start % 8, 0);
        let a = f.get("a.weight").unwrap();
        assert!(a.is(DType::BF16, &[2, 8]));
        assert_eq!(a.data, &w);
        assert_eq!(f.get("b.weight").unwrap().data, &shard[8 + head.len() + 24..]);
        assert_eq!(
            f.entries().iter().find(|(n, _)| n == "b.weight").unwrap().1.start,
            32
        );

        let ix: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("model.safetensors.index.json")).unwrap())
                .unwrap();
        let map = ix.get("weight_map").unwrap().as_object().unwrap();
        assert!(map.get("a.scales").is_none() && map.get("a.biases").is_none() && map.get("a.weight").is_some());
        assert_eq!(
            ix.get("metadata").unwrap().get("total_size").unwrap().as_i64().unwrap(),
            44
        );
        let config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        for key in ["quantization", "quantization_config"] {
            assert!(
                !config.get(key).unwrap().get("a").unwrap().as_bool().unwrap()
            );
        }

        let bad = Replacement {
            name: "b.weight",
            dtype: DType::F32,
            shape: &[4],
            bytes: &w,
            drop: &[],
        };
        assert!(matches!(bake(&dir, &[bad]), Err(super::ShardEditError::BadReplacement)));
        let missing = Replacement {
            name: "c.weight",
            dtype: DType::U8,
            shape: &[4],
            bytes: &w[0..4],
            drop: &[],
        };
        assert!(matches!(bake(&dir, &[missing]), Err(super::ShardEditError::BadIndex)));

        let _ = fs::remove_dir_all(&dir);
    }

    /// A folder whose shard is a symlink or a hard link is refused for
    /// learning; its own files pass (upstream shard_edit.zig:289 —
    /// mirrored).
    #[test]
    fn the_linked_walk_refuses_shared_files() {
        let dir = std::env::temp_dir().join(format!("tf_shard_linked_{}", std::process::id()));
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        for name in [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "blobs/b2",
            "notes.txt",
        ] {
            fs::write(dir.join(name), "x").unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink("model-00001-of-00002.safetensors", dir.join("readme-link"))
            .unwrap();
        assert_eq!(linked(&dir).unwrap(), None);
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            "blobs/b2",
            dir.join("model-00002-of-00002.safetensors"),
        )
        .unwrap();
        assert_eq!(
            linked(&dir).unwrap().as_deref(),
            Some("model-00002-of-00002.safetensors")
        );
        fs::remove_file(dir.join("model-00002-of-00002.safetensors")).unwrap();
        fs::hard_link(blobs.join("b2"), dir.join("model-00002-of-00002.safetensors")).unwrap();
        assert_eq!(
            linked(&dir).unwrap().as_deref(),
            Some("model-00002-of-00002.safetensors")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A shared expert an earlier release saved unquantized is found;
    /// quantized ones and other modules pass (upstream
    /// `shard_edit_link_test.zig:34`).
    #[test]
    fn a_shared_expert_saved_unquantized_is_found_and_quantized_ones_pass() {
        let dir = std::env::temp_dir().join(format!("tf_shard_plain_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"quantization":{"group_size":64,"bits":4,"backbone.layers.9.mixer.out_proj":false}}"#,
        )
        .unwrap();
        assert_eq!(plain_shared(&dir).unwrap(), None);
        fs::write(
            dir.join("config.json"),
            r#"{"quantization":{"group_size":64,"bits":4,"backbone.layers.15.mixer.shared_experts.down_proj":false}}"#,
        )
        .unwrap();
        assert_eq!(
            plain_shared(&dir).unwrap().as_deref(),
            Some("backbone.layers.15.mixer.shared_experts.down_proj")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
