//! EXLR8 release folders: the card's dense, vocab, MTP and PLE files as one
//! host-admitted checkpoint layout.
//!
//! Port of the host admission of `zig/src/families/qwen4/exlr8_release.zig`
//! (160 lines): the release marker (`is`/`matches`), the card files'
//! `exlr8-v2`/`exlr8-v4` metadata gate (`plain`), `__pad.N` removal (`add`),
//! the FP8 PLE shard listing (`shards`), the `g6ple-v1` sidecar validation
//! and header construction (`table`), and the folder walk (`open`).
//!
//! Labelled adaptations: checkpoint mmap/`Checkpoint` construction is
//! excluded, so [`plan`] admits the same files into host descriptors by
//! reading only the safetensors header and streaming the sidecar table's
//! SHA256; Zig's arena/`std.Io` become owned `Vec`/`std::fs`; missing dense
//! files still refuse by name and sidecar refusals keep the sidecar name.
//! Wiring the plan into `reader.Reader`/`core.Checkpoint` stays a gap until
//! the mapped reader tranche.

use crate::config::Config;
use crate::fields::{Problem, UnsupportedQwen4};
use crate::weights::Namespace;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::{self, Entry};

/// The card's dense files; MTP and the PLE table are added when the folder
/// holds them (exlr8_release.zig:9 dense).
pub const DENSE: [&str; 2] = ["exlr8-dense.safetensors", "exlr8-vocab.safetensors"];

/// The optional MTP file beside the dense files (exlr8_release.zig:22).
pub const MTP: &str = "exlr8-mtp.safetensors";

/// The release marker's relative path (exlr8_release.zig:13).
pub const MARKER: &str = "dense/exlr8-vocab.safetensors";

/// The sidecar's relative path for one PLE layer
/// (exlr8_release.zig:29).
pub fn sidecar_name(layer: usize) -> String {
    format!("ple/exlr8-ple-L{layer:03}.json")
}

fn has(dir: &Path, rel: &str) -> bool {
    std::fs::metadata(dir.join(rel)).is_ok()
}

/// A release folder: dense/exlr8-vocab.safetensors is there
/// (exlr8_release.zig:13 is).
pub fn is(dir: &Path) -> bool {
    has(dir, MARKER)
}

/// Only the release marker changes dispatch (exlr8_release.zig:18 matches).
pub fn matches(dir: &Path, tag: &str) -> bool {
    tag == "qwen4_exp" && is(dir)
}

/// The plan's refusal: the named `UnsupportedQwen4`, an I/O failure, or
/// the safetensors header's own error.
#[derive(Debug)]
pub enum Error {
    Unsupported(UnsupportedQwen4),
    Io(std::io::Error),
    Safetensors(safetensors::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unsupported(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
            Error::Safetensors(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<UnsupportedQwen4> for Error {
    fn from(e: UnsupportedQwen4) -> Error {
        Error::Unsupported(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<safetensors::Error> for Error {
    fn from(e: safetensors::Error) -> Error {
        Error::Safetensors(e)
    }
}

/// One admitted safetensors file of the plan (its bare card name, its path
/// and its header entries with pads removed).
#[derive(Clone, Debug)]
pub struct AdmittedFile {
    pub name: String,
    pub path: PathBuf,
    pub entries: Vec<(String, Entry)>,
}

/// The card's BF16 PLE table header: shards back to back in one headerless
/// file (exlr8_release.zig:118 table's `st.File`).
#[derive(Clone, Debug)]
pub struct Table {
    pub path: PathBuf,
    pub sidecar: String,
    pub entries: Vec<(String, Entry)>,
}

/// The admitted release folder: the safetensors files in upstream `open`
/// order and the PLE table(s) it constructs.
#[derive(Clone, Debug)]
pub struct Plan {
    pub files: Vec<AdmittedFile>,
    pub tables: Vec<Table>,
}

/// The file's `format` is an EXLR8 one and no `matrices` (trellis, int4,
/// fp8 records) needs a decoder here (exlr8_release.zig:74 plain).
pub fn check_plain(header_json: &str, name: &str, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    let Ok(root) = serde_json::from_str::<serde_json::Value>(header_json) else {
        return Err(p.reject(name));
    };
    let Some(root) = root.as_object() else {
        return Err(p.reject(name));
    };
    let Some(meta) = root
        .get("__metadata__")
        .and_then(serde_json::Value::as_object)
    else {
        return Err(p.reject(name));
    };
    if meta.contains_key("matrices") {
        return Err(p.reject(name));
    }
    let Some(format) = meta.get("format").and_then(serde_json::Value::as_str) else {
        return Err(p.reject(name));
    };
    if format != "exlr8-v2" && format != "exlr8-v4" {
        return Err(p.reject(name));
    }
    Ok(())
}

/// One card file: FORMAT.md's `__pad.N` gaps (U8 vectors) leave the index,
/// and any other pad description is refused by name
/// (exlr8_release.zig:59 add's pad loop).
pub fn strip_pads(
    entries: Vec<(String, Entry)>,
    p: &mut Problem,
) -> Result<Vec<(String, Entry)>, UnsupportedQwen4> {
    let mut kept = Vec::with_capacity(entries.len());
    for (key, e) in entries {
        if !key.starts_with("__pad.") {
            kept.push((key, e));
            continue;
        }
        if e.dtype != DType::U8 || e.shape.len() != 1 {
            return Err(p.reject(&key));
        }
    }
    Ok(kept)
}

/// The k4 card's FP8 PLE shards, ple-fp8-NNNNN-of-NNNNN.safetensors at the
/// root, in name order (exlr8_release.zig:95 shards).
pub fn filter_shards(
    names: &[String],
    side: &str,
    p: &mut Problem,
) -> Result<Vec<String>, UnsupportedQwen4> {
    let mut picked: Vec<String> = names
        .iter()
        .filter(|n| n.starts_with("ple-fp8-") && n.ends_with(".safetensors"))
        .cloned()
        .collect();
    if picked.is_empty() {
        return Err(p.reject(side));
    }
    picked.sort();
    Ok(picked)
}

/// The directory's FP8 PLE shard names (directory walk of `shards`).
fn shard_names(dir: &Path, side: &str, p: &mut Problem) -> Result<Vec<String>, Error> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(name) = entry.file_name().to_str() {
            names.push(name.to_string());
        }
    }
    Ok(filter_shards(&names, side, p)?)
}

fn header_bytes(path: &Path, name: &str, p: &mut Problem) -> Result<(String, usize), Error> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(p.reject(name).into());
        }
        Err(e) => return Err(Error::Io(e)),
    };
    let size = file.metadata()?.len();
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)?;
    let header_len = u64::from_le_bytes(len_bytes);
    let header_len = safetensors::header_size(header_len, size)?;
    let data_len = usize::try_from(size - 8 - header_len as u64)
        .map_err(|_| safetensors::Error::BadSafetensors)?;
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    let header = String::from_utf8(header).map_err(|_| safetensors::Error::NotUtf8)?;
    Ok((header, data_len))
}

/// Admit one card safetensors file: open its header (never mmap), check the
/// EXLR8 metadata, parse its entries and remove pads
/// (exlr8_release.zig:59 add).
pub fn admit_file(path: &Path, name: &str, p: &mut Problem) -> Result<AdmittedFile, Error> {
    let (header, data_len) = header_bytes(path, name, p)?;
    check_plain(&header, name, p)?;
    let entries =
        safetensors::parse_header_options(&header, data_len, safetensors::ParseOptions::default())?;
    let entries = strip_pads(entries, p)?;
    Ok(AdmittedFile {
        name: name.to_string(),
        path: path.to_path_buf(),
        entries,
    })
}

fn side_u64(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u64> {
    o.get(key).and_then(serde_json::Value::as_u64)
}

fn side_usize(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<usize> {
    usize::try_from(side_u64(o, key)?).ok()
}

const SIDECAR_KEYS: [&str; 13] = [
    "format",
    "layer",
    "dtype",
    "source_dtype",
    "rows",
    "dim",
    "row_bytes",
    "file",
    "file_bytes",
    "shards",
    "shard_rows",
    "sharded",
    "sha256",
];

/// Parses the `g6ple-v1` sidecar strictly: every upstream field must be
/// present with its type and any other key is refused
/// (exlr8_release.zig:100 Sidecar).
fn parse_sidecar(
    text: &str,
    side: &str,
    p: &mut Problem,
) -> Result<serde_json::Map<String, serde_json::Value>, UnsupportedQwen4> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return Err(p.reject(side));
    };
    let Some(o) = value.as_object() else {
        return Err(p.reject(side));
    };
    if o.keys().any(|k| !SIDECAR_KEYS.contains(&k.as_str())) || o.len() != SIDECAR_KEYS.len() {
        return Err(p.reject(side));
    }
    Ok(o.clone())
}

fn decode_hex(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn sha256_file(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

fn read_limited(path: &Path, limit: usize) -> std::io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if out.len() + n > limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "sidecar over limit",
            ));
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

/// The card's BF16 PLE table: its shards back to back in one headerless
/// file, named as the family reads them (exlr8_release.zig:118 table).
///
/// `dir` holds the sidecar and `ple/` table file; the sidecar fields, file
/// length and SHA256 are all checked before any entry is emitted.
pub fn admit_table(
    dir: &Path,
    side: &str,
    layer: usize,
    c: &Config,
    p: &mut Problem,
) -> Result<Table, Error> {
    let side_path = dir.join(side);
    let text = match read_limited(&side_path, 1 << 20) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => return Err(p.reject(side).into()),
        },
        Err(_) => return Err(p.reject(side).into()),
    };
    let s = parse_sidecar(&text, side, p)?;
    let Some(format) = s.get("format").and_then(serde_json::Value::as_str) else {
        return Err(p.reject(side).into());
    };
    let Some(s_layer) = side_usize(&s, "layer") else {
        return Err(p.reject(side).into());
    };
    let Some(dtype) = s.get("dtype").and_then(serde_json::Value::as_str) else {
        return Err(p.reject(side).into());
    };
    if s.get("source_dtype")
        .and_then(serde_json::Value::as_str)
        .is_none()
    {
        return Err(p.reject(side).into());
    }
    let Some(rows) = side_usize(&s, "rows") else {
        return Err(p.reject(side).into());
    };
    let Some(dim_field) = side_usize(&s, "dim") else {
        return Err(p.reject(side).into());
    };
    let Some(row_bytes) = side_usize(&s, "row_bytes") else {
        return Err(p.reject(side).into());
    };
    let Some(file) = s.get("file").and_then(serde_json::Value::as_str) else {
        return Err(p.reject(side).into());
    };
    let Some(file_bytes) = side_u64(&s, "file_bytes") else {
        return Err(p.reject(side).into());
    };
    let Some(shards) = side_usize(&s, "shards") else {
        return Err(p.reject(side).into());
    };
    let Some(shard_rows) = s.get("shard_rows").and_then(serde_json::Value::as_array) else {
        return Err(p.reject(side).into());
    };
    let mut shard_rows_usize = Vec::with_capacity(shard_rows.len());
    for n in shard_rows {
        let Some(n) = n.as_u64().and_then(|n| usize::try_from(n).ok()) else {
            return Err(p.reject(side).into());
        };
        shard_rows_usize.push(n);
    }
    let Some(sharded) = s.get("sharded").and_then(serde_json::Value::as_bool) else {
        return Err(p.reject(side).into());
    };
    let Some(sha256) = s.get("sha256").and_then(serde_json::Value::as_str) else {
        return Err(p.reject(side).into());
    };
    let Some(denom) = (c.ngram.checked_sub(1)).and_then(|n| n.checked_mul(c.ngram_heads)) else {
        return Err(p.reject(side).into());
    };
    if denom == 0 {
        return Err(p.reject(side).into());
    }
    let dim = c.ple_dim / denom;
    let mut total_rows: usize = 0;
    let mut overflow = false;
    for n in &shard_rows_usize {
        match total_rows.checked_add(*n) {
            Some(v) => total_rows = v,
            None => {
                overflow = true;
                break;
            }
        }
    }
    let want_bytes = (total_rows as u64).checked_mul(row_bytes as u64);
    if format != "g6ple-v1"
        || s_layer != layer
        || dtype != "bf16"
        || !sharded
        || dim_field != dim
        || row_bytes != 2 * dim
        || shards != c.ngram_parts
        || shard_rows_usize.len() != shards
        || overflow
        || total_rows != rows
        || want_bytes != Some(file_bytes)
        || file.contains('/')
    {
        return Err(p.reject(side).into());
    }
    let path = dir.join("ple").join(file);
    let len = std::fs::metadata(&path)?.len();
    if len != file_bytes {
        return Err(p.reject(side).into());
    }
    let Some(wanted) = decode_hex(sha256) else {
        return Err(p.reject(side).into());
    };
    let actual = sha256_file(&path)?;
    if wanted != actual {
        let why = format!("ple/{file}: SHA256 differs from {side}");
        return Err(p.reject(&why).into());
    }
    let mut entries = Vec::with_capacity(shard_rows_usize.len());
    let mut at: usize = 0;
    for (i, n) in shard_rows_usize.iter().enumerate() {
        let span = match n.checked_mul(row_bytes) {
            Some(v) => v,
            None => return Err(p.reject(side).into()),
        };
        let end = match at.checked_add(span) {
            Some(v) => v,
            None => return Err(p.reject(side).into()),
        };
        let name = format!(
            "{}layers.{}.ple.ple_embedding.ngram_embedding.shard_{}.weight",
            Namespace::Conditional.prefix(),
            layer,
            i
        );
        entries.push((
            name,
            Entry {
                dtype: DType::BF16,
                shape: vec![*n, dim],
                start: at,
                end,
            },
        ));
        at = end;
    }
    Ok(Table {
        path,
        sidecar: side.to_string(),
        entries,
    })
}

/// Open a release folder's host plan: the dense and vocab files, optional
/// MTP file, each PLE layer's sidecar table or the folder's FP8 shards
/// (exlr8_release.zig:21 open).
pub fn plan(dir: &Path, c: &Config, p: &mut Problem) -> Result<Plan, Error> {
    let sub = dir.join("dense");
    let mut files = Vec::new();
    for name in DENSE {
        files.push(admit_file(&sub.join(name), name, p)?);
    }
    if has(&sub, MTP) {
        files.push(admit_file(&sub.join(MTP), MTP, p)?);
    }
    let mut tables = Vec::new();
    let mut fp8 = false;
    for layer in 0..c.layers {
        if !c.ple[layer] {
            continue;
        }
        let side = sidecar_name(layer);
        if has(dir, &side) {
            tables.push(admit_table(dir, &side, layer, c, p)?);
        } else if !fp8 {
            for name in shard_names(dir, &side, p)? {
                files.push(admit_file(&dir.join(&name), &name, p)?);
            }
            fp8 = true;
        }
    }
    Ok(Plan { files, tables })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader_fixture::{Item, image};
    use crate::weights::{self, Header, PackedPle};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen4-exlr8-release-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn entry(dtype: DType, dims: &[usize], at: &mut usize) -> Entry {
        let mut bytes = dtype.size();
        for d in dims {
            bytes *= d;
        }
        let start = *at;
        *at += bytes;
        Entry {
            dtype,
            shape: dims.to_vec(),
            start,
            end: *at,
        }
    }

    /// Mirrors `exlr8_release_test.zig:23` "Qwen4 EXLR8: both releases'
    /// header names, dtypes and shapes are what the family admits".
    #[test]
    fn both_releases_header_names_dtypes_and_shapes_are_what_the_family_admits() {
        let mut root: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/exlr8-qwen4-fp8-config.json"
        ))
        .unwrap();
        root.as_object_mut().unwrap().remove("quantization_config");
        let text = serde_json::to_string(&root).unwrap();
        let mut p = Problem::new();
        let c = crate::config::parse(text.as_bytes(), &mut p).expect("the config admits");
        let headers: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/exlr8-qwen4-35b-headers.json"
        ))
        .unwrap();
        for ple in [PackedPle::ScaledFp8, PackedPle::Bf16] {
            let mut ordered: Vec<(String, Entry)> = Vec::new();
            let mut at = 0usize;
            for row in headers["tensors"].as_array().unwrap() {
                let r = row.as_array().unwrap();
                let raw_name = r[0].as_str().unwrap();
                let fp8 = raw_name.starts_with("ple-fp8:");
                if fp8 && ple != PackedPle::ScaledFp8 {
                    continue;
                }
                let name = if fp8 { &raw_name[8..] } else { raw_name };
                let dims: Vec<usize> = r[2]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect();
                let layers: Vec<usize> = r[3]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect();
                let shards = name.contains("{S}");
                let count = if shards {
                    c.ngram_parts
                } else {
                    layers.len().max(1)
                };
                for i in 0..count {
                    let tag = if shards {
                        i.to_string()
                    } else if !layers.is_empty() {
                        layers[i].to_string()
                    } else {
                        "0".to_string()
                    };
                    let full = name.replace("{S}", &tag).replace("{L}", &tag);
                    let dtype = DType::parse(r[1].as_str().unwrap()).unwrap();
                    ordered.push((full, entry(dtype, &dims, &mut at)));
                }
            }
            if ple == PackedPle::Bf16 {
                for i in 0..128 {
                    let full = format!(
                        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
                    );
                    ordered.push((full, entry(DType::BF16, &[1_250_028, 128], &mut at)));
                }
            }
            let count = ordered.len();
            let map = Header::new(ordered);
            let stats = weights::admit(&c, weights::Namespace::Conditional, &map, &mut p)
                .expect("the release header admits");
            assert_eq!(stats.packed_ple, ple);
            assert_eq!(map.keys().count() - 31, stats.tensors);
            assert_eq!(count - 31, stats.tensors);
        }
    }

    fn write_item(dir: &Path, rel: &str, items: &[Item], metadata: Option<&str>) {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let meta = metadata.map(|m| m.to_string());
        std::fs::write(path, image(items, meta.as_deref())).unwrap();
    }

    fn tiny() -> Config {
        let mut p = Problem::new();
        crate::config::parse(
            include_str!("../tests/fixtures/tiny-dense.json").as_bytes(),
            &mut p,
        )
        .unwrap()
    }

    fn sidecar_json(
        layer: usize,
        c: &Config,
        shard_rows: &[usize],
        bin: &[u8],
        hex: &str,
        file: &str,
    ) -> String {
        let dim = c.ple_dim / ((c.ngram - 1) * c.ngram_heads);
        let rows: usize = shard_rows.iter().sum();
        let rows_text: Vec<String> = shard_rows.iter().map(|n| n.to_string()).collect();
        format!(
            "{{\"format\":\"g6ple-v1\",\"layer\":{layer},\"dtype\":\"bf16\",\"source_dtype\":\"BF16\",\"rows\":{rows},\"dim\":{dim},\"row_bytes\":{},\"file\":\"{file}\",\"file_bytes\":{},\"shards\":{},\"shard_rows\":[{}],\"sharded\":true,\"sha256\":\"{hex}\"}}",
            2 * dim,
            bin.len(),
            c.ngram_parts,
            rows_text.join(",")
        )
    }

    fn hex_of(bytes: &[u8]) -> String {
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Mirrors the release-folder walk of `exlr8_release_test.zig:54` and
    /// the two layouts of `exlr8_fixture.zig:32`: dense/vocab/MTP files
    /// plus either the BF16 sidecar table or FP8 PLE shards, with pads
    /// dropped and table entries named as the family reads them.
    #[test]
    fn release_folders_admit_dense_vocab_mtp_and_either_ple_layout() {
        for ple in [PackedPle::ScaledFp8, PackedPle::Bf16] {
            let c = tiny();
            assert_eq!(c.ple_count, 1);
            let layer = (0..c.layers).find(|l| c.ple[*l]).expect("a PLE layer");
            let dir = temp_dir(if ple == PackedPle::ScaledFp8 {
                "fp8"
            } else {
                "bf16"
            });
            let meta_text = "{\"format\":\"exlr8-v2\",\"contents\":\"dense\"}";
            let dense_items = [
                Item {
                    name: "model.layers.0.mlp.gate_proj.weight".into(),
                    shape: vec![2, 2],
                    bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
                    dtype: "BF16",
                },
                Item {
                    name: "__pad.0".into(),
                    shape: vec![4],
                    bytes: vec![0; 4],
                    dtype: "U8",
                },
            ];
            let vocab_items = [Item {
                name: "lm_head.weight".into(),
                shape: vec![1, 2],
                bytes: vec![9, 10, 11, 12],
                dtype: "BF16",
            }];
            let mtp_items = [
                Item {
                    name: "mtp.fc_hidden.weight".into(),
                    shape: vec![2, 2],
                    bytes: vec![1; 8],
                    dtype: "BF16",
                },
                Item {
                    name: "__pad.1".into(),
                    shape: vec![3],
                    bytes: vec![0; 3],
                    dtype: "U8",
                },
            ];
            write_item(
                &dir,
                "dense/exlr8-dense.safetensors",
                &dense_items,
                Some(meta_text),
            );
            write_item(
                &dir,
                "dense/exlr8-vocab.safetensors",
                &vocab_items,
                Some(meta_text),
            );
            write_item(
                &dir,
                "dense/exlr8-mtp.safetensors",
                &mtp_items,
                Some(meta_text),
            );
            if ple == PackedPle::ScaledFp8 {
                let one = [Item {
                    name: format!(
                        "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
                    ),
                    shape: vec![2, 4],
                    bytes: vec![0; 8],
                    dtype: "F8_E4M3",
                }];
                write_item(
                    &dir,
                    "ple-fp8-00002-of-00002.safetensors",
                    &one,
                    Some(meta_text),
                );
                let two = [Item {
                    name: format!(
                        "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_1.weight"
                    ),
                    shape: vec![2, 4],
                    bytes: vec![0; 8],
                    dtype: "F8_E4M3",
                }];
                write_item(
                    &dir,
                    "ple-fp8-00001-of-00002.safetensors",
                    &two,
                    Some(meta_text),
                );
            } else {
                let dim = c.ple_dim / ((c.ngram - 1) * c.ngram_heads);
                let shard_rows: Vec<usize> = (0..c.ngram_parts).map(|i| 2 + i).collect();
                let rows: usize = shard_rows.iter().sum();
                let bin: Vec<u8> = (0..rows * 2 * dim).map(|i| (i * 13 + 5) as u8).collect();
                let hex = hex_of(&bin);
                let file = format!("exlr8-ple-L{layer:03}.bin");
                let side = sidecar_name(layer);
                let json = sidecar_json(layer, &c, &shard_rows, &bin, &hex, &file);
                let side_path = dir.join(&side);
                std::fs::create_dir_all(side_path.parent().unwrap()).unwrap();
                std::fs::write(&side_path, json).unwrap();
                std::fs::write(dir.join("ple").join(&file), bin).unwrap();
            }
            assert!(is(&dir));
            assert!(matches(&dir, "qwen4_exp"));
            assert!(!matches(&dir, "qwen3_5"));
            assert!(!is(&temp_dir("absent")));
            let mut p = Problem::new();
            let admitted = plan(&dir, &c, &mut p).expect("the release folder admits");
            assert_eq!(
                admitted.files.len(),
                if ple == PackedPle::ScaledFp8 { 5 } else { 3 }
            );
            let dense = &admitted.files[0];
            assert_eq!(dense.name, "exlr8-dense.safetensors");
            assert_eq!(dense.entries.len(), 1, "the pad leaves the index");
            assert_eq!(dense.entries[0].0, "model.layers.0.mlp.gate_proj.weight");
            assert_eq!(admitted.files[1].name, "exlr8-vocab.safetensors");
            assert_eq!(admitted.files[2].name, "exlr8-mtp.safetensors");
            assert_eq!(admitted.files[2].entries.len(), 1);
            if ple == PackedPle::ScaledFp8 {
                assert!(admitted.tables.is_empty());
                assert_eq!(admitted.files[3].name, "ple-fp8-00001-of-00002.safetensors");
                assert_eq!(admitted.files[4].name, "ple-fp8-00002-of-00002.safetensors");
            } else {
                assert_eq!(admitted.tables.len(), 1);
                let table = &admitted.tables[0];
                assert_eq!(table.entries.len(), c.ngram_parts);
                let name = format!(
                    "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
                );
                let (got_name, got) = &table.entries[0];
                assert_eq!(got_name, &name);
                assert_eq!(got.dtype, DType::BF16);
                let dim = c.ple_dim / ((c.ngram - 1) * c.ngram_heads);
                assert_eq!(got.shape, vec![2, dim]);
                assert_eq!(got.start, 0);
                assert_eq!(got.end, 2 * 2 * dim);
                let last = table.entries.last().unwrap();
                assert_eq!(
                    last.1.end,
                    table.entries.iter().map(|(_, e)| e.end).max().unwrap()
                );
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors `exlr8_release_test.zig:91` "Qwen4 EXLR8: pads leave the
    /// index; any other content no card or FORMAT.md documents is refused
    /// by name" (the plain-folder tensor leftover half stays with weights).
    #[test]
    fn pads_leave_the_index_and_undocumented_content_is_refused_by_name() {
        let mut c = tiny();
        c.ple[0] = false;
        c.ple_count = 0;
        let dir = temp_dir("refusals");
        let meta_text = "{\"format\":\"exlr8-v2\",\"contents\":\"dense\"}";
        let dense = [Item {
            name: "model.layers.0.mlp.gate_proj.weight".into(),
            shape: vec![2, 2],
            bytes: vec![0; 8],
            dtype: "BF16",
        }];
        write_item(
            &dir,
            "dense/exlr8-dense.safetensors",
            &dense,
            Some(meta_text),
        );
        let vocab = [Item {
            name: "lm_head.weight".into(),
            shape: vec![1, 2],
            bytes: vec![0; 4],
            dtype: "BF16",
        }];
        write_item(
            &dir,
            "dense/exlr8-vocab.safetensors",
            &vocab,
            Some(meta_text),
        );
        let bad_pad = [Item {
            name: "__pad.0".into(),
            shape: vec![2],
            bytes: vec![0; 4],
            dtype: "BF16",
        }];
        write_item(
            &dir,
            "dense/exlr8-mtp.safetensors",
            &bad_pad,
            Some(meta_text),
        );
        let mut p = Problem::new();
        assert!(matches!(
            plan(&dir, &c, &mut p),
            Err(Error::Unsupported(UnsupportedQwen4))
        ));
        assert_eq!(p.name(), "__pad.0");
        let u8s = [Item {
            name: "model.language_model.norm.fp8".into(),
            shape: vec![4],
            bytes: vec![0; 4],
            dtype: "U8",
        }];
        write_item(&dir, "dense/exlr8-mtp.safetensors", &u8s, Some(meta_text));
        let mut p = Problem::new();
        assert!(
            plan(&dir, &c, &mut p).is_ok(),
            "a non-pad U8 tensor is admitted"
        );
        write_item(
            &dir,
            "dense/exlr8-mtp.safetensors",
            &[],
            Some("{\"format\":\"exlr8-v4\",\"matrices\":{}}"),
        );
        let mut p = Problem::new();
        assert!(matches!(
            plan(&dir, &c, &mut p),
            Err(Error::Unsupported(UnsupportedQwen4))
        ));
        assert_eq!(p.name(), "exlr8-mtp.safetensors");
        write_item(
            &dir,
            "dense/exlr8-mtp.safetensors",
            &[],
            Some("{\"format\":\"exlr8-v9\"}"),
        );
        let mut p = Problem::new();
        assert!(matches!(
            plan(&dir, &c, &mut p),
            Err(Error::Unsupported(UnsupportedQwen4))
        ));
        assert_eq!(p.name(), "exlr8-mtp.safetensors");
        write_item(&dir, "dense/exlr8-mtp.safetensors", &[], Some(meta_text));
        let mut p = Problem::new();
        plan(&dir, &c, &mut p).expect("the empty MTP file admits with its metadata");
        std::fs::remove_file(dir.join("dense/exlr8-dense.safetensors")).unwrap();
        let mut p = Problem::new();
        assert!(matches!(
            plan(&dir, &c, &mut p),
            Err(Error::Unsupported(UnsupportedQwen4))
        ));
        assert_eq!(p.name(), "exlr8-dense.safetensors");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `exlr8_release_test.zig:117` "Qwen4 EXLR8: the g6ple-v1
    /// sidecar must describe its table exactly".
    #[test]
    fn the_g6ple_v1_sidecar_must_describe_its_table_exactly() {
        let c = tiny();
        let layer = (0..c.layers).find(|l| c.ple[*l]).unwrap();
        let dir = temp_dir("sidecar");
        let meta_text = "{\"format\":\"exlr8-v2\",\"contents\":\"dense\"}";
        let items = [Item {
            name: "model.layers.0.mlp.gate_proj.weight".into(),
            shape: vec![2, 2],
            bytes: vec![0; 8],
            dtype: "BF16",
        }];
        write_item(
            &dir,
            "dense/exlr8-dense.safetensors",
            &items,
            Some(meta_text),
        );
        write_item(
            &dir,
            "dense/exlr8-vocab.safetensors",
            &items,
            Some(meta_text),
        );
        let side = sidecar_name(layer);
        let dim = c.ple_dim / ((c.ngram - 1) * c.ngram_heads);
        let shard_rows: Vec<usize> = (0..c.ngram_parts).map(|i| 2 + i).collect();
        let rows: usize = shard_rows.iter().sum();
        let bin = vec![7u8; rows * 2 * dim];
        let hex = hex_of(&bin);
        let file = format!("exlr8-ple-L{layer:03}.bin");
        let good = sidecar_json(layer, &c, &shard_rows, &bin, &hex, &file);
        let side_path = dir.join(&side);
        std::fs::create_dir_all(side_path.parent().unwrap()).unwrap();
        std::fs::write(&side_path, &good).unwrap();
        let bin_path = dir.join("ple").join(&file);
        std::fs::write(&bin_path, &bin).unwrap();
        let layer_field = format!("\"layer\":{layer}");
        let other_layer = if layer == 0 { 1 } else { 0 };
        let edits: [(String, String); 5] = [
            (
                "\"sharded\":true".into(),
                "\"sharded\":true,\"extra\":1".into(),
            ),
            ("g6ple-v1".into(), "g6ple-v2".into()),
            (layer_field.clone(), format!("\"layer\":{other_layer}")),
            ("\"dtype\":\"bf16\"".into(), "\"dtype\":\"fp8\"".into()),
            ("\"shards\":2".into(), "\"shards\":1".into()),
        ];
        for (before, after) in &edits {
            std::fs::write(&side_path, good.replace(before, after)).unwrap();
            let mut p = Problem::new();
            assert!(matches!(
                plan(&dir, &c, &mut p),
                Err(Error::Unsupported(UnsupportedQwen4))
            ));
            assert_eq!(p.name(), side, "edit {before}");
        }
        std::fs::write(&side_path, &good).unwrap();
        std::fs::write(&bin_path, &bin[..bin.len() - 2]).unwrap();
        let mut p = Problem::new();
        assert!(matches!(
            plan(&dir, &c, &mut p),
            Err(Error::Unsupported(UnsupportedQwen4))
        ));
        assert_eq!(p.name(), side);
        let mut wrong = bin.clone();
        wrong[0] ^= 1;
        std::fs::write(&bin_path, &wrong).unwrap();
        let mut p = Problem::new();
        assert!(matches!(
            plan(&dir, &c, &mut p),
            Err(Error::Unsupported(UnsupportedQwen4))
        ));
        assert_eq!(p.name(), format!("ple/{file}: SHA256 differs from {side}"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_filtering_and_plain_metadata_are_order_independent_of_fs_listing() {
        let mut p = Problem::new();
        let names = [
            "model.safetensors".to_string(),
            "ple-fp8-00002-of-00002.safetensors".to_string(),
            "ple-fp8-00001-of-00002.safetensors".to_string(),
            "not-a-shard.safetensors".to_string(),
        ];
        let picked = filter_shards(&names, "ple/exlr8-ple-L001.json", &mut p).unwrap();
        assert_eq!(picked, vec![names[2].clone(), names[1].clone()]);
        assert!(matches!(
            filter_shards(&names[..1], "ple/exlr8-ple-L001.json", &mut p),
            Err(UnsupportedQwen4)
        ));
        assert_eq!(p.name(), "ple/exlr8-ple-L001.json");
        let good = "{\"__metadata__\":{\"format\":\"exlr8-v4\"}}";
        assert_eq!(check_plain(good, "f", &mut p), Ok(()));
        assert_eq!(
            check_plain("{\"__metadata__\":{\"format\":\"exlr8-v1\"}}", "f", &mut p),
            Err(UnsupportedQwen4)
        );
        assert_eq!(p.name(), "f");
        assert_eq!(
            check_plain(
                "{\"__metadata__\":{\"format\":\"exlr8-v2\",\"matrices\":{}}}",
                "f",
                &mut p
            ),
            Err(UnsupportedQwen4)
        );
        assert_eq!(check_plain("{}", "f", &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "f");
        let mut entries = vec![
            (
                "__pad.x".to_string(),
                Entry {
                    dtype: DType::U8,
                    shape: vec![3],
                    start: 0,
                    end: 3,
                },
            ),
            (
                "keep".to_string(),
                Entry {
                    dtype: DType::BF16,
                    shape: vec![2],
                    start: 0,
                    end: 4,
                },
            ),
        ];
        entries.rotate_left(1);
        let kept = strip_pads(entries, &mut p).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, "keep");
    }
}
