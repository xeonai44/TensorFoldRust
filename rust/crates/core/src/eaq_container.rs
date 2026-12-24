//! EAQ packs (an EXL3 checkpoint plus a manifest): `open` proves a directory is the
//! complete pack its writer published.
//!
//! Port of `zig/src/core/eaq_container.zig` (500 lines). Upstream's arena and
//! allocator arguments become owned `String`/`Vec` fields and a `&mut Why` for
//! the refusal message; `std.json` becomes serde_json and `std.Io` becomes
//! `std::fs`.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use indexmap::IndexMap;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tensorfold_safetensors::{self as safetensors, DType, ParseOptions};

use crate::checkpoint_names::plain_name;
use crate::exl3_format::{self, Codebook};

pub const QUANT_METHOD: &str = "eaq";
pub const MANIFEST_NAME: &str = "eaq_manifest.json";
pub const MARKER_NAME: &str = "EAQ_COMPLETE.json";
pub const LAYOUT: &str = "eaq-container/v0-provisional";
pub const PACK_VERSIONS: &[&str] = &["eaq.pack/0", "eaq.pack/1"];

const CONFIG_LIMIT: u64 = 64 << 20;
const MANIFEST_LIMIT: u64 = 1 << 30;
const MARKER_LIMIT: u64 = 1 << 20;
const HASH_BUFFER_BYTES: usize = 4 << 20;

/// The quantization format an entry names (upstream `Format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Trellis,
    Fp8,
    Dense,
}

impl Format {
    fn parse(text: &str) -> Option<Format> {
        match text {
            "eaq.trellis/0" => Some(Format::Trellis),
            "eaq.fp8/0" => Some(Format::Fp8),
            "eaq.dense/0" => Some(Format::Dense),
            _ => None,
        }
    }
}

/// Why an EAQ pack was refused (upstream `Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// config.json does not say quant_method "eaq"
    NotEaq,
    /// the quantization_config block lacks a usable manifest name or a 64-digit manifest_sha256
    BadConfig,
    ManifestMissing,
    /// the manifest differs from the hash config.json states
    ManifestHashMismatch,
    /// JSON that is not the layout's shape
    BadManifest,
    /// EAQ_COMPLETE.json absent: the pack was not published complete
    MarkerMissing,
    /// the marker vouches for another manifest
    MarkerMismatch,
    UnsupportedLayout,
    UnsupportedPackVersion,
    /// the manifest was written for another model family
    FamilyMismatch,
    /// the pack requires a runtime feature the caller does not provide
    MissingFeature,
    UnknownDictionary,
    /// a codebook table hash differs from TensorFold's own table
    DictionaryMismatch,
    UnknownFormat,
    ShardMissing,
    /// a shard resolves outside the pack's folder (and, for a Hugging Face snapshot, its blobs)
    ShardOutside,
    /// an entry names a shard the manifest does not list
    UnknownShard,
    ShardSizeMismatch,
    ShardHashMismatch,
    /// a shard whose safetensors header is truncated, implausible or inconsistent
    BadShard,
    /// one tensor name in two shards
    DuplicateTensor,
    /// the manifest lists a tensor no shard holds
    TensorMissing,
    /// a tensor's dtype or shape differs from the manifest's
    TensorMismatch,
    /// a shard holds a tensor the manifest does not list
    TensorExtra,
    /// a part's tensor sits in another shard than its entry names
    TensorMisplaced,
    /// two entries share a name
    DuplicateEntry,
    /// upstream's allocator error, raised when a hash worker's buffer cannot be allocated
    OutOfMemory,
    /// an operating-system read error upstream propagates from `readFileAlloc`/`file.length`
    Io(std::io::ErrorKind),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::NotEaq => "NotEaq",
            Error::BadConfig => "BadConfig",
            Error::ManifestMissing => "ManifestMissing",
            Error::ManifestHashMismatch => "ManifestHashMismatch",
            Error::BadManifest => "BadManifest",
            Error::MarkerMissing => "MarkerMissing",
            Error::MarkerMismatch => "MarkerMismatch",
            Error::UnsupportedLayout => "UnsupportedLayout",
            Error::UnsupportedPackVersion => "UnsupportedPackVersion",
            Error::FamilyMismatch => "FamilyMismatch",
            Error::MissingFeature => "MissingFeature",
            Error::UnknownDictionary => "UnknownDictionary",
            Error::DictionaryMismatch => "DictionaryMismatch",
            Error::UnknownFormat => "UnknownFormat",
            Error::ShardMissing => "ShardMissing",
            Error::ShardOutside => "ShardOutside",
            Error::UnknownShard => "UnknownShard",
            Error::ShardSizeMismatch => "ShardSizeMismatch",
            Error::ShardHashMismatch => "ShardHashMismatch",
            Error::BadShard => "BadShard",
            Error::DuplicateTensor => "DuplicateTensor",
            Error::TensorMissing => "TensorMissing",
            Error::TensorMismatch => "TensorMismatch",
            Error::TensorExtra => "TensorExtra",
            Error::TensorMisplaced => "TensorMisplaced",
            Error::DuplicateEntry => "DuplicateEntry",
            Error::OutOfMemory => "OutOfMemory",
            Error::Io(_) => "Io",
        })
    }
}

impl std::error::Error for Error {}

/// The name of whatever a refusal is about (a file or tensor), filled when the
/// caller passes one.
///
/// Upstream: `eaq_container.zig:57  pub const Why`. The fixed 256-byte buffer
/// mirrors upstream's formatting: a sentence longer than 256 bytes leaves the
/// message empty.
#[derive(Clone, Debug, Default)]
pub struct Why {
    text: String,
}

impl Why {
    pub fn text(&self) -> &str {
        &self.text
    }

    fn set(&mut self, message: &str) {
        self.text.clear();
        if message.len() <= 256 {
            self.text.push_str(message);
        }
    }
}

/// The checks a caller asks of `open` (upstream `Options`).
pub struct Options<'a> {
    /// the model family being served (the manifest's model.adapter.family must equal it); null accepts any
    pub family: Option<&'a str>,
    /// runtime features the caller reads; a manifest's required_features must all be listed here
    pub features: &'a [&'a str],
    /// sha256 every shard (the default); false still checks sizes, headers and the inventory
    pub hash_shards: bool,
    pub threads: usize,
    pub why: Option<&'a mut Why>,
}

impl<'a> Default for Options<'a> {
    fn default() -> Self {
        Options {
            family: None,
            features: &[],
            hash_shards: true,
            threads: 4,
            why: None,
        }
    }
}

/// One tensor of an entry (upstream `Part`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub tensor: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// One manifest entry (upstream `Entry`).
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub format: Format,
    pub params: Map<String, Value>,
    pub parts: Vec<Part>,
    pub shard: String,
}

/// One verified shard (upstream `Shard`). `file` is the manifest's bare name;
/// `path` the real path verified, inside the pack's allowed folders.
#[derive(Clone, Debug)]
pub struct Shard {
    pub file: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub path: PathBuf,
}

/// A verified pack (upstream `Pack`).
#[derive(Clone, Debug)]
pub struct Pack {
    pub manifest_sha256: [u8; 32],
    pub family: String,
    pub version: String,
    pub features: Vec<String>,
    pub shards: Vec<Shard>,
    pub entries: Vec<Entry>,
    pub n_tensors: usize,
}

impl Pack {
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }
}

/// Whether config.json's quantization_config (top level or text_config) names
/// quant_method "eaq".
pub fn is_eaq<P: AsRef<Path>>(dir: P) -> bool {
    let path = dir.as_ref().join("config.json");
    let Ok(text) = read_file_limited(&path, CONFIG_LIMIT) else {
        return false;
    };
    let Ok(root) = serde_json::from_slice::<Value>(&text) else {
        return false;
    };
    config_block(&root).is_some()
}

fn config_block(root: &Value) -> Option<&Map<String, Value>> {
    let root_obj = root.as_object()?;
    for src in [Some(root), root_obj.get("text_config")] {
        let Some(s) = src else { continue };
        let Some(s_obj) = s.as_object() else { continue };
        let Some(b) = s_obj.get("quantization_config") else {
            continue;
        };
        let Some(b_obj) = b.as_object() else { continue };
        let Some(m) = str_of(b_obj.get("quant_method")) else {
            continue;
        };
        if m.eq_ignore_ascii_case(QUANT_METHOD) {
            return Some(b_obj);
        }
    }
    None
}

/// Refuses, before any weight is read, a pack that is not complete and
/// unmodified (checks run in code order).
pub fn open<P: AsRef<Path>>(dir: P, options: Options<'_>) -> Result<Pack, Error> {
    open_with(dir.as_ref(), options, &default_hash_buffer)
}

fn default_hash_buffer(len: usize) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0);
    Some(buf)
}

fn open_with<P, F>(
    dir: P,
    mut options: Options<'_>,
    allocate_hash_buffer: &F,
) -> Result<Pack, Error>
where
    P: AsRef<Path>,
    F: Fn(usize) -> Option<Vec<u8>>,
{
    let dir = dir.as_ref();
    let cfg_text = read_file_limited(&dir.join("config.json"), CONFIG_LIMIT)
        .map_err(|e| Error::Io(e.kind()))?;
    let cfg: Value = serde_json::from_slice(&cfg_text).map_err(|_| Error::BadConfig)?;
    let block = config_block(&cfg).ok_or(Error::NotEaq)?;
    let name = str_of(block.get("manifest")).ok_or(Error::BadConfig)?;
    if name != MANIFEST_NAME {
        set_why(
            &mut options.why,
            &format!("quantization_config.manifest {name}"),
        );
        return Err(Error::BadConfig);
    }
    let hex = str_of(block.get("manifest_sha256")).ok_or(Error::BadConfig)?;
    if hex.len() != 64 {
        return Err(Error::BadConfig);
    }
    let want = decode_hex_32(hex).ok_or(Error::BadConfig)?;

    let raw = read_file_limited(&dir.join(MANIFEST_NAME), MANIFEST_LIMIT)
        .map_err(|_| Error::ManifestMissing)?;
    let got: [u8; 32] = Sha256::digest(&raw).into();
    if got != want {
        return Err(Error::ManifestHashMismatch);
    }
    let m: Value = serde_json::from_slice(&raw).map_err(|_| Error::BadManifest)?;
    let mo = m.as_object().ok_or(Error::BadManifest)?;

    let shards_v = array_of(mo.get("shards")).ok_or(Error::BadManifest)?;
    check_marker(dir, got, mo, shards_v.len())?;
    if str_of(mo.get("eaq_layout")).unwrap_or("") != LAYOUT {
        return Err(Error::UnsupportedLayout);
    }
    let version = str_of(mo.get("eaq_pack")).unwrap_or(PACK_VERSIONS[0]);
    if !PACK_VERSIONS.contains(&version) {
        return Err(Error::UnsupportedPackVersion);
    }
    let family =
        str_of(obj_of(obj_of(mo.get("model"), "adapter"), "family")).ok_or(Error::BadManifest)?;
    if let Some(want_family) = options.family {
        if want_family != family {
            set_why(
                &mut options.why,
                &format!("pack is for {family}, serving {want_family}"),
            );
            return Err(Error::FamilyMismatch);
        }
    }
    let mut features: Vec<String> = Vec::new();
    for v in array_of(mo.get("required_features")).unwrap_or(&[]) {
        let f = v.as_str().ok_or(Error::BadManifest)?;
        if !options.features.contains(&f) {
            set_why(&mut options.why, f);
            return Err(Error::MissingFeature);
        }
        features.push(f.to_string());
    }
    let dicts = mo.get("dictionaries").ok_or(Error::BadManifest)?;
    check_dictionaries(dicts, &mut options.why)?;

    let mut shards = Vec::with_capacity(shards_v.len());
    for v in shards_v {
        shards.push(shard_of(v)?);
    }
    // each shard is opened once: its header and its hash are read from the same open file
    let roots = allowed_roots(dir)?;
    let mut files = Vec::with_capacity(shards.len());
    for s in &mut shards {
        s.path = resolve(dir, &s.file, &roots, &mut options.why)?;
        match File::open(&s.path) {
            Ok(f) => files.push(f),
            Err(_) => {
                set_why(&mut options.why, &s.file);
                return Err(Error::ShardMissing);
            }
        }
    }
    let mut tensors: IndexMap<String, Seen> = IndexMap::new();
    let mut metas: Vec<Option<String>> = Vec::with_capacity(shards.len());
    for (i, (s, f)) in shards.iter().zip(files.iter()).enumerate() {
        metas.push(read_shard(f, s, i, &mut tensors, &mut options.why)?);
    }

    let entries = read_entries(mo, &metas, &shards, &mut options.why)?;
    if let Some(n) = mo.get("n_entries") {
        if n.as_u64() != Some(entries.len() as u64) {
            return Err(Error::BadManifest);
        }
    }
    check_used_dictionaries(&entries, dicts, &mut options.why)?;
    check_inventory(&entries, &shards, &mut tensors, &mut options.why)?;
    if options.hash_shards {
        let threads = options.threads;
        hash_shards(
            &shards,
            &files,
            threads,
            &mut options.why,
            allocate_hash_buffer,
        )?;
    }
    Ok(Pack {
        manifest_sha256: got,
        family: family.to_string(),
        version: version.to_string(),
        features,
        shards,
        entries,
        n_tensors: tensors.len(),
    })
}

fn check_marker(
    dir: &Path,
    manifest_sha: [u8; 32],
    mo: &Map<String, Value>,
    n_shards: usize,
) -> Result<(), Error> {
    let text = read_file_limited(&dir.join(MARKER_NAME), MARKER_LIMIT)
        .map_err(|_| Error::MarkerMissing)?;
    let mk: Value = serde_json::from_slice(&text).map_err(|_| Error::MarkerMismatch)?;
    let mko = mk.as_object().ok_or(Error::MarkerMismatch)?;
    let hex = encode_hex(&manifest_sha);
    let sha_ok = str_of(mko.get("manifest_sha256")).unwrap_or("") == hex;
    let layout_ok = str_of(mko.get("eaq_layout")).unwrap_or("")
        == str_of(mo.get("eaq_layout")).unwrap_or("\x00");
    let shards_ok = int_of(mko.get("n_shards")) == Some(n_shards as u64);
    if !sha_ok || !layout_ok || !shards_ok {
        return Err(Error::MarkerMismatch);
    }
    let want_entries = int_of(mo.get("n_entries")).ok_or(Error::BadManifest)?;
    if int_of(mko.get("n_entries")) != Some(want_entries) {
        return Err(Error::MarkerMismatch);
    }
    Ok(())
}

/// Each dictionary's recorded table hash must equal the hash of TensorFold's
/// own codebook table.
fn check_dictionaries(v: &Value, why: &mut Option<&mut Why>) -> Result<(), Error> {
    let map = v.as_object().ok_or(Error::BadManifest)?;
    for (key, value) in map {
        let known = match key.as_str() {
            "exl3.3inst.v1" => Some(Codebook::Inst3),
            "exl3.mcg.v1" => Some(Codebook::Mcg),
            "exl3.mul1.v1" => Some(Codebook::Mul1),
            _ => None,
        };
        let Some(cb) = known else {
            set_why(why, key);
            return Err(Error::UnknownDictionary);
        };
        let hex = str_of(obj_of(Some(value), "table_sha256")).ok_or(Error::BadManifest)?;
        let d = codebook_sha(cb);
        let have = encode_hex(&d);
        if !hex.eq_ignore_ascii_case(&have) {
            set_why(why, key);
            return Err(Error::DictionaryMismatch);
        }
    }
    Ok(())
}

/// sha256 of the fp16 value of all 65536 states, little endian: the table the
/// manifest's `table_sha256` names.
pub fn codebook_sha(codebook: Codebook) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut chunk = [0u8; 4096];
    let mut s = 0usize;
    while s < 65536 {
        for i in 0..chunk.len() / 2 {
            let bits = exl3_format::codebook_value(codebook, (s + i) as u16);
            chunk[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
        }
        h.update(chunk);
        s += chunk.len() / 2;
    }
    h.finalize().into()
}

fn shard_of(v: &Value) -> Result<Shard, Error> {
    let file = str_of(obj_of(Some(v), "file")).ok_or(Error::BadManifest)?;
    if !plain_name(file) || !file.ends_with(".safetensors") {
        return Err(Error::BadManifest);
    }
    let bytes = int_of(obj_of(Some(v), "bytes")).ok_or(Error::BadManifest)?;
    let hex = str_of(obj_of(Some(v), "sha256")).ok_or(Error::BadManifest)?;
    if hex.len() != 64 {
        return Err(Error::BadManifest);
    }
    let sha256 = decode_hex_32(hex).ok_or(Error::BadManifest)?;
    Ok(Shard {
        file: file.to_string(),
        bytes,
        sha256,
        path: PathBuf::new(),
    })
}

/// The folders a shard may resolve into: the pack's own, and its repository's
/// blobs when it is a Hugging Face snapshot.
fn allowed_roots(dir: &Path) -> Result<(PathBuf, Option<PathBuf>), Error> {
    let root = fs::canonicalize(dir).map_err(|e| Error::Io(e.kind()))?;
    let Some(snapshots) = root.parent() else {
        return Ok((root, None));
    };
    if snapshots.file_name().and_then(|n| n.to_str()) != Some("snapshots") {
        return Ok((root, None));
    }
    let Some(repo) = snapshots.parent() else {
        return Ok((root, None));
    };
    let blobs = repo.join("blobs");
    Ok((root, Some(blobs)))
}

/// A shard's real path (links followed), refused unless it lies inside one of
/// `roots`.
fn resolve(
    dir: &Path,
    file: &str,
    roots: &(PathBuf, Option<PathBuf>),
    why: &mut Option<&mut Why>,
) -> Result<PathBuf, Error> {
    let Ok(real) = fs::canonicalize(dir.join(file)) else {
        set_why(why, file);
        return Err(Error::ShardMissing);
    };
    for root in std::iter::once(&roots.0).chain(roots.1.iter()) {
        if path_inside(&real, root) {
            return Ok(real);
        }
    }
    set_why(why, file);
    Err(Error::ShardOutside)
}

fn path_inside(real: &Path, root: &Path) -> bool {
    let real = real.to_string_lossy();
    let root = root.to_string_lossy();
    if real.len() <= root.len() || !real.starts_with(&*root) {
        return false;
    }
    let b = real.as_bytes()[root.len()];
    b == b'/' || (cfg!(windows) && b == b'\\')
}

#[derive(Clone)]
struct Seen {
    dtype: DType,
    shape: Vec<usize>,
    shard: usize,
    used: bool,
}

/// Checks a shard's size and header, adds its tensors to `seen`, and returns
/// its `eaq.entries` metadata if it has any.
fn read_shard(
    file: &File,
    s: &Shard,
    index: usize,
    seen: &mut IndexMap<String, Seen>,
    why: &mut Option<&mut Why>,
) -> Result<Option<String>, Error> {
    let len = file.metadata().map_err(|e| Error::Io(e.kind()))?.len();
    if len != s.bytes {
        set_why(why, &s.file);
        return Err(Error::ShardSizeMismatch);
    }
    let mut prefix = [0u8; 8];
    if len < 8 {
        return Err(bad_shard(why, &s.file));
    }
    match read_at_full(file, &mut prefix, 0) {
        Ok(8) => {}
        Ok(_) => return Err(bad_shard(why, &s.file)),
        Err(e) => return Err(Error::Io(e.kind())),
    }
    let header_len = u64::from_le_bytes(prefix);
    let n = match safetensors::header_size(header_len, len) {
        Ok(n) => n,
        Err(_) => return Err(bad_shard(why, &s.file)),
    };
    let mut json = vec![0u8; n];
    match read_at_full(file, &mut json, 8) {
        Ok(k) if k == json.len() => {}
        Ok(_) => return Err(bad_shard(why, &s.file)),
        Err(e) => return Err(Error::Io(e.kind())),
    }
    let data_len = match usize::try_from(len - 8 - n as u64) {
        Ok(d) => d,
        Err(_) => return Err(bad_shard(why, &s.file)),
    };
    let json_str = match std::str::from_utf8(&json) {
        Ok(text) => text,
        Err(_) => return Err(bad_shard(why, &s.file)),
    };
    let header =
        match safetensors::parse_header_options(json_str, data_len, ParseOptions::default()) {
            Ok(h) => h,
            Err(_) => return Err(bad_shard(why, &s.file)),
        };
    for (name, e) in header {
        if seen.contains_key(&name) {
            set_why(why, &name);
            return Err(Error::DuplicateTensor);
        }
        seen.insert(
            name,
            Seen {
                dtype: e.dtype,
                shape: e.shape,
                shard: index,
                used: false,
            },
        );
    }
    let root: Value = match serde_json::from_str(json_str) {
        Ok(v) => v,
        Err(_) => return Err(bad_shard(why, &s.file)),
    };
    Ok(str_of(obj_of(obj_of(Some(&root), "__metadata__"), "eaq.entries")).map(str::to_owned))
}

fn bad_shard(why: &mut Option<&mut Why>, file: &str) -> Error {
    set_why(why, file);
    Error::BadShard
}

fn read_entries(
    mo: &Map<String, Value>,
    metas: &[Option<String>],
    shard_files: &[Shard],
    why: &mut Option<&mut Why>,
) -> Result<Vec<Entry>, Error> {
    let mut out: Vec<Entry> = Vec::new();
    if let Some(inl) = mo.get("entries_inline") {
        if inl.as_bool() != Some(true) {
            return Err(Error::BadManifest);
        }
        let list = array_of(mo.get("entries")).ok_or(Error::BadManifest)?;
        for v in list {
            let e = entry_of(v, None)?;
            if shard_index(shard_files, &e.shard).is_none() {
                set_why(why, &e.shard);
                return Err(Error::UnknownShard);
            }
            out.push(e);
        }
    } else {
        for (i, meta) in metas.iter().enumerate() {
            let text = meta.as_deref().ok_or(Error::BadManifest)?;
            let list: Value = serde_json::from_str(text).map_err(|_| Error::BadManifest)?;
            let arr = list.as_array().ok_or(Error::BadManifest)?;
            for v in arr {
                out.push(entry_of(v, Some(&shard_files[i].file))?);
            }
        }
    }
    let mut names: HashSet<&str> = HashSet::new();
    for e in &out {
        if !names.insert(e.name.as_str()) {
            set_why(why, &e.name);
            return Err(Error::DuplicateEntry);
        }
    }
    Ok(out)
}

fn shard_index(shards: &[Shard], file: &str) -> Option<usize> {
    shards.iter().position(|s| s.file == file)
}

/// A trellis entry's codebook must be one the manifest declares, which
/// `check_dictionaries` held to TensorFold's tables.
fn check_used_dictionaries(
    entries: &[Entry],
    dicts: &Value,
    why: &mut Option<&mut Why>,
) -> Result<(), Error> {
    let map = dicts.as_object().ok_or(Error::BadManifest)?;
    for e in entries {
        if e.format != Format::Trellis {
            continue;
        }
        let Some(d) = str_of(e.params.get("dictionary")) else {
            set_why(why, &e.name);
            return Err(Error::BadManifest);
        };
        if !map.contains_key(d) {
            set_why(why, d);
            return Err(Error::UnknownDictionary);
        }
    }
    Ok(())
}

fn entry_of(v: &Value, shard: Option<&str>) -> Result<Entry, Error> {
    let format_name = str_of(obj_of(Some(v), "format")).ok_or(Error::BadManifest)?;
    let format = Format::parse(format_name).ok_or(Error::UnknownFormat)?;
    let parts_v = obj_of(Some(v), "parts").ok_or(Error::BadManifest)?;
    let parts_map = parts_v.as_object().ok_or(Error::BadManifest)?;
    let mut parts: Vec<Part> = Vec::new();
    for (name, p) in parts_map {
        let dtype_name = str_of(obj_of(Some(p), "dtype")).ok_or(Error::BadManifest)?;
        let dtype = DType::parse(dtype_name).ok_or(Error::BadManifest)?;
        let dims = array_of(obj_of(Some(p), "shape")).ok_or(Error::BadManifest)?;
        let mut shape = Vec::with_capacity(dims.len());
        for d in dims {
            let x = int_of(Some(d)).ok_or(Error::BadManifest)?;
            shape.push(usize::try_from(x).map_err(|_| Error::BadManifest)?);
        }
        let tensor = str_of(obj_of(Some(p), "tensor")).ok_or(Error::BadManifest)?;
        parts.push(Part {
            name: name.clone(),
            tensor: tensor.to_string(),
            dtype,
            shape,
        });
    }
    let params = obj_of(Some(v), "params").ok_or(Error::BadManifest)?;
    let params = params.as_object().ok_or(Error::BadManifest)?.clone();
    let name = str_of(obj_of(Some(v), "name")).ok_or(Error::BadManifest)?;
    let entry_shard = match shard {
        Some(s) => s.to_string(),
        None => str_of(obj_of(Some(v), "shard")).unwrap_or("").to_string(),
    };
    Ok(Entry {
        name: name.to_string(),
        format,
        params,
        parts,
        shard: entry_shard,
    })
}

/// Every manifest part is in its entry's shard with its dtype and shape, and
/// every shard tensor is a manifest part.
fn check_inventory(
    entries: &[Entry],
    shards: &[Shard],
    seen: &mut IndexMap<String, Seen>,
    why: &mut Option<&mut Why>,
) -> Result<(), Error> {
    for e in entries {
        let at = shard_index(shards, &e.shard).ok_or(Error::UnknownShard)?;
        for p in &e.parts {
            let Some(t) = seen.get_mut(&p.tensor) else {
                set_why(why, &p.tensor);
                return Err(Error::TensorMissing);
            };
            if t.dtype != p.dtype || t.shape.as_slice() != p.shape.as_slice() {
                set_why(why, &p.tensor);
                return Err(Error::TensorMismatch);
            }
            if t.shard != at {
                set_why(why, &p.tensor);
                return Err(Error::TensorMisplaced);
            }
            // one tensor may serve two entries (tied weights); each must serve at least one
            t.used = true;
        }
    }
    for (name, t) in seen.iter() {
        if !t.used {
            set_why(why, name);
            return Err(Error::TensorExtra);
        }
    }
    Ok(())
}

fn hash_shards<F>(
    shards: &[Shard],
    files: &[File],
    threads: usize,
    why: &mut Option<&mut Why>,
    allocate_hash_buffer: &F,
) -> Result<(), Error>
where
    F: Fn(usize) -> Option<Vec<u8>>,
{
    if shards.is_empty() {
        return Ok(());
    }
    let n = threads.min(shards.len()).clamp(1, 16);
    let mut buffers = Vec::with_capacity(n);
    for _ in 0..n {
        let Some(buf) = allocate_hash_buffer(HASH_BUFFER_BYTES) else {
            return Err(Error::OutOfMemory);
        };
        buffers.push(buf);
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(usize::MAX);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut bufs = buffers.into_iter();
        for _ in 1..n {
            let Some(mut buf) = bufs.next() else { break };
            let next = &next;
            let failed = &failed;
            handles.push(scope.spawn(move || {
                hash_worker(files, shards, next, failed, &mut buf);
            }));
        }
        if let Some(mut buf) = bufs.next() {
            hash_worker(files, shards, &next, &failed, &mut buf);
        }
        for h in handles {
            let _ = h.join();
        }
    });
    let bad = failed.load(Ordering::Relaxed);
    if bad != usize::MAX {
        set_why(why, &shards[bad].file);
        return Err(Error::ShardHashMismatch);
    }
    Ok(())
}

fn hash_worker(
    files: &[File],
    shards: &[Shard],
    next: &AtomicUsize,
    failed: &AtomicUsize,
    buf: &mut [u8],
) {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= shards.len() {
            return;
        }
        if !hash_one(&files[i], &shards[i], buf) {
            failed.fetch_min(i, Ordering::Relaxed);
        }
    }
}

fn hash_one(file: &File, shard: &Shard, buf: &mut [u8]) -> bool {
    let mut h = Sha256::new();
    let mut at: u64 = 0;
    while at < shard.bytes {
        let want = (shard.bytes - at).min(buf.len() as u64) as usize;
        let n = match read_at_full(file, &mut buf[..want], at) {
            Ok(n) => n,
            Err(_) => return false,
        };
        if n == 0 {
            return false;
        }
        h.update(&buf[..n]);
        at += n as u64;
    }
    let d: [u8; 32] = h.finalize().into();
    d == shard.sha256
}

fn read_file_limited(path: &Path, limit: u64) -> std::io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    let mut reader = file.take(limit.saturating_add(1));
    reader.read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file over the read limit",
        ));
    }
    Ok(bytes)
}

#[cfg(unix)]
fn read_at_once(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn read_at_once(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(not(any(unix, windows)))]
fn read_at_once(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::io::{Seek, SeekFrom};
    let mut handle = file;
    handle.seek(SeekFrom::Start(offset))?;
    handle.read(buf)
}

fn read_at_full(file: &File, buf: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = read_at_once(file, &mut buf[filled..], offset)?;
        if n == 0 {
            break;
        }
        filled += n;
        offset += n as u64;
    }
    Ok(filled)
}

fn set_why(why: &mut Option<&mut Why>, message: &str) {
    if let Some(w) = why.as_mut() {
        w.set(message);
    }
}

fn str_of(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
}

fn array_of(v: Option<&Value>) -> Option<&[Value]> {
    v.and_then(Value::as_array).map(Vec::as_slice)
}

fn obj_of<'a>(v: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    v.and_then(Value::as_object).and_then(|o| o.get(key))
}

fn int_of(v: Option<&Value>) -> Option<u64> {
    v.and_then(Value::as_u64)
}

fn encode_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_32(text: &str) -> Option<[u8; 32]> {
    let bytes = text.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-eaq-{}-{tag}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[derive(Clone, Copy)]
    struct OpenOpts {
        family: Option<&'static str>,
        features: &'static [&'static str],
        hash_shards: bool,
        threads: usize,
    }

    impl Default for OpenOpts {
        fn default() -> Self {
            OpenOpts {
                family: None,
                features: &[],
                hash_shards: true,
                threads: 4,
            }
        }
    }

    fn open_in(t: fixture::Tamper, o: OpenOpts) -> Result<Pack, Error> {
        open_in_why(t, o, None)
    }

    fn open_in_with_why(t: fixture::Tamper, o: OpenOpts, why: &mut Why) -> Result<Pack, Error> {
        open_in_why(t, o, Some(why))
    }

    fn open_in_why(t: fixture::Tamper, o: OpenOpts, why: Option<&mut Why>) -> Result<Pack, Error> {
        let tmp = TempDir::new("pack");
        fixture::write(tmp.path(), t);
        open(
            tmp.path(),
            Options {
                family: o.family,
                features: o.features,
                hash_shards: o.hash_shards,
                threads: o.threads,
                why,
            },
        )
    }

    fn expect_refused(t: fixture::Tamper, want: Error, o: OpenOpts) {
        let mut why = Why::default();
        match open_in_with_why(t, o, &mut why) {
            Ok(_) => panic!("expected {want:?}, got a pack"),
            Err(err) => assert_eq!(err, want),
        }
    }

    #[test]
    fn a_good_pack_verifies_and_exposes_its_entries() {
        let p = open_in(
            fixture::Tamper::None,
            OpenOpts {
                family: Some("qwen3_5"),
                ..Default::default()
            },
        )
        .expect("good pack opens");
        assert_eq!(p.family, "qwen3_5");
        assert_eq!(p.version, "eaq.pack/0");
        assert_eq!(p.shards.len(), 2);
        assert_eq!(p.n_tensors, 4);
        let head = p.entry("lm_head").expect("head entry");
        assert_eq!(head.format, Format::Trellis);
        assert_eq!(head.parts.len(), 3);
        assert_eq!(head.params.get("K").and_then(Value::as_i64), Some(64));
        assert_eq!(
            p.entry("model.norm.weight").expect("norm entry").shard,
            "model-00002.safetensors"
        );
        assert!(p.entry("nope").is_none());
    }

    #[test]
    fn entries_kept_in_the_shard_headers_read_as_inline_ones_do_none_at_all_is_refused() {
        let p = open_in(fixture::Tamper::EntriesInHeader, OpenOpts::default())
            .expect("header entries open");
        assert_eq!(p.entries.len(), 2);
        assert_eq!(
            p.entry("lm_head").expect("head entry").shard,
            "model-00001.safetensors"
        );
        assert_eq!(
            p.entry("model.norm.weight").expect("norm entry").shard,
            "model-00002.safetensors"
        );
        expect_refused(
            fixture::Tamper::EntriesAbsent,
            Error::BadManifest,
            OpenOpts::default(),
        );
    }

    #[test]
    fn config_json_decides_what_is_an_eaq_pack() {
        let tmp = TempDir::new("config");
        let dir = tmp.path();
        let cfg = dir.join("config.json");
        assert!(!is_eaq(dir)); // no config.json
        fs::write(
            &cfg,
            "{\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":3.0}}",
        )
        .expect("write config");
        assert!(!is_eaq(dir));
        fs::write(&cfg, "{\"quantization\":{\"bits\":4,\"group_size\":64}}").expect("write config");
        assert!(!is_eaq(dir));
        fs::write(
            &cfg,
            "{\"text_config\":{\"quantization_config\":{\"quant_method\":\"EAQ\"}}}",
        )
        .expect("write config");
        assert!(is_eaq(dir));
        fs::write(
            &cfg,
            "{\"quantization_config\":{\"quant_method\":\"exl3\"}}",
        )
        .expect("write config");
        assert_eq!(open(dir, Options::default()).err(), Some(Error::NotEaq));
    }

    #[test]
    fn a_config_that_does_not_name_the_manifest_and_its_hash_is_refused() {
        expect_refused(
            fixture::Tamper::ConfigName,
            Error::BadConfig,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::ConfigShaShort,
            Error::BadConfig,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::ConfigHash,
            Error::ManifestHashMismatch,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::ManifestEdited,
            Error::ManifestHashMismatch,
            OpenOpts::default(),
        );
    }

    #[test]
    fn a_pack_the_writer_did_not_finish_or_another_packs_marker_is_refused() {
        expect_refused(
            fixture::Tamper::NoMarker,
            Error::MarkerMissing,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::MarkerOther,
            Error::MarkerMismatch,
            OpenOpts::default(),
        );
    }

    #[test]
    fn layout_pack_version_family_and_required_features_are_gates() {
        expect_refused(
            fixture::Tamper::Layout,
            Error::UnsupportedLayout,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::PackVersion,
            Error::UnsupportedPackVersion,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::Family,
            Error::FamilyMismatch,
            OpenOpts {
                family: Some("qwen3_5"),
                ..Default::default()
            },
        );
        expect_refused(
            fixture::Tamper::Feature,
            Error::MissingFeature,
            OpenOpts::default(),
        );
        // no family asked for: any is served
        let _ = open_in(fixture::Tamper::Family, OpenOpts::default()).expect("any family");
        let q = open_in(
            fixture::Tamper::Feature,
            OpenOpts {
                features: &["eaq.future/9"],
                ..Default::default()
            },
        )
        .expect("feature supplied");
        assert_eq!(q.features[0], "eaq.future/9");
    }

    #[test]
    fn a_dictionary_must_be_one_of_tensorfolds_own_tables_with_the_same_hash() {
        expect_refused(
            fixture::Tamper::DictionaryId,
            Error::UnknownDictionary,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::DictionaryHash,
            Error::DictionaryMismatch,
            OpenOpts::default(),
        );
        let d = codebook_sha(Codebook::Mcg);
        let e = codebook_sha(Codebook::Mul1);
        assert_ne!(d, e);
    }

    #[test]
    fn an_unknown_entry_format_is_refused() {
        expect_refused(
            fixture::Tamper::Format,
            Error::UnknownFormat,
            OpenOpts::default(),
        );
    }

    #[test]
    fn shard_bytes_a_flipped_byte_fails_the_hash_a_short_or_missing_file_fails_earlier() {
        expect_refused(
            fixture::Tamper::ShardFlip,
            Error::ShardHashMismatch,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::ShardFlip,
            Error::ShardHashMismatch,
            OpenOpts {
                threads: 1,
                ..Default::default()
            },
        );
        expect_refused(
            fixture::Tamper::ShardTruncated,
            Error::ShardSizeMismatch,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::ShardTruncated,
            Error::ShardSizeMismatch,
            OpenOpts {
                hash_shards: false,
                ..Default::default()
            },
        );
        expect_refused(
            fixture::Tamper::ShardMissing,
            Error::ShardMissing,
            OpenOpts::default(),
        );
        // the sizes and the inventory still hold
        let _ = open_in(
            fixture::Tamper::ShardFlip,
            OpenOpts {
                hash_shards: false,
                ..Default::default()
            },
        )
        .expect("flipped byte without hashing");
    }

    #[test]
    fn a_shards_header_length_is_read_as_core_reads_it_one_byte_past_the_file_or_the_u64_maximum_is_refused()
     {
        expect_refused(
            fixture::Tamper::HeaderPastFile,
            Error::BadShard,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::HeaderMax,
            Error::BadShard,
            OpenOpts {
                hash_shards: false,
                ..Default::default()
            },
        );
    }

    #[test]
    fn the_shard_headers_must_hold_exactly_the_manifests_tensors() {
        expect_refused(
            fixture::Tamper::TensorExtra,
            Error::TensorExtra,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::TensorMissing,
            Error::TensorMissing,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::TensorDtype,
            Error::TensorMismatch,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::TensorShape,
            Error::TensorMismatch,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::TensorDuplicate,
            Error::DuplicateTensor,
            OpenOpts::default(),
        );
    }

    #[test]
    fn a_refusal_names_what_it_is_about() {
        let mut why = Why::default();
        match open_in_with_why(fixture::Tamper::TensorExtra, OpenOpts::default(), &mut why) {
            Err(err) => assert_eq!(err, Error::TensorExtra),
            Ok(_) => panic!("expected TensorExtra"),
        }
        assert_eq!(why.text(), "stray.weight");
        let mut why = Why::default();
        match open_in_with_why(fixture::Tamper::ShardFlip, OpenOpts::default(), &mut why) {
            Err(err) => assert_eq!(err, Error::ShardHashMismatch),
            Ok(_) => panic!("expected ShardHashMismatch"),
        }
        assert_eq!(why.text(), "model-00001.safetensors");
    }

    #[test]
    fn the_codebook_table_hashes_follow_the_decoder_not_a_stored_constant() {
        let a = codebook_sha(Codebook::Inst3);
        let mut h = Sha256::new();
        for s in 0..65536u32 {
            let two = exl3_format::codebook_value(Codebook::Inst3, s as u16).to_le_bytes();
            h.update(two);
        }
        let b: [u8; 32] = h.finalize().into();
        assert_eq!(a, b);
    }

    #[test]
    fn the_three_tables_hash_to_the_values_an_independent_numpy_writer_recorded() {
        let want = [
            (
                Codebook::Inst3,
                "ad88de2dcff5bb05fff2faec37cceceb43aa1c2e8203f9d81a6fbd6dd3393eea",
            ),
            (
                Codebook::Mcg,
                "95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9",
            ),
            (
                Codebook::Mul1,
                "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8",
            ),
        ];
        for (cb, expected) in want {
            let have = fixture::hex(&codebook_sha(cb));
            assert_eq!(have, expected);
        }
    }

    #[test]
    fn an_inline_entrys_shard_must_be_listed_and_must_hold_the_entrys_tensors() {
        expect_refused(
            fixture::Tamper::EntryShardOutside,
            Error::UnknownShard,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::EntryShardOther,
            Error::TensorMisplaced,
            OpenOpts::default(),
        );
    }

    #[test]
    fn a_trellis_entrys_dictionary_must_be_one_the_manifest_declares() {
        expect_refused(
            fixture::Tamper::DictionaryUnused,
            Error::UnknownDictionary,
            OpenOpts::default(),
        );
        expect_refused(
            fixture::Tamper::DictionariesEmpty,
            Error::UnknownDictionary,
            OpenOpts::default(),
        );
    }

    #[test]
    fn two_entries_with_one_name_are_refused() {
        expect_refused(
            fixture::Tamper::EntryDuplicate,
            Error::DuplicateEntry,
            OpenOpts::default(),
        );
    }

    #[test]
    fn a_hash_worker_without_its_buffer_is_an_allocation_failure_not_a_shards() {
        let tmp = TempDir::new("oom");
        fixture::write(tmp.path(), fixture::Tamper::None);
        let no_big = |len: usize| {
            if len >= 4 << 20 {
                None
            } else {
                Some(vec![0u8; len])
            }
        };
        assert_eq!(
            open_with(tmp.path(), Options::default(), &no_big).err(),
            Some(Error::OutOfMemory)
        );
    }

    #[cfg(any(unix, windows))]
    fn symlink_file(src: &Path, dst: &Path) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(src, dst)
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(src, dst)
        }
    }

    #[test]
    fn a_shard_linked_outside_the_packs_folder_is_refused_a_snapshots_links_into_its_blobs_verify()
    {
        let tmp = TempDir::new("links");
        let root = tmp.path();
        let pack = root.join("pack");
        fs::create_dir_all(&pack).expect("pack dir");
        fixture::write(&pack, fixture::Tamper::None);
        fs::rename(
            pack.join("model-00002.safetensors"),
            root.join("outside.safetensors"),
        )
        .expect("move shard outside");
        if let Err(e) = symlink_file(
            Path::new("../outside.safetensors"),
            &pack.join("model-00002.safetensors"),
        ) {
            if cfg!(windows) && e.kind() == std::io::ErrorKind::PermissionDenied {
                return; // symlinks need privilege on Windows
            }
            panic!("symlink: {e}");
        }
        let mut why = Why::default();
        assert_eq!(
            open(
                &pack,
                Options {
                    why: Some(&mut why),
                    ..Default::default()
                }
            )
            .err(),
            Some(Error::ShardOutside)
        );
        assert_eq!(why.text(), "model-00002.safetensors");

        let snap = root.join("models--t").join("snapshots").join("r1");
        let blobs = root.join("models--t").join("blobs");
        fs::create_dir_all(&snap).expect("snapshot dir");
        fs::create_dir_all(&blobs).expect("blobs dir");
        fixture::write(&snap, fixture::Tamper::None);
        for name in ["model-00001.safetensors", "model-00002.safetensors"] {
            fs::rename(snap.join(name), blobs.join(name)).expect("move shard to blobs");
            let link = format!("../../blobs/{name}");
            symlink_file(Path::new(&link), &snap.join(name)).expect("symlink into blobs");
        }
        let p = open(&snap, Options::default()).expect("snapshot opens");
        assert_eq!(p.shards.len(), 2);
    }

    #[test]
    fn an_empty_pack_verifies_and_hashes_nothing_even_when_no_hash_buffer_can_be_had() {
        let tmp = TempDir::new("empty");
        fixture::write(tmp.path(), fixture::Tamper::Empty);
        let no_big = |len: usize| {
            if len >= 4 << 20 {
                None
            } else {
                Some(vec![0u8; len])
            }
        };
        let p = open_with(tmp.path(), Options::default(), &no_big).expect("empty pack opens");
        assert_eq!(p.shards.len(), 0);
        assert_eq!(p.entries.len(), 0);
    }

    mod fixture {
        use super::*;
        use serde_json::json;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Tamper {
            None,
            ConfigHash,
            ConfigName,
            ConfigShaShort,
            ManifestEdited,
            NoMarker,
            MarkerOther,
            Layout,
            PackVersion,
            Family,
            Feature,
            DictionaryId,
            DictionaryHash,
            Format,
            ShardFlip,
            ShardTruncated,
            ShardMissing,
            TensorExtra,
            TensorMissing,
            TensorDtype,
            TensorShape,
            TensorDuplicate,
            EntriesInHeader,
            EntriesAbsent,
            EntryShardOutside,
            EntryShardOther,
            DictionaryUnused,
            DictionariesEmpty,
            EntryDuplicate,
            Empty,
            HeaderPastFile,
            HeaderMax,
        }

        struct Spec {
            name: String,
            dtype: String,
            shape: String,
            bytes: usize,
        }

        pub fn hex(bytes: &[u8; 32]) -> String {
            encode_hex(bytes)
        }

        pub fn sha(data: &[u8]) -> String {
            let d: [u8; 32] = Sha256::digest(data).into();
            encode_hex(&d)
        }

        fn image(specs: &[Spec], meta: Option<&str>) -> Vec<u8> {
            let mut header = String::new();
            header.push('{');
            if let Some(m) = meta {
                header.push_str("\"__metadata__\":{\"eaq.entries\":");
                header.push_str(&serde_json::to_string(m).expect("json string"));
                header.push('}');
                if !specs.is_empty() {
                    header.push(',');
                }
            }
            let mut at = 0usize;
            for (i, s) in specs.iter().enumerate() {
                if i > 0 {
                    header.push(',');
                }
                header.push_str(&format!(
                    "\"{}\":{{\"dtype\":\"{}\",\"shape\":{},\"data_offsets\":[{},{}]}}",
                    s.name,
                    s.dtype,
                    s.shape,
                    at,
                    at + s.bytes
                ));
                at += s.bytes;
            }
            header.push('}');
            let mut out = vec![0u8; 8 + header.len() + at];
            out[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
            out[8..8 + header.len()].copy_from_slice(header.as_bytes());
            for (i, b) in out[8 + header.len()..].iter_mut().enumerate() {
                *b = (i % 251) as u8;
            }
            out
        }

        pub fn write(dir: &Path, t: Tamper) {
            if t == Tamper::Empty {
                return write_empty(dir);
            }
            let bits: u8 = 6;
            let words = 16 * bits as usize;
            let trellis_shape = format!("[4,8,{words}]");
            let mut s1 = vec![
                Spec {
                    name: "lm_head.trellis".to_string(),
                    dtype: "I16".to_string(),
                    shape: trellis_shape,
                    bytes: 2 * 4 * 8 * words,
                },
                Spec {
                    name: "lm_head.suh".to_string(),
                    dtype: "F16".to_string(),
                    shape: "[64]".to_string(),
                    bytes: 128,
                },
                Spec {
                    name: "lm_head.svh".to_string(),
                    dtype: "F16".to_string(),
                    shape: "[128]".to_string(),
                    bytes: 256,
                },
                Spec {
                    name: "stray.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: "[2]".to_string(),
                    bytes: 4,
                },
            ];
            if t != Tamper::TensorExtra {
                s1.pop();
            }
            let mut s2 = vec![Spec {
                name: "model.norm.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: "[64]".to_string(),
                bytes: 128,
            }];
            if t == Tamper::TensorDtype {
                s2[0].dtype = "F16".to_string();
            }
            if t == Tamper::TensorShape {
                s2[0].shape = "[2,32]".to_string();
            }
            if t == Tamper::TensorDuplicate {
                s2[0].name = "lm_head.suh".to_string();
            }
            let table = codebook_sha(Codebook::Mul1);
            let dict_hash = if t == Tamper::DictionaryHash {
                sha(b"x")
            } else {
                encode_hex(&table)
            };
            let head_entry = json!({
                "name": "lm_head",
                "format": if t == Tamper::Format { "eaq.mystery/0" } else { "eaq.trellis/0" },
                "params": {
                    "bits": 6.0,
                    "K": 64,
                    "N": 128,
                    "dictionary": if t == Tamper::DictionaryUnused { "exl3.mcg.v1" } else { "exl3.mul1.v1" },
                },
                "shard": if t == Tamper::EntryShardOutside { "../outside.safetensors" } else { "model-00001.safetensors" },
                "parts": {
                    "trellis": {"tensor": "lm_head.trellis", "dtype": "I16", "shape": [4, 8, words]},
                    "suh": {"tensor": "lm_head.suh", "dtype": "F16", "shape": [64]},
                    "svh": {"tensor": "lm_head.svh", "dtype": "F16", "shape": [128]},
                },
            });
            let norm_entry = json!({
                "name": if t == Tamper::EntryDuplicate { "lm_head" } else { "model.norm.weight" },
                "format": "eaq.dense/0",
                "params": {},
                "shard": if t == Tamper::EntryShardOther { "model-00001.safetensors" } else { "model-00002.safetensors" },
                "parts": {
                    "data": {
                        "tensor": if t == Tamper::TensorMissing { "model.norm.gone" } else { "model.norm.weight" },
                        "dtype": "BF16",
                        "shape": [64],
                    },
                },
            });
            let entries = json!([head_entry.clone(), norm_entry.clone()]);
            let inline_entries = t != Tamper::EntriesInHeader && t != Tamper::EntriesAbsent;
            let meta1 = if t == Tamper::EntriesInHeader {
                Some(Value::Array(vec![head_entry.clone()]).to_string())
            } else {
                None
            };
            let mut img1 = image(&s1, meta1.as_deref());
            if t == Tamper::HeaderPastFile {
                let len = img1.len() as u64 - 7;
                img1[..8].copy_from_slice(&len.to_le_bytes());
            }
            if t == Tamper::HeaderMax {
                img1[..8].copy_from_slice(&u64::MAX.to_le_bytes());
            }
            let meta2 = if t == Tamper::EntriesInHeader {
                Some(Value::Array(vec![norm_entry.clone()]).to_string())
            } else {
                None
            };
            let img2 = image(&s2, meta2.as_deref());
            let dict_name = if t == Tamper::DictionaryId {
                "exl3.made.up"
            } else {
                "exl3.mul1.v1"
            };
            let dicts = if t == Tamper::DictionariesEmpty {
                json!({})
            } else {
                json!({ dict_name: { "table_sha256": dict_hash } })
            };
            let layout = if t == Tamper::Layout {
                "eaq-container/v9"
            } else {
                LAYOUT
            };
            let family = if t == Tamper::Family {
                "glm5_next"
            } else {
                "qwen3_5"
            };
            let features = if t == Tamper::Feature {
                json!(["eaq.future/9"])
            } else {
                json!([])
            };
            let mut manifest_obj = Map::new();
            manifest_obj.insert("eaq_layout".to_string(), json!(layout));
            manifest_obj.insert(
                "eaq_pack".to_string(),
                json!(if t == Tamper::PackVersion {
                    "eaq.pack/9"
                } else {
                    "eaq.pack/0"
                }),
            );
            manifest_obj.insert("model".to_string(), json!({"adapter": {"family": family}}));
            manifest_obj.insert("required_features".to_string(), features);
            manifest_obj.insert("dictionaries".to_string(), dicts);
            manifest_obj.insert("n_entries".to_string(), json!(2));
            manifest_obj.insert(
                "shards".to_string(),
                json!([
                    {
                        "file": "model-00001.safetensors",
                        "bytes": img1.len(),
                        "sha256": sha(&img1),
                    },
                    {
                        "file": "model-00002.safetensors",
                        "bytes": img2.len(),
                        "sha256": sha(&img2),
                    },
                ]),
            );
            if inline_entries {
                manifest_obj.insert("entries_inline".to_string(), json!(true));
                manifest_obj.insert("entries".to_string(), entries);
            }
            let manifest = Value::Object(manifest_obj).to_string();
            let mut h = sha(manifest.as_bytes());
            if t == Tamper::ConfigHash {
                h = sha(b"other");
            }
            let config = json!({
                "vocab_size": 128,
                "quantization_config": {
                    "quant_method": "eaq",
                    "manifest": if t == Tamper::ConfigName { "../eaq_manifest.json" } else { MANIFEST_NAME },
                    "manifest_sha256": if t == Tamper::ConfigShaShort { &h[..60] } else { &h[..] },
                    "average_bits_trellis": 5.0,
                },
            })
            .to_string();
            let marker = json!({
                "manifest_sha256": &h,
                "eaq_layout": layout,
                "n_shards": 2,
                "n_entries": if t == Tamper::MarkerOther { 3 } else { 2 },
            })
            .to_string();
            fs::write(dir.join("config.json"), config.as_bytes()).expect("write config");
            let manifest_text = if t == Tamper::ManifestEdited {
                format!("{manifest} ")
            } else {
                manifest
            };
            fs::write(dir.join(MANIFEST_NAME), manifest_text.as_bytes()).expect("write manifest");
            if t != Tamper::NoMarker {
                fs::write(dir.join(MARKER_NAME), marker.as_bytes()).expect("write marker");
            }
            if t == Tamper::ShardFlip {
                let last = img1.len() - 1;
                img1[last] ^= 1;
            }
            let out1: &[u8] = if t == Tamper::ShardTruncated {
                &img1[..img1.len() - 4]
            } else {
                &img1
            };
            if t != Tamper::ShardMissing {
                fs::write(dir.join("model-00001.safetensors"), out1).expect("write shard 1");
            }
            fs::write(dir.join("model-00002.safetensors"), &img2).expect("write shard 2");
        }

        fn write_empty(dir: &Path) {
            let manifest = json!({
                "eaq_layout": LAYOUT,
                "eaq_pack": "eaq.pack/0",
                "model": {"adapter": {"family": "qwen3_5"}},
                "dictionaries": {},
                "n_entries": 0,
                "shards": [],
                "entries_inline": true,
                "entries": [],
            })
            .to_string();
            let h = sha(manifest.as_bytes());
            let config = json!({
                "quantization_config": {
                    "quant_method": "eaq",
                    "manifest": MANIFEST_NAME,
                    "manifest_sha256": &h,
                },
            })
            .to_string();
            let marker = json!({
                "manifest_sha256": &h,
                "eaq_layout": LAYOUT,
                "n_shards": 0,
                "n_entries": 0,
            })
            .to_string();
            fs::write(dir.join("config.json"), config.as_bytes()).expect("write config");
            fs::write(dir.join(MANIFEST_NAME), manifest.as_bytes()).expect("write manifest");
            fs::write(dir.join(MARKER_NAME), marker.as_bytes()).expect("write marker");
        }
    }
}
