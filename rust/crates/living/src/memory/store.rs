//! Safetensors reader and atomic writer for Folded Memory Weights: numeric
//! tensors and metadata, no plaintext.
//!
//! Port of `zig/src/living/memory/store.zig` (514 lines). Zig's `std.Io`
//! calls become `std::fs` with the same atomic temp-and-rename staging and
//! owner-only (0600) permissions; the error names the tests match are kept.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

/// v8: every value whole as computed (BF16 KV, F32 recurrent changes,
/// prototypes, floats); older banks were not.
///
/// Upstream: `store.zig:7  pub const format_tag`.
pub const FORMAT_TAG: &str = "tf-living-memory-v8";
const INEXACT_TAGS: [&str; 4] = [
    "tf-living-memory-v7",
    "tf-living-memory-v6",
    "tf-living-memory-v4",
    "tf-living-memory-v3",
];

/// Learned memory is private: the base, its temporary and the journal are
/// created readable by the owner alone.
///
/// Upstream: `store.zig:448  pub const private_file`.
pub const PRIVATE_MODE: u32 = 0o600;

/// Whether `tag` names a format that stored quantized values: such a bank is
/// refused, never read approximately.
///
/// Upstream: `store.zig:11  pub fn inexactFormat`.
pub fn inexact_format(tag: &str) -> bool {
    INEXACT_TAGS.contains(&tag)
}

/// Upstream: `store.zig:15  pub const file_name`.
pub const FILE_NAME: &str = "living-weights.safetensors";
/// Upstream: `store.zig:16  pub const delta_file_name`.
pub const DELTA_FILE_NAME: &str = "living-weights.delta";

pub use crate::memory::journal::{
    AppendResult, DELTA_MAGIC, DeltaFrame, DeltaOp, append_delta_frame,
    append_delta_frame_with_sync, append_delta_frames_with_sync, read_delta_frames,
};

/// Upstream: `store.zig:18  pub const delta_magic`.
pub const DELTA_MAGIC_ALIAS: [u8; 4] = DELTA_MAGIC;

/// Upstream: `store.zig:26  pub const AtomicWriteResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomicWriteResult {
    pub bytes: u64,
    pub published: bool,
}

/// The store and journal's refusals (upstream's error sets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// An allocator or OS failure without a named upstream error.
    Io(String),
    BadTensorByteLength,
    FileTooBig,
    BadSafetensors,
    UnsupportedDType,
    LivingWeightsCorrupt,
    MissingTensor,
    BadTensorShape,
    TooManyRecords,
    FrameTooBig,
    ShortRead,
    PathAlreadyExists,
    DeltaNotRegular,
    DirectorySyncFailed,
    BadLivingWeights,
    MissingMetadata,
    AccessDenied,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(s) => f.write_str(s),
            Error::BadTensorByteLength => f.write_str("BadTensorByteLength"),
            Error::FileTooBig => f.write_str("FileTooBig"),
            Error::BadSafetensors => f.write_str("BadSafetensors"),
            Error::UnsupportedDType => f.write_str("UnsupportedDType"),
            Error::LivingWeightsCorrupt => f.write_str("LivingWeightsCorrupt"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::BadTensorShape => f.write_str("BadTensorShape"),
            Error::TooManyRecords => f.write_str("TooManyRecords"),
            Error::FrameTooBig => f.write_str("FrameTooBig"),
            Error::ShortRead => f.write_str("ShortRead"),
            Error::PathAlreadyExists => f.write_str("PathAlreadyExists"),
            Error::DeltaNotRegular => f.write_str("DeltaNotRegular"),
            Error::DirectorySyncFailed => f.write_str("DirectorySyncFailed"),
            Error::BadLivingWeights => f.write_str("BadLivingWeights"),
            Error::MissingMetadata => f.write_str("MissingMetadata"),
            Error::AccessDenied => f.write_str("AccessDenied"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e.to_string())
    }
}

/// The tensors' dtypes in a Folded Memory file.
///
/// Upstream: `store.zig:30  pub const DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U8,
    I8,
    Bf16,
    U32,
    F32,
}

impl DType {
    /// Upstream: `store.zig:38  pub fn tag`.
    pub fn tag(self) -> &'static str {
        match self {
            DType::U8 => "U8",
            DType::I8 => "I8",
            DType::Bf16 => "BF16",
            DType::U32 => "U32",
            DType::F32 => "F32",
        }
    }

    /// Upstream: `store.zig:48  pub fn parse`.
    pub fn parse(s: &str) -> Option<DType> {
        match s {
            "U8" => Some(DType::U8),
            "I8" => Some(DType::I8),
            "BF16" => Some(DType::Bf16),
            "U32" => Some(DType::U32),
            "F32" => Some(DType::F32),
            _ => None,
        }
    }

    /// Upstream: `store.zig:57  pub fn size`.
    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::I8 => 1,
            DType::Bf16 => 2,
            DType::U32 | DType::F32 => 4,
        }
    }
}

/// One tensor to write.
///
/// Upstream: `store.zig:65  pub const TensorSpec`.
#[derive(Clone, Copy, Debug)]
pub struct TensorSpec<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// One metadata key/value pair to write.
///
/// Upstream: `store.zig:72  pub const MetaKV`.
#[derive(Clone, Copy, Debug)]
pub struct MetaKV<'a> {
    pub key: &'a str,
    pub value: &'a str,
}

/// The IEEE CRC-32 the writer records (`std.hash.Crc32`).
pub(crate) fn crc32_parts(parts: &[&[u8]]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for part in parts {
        for &byte in *part {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
    }
    !crc
}

pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    crc32_parts(&[bytes])
}

/// Upstream: `store.zig:153  fn appendJsonString`.
fn append_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `"data_crc32"` over every tensor's bytes in order, which is the data
/// section the header describes.
///
/// Upstream: `store.zig:451  fn appendCrc`.
fn append_crc(hdr: &mut String, comma: bool, tensors: &[TensorSpec<'_>]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for t in tensors {
        for byte in t.bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
    }
    let crc = !crc;
    hdr.push_str(&format!(
        "{}\"data_crc32\":\"{}\"",
        if comma { "," } else { "" },
        crc
    ));
    crc
}

fn build_header(meta: &[MetaKV<'_>], tensors: &[TensorSpec<'_>]) -> Result<(String, usize), Error> {
    let mut hdr = String::from("{\"__metadata__\":{");
    for (i, kv) in meta.iter().enumerate() {
        if i > 0 {
            hdr.push(',');
        }
        append_json_string(&mut hdr, kv.key);
        hdr.push(':');
        append_json_string(&mut hdr, kv.value);
    }
    append_crc(&mut hdr, !meta.is_empty(), tensors);
    hdr.push('}');
    let mut offset: usize = 0;
    for t in tensors {
        let mut numel: usize = 1;
        for d in t.shape {
            numel = numel.checked_mul(*d).ok_or(Error::BadTensorByteLength)?;
        }
        let expected = numel
            .checked_mul(t.dtype.size())
            .ok_or(Error::BadTensorByteLength)?;
        if t.bytes.len() != expected {
            return Err(Error::BadTensorByteLength);
        }
        hdr.push(',');
        append_json_string(&mut hdr, t.name);
        hdr.push_str(":{\"dtype\":\"");
        hdr.push_str(t.dtype.tag());
        hdr.push_str("\",\"shape\":[");
        for (si, d) in t.shape.iter().enumerate() {
            if si > 0 {
                hdr.push(',');
            }
            hdr.push_str(&d.to_string());
        }
        let end_off = offset
            .checked_add(t.bytes.len())
            .ok_or(Error::BadTensorByteLength)?;
        hdr.push_str(&format!("],\"data_offsets\":[{},{}]}}", offset, end_off));
        offset = end_off;
    }
    hdr.push('}');
    while hdr.len() % 8 != 0 {
        hdr.push(' ');
    }
    Ok((hdr, offset))
}

fn stage_and_replace(path: &str, header: &[u8], tensors: &[TensorSpec<'_>]) -> Result<u64, Error> {
    let hlen_u64 = u64::try_from(header.len()).map_err(|_| Error::FileTooBig)?;
    let mut data_len: u64 = 0;
    for t in tensors {
        data_len = data_len
            .checked_add(t.bytes.len() as u64)
            .ok_or(Error::FileTooBig)?;
    }
    let data_start = 8u64.checked_add(hlen_u64).ok_or(Error::FileTooBig)?;
    let byte_count = data_start.checked_add(data_len).ok_or(Error::FileTooBig)?;

    let path_obj = Path::new(path);
    let parent = path_obj
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path_obj
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("living-weights.safetensors");
    static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = parent.join(format!(".{}.tmp-{}-{}", name, std::process::id(), seq));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(PRIVATE_MODE);
    }
    let mut file = opts.open(&tmp)?;
    let cleanup = |tmp: &Path| {
        let _ = fs::remove_file(tmp);
    };
    let write = (|| -> Result<(), Error> {
        file.write_all(&hlen_u64.to_le_bytes())?;
        file.write_all(header)?;
        for t in tensors {
            if !t.bytes.is_empty() {
                file.write_all(t.bytes)?;
            }
        }
        file.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write {
        drop(file);
        cleanup(&tmp);
        return Err(e);
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp, path_obj) {
        cleanup(&tmp);
        return Err(Error::Io(e.to_string()));
    }
    Ok(byte_count)
}

/// Atomically writes a valid `.safetensors` file (8-byte LE header len + JSON
/// header + raw tensor payload).
///
/// Upstream: `store.zig:78  pub fn writeFileAtomic`.
pub fn write_file_atomic(
    path: &str,
    meta: &[MetaKV<'_>],
    tensors: &[TensorSpec<'_>],
) -> Result<u64, Error> {
    let mut result = AtomicWriteResult::default();
    write_file_atomic_with_sync(path, meta, tensors, &mut result, &mut |p| sync_parent(p))?;
    Ok(result.bytes)
}

/// A published base name is a committed save even when its later directory
/// sync fails.
///
/// Upstream: `store.zig:84  pub fn writeFileAtomicWithSync`.
pub fn write_file_atomic_with_sync<F>(
    path: &str,
    meta: &[MetaKV<'_>],
    tensors: &[TensorSpec<'_>],
    result: &mut AtomicWriteResult,
    sync_dir: &mut F,
) -> Result<(), Error>
where
    F: FnMut(&str) -> Result<(), Error>,
{
    *result = AtomicWriteResult::default();
    let (header, _offset) = build_header(meta, tensors)?;
    let bytes = stage_and_replace(path, header.as_bytes(), tensors)?;
    result.bytes = bytes;
    result.published = true;
    sync_dir(path)?;
    Ok(())
}

/// The rename itself made durable: the directory holding `path` synced
/// (POSIX; Windows has no directory sync).
///
/// Upstream: `store.zig:144  pub fn syncParent`.
pub fn sync_parent(path: &str) -> Result<(), Error> {
    if cfg!(target_os = "windows") {
        return Ok(());
    }
    let parent = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let dir = fs::File::open(parent)?;
    dir.sync_all()?;
    Ok(())
}

/// One parsed tensor.
///
/// Upstream: `store.zig:174  pub const LoadedTensor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedTensor {
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; 5],
    pub bytes: Vec<u8>,
}

/// A parsed Folded Memory safetensors file.
///
/// Upstream: `store.zig:181  pub const LoadedFile`.
#[derive(Clone, Debug)]
pub struct LoadedFile {
    pub raw: Vec<u8>,
    pub data_len: usize,
    pub meta: HashMap<String, String>,
    pub tensors: HashMap<String, LoadedTensor>,
}

impl LoadedFile {
    /// Upstream: `store.zig:197  pub fn getMeta`.
    pub fn get_meta(&self, key: &str) -> Option<&str> {
        self.meta.get(key).map(String::as_str)
    }

    /// Upstream: `store.zig:201  pub fn getTensor`.
    pub fn get_tensor(&self, name: &str) -> Option<&LoadedTensor> {
        self.tensors.get(name)
    }

    /// Upstream: `store.zig:205  pub fn copyF32`.
    pub fn copy_f32(&self, name: &str, expected_len: usize) -> Result<Vec<f32>, Error> {
        let t = self.get_tensor(name).ok_or(Error::MissingTensor)?;
        let expected_bytes = expected_len.checked_mul(4).ok_or(Error::BadTensorShape)?;
        if t.dtype != DType::F32 || t.bytes.len() != expected_bytes {
            return Err(Error::BadTensorShape);
        }
        Ok(t.bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4")))
            .collect())
    }

    /// Upstream: `store.zig:216  pub fn copyU8`.
    pub fn copy_u8(&self, name: &str, expected_len: usize) -> Result<Vec<u8>, Error> {
        let t = self.get_tensor(name).ok_or(Error::MissingTensor)?;
        if t.dtype != DType::U8 || t.bytes.len() != expected_len {
            return Err(Error::BadTensorShape);
        }
        Ok(t.bytes.clone())
    }

    /// Upstream: `store.zig:226  pub fn copyI8`.
    pub fn copy_i8(&self, name: &str, expected_len: usize) -> Result<Vec<i8>, Error> {
        let t = self.get_tensor(name).ok_or(Error::MissingTensor)?;
        if t.dtype != DType::I8 || t.bytes.len() != expected_len {
            return Err(Error::BadTensorShape);
        }
        Ok(t.bytes.iter().map(|b| *b as i8).collect())
    }

    /// Upstream: `store.zig:236  pub fn copyBf16`.
    pub fn copy_bf16(&self, name: &str, expected_len: usize) -> Result<Vec<u16>, Error> {
        let t = self.get_tensor(name).ok_or(Error::MissingTensor)?;
        let expected_bytes = expected_len.checked_mul(2).ok_or(Error::BadTensorShape)?;
        if t.dtype != DType::Bf16 || t.bytes.len() != expected_bytes {
            return Err(Error::BadTensorShape);
        }
        Ok(t.bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().expect("2")))
            .collect())
    }

    /// Upstream: `store.zig:246  pub fn copyU32`.
    pub fn copy_u32(&self, name: &str) -> Result<Vec<u32>, Error> {
        let t = self.get_tensor(name).ok_or(Error::MissingTensor)?;
        if t.dtype != DType::U32 || t.bytes.len() % 4 != 0 {
            return Err(Error::BadTensorShape);
        }
        Ok(t.bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4")))
            .collect())
    }
}

/// Serializes a complete valid `.safetensors` payload into an owned byte
/// buffer (used by delta frames).
///
/// Upstream: `store.zig:250  pub fn serializeToBytes`.
pub fn serialize_to_bytes(
    meta: &[MetaKV<'_>],
    tensors: &[TensorSpec<'_>],
) -> Result<Vec<u8>, Error> {
    let (hdr, offset) = build_header(meta, tensors)?;
    let hlen_u64 = hdr.len() as u64;
    let data_start = 8usize.checked_add(hdr.len()).ok_or(Error::FileTooBig)?;
    let out_len = data_start.checked_add(offset).ok_or(Error::FileTooBig)?;
    let mut out = vec![0u8; out_len];
    out[0..8].copy_from_slice(&hlen_u64.to_le_bytes());
    out[8..data_start].copy_from_slice(hdr.as_bytes());
    let mut pos = data_start;
    for t in tensors {
        if !t.bytes.is_empty() {
            out[pos..pos + t.bytes.len()].copy_from_slice(t.bytes);
            pos += t.bytes.len();
        }
    }
    Ok(out)
}

/// Checks quickly whether `<dir>/living-weights.safetensors` exists and
/// carries a supported Folded Memory format tag.
///
/// Upstream: `store.zig:310  pub fn isFoldedMemoryFile`.
pub fn is_folded_memory_file(path: &str) -> bool {
    probe_folded_memory_file(path).unwrap_or(false)
}

/// `isFoldedMemoryFile` for a load: false when absent or not a folded-memory
/// file, an error when it cannot be read.
///
/// Upstream: `store.zig:315  pub fn probeFoldedMemoryFile`.
pub fn probe_folded_memory_file(path: &str) -> Result<bool, Error> {
    let f = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(Error::Io(e.to_string())),
    };
    let len = f.metadata()?.len();
    if len < 16 {
        return Ok(false);
    }
    let mut buf = Vec::new();
    {
        use std::io::Read;
        let mut f = f;
        f.read_to_end(&mut buf)?;
    }
    if buf.len() < 8 {
        return Ok(false);
    }
    let hlen = u64::from_le_bytes(buf[0..8].try_into().expect("8"));
    if hlen == 0 || hlen > 16 * 1024 * 1024 || 8 + hlen > len {
        return Ok(false);
    }
    let hdr = &buf[8..8 + hlen as usize];
    let find = |needle: &str| hdr.windows(needle.len()).any(|w| w == needle.as_bytes());
    if find(FORMAT_TAG) {
        return Ok(true);
    }
    for t in INEXACT_TAGS {
        if find(t) {
            return Ok(true); // found, so its load refuses it
        }
    }
    Ok(false)
}

/// Reads and validates a `living-weights.safetensors` file.
///
/// Upstream: `store.zig:333  pub fn readFile`.
pub fn read_file(path: &str) -> Result<LoadedFile, Error> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(Error::BadSafetensors);
    }
    let len = meta.len();
    if !(16..=8 * 1024 * 1024 * 1024).contains(&len) {
        return Err(Error::BadSafetensors);
    }
    let raw = fs::read(path)?;
    parse_owned_bytes(raw)
}

/// Parses an owned safetensors byte buffer.
///
/// Upstream: `store.zig:347  pub fn parseOwnedBytes`.
pub fn parse_owned_bytes(raw: Vec<u8>) -> Result<LoadedFile, Error> {
    let total_len = raw.len();
    if total_len < 16 {
        return Err(Error::BadSafetensors);
    }
    let hlen_u64 = u64::from_le_bytes(raw[0..8].try_into().expect("8"));
    let hlen = usize::try_from(hlen_u64).map_err(|_| Error::BadSafetensors)?;
    if hlen == 0 || hlen > 100_000_000 || 8 + hlen > total_len {
        return Err(Error::BadSafetensors);
    }
    let data_base = 8 + hlen;
    let data_len = total_len - data_base;
    let value: serde_json::Value =
        serde_json::from_slice(&raw[8..data_base]).map_err(|_| Error::BadSafetensors)?;
    let object = value.as_object().ok_or(Error::BadSafetensors)?;
    let mut meta: HashMap<String, String> = HashMap::new();
    let mut tensors: HashMap<String, LoadedTensor> = HashMap::new();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (key, val) in object {
        if key == "__metadata__" {
            let m = val.as_object().ok_or(Error::BadSafetensors)?;
            for (k, v) in m {
                if let Some(s) = v.as_str() {
                    meta.insert(k.clone(), s.to_string());
                }
            }
            continue;
        }
        let obj = val.as_object().ok_or(Error::BadSafetensors)?;
        let dt_val = obj.get("dtype").ok_or(Error::BadSafetensors)?;
        let dt_str = dt_val.as_str().ok_or(Error::BadSafetensors)?;
        let dtype = DType::parse(dt_str).ok_or(Error::UnsupportedDType)?;
        let sh_val = obj.get("shape").ok_or(Error::BadSafetensors)?;
        let sh_arr = sh_val.as_array().ok_or(Error::BadSafetensors)?;
        if sh_arr.len() > 5 {
            return Err(Error::BadSafetensors);
        }
        let mut shape = [1usize; 5];
        let mut numel: usize = 1;
        for (i, d) in sh_arr.iter().enumerate() {
            let dim = d.as_u64().ok_or(Error::BadSafetensors)?;
            shape[i] = usize::try_from(dim).map_err(|_| Error::BadSafetensors)?;
            numel = numel.checked_mul(shape[i]).ok_or(Error::BadSafetensors)?;
        }
        let off_val = obj.get("data_offsets").ok_or(Error::BadSafetensors)?;
        let off_arr = off_val.as_array().ok_or(Error::BadSafetensors)?;
        if off_arr.len() != 2 {
            return Err(Error::BadSafetensors);
        }
        let begin = off_arr[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Error::BadSafetensors)?;
        let end = off_arr[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Error::BadSafetensors)?;
        if end < begin {
            return Err(Error::BadSafetensors);
        }
        let expected_bytes = numel
            .checked_mul(dtype.size())
            .ok_or(Error::BadSafetensors)?;
        if end > data_len || end - begin != expected_bytes {
            return Err(Error::BadSafetensors);
        }
        ranges.push((begin, end));
        tensors.insert(
            key.clone(),
            LoadedTensor {
                dtype,
                rank: sh_arr.len() as u8,
                shape,
                bytes: raw[data_base + begin..data_base + end].to_vec(),
            },
        );
    }
    ranges.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut covered: usize = 0;
    for (begin, end) in ranges {
        if begin == end {
            continue;
        }
        if begin != covered {
            return Err(Error::BadSafetensors);
        }
        covered = end;
    }
    if covered != data_len {
        return Err(Error::BadSafetensors);
    }
    // the data section's CRC, when the writer recorded it: a flipped byte is
    // refused before any value is used
    if let Some(want) = meta.get("data_crc32") {
        let want = want
            .parse::<u32>()
            .map_err(|_| Error::LivingWeightsCorrupt)?;
        let got = crc32(&raw[data_base..]);
        if want != got {
            return Err(Error::LivingWeightsCorrupt);
        }
    }
    Ok(LoadedFile {
        raw,
        data_len,
        meta,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-living-store-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        dir.join(FILE_NAME).to_string_lossy().into_owned()
    }

    /// Upstream: `store.zig:466  test "store: atomic safetensors write + read roundtrip with metadata and all dtypes"`.
    #[test]
    fn atomic_safetensors_write_and_read_roundtrip_with_metadata_and_all_dtypes() {
        let path = temp_file("roundtrip");
        let f32_vals: [f32; 4] = [1.25, -2.5, 0.0, 42.0];
        let i8_vals: [i8; 4] = [-127, 0, 64, 127];
        let u32_vals: [u32; 3] = [10, 20, 30];
        let bf16_vals: [u16; 2] = [0x3f80, 0x4000];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let i8_bytes: Vec<u8> = i8_vals.iter().map(|v| *v as u8).collect();
        let u32_bytes: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta = [
            MetaKV {
                key: "format",
                value: FORMAT_TAG,
            },
            MetaKV {
                key: "model_family",
                value: "qwen3_5",
            },
        ];
        let tensors = [
            TensorSpec {
                name: "t.f32",
                dtype: DType::F32,
                shape: &[2, 2],
                bytes: &f32_bytes,
            },
            TensorSpec {
                name: "t.i8",
                dtype: DType::I8,
                shape: &[4],
                bytes: &i8_bytes,
            },
            TensorSpec {
                name: "t.u32",
                dtype: DType::U32,
                shape: &[3],
                bytes: &u32_bytes,
            },
            TensorSpec {
                name: "t.bf16",
                dtype: DType::Bf16,
                shape: &[2],
                bytes: &bf16_bytes,
            },
        ];
        let written = write_file_atomic(&path, &meta, &tensors).expect("written");
        assert!(written > 64);
        assert!(is_folded_memory_file(&path));
        let loaded = read_file(&path).expect("loaded");
        assert_eq!(loaded.get_meta("format"), Some(FORMAT_TAG));
        assert_eq!(loaded.copy_f32("t.f32", 4).unwrap(), f32_vals);
        assert_eq!(loaded.copy_i8("t.i8", 4).unwrap(), i8_vals);
        assert_eq!(loaded.copy_u32("t.u32").unwrap(), u32_vals);
        assert_eq!(loaded.copy_bf16("t.bf16", 2).unwrap(), bf16_vals);
        let _ = fs::remove_dir_all(Path::new(&path).parent().unwrap());
    }

    /// Port-added: inexact format tags are refused as approximate, the
    /// corrupt data CRC is refused, and a bad byte length fails before write.
    #[test]
    fn inexact_formats_and_corrupt_crc_are_refused() {
        for tag in INEXACT_TAGS {
            assert!(inexact_format(tag));
        }
        assert!(!inexact_format(FORMAT_TAG));
        let path = temp_file("crc");
        let vals: [f32; 1] = [1.5];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensors = [TensorSpec {
            name: "t",
            dtype: DType::F32,
            shape: &[1],
            bytes: &bytes,
        }];
        write_file_atomic(&path, &[], &tensors).expect("written");
        let mut raw = fs::read(&path).expect("read");
        *raw.last_mut().unwrap() ^= 1;
        assert_eq!(
            parse_owned_bytes(raw.clone()).err(),
            Some(Error::LivingWeightsCorrupt)
        );
        let bad = [TensorSpec {
            name: "bad",
            dtype: DType::F32,
            shape: &[2],
            bytes: &bytes,
        }];
        assert_eq!(
            serialize_to_bytes(&[], &bad),
            Err(Error::BadTensorByteLength)
        );
        let _ = fs::remove_dir_all(Path::new(&path).parent().unwrap());
    }
}
