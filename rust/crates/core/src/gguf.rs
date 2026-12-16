//! Checked GGUF v3 containers; metadata, tokenizer strings and tensor bytes
//! borrow the input until the document is dropped.
//!
//! Port of `zig/src/core/gguf.zig` (175 lines). The allocator is the
//! containers' own, the string hash maps are [`HashMap`]s over the borrowed
//! keys, and [`views::Entry`] is this module's `Entry` (the views trait names
//! it), so a [`Document`] satisfies [`views::Document`] directly. `File` keeps
//! its mapping and the document that borrows it together; the document is
//! private because its lifetime is the mapping's, and [`File::document`]
//! reborrows it to the file's own.

use std::collections::HashMap;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};

use crate::gguf_tensor;
use crate::gguf_value::{self, Cursor};

pub use crate::gguf_repack as affine;
pub use crate::gguf_tensor::Kind as TensorKind;
pub use crate::gguf_tensor::Tensor;
pub use crate::gguf_value::Kind as MetadataKind;
pub use crate::gguf_value::{Array, Limits, UnsupportedTensor, Value};
pub use crate::gguf_views as views;
pub use crate::gguf_views::Entry;

/// Why a GGUF container was refused.
#[derive(Debug)]
pub enum Error {
    BadGgufMagic,
    UnsupportedGgufVersion,
    TensorCountExceedsFile,
    MetadataCountExceedsFile,
    TooManyTensors,
    TooManyMetadataEntries,
    InvalidMetadataKey,
    InvalidAlignmentType,
    InvalidAlignment,
    TruncatedAlignmentPadding,
    UnalignedTensorOffset,
    TensorOutsideFile,
    DuplicateMetadataKey,
    OverlappingTensors,
    DuplicateTensorName,
    GgufFileTooLarge,
    GgufFileChanged,
    TruncatedInput,
    /// The metadata reader's refusal.
    Value(gguf_value::Error),
    /// The tensor reader's refusal.
    Tensor(gguf_tensor::Error),
    /// The file could not be opened, measured or mapped.
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGgufMagic => "BadGgufMagic",
            Error::UnsupportedGgufVersion => "UnsupportedGgufVersion",
            Error::TensorCountExceedsFile => "TensorCountExceedsFile",
            Error::MetadataCountExceedsFile => "MetadataCountExceedsFile",
            Error::TooManyTensors => "TooManyTensors",
            Error::TooManyMetadataEntries => "TooManyMetadataEntries",
            Error::InvalidMetadataKey => "InvalidMetadataKey",
            Error::InvalidAlignmentType => "InvalidAlignmentType",
            Error::InvalidAlignment => "InvalidAlignment",
            Error::TruncatedAlignmentPadding => "TruncatedAlignmentPadding",
            Error::UnalignedTensorOffset => "UnalignedTensorOffset",
            Error::TensorOutsideFile => "TensorOutsideFile",
            Error::DuplicateMetadataKey => "DuplicateMetadataKey",
            Error::OverlappingTensors => "OverlappingTensors",
            Error::DuplicateTensorName => "DuplicateTensorName",
            Error::GgufFileTooLarge => "GgufFileTooLarge",
            Error::GgufFileChanged => "GgufFileChanged",
            Error::TruncatedInput => "TruncatedInput",
            Error::Value(e) => return write!(f, "{e}"),
            Error::Tensor(e) => return write!(f, "{e}"),
            Error::Io(e) => return write!(f, "{e}"),
        })
    }
}

impl std::error::Error for Error {}

/// Zig errors compare by tag; the port compares the payloads that can differ
/// and otherwise the variant, with I/O by kind (its payload is not comparable).
impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        use Error::*;
        match (self, other) {
            (Value(a), Value(b)) => a == b,
            (Tensor(a), Tensor(b)) => a == b,
            (Io(a), Io(b)) => a.kind() == b.kind(),
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }
}

impl From<gguf_value::Error> for Error {
    fn from(e: gguf_value::Error) -> Self {
        Error::Value(e)
    }
}

impl From<gguf_tensor::Error> for Error {
    fn from(e: gguf_tensor::Error) -> Self {
        Error::Tensor(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// The serialized index's shape, filled as the prefix and entries are read.
///
/// Upstream: `gguf.zig:16  const Header`.
#[derive(Clone, Copy, Debug)]
struct Header {
    tensors: usize,
    metadata: usize,
    data: usize,
    alignment: usize,
}

/// Read the magic, version and counts.
///
/// Upstream: `gguf.zig:17  fn prefix`.
fn prefix(c: &mut Cursor<'_>) -> Result<Header, Error> {
    if c.take(4)? != b"GGUF" {
        return Err(Error::BadGgufMagic);
    }
    if c.int::<u32>()? != 3 {
        return Err(Error::UnsupportedGgufVersion);
    }
    let nt = c.int::<u64>()?;
    let nk = c.int::<u64>()?;
    let left = (c.bytes.len() - c.pos) as u64;
    if nt > left / 33 {
        return Err(Error::TensorCountExceedsFile);
    }
    if nk > left / 13 {
        return Err(Error::MetadataCountExceedsFile);
    }
    if nt > c.limits.tensors as u64 {
        return Err(Error::TooManyTensors);
    }
    if nk > c.limits.metadata_entries as u64 {
        return Err(Error::TooManyMetadataEntries);
    }
    Ok(Header {
        tensors: usize::try_from(nt).map_err(|_| Error::TensorCountExceedsFile)?,
        metadata: usize::try_from(nk).map_err(|_| Error::MetadataCountExceedsFile)?,
        data: 0,
        alignment: 32,
    })
}

/// Read one metadata entry: key, kind and value.
///
/// Upstream: `gguf.zig:28  fn entry`.
fn entry<'a>(c: &mut Cursor<'a>) -> Result<Entry<'a>, Error> {
    let key = c.string()?;
    if key.is_empty() || key.contains(&0) {
        return Err(Error::InvalidMetadataKey);
    }
    let kind = c.kind()?;
    Ok(Entry {
        key,
        value: c.value(kind, 0)?,
    })
}

/// Apply `general.alignment` when the entry is it.
///
/// Upstream: `gguf.zig:34  fn alignEntry`.
fn align_entry(e: Entry<'_>, h: &mut Header) -> Result<(), Error> {
    if e.key != b"general.alignment" {
        return Ok(());
    }
    let a = match e.value {
        Value::Uint32(a) => a,
        _ => return Err(Error::InvalidAlignmentType),
    };
    if a == 0 || !a.is_power_of_two() {
        return Err(Error::InvalidAlignment);
    }
    h.alignment = a as usize;
    Ok(())
}

/// Where the tensor data begins, past the alignment padding.
///
/// Upstream: `gguf.zig:41  fn dataStart`.
fn data_start(c: &mut Cursor<'_>, h: &mut Header) -> Result<(), Error> {
    let add = (h.alignment - c.pos % h.alignment) % h.alignment;
    if add > c.bytes.len() - c.pos {
        return Err(Error::TruncatedAlignmentPadding);
    }
    h.data = c.pos + add;
    Ok(())
}

/// Check one tensor's byte range lies inside the file, aligned.
///
/// Upstream: `gguf.zig:46  fn range`.
fn range(t: Tensor<'_>, h: Header, len: usize) -> Result<(), Error> {
    if t.offset % h.alignment != 0 {
        return Err(Error::UnalignedTensorOffset);
    }
    let available = len - h.data;
    if t.offset > available || t.len > available - t.offset {
        return Err(Error::TensorOutsideFile);
    }
    Ok(())
}

/// A cursor over the whole input with the caller's limits.
///
/// Upstream: `gguf.zig:51  fn cursor`.
fn cursor(bytes: &[u8], limits: Limits) -> Cursor<'_> {
    Cursor {
        bytes,
        pos: 0,
        ceiling: bytes.len(),
        limits,
        unsupported: None,
    }
}

/// Bound metadata reads to the metadata allowance.
///
/// Upstream: `gguf.zig:54  fn metadataCeiling`.
fn metadata_ceiling(c: &mut Cursor<'_>) {
    c.ceiling = c.pos + c.limits.metadata_bytes.min(c.bytes.len() - c.pos);
}

/// Read one tensor record, then copy the cursor's unsupported slot back into
/// the caller's: upstream points the cursor straight at the caller's slot.
fn read_tensor<'a>(
    c: &mut Cursor<'a>,
    unsupported: &mut Option<&mut UnsupportedTensor<'a>>,
) -> Result<Tensor<'a>, Error> {
    let read = Tensor::read(c);
    if let Some(slot) = unsupported.as_deref_mut() {
        if let Some(u) = c.unsupported {
            *slot = u;
        }
    }
    Ok(read?)
}

/// The entire serialized index and every tensor range are checked before an
/// index or array is allocated.
///
/// Upstream: `gguf.zig:57  fn validate`.
fn validate<'a>(
    bytes: &'a [u8],
    limits: Limits,
    mut unsupported: Option<&mut UnsupportedTensor<'a>>,
) -> Result<Header, Error> {
    let mut c = cursor(bytes, limits);
    c.unsupported = unsupported.as_deref().copied();
    let mut h = prefix(&mut c)?;
    metadata_ceiling(&mut c);
    for _ in 0..h.metadata {
        let e = entry(&mut c)?;
        align_entry(e, &mut h)?;
    }
    c.ceiling = bytes.len();
    let tensor_start = c.pos;
    for _ in 0..h.tensors {
        let _ = read_tensor(&mut c, &mut unsupported)?;
    }
    data_start(&mut c, &mut h)?;
    c.pos = tensor_start;
    for _ in 0..h.tensors {
        let t = read_tensor(&mut c, &mut unsupported)?;
        range(t, h, bytes.len())?;
    }
    Ok(h)
}

/// A parsed container: metadata entries, tensors and their name indexes.
///
/// Tensors are ordered by physical offset after checking overlap,
/// independently of their serialized order.
///
/// Upstream: `gguf.zig:72  pub const Document`.
pub struct Document<'a> {
    /// The whole input the entries and tensors borrow.
    pub bytes: &'a [u8],
    /// Every metadata entry, in file order.
    pub metadata: Vec<Entry<'a>>,
    /// Every tensor, sorted by physical offset.
    pub tensors: Vec<Tensor<'a>>,
    /// Tensor name to index in `tensors`.
    names: HashMap<&'a [u8], usize>,
    /// Metadata key to index in `metadata`.
    keys: HashMap<&'a [u8], usize>,
    /// Where the tensor data begins in `bytes`.
    pub data_offset: usize,
    /// The index's alignment (32 unless `general.alignment` says otherwise).
    pub alignment: usize,
}

impl<'a> Document<'a> {
    /// Parse a container.
    ///
    /// Upstream: `gguf.zig:83  pub fn parse`.
    ///
    /// # Errors
    /// Every refusal of [`Document::parse_diagnosed`].
    pub fn parse(bytes: &'a [u8], limits: Limits) -> Result<Document<'a>, Error> {
        Document::parse_diagnosed(bytes, limits, None)
    }

    /// Parse a container, optionally recording an unsupported tensor kind's
    /// name and id. The details borrow the input and survive a refused parse
    /// without allocation.
    ///
    /// Upstream: `gguf.zig:87  pub fn parseDiagnosed`.
    ///
    /// # Errors
    /// [`Error::BadGgufMagic`], [`Error::UnsupportedGgufVersion`], the count
    /// refusals (`TensorCountExceedsFile`, `MetadataCountExceedsFile`,
    /// `TooManyTensors`, `TooManyMetadataEntries`), the metadata reader's
    /// refusals ([`Error::Value`]), [`Error::InvalidMetadataKey`],
    /// [`Error::InvalidAlignmentType`], [`Error::InvalidAlignment`],
    /// [`Error::TruncatedAlignmentPadding`], the tensor reader's refusals
    /// ([`Error::Tensor`]), [`Error::UnalignedTensorOffset`],
    /// [`Error::TensorOutsideFile`], [`Error::DuplicateMetadataKey`],
    /// [`Error::OverlappingTensors`] and [`Error::DuplicateTensorName`].
    pub fn parse_diagnosed(
        bytes: &'a [u8],
        limits: Limits,
        mut unsupported: Option<&mut UnsupportedTensor<'a>>,
    ) -> Result<Document<'a>, Error> {
        if let Some(slot) = unsupported.as_deref_mut() {
            *slot = UnsupportedTensor::default();
        }
        let h = validate(bytes, limits, unsupported.as_deref_mut())?;
        let mut metadata = Vec::with_capacity(h.metadata);
        let mut tensors = Vec::with_capacity(h.tensors);
        let mut keys = HashMap::new();
        let mut names = HashMap::new();
        let mut c = cursor(bytes, limits);
        c.unsupported = unsupported.as_deref().copied();
        let _ = prefix(&mut c)?;
        for i in 0..h.metadata {
            let m = entry(&mut c)?;
            metadata.push(m);
            if keys.insert(m.key, i).is_some() {
                return Err(Error::DuplicateMetadataKey);
            }
        }
        for _ in 0..h.tensors {
            let mut t = Tensor::read(&mut c)?;
            range(t, h, bytes.len())?;
            t.bytes = &bytes[h.data + t.offset..][..t.len];
            tensors.push(t);
        }
        tensors.sort_by_key(|t| t.offset);
        let mut end = 0usize;
        for (i, t) in tensors.iter().enumerate() {
            if t.offset < end {
                return Err(Error::OverlappingTensors);
            }
            end = t.offset + t.len;
            if names.insert(t.name, i).is_some() {
                return Err(Error::DuplicateTensorName);
            }
        }
        Ok(Document {
            bytes,
            metadata,
            tensors,
            names,
            keys,
            data_offset: h.data,
            alignment: h.alignment,
        })
    }

    /// The value under `key`, if the document has it.
    ///
    /// Upstream: `gguf.zig:134  pub fn get`.
    pub fn get(&self, key: &[u8]) -> Option<Value<'a>> {
        let i = *self.keys.get(key)?;
        Some(self.metadata[i].value)
    }

    /// The tensor named `name`, if the document has it.
    ///
    /// Upstream: `gguf.zig:137  pub fn getTensor`.
    pub fn get_tensor(&self, name: &[u8]) -> Option<Tensor<'a>> {
        let i = *self.names.get(name)?;
        Some(self.tensors[i])
    }

    /// The family-agnostic shape settings.
    ///
    /// Upstream: `gguf.zig:140  pub fn config`.
    ///
    /// # Errors
    /// The views' own refusals.
    pub fn config(&self) -> Result<views::Config<'a>, views::Error> {
        views::config(self)
    }

    /// The tokenizer settings.
    ///
    /// Upstream: `gguf.zig:143  pub fn tokenizer`.
    ///
    /// # Errors
    /// The views' own refusals.
    pub fn tokenizer(&self) -> Result<views::Tokenizer<'a>, views::Error> {
        views::tokenizer(self)
    }
}

impl<'a> views::Document<'a> for Document<'a> {
    fn get(&self, key: &str) -> Option<Value<'a>> {
        self.get(key.as_bytes())
    }

    fn metadata(&self) -> &[Entry<'a>] {
        &self.metadata
    }
}

/// A GGUF container mapped from disk: the file, its mapping, and the parsed
/// document borrowing the mapping.
///
/// Upstream: `gguf.zig:147  pub const File`. Upstream's `close` is this
/// type's drop. The document's lifetime is the mapping's, not the caller's,
/// so the field is private and [`File::document`] reborrows it; dropping the
/// document never reads the mapped bytes, so the field order is not a
/// hazard.
pub struct File {
    _file: std::fs::File,
    _map: Mmap,
    document: Document<'static>,
}

impl File {
    /// Map `path` and parse it as a GGUF container.
    ///
    /// Upstream: `gguf.zig:152  pub fn open`.
    ///
    /// # Errors
    /// The document's refusals, [`Error::GgufFileTooLarge`],
    /// [`Error::TruncatedInput`] for a file under 24 bytes,
    /// [`Error::GgufFileChanged`] when the file's length moves under the
    /// mapping, and [`Error::Io`].
    pub fn open(path: impl AsRef<Path>, limits: Limits) -> Result<File, Error> {
        let file = std::fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| Error::GgufFileTooLarge)?;
        if len < 24 {
            return Err(Error::TruncatedInput);
        }
        // SAFETY: a read-only mapping has no aliasing requirements; another
        // process truncating or writing the file while it is mapped is the
        // same hazard upstream's mmap carries.
        let map = unsafe { MmapOptions::new().len(len).map(&file)? };
        // SAFETY: `map` is owned by the returned File and kept beside the
        // document for as long as it lives; the extended lifetime never
        // escapes (the field is private and every accessor reborrows to
        // &self), the bytes are never mutated through this handle, and
        // moving the Mmap handle does not move the mapping.
        let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(map.as_ptr(), map.len()) };
        let document = Document::parse(bytes, limits)?;
        if file.metadata()?.len() != len as u64 {
            return Err(Error::GgufFileChanged);
        }
        Ok(File {
            _file: file,
            _map: map,
            document,
        })
    }

    /// The parsed document, borrowed from the mapping this file owns.
    pub fn document(&self) -> &Document<'_> {
        &self.document
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32(out: &mut Vec<u8>, x: u32) {
        out.extend_from_slice(&x.to_le_bytes());
    }

    fn u64(out: &mut Vec<u8>, x: u64) {
        out.extend_from_slice(&x.to_le_bytes());
    }

    fn string(out: &mut Vec<u8>, x: &[u8]) {
        u64(out, x.len() as u64);
        out.extend_from_slice(x);
    }

    fn header(nt: u64, nk: u64) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        u32(&mut out, 3);
        u64(&mut out, nt);
        u64(&mut out, nk);
        out
    }

    fn kv_u8(out: &mut Vec<u8>, key: &[u8], x: u8) {
        string(out, key);
        u32(out, MetadataKind::Uint8 as u32);
        out.push(x);
    }

    fn tensor_f32(out: &mut Vec<u8>, name: &[u8], dims: &[u64], offset: u64) {
        string(out, name);
        u32(out, dims.len() as u32);
        for d in dims {
            u64(out, *d);
        }
        u32(out, TensorKind::F32 as u32);
        u64(out, offset);
    }

    fn pad(out: &mut Vec<u8>) {
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }

    fn refused(b: &[u8], err: Error) {
        match Document::parse(b, Limits::default()) {
            Ok(_) => panic!("expected {err}"),
            Err(actual) => assert_eq!(actual, err),
        }
    }

    /// A container's metadata and tensors come back by name, its tensors
    /// sorted by offset, and its data offset past the alignment padding.
    #[test]
    fn a_container_parses_and_serves_metadata_and_tensors() {
        let mut b = header(1, 3);
        kv_u8(&mut b, b"x", 7);
        string(&mut b, b"general.alignment");
        u32(&mut b, MetadataKind::Uint32 as u32);
        u32(&mut b, 64);
        kv_u8(&mut b, b"y", 9);
        tensor_f32(&mut b, b"w", &[4], 0);
        while b.len() % 64 != 0 {
            b.push(0);
        }
        let data = b.len();
        b.extend(0..16u8);

        let doc = Document::parse(&b, Limits::default()).unwrap();
        assert_eq!(doc.alignment, 64);
        assert_eq!(doc.data_offset, data);
        assert_eq!(doc.get(b"x"), Some(Value::Uint8(7)));
        assert_eq!(doc.get(b"y"), Some(Value::Uint8(9)));
        assert_eq!(doc.get(b"missing"), None);
        assert_eq!(doc.metadata.len(), 3);
        assert_eq!(doc.tensors.len(), 1);
        let w = doc.get_tensor(b"w").unwrap();
        assert_eq!(w.bytes.len(), 16);
        assert_eq!(w.bytes, &b[data..]);
        assert_eq!(doc.get_tensor(b"missing"), None);
        assert_eq!(doc.config(), Err(views::Error::MissingArchitecture));
    }

    /// Duplicate keys and names, overlapping or out-of-file ranges, and a bad
    /// magic or version are refused by name.
    #[test]
    fn malformed_headers_duplicates_and_ranges_are_refused() {
        refused(&header(0, 0), Error::TruncatedAlignmentPadding);

        let mut b = header(0, 0);
        pad(&mut b);
        let doc = Document::parse(&b, Limits::default()).unwrap();
        assert!(doc.tensors.is_empty() && doc.metadata.is_empty());

        let mut b = header(0, 2);
        kv_u8(&mut b, b"k", 1);
        kv_u8(&mut b, b"k", 2);
        pad(&mut b);
        refused(&b, Error::DuplicateMetadataKey);

        let mut b = header(2, 0);
        tensor_f32(&mut b, b"w", &[1], 0);
        tensor_f32(&mut b, b"w", &[1], 32);
        pad(&mut b);
        b.extend([0u8; 36]);
        refused(&b, Error::DuplicateTensorName);

        let mut b = header(2, 0);
        tensor_f32(&mut b, b"x", &[9], 0);
        tensor_f32(&mut b, b"y", &[1], 32);
        pad(&mut b);
        b.extend([0u8; 36]);
        refused(&b, Error::OverlappingTensors);

        let mut b = header(1, 0);
        tensor_f32(&mut b, b"w", &[1], 1);
        pad(&mut b);
        b.extend([0u8; 8]);
        refused(&b, Error::UnalignedTensorOffset);

        let mut b = header(1, 0);
        tensor_f32(&mut b, b"w", &[1], 0);
        pad(&mut b);
        b.extend([0u8; 3]);
        refused(&b, Error::TensorOutsideFile);

        let mut b = header(0, 0);
        pad(&mut b);
        b[0] = b'X';
        refused(&b, Error::BadGgufMagic);
        b[0] = b'G';
        b[4..8].copy_from_slice(&2u32.to_le_bytes());
        refused(&b, Error::UnsupportedGgufVersion);
    }

    /// An unassigned tensor kind fills the caller's slot even though the
    /// parse is refused.
    #[test]
    fn parse_diagnosed_records_an_unsupported_tensor_kind() {
        let mut b = header(1, 0);
        string(&mut b, b"w");
        u32(&mut b, 1);
        u64(&mut b, 32);
        u32(&mut b, 4);
        u64(&mut b, 0);
        pad(&mut b);
        b.extend([0u8; 128]);
        let mut slot = UnsupportedTensor::default();
        let err = match Document::parse_diagnosed(&b, Limits::default(), Some(&mut slot)) {
            Ok(_) => panic!("expected a refusal"),
            Err(err) => err,
        };
        assert_eq!(
            err,
            Error::Tensor(gguf_tensor::Error::UnsupportedTensorType)
        );
        assert_eq!(slot.name, b"w");
        assert_eq!(slot.kind, 4);
    }

    /// No strict prefix of a whole container parses.
    #[test]
    fn truncated_prefixes_are_refused() {
        let mut b = header(1, 1);
        kv_u8(&mut b, b"k", 1);
        tensor_f32(&mut b, b"w", &[4], 0);
        pad(&mut b);
        b.extend([0u8; 16]);
        for n in 0..b.len() {
            assert!(
                Document::parse(&b[..n], Limits::default()).is_err(),
                "prefix {n}"
            );
        }
    }
}
