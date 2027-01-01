//! Reading one safetensors image: the header's JSON, its dtype and shape rules, and the
//! data it frames.
//!
//! Port of `zig/src/core/safetensors.zig`. Upstream parses the format itself rather than
//! calling a library, and enforces TensorFold's own rules on top of it; this port keeps
//! that approach (decision record: docs/DECISIONS.md, ADR-007) so the accepted files are
//! exactly the ones the Zig engine accepts — including the F8_E8M0 dtype and the rank-5
//! ceiling.
//!
//! Format: 8-byte little-endian header length, the JSON header, then every tensor's
//! bytes, one after another.

use crate::dtype::DType;
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Upstream: `safetensors.zig` (near `max_rank`) — a tensor's rank may not exceed this.
pub const MAX_RANK: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSafetensors,
    UnsupportedDType,
    RankTooHigh,
    BadShape,
    BadOffsets,
    BadHeaderLength,
    NotUtf8,
    Io,
    OverlappingTensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadSafetensors => "the safetensors header is not shaped as expected",
            Error::UnsupportedDType => "the safetensors header names a dtype this build refuses",
            Error::RankTooHigh => "a tensor's rank is above the engine's ceiling",
            Error::BadShape => "a tensor's shape is not the engine's kind of dimensions",
            Error::BadOffsets => "a tensor's data offsets disagree with its shape",
            Error::BadHeaderLength => "the safetensors header length is wrong",
            Error::NotUtf8 => "the safetensors header is not UTF-8",
            Error::Io => "reading the safetensors file failed",
            Error::OverlappingTensors => "two tensors' data ranges overlap",
        };
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

/// One tensor's header entry, with its data resolved to `data` offsets within the full
/// image (header included).
///
/// Upstream: `safetensors.zig:113  pub const Tensor = struct { dtype, shape, ... }`.
#[derive(Clone, Debug)]
pub struct Tensor<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl<'a> Tensor<'a> {
    /// Upstream: `safetensors.zig:128  pub fn is(...) bool` — the gate a loader asserts a
    /// tensor against: the dtype and the exact shape.
    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape == shape
    }

    /// Upstream: the `rank` field (safetensors.zig:112).
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Upstream: `dim` (safetensors.zig:118).
    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }
}

/// A parsed safetensors image: the header (kept whole, so `__metadata__` reads work)
/// and every named tensor, over borrowed image bytes.
#[derive(Debug)]
pub struct SafeTensors<'a> {
    header: Value,
    entries: Vec<(String, Entry)>,
    bytes: &'a [u8],
    data_start: usize,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// One tensor's place in a shard's data region: the name-keyed read the Metal-resident
/// checkpoint does before it uploads anything.
///
/// Upstream: `safetensors.zig` `parseHeaderPrefix`'s `Entry`.
pub use Entry as HeaderEntry;

/// The most header bytes a file may declare (safetensors.zig:9).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// The header's length checked against the file: at least its eight-byte
/// length, within the cap, and inside the file (safetensors.zig:11
/// headerSize).
///
/// # Errors
/// [`Error::BadSafetensors`] for a short file or an out-of-range header.
pub fn header_size(header_len: u64, file_size: u64) -> Result<usize, Error> {
    if file_size < 8 || header_len > MAX_HEADER_BYTES || header_len > file_size - 8 {
        return Err(Error::BadSafetensors);
    }
    usize::try_from(header_len).map_err(|_| Error::BadSafetensors)
}

/// The header's entries by name, as the readers index them
/// (safetensors.zig:65 Header).
pub type Header = std::collections::HashMap<String, Entry>;

/// The header's entries, each checked against the data region
/// (safetensors.zig:73 parseHeader).
///
/// # Errors
/// As [`parse_header_options`].
pub fn parse_header(header: &str, data_len: usize) -> Result<Header, Error> {
    Ok(
        parse_header_options(header, data_len, ParseOptions::default())?
            .into_iter()
            .collect(),
    )
}

/// Whether an unsupported dtype or rank is refused or left out
/// (safetensors.zig:82).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Unsupported {
    #[default]
    Refuse,
    Omit,
}

/// The header options: which prefixes to keep (empty: all), and the
/// unsupported layouts' choice (safetensors.zig:82 ParseOptions).
#[derive(Clone, Copy, Debug, Default)]
pub struct ParseOptions<'a> {
    pub prefixes: &'a [&'a str],
    pub unsupported: Unsupported,
}

/// The header's entries, each checked against the data region, with
/// overlapping data ranges refused (safetensors.zig:89 parseHeaderOptions).
///
/// # Errors
/// [`Error::BadSafetensors`] for a malformed header, entry or range,
/// [`Error::UnsupportedDType`] or [`Error::RankTooHigh`] when refused,
/// [`Error::OverlappingTensors`] for overlapping data.
pub fn parse_header_options(
    header: &str,
    data_len: usize,
    options: ParseOptions<'_>,
) -> Result<Vec<(String, Entry)>, Error> {
    if header.len() as u64 > MAX_HEADER_BYTES {
        return Err(Error::BadSafetensors);
    }
    let value: Value = serde_json::from_str(header).map_err(|_| Error::BadSafetensors)?;
    let object = value.as_object().ok_or(Error::BadSafetensors)?;
    let mut out: Vec<(String, Entry)> = Vec::with_capacity(object.len());
    for (name, spec) in object {
        if name == "__metadata__" {
            continue;
        }
        if !options.prefixes.is_empty() && !options.prefixes.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let o = spec.as_object().ok_or(Error::BadSafetensors)?;
        let Some(dtype_name) = o.get("dtype").and_then(Value::as_str) else {
            return Err(Error::BadSafetensors);
        };
        let Some(dtype) = DType::parse(dtype_name) else {
            if options.unsupported == Unsupported::Omit {
                continue;
            }
            return Err(Error::UnsupportedDType);
        };
        let dims = o
            .get("shape")
            .and_then(Value::as_array)
            .ok_or(Error::BadSafetensors)?;
        if dims.len() > MAX_RANK {
            if options.unsupported == Unsupported::Omit {
                continue;
            }
            return Err(Error::RankTooHigh);
        }
        let mut entry = Entry {
            dtype,
            shape: Vec::with_capacity(dims.len()),
            start: 0,
            end: 0,
        };
        let mut n: usize = dtype.size();
        for d in dims {
            let dim = d.as_u64().ok_or(Error::BadSafetensors)? as usize;
            entry.shape.push(dim);
            n = n.checked_mul(dim).ok_or(Error::BadSafetensors)?;
        }
        let offs = o
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or(Error::BadSafetensors)?;
        if offs.len() != 2 {
            return Err(Error::BadSafetensors);
        }
        entry.start = offs[0].as_u64().ok_or(Error::BadSafetensors)? as usize;
        entry.end = offs[1].as_u64().ok_or(Error::BadSafetensors)? as usize;
        if entry.end < entry.start || entry.end - entry.start != n || entry.end > data_len {
            return Err(Error::BadSafetensors);
        }
        out.push((name.clone(), entry));
    }
    let mut ranges: Vec<Entry> = out.iter().map(|(_, e)| e.clone()).collect();
    ranges.sort_by_key(|e| e.start);
    let mut end: usize = 0;
    for e in ranges {
        if e.start == e.end {
            continue;
        }
        if e.start < end {
            return Err(Error::OverlappingTensors);
        }
        end = e.end;
    }
    Ok(out)
}

/// Select one tensor namespace before interpreting shapes, so a text engine need not
/// admit a vision tower's layouts.
///
/// Upstream: `safetensors.zig  pub fn parseHeaderPrefix(arena, json, data_len, prefix)`
/// — every entry the header frames, filtered by name prefix, each validated against the
/// data region's length. The entries come in the header's own order; callers key by
/// name.
pub fn parse_header_prefix(
    header: &str,
    data_len: usize,
    prefix: Option<&str>,
) -> Result<Vec<(String, HeaderEntry)>, Error> {
    let value: Value = serde_json::from_str(header).map_err(|_| Error::BadSafetensors)?;
    let object = value.as_object().ok_or(Error::BadSafetensors)?;
    let mut out = Vec::with_capacity(object.len());
    for (name, spec) in object {
        if name == "__metadata__" {
            continue;
        }
        if let Some(p) = prefix {
            if !name.starts_with(p) {
                continue;
            }
        }
        out.push((name.clone(), parse_entry(name, spec, data_len)?));
    }
    Ok(out)
}

/// Select multiple tensor namespaces in one header parse; an empty list admits
/// every name. The parser, cap and overlap checks are the same as
/// [`parse_header_options`].
///
/// Upstream: `safetensors.zig:78  pub fn parseHeaderPrefixes`.
///
/// # Errors
/// As [`parse_header_options`].
pub fn parse_header_prefixes(
    header: &str,
    data_len: usize,
    prefixes: &[&str],
) -> Result<Vec<(String, HeaderEntry)>, Error> {
    parse_header_options(
        header,
        data_len,
        ParseOptions {
            prefixes,
            unsupported: Unsupported::Refuse,
        },
    )
}

/// One shard's header read alone: its entries, the data region's start and the
/// file's size.
///
/// Upstream: `safetensors.zig:184  pub const Metadata`.
#[derive(Debug)]
pub struct Metadata {
    pub names: Header,
    pub data: usize,
    pub file_size: usize,
}

impl Metadata {
    /// Read `path`'s length prefix and header only, checking every entry's range
    /// against the file's size; no tensor byte is read.
    ///
    /// Upstream: `safetensors.zig:190  pub fn read`.
    ///
    /// # Errors
    /// [`Error::BadSafetensors`] for a short file, an out-of-range header or a
    /// short header read; [`Error::NotUtf8`] for a non-UTF-8 header;
    /// [`Error::OverlappingTensors`] for overlapping data; [`Error::Io`] when the
    /// file cannot be opened or its length read.
    pub fn read(path: &Path) -> Result<Metadata, Error> {
        use std::io::Read;
        let mut file = fs::File::open(path).map_err(|_| Error::Io)?;
        let size = file.metadata().map_err(|_| Error::Io)?.len();
        let file_size = usize::try_from(size).map_err(|_| Error::BadSafetensors)?;
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|_| Error::BadSafetensors)?;
        let header_len = header_size(u64::from_le_bytes(prefix), size)?;
        let mut text = vec![0u8; header_len];
        file.read_exact(&mut text)
            .map_err(|_| Error::BadSafetensors)?;
        let text = std::str::from_utf8(&text).map_err(|_| Error::NotUtf8)?;
        let names = parse_header(text, file_size - 8 - header_len)?;
        // the length the ranges were checked against must still hold once the
        // header is read (safetensors.zig:203)
        if file.metadata().map_err(|_| Error::Io)?.len() != size {
            return Err(Error::BadSafetensors);
        }
        Ok(Metadata {
            names,
            data: 8 + header_len,
            file_size,
        })
    }
}

impl<'a> SafeTensors<'a> {
    /// Parse `bytes` (a whole safetensors file).
    /// The prefix-filtered parse: only the entries naming `prefix` (the
    /// no-dump pack's language_model walk, which must not stop on a
    /// vision tower's rank-five entry). Entries outside the prefix skip.
    pub fn parse_prefix(bytes: &'a [u8], prefix: &str) -> Result<SafeTensors<'a>, Error> {
        Self::parse_prefixes(bytes, &[prefix])
    }

    /// The multi-prefix parse (upstream `st.File.openPrefixes`): only entries
    /// naming one of `prefixes`; an empty list keeps every name. Entries
    /// outside the prefixes skip, as in `parse_prefix`.
    pub fn parse_prefixes(bytes: &'a [u8], prefixes: &[&str]) -> Result<SafeTensors<'a>, Error> {
        let header_len = header_size(
            u64::from_le_bytes(bytes[0..8.min(bytes.len())].try_into().unwrap_or([0; 8])),
            bytes.len() as u64,
        )
        .map_err(|_| Error::BadHeaderLength)?;
        let header_end = 8 + header_len;
        let header = std::str::from_utf8(&bytes[8..header_end]).map_err(|_| Error::NotUtf8)?;
        let value: Value = serde_json::from_str(header).map_err(|_| Error::BadSafetensors)?;
        let object = value.as_object().ok_or(Error::BadSafetensors)?;
        let mut entries = Vec::new();
        for (name, spec) in object {
            if name == "__metadata__"
                || (!prefixes.is_empty() && !prefixes.iter().any(|p| name.starts_with(p)))
            {
                continue;
            }
            if let Ok(entry) = parse_entry(name, spec, bytes.len() - header_end) {
                entries.push((name.clone(), entry));
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(SafeTensors {
            header: value,
            entries,
            bytes,
            data_start: header_end,
        })
    }

    pub fn parse(bytes: &'a [u8]) -> Result<SafeTensors<'a>, Error> {
        let header_len = header_size(
            u64::from_le_bytes(bytes[0..8.min(bytes.len())].try_into().unwrap_or([0; 8])),
            bytes.len() as u64,
        )
        .map_err(|_| Error::BadHeaderLength)?;
        let header_end = 8 + header_len;
        let header = std::str::from_utf8(&bytes[8..header_end]).map_err(|_| Error::NotUtf8)?;
        let value: Value = serde_json::from_str(header).map_err(|_| Error::BadSafetensors)?;
        let object = value.as_object().ok_or(Error::BadSafetensors)?;
        let mut entries = Vec::with_capacity(object.len());
        for (name, spec) in object {
            if name == "__metadata__" {
                continue;
            }
            entries.push((
                name.clone(),
                parse_entry(name, spec, bytes.len() - header_end)?,
            ));
        }
        // Name order, the order the namespace lists tensors in (checkpoint.zig's "shard
        // files, tensors mapped" walk is by name).
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(SafeTensors {
            header: value,
            entries,
            bytes,
            data_start: header_end,
        })
    }

    /// The `__metadata__` object, when the writer left one.
    pub fn metadata(&self) -> Option<&Value> {
        self.header.get("__metadata__").filter(|m| m.is_object())
    }

    /// Every tensor name, in name order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(n, _)| n.as_str())
    }

    /// The header's entries in name order (the Metal checkpoint's walk).
    /// Where tensor bytes start in the file (after the header).
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    pub fn entries(&self) -> &[(String, Entry)] {
        &self.entries
    }

    /// Upstream: `safetensors.zig` `get` — a tensor by name, or None when absent.
    /// The rows borrow this image for as long as the caller holds it.
    pub fn get(&self, name: &str) -> Option<Tensor<'_>> {
        let (_, e) = self.entries.iter().find(|(n, _)| n == name)?;
        Some(Tensor {
            dtype: e.dtype,
            shape: &e.shape,
            data: &self.bytes[self.data_start + e.start..self.data_start + e.end],
        })
    }
}

fn parse_entry(_name: &str, spec: &Value, data_len: usize) -> Result<Entry, Error> {
    let object = spec.as_object().ok_or(Error::BadSafetensors)?;
    let dtype = object
        .get("dtype")
        .and_then(Value::as_str)
        .and_then(DType::parse)
        .ok_or(Error::UnsupportedDType)?;
    let shape_json = object.get("shape").ok_or(Error::BadSafetensors)?;
    let dims = shape_json.as_array().ok_or(Error::BadShape)?;
    if dims.len() > MAX_RANK {
        return Err(Error::RankTooHigh);
    }
    let mut shape = Vec::with_capacity(dims.len());
    let mut count: usize = 1;
    for d in dims {
        // Whole dimensions; -1, 1.0 and "1" are refusals. Zero is a legal
        // (empty) dimension, as upstream's uint accepts it
        // (safetensors.zig:115-117).
        let dim = d.as_u64().ok_or(Error::BadShape)? as usize;
        if dim > i64::MAX as usize {
            return Err(Error::BadShape);
        }
        count = count.checked_mul(dim).ok_or(Error::BadShape)?;
        shape.push(dim);
    }
    let bytes = count.checked_mul(dtype.size()).ok_or(Error::BadShape)?;
    let offsets = object
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or(Error::BadSafetensors)?;
    if offsets.len() != 2 {
        return Err(Error::BadOffsets);
    }
    let start = offsets[0].as_u64().ok_or(Error::BadOffsets)? as usize;
    let end = offsets[1].as_u64().ok_or(Error::BadOffsets)? as usize;
    if start > end || end > data_len || end - start != bytes {
        return Err(Error::BadOffsets);
    }
    Ok(Entry {
        dtype,
        shape,
        start,
        end,
    })
}

/// A whole safetensors file from disk, for `Checkpoint::open`; returns the image bytes
/// so the caller keeps the mmap alive.
pub fn read_file(path: &Path) -> Result<Vec<u8>, Error> {
    fs::read(path).map_err(|_| Error::Io)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a safetensors image by hand, the way the Zig tests write their fixtures.
    fn image(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + header.len() + data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    /// Mirrors safetensors.zig:178-183: the MLX metadata line, a U32 and a BF16 tensor.
    #[test]
    fn parses_mlx_affine_pair() {
        let header = r#"{"__metadata__": {"format": "mlx"}, "a.weight": {"dtype": "U32", "shape": [2, 3], "data_offsets": [0, 24]},
 "a.scales": {"dtype": "BF16", "shape": [2], "data_offsets": [24, 28]}}"#;
        let bytes = image(header, &[0u8; 28]);
        let st = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(st.metadata().unwrap()["format"], "mlx");
        let w = st.get("a.weight").unwrap();
        assert!(w.is(DType::U32, &[2, 3]));
        assert_eq!(w.data.len(), 24);
        assert_eq!(st.get("a.scales").unwrap().dtype, DType::BF16);
        let names: Vec<&str> = st.names().collect();
        assert_eq!(names, ["a.scales", "a.weight"]); // name order
    }

    /// Mirrors safetensors.zig:223: rank six is refused.
    #[test]
    fn refuses_rank_six() {
        let header = r#"{"t":{"dtype":"U8","shape":[1,1,1,1,1,1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            SafeTensors::parse(&image(header, &[7])),
            Err(Error::RankTooHigh)
        ));
    }

    /// Mirrors safetensors.zig:226-262: the shape and offset refusals.
    #[test]
    fn refuses_wrong_shapes_and_offsets() {
        let cases = [
            (
                r#"{"t":{"dtype":"U8","shape":[1,1,1,1,-1],"data_offsets":[0,1]}}"#,
                Error::BadShape,
            ),
            (
                r#"{"t":{"dtype":"U8","shape":[1,1,1,1,2],"data_offsets":[0,1]}}"#,
                Error::BadOffsets,
            ),
            (
                r#"{"t":{"dtype":"U8","shape":[4611686018427387904,4],"data_offsets":[0,0]}}"#,
                Error::BadShape,
            ),
            (
                r#"{"t":{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}}"#,
                Error::BadShape,
            ),
            (
                r#"{"t":{"dtype":"U8","shape":["1"],"data_offsets":[0,1]}}"#,
                Error::BadShape,
            ),
        ];
        for (header, err) in cases {
            assert!(
                matches!(SafeTensors::parse(&image(header, &[0])), Err(e) if e == err),
                "{}",
                header
            );
        }
    }

    /// Mirrors safetensors.zig:196-198: every F8 spelling parses.
    #[test]
    fn parses_f8_spellings() {
        let header = r#"{"w":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]},
 "s":{"dtype":"F8_E8M0","shape":[1],"data_offsets":[1,2]},
 "g":{"dtype":"F8_E5M2","shape":[1],"data_offsets":[2,3]}}"#;
        let bytes = image(header, &[0, 0, 0]);
        let st = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(st.get("w").unwrap().dtype, DType::F8E4M3);
        assert_eq!(st.get("s").unwrap().dtype, DType::F8E8M0);
        assert_eq!(st.get("g").unwrap().dtype, DType::F8E5M2);
    }

    /// Mirrors safetensors.zig:206: a tensor may sit in another's shadow (any order,
    /// any interleave) as long as the offsets frame it.
    #[test]
    fn parses_vision_then_text() {
        let header = r#"{"vision.weight":{"dtype":"BF16","shape":[1,1,1,1,1],"data_offsets":[0,2]},
 "text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[2,26]}}"#;
        let bytes = image(header, &[3u8; 26]);
        let st = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(st.get("text.weight").unwrap().data.len(), 24);
    }

    /// The header length is bounded by the declared cap and the file, and a
    /// short file refuses (safetensors.zig:11).
    #[test]
    fn the_header_size_is_bounded_by_the_cap_and_the_file() {
        assert_eq!(header_size(16, 24), Ok(16));
        assert_eq!(header_size(0, 8), Ok(0));
        assert_eq!(header_size(17, 24), Err(Error::BadSafetensors));
        assert_eq!(header_size(1, 7), Err(Error::BadSafetensors));
        assert_eq!(
            header_size(MAX_HEADER_BYTES + 1, u64::MAX),
            Err(Error::BadSafetensors)
        );
        assert_eq!(
            header_size(MAX_HEADER_BYTES, MAX_HEADER_BYTES + 8),
            Ok(MAX_HEADER_BYTES as usize)
        );
    }

    /// Upstream's shard walk: a tensor above the max rank and an unknown
    /// dtype are left out when the options say so, and refused otherwise
    /// (safetensors.zig:89).
    #[test]
    fn unsupported_layouts_are_left_out_or_refused() {
        let json = r#"{"a": {"dtype": "U32", "shape": [2], "data_offsets": [0, 8]},
 "patch": {"dtype": "BF16", "shape": [1, 1, 1, 1, 1, 1], "data_offsets": [8, 10]},
 "q9": {"dtype": "Q9_UNKNOWN", "shape": [2], "data_offsets": [10, 12]}}"#;
        let omitted = parse_header_options(
            json,
            12,
            ParseOptions {
                prefixes: &[],
                unsupported: Unsupported::Omit,
            },
        )
        .unwrap();
        assert_eq!(omitted.len(), 1);
        assert_eq!(omitted[0].0, "a");
        assert!(matches!(
            parse_header_options(json, 12, ParseOptions::default()),
            Err(Error::RankTooHigh)
        ));
        // the prefix keeps one namespace
        let filtered = parse_header_options(
            json,
            12,
            ParseOptions {
                prefixes: &["q9"],
                unsupported: Unsupported::Omit,
            },
        )
        .unwrap();
        assert!(filtered.is_empty());
        // a non-string dtype is malformed, not an unnamed layout to omit
        let non_string = r#"{"x": {"dtype": 4}}"#;
        assert!(matches!(
            parse_header_options(
                non_string,
                0,
                ParseOptions {
                    prefixes: &[],
                    unsupported: Unsupported::Omit,
                }
            ),
            Err(Error::BadSafetensors)
        ));
        // two tensors over one byte refuse
        let overlap = r#"{"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
 "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}"#;
        assert!(matches!(
            parse_header_options(overlap, 8, ParseOptions::default()),
            Err(Error::OverlappingTensors)
        ));
    }

    /// The port adds this walk (upstream's Metadata walk needs its Io vtable and
    /// failing allocator): a header read alone agrees with the whole parse, and
    /// the same refusals hold.
    #[test]
    fn metadata_reads_the_header_alone_and_agrees_with_the_whole_parse() {
        let dir = std::env::temp_dir().join(format!("tf-safetensors-meta-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let header = r#"{"x":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"empty":{"dtype":"BF16","shape":[0,4],"data_offsets":[24,24]}}"#;
        let bytes = image(header, &[0u8; 24]);
        fs::write(&path, &bytes).unwrap();
        let meta = Metadata::read(&path).unwrap();
        let full = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(meta.data, full.data_start());
        assert_eq!(meta.file_size, bytes.len());
        assert_eq!(meta.names.len(), full.entries().len());
        for (name, entry) in full.entries() {
            let m = &meta.names[name];
            assert_eq!(m.dtype, entry.dtype);
            assert_eq!(m.shape, entry.shape);
            assert_eq!((m.start, m.end), (entry.start, entry.end));
        }
        // a short file, an oversized header, a short payload and overlapping data
        fs::write(&path, b"short").unwrap();
        assert!(matches!(Metadata::read(&path), Err(Error::BadSafetensors)));
        fs::write(&path, (MAX_HEADER_BYTES + 1).to_le_bytes()).unwrap();
        assert!(matches!(Metadata::read(&path), Err(Error::BadSafetensors)));
        fs::write(
            &path,
            image(
                r#"{"x":{"dtype":"U8","shape":[9],"data_offsets":[0,9]}}"#,
                &[0u8; 8],
            ),
        )
        .unwrap();
        assert!(matches!(Metadata::read(&path), Err(Error::BadSafetensors)));
        let overlap = r#"{"x":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"y":{"dtype":"U8","shape":[8],"data_offsets":[4,12]}}"#;
        fs::write(&path, image(overlap, &[0u8; 12])).unwrap();
        assert!(matches!(
            Metadata::read(&path),
            Err(Error::OverlappingTensors)
        ));
        fs::remove_dir_all(&dir).unwrap();
    }
}
