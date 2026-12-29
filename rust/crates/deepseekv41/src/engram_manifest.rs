//! `engram-manifest.json` beside the packed Engram tables: the release's
//! tensors, the shard hashes, a seeded row sample.
//!
//! Port of `zig/src/families/deepseek_v41/engram_manifest.zig` (427 lines)
//! and its test `engram_manifest_test.zig` (267 lines). The NVMe/platform
//! readers are not in this file and stay unported; every check here reads the
//! tables with positional `std::fs` reads and the existing [`crate::pack`] /
//! [`crate::engram_rows::Table`] decoders.
//!
//! Labelled adaptations:
//! - The Zig `ArenaAllocator`/`Manifest.deinit` ownership is replaced by
//!   owned `String`/`Vec` fields with automatic `Drop`.
//! - `Manifest::build`, `write`, `check`, `manifest_for` take paths and no
//!   `Io`/allocator parameter; errors keep the upstream names plus `Io` and
//!   wrapped `Pack`/`Table` refusals.
//! - `std.json` is replaced by `serde_json`, with the same type/field
//!   refusals; `dtype_name` delegates to core `DType::as_str` (same 16
//!   spellings).
//! - The last test's isolated subprocess is unnecessary: the checked
//!   `x * row_bytes` guard refuses before any wrapping arithmetic.

use std::fs::File;
use std::io;
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

use tensorfold_core::DType;

use crate::engram_pack;
use crate::engram_rows as er;
use crate::engram_tables::Plan;
use crate::pack::{Pack, Span};

/// Upstream: `engram_manifest.zig:11  pub const filename`.
pub const FILENAME: &str = "engram-manifest.json";
/// Upstream: `engram_manifest.zig:12  pub const tmp_name`.
pub const TMP_NAME: &str = ".engram-manifest.json.tmp";
const FORMAT_NAME: &str = "dsv41-engram-manifest";

/// Why a manifest operation is refused (upstream's error names plus I/O and
/// pack/table causes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EngramManifestMissing,
    EngramManifestBad,
    EngramShardCorrupt,
    EngramSourceMismatch,
    EngramSampleMismatch,
    NoEngramTableRows,
    Pack(crate::pack::Error),
    Table(crate::engram_tables::Error),
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::EngramManifestMissing => f.write_str("EngramManifestMissing"),
            Error::EngramManifestBad => f.write_str("EngramManifestBad"),
            Error::EngramShardCorrupt => f.write_str("EngramShardCorrupt"),
            Error::EngramSourceMismatch => f.write_str("EngramSourceMismatch"),
            Error::EngramSampleMismatch => f.write_str("EngramSampleMismatch"),
            Error::NoEngramTableRows => f.write_str("NoEngramTableRows"),
            Error::Pack(e) => e.fmt(f),
            Error::Table(e) => e.fmt(f),
            Error::Io => f.write_str("Io"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(_: io::Error) -> Self {
        Error::Io
    }
}

/// One source tensor of a release's Engram table: where its bytes live, as
/// the packer read them.
///
/// Upstream: `engram_manifest.zig:16  pub const Source`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub name: String,
    pub file: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub length: u64,
}

/// One packed row shard: its row span, on-disk size and SHA-256.
///
/// Upstream: `engram_manifest.zig:26  pub const Table`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub layer: u32,
    pub file: String,
    pub lo: u64,
    pub hi: u64,
    pub total: u64,
    pub size: u64,
    pub sha: [u8; 32],
}

/// Upstream: `engram_manifest.zig:38  pub const Manifest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// 1: the first layout; a newer packer writes a higher version, and this
    /// reader refuses it.
    pub version: u64,
    pub rows: u64,
    pub values: u64,
    pub seed: u64,
    /// The seeded row indices, first and last included, within every table's
    /// `0 .. rows`.
    pub samples: Vec<u64>,
    pub sources: Vec<Source>,
    pub tables: Vec<Table>,
}

impl Default for Manifest {
    fn default() -> Manifest {
        Manifest {
            version: 1,
            rows: er::ROW_BYTES,
            values: er::VALUES as u64,
            seed: 1,
            samples: Vec::new(),
            sources: Vec::new(),
            tables: Vec::new(),
        }
    }
}

impl Manifest {
    /// The packer's manifest for `plans`, in ascending layer order; the
    /// shards in `tables_dir` must already be written.
    ///
    /// Upstream: `engram_manifest.zig:53  Manifest.build`.
    ///
    /// # Errors
    /// A shard file/hash refusal, a sample refusal, or I/O.
    pub fn build(
        tables_dir: &Path,
        p: &Pack,
        plans: &[Plan],
        seed: u64,
    ) -> Result<Manifest, Error> {
        // the indices must fit every table, so draw them under the smallest
        // table's row count
        let mut span: u64 = 0;
        for t in plans {
            if span == 0 || t.rows < span {
                span = t.rows;
            }
        }
        let mut m = Manifest {
            seed,
            ..Manifest::default()
        };
        if span > 0 {
            m.samples = engram_pack::samples(span, 48, seed).map_err(map_sample_error)?;
        }
        let mut srcs = Vec::new();
        let mut tabs = Vec::new();
        for t in plans {
            for k in 0..2 {
                let i = if k == 0 { t.weight } else { t.scale };
                let name = format!(
                    "layers.{}.engram.embed.{}",
                    t.layer,
                    if k == 0 { "weight" } else { "scale" }
                );
                let file = p
                    .files
                    .get(i.file as usize)
                    .ok_or(Error::EngramSourceMismatch)?
                    .clone();
                srcs.push(Source {
                    name,
                    file,
                    dtype: dtype_name(i.dtype).to_owned(),
                    shape: i.dims().to_vec(),
                    offset: i.start,
                    length: i.nbytes,
                });
            }
            let tname = engram_pack::shard_name(t.layer);
            let spath = tables_dir.join(&tname);
            tabs.push(Table {
                layer: t.layer,
                file: tname,
                lo: 0,
                hi: t.rows,
                total: t.rows,
                size: file_length(&spath)?,
                sha: file_sha256(&spath)?,
            });
        }
        m.sources = srcs;
        m.tables = tabs;
        Ok(m)
    }

    /// The manifest's own bytes: format marker, sample, sources, tables with
    /// hashes.
    ///
    /// Upstream: `engram_manifest.zig:99  Manifest.render`.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "{{\"format\":\"{FORMAT_NAME}\",\"version\":{},\"row_bytes\":{},\"values\":{},\"seed\":{},\"samples\":[",
            self.version, self.rows, self.values, self.seed
        ));
        for (i, x) in self.samples.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&x.to_string());
        }
        out.push_str("],\"sources\":[");
        for (i, s) in self.sources.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"tensor\":\"{}\",\"file\":\"{}\",\"dtype\":\"{}\",\"shape\":[",
                s.name, s.file, s.dtype
            ));
            for (j, d) in s.shape.iter().enumerate() {
                if j != 0 {
                    out.push(',');
                }
                out.push_str(&d.to_string());
            }
            out.push_str(&format!(
                "],\"offset\":{},\"length\":{}}}",
                s.offset, s.length
            ));
        }
        out.push_str("],\"tables\":[");
        for (i, t) in self.tables.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"layer\":{},\"file\":\"{}\",\"lo\":{},\"hi\":{},\"total\":{},\"size\":{},\"sha256\":\"",
                t.layer, t.file, t.lo, t.hi, t.total, t.size
            ));
            for b in t.sha {
                out.push_str(&format!("{b:02x}"));
            }
            out.push_str("\"}");
        }
        out.push_str("]}");
        out
    }

    /// The manifest's bytes beside `dir`'s tables: format marker, sample,
    /// sources, tables with hashes.
    ///
    /// Upstream: `engram_manifest.zig:123  Manifest.write`.
    ///
    /// # Errors
    /// An I/O refusal writing [`FILENAME`] in `dir`.
    pub fn write(&self, dir: &Path) -> Result<(), Error> {
        let data = self.render();
        std::fs::write(dir.join(FILENAME), data).map_err(|_| Error::Io)
    }

    /// Parses a manifest's bytes; the caller deinit's the result.
    ///
    /// Upstream: `engram_manifest.zig:131  Manifest.parse`.
    ///
    /// # Errors
    /// [`Error::EngramManifestBad`] for any malformed or missing field.
    pub fn parse(text: &str) -> Result<Manifest, Error> {
        let value: Value = serde_json::from_str(text).map_err(|_| Error::EngramManifestBad)?;
        let obj = value.as_object().ok_or(Error::EngramManifestBad)?;
        if str_value(obj.get("format")).unwrap_or("") != FORMAT_NAME {
            return Err(Error::EngramManifestBad);
        }
        let version = num(obj.get("version")).ok_or(Error::EngramManifestBad)?;
        let rows = num(obj.get("row_bytes")).ok_or(Error::EngramManifestBad)?;
        let values = num(obj.get("values")).ok_or(Error::EngramManifestBad)?;
        let seed = num(obj.get("seed")).ok_or(Error::EngramManifestBad)?;
        let samples_v = obj.get("samples").ok_or(Error::EngramManifestBad)?;
        let samples_arr = samples_v.as_array().ok_or(Error::EngramManifestBad)?;
        let mut samples = Vec::with_capacity(samples_arr.len());
        for x in samples_arr {
            samples.push(num(Some(x)).ok_or(Error::EngramManifestBad)?);
        }
        let srcs_v = obj.get("sources").ok_or(Error::EngramManifestBad)?;
        let srcs_arr = srcs_v.as_array().ok_or(Error::EngramManifestBad)?;
        let mut sources = Vec::with_capacity(srcs_arr.len());
        for x in srcs_arr {
            sources.push(parse_source(x)?);
        }
        let tabs_v = obj.get("tables").ok_or(Error::EngramManifestBad)?;
        let tabs_arr = tabs_v.as_array().ok_or(Error::EngramManifestBad)?;
        let mut tables = Vec::with_capacity(tabs_arr.len());
        for x in tabs_arr {
            tables.push(parse_table(x)?);
        }
        Ok(Manifest {
            version,
            rows,
            values,
            seed,
            samples,
            sources,
            tables,
        })
    }
}

fn parse_source(v: &Value) -> Result<Source, Error> {
    let o = v.as_object().ok_or(Error::EngramManifestBad)?;
    let name = str_value(o.get("tensor")).ok_or(Error::EngramManifestBad)?;
    let file = str_value(o.get("file")).ok_or(Error::EngramManifestBad)?;
    let dtype = str_value(o.get("dtype")).ok_or(Error::EngramManifestBad)?;
    let shape_v = o.get("shape").ok_or(Error::EngramManifestBad)?;
    let shape_arr = shape_v.as_array().ok_or(Error::EngramManifestBad)?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for x in shape_arr {
        let n = num(Some(x)).ok_or(Error::EngramManifestBad)?;
        shape.push(usize::try_from(n).map_err(|_| Error::EngramManifestBad)?);
    }
    Ok(Source {
        name: name.to_owned(),
        file: file.to_owned(),
        dtype: dtype.to_owned(),
        shape,
        offset: num(o.get("offset")).ok_or(Error::EngramManifestBad)?,
        length: num(o.get("length")).ok_or(Error::EngramManifestBad)?,
    })
}

fn parse_table(v: &Value) -> Result<Table, Error> {
    let o = v.as_object().ok_or(Error::EngramManifestBad)?;
    let layer = num(o.get("layer")).ok_or(Error::EngramManifestBad)?;
    let layer = u32::try_from(layer).map_err(|_| Error::EngramManifestBad)?;
    let file = str_value(o.get("file")).ok_or(Error::EngramManifestBad)?;
    let hex = str_value(o.get("sha256")).ok_or(Error::EngramManifestBad)?;
    let sha = decode_hex32(hex).ok_or(Error::EngramManifestBad)?;
    Ok(Table {
        layer,
        file: file.to_owned(),
        lo: num(o.get("lo")).ok_or(Error::EngramManifestBad)?,
        hi: num(o.get("hi")).ok_or(Error::EngramManifestBad)?,
        total: num(o.get("total")).ok_or(Error::EngramManifestBad)?,
        size: num(o.get("size")).ok_or(Error::EngramManifestBad)?,
        sha,
    })
}

fn decode_hex32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let b = hex.as_bytes();
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        let hi = hex_digit(b[2 * i])?;
        let lo = hex_digit(b[2 * i + 1])?;
        *o = hi << 4 | lo;
    }
    Some(out)
}

fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn str_value(v: Option<&Value>) -> Option<&str> {
    match v? {
        Value::String(s) => Some(s),
        _ => None,
    }
}

fn num(v: Option<&Value>) -> Option<u64> {
    v?.as_u64()
}

/// The safetensors dtype spelling (`engram_manifest.zig:216  pub fn dtypeName`).
#[must_use]
pub fn dtype_name(d: DType) -> &'static str {
    d.as_str()
}

/// Upstream: `engram_manifest.zig:238  pub const Checked`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checked {
    pub samples: u64,
    pub bytes: u64,
}

/// The boot's check: the release tensors still match, the shards hold, and
/// the sampled rows read byte-identical.
///
/// Upstream: `engram_manifest.zig:250  pub fn check`.
///
/// # Errors
/// [`Error::EngramManifestMissing`] for no manifest,
/// [`Error::EngramManifestBad`] for an unreadable/malformed one, or a
/// source/shard/sample refusal.
pub fn check(release_dir: &Path, tables_dir: &Path, full: bool) -> Result<Checked, Error> {
    let mpath = tables_dir.join(FILENAME);
    let text = match std::fs::read_to_string(&mpath) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(Error::EngramManifestMissing);
        }
        Err(_) => return Err(Error::EngramManifestBad),
    };
    check_text(release_dir, tables_dir, &text, full)
}

/// Upstream: `engram_manifest.zig:264  pub const ManifestResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ManifestResult {
    pub tables: u64,
    pub samples: u64,
}

/// The manifest for tables that already exist: shard headers, release
/// tensors, a seeded sample; the rows proved first.
///
/// Upstream: `engram_manifest.zig:267  pub fn manifestFor`.
///
/// # Errors
/// Missing directory/tables, a corrupted shard, a source/sample mismatch,
/// pack refusal or I/O.
pub fn manifest_for(
    release_dir: &Path,
    tables_dir: &Path,
    seed: u64,
) -> Result<ManifestResult, Error> {
    let rd = std::fs::read_dir(tables_dir).map_err(|_| Error::EngramManifestMissing)?;
    let mut names: Vec<String> = Vec::new();
    for entry in rd {
        let entry = entry.map_err(|_| Error::EngramManifestMissing)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("engram-l") && name.ends_with(".bin") {
            names.push(name);
        }
    }
    if names.is_empty() {
        return Err(Error::EngramManifestBad);
    }
    names.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    let pack = Pack::open(release_dir).map_err(Error::Pack)?;
    let mut m = Manifest {
        seed,
        ..Manifest::default()
    };
    let mut srcs = Vec::new();
    let mut tabs = Vec::new();
    let mut span: u64 = 0;
    for n in &names {
        let tpath = tables_dir.join(n);
        let f = File::open(&tpath).map_err(|_| Error::EngramShardCorrupt)?;
        let size = f.metadata().map_err(|_| Error::Io)?.len();
        let mut hb = [0u8; 48];
        read_header(&f, &mut hb)?;
        let h = er::Header::parse(&hb, size).map_err(|_| Error::EngramShardCorrupt)?;
        let layer = u32::try_from(h.layer).map_err(|_| Error::EngramShardCorrupt)?;
        let p = Plan::from_pack(&pack, layer, h.total).map_err(|_| Error::EngramSourceMismatch)?;
        span = if span == 0 || h.total < span {
            h.total
        } else {
            span
        };
        for k in 0..2 {
            let i = if k == 0 { p.weight } else { p.scale };
            let name = format!(
                "layers.{}.engram.embed.{}",
                h.layer,
                if k == 0 { "weight" } else { "scale" }
            );
            let file = pack
                .files
                .get(i.file as usize)
                .ok_or(Error::EngramSourceMismatch)?
                .clone();
            srcs.push(Source {
                name,
                file,
                dtype: dtype_name(i.dtype).to_owned(),
                shape: i.dims().to_vec(),
                offset: i.start,
                length: i.nbytes,
            });
        }
        let tname = engram_pack::shard_name(layer);
        if n != &tname {
            return Err(Error::EngramShardCorrupt);
        }
        tabs.push(Table {
            layer,
            file: tname,
            lo: h.lo,
            hi: h.hi,
            total: h.total,
            size,
            sha: file_sha256(&tpath)?,
        });
    }
    m.samples = engram_pack::samples(span, 48, seed).map_err(map_sample_error)?;
    m.sources = srcs;
    m.tables = tabs;
    let text = m.render();
    let got = check_text(release_dir, tables_dir, &text, false)?;
    let res = ManifestResult {
        tables: m.tables.len() as u64,
        samples: got.samples,
    };
    let tpath = tables_dir.join(TMP_NAME);
    std::fs::write(&tpath, text)?;
    std::fs::rename(&tpath, tables_dir.join(FILENAME))?;
    Ok(res)
}

fn map_sample_error(e: engram_pack::Error) -> Error {
    match e {
        engram_pack::Error::NoEngramTableRows => Error::NoEngramTableRows,
        _ => Error::EngramManifestBad,
    }
}

/// One manifest's bytes against a release: the tensors still match, the
/// shards hold, the sampled rows byte-identical.
fn check_text(
    release_dir: &Path,
    tables_dir: &Path,
    text: &str,
    full: bool,
) -> Result<Checked, Error> {
    let m = Manifest::parse(text)?;
    if m.version != 1 {
        return Err(Error::EngramManifestBad);
    }
    if m.rows != er::ROW_BYTES || m.values != er::VALUES as u64 {
        return Err(Error::EngramManifestBad);
    }
    if m.tables.is_empty() || m.sources.len() != m.tables.len() * 2 || m.samples.is_empty() {
        return Err(Error::EngramManifestBad);
    }
    let pack = Pack::open(release_dir).map_err(Error::Pack)?;
    let mut got = Checked::default();
    for (ti, t) in m.tables.iter().enumerate() {
        let w = &m.sources[ti * 2];
        let s = &m.sources[ti * 2 + 1];
        source_matches(release_dir, &pack, w)?;
        source_matches(release_dir, &pack, s)?;
        let tpath = tables_dir.join(&t.file);
        let f = File::open(&tpath).map_err(|_| Error::EngramShardCorrupt)?;
        let size = f.metadata().map_err(|_| Error::Io)?.len();
        if size != t.size {
            return Err(Error::EngramShardCorrupt);
        }
        let mut hb = [0u8; 48];
        read_header(&f, &mut hb)?;
        let h = er::Header::parse(&hb, size).map_err(|_| Error::EngramShardCorrupt)?;
        if h.layer != u64::from(t.layer) || h.lo != t.lo || h.hi != t.hi || h.total != t.total {
            return Err(Error::EngramShardCorrupt);
        }
        let wi = pack.get(&w.name).ok_or(Error::EngramSourceMismatch)?;
        let si = pack.get(&s.name).ok_or(Error::EngramSourceMismatch)?;
        for &x in &m.samples {
            if x < h.lo || x >= h.hi {
                continue;
            }
            if x > (u64::MAX - er::HEADER_BYTES) / er::ROW_BYTES {
                return Err(Error::EngramShardCorrupt);
            }
            let mut row = [0u8; er::ROW_BYTES as usize];
            read_exact_shard(&f, &mut row, er::HEADER_BYTES + x * er::ROW_BYTES)?;
            let mut wrow = [0u8; er::VALUES];
            let mut srow = [0u8; 8];
            pack.read(
                wi,
                Span {
                    offset: x * er::VALUES as u64,
                    len: er::VALUES as u64,
                    ..Span::default()
                },
                &mut wrow,
            )
            .map_err(Error::Pack)?;
            pack.read(
                si,
                Span {
                    offset: x * 8,
                    len: 8,
                    ..Span::default()
                },
                &mut srow,
            )
            .map_err(Error::Pack)?;
            if row[..er::VALUES] != wrow[..] || row[er::VALUES..] != srow[..] {
                return Err(Error::EngramSampleMismatch);
            }
            got.samples += 1;
            got.bytes += er::ROW_BYTES;
        }
        if full {
            let whole = sha_of(&f)?;
            if whole != t.sha {
                return Err(Error::EngramShardCorrupt);
            }
            got.bytes += t.size;
        }
    }
    Ok(got)
}

/// One recorded source tensor against its release pack: file, dtype, shape,
/// offset and length still match.
fn source_matches(release_dir: &Path, p: &Pack, s: &Source) -> Result<(), Error> {
    let i = p.get(&s.name).ok_or(Error::EngramSourceMismatch)?;
    let file_ok = p.files.get(i.file as usize).map(String::as_str) == Some(s.file.as_str());
    if dtype_name(i.dtype) != s.dtype
        || i.dims() != s.shape.as_slice()
        || !file_ok
        || i.start != s.offset
        || i.nbytes != s.length
    {
        return Err(Error::EngramSourceMismatch);
    }
    let spath = release_dir.join(&s.file);
    let f = File::open(&spath).map_err(|_| Error::EngramSourceMismatch)?;
    let len = f.metadata().map_err(|_| Error::Io)?.len();
    let end = i
        .start
        .checked_add(i.nbytes)
        .ok_or(Error::EngramSourceMismatch)?;
    if len < end {
        return Err(Error::EngramSourceMismatch);
    }
    Ok(())
}

fn file_length(path: &Path) -> Result<u64, Error> {
    let f = File::open(path).map_err(|_| Error::Io)?;
    Ok(f.metadata().map_err(|_| Error::Io)?.len())
}

fn file_sha256(path: &Path) -> Result<[u8; 32], Error> {
    let f = File::open(path).map_err(|_| Error::Io)?;
    sha_of(&f)
}

fn sha_of(f: &File) -> Result<[u8; 32], Error> {
    use std::os::unix::fs::FileExt;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut pos: u64 = 0;
    loop {
        let n = f.read_at(&mut buf, pos).map_err(|_| Error::Io)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        pos += n as u64;
    }
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

fn read_header(f: &File, out: &mut [u8; 48]) -> Result<(), Error> {
    use std::os::unix::fs::FileExt;
    let mut pos = 0usize;
    while pos < out.len() {
        let n = f
            .read_at(&mut out[pos..], pos as u64)
            .map_err(|_| Error::Io)?;
        if n == 0 {
            return Err(Error::EngramShardCorrupt);
        }
        pos += n;
    }
    Ok(())
}

fn read_exact_shard(f: &File, out: &mut [u8], offset: u64) -> Result<(), Error> {
    use std::os::unix::fs::FileExt;
    let mut pos = 0usize;
    while pos < out.len() {
        let n = f
            .read_at(&mut out[pos..], offset + pos as u64)
            .map_err(|_| Error::Io)?;
        if n == 0 {
            return Err(Error::EngramShardCorrupt);
        }
        pos += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{Spec, image};
    use std::os::unix::fs::FileExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const ROWS: usize = 300;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "tf-dsv41-engram-manifest-{tag}-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A release-style shard for `layer`: a bf16 norm of `norm` elements, then
    /// the table's random codes and scales.
    fn release(dir: &Path, layer: u32, seed: u64, norm: usize) {
        let nn = format!("norm{layer}.weight");
        let wn = format!("layers.{layer}.engram.embed.weight");
        let sn = format!("layers.{layer}.engram.embed.scale");
        let specs = [
            Spec {
                name: &nn,
                dtype: "BF16",
                shape: &[norm],
                fill: 0,
            },
            Spec {
                name: &wn,
                dtype: "F8_E4M3",
                shape: &[ROWS, 256],
                fill: 0,
            },
            Spec {
                name: &sn,
                dtype: "F8_E8M0",
                shape: &[ROWS, 8],
                fill: 0,
            },
        ];
        let mut img = image(&specs).unwrap();
        let head = u64::from_le_bytes(img[..8].try_into().unwrap()) as usize;
        let at = 8 + head + 2 * norm;
        let mut prng = tensorfold_core::contract::zig_random::Random::new(seed);
        for b in &mut img[at..] {
            *b = prng.u8();
        }
        std::fs::write(dir.join(format!("model-{layer}.safetensors")), &img).unwrap();
    }

    /// The two-layer release in `src_dir`, packed to `out_dir`, with its
    /// manifest beside the tables.
    fn pack_release(src: &Path, out: &Path, seed: u64) {
        let p = Pack::open(src).unwrap();
        let layers = engram_pack::layers_of(&p);
        let mut plans = Vec::new();
        for &l in &layers {
            engram_pack::pack(&p, out, l, 77, None).unwrap();
            plans.push(engram_pack::table_of(&p, l).unwrap());
        }
        let m = Manifest::build(out, &p, &plans, seed).unwrap();
        m.write(out).unwrap();
    }

    fn flip(path: &Path, at: u64) {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let mut b = [0u8; 1];
        f.read_exact_at(&mut b, at).unwrap();
        b[0] = b[0].wrapping_add(1);
        f.write_all_at(&b, at).unwrap();
    }

    /// Mirrors `engram_manifest_test.zig:49  test "engram manifest: a good
    /// table passes, the parse holds its fields, and full verifies every byte"`.
    #[test]
    fn engram_manifest_a_good_table_passes_the_parse_holds_its_fields_and_full_verifies_every_byte()
    {
        let src = TempDir::new("good-src");
        let out = TempDir::new("good-out");
        release(src.path(), 1, 7, 3);
        release(src.path(), 14, 8, 3);
        pack_release(src.path(), out.path(), 11);
        let ck = check(src.path(), out.path(), false).unwrap();
        assert!(ck.samples > 0);
        // the manifest's bytes parse back: geometry, sample, both tables with
        // their hashes
        let text = std::fs::read_to_string(out.path().join(FILENAME)).unwrap();
        let m = Manifest::parse(&text).unwrap();
        assert_eq!(m.version, 1);
        assert_eq!(m.rows, er::ROW_BYTES);
        assert_eq!(m.tables.len(), 2);
        assert_eq!(m.sources.len(), 4);
        assert_eq!(m.tables[1].layer, 14);
        assert_eq!(m.tables[1].hi, ROWS as u64);
        assert!(m.samples.len() >= 49);
        let full = check(src.path(), out.path(), true).unwrap();
        assert_eq!(ck.samples, full.samples);
        assert!(full.bytes > ck.bytes);
    }

    /// Mirrors `engram_manifest_test.zig:84  test "engram manifest: a flipped
    /// byte in a sampled row refuses the boot"`.
    #[test]
    fn engram_manifest_a_flipped_byte_in_a_sampled_row_refuses_the_boot() {
        let src = TempDir::new("flip-src");
        let out = TempDir::new("flip-out");
        release(src.path(), 1, 7, 3);
        release(src.path(), 14, 8, 3);
        pack_release(src.path(), out.path(), 11);
        let mtext = std::fs::read_to_string(out.path().join(FILENAME)).unwrap();
        let m = Manifest::parse(&mtext).unwrap();
        let x = m.samples[1];
        assert!(x != 0 && x != ROWS as u64 - 1);
        let at = er::HEADER_BYTES + x * er::ROW_BYTES + 10;
        flip(&out.path().join("engram-l14-r0of1.bin"), at);
        assert_eq!(
            check(src.path(), out.path(), false),
            Err(Error::EngramSampleMismatch)
        );
    }

    /// Mirrors `engram_manifest_test.zig:117  test "engram manifest: shards
    /// that moved in the release refuse the boot"`.
    #[test]
    fn engram_manifest_shards_that_moved_in_the_release_refuse_the_boot() {
        let src = TempDir::new("move-src");
        let out = TempDir::new("move-out");
        release(src.path(), 1, 7, 3);
        release(src.path(), 14, 8, 3);
        pack_release(src.path(), out.path(), 11);
        // the same tensors in wider shards: the weight's offset moved, and its
        // bytes are other bytes
        let other = TempDir::new("move-other");
        release(other.path(), 1, 7, 9);
        release(other.path(), 14, 8, 9);
        assert_eq!(
            check(other.path(), out.path(), false),
            Err(Error::EngramSourceMismatch)
        );
    }

    /// Mirrors `engram_manifest_test.zig:141  test "engram manifest: the
    /// manifest path rebuilds for existing tables and the boot passes"`.
    #[test]
    fn engram_manifest_the_manifest_path_rebuilds_for_existing_tables_and_the_boot_passes() {
        let src = TempDir::new("rebuild-src");
        let out = TempDir::new("rebuild-out");
        release(src.path(), 1, 7, 3);
        release(src.path(), 14, 8, 3);
        pack_release(src.path(), out.path(), 11);
        std::fs::remove_file(out.path().join(FILENAME)).unwrap();
        let mr = manifest_for(src.path(), out.path(), 11).unwrap();
        assert_eq!(mr.tables, 2);
        let ck = check(src.path(), out.path(), false).unwrap();
        assert!(ck.samples > 0);
        let text = std::fs::read_to_string(out.path().join(FILENAME)).unwrap();
        let m = Manifest::parse(&text).unwrap();
        assert_eq!(m.tables.len(), 2);
        assert_eq!(m.tables[1].layer, 14);
        assert!(m.samples.len() >= 49);
    }

    /// Mirrors `engram_manifest_test.zig:173  test "engram manifest: a flipped
    /// table byte makes the manifest path refuse and write nothing"`.
    #[test]
    fn engram_manifest_a_flipped_table_byte_makes_the_manifest_path_refuse_and_write_nothing() {
        let src = TempDir::new("bad-src");
        let out = TempDir::new("bad-out");
        release(src.path(), 1, 7, 3);
        release(src.path(), 14, 8, 3);
        pack_release(src.path(), out.path(), 11);
        std::fs::remove_file(out.path().join(FILENAME)).unwrap();
        // turn a byte in the last row, a sampled one by construction, then ask
        // for the manifest back
        let x = ROWS as u64 - 1;
        let at = er::HEADER_BYTES + x * er::ROW_BYTES + 10;
        flip(&out.path().join("engram-l14-r0of1.bin"), at);
        assert_eq!(
            manifest_for(src.path(), out.path(), 11),
            Err(Error::EngramSampleMismatch)
        );
        // the refusal wrote nothing: still no manifest, and no temp file left
        // behind
        let manifest_path = out.path().join(FILENAME);
        assert_eq!(
            std::fs::metadata(&manifest_path).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        let tmp_path = out.path().join(TMP_NAME);
        assert_eq!(
            std::fs::metadata(&tmp_path).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    /// Mirrors `engram_manifest_test.zig:207  test "engram manifest: no
    /// manifest beside the tables refuses the boot"`.
    #[test]
    fn engram_manifest_no_manifest_beside_the_tables_refuses_the_boot() {
        let src = TempDir::new("none-src");
        let out = TempDir::new("none-out");
        release(src.path(), 1, 7, 3);
        release(src.path(), 14, 8, 3);
        pack_release(src.path(), out.path(), 11);
        std::fs::remove_file(out.path().join(FILENAME)).unwrap();
        assert_eq!(
            check(src.path(), out.path(), false),
            Err(Error::EngramManifestMissing)
        );
    }

    /// One packed table moved to rows [2^62, 2^62 + 300): shard header,
    /// manifest span and sample all shifted the same.
    fn check_shifted() -> Result<(), Error> {
        let src = TempDir::new("shift-src");
        let out = TempDir::new("shift-out");
        release(src.path(), 1, 7, 3);
        pack_release(src.path(), out.path(), 11);
        check(src.path(), out.path(), false)?;
        let shift: u64 = 1 << 62;
        let shard = out.path().join("engram-l1-r0of1.bin");
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shard)
            .unwrap();
        let mut hb = [0u8; 48];
        f.read_exact_at(&mut hb, 0).unwrap();
        for w in [2usize, 3, 4] {
            let v = u64::from_le_bytes(hb[8 * w..][..8].try_into().unwrap()) + shift;
            hb[8 * w..][..8].copy_from_slice(&v.to_le_bytes());
        }
        f.write_all_at(&hb, 0).unwrap();
        drop(f);
        let mpath = out.path().join(FILENAME);
        let text = std::fs::read_to_string(&mpath).unwrap();
        let mut m = Manifest::parse(&text).unwrap();
        for s in &mut m.samples {
            *s += shift;
        }
        for t in &mut m.tables {
            t.lo += shift;
            t.hi += shift;
            t.total += shift;
        }
        std::fs::write(&mpath, m.render()).unwrap();
        assert_eq!(
            check(src.path(), out.path(), false),
            Err(Error::EngramShardCorrupt)
        );
        Ok(())
    }

    /// Mirrors `engram_manifest_test.zig:265  test "engram manifest: a table
    /// whose rows start at 2^62 is refused, not read at offsets that wrap
    /// past 2^64"`. Adaptation: the isolated subprocess is unnecessary in
    /// safe Rust; the helper runs inline and the guard refuses first.
    #[test]
    fn engram_manifest_a_table_whose_rows_start_at_2_pow_62_is_refused_not_read_at_offsets_that_wrap_past_u64()
     {
        check_shifted().unwrap();
    }

    /// Port-added: `render` is byte-exact (field order, lowercase hex) and
    /// `parse` round-trips it; malformed fields are refused.
    #[test]
    fn port_added_render_parse_roundtrip_and_refusals() {
        let m = Manifest {
            version: 1,
            rows: er::ROW_BYTES,
            values: er::VALUES as u64,
            seed: 7,
            samples: vec![0, 2],
            sources: vec![Source {
                name: "layers.1.engram.embed.weight".to_owned(),
                file: "model-1.safetensors".to_owned(),
                dtype: "F8_E4M3".to_owned(),
                shape: vec![2, 256],
                offset: 8,
                length: 512,
            }],
            tables: vec![Table {
                layer: 1,
                file: "engram-l1-r0of1.bin".to_owned(),
                lo: 0,
                hi: 2,
                total: 2,
                size: 4640,
                sha: [0xab; 32],
            }],
        };
        let text = m.render();
        assert_eq!(
            text,
            concat!(
                "{\"format\":\"dsv41-engram-manifest\",\"version\":1,\"row_bytes\":264,",
                "\"values\":256,\"seed\":7,\"samples\":[0,2],\"sources\":[{\"tensor\":",
                "\"layers.1.engram.embed.weight\",\"file\":\"model-1.safetensors\",",
                "\"dtype\":\"F8_E4M3\",\"shape\":[2,256],\"offset\":8,\"length\":512}],",
                "\"tables\":[{\"layer\":1,\"file\":\"engram-l1-r0of1.bin\",\"lo\":0,\"hi\":2,",
                "\"total\":2,\"size\":4640,\"sha256\":\"",
                "abababababababababababababababababababababababababababababababab",
                "\"}]}"
            )
        );
        assert_eq!(Manifest::parse(&text).unwrap(), m);
        assert_eq!(Manifest::parse("not json"), Err(Error::EngramManifestBad));
        assert_eq!(Manifest::parse("[]"), Err(Error::EngramManifestBad));
        let bad_format = text.replace("dsv41-engram-manifest", "other");
        assert_eq!(Manifest::parse(&bad_format), Err(Error::EngramManifestBad));
        let bad_sha = text.replace("abababab", "abababag");
        assert_eq!(Manifest::parse(&bad_sha), Err(Error::EngramManifestBad));
        let short_sha = text.replace(
            "abababababababababababababababababababababababababababababababab",
            "ab",
        );
        assert_eq!(Manifest::parse(&short_sha), Err(Error::EngramManifestBad));
        let bad_version = text.replace("\"version\":1", "\"version\":\"1\"");
        assert_eq!(Manifest::parse(&bad_version), Err(Error::EngramManifestBad));
        let bad_shape = text.replace("[2,256]", "[2,\"256\"]");
        assert_eq!(Manifest::parse(&bad_shape), Err(Error::EngramManifestBad));
        let bad_layer = text.replace("\"layer\":1", "\"layer\":4294967296");
        assert_eq!(Manifest::parse(&bad_layer), Err(Error::EngramManifestBad));
        // dtype_name covers all of core's safetensors spellings
        for d in [
            DType::Bool,
            DType::U8,
            DType::I8,
            DType::U16,
            DType::I16,
            DType::F16,
            DType::BF16,
            DType::U32,
            DType::I32,
            DType::F32,
            DType::U64,
            DType::I64,
            DType::F64,
            DType::F8E4M3,
            DType::F8E5M2,
            DType::F8E8M0,
        ] {
            assert_eq!(dtype_name(d), d.as_str());
        }
    }

    /// Port-added: `check_text` refuses a newer version, wrong geometry, a
    /// source count mismatch, an empty sample, and `manifest_for` refuses an
    /// empty/missing table directory.
    #[test]
    fn port_added_check_guards_and_manifest_for_directory_refusals() {
        let empty = TempDir::new("empty");
        assert_eq!(
            manifest_for(empty.path(), &empty.path().join("missing"), 1),
            Err(Error::EngramManifestMissing)
        );
        let tables_only = TempDir::new("tables-only");
        assert_eq!(
            manifest_for(empty.path(), tables_only.path(), 1),
            Err(Error::EngramManifestBad)
        );

        let src = TempDir::new("guard-src");
        let out = TempDir::new("guard-out");
        release(src.path(), 1, 7, 3);
        pack_release(src.path(), out.path(), 11);
        let text = std::fs::read_to_string(out.path().join(FILENAME)).unwrap();
        let m = Manifest::parse(&text).unwrap();
        let mut newer = m.clone();
        newer.version = 2;
        assert_eq!(
            check_text(src.path(), out.path(), &newer.render(), false),
            Err(Error::EngramManifestBad)
        );
        let mut rows = m.clone();
        rows.rows = 263;
        assert_eq!(
            check_text(src.path(), out.path(), &rows.render(), false),
            Err(Error::EngramManifestBad)
        );
        let mut values = m.clone();
        values.values = 255;
        assert_eq!(
            check_text(src.path(), out.path(), &values.render(), false),
            Err(Error::EngramManifestBad)
        );
        let mut sources = m.clone();
        sources.sources.pop();
        assert_eq!(
            check_text(src.path(), out.path(), &sources.render(), false),
            Err(Error::EngramManifestBad)
        );
        let mut samples = m.clone();
        samples.samples.clear();
        assert_eq!(
            check_text(src.path(), out.path(), &samples.render(), false),
            Err(Error::EngramManifestBad)
        );
        let mut tables = m.clone();
        tables.tables.clear();
        tables.sources.clear();
        assert_eq!(
            check_text(src.path(), out.path(), &tables.render(), false),
            Err(Error::EngramManifestBad)
        );
    }
}
