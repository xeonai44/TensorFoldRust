//! A DeepSeek-V4.1 pack folder by its safetensors headers alone, read with
//! positional reads and no mmap.
//!
//! Port of `zig/src/families/deepseek_v41/pack.zig` (391 lines). The zig
//! arena is replaced by owned fields; file reads use positional `read_at`.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use tensorfold_core::exl3_layout::{self, Group};
pub use tensorfold_core::exl3_layout::Span;
use tensorfold_core::safetensors;
use tensorfold_core::DType;

/// A pack's refusals plus the projection's (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSafetensors,
    NoSafetensors,
    BadIndex,
    DuplicateTensor,
    MissingTensor,
    BadSpan,
    HeaderOnlyPack,
    ShortRead,
    BadMarker,
    UnsupportedDType,
    BadTrellis,
    UnknownCodebookMarker,
    AmbiguousScales,
    BadScales,
    UnsupportedProjection,
    UnsupportedDenseProjection,
    UnsupportedPackedScales,
    UnsupportedBias,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadSafetensors => "BadSafetensors",
            Error::NoSafetensors => "NoSafetensors",
            Error::BadIndex => "BadIndex",
            Error::DuplicateTensor => "DuplicateTensor",
            Error::MissingTensor => "MissingTensor",
            Error::BadSpan => "BadSpan",
            Error::HeaderOnlyPack => "HeaderOnlyPack",
            Error::ShortRead => "ShortRead",
            Error::BadMarker => "BadMarker",
            Error::UnsupportedDType => "UnsupportedDType",
            Error::BadTrellis => "BadTrellis",
            Error::UnknownCodebookMarker => "UnknownCodebookMarker",
            Error::AmbiguousScales => "AmbiguousScales",
            Error::BadScales => "BadScales",
            Error::UnsupportedProjection => "UnsupportedProjection",
            Error::UnsupportedDenseProjection => "UnsupportedDenseProjection",
            Error::UnsupportedPackedScales => "UnsupportedPackedScales",
            Error::UnsupportedBias => "UnsupportedBias",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(_: io::Error) -> Self {
        Error::Io
    }
}

impl From<safetensors::Error> for Error {
    fn from(e: safetensors::Error) -> Self {
        match e {
            safetensors::Error::UnsupportedDType => Error::UnsupportedDType,
            _ => Error::BadSafetensors,
        }
    }
}

impl From<exl3_layout::Error> for Error {
    fn from(e: exl3_layout::Error) -> Self {
        match e {
            exl3_layout::Error::BadTrellis => Error::BadTrellis,
            exl3_layout::Error::UnknownCodebookMarker => Error::UnknownCodebookMarker,
            _ => Error::BadTrellis,
        }
    }
}

/// One stored tensor: its shard, dtype, shape and where its bytes start in
/// that file (`pack.zig:14  pub const Info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub file: u32,
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; 5],
    /// absolute byte offset of the first byte in the shard file
    pub start: u64,
    pub nbytes: u64,
}

impl Info {
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.shape[..self.rank as usize]
    }

    #[must_use]
    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.dims() == shape
    }
}

/// Upstream: `pack.zig:32  pub const Pack`.
#[derive(Clone, Debug, Default)]
pub struct Pack {
    /// the folder, else `None` for header-only packs (tests, header dumps)
    pub dir: Option<PathBuf>,
    /// shards the index lists that the folder does not hold
    pub missing: u32,
    pub files: Vec<String>,
    names: HashMap<String, Info>,
    order: Vec<String>,
    /// the index's weight map (name -> shard); when set, names another shard
    /// owns are skipped
    pub owner: HashMap<String, String>,
}

/// `pack.zig:23  pub fn dims` / `Info::dims` re-export name used by the plan.
pub type DTypeAlias = DType;

impl Pack {
    #[must_use]
    pub fn new() -> Pack {
        Pack::default()
    }

    pub fn init() -> Pack {
        Pack::default()
    }

    /// Every shard's header in `dir`: the index's weight map if present, else
    /// every `*.safetensors` file (`pack.zig:48  pub fn open`).
    ///
    /// # Errors
    /// [`Error::NoSafetensors`], [`Error::BadSafetensors`], [`Error::BadIndex`]
    /// or [`Error::BadSafetensors`] from a malformed header.
    pub fn open(dir: &Path) -> Result<Pack, Error> {
        let mut p = Pack {
            dir: Some(dir.to_path_buf()),
            ..Pack::default()
        };
        let index_path = dir.join("model.safetensors.index.json");
        let mut shards: Vec<String> = Vec::new();
        match std::fs::read_to_string(&index_path) {
            Ok(text) => {
                p.use_index(&text)?;
                for f in p.owner.values() {
                    if !shards.iter().any(|s| s == f) {
                        shards.push(f.clone());
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let rd = std::fs::read_dir(dir).map_err(|_| Error::Io)?;
                for entry in rd {
                    let entry = entry.map_err(|_| Error::Io)?;
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".safetensors") {
                        shards.push(name);
                    }
                }
            }
            Err(_) => return Err(Error::Io),
        }
        if shards.is_empty() {
            return Err(Error::NoSafetensors);
        }
        shards.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        for name in shards {
            let path = dir.join(&name);
            let file = match std::fs::File::open(&path) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    p.missing += 1;
                    continue;
                }
                Err(_) => return Err(Error::Io),
            };
            let mut head = [0u8; 8];
            read_exact_at(&file, &mut head, 0)?;
            let len = file.metadata().map_err(|_| Error::Io)?.len();
            let hlen = u64::from_le_bytes(head);
            let n = safetensors::header_size(hlen, len)?;
            let mut json = vec![0u8; n];
            read_exact_at(&file, &mut json, 8)?;
            let text = std::str::from_utf8(&json).map_err(|_| Error::BadSafetensors)?;
            p.add_header(&name, text, len - 8 - n as u64)?;
        }
        Ok(p)
    }

    /// model.safetensors.index.json's weight map, before any header is added
    /// (`pack.zig:91  pub fn useIndex`).
    ///
    /// # Errors
    /// [`Error::BadIndex`] for a missing/malformed map or a path-valued shard.
    pub fn use_index(&mut self, json: &str) -> Result<(), Error> {
        let parsed: serde_json::Value =
            serde_json::from_str(json).map_err(|_| Error::BadIndex)?;
        let obj = parsed.as_object().ok_or(Error::BadIndex)?;
        let map = obj
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or(Error::BadIndex)?;
        if !self.files.is_empty() || !self.owner.is_empty() || map.is_empty() {
            return Err(Error::BadIndex);
        }
        for v in map.values() {
            let file = v.as_str().ok_or(Error::BadIndex)?;
            if file.is_empty()
                || file.contains('/')
                || file.contains('\\')
                || file == "."
                || file == ".."
            {
                return Err(Error::BadIndex);
            }
        }
        for (k, v) in map {
            self.owner
                .insert(k.clone(), v.as_str().ok_or(Error::BadIndex)?.to_owned());
        }
        Ok(())
    }

    /// A shard's header JSON (`data_len` bytes follow; `u64::MAX` for
    /// dumps); a name already indexed is refused
    /// (`pack.zig:117  pub fn addHeader`).
    ///
    /// # Errors
    /// [`Error::DuplicateTensor`], [`Error::BadSafetensors`] or a header
    /// parse refusal.
    pub fn add_header(&mut self, file_name: &str, json: &str, data_len: u64) -> Result<(), Error> {
        let id = u32::try_from(self.files.len()).map_err(|_| Error::BadSafetensors)?;
        let header = safetensors::parse_header(json, data_len as usize)?;
        for (name, entry) in &header {
            if !self.owner.is_empty() {
                if let Some(owner) = self.owner.get(name) {
                    if owner != file_name {
                        continue;
                    }
                }
            }
            if self.names.contains_key(name) {
                return Err(Error::DuplicateTensor);
            }
            let begin = u64::try_from(entry.start).map_err(|_| Error::BadSafetensors)?;
            8u64.checked_add(json.len() as u64)
                .and_then(|x| x.checked_add(begin))
                .ok_or(Error::BadSafetensors)?;
        }
        self.files.push(file_name.to_owned());
        for (name, v) in header {
            if !self.owner.is_empty() {
                match self.owner.get(&name) {
                    Some(f) if f != file_name => continue,
                    None => continue,
                    _ => {}
                }
            }
            if self.names.contains_key(&name) {
                return Err(Error::DuplicateTensor);
            }
            let mut shape = [1usize; 5];
            let rank = v.shape.len();
            if rank > 5 {
                return Err(Error::BadSafetensors);
            }
            let mut dims = v.shape.clone();
            dims.truncate(rank);
            for (d, s) in dims.iter().zip(shape.iter_mut()) {
                *s = *d;
            }
            let start = 8u64
                .checked_add(json.len() as u64)
                .and_then(|x| x.checked_add(v.start as u64))
                .ok_or(Error::BadSafetensors)?;
            let nbytes = (v.end - v.start) as u64;
            self.names.insert(
                name.clone(),
                Info {
                    file: id,
                    dtype: v.dtype,
                    rank: rank as u8,
                    shape,
                    start,
                    nbytes,
                },
            );
            self.order.push(name);
        }
        Ok(())
    }

    /// A header dump (the 8-byte length, then the JSON; nothing after) as
    /// shard `file_name` (`pack.zig:146  pub fn addHeaderDump`).
    ///
    /// # Errors
    /// [`Error::BadSafetensors`] for a short or truncated dump.
    pub fn add_header_dump(&mut self, file_name: &str, bytes: &[u8]) -> Result<(), Error> {
        if bytes.len() < 8 {
            return Err(Error::BadSafetensors);
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        if n > (bytes.len() - 8) as u64 {
            return Err(Error::BadSafetensors);
        }
        let json = std::str::from_utf8(&bytes[8..8 + n as usize])
            .map_err(|_| Error::BadSafetensors)?;
        self.add_header(file_name, json, u64::MAX)
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Info> {
        self.names.get(name).copied()
    }

    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// A required tensor; a missing name is refused
    /// (`pack.zig:164  pub fn need`).
    ///
    /// # Errors
    /// [`Error::MissingTensor`].
    pub fn need(&self, name: &str) -> Result<Info, Error> {
        self.get(name).ok_or(Error::MissingTensor)
    }

    /// Stored names in insertion (header) order.
    pub fn names(&self) -> impl Iterator<Item = (&str, Info)> {
        self.order
            .iter()
            .filter_map(|k| self.names.get(k).map(|v| (k.as_str(), *v)))
    }

    #[must_use]
    pub fn names_len(&self) -> usize {
        self.order.len()
    }

    #[must_use]
    pub fn has_key(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// The group's marker tensor name (mul1 or mcg) if it has one; its value
    /// picks the codebook at load time (`pack.zig:182  pub fn marker`).
    ///
    /// # Errors
    /// [`Error::BadMarker`] for both markers present or a malformed marker
    /// tensor.
    pub fn marker(&self, prefix: &str) -> Result<Option<String>, Error> {
        let mut found: Option<String> = None;
        for m in ["mul1", "mcg"] {
            let name = format!("{prefix}.{m}");
            if self.names.contains_key(&name) {
                if found.is_some() {
                    return Err(Error::BadMarker);
                }
                let info = self.get(&name).ok_or(Error::MissingTensor)?;
                if !info.is(DType::I32, &[]) || info.nbytes != 4 {
                    return Err(Error::BadMarker);
                }
                found = Some(name);
            }
        }
        Ok(found)
    }

    /// Removes a stored tensor by name (test helper mirroring upstream's
    /// direct `names.swapRemove`).
    pub fn remove_tensor(&mut self, name: &str) -> Option<Info> {
        let out = self.names.remove(name);
        if out.is_some() {
            self.order.retain(|k| k != name);
        }
        out
    }

    /// Overrides a stored tensor's dtype (test helper mirroring upstream's
    /// direct `names.getPtr(...).dtype = ...`).
    pub fn set_dtype(&mut self, name: &str, dtype: DType) -> bool {
        match self.names.get_mut(name) {
            Some(info) => {
                info.dtype = dtype;
                true
            }
            None => false,
        }
    }

    /// The release's block-scale tensor of a prefix, when it has one
    /// (`pack.zig:200  pub fn scale`).
    #[must_use]
    pub fn scale(&self, prefix: &str) -> Option<Info> {
        self.get(&format!("{prefix}.scale"))
    }

    /// `span` of tensor `info`'s bytes into `out`, run by run
    /// (`pack.zig:206  pub fn read`).
    ///
    /// # Errors
    /// [`Error::BadSpan`], [`Error::HeaderOnlyPack`] or [`Error::ShortRead`].
    pub fn read(&self, info: Info, span: Span, out: &mut [u8]) -> Result<(), Error> {
        let bytes = span
            .len
            .checked_mul(span.count)
            .ok_or(Error::BadSpan)?;
        if out.len() as u64 != bytes {
            return Err(Error::BadSpan);
        }
        let last = span
            .count
            .saturating_sub(1)
            .checked_mul(span.stride)
            .ok_or(Error::BadSpan)?;
        let tail = span.offset.checked_add(last).ok_or(Error::BadSpan)?;
        let end = tail.checked_add(span.len).ok_or(Error::BadSpan)?;
        if span.count > 0 && end > info.nbytes {
            return Err(Error::BadSpan);
        }
        info.start.checked_add(end).ok_or(Error::BadSpan)?;
        if bytes == 0 {
            return Ok(());
        }
        let dir = match &self.dir {
            Some(d) => d,
            None => return Err(Error::HeaderOnlyPack),
        };
        let file_name = self.files.get(info.file as usize).ok_or(Error::BadSafetensors)?;
        let path = dir.join(file_name);
        let file = std::fs::File::open(path).map_err(|_| Error::Io)?;
        if span.count <= 1 {
            read_exact_at(&file, out, info.start + span.offset).map_err(|_| Error::ShortRead)?;
            return Ok(());
        }
        // a strided part (a column split): one read covering every run, then
        // the runs gathered
        let first = span.at(0);
        let cover = (span.at(span.count - 1) + span.len - first) as usize;
        let mut tmp = vec![0u8; cover];
        read_exact_at(&file, &mut tmp, info.start + first).map_err(|_| Error::ShortRead)?;
        let len = span.len as usize;
        let stride = span.stride as usize;
        for i in 0..span.count as usize {
            out[i * len..i * len + len].copy_from_slice(&tmp[i * stride..i * stride + len]);
        }
        Ok(())
    }

    /// The codebook of the group at `prefix`: its marker's value, else the
    /// 3-instruction default (`pack.zig:242  pub fn codebook`).
    ///
    /// # Errors
    /// [`Error::BadMarker`], [`Error::BadSpan`], [`Error::HeaderOnlyPack`],
    /// [`Error::ShortRead`] or [`Error::UnknownCodebookMarker`].
    pub fn codebook(&self, prefix: &str) -> Result<exl3_layout::Codebook, Error> {
        let marker_name = self.marker(prefix)?;
        if let Some(t) = self.get(&format!("{prefix}.trellis")) {
            let g = Group::from_shape(t.dims())?;
            if g.k2() % 2 != 0
                && (marker_name.is_none()
                    || !marker_name.as_deref().is_some_and(|m| m.ends_with(".mul1")))
            {
                return Err(Error::BadMarker);
            }
        }
        let Some(name) = marker_name else {
            return Ok(exl3_layout::Codebook::Inst3);
        };
        let info = self.get(&name).ok_or(Error::MissingTensor)?;
        if info.nbytes < 4 {
            return Err(Error::BadMarker);
        }
        let mut v = [0u8; 4];
        self.read(
            info,
            Span {
                offset: 0,
                len: 4,
                stride: 0,
                count: 1,
            },
            &mut v,
        )?;
        exl3_layout::from_marker(u32::from_le_bytes(v)).map_err(Error::from)
    }

    /// The CUDA rank group of `prefix` (`pack.zig:176  pub fn group`).
    ///
    /// # Errors
    /// Any projection or trellis refusal.
    pub fn group(&self, prefix: &str) -> Result<Group, Error> {
        crate::projection::cuda_group(self, prefix)
    }

    /// The shared checkpoint projection of `prefix`
    /// (`pack.zig:172  pub fn projection`).
    ///
    /// # Errors
    /// Any projection refusal.
    pub fn projection(&self, prefix: &str) -> Result<crate::projection::Projection, Error> {
        crate::projection::read(self, prefix)
    }
}

fn read_exact_at(file: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        let (_, rest) = buf.split_at_mut(n);
        buf = rest;
        offset += n as u64;
    }
    Ok(())
}

const _: () = {
    // keep `Path` referenced for doc links / future helpers
    let _ = std::mem::size_of::<Option<&Path>>();
};

/// One tensor of an in-memory image (`pack.zig:273  pub const Spec`).
#[derive(Clone, Copy, Debug)]
pub struct Spec<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub fill: u8,
}

fn dtype_parse(name: &str) -> Result<DType, Error> {
    DType::parse(name).ok_or(Error::UnsupportedDType)
}

fn header_json(specs: &[Spec<'_>], with_data: bool) -> Result<(String, usize), Error> {
    let mut json = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at: usize = 0;
    for s in specs {
        let mut n = dtype_parse(s.dtype)?.size();
        for &d in s.shape {
            n = n.checked_mul(d).ok_or(Error::BadSafetensors)?;
        }
        json.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
            s.name, s.dtype
        ));
        for (i, d) in s.shape.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&d.to_string());
        }
        json.push_str(&format!("],\"data_offsets\":[{at},{}]}}", at + n));
        at += n;
    }
    json.push('}');
    let _ = with_data;
    Ok((json, at))
}

/// A safetensors header alone: the tensors' names, dtypes, shapes and byte
/// ranges, without their bytes (`pack.zig:276  pub fn headerOnly`).
///
/// # Errors
/// [`Error::UnsupportedDType`] for a dtype spelling the core does not know.
pub fn header_only(specs: &[Spec<'_>]) -> Result<Vec<u8>, Error> {
    let (head, _) = header_json(specs, false)?;
    let mut out = vec![0u8; 8 + head.len()];
    out[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
    out[8..].copy_from_slice(head.as_bytes());
    Ok(out)
}

/// A safetensors image in memory: tensors in order, each filled with `fill`
/// (`pack.zig:296  pub fn image`).
///
/// # Errors
/// [`Error::UnsupportedDType`] for a dtype spelling the core does not know.
pub fn image(specs: &[Spec<'_>]) -> Result<Vec<u8>, Error> {
    let (head, at) = header_json(specs, true)?;
    let mut out = vec![0u8; 8 + head.len() + at];
    out[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
    out[8..8 + head.len()].copy_from_slice(head.as_bytes());
    let mut pos = 8 + head.len();
    for s in specs {
        let mut n = dtype_parse(s.dtype)?.size();
        for &d in s.shape {
            n *= d;
        }
        out[pos..pos + n].fill(s.fill);
        pos += n;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-pack-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `pack.zig:325  test "a folder by its headers: index order,
    /// groups checked, strided reads, codebook markers"`.
    #[test]
    fn a_folder_by_its_headers_index_order_groups_checked_strided_reads_codebook_markers() {
        let tmp = temp_dir("headers");
        let mut one = image(&[
            Spec {
                name: "x.trellis",
                dtype: "I16",
                shape: &[2, 16, 16],
                fill: 0,
            },
            Spec {
                name: "x.suh",
                dtype: "F16",
                shape: &[32],
                fill: 0,
            },
            Spec {
                name: "x.svh",
                dtype: "F16",
                shape: &[256],
                fill: 0,
            },
            Spec {
                name: "x.mcg",
                dtype: "I32",
                shape: &[],
                fill: 0,
            },
        ])
        .unwrap();
        // tile (kt, nt) holds bytes of value 16 kt + nt, so a column part's
        // runs are checkable
        let hl = u64::from_le_bytes(one[..8].try_into().unwrap()) as usize;
        {
            let data = &mut one[8 + hl..];
            for kt in 0..2 {
                for nt in 0..16 {
                    let at = (kt * 16 + nt) * 32;
                    data[at..at + 32].fill((16 * kt + nt) as u8);
                }
            }
            let moff = 2 * 16 * 32 + 64 + 512;
            data[moff..moff + 4].copy_from_slice(&exl3_layout::MARKER_MCG.to_le_bytes());
        }
        let two = image(&[Spec {
            name: "y.weight",
            dtype: "BF16",
            shape: &[3, 2],
            fill: 7,
        }])
        .unwrap();
        std::fs::write(tmp.join("b.safetensors"), &one).unwrap();
        std::fs::write(tmp.join("a.safetensors"), &two).unwrap();
        let p = Pack::open(&tmp).unwrap();
        assert_eq!("a.safetensors", p.files[0]);
        let g = p.group("x").unwrap();
        assert_eq!(256, g.n());
        let part = g.part(exl3_layout::Split::Col, 1, 2).unwrap();
        let mut out = vec![0u8; part.trellis.bytes() as usize];
        p.read(p.get("x.trellis").unwrap(), part.trellis, &mut out).unwrap();
        for kt in 0..2 {
            for j in 0..8 {
                assert_eq!(
                    (16 * kt + 8 + j) as u8,
                    out[(kt * 8 + j) * 32]
                );
            }
        }
        assert_eq!(exl3_layout::Codebook::Mcg, p.codebook("x").unwrap());
        assert_eq!(exl3_layout::Codebook::Inst3, p.codebook("y").unwrap());
        assert_eq!(Err(Error::MissingTensor), p.group("y"));
        assert_eq!(
            Err(Error::BadSpan),
            p.read(
                p.get("y.weight").unwrap(),
                Span {
                    offset: 8,
                    len: 8,
                    stride: 0,
                    count: 1,
                },
                &mut out[..8]
            )
        );
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Mirrors `pack.zig:365  test "a shard's header length is read as core
    /// reads it: past the file, past 100 MB or the u64 maximum is refused"`.
    #[test]
    fn a_shards_header_length_is_read_as_core_reads_it() {
        let good = image(&[Spec {
            name: "y.weight",
            dtype: "BF16",
            shape: &[3, 2],
            fill: 7,
        }])
        .unwrap();
        let lengths = [
            None,
            Some((good.len() - 7) as u64),
            Some(safetensors::MAX_HEADER_BYTES + 1),
            Some(u64::MAX),
            Some(u64::MAX - 7),
        ];
        for length in lengths {
            let tmp = temp_dir("hlen");
            let mut bytes = good.clone();
            if let Some(n) = length {
                bytes[..8].copy_from_slice(&n.to_le_bytes());
            }
            let path = tmp.join("a.safetensors");
            std::fs::write(&path, &bytes).unwrap();
            if length == Some(safetensors::MAX_HEADER_BYTES + 1) {
                // a sparse file long enough to hold that header
                let f = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .unwrap();
                f.set_len(safetensors::MAX_HEADER_BYTES + 16).unwrap();
            }
            if length.is_none() {
                let p = Pack::open(&tmp).unwrap();
                assert_eq!(12, p.get("y.weight").unwrap().nbytes);
            } else {
                assert_eq!(Err(Error::BadSafetensors), Pack::open(&tmp).map(|_| ()));
            }
            std::fs::remove_dir_all(&tmp).unwrap();
        }
    }

    /// Port-added: an index weight map orders shards and refuses path names,
    /// and duplicate tensor names are refused across shards.
    #[test]
    fn port_added_index_ordering_and_refusals() {
        let mut p = Pack::new();
        let json = r#"{"weight_map":{"a.weight":"b.safetensors","b.weight":"a.safetensors"}}"#;
        p.use_index(json).unwrap();
        assert_eq!(2, p.owner.len());
        assert_eq!(Err(Error::BadIndex), p.use_index(json));
        for bad in [
            r#"{"weight_map":{"a":"../x.safetensors"}}"#,
            r#"{"weight_map":{"a":"a/b.safetensors"}}"#,
            r#"{"weight_map":{"a":"."}}"#,
            r#"{"weight_map":{}}"#,
        ] {
            assert_eq!(Err(Error::BadIndex), Pack::new().use_index(bad));
        }
        let mut p = Pack::new();
        let spec = [Spec {
            name: "x.weight",
            dtype: "BF16",
            shape: &[1],
            fill: 0,
        }];
        p.add_header("a.safetensors", r#"{"x.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#, 2)
            .unwrap();
        let _ = spec;
        assert_eq!(
            Err(Error::DuplicateTensor),
            p.add_header("b.safetensors", r#"{"x.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#, 2)
        );
    }
}
