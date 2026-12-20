//! One safetensors file mapped read-only, its tensors found by name in
//! core's index of the header.
//!
//! Port of `zig/src/families/h3/checkpoint.zig` (433 lines). The libc mapping
//! is `memmap2`; upstream's comptime `Ops` is the [`Map`] trait.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::report;
use memmap2::Mmap;
use tensorfold_safetensors::{self as st, DType, Header, parse_header};

/// The checkpoint's refusals, upstream's error set by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    WrongDType,
    BadHeader,
    CannotOpen,
    CheckpointTooLarge,
    CannotMap,
    BadTensor,
    BadBlocks,
    BadShardIndex,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::WrongDType => "WrongDType",
            Error::BadHeader => "BadHeader",
            Error::CannotOpen => "CannotOpen",
            Error::CheckpointTooLarge => "CheckpointTooLarge",
            Error::CannotMap => "CannotMap",
            Error::BadTensor => "BadTensor",
            Error::BadBlocks => "BadBlocks",
            Error::BadShardIndex => "BadShardIndex",
        })
    }
}

impl std::error::Error for Error {}

/// Where a tensor sits in the data that follows the header
/// (checkpoint.zig:17).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub rows: usize,
    pub cols: usize,
    pub start: usize,
    pub end: usize,
}

/// The bf16 tensor `name` in core's index of a header: a vector counts as one
/// row (checkpoint.zig:20).
///
/// # Errors
/// [`Error::MissingTensor`], [`Error::WrongDType`] or [`Error::BadHeader`].
pub fn locate(names: &Header, name: &str) -> Result<Span, Error> {
    let e = names.get(name).ok_or(Error::MissingTensor)?;
    if e.dtype != DType::BF16 {
        return Err(Error::WrongDType);
    }
    if e.shape.is_empty() || e.shape.len() > 2 {
        return Err(Error::BadHeader);
    }
    let rows = if e.shape.len() == 2 { e.shape[0] } else { 1 };
    let cols = e.shape[e.shape.len() - 1];
    if rows == 0 || cols == 0 {
        return Err(Error::BadHeader);
    }
    Ok(Span {
        rows,
        cols,
        start: e.start,
        end: e.end,
    })
}

/// The mapping operations a checkpoint uses; the walks substitute counters
/// (upstream's comptime `Ops`).
pub trait Map {
    /// The mapped bytes, released when the value drops.
    type Bytes: AsRef<[u8]>;

    /// Opens `path` read-only (checkpoint.zig:46).
    fn open(path: &Path) -> Result<Self, Error>
    where
        Self: Sized;

    /// The file's length in bytes (checkpoint.zig:49).
    fn len(&self) -> Result<u64, Error>;

    /// Whether the file is empty.
    fn is_empty(&self) -> bool {
        matches!(self.len(), Ok(0))
    }

    /// Maps the whole file read-only (checkpoint.zig:52).
    fn map(&self) -> Result<Self::Bytes, Error>;

    /// Drops the pages from the mapping and the page cache, Linux only
    /// (checkpoint.zig:76).
    fn evict(&self, bytes: &Self::Bytes);
}

/// The real mapping: an opened file and its `memmap2` view.
#[derive(Debug)]
pub struct FileMap {
    file: std::fs::File,
}

impl Map for FileMap {
    type Bytes = Mmap;

    fn open(path: &Path) -> Result<Self, Error> {
        Ok(FileMap {
            file: std::fs::File::open(path).map_err(|_| Error::CannotOpen)?,
        })
    }

    fn len(&self) -> Result<u64, Error> {
        self.file
            .metadata()
            .map(|m| m.len())
            .map_err(|_| Error::CannotOpen)
    }

    fn map(&self) -> Result<Mmap, Error> {
        // SAFETY: a read-only mapping of a file this value owns for the
        // mapping's life; concurrent truncation is the caller's contract,
        // as upstream's mmap.
        unsafe { Mmap::map(&self.file) }.map_err(|_| Error::CannotMap)
    }

    fn evict(&self, bytes: &Mmap) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: the mapping is live and its address and length are the
            // kernel's own, and the fd is open; the advice only drops pages.
            unsafe {
                libc::madvise(bytes.as_ptr().cast_mut().cast(), bytes.len(), libc::MADV_DONTNEED);
                libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = bytes;
    }
}

/// One mapped safetensors file (checkpoint.zig:30 Checkpoint; the arena is
/// Rust's own and the header index owns its names).
pub struct Checkpoint<M: Map = FileMap> {
    bytes: M::Bytes,
    file: M,
    header_len: usize,
    data: usize,
    names: Header,
}

/// One tensor's rows, columns and bytes (checkpoint.zig:39 Entry).
pub struct Entry<'a> {
    pub rows: usize,
    pub cols: usize,
    pub bytes: &'a [u8],
}

impl<M: Map> Checkpoint<M> {
    /// The file at `path` mapped and its header indexed
    /// (checkpoint.zig:41 open).
    ///
    /// # Errors
    /// [`Error::CannotOpen`], [`Error::CheckpointTooLarge`],
    /// [`Error::CannotMap`] or [`Error::BadHeader`].
    pub fn open(path: &Path) -> Result<Checkpoint<M>, Error> {
        let file = M::open(path)?;
        let size = file.len()?;
        if size < 16 {
            return Err(Error::CannotOpen);
        }
        let len = usize::try_from(size).map_err(|_| Error::CheckpointTooLarge)?;
        let bytes = file.map()?;
        let b = bytes.as_ref();
        let header = u64::from_le_bytes(b[0..8].try_into().expect("8 bytes"));
        let n = st::header_size(header, len as u64).map_err(|_| Error::BadHeader)?;
        let text = std::str::from_utf8(&b[8..8 + n]).map_err(|_| Error::BadHeader)?;
        let names = parse_header(text, len - 8 - n).map_err(|_| Error::BadHeader)?;
        Ok(Checkpoint {
            bytes,
            file,
            header_len: n,
            data: 8 + n,
            names,
        })
    }

    /// The header text (checkpoint.zig:34).
    #[must_use]
    pub fn header(&self) -> &[u8] {
        &self.bytes.as_ref()[8..8 + self.header_len]
    }

    /// Discards the pages from the mapping and page cache; faulted back from
    /// disk on a later read (checkpoint.zig:74).
    pub fn evict(&self) {
        self.file.evict(&self.bytes);
    }

    /// The tensor `name` of `dtype` and `count` values: its bytes as stored
    /// (checkpoint.zig:81).
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::BadTensor`] or [`Error::BadHeader`].
    pub fn at(&self, name: &str, dtype: DType, count: usize) -> Result<&[u8], Error> {
        let Some(e) = self.names.get(name) else {
            report::say(format_args!("no tensor {name}"));
            return Err(Error::MissingTensor);
        };
        let size = count.checked_mul(dtype.size()).ok_or(Error::BadTensor)?;
        if e.dtype != dtype || e.end - e.start != size {
            report::say(format_args!("tensor {name}: unexpected type or size"));
            return Err(Error::BadTensor);
        }
        if self.data > self.bytes.as_ref().len() || e.end > self.bytes.as_ref().len() - self.data {
            return Err(Error::BadHeader);
        }
        Ok(&self.bytes.as_ref()[self.data + e.start..][..e.end - e.start])
    }

    /// The tensor `name` (f32 or bf16) as f32 values on the host
    /// (checkpoint.zig:96).
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::BadHeader`] or [`Error::BadTensor`].
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let Some(e) = self.names.get(name) else {
            report::say(format_args!("no tensor {name}"));
            return Err(Error::MissingTensor);
        };
        if self.data > self.bytes.as_ref().len() || e.end > self.bytes.as_ref().len() - self.data {
            return Err(Error::BadHeader);
        }
        let from = &self.bytes.as_ref()[self.data + e.start..];
        let mut out = Vec::with_capacity((e.end - e.start) / e.dtype.size());
        for i in 0..(e.end - e.start) / e.dtype.size() {
            out.push(match e.dtype {
                DType::F32 => f32::from_le_bytes(from[4 * i..][..4].try_into().expect("4 bytes")),
                DType::BF16 => f32::from_bits(
                    u32::from(u16::from_le_bytes(
                        from[2 * i..][..2].try_into().expect("2 bytes"),
                    )) << 16,
                ),
                _ => return Err(Error::BadTensor),
            });
        }
        Ok(out)
    }

    /// A one-file view through the sharded interface; dropped with this
    /// checkpoint (checkpoint.zig:113).
    pub fn shards(&self) -> Shards<'_, M> {
        Shards {
            files: Files::Borrowed(std::slice::from_ref(self)),
        }
    }

    /// The bf16 tensor `name` (checkpoint.zig:117).
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::WrongDType`], [`Error::BadHeader`].
    pub fn bf16(&self, name: &str) -> Result<Entry<'_>, Error> {
        let span = locate(&self.names, name).inspect_err(|e| {
            report::say(format_args!("tensor {name}: {e}"));
        })?;
        if self.data > self.bytes.as_ref().len() || span.end > self.bytes.as_ref().len() - self.data
        {
            return Err(Error::BadHeader);
        }
        Ok(Entry {
            rows: span.rows,
            cols: span.cols,
            bytes: &self.bytes.as_ref()[self.data + span.start..][..span.end - span.start],
        })
    }
}

/// The block count advertised in one header: none when it names no block, an
/// error when it names them badly (checkpoint.zig:128).
///
/// # Errors
/// [`Error::BadBlocks`] for a malformed or overflowing id.
pub fn block_count(header: &[u8]) -> Result<Option<usize>, Error> {
    let parsed: serde_json::Value = serde_json::from_slice(header).map_err(|_| Error::BadBlocks)?;
    let obj = parsed.as_object().ok_or(Error::BadBlocks)?;
    let mut count: Option<usize> = None;
    for key in obj.keys() {
        let Some(rest) = key.strip_prefix("blocks.") else {
            continue;
        };
        let dot = rest.find('.').ok_or(Error::BadBlocks)?;
        let id: usize = rest[..dot].parse().map_err(|_| Error::BadBlocks)?;
        if dot == 0 || (dot > 1 && rest.starts_with('0')) {
            return Err(Error::BadBlocks);
        }
        count = Some(
            count
                .unwrap_or(0)
                .max(id.checked_add(1).ok_or(Error::BadBlocks)?),
        );
    }
    Ok(count)
}

/// Where a checkpoint's shards come from: borrowed for one file, owned for an
/// opened set (checkpoint.zig:152 Shards).
pub struct Shards<'a, M: Map = FileMap> {
    files: Files<'a, M>,
}

enum Files<'a, M: Map> {
    Borrowed(&'a [Checkpoint<M>]),
    Owned(Vec<Checkpoint<M>>),
}

impl<'a, M: Map> Shards<'a, M> {
    fn slice(&self) -> &[Checkpoint<M>] {
        match &self.files {
            Files::Borrowed(s) => s,
            Files::Owned(v) => v,
        }
    }

    /// `dir`'s `count` shards named `{stem}-{i:05}-of-{count:05}.safetensors`,
    /// both released and diffusers stems (checkpoint.zig:159).
    ///
    /// # Errors
    /// [`Error::BadShardIndex`] for no shards or an empty dir, or a shard's
    /// open refusal.
    pub fn open(dir: &Path, count: usize) -> Result<Shards<'static, M>, Error> {
        if count == 0 || dir.as_os_str().is_empty() {
            return Err(Error::BadShardIndex);
        }
        let mut files = Vec::with_capacity(count);
        let mut stem: &str = "model";
        for i in 1..=count {
            let path = dir.join(format!("{stem}-{i:05}-of-{count:05}.safetensors"));
            match Checkpoint::open(&path) {
                Ok(file) => files.push(file),
                Err(err) => {
                    if i > 1 || stem == "diffusion_pytorch_model" {
                        return Err(err);
                    }
                    stem = "diffusion_pytorch_model";
                    let path = dir.join(format!("{stem}-{i:05}-of-{count:05}.safetensors"));
                    files.push(Checkpoint::open(&path)?);
                }
            }
        }
        Ok(Shards {
            files: Files::Owned(files),
        })
    }

    /// Every shard's [`Checkpoint::evict`] (checkpoint.zig:189).
    pub fn evict(&self) {
        for file in self.slice() {
            file.evict();
        }
    }

    /// One name's header entry in whichever shard holds it
    /// (checkpoint.zig:193).
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&st::Entry> {
        self.slice().iter().find_map(|file| file.names.get(name))
    }

    /// The bf16 tensor `name` in whichever shard holds it
    /// (checkpoint.zig:199).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] or the shard's read refusal.
    pub fn bf16(&self, name: &str) -> Result<Entry<'_>, Error> {
        for file in self.slice() {
            if file.names.contains_key(name) {
                return file.bf16(name);
            }
        }
        report::say(format_args!("tensor {name}: {}", Error::MissingTensor));
        Err(Error::MissingTensor)
    }

    /// The tensor `name` of `dtype` and `count` values in whichever shard
    /// holds it (checkpoint.zig:206).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] or the shard's read refusal.
    pub fn at(&self, name: &str, dtype: DType, count: usize) -> Result<&[u8], Error> {
        for file in self.slice() {
            if file.names.contains_key(name) {
                return file.at(name, dtype, count);
            }
        }
        report::say(format_args!("no tensor {name}"));
        Err(Error::MissingTensor)
    }

    /// The tensor `name` as f32 values in whichever shard holds it
    /// (checkpoint.zig:213).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] or the shard's read refusal.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        for file in self.slice() {
            if file.names.contains_key(name) {
                return file.floats(name);
            }
        }
        report::say(format_args!("no tensor {name}"));
        Err(Error::MissingTensor)
    }

    /// The deepest block index across every shard's header; a shard may hold
    /// no block tensors (checkpoint.zig:220).
    ///
    /// # Errors
    /// [`Error::BadBlocks`] when no shard names a block.
    pub fn layers(&self) -> Result<usize, Error> {
        let mut last: Option<usize> = None;
        for file in self.slice() {
            if let Some(n) = block_count(file.header())? {
                last = Some(last.unwrap_or(0).max(n));
            }
        }
        last.ok_or(Error::BadBlocks)
    }
}

/// A checkpoint folder whose shards are mapped on first use, each once
/// (checkpoint.zig:230 Folder).
pub struct Folder<M: Map = FileMap> {
    dir: PathBuf,
    files: HashMap<String, Checkpoint<M>>,
}

impl<M: Map> Folder<M> {
    /// The folder at `dir`.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Folder<M> {
        Folder {
            dir: dir.into(),
            files: HashMap::new(),
        }
    }

    /// The shard `file`, mapped on its first call; a failed open leaves
    /// nothing behind (checkpoint.zig:241).
    ///
    /// # Errors
    /// The shard's open refusal.
    pub fn shard(&mut self, file: &str) -> Result<&mut Checkpoint<M>, Error> {
        if !self.files.contains_key(file) {
            let checkpoint = Checkpoint::open(&self.dir.join(file))?;
            self.files.insert(file.to_owned(), checkpoint);
        }
        Ok(self.files.get_mut(file).expect("just inserted"))
    }

    /// The mapped shards' count (upstream's `files.count()`).
    #[must_use]
    pub fn count(&self) -> usize {
        self.files.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static MAPS: Cell<usize> = const { Cell::new(0) };
        static UNMAPS: Cell<usize> = const { Cell::new(0) };
    }

    /// The mapped bytes of the counting map; its drop is an unmap.
    struct CountingBytes(Vec<u8>);

    impl AsRef<[u8]> for CountingBytes {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl Drop for CountingBytes {
        fn drop(&mut self) {
            UNMAPS.with(|c| c.set(c.get() + 1));
        }
    }

    /// The real file read into memory, counting maps and unmaps
    /// (checkpoint.zig:283 Ops).
    struct CountingMap {
        path: PathBuf,
    }

    impl Map for CountingMap {
        type Bytes = CountingBytes;

        fn open(path: &Path) -> Result<Self, Error> {
            if !path.exists() {
                return Err(Error::CannotOpen);
            }
            Ok(CountingMap {
                path: path.to_owned(),
            })
        }

        fn len(&self) -> Result<u64, Error> {
            std::fs::metadata(&self.path)
                .map(|m| m.len())
                .map_err(|_| Error::CannotOpen)
        }

        fn map(&self) -> Result<CountingBytes, Error> {
            MAPS.with(|c| c.set(c.get() + 1));
            Ok(CountingBytes(
                std::fs::read(&self.path).map_err(|_| Error::CannotMap)?,
            ))
        }

        fn evict(&self, _: &CountingBytes) {}
    }

    /// A fresh fixture directory.
    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tf-h3-checkpoint-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A whole safetensors image over `header` and `data`
    /// (checkpoint.zig:345).
    fn safetensors(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    /// Upstream: `checkpoint.zig:262  test "a matrix and a vector are found by
    /// name"`.
    #[test]
    fn a_matrix_and_a_vector_are_found_by_name() {
        let header = parse_header(
            "{\"a.weight\":{\"dtype\":\"BF16\",\"shape\":[3,4],\"data_offsets\":[8,32]},\"a.norm\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}",
            32,
        )
        .unwrap();
        assert_eq!(
            locate(&header, "a.weight").unwrap(),
            Span {
                rows: 3,
                cols: 4,
                start: 8,
                end: 32
            }
        );
        assert_eq!(
            locate(&header, "a.norm").unwrap(),
            Span {
                rows: 1,
                cols: 4,
                start: 0,
                end: 8
            }
        );
    }

    /// Upstream: `checkpoint.zig:272  test "a missing name, another dtype and
    /// a size that does not match are refused"`.
    #[test]
    fn a_missing_name_another_dtype_and_a_size_that_does_not_match_are_refused() {
        let header = parse_header(
            "{\"f.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"s.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2,2],\"data_offsets\":[16,32]}}",
            32,
        )
        .unwrap();
        assert_eq!(
            locate(&header, "x.weight").err(),
            Some(Error::MissingTensor)
        );
        assert_eq!(locate(&header, "f.weight").err(), Some(Error::WrongDType));
        assert_eq!(locate(&header, "s.weight").err(), Some(Error::BadHeader));
        assert!(
            parse_header(
                "{\"b.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,6]}}",
                16
            )
            .is_err()
        );
    }

    /// Upstream: `checkpoint.zig:282  test "h3 ownership: mapped checkpoint is
    /// unmapped after header rejection"`.
    #[test]
    fn mapped_checkpoint_is_unmapped_after_header_rejection() {
        let dir = temp_dir("unmap");
        let mut bytes = vec![0u8; 24];
        bytes[..8].copy_from_slice(&64u64.to_le_bytes());
        std::fs::write(dir.join("bad.safetensors"), bytes).unwrap();
        UNMAPS.with(|c| c.set(0));
        assert_eq!(
            Checkpoint::<CountingMap>::open(&dir.join("bad.safetensors")).err(),
            Some(Error::BadHeader)
        );
        assert_eq!(UNMAPS.with(Cell::get), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Upstream: `checkpoint.zig:309  test "h3 arithmetic: tensor sizes and
    /// offsets reject overflow"`.
    #[test]
    fn tensor_sizes_and_offsets_reject_overflow() {
        assert!(
            parse_header(
                "{\"a\":{\"dtype\":\"BF16\",\"shape\":[18446744073709551615,2],\"data_offsets\":[0,0]}}",
                0
            )
            .is_err()
        );
        let header = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
        let ck: Checkpoint<CountingMap> = Checkpoint {
            bytes: CountingBytes(vec![0; 16]),
            file: CountingMap {
                path: PathBuf::new(),
            },
            header_len: header.len(),
            data: usize::MAX,
            names: parse_header(header, 2).unwrap(),
        };
        assert_eq!(ck.bf16("a").err(), Some(Error::BadHeader));
    }

    /// Upstream: `checkpoint.zig:319  test "h3 arithmetic: header length
    /// refuses overflow"`.
    #[test]
    fn header_length_refuses_overflow() {
        let dir = temp_dir("overflow");
        let mut bytes = [0u8; 24];
        bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(dir.join("bad.safetensors"), bytes).unwrap();
        assert_eq!(
            Checkpoint::<FileMap>::open(&dir.join("bad.safetensors")).err(),
            Some(Error::BadHeader)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Upstream: `checkpoint.zig:332  test "a tensor is found by core's index:
    /// not a dtype in another field, not a look-alike in metadata, spaced JSON
    /// read"`.
    #[test]
    fn a_tensor_is_found_by_cores_index() {
        let typed = parse_header(
            "{\"x\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2],\"n\":\"BF16\"}}",
            2,
        )
        .unwrap();
        assert_eq!(locate(&typed, "x").err(), Some(Error::WrongDType));
        let meta = parse_header(
            "{\"__metadata__\":{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}},\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[2,4]}}",
            4,
        )
        .unwrap();
        assert_eq!(
            locate(&meta, "a").unwrap(),
            Span {
                rows: 1,
                cols: 1,
                start: 2,
                end: 4
            }
        );
        let spaced = parse_header(
            "{\"a\": {\"dtype\": \"BF16\", \"shape\": [1], \"data_offsets\": [0, 2]}}",
            2,
        )
        .unwrap();
        assert_eq!(
            locate(&spaced, "a").unwrap(),
            Span {
                rows: 1,
                cols: 1,
                start: 0,
                end: 2
            }
        );
        for bad in [
            "{\"w\":{\"dtype\":\"BF16\",",
            "{\"w\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}x",
        ] {
            assert!(parse_header(bad, 2).is_err(), "{bad}");
        }
        // upstream also refuses a duplicate key; serde_json keeps the last one
        // (a known parser difference, not a checkpoint rule)
    }

    /// Upstream: `checkpoint.zig:353  test "a sharded checkpoint finds a
    /// tensor in whichever shard holds it and counts blocks across the
    /// headers"`.
    #[test]
    fn a_sharded_checkpoint_finds_a_tensor_in_whichever_shard_holds_it() {
        let dir = temp_dir("shards");
        let one = safetensors(
            "{\"blocks.0.norm1.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}",
            &[0, 60, 0, 62, 0, 64, 0, 66],
        );
        let two = safetensors(
            "{\"blocks.2.norm1.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}",
            &[0, 66, 0, 68, 0, 0, 128, 63, 0, 0, 0, 64],
        );
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), &one).unwrap();
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), &two).unwrap();
        let shards = Shards::<FileMap>::open(&dir, 2).unwrap();
        assert_eq!(shards.layers().unwrap(), 3);
        let e = shards.bf16("blocks.2.norm1.weight").unwrap();
        assert_eq!(e.rows, 1);
        assert_eq!(e.bytes, [0, 66, 0, 68]);
        assert_eq!(shards.bf16("none").err(), Some(Error::MissingTensor));
        assert_eq!(shards.floats("w").unwrap(), [1.0, 2.0]);
        assert_eq!(
            shards.at("blocks.0.norm1.weight", DType::BF16, 4).unwrap(),
            [0, 60, 0, 62, 0, 64, 0, 66]
        );
        drop(shards);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Upstream: `checkpoint.zig:378  test "shard headers with no blocks, a
    /// gapped id and a bad id"`.
    #[test]
    fn shard_headers_with_no_blocks_a_gapped_id_and_a_bad_id() {
        assert_eq!(
            block_count(
                b"{\"time_embedder.proj_in.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"
            )
            .unwrap(),
            None
        );
        assert_eq!(
            block_count(
                b"{\"blocks.0.a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]},\"blocks.1.b\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"
            )
            .unwrap(),
            Some(2)
        );
        assert_eq!(
            block_count(
                b"{\"blocks.9.a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"
            )
            .unwrap(),
            Some(10)
        );
        assert_eq!(
            block_count(
                b"{\"blocks.01.a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]},\"blocks.1.a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"
            )
            .err(),
            Some(Error::BadBlocks)
        );
        let dir = temp_dir("noshards");
        assert_eq!(
            Shards::<FileMap>::open(&dir, 0).err(),
            Some(Error::BadShardIndex)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Upstream: `checkpoint.zig:389  test "a count-checked fetch refuses a
    /// tensor shorter than asked, another dtype and a size that overflows"`.
    #[test]
    fn a_count_checked_fetch_refuses_a_short_tensor_another_dtype_and_an_overflow() {
        let header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        let ck: Checkpoint<CountingMap> = Checkpoint {
            bytes: CountingBytes(vec![0; 8]),
            file: CountingMap {
                path: PathBuf::new(),
            },
            header_len: header.len(),
            data: 0,
            names: parse_header(header, 8).unwrap(),
        };
        assert_eq!(ck.at("w", DType::F32, 2).unwrap().len(), 8);
        assert_eq!(ck.at("w", DType::F32, 3).err(), Some(Error::BadTensor));
        assert_eq!(ck.at("w", DType::BF16, 4).err(), Some(Error::BadTensor));
        assert_eq!(
            ck.at("w", DType::F32, usize::MAX / 2 + 3).err(),
            Some(Error::BadTensor)
        );
        assert_eq!(
            block_count(
                b"{\"blocks.18446744073709551615.a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"
            )
            .err(),
            Some(Error::BadBlocks)
        );
    }

    /// Upstream: `checkpoint.zig:402  test "h3 ownership: a folder maps a
    /// shard once, retries a failed open and unmaps what it mapped"`.
    #[test]
    fn a_folder_maps_a_shard_once_retries_a_failed_open_and_unmaps_what_it_mapped() {
        let dir = temp_dir("folder");
        MAPS.with(|c| c.set(0));
        UNMAPS.with(|c| c.set(0));
        {
            let mut folder: Folder<CountingMap> = Folder::new(dir.as_path());
            assert_eq!(folder.shard("a.safetensors").err(), Some(Error::CannotOpen));
            assert_eq!(folder.count(), 0);
            let file = safetensors(
                "{\"w\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}",
                &[0, 63],
            );
            std::fs::write(dir.join("a.safetensors"), &file).unwrap();
            let first = folder.shard("a.safetensors").unwrap() as *const Checkpoint<CountingMap>;
            let again = folder.shard("a.safetensors").unwrap() as *const Checkpoint<CountingMap>;
            assert_eq!(first, again);
            assert_eq!(MAPS.with(Cell::get), 1);
        }
        assert_eq!(UNMAPS.with(Cell::get), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
