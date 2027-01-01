//! A model folder's safetensors as one name space: shard files, tensors mapped,
//! leftovers refused.
//!
//! Port of `zig/src/core/checkpoint.zig` (the reading side; the `U8 image` writer at
//! checkpoint.zig:124 is a test helper there and returns with the engines that use it).

use tensorfold_safetensors::safetensors::Entry;
use tensorfold_safetensors::{DType, Error as StError, SafeTensors, Tensor};
use memmap2::Mmap;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug)]
pub enum OpenError {
    /// A whole-checkpoint save is unresolved; reopening stays closed
    /// (upstream checkpoint.zig:93 save_guard.check).
    CheckpointSaveUncertain,
    /// The checkpoint directory has no safetensors to serve.
    NoShards,
    /// The index names a shard file that is not in the folder.
    MissingShard(String),
    /// A model*.safetensors file the index does not name (a leftover, refused).
    LeftoverShard(String),
    /// The index file exists but is not the expected shape.
    BadIndex,
    /// A shard failed to open or parse.
    Shard(PathBuf, StError),
    Io(PathBuf, std::io::Error),
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::CheckpointSaveUncertain => f.write_str("CheckpointSaveUncertain"),
            OpenError::NoShards => f.write_str("the model folder has no safetensors files"),
            OpenError::MissingShard(name) => write!(f, "the weight map names {} but the folder does not hold it", name),
            OpenError::LeftoverShard(name) => write!(f, "{} is a model safetensors file the index does not name", name),
            OpenError::BadIndex => f.write_str("model.safetensors.index.json is not the expected shape"),
            OpenError::Shard(path, err) => write!(f, "{}: {}", path.display(), err),
            OpenError::Io(path, err) => write!(f, "{}: {}", path.display(), err),
        }
    }
}

impl std::error::Error for OpenError {}

/// `get`'s refusal (checkpoint.zig's `error.MissingTensor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingTensor(pub String);

impl std::fmt::Display for MissingTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "checkpoint has no tensor {}", self.0)
    }
}

impl std::error::Error for MissingTensor {}

/// `expect`'s refusal (checkpoint.zig's `error.UnexpectedTensor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnexpectedTensor(pub String);

impl std::fmt::Display for UnexpectedTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: the dtype or shape differs from the expected", self.0)
    }
}

impl std::error::Error for UnexpectedTensor {}

/// `get` and `expect`'s refusals: a name no shard or coded group answers, a
/// tensor at another dtype or shape, or a DFloat11-coded refusal.
///
/// Upstream: `checkpoint.zig`'s `get` and `expect` error unions (Zig's
/// `anyerror` carries the coded errors through unchanged).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    /// No header or coded group holds the name.
    MissingTensor(String),
    /// The tensor's dtype or shape differs from what was asked.
    UnexpectedTensor(String),
    /// A DFloat11-coded lookup or decoder refusal
    /// (`checkpoint_coded.zig`'s named errors).
    Coded(crate::checkpoint_coded::Error),
}

impl std::fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CheckpointError::MissingTensor(name) => write!(f, "checkpoint has no tensor {name}"),
            CheckpointError::UnexpectedTensor(name) => {
                write!(f, "{name}: the dtype or shape differs from the expected")
            }
            CheckpointError::Coded(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<CheckpointError> for MissingTensor {
    fn from(e: CheckpointError) -> MissingTensor {
        match e {
            CheckpointError::MissingTensor(name) => MissingTensor(name),
            CheckpointError::UnexpectedTensor(name) => MissingTensor(name),
            CheckpointError::Coded(e) => MissingTensor(e.to_string()),
        }
    }
}

impl From<CheckpointError> for UnexpectedTensor {
    fn from(e: CheckpointError) -> UnexpectedTensor {
        match e {
            CheckpointError::MissingTensor(name) => UnexpectedTensor(name),
            CheckpointError::UnexpectedTensor(name) => UnexpectedTensor(name),
            CheckpointError::Coded(e) => UnexpectedTensor(e.to_string()),
        }
    }
}

/// One shard: its path, its mmap, and its parsed header. The mmap is kept so the
/// parsed borrows stay valid; it is never read directly.
struct Shard {
    path: PathBuf,
    _map: Mmap,
    st: SafeTensors<'static>,
}

impl std::fmt::Debug for Shard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shard")
            .field("path", &self.path)
            .field("tensors", &self.st.names().count())
            .finish()
    }
}

impl Shard {
    /// The shard's whole mapped span (the CUDA source stages reads
    /// beside it). Upstream: the file's `map.memory` (checkpoint.zig:60).
    fn map(&self) -> &[u8] {
        // SAFETY: the map outlives the borrow; this helper exposes the
        // same bytes SafeTensors already borrows.
        unsafe { std::slice::from_raw_parts(self._map.as_ptr(), self._map.len()) }
    }
}

/// One shard opened and mapped: the piece `open` and `add` share.
fn shard_at(path: &Path) -> Result<Shard, OpenError> {
    shard_at_impl(path, None)
}

/// The prefix-filtered shard: only the entries naming `prefix` load (the
/// no-dump pack's language_model walk, which must not stop on a vision
/// tower's rank-five entry). Upstream: checkpoint.zig's `openModelPrefix`.
fn shard_at_prefix(path: &Path, prefix: &str) -> Result<Shard, OpenError> {
    shard_at_impl(path, Some(&[prefix]))
}

/// The multi-prefix shard (upstream `st.File.openPrefixes`): only entries
/// naming one of `prefixes` load; an empty list loads every entry.
fn shard_at_prefixes(path: &Path, prefixes: &[&str]) -> Result<Shard, OpenError> {
    if prefixes.is_empty() {
        shard_at_impl(path, None)
    } else {
        shard_at_impl(path, Some(prefixes))
    }
}

fn shard_at_impl(path: &Path, prefixes: Option<&[&str]>) -> Result<Shard, OpenError> {
    let file = fs::File::open(path).map_err(|e| OpenError::Io(path.to_path_buf(), e))?;
    let map = unsafe { Mmap::map(&file) }.map_err(|e| OpenError::Io(path.to_path_buf(), e))?;
    // Safety: the mmap is owned by the Shard; SafeTensors borrows its bytes and
    // the Shard keeps both for exactly as long.
    let st = {
        let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(map.as_ptr(), map.len()) };
        match prefixes {
            Some(p) => SafeTensors::parse_prefixes(bytes, p)
                .map_err(|e| OpenError::Shard(path.to_path_buf(), e))?,
            None => SafeTensors::parse(bytes).map_err(|e| OpenError::Shard(path.to_path_buf(), e))?,
        }
    };
    Ok(Shard {
        path: path.to_path_buf(),
        _map: map,
        st,
    })
}

/// A copy of a mapped view: a pointer and length into the arena that holds
/// it. Upstream: the `[]const u8` values in `Checkpoint.copies`
/// (checkpoint.zig:75) and `checkpoint_direct`'s slot maps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CopiedSlice {
    /// Stored as an address (not a raw pointer) so a `Checkpoint` holding a
    /// map stays `Send`; the arena owner keeps it valid as `slice` documents.
    ptr: usize,
    len: usize,
}

impl CopiedSlice {
    pub(crate) fn from_slice(bytes: &[u8]) -> CopiedSlice {
        CopiedSlice {
            ptr: bytes.as_ptr() as usize,
            len: bytes.len(),
        }
    }

    /// The bytes, with the lifetime extended because the map holding this
    /// value is cleared before the arena is mutated or dropped (upstream's
    /// pointer lifetime in `checkpoint.zig:75`).
    pub(crate) fn slice(&self) -> &'static [u8] {
        // SAFETY: every `CopiedSlice` is made from a mapped view or a view
        // into a `checkpoint_direct` slot arena; the owner (`Checkpoint`'s
        // `copies` or the slot's `moved`) clears it before rewriting or
        // dropping that arena.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

/// `get`'s copies by full name (upstream: `Checkpoint.copies`,
/// checkpoint.zig:75, a `StringHashMapUnmanaged([]const u8)`).
pub(crate) type Copies = HashMap<String, CopiedSlice>;

/// The checkpoint: shards in name order, tensors by name.
///
/// Upstream: `checkpoint.zig:10  pub const Checkpoint = struct { ... }` — "The
/// checkpoint's shard paths in name order: model.safetensors.index.json's weight map,
/// else every model*.safetensors."
#[derive(Debug)]
pub struct Checkpoint {
    dir: PathBuf,
    shards: Vec<Shard>,
    /// Names a `get` took (checkpoint.zig:61): the loader refuses a
    /// checkpoint with leftovers. Interior so `get` borrows shared —
    /// upstream's get takes no exclusivity a reader can observe, and
    /// several mapped tensors read at once.
    used: RefCell<HashSet<String>>,
    /// Copies `get` returns in place of the mapping's bytes, by full name
    /// (checkpoint_direct's current layer). Upstream: `Checkpoint.copies`
    /// (checkpoint.zig:75); an `Arc` lets the slot own its map while the
    /// checkpoint shares it, replacing upstream's borrowed pointer.
    pub(crate) copies: RefCell<Option<Arc<Copies>>>,
    /// Prepended to the names `get`, `expect`, `has` and `skip` take
    /// ("model." for a model part opened under a prefix). Upstream:
    /// `Checkpoint.scope` (checkpoint.zig:73).
    pub scope: String,
    /// DFloat11-coded groups answered under their members' weight names;
    /// `None` until `checkpoint_coded::attach`. Upstream: `Checkpoint.coded`
    /// (checkpoint.zig:76).
    pub coded: Option<crate::checkpoint_coded::Coded>,
}

/// One mapped shard as the read-ahead walk sees it.
#[derive(Clone, Copy, Debug)]
pub struct ShardView<'a> {
    pub path: &'a Path,
    /// Where tensor bytes start in the file.
    pub data: usize,
    /// The header's entries (name, dtype, shape, byte span).
    pub entries: &'a [(String, tensorfold_safetensors::Entry)],
}

/// What `info`-style reads report for one tensor: where it lives and what it is.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub shard: usize,
}

impl Checkpoint {
    /// The empty namespace `add` grows (upstream constructs the struct
    /// directly at checkpoint.zig:156 for the MTP head).
    pub fn empty() -> Checkpoint {
        Checkpoint {
            dir: PathBuf::new(),
            shards: Vec::new(),
            used: RefCell::new(HashSet::new()),
            copies: RefCell::new(None),
            scope: String::new(),
            coded: None,
        }
    }

    pub fn open(dir: &Path) -> Result<Checkpoint, OpenError> {
        crate::save_guard::check(dir).map_err(|_| OpenError::CheckpointSaveUncertain)?;
        let shard_paths = shard_files(dir)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        for path in shard_paths {
            shards.push(shard_at(&path)?);
        }
        Ok(Checkpoint {
            dir: dir.to_path_buf(),
            shards,
            used: RefCell::new(HashSet::new()),
            copies: RefCell::new(None),
            scope: String::new(),
            coded: None,
        })
    }

    /// The prefix-filtered open: only the entries naming `prefix` load.
    /// Upstream: checkpoint.zig's `openModelPrefix`.
    pub fn open_prefix(dir: &Path, prefix: &str) -> Result<Checkpoint, OpenError> {
        crate::save_guard::check(dir).map_err(|_| OpenError::CheckpointSaveUncertain)?;
        let shard_paths = shard_files(dir)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        for path in shard_paths {
            shards.push(shard_at_prefix(&path, prefix)?);
        }
        Ok(Checkpoint {
            dir: dir.to_path_buf(),
            shards,
            used: RefCell::new(HashSet::new()),
            copies: RefCell::new(None),
            scope: String::new(),
            coded: None,
        })
    }

    /// Every shard of `dir`, mapped, with only names under `prefixes` indexed
    /// (an empty list: every name), and the index bindings of the selected
    /// names validated. Upstream: `checkpoint.zig:92  pub fn openModelPrefixes`.
    pub fn open_prefixes(dir: &Path, prefixes: &[&str]) -> Result<Checkpoint, OpenError> {
        crate::save_guard::check(dir).map_err(|_| OpenError::CheckpointSaveUncertain)?;
        let shard_paths = shard_files(dir)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        for path in shard_paths {
            shards.push(shard_at_prefixes(&path, prefixes)?);
        }
        let ck = Checkpoint {
            dir: dir.to_path_buf(),
            shards,
            used: RefCell::new(HashSet::new()),
            copies: RefCell::new(None),
            scope: String::new(),
            coded: None,
        };
        ck.validate_bindings(prefixes)
            .map_err(|_| OpenError::BadIndex)?;
        Ok(ck)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The shard paths, in name order.
    pub fn shard_paths(&self) -> impl Iterator<Item = &Path> + '_ {
        self.shards.iter().map(|s| s.path.as_path())
    }

    /// Every mapped shard in open order: its file, where tensor bytes start
    /// and its header entries (what `checkpoint_prefetch.zig:86` walks).
    pub fn shards(&self) -> impl Iterator<Item = ShardView<'_>> + '_ {
        self.shards.iter().map(|s| ShardView {
            path: &s.path,
            data: s.st.data_start(),
            entries: s.st.entries(),
        })
    }

    /// The whole namespace's tensor names, shard by shard, each shard in name order.
    pub fn names(&self) -> impl Iterator<Item = &str> + '_ {
        self.shards.iter().flat_map(|s| s.st.names())
    }

    /// `name` under the checkpoint's scope (checkpoint.zig:79 `scoped`).
    fn scoped(&self, name: &str) -> String {
        if self.scope.is_empty() {
            return name.to_string();
        }
        let mut out = String::with_capacity(self.scope.len() + name.len());
        out.push_str(&self.scope);
        out.push_str(name);
        out
    }

    /// The tensor a header names `name` (full name), marked as used, or
    /// `None` when no file holds it. Upstream: `stored` (checkpoint.zig:128).
    pub fn stored(&self, name: &str) -> Option<Tensor<'_>> {
        for s in &self.shards {
            if let Some(t) = s.st.get(name) {
                self.used.borrow_mut().insert(name.to_string());
                let mut out = t;
                let copies = self.copies.borrow().clone();
                if let Some(c) = copies {
                    if let Some(copy) = c.get(name) {
                        out.data = copy.slice();
                    }
                }
                return Some(out);
            }
        }
        None
    }

    /// A header's tensor by full name without marking it used (upstream:
    /// `safetensors.File.get`, which `checkpoint_direct`'s collect reads its
    /// mapped views from; checkpoint_direct.zig:133).
    pub(crate) fn mapped_tensor(&self, name: &str) -> Option<Tensor<'_>> {
        for s in &self.shards {
            if let Some(t) = s.st.get(name) {
                return Some(t);
            }
        }
        None
    }

    /// Installs (or clears) the current layer's copies (upstream:
    /// `ck.copies = &s.copies` / `ck.copies = null`,
    /// checkpoint_direct.zig:60, 74, 87, 113).
    pub(crate) fn set_copies(&self, copies: Option<Arc<Copies>>) {
        *self.copies.borrow_mut() = copies;
    }

    /// Whether a copies map is installed (upstream: `ck.copies != null`).
    #[cfg(test)]
    pub(crate) fn copies_active(&self) -> bool {
        self.copies.borrow().is_some()
    }

    /// A header entry by full name, without marking it used. Upstream:
    /// `checkpoint_coded.zig:154  fn entry`.
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        for s in &self.shards {
            if let Some((_, e)) = s.st.entries().iter().find(|(k, _)| k == name) {
                return Some(e);
            }
        }
        None
    }

    /// A header's tensor, else a coded one under `want`'s shape (its
    /// family's without one). Upstream: `find` (checkpoint.zig:135).
    fn find<'a>(
        &'a self,
        name: &str,
        want: Option<&[usize]>,
    ) -> Result<Tensor<'a>, CheckpointError> {
        if let Some(t) = self.stored(name) {
            return Ok(t);
        }
        if let Some(c) = &self.coded {
            match c.get(self, name, want) {
                Ok(Some(t)) => return Ok(t),
                Ok(None) => {}
                Err(crate::checkpoint_coded::Error::MissingTensor) => {
                    return Err(CheckpointError::MissingTensor(name.to_string()));
                }
                Err(crate::checkpoint_coded::Error::UnexpectedTensor) => {
                    return Err(CheckpointError::UnexpectedTensor(name.to_string()));
                }
                Err(e) => return Err(CheckpointError::Coded(e)),
            }
        }
        #[cfg(not(test))]
        eprintln!("checkpoint has no tensor {name}");
        Err(CheckpointError::MissingTensor(name.to_string()))
    }

    /// The tensor named `short` (under the scope), marked as used; a missing
    /// name is an error naming it. Upstream: `get` (checkpoint.zig:93).
    pub fn get(&self, short: &str) -> Result<Tensor<'_>, CheckpointError> {
        let name = self.scoped(short);
        self.find(&name, None)
    }

    /// `get` with the dtype and shape checked. Upstream: `expect`
    /// (checkpoint.zig:103).
    pub fn expect(
        &self,
        short: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Tensor<'_>, CheckpointError> {
        let name = self.scoped(short);
        let t = self.find(&name, Some(shape))?;
        if !t.is(dtype, shape) {
            #[cfg(not(test))]
            eprintln!(
                "{short}: {:?} {:?}, expected {dtype:?} {shape:?}",
                t.dtype,
                t.shape
            );
            return Err(CheckpointError::UnexpectedTensor(short.to_string()));
        }
        Ok(t)
    }

    /// Whether any file or coded group holds `short` (under the scope); it
    /// is not marked as used. Upstream: `has` (checkpoint.zig:159).
    pub fn has(&self, short: &str) -> bool {
        let name = self.scoped(short);
        if self
            .shards
            .iter()
            .any(|s| s.st.names().any(|n| n == name))
        {
            return true;
        }
        self.coded.as_ref().is_some_and(|c| c.has(&name))
    }

    /// Marks every name starting with `short` (under the scope) as used: a
    /// part the loader leaves out on purpose. Upstream: `skip`
    /// (checkpoint.zig:168).
    pub fn skip(&self, short: &str) {
        let prefix = self.scoped(short);
        for s in &self.shards {
            for k in s.st.names() {
                if k.starts_with(&prefix) {
                    self.used.borrow_mut().insert(k.to_string());
                }
            }
        }
    }

    /// One more file (an MTP head beside the model's files). Upstream:
    /// `add` (checkpoint.zig:78).
    pub fn add(&mut self, dir: &Path, name: &str) -> Result<(), OpenError> {
        let path = dir.join(name);
        let shard = shard_at(&path)?;
        self.shards.push(shard);
        Ok(())
    }

    /// How many distinct tensor names this checkpoint has taken (upstream
    /// `Checkpoint.used.count()`).
    #[must_use]
    pub fn used_count(&self) -> usize {
        self.used.borrow().len()
    }

    /// Names no `get` took (the loader refuses a checkpoint with
    /// leftovers). Upstream: `unused` (checkpoint.zig:113).
    pub fn unused(&self) -> usize {
        let mut n: usize = 0;
        for s in &self.shards {
            for k in s.st.names() {
                if self.used.borrow().contains(k) {
                    continue;
                }
                if n < 5 {
                    eprintln!("unused checkpoint tensor {k}");
                }
                n += 1;
            }
        }
        n
    }

    /// Frees every decoded coded group; tensors `get` returned from them are
    /// gone, and the next `get` decodes again. Upstream: `release`
    /// (checkpoint.zig:178) for the coded half.
    pub fn release(&mut self) {
        if let Some(c) = &mut self.coded {
            c.release();
        }
    }

    /// Releases every decoded group and drops the checkpoint (its mappings
    /// and coded state). Upstream: `close` (checkpoint.zig:113).
    pub fn close(mut self) {
        self.release();
    }

    /// The shard files with their mapped bytes, for readers that stage
    /// checkpoint reads beside the mappings (the CUDA source's direct
    /// slots). Upstream: the `files` field (checkpoint.zig:60).
    pub fn files(&self) -> impl Iterator<Item = (&Path, &[u8])> + '_ {
        self.shards.iter().map(|s| (s.path.as_path(), s.map()))
    }

    /// Every shard's named entries, in the shards' order (the reader's
    /// header merge, upstream checkpoint.zig's file.names walk).
    pub fn entries(&self) -> impl Iterator<Item = (&str, &Entry)> + '_ {
        self.shards
            .iter()
            .flat_map(|s| s.st.entries().iter().map(|(k, e)| (k.as_str(), e)))
    }

    /// Where a tensor lives, for `info`-style listing without holding the borrow.
    pub fn info(&self, name: &str) -> Option<TensorInfo> {
        for (i, s) in self.shards.iter().enumerate() {
            if let Some(t) = s.st.get(name) {
                return Some(TensorInfo {
                    dtype: t.dtype,
                    shape: t.shape.to_vec(),
                    shard: i,
                });
            }
        }
        None
    }

    pub fn contains(&self, name: &str) -> bool {
        self.shards.iter().any(|s| s.st.names().any(|n| n == name))
    }
}

/// The checkpoint's shard paths in name order: `model.safetensors.index.json`'s weight
/// map, else every `model*.safetensors` in the folder.
///
/// Upstream: `checkpoint.zig` `shardFiles` — the file list every backend's load walks
/// (qwen3_5's model.zig:31 calls it before its selected Metal reads).
/// A portable shard path inside the model directory: plain `.safetensors`
/// components joined by `/`, with no hidden/empty/traversal/reserved parts.
/// Port of upstream `core/checkpoint_names.zig` and FlashNext `plainPart`.
pub fn shard_name(name: &str) -> bool {
    fn plain_part(part: &str) -> bool {
        if part.is_empty() || part.starts_with('.') || part.ends_with(['.', ' ']) {
            return false;
        }
        if part.bytes().any(|c| c < 0x20 || c == 0x7f) {
            return false;
        }
        if part.contains(['\\', ':', '<', '>', '"', '|', '?', '*']) {
            return false;
        }
        let stem = part.split('.').next().unwrap_or(part);
        if ["CON", "PRN", "AUX", "NUL"].iter().any(|reserved| stem.eq_ignore_ascii_case(reserved)) {
            return false;
        }
        if stem.len() == 4 && matches!(stem.as_bytes()[3], b'1'..=b'9') {
            let prefix = &stem[..3];
            if prefix.eq_ignore_ascii_case("COM") || prefix.eq_ignore_ascii_case("LPT") {
                return false;
            }
        }
        true
    }
    name.ends_with(".safetensors") && name.split('/').all(plain_part)
}

pub fn shard_files(dir: &Path) -> Result<Vec<PathBuf>, OpenError> {
    let index = dir.join("model.safetensors.index.json");
    let text = match fs::read_to_string(&index) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(OpenError::Io(index, e)),
    };
    if let Some(text) = text {
        // The weight map's files, in name order (checkpoint.zig:17). An index
        // that exists must parse and validate: malformed JSON, a non-object
        // weight_map or a non-string shard value is BadIndex, never empty.
        let value: Value = serde_json::from_str(&text).map_err(|_| OpenError::BadIndex)?;
        let names =
            crate::checkpoint_names::weight_map(&value).map_err(|_| OpenError::BadIndex)?;
        let mut files: Vec<String> = names
            .values()
            .map(|v| {
                v.as_str()
                    .expect("weight_map validated every value as a string")
                    .to_string()
            })
            .collect();
        files.sort();
        files.dedup();
        if files.is_empty() {
            return Err(OpenError::NoShards);
        }
        for name in &files {
            let path = dir.join(name);
            if !path.is_file() {
                return Err(OpenError::MissingShard(name.clone()));
            }
        }
        // Leftovers refused: every model*.safetensors in the folder must be named.
        for entry in fs::read_dir(dir).map_err(|e| OpenError::Io(dir.to_path_buf(), e))? {
            let entry = entry.map_err(|e| OpenError::Io(dir.to_path_buf(), e))?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("model")
                && name.ends_with(".safetensors")
                && !files.contains(&name.to_string())
            {
                return Err(OpenError::LeftoverShard(name.to_string()));
            }
        }
        Ok(files.into_iter().map(|name| dir.join(name)).collect())
    } else {
        // Else every model*.safetensors (checkpoint.zig:38).
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| OpenError::Io(dir.to_path_buf(), e))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .map(|n| {
                        let n = n.to_string_lossy();
                        n.starts_with("model") && n.ends_with(".safetensors")
                    })
                    .unwrap_or(false)
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(OpenError::NoShards);
        }
        Ok(files)
    }
}

/// Why the index binding check failed.
///
/// Upstream: `checkpoint_bindings.zig`'s error set (the index's own errors
/// plus `IndexTensorShardMismatch`).
#[derive(Debug)]
pub enum BindingsError {
    /// The index could not be read.
    Io(std::io::Error),
    /// The index is not the weight-map shape.
    BadIndex,
    /// A tensor is not bound to the shard that holds it.
    IndexTensorShardMismatch,
}

impl std::fmt::Display for BindingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BindingsError::Io(e) => write!(f, "{e}"),
            BindingsError::BadIndex => f.write_str("bad index"),
            BindingsError::IndexTensorShardMismatch => {
                f.write_str("a tensor is not bound to its declared shard")
            }
        }
    }
}

impl std::error::Error for BindingsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BindingsError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl Checkpoint {
    /// Every selected tensor of the index is bound to the shard that actually
    /// holds it, before any tensor bytes are used; a folder without an index
    /// has nothing to check.
    ///
    /// Upstream: `checkpoint_bindings.zig:7  pub fn validate`.
    ///
    /// # Errors
    /// An unreadable or malformed index, a tensor whose shard is not in the
    /// folder, or a tensor the shard it is declared in does not hold (or one
    /// held by a shard the index does not bind to it).
    pub fn validate_bindings(&self, prefixes: &[&str]) -> Result<(), BindingsError> {
        let path = self.dir.join("model.safetensors.index.json");
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(BindingsError::Io(e)),
        };
        let parsed: Value = serde_json::from_str(&text).map_err(|_| BindingsError::BadIndex)?;
        let map =
            crate::checkpoint_names::weight_map(&parsed).map_err(|_| BindingsError::BadIndex)?;
        let mut positions: HashMap<String, usize> = HashMap::new();
        for (i, shard) in self.shards.iter().enumerate() {
            let Ok(rel) = shard.path.strip_prefix(&self.dir) else {
                continue;
            };
            positions.insert(rel.to_string_lossy().into_owned(), i);
        }
        for (name, shard) in &map {
            if !selected(name, prefixes) {
                continue;
            }
            let shard = shard.as_str().expect("a validated shard name");
            let i = *positions
                .get(shard)
                .ok_or(BindingsError::IndexTensorShardMismatch)?;
            if !self.shards[i].st.names().any(|n| n == name) {
                return Err(mismatch(name, shard));
            }
        }
        for shard in &self.shards {
            let Ok(rel) = shard.path.strip_prefix(&self.dir) else {
                continue;
            };
            let name = rel.to_string_lossy();
            for tensor in shard.st.names() {
                let Some(declared) = map.get(tensor).and_then(Value::as_str) else {
                    return Err(mismatch(tensor, &name));
                };
                if declared != name {
                    return Err(mismatch(tensor, declared));
                }
            }
        }
        Ok(())
    }
}

/// Whether `name` is under one of `prefixes` (none: every name).
///
/// Upstream: `checkpoint_bindings.zig:25  fn selected`.
fn selected(name: &str, prefixes: &[&str]) -> bool {
    prefixes.is_empty() || prefixes.iter().any(|prefix| name.starts_with(prefix))
}

/// The one refusal, logged outside tests.
///
/// Upstream: `checkpoint_bindings.zig:30  fn mismatch`.
fn mismatch(_tensor: &str, _shard: &str) -> BindingsError {
    #[cfg(not(test))]
    eprintln!("checkpoint index: tensor {_tensor} is not bound to its declared shard {_shard}");
    BindingsError::IndexTensorShardMismatch
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A per-process fixture directory: another run's test binary must not
    /// share it.
    fn fixture_dir(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("tf-checkpoint-{name}-{}", std::process::id()))
    }

    /// Writes one safetensors file the way the Zig fixtures do.
    fn shard(dir: &Path, name: &str, header: &str, data: &[u8]) {
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        fs::write(dir.join(name), out).unwrap();
    }

    /// Mirrors checkpoint.zig:158-170: an index's two shards map as one namespace.
    #[test]
    fn opens_an_indexed_checkpoint() {
        let dir = fixture_dir("index-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        shard(
            &dir,
            "model-00001-of-00002.safetensors",
            r#"{"a.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[0,24]}}"#,
            &[1u8; 24],
        );
        shard(
            &dir,
            "model-00002-of-00002.safetensors",
            r#"{"b.bias":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}"#,
            &[2u8; 6],
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":30},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.bias":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let ckpt = Checkpoint::open(&dir).unwrap();
        assert_eq!(ckpt.shard_paths().count(), 2);
        let shards: Vec<ShardView<'_>> = ckpt.shards().collect();
        assert_eq!(shards.len(), 2);
        assert!(shards.iter().all(|s| s.data > 8 && !s.entries.is_empty()));
        assert!(ckpt.get("a.weight").unwrap().is(DType::U32, &[2, 3]));
        assert!(ckpt.get("b.bias").unwrap().is(DType::BF16, &[3]));
        assert!(ckpt.contains("a.weight"));
        assert!(!ckpt.contains("c.weight"));
        let _ = fs::remove_dir_all(&dir);
    }

    /// The index names a shard the folder does not hold (checkpoint.zig's weight-map
    /// rule), and a model shard the index does not name is a leftover, refused.
    #[test]
    fn refuses_missing_then_leftover_shards() {
        let dir = fixture_dir("leftover-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        shard(
            &dir,
            "model-00001-of-00002.safetensors",
            r#"{"a.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[0,24]}}"#,
            &[1u8; 24],
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":30},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.bias":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        // The weight map names shard 2; the folder holds only shard 1.
        match Checkpoint::open(&dir) {
            Err(OpenError::MissingShard(n)) => assert_eq!(n, "model-00002-of-00002.safetensors"),
            other => panic!("expected missing shard, got open: {}", other.is_ok()),
        }
        // With both shards the index names, the namespace opens.
        shard(
            &dir,
            "model-00002-of-00002.safetensors",
            r#"{"b.bias":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}"#,
            &[2u8; 6],
        );
        Checkpoint::open(&dir).expect("the named shards open");
        // An extra model shard the index does not name is a leftover, refused.
        shard(
            &dir,
            "model-00009-of-00009.safetensors",
            r#"{"z":{"dtype":"U32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        match Checkpoint::open(&dir) {
            Err(OpenError::LeftoverShard(n)) => {
                assert_eq!(n, "model-00009-of-00009.safetensors")
            }
            other => panic!("expected leftover refusal, got open: {}", other.is_ok()),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// No index: every model*.safetensors serves (checkpoint.zig:38).
    #[test]
    fn opens_unindexed_folder() {
        let dir = fixture_dir("plain-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        shard(
            &dir,
            "model-00001.safetensors",
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0u8; 8],
        );
        let ckpt = Checkpoint::open(&dir).unwrap();
        assert!(ckpt.get("a").unwrap().is(DType::F32, &[2]));
        // A non-model safetensors file is not a shard.
        shard(
            &dir,
            "tokenizer.safetensors",
            r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[7],
        );
        let ckpt = Checkpoint::open(&dir).unwrap();
        assert_eq!(ckpt.shard_paths().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
    /// Writes the index's weight map.
    fn index(dir: &Path, map: &str) {
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!("{{\"weight_map\":{map}}}"),
        )
        .unwrap();
    }

    /// The binding check: a consistent index passes, a misbound tensor is
    /// refused, and a prefix view checks only what it loaded.
    #[test]
    fn the_index_binding_check_follows_what_a_prefix_loaded() {
        let dir = fixture_dir("bindings-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        shard(
            &dir,
            "model-00001-of-00002.safetensors",
            r#"{"a.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[0,24]}}"#,
            &[1u8; 24],
        );
        shard(
            &dir,
            "model-00002-of-00002.safetensors",
            r#"{"b.bias":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}"#,
            &[0u8; 6],
        );
        index(
            &dir,
            r#"{"a.weight":"model-00001-of-00002.safetensors","b.bias":"model-00002-of-00002.safetensors"}"#,
        );
        let whole = Checkpoint::open(&dir).unwrap();
        assert!(whole.validate_bindings(&[]).is_ok());

        // the index binds each tensor to the other's shard
        index(
            &dir,
            r#"{"a.weight":"model-00002-of-00002.safetensors","b.bias":"model-00001-of-00002.safetensors"}"#,
        );
        let wrong = Checkpoint::open(&dir).unwrap();
        assert!(matches!(
            wrong.validate_bindings(&[]),
            Err(BindingsError::IndexTensorShardMismatch)
        ));

        // a prefix view loads only its own tensors; checking it without the
        // prefix would call the unloaded ones misbound
        index(
            &dir,
            r#"{"a.weight":"model-00001-of-00002.safetensors","b.bias":"model-00002-of-00002.safetensors","other.weight":"model-00001-of-00002.safetensors"}"#,
        );
        let a_only = Checkpoint::open_prefix(&dir, "a.").unwrap();
        assert!(a_only.validate_bindings(&["a."]).is_ok());
        assert!(matches!(
            a_only.validate_bindings(&[]),
            Err(BindingsError::IndexTensorShardMismatch)
        ));
    }

    /// Without an index there is nothing to bind.
    #[test]
    fn no_index_means_nothing_to_bind() {
        let dir = fixture_dir("bindings-plain");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        shard(
            &dir,
            "model-00001-of-00001.safetensors",
            r#"{"a.weight":{"dtype":"U32","shape":[1],"data_offsets":[0,4]}}"#,
            &[1u8; 4],
        );
        let c = Checkpoint::open(&dir).unwrap();
        assert!(c.validate_bindings(&[]).is_ok());
    }
}
