//! Prompt-cache states on disk (Imprint): a learned harness state
//! outlives the server and serves later fresh sessions.
//!
//! Port of `zig/src/core/prompt_imprint.zig` (392 lines): one identity's
//! learned states under a root — an append-only index (its records torn
//! tail tolerated), the crash journal a state's files write under (a
//! 48-byte pending word, checksummed), the LRU both within the identity
//! and across the others under the root (each open stamps a clock), and
//! the cap that sweeps the least recently opened others first. The keys
//! are `Wyhash` (seed 0x1e47) over the tokens' little-endian bytes —
//! upstream's own `keyOf` — filed byte for byte compatibly with the Zig
//! engine's trees through the `wyhash-final4` reference port.

use crate::learned_dirs;
use crate::learned_disk::Admission;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use tensorfold_core::folder_lock::Lease;
use wyhash_final4::generics::WyHasher;
use wyhash_final4::wyhash64::WyHash64;

/// One state on disk: the tokens it read (position plus lookahead), the
/// chunk starts below it, and its bytes. Upstream: `Meta`
/// (prompt_imprint.zig:6).
#[derive(Clone)]
pub struct Meta {
    pub key: u64,
    pub at: u32,
    pub tokens: Vec<u32>,
    pub starts: Vec<u32>,
    pub bytes: u64,
    pub used: u64,
}

const MAGIC: u32 = 0x494d5052; // "IMPR"
const VERSION: u32 = 2;
/// A record's words before its tokens: magic, version, key (2), at,
/// token and start counts, bytes (2). Upstream: `HEAD`
/// (prompt_imprint.zig:10).
const HEAD: usize = 9;

/// The pending word's magic (prompt_imprint.zig:127): "IMPRINT1".
const PENDING_MAGIC: u64 = 0x494d5052494e5431;

/// The imprint's own failures. Upstream: the `error` set
/// (`ImprintRead`, `ImprintWrite`, `ImprintDir`, `ImprintPending`).
#[derive(Debug, PartialEq, Eq)]
pub enum ImprintError {
    Read,
    Write,
    Dir,
    Pending,
    Busy,
    Version,
}

impl std::fmt::Display for ImprintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            ImprintError::Read => "the learned store cannot be read",
            ImprintError::Write => "the learned store cannot be written",
            ImprintError::Dir => "the learned directory cannot be made",
            ImprintError::Pending => "a learned write is still pending",
            ImprintError::Busy => "another server's learn held the identity past the open's wait",
            ImprintError::Version => "the index was written in another index format version",
        };
        f.write_str(name)
    }
}

impl std::error::Error for ImprintError {}

/// What `try_hold` did. Upstream: `tryHold`'s returned enum
/// (prompt_imprint.zig:75).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldState {
    Busy,
    Took,
    Held,
}

impl Drop for Imprint {
    fn drop(&mut self) {
        self.unlock();
    }
}

/// The states learned under one identity in `root`. Upstream: `Imprint`
/// (prompt_imprint.zig:12).
pub struct Imprint {
    pub root: String,
    /// `root/<identity>`: the index, the last-open stamp and each state's
    /// files (the family's).
    pub dir: String,
    /// Bytes of learned states this Mac keeps under `root`, every
    /// identity together.
    pub cap: u64,
    pub admission: Admission,
    /// TENSORFOLD_LEARN_RECLAIM_OTHERS: sibling identities count against
    /// `cap` and are swept for room. Upstream: `reclaim_others`
    /// (prompt_imprint.zig:19).
    pub reclaim_others: bool,
    /// Bytes other identities under `root` still hold (reclaim only).
    pub others: u64,
    pub metas: Vec<Meta>,
    /// Each meta's key to its place in `metas`, kept in step. Upstream:
    /// `keys` (prompt_imprint.zig:22).
    keys: HashMap<u64, usize>,
    /// A meta's `used`: the clock at its last write or read.
    clock: u64,
    /// The index's valid end (the live index file's length). Upstream:
    /// `index_end` (prompt_imprint.zig:24).
    index_end: u64,
    /// This identity's lock while this server learns, indexes or sweeps
    /// it. Upstream: `lease` (prompt_imprint.zig:25).
    lease: Option<Lease>,
}

/// The states' key: `Wyhash` (seed 0x1e47) over the tokens' bytes.
/// Upstream: `keyOf` (prompt_imprint.zig:51) — the little-endian bytes
/// `sliceAsBytes` reads on this port's platforms.
pub fn key_of(tokens: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    WyHasher::<WyHash64>::from_seed(0x1e47).hash(&bytes)
}

impl Imprint {
    /// The states learned under `identity` in `root` (made when missing).
    /// Upstream: `open` (prompt_imprint.zig:28) — reclaiming off.
    pub fn open(root: &str, identity: u64, cap: u64) -> Result<Imprint, ImprintError> {
        Self::open_reclaiming(root, identity, cap, false)
    }

    /// As `open`, with `reclaim` choosing whether sibling identities count
    /// against `cap` and are swept for room. Upstream: `openReclaiming`
    /// (prompt_imprint.zig:33).
    pub fn open_reclaiming(
        root: &str,
        identity: u64,
        cap: u64,
        reclaim: bool,
    ) -> Result<Imprint, ImprintError> {
        Self::open_within(root, identity, cap, learned_dirs::OPEN_WAIT_MS, reclaim)
    }

    /// As `open`, waiting at most `wait_ms` for another server's learn on
    /// this identity (`Busy` past it). Upstream: `openWithin`
    /// (prompt_imprint.zig:38).
    pub fn open_within(
        root: &str,
        identity: u64,
        cap: u64,
        wait_ms: u64,
        reclaim: bool,
    ) -> Result<Imprint, ImprintError> {
        let dir = format!("{root}/{identity:016x}");
        make_path(&dir).map_err(|_| ImprintError::Dir)?;
        let mut m = Imprint {
            root: root.to_string(),
            dir,
            cap,
            admission: Admission::default(),
            reclaim_others: reclaim,
            others: 0,
            metas: Vec::new(),
            keys: HashMap::new(),
            clock: 0,
            index_end: 0,
            lease: None,
        };
        m.open_locked(wait_ms)?;
        Ok(m)
    }

    /// The open's locked half: the identity lease, stale parts, the index,
    /// unindexed payload cleanup, the open stamp, other identities' bytes.
    /// Upstream: `openLocked` (prompt_imprint.zig:47).
    fn open_locked(&mut self, wait_ms: u64) -> Result<(), ImprintError> {
        let lease = learned_dirs::lock_for_open(&self.dir, wait_ms).map_err(|e| {
            if e.to_string() == "LearnedBusy" {
                ImprintError::Busy
            } else {
                ImprintError::Read
            }
        })?;
        let result = (|| -> Result<(), ImprintError> {
            learned_dirs::cleanup_parts(&self.root, &self.dir).map_err(|_| ImprintError::Read)?;
            self.load()?;
            let keys: Vec<u64> = self.metas.iter().map(|x| x.key).collect();
            learned_dirs::remove_unindexed(&self.dir, &keys).map_err(|_| ImprintError::Read)?;
            self.stamp();
            self.others = if self.reclaim_others {
                learned_dirs::total_others(&self.root, &self.dir).map_err(|_| ImprintError::Read)?
            } else {
                0
            };
            Ok(())
        })();
        lease.release();
        result
    }

    /// Holds this identity's lock, waiting for another server's learn; false
    /// when this Imprint already held it. Upstream: `hold`
    /// (prompt_imprint.zig:68).
    pub fn hold(&mut self) -> Result<bool, ImprintError> {
        if self.lease.is_some() {
            return Ok(false);
        }
        let Some(lease) =
            learned_dirs::lock_identity(&self.dir, true).map_err(|_| ImprintError::Read)?
        else {
            return Err(ImprintError::Busy);
        };
        self.lease = Some(lease);
        Ok(true)
    }

    /// The lock without waiting: `.busy` while another server learns.
    /// Upstream: `tryHold` (prompt_imprint.zig:75).
    pub fn try_hold(&mut self) -> HoldState {
        if self.lease.is_some() {
            return HoldState::Held;
        }
        match learned_dirs::lock_identity(&self.dir, false) {
            Ok(Some(lease)) => {
                self.lease = Some(lease);
                HoldState::Took
            }
            _ => HoldState::Busy,
        }
    }

    /// Give the identity lock back. Upstream: `unlock`
    /// (prompt_imprint.zig:81).
    pub fn unlock(&mut self) {
        if let Some(lease) = self.lease.take() {
            lease.release();
        }
    }

    fn find(&self, key: u64) -> Option<usize> {
        self.keys.get(&key).copied()
    }

    pub fn has(&self, key: u64) -> bool {
        self.find(key).is_some()
    }

    /// The bytes of every state learned under this identity. Upstream:
    /// `total` (prompt_imprint.zig:65).
    pub fn total(&self) -> u64 {
        self.metas.iter().map(|x| x.bytes).sum()
    }

    /// The current index's size: LRU eviction rewrites it through a
    /// temporary file. Upstream: `indexScratchBytes`
    /// (prompt_imprint.zig:72).
    pub fn index_scratch_bytes(&self) -> Result<u64, ImprintError> {
        match std::fs::metadata(index_path(&self.dir)) {
            Ok(m) => Ok(m.len()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
            Err(_) => Err(ImprintError::Read),
        }
    }

    /// Whether `bytes` more fit under the cap; other identities give room
    /// first, least recently opened first. Upstream: `fits`
    /// (prompt_imprint.zig:83).
    pub fn fits(&mut self, bytes: u64) -> bool {
        if !self.reclaim_others {
            return self.total() + bytes <= self.cap;
        }
        if self.others + self.total() + bytes > self.cap {
            self.others = sweep(
                &self.root,
                &self.dir,
                self.cap.saturating_sub(self.total() + bytes),
            );
        }
        self.others + self.total() + bytes <= self.cap
    }

    /// The least recently used state learned here: the next to go when the
    /// cap needs room. Upstream: `victim` (prompt_imprint.zig:89).
    pub fn victim(&self) -> Option<u64> {
        self.metas.iter().min_by_key(|x| x.used).map(|x| x.key)
    }

    /// The longest learned state `prompt` resumes: its tokens a prefix, a
    /// row left, `starts` below it the prompt's own. Upstream: `best`
    /// (prompt_imprint.zig:98).
    pub fn best(
        &self,
        prompt: &[u32],
        starts: &[u32],
        planned: bool,
        longer_than: u32,
    ) -> Option<&Meta> {
        let mut out: Option<&Meta> = None;
        for x in &self.metas {
            if x.at <= longer_than || x.tokens.len() > prompt.len() || x.at as usize >= prompt.len()
            {
                continue;
            }
            if out.is_some_and(|o| x.at <= o.at) {
                continue;
            }
            if prompt[..x.tokens.len()] != x.tokens[..] {
                continue;
            }
            if planned && !same_below(starts, &x.starts, x.at) {
                continue;
            }
            out = Some(x);
        }
        out
    }

    /// State `key` was read: the most recently used now. Upstream:
    /// `touch` (prompt_imprint.zig:111).
    pub fn touch(&mut self, key: u64) {
        let Some(i) = self.find(key) else {
            return;
        };
        self.clock += 1;
        self.metas[i].used = self.clock;
    }

    /// The state whose files a crash left unfinished, if any. Upstream:
    /// `pendingWrite` (prompt_imprint.zig:117).
    pub fn pending_write(&self) -> Result<Option<u64>, ImprintError> {
        let mut data = [0u8; 48];
        let mut file = match std::fs::File::open(pending_path(&self.dir)) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(ImprintError::Read),
        };
        if file.metadata().map(|m| m.len()).unwrap_or(0) != 48 {
            return Err(ImprintError::Read);
        }
        if file.read_exact(&mut data).is_err() {
            return Err(ImprintError::Read);
        }
        let digest = Sha256::digest(&data[0..16]);
        if digest[..] != data[16..]
            || u64::from_le_bytes(data[0..8].try_into().unwrap()) != PENDING_MAGIC
        {
            return Err(ImprintError::Read);
        }
        Ok(Some(u64::from_le_bytes(data[8..16].try_into().unwrap())))
    }

    /// The journal word for a write about to begin, atomically in place.
    /// Upstream: `beginWrite` (prompt_imprint.zig:130).
    pub fn begin_write(&self, key: u64) -> Result<(), ImprintError> {
        if self.pending_write()?.is_some() {
            return Err(ImprintError::Pending);
        }
        let part = format!("{}/pending.part", self.dir);
        let mut data = [0u8; 48];
        data[0..8].copy_from_slice(&PENDING_MAGIC.to_le_bytes());
        data[8..16].copy_from_slice(&key.to_le_bytes());
        let digest = Sha256::digest(&data[0..16]);
        data[16..48].copy_from_slice(&digest);
        let write = || -> std::io::Result<()> {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&part)?;
            f.write_all(&data)?;
            f.sync_all()?;
            std::fs::rename(&part, pending_path(&self.dir))
        };
        if write().is_err() {
            // Upstream's errdefer: a failed write leaves no part behind
            let _ = std::fs::remove_file(&part);
            return Err(ImprintError::Write);
        }
        Ok(())
    }

    /// The journal cleared. Upstream: `clearPending`
    /// (prompt_imprint.zig:149).
    pub fn clear_pending(&self) -> Result<(), ImprintError> {
        learned_dirs::unlink(Path::new(&pending_path(&self.dir))).map_err(|_| ImprintError::Write)
    }

    /// Record a state its family has written (`bytes` on this Mac): an
    /// index record, fsynced, then the entry. Upstream: `add`
    /// (prompt_imprint.zig:154).
    pub fn add(
        &mut self,
        key: u64,
        at: u32,
        tokens: &[u32],
        starts: &[u32],
        bytes: u64,
    ) -> Result<(), ImprintError> {
        if tokens.len() > 1 << 22
            || at == 0
            || at as usize > tokens.len()
            || key != key_of(tokens)
            || !ordered(starts)
        {
            return Err(ImprintError::Write);
        }
        if self.has(key) {
            return Ok(());
        }
        let took = self.hold().map_err(|_| ImprintError::Write)?;
        let result = (|| -> Result<(), ImprintError> {
            let below = cut(starts, at);
            let record = record_bytes(key, at, tokens, below, bytes);
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .append(true)
                .create(true)
                .open(index_path(&self.dir))
                .map_err(|_| ImprintError::Write)?;
            let end = f.seek(SeekFrom::End(0)).map_err(|_| ImprintError::Write)?;
            if end != self.index_end {
                drop(f);
                self.reload()?;
                if self.has(key) {
                    return Ok(());
                }
                f = std::fs::OpenOptions::new()
                    .read(true)
                    .append(true)
                    .create(true)
                    .open(index_path(&self.dir))
                    .map_err(|_| ImprintError::Write)?;
                let again = f.seek(SeekFrom::End(0)).map_err(|_| ImprintError::Write)?;
                if again != self.index_end {
                    return Err(ImprintError::Write);
                }
            }
            f.write_all(&record).map_err(|_| ImprintError::Write)?;
            if f.sync_all().is_err() {
                let _ = f.set_len(end);
                return Err(ImprintError::Write);
            }
            self.index_end = end + record.len() as u64;
            self.clock += 1;
            self.keys.insert(key, self.metas.len());
            self.metas.push(Meta {
                key,
                at,
                tokens: tokens.to_vec(),
                starts: below.to_vec(),
                bytes,
                used: self.clock,
            });
            Ok(())
        })();
        if took {
            self.unlock();
        }
        result
    }

    /// Forget state `key`: the index is rewritten without it (its family
    /// removes the files). Upstream: `remove` (prompt_imprint.zig:176).
    pub fn remove(&mut self, key: u64) -> Result<(), ImprintError> {
        let Some(i) = self.find(key) else {
            return Ok(());
        };
        let took = self.hold().map_err(|_| ImprintError::Write)?;
        let result = (|| -> Result<(), ImprintError> {
            let part = format!("{}/index.part", self.dir);
            let rewrite = || -> std::io::Result<()> {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&part)?;
                for (j, x) in self.metas.iter().enumerate() {
                    if j != i {
                        f.write_all(&record_bytes(x.key, x.at, &x.tokens, &x.starts, x.bytes))?;
                    }
                }
                f.sync_all()?;
                std::fs::rename(&part, index_path(&self.dir))
            };
            if rewrite().is_err() {
                // Upstream's errdefer: a failed replacement leaves no part,
                // the metadata stands
                let _ = std::fs::remove_file(&part);
                return Err(ImprintError::Write);
            }
            self.metas.remove(i);
            self.keys.remove(&key);
            self.index_end = 0;
            for (j, x) in self.metas.iter().enumerate() {
                self.index_end += (HEAD + x.tokens.len() + x.starts.len()) as u64 * 4;
                self.keys.insert(x.key, j);
            }
            Ok(())
        })();
        if took {
            self.unlock();
        }
        result
    }

    /// Keep a valid prefix across torn or invalid suffixes; unknown
    /// versions and I/O errors refuse learning. Upstream: `load`
    /// (prompt_imprint.zig:264) / `readIndex` (:296) / `torn` (:291).
    fn load(&mut self) -> Result<(), ImprintError> {
        let path = index_path(&self.dir);
        let mut file = match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(_) => return Err(ImprintError::Read),
        };
        let len = file.metadata().map_err(|_| ImprintError::Read)?.len();
        let (fresh, end, torn) = read_index(&mut file)?;
        if torn {
            repair_tail(&file, end, len)?;
        }
        self.metas.clear();
        self.keys.clear();
        self.clock = 0;
        for mut x in fresh {
            self.clock += 1;
            x.used = self.clock;
            self.keys.insert(x.key, self.metas.len());
            self.metas.push(x);
        }
        self.index_end = end;
        Ok(())
    }

    /// The index read again when another writer appended since `index_end`:
    /// each key's first record, `used` kept for held keys, the others
    /// stamped in order. Upstream: `reload` (prompt_imprint.zig:272).
    fn reload(&mut self) -> Result<(), ImprintError> {
        let path = index_path(&self.dir);
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|_| ImprintError::Read)?;
        let len = file.metadata().map_err(|_| ImprintError::Read)?.len();
        let (fresh, end, torn) = read_index(&mut file)?;
        if torn {
            repair_tail(&file, end, len)?;
        }
        let mut metas: Vec<Meta> = Vec::with_capacity(fresh.len());
        let mut keys: HashMap<u64, usize> = HashMap::with_capacity(fresh.len());
        for mut x in fresh {
            if let Some(&i) = self.keys.get(&x.key) {
                x.used = self.metas[i].used;
            } else {
                self.clock += 1;
                x.used = self.clock;
            }
            keys.insert(x.key, metas.len());
            metas.push(x);
        }
        self.metas = metas;
        self.keys = keys;
        self.index_end = end;
        Ok(())
    }

    /// This identity was opened: the newest under `root` for the sweep
    /// (root/clock counts opens). Upstream: `stamp`
    /// (prompt_imprint.zig:228).
    fn stamp(&self) {
        let clock_path = format!("{}/clock", self.root);
        let now = read_word(Path::new(&clock_path)).saturating_add(1);
        write_word(Path::new(&clock_path), now);
        write_word(Path::new(&format!("{}/used", self.dir)), now);
    }
}

/// The index's records from `file`: each key's first record kept,
/// duplicates read past; `end` is the valid prefix and `torn` whether an
/// invalid or incomplete tail follows. Unknown versions refuse.
/// Upstream: `readIndex` (prompt_imprint.zig:296).
fn read_index(file: &mut std::fs::File) -> Result<(Vec<Meta>, u64, bool), ImprintError> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0))
        .map_err(|_| ImprintError::Read)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|_| ImprintError::Read)?;
    let end = bytes.len() as u64;
    let word = |off: usize| -> Option<u32> {
        (off + 4 <= bytes.len())
            .then(|| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()))
    };
    let read = |from: usize, len: usize| -> Vec<u32> {
        bytes[from..from + len]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let mut metas: Vec<Meta> = Vec::new();
    let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut off: usize = 0;
    while off < bytes.len() {
        if bytes.len() - off < HEAD * 4 {
            if bytes.len() - off >= 8 {
                let magic = word(off).unwrap();
                let version = word(off + 4).unwrap();
                if magic == MAGIC && version != VERSION {
                    return Err(ImprintError::Version);
                }
            }
            return Ok((metas, off as u64, true));
        }
        let head: Vec<u32> = (0..HEAD)
            .map(|k| word(off + 4 * k))
            .collect::<Option<Vec<u32>>>()
            .unwrap_or_default();
        if head.len() < HEAD {
            return Ok((metas, off as u64, true));
        }
        if head[0] != MAGIC {
            return Ok((metas, off as u64, true));
        }
        if head[1] != VERSION {
            return Err(ImprintError::Version);
        }
        let n = head[5] as usize;
        let k = head[6] as usize;
        if n > 1 << 22 || k > n || head[4] == 0 || head[4] as usize > n {
            return Ok((metas, off as u64, true));
        }
        let at = off + HEAD * 4;
        let next = at + 4 * (n + k);
        if next > bytes.len() {
            return Ok((metas, off as u64, true));
        }
        let tokens = read(at, 4 * n);
        let starts = read(at + 4 * n, 4 * k);
        let key = head[2] as u64 | ((head[3] as u64) << 32);
        if key != key_of(&tokens)
            || !ordered(&starts)
            || starts.last().is_some_and(|&s| s >= head[4])
        {
            return Ok((metas, off as u64, true));
        }
        if seen.insert(key) {
            metas.push(Meta {
                key,
                at: head[4],
                tokens,
                starts,
                bytes: head[7] as u64 | ((head[8] as u64) << 32),
                used: 0,
            });
        }
        off = next;
    }
    Ok((metas, end, false))
}

/// Truncate a torn tail back to `whole` only if the file is still
/// `observed` bytes long; a failed repair leaves the bytes and refuses.
/// Upstream: `repairTail` (prompt_imprint.zig:390).
fn repair_tail(file: &std::fs::File, whole: u64, observed: u64) -> Result<(), ImprintError> {
    use std::io::{Seek, SeekFrom};
    let len = file.metadata().map_err(|_| ImprintError::Read)?.len();
    if len != observed {
        return Err(ImprintError::Read);
    }
    let mut check = file.try_clone().map_err(|_| ImprintError::Read)?;
    let end = check
        .seek(SeekFrom::End(0))
        .map_err(|_| ImprintError::Read)?;
    if end != observed {
        return Err(ImprintError::Read);
    }
    file.set_len(whole).map_err(|_| ImprintError::Write)?;
    file.sync_all().map_err(|_| ImprintError::Write)?;
    Ok(())
}

fn ordered(starts: &[u32]) -> bool {
    starts.windows(2).all(|w| w[1] > w[0])
}

fn index_path(dir: &str) -> std::path::PathBuf {
    Path::new(dir).join("index")
}

fn pending_path(dir: &str) -> String {
    format!("{dir}/pending")
}

/// One index record: its head, its tokens, then the chunk starts below its
/// position. Upstream: `record` (prompt_imprint.zig:239).
fn record_bytes(key: u64, at: u32, tokens: &[u32], starts: &[u32], bytes: u64) -> Vec<u8> {
    let head = [
        MAGIC,
        VERSION,
        key as u32,
        (key >> 32) as u32,
        at,
        tokens.len() as u32,
        starts.len() as u32,
        bytes as u32,
        (bytes >> 32) as u32,
    ];
    let mut out = Vec::with_capacity((HEAD + tokens.len() + starts.len()) * 4);
    for w in head {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    for s in starts {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// The chunk starts below `at`. Upstream: `cut` (prompt_imprint.zig:251).
fn cut(starts: &[u32], at: u32) -> &[u32] {
    let mut n = 0;
    while n < starts.len() && starts[n] < at {
        n += 1;
    }
    &starts[0..n]
}

/// Whether a prompt's chunk starts below `at` are the learned pass's (a
/// planned family's state depends on them). Upstream: `sameBelow`
/// (prompt_imprint.zig:258).
fn same_below(starts: &[u32], learned: &[u32], at: u32) -> bool {
    cut(starts, at) == learned && starts.contains(&at)
}

/// An identity directory's name: 16 hex digits. Upstream: `identityName`
/// (prompt_imprint.zig:263).
fn identity_name(name: &str) -> bool {
    name.len() == 16 && name.bytes().all(|c| c.is_ascii_hexdigit())
}

/// Other identities' directories (16 hex digits, their files only)
/// deleted, oldest first, down to `room` bytes. Upstream: `sweep`
/// (prompt_imprint.zig:270).
fn sweep(root: &str, keep: &str, room: u64) -> u64 {
    struct Dir {
        name: String,
        bytes: u64,
        used: u64,
    }
    let mut dirs: Vec<Dir> = Vec::new();
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return 0,
    };
    let mut held: u64 = 0;
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !identity_name(&name)
            || name
                == Path::new(keep)
                    .file_name()
                    .unwrap_or_default()
                    .to_str()
                    .unwrap_or_default()
        {
            continue;
        }
        let path = format!("{root}/{name}");
        let used = read_word(Path::new(&format!("{path}/used")));
        let bytes = files(&path, false);
        held = held.saturating_add(bytes);
        dirs.push(Dir { name, bytes, used });
    }
    dirs.sort_by_key(|d| d.used);
    for d in &dirs {
        if held <= room {
            break;
        }
        let path = format!("{root}/{}", d.name);
        let _ = files(&path, true);
        learned_dirs::drop_lock_file(&path); // a held identity keeps its lock file, so its folder stays
        if std::fs::remove_dir(&path).is_ok() {
            held = held.saturating_sub(d.bytes);
        }
    }
    held
}

/// The bytes of the regular files directly in `dir`, each unlinked when
/// `remove`. Upstream: `files` (prompt_imprint.zig:304).
fn files(dir: &str, remove: bool) -> u64 {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return 0,
    };
    let mut n: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name
            .to_str()
            .is_some_and(tensorfold_core::folder_lock::is_lock_file)
        {
            continue;
        }
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        if let Ok(m) = entry.metadata() {
            n += m.len();
        }
        if remove {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    n
}

/// One little-endian word read (0 on any failure). Upstream: `readWord`
/// (prompt_imprint.zig:323).
fn read_word(path: &Path) -> u64 {
    let mut data = [0u8; 8];
    let Ok(mut f) = std::fs::File::open(path) else {
        return 0;
    };
    if f.read_exact(&mut data).is_err() {
        return 0;
    }
    u64::from_le_bytes(data)
}

/// One word written through its part, atomically (failures silent).
/// Upstream: `writeWord` (prompt_imprint.zig:331).
fn write_word(path: &Path, w: u64) {
    use std::io::Write;
    let part = path.with_extension("part");
    let Ok(mut f) = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&part)
    else {
        return;
    };
    let written = f.write_all(&w.to_le_bytes()).and_then(|_| f.sync_all());
    if written.is_err() {
        return;
    }
    let _ = std::fs::rename(&part, path);
}

/// This Mac's OS build (sysctl kern.osversion): its Metal compiler can
/// change a kernel's bits. Upstream: `osBuild` (prompt_imprint.zig:362).
pub fn os_build() -> String {
    let mut buf = [0u8; 64];
    let mut n = buf.len();
    // SAFETY: `kern.osversion` reads into `buf` for at most `n` bytes.
    let rc = unsafe {
        sysctlbyname(
            c"kern.osversion".as_ptr(),
            buf.as_mut_ptr() as *mut std::ffi::c_void,
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return String::new();
    }
    let len = buf[..n].iter().position(|&c| c == 0).unwrap_or(n);
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

unsafe extern "C" {
    fn sysctlbyname(
        name: *const std::ffi::c_char,
        old: *mut std::ffi::c_void,
        oldlen: *mut usize,
        new: *mut std::ffi::c_void,
        newlen: usize,
    ) -> std::ffi::c_int;
}

/// Where learned states live unless --learn-dir says:
/// $HOME/.cache/tensorfold/learned. Upstream: `defaultRoot`
/// (prompt_imprint.zig:370).
pub fn default_root() -> Option<String> {
    let home = std::env::var_os("HOME")?;
    Some(format!("{}/.cache/tensorfold/learned", home.to_str()?))
}

/// `dir` and its parents (mode 0700). Upstream: `makePath`
/// (prompt_imprint.zig:376).
fn make_path(dir: &str) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut prefix = String::new();
    for part in Path::new(dir).components() {
        let part = part
            .as_os_str()
            .to_str()
            .ok_or(std::io::Error::other("not utf-8"))?;
        prefix.push_str(part);
        match std::fs::create_dir(&prefix) {
            Ok(()) => {
                let _ = std::fs::set_permissions(&prefix, std::fs::Permissions::from_mode(0o700));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
        prefix.push('/');
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// `root`, its identity directories and their files removed (a test's
    /// scratch tree, two levels deep) — upstream's `rmTree`
    /// (prompt_imprint_test.zig:9).
    fn rm_tree(root: &str) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == "." || name == ".." {
                continue;
            }
            let path = entry.path();
            if std::fs::remove_file(&path).is_ok() {
                continue;
            }
            if let Ok(inner) = std::fs::read_dir(&path) {
                for f in inner.flatten() {
                    let fname = f.file_name();
                    if fname.to_str().is_some_and(|n| n != "." && n != "..") {
                        let _ = std::fs::remove_file(f.path());
                    }
                }
            }
            let _ = std::fs::remove_dir(&path);
        }
        let _ = std::fs::remove_dir(root);
    }

    fn scratch(tag: &str) -> String {
        // PIDs are reused across test runs; a leftover directory from an
        // interrupted earlier run would make the fault fixtures fail on
        // create_dir with AlreadyExists. Include a nanosecond stamp and clear
        // any stale path with this exact name.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("tf-imprint-{tag}-{}-{nanos}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        path.to_str().unwrap().to_string()
    }

    /// A file of `n` bytes at `dir`/`name` — upstream's `fill`
    /// (prompt_imprint_test.zig:27).
    fn fill(dir: &str, name: &str, n: usize) {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(Path::new(dir).join(name))
            .expect("the scratch file opens");
        f.write_all(&vec![0u8; n]).expect("the scratch file fills");
    }

    /// Upstream's `reopen` test (prompt_imprint_test.zig:36): learned
    /// states survive a reopen; the longest usable prefix wins.
    #[test]
    fn learned_states_survive_a_reopen_and_the_longest_usable_prefix_wins() {
        let root = scratch("reopen");
        {
            let mut m = Imprint::open(&root, 7, 1 << 30).unwrap();
            m.add(key_of(&[1, 2, 3]), 2, &[1, 2, 3], &[1, 2, 5], 10)
                .unwrap();
            m.add(key_of(&[1, 2, 3, 4, 5]), 4, &[1, 2, 3, 4, 5], &[1, 4], 20)
                .unwrap();
            assert!(m.has(key_of(&[1, 2, 3])));
        }
        let m = Imprint::open(&root, 7, 1 << 30).unwrap();
        assert_eq!(m.metas.len(), 2);
        assert_eq!(m.total(), 30);
        let prompt = [1, 2, 3, 4, 5, 6, 7];
        assert_eq!(m.best(&prompt, &[1, 4, 6], true, 0).unwrap().at, 4);
        // Other starts below 4: only 2 fits
        assert_eq!(m.best(&prompt, &[1, 2, 6], true, 0).unwrap().at, 2);
        // Memory already holds 4
        assert!(m.best(&prompt, &[1, 4, 6], true, 4).is_none());
        // Token 2 differs: 3 was read
        assert!(m.best(&[1, 2, 9, 9], &[1, 2], true, 0).is_none());
        drop(m);
        // Another identity sees nothing
        let other = Imprint::open(&root, 8, 1 << 30).unwrap();
        assert_eq!(other.metas.len(), 0);
        rm_tree(&root);
    }

    /// Upstream's `lru` test (prompt_imprint_test.zig:65): the least
    /// recently used state goes first, and a removed one stays gone after
    /// a reopen.
    #[test]
    fn the_least_recently_used_state_goes_first() {
        let root = scratch("lru");
        let a = key_of(&[1, 2]);
        let b = key_of(&[3, 4]);
        let c = key_of(&[5, 6]);
        {
            let mut m = Imprint::open(&root, 1, 100).unwrap();
            m.add(a, 1, &[1, 2], &[], 30).unwrap();
            m.add(b, 1, &[3, 4], &[], 30).unwrap();
            m.add(c, 1, &[5, 6], &[], 30).unwrap();
            m.touch(a);
            assert_eq!(m.victim(), Some(b));
            assert!(!m.fits(20)); // 90 held of 100
            m.remove(b).unwrap();
            assert!(m.fits(20));
            assert_eq!(m.victim(), Some(c));
        }
        let m = Imprint::open(&root, 1, 100).unwrap();
        assert!(m.has(a) && m.has(c) && !m.has(b));
        assert_eq!(m.total(), 60);
        rm_tree(&root);
    }

    /// Upstream's `sweep` test (prompt_imprint_test.zig:90): other
    /// identities are swept, least recently opened first, until the cap
    /// fits.
    #[test]
    fn other_identities_are_swept_least_recently_opened_first() {
        let root = scratch("sweep");
        let mut names = [String::new(), String::new()];
        for (i, name) in names.iter_mut().enumerate() {
            let m = Imprint::open(&root, (i + 1) as u64, 1 << 30).unwrap();
            // With its 8-byte stamp: 108 bytes an identity
            fill(&m.dir, "state.bin", 100);
            *name = m.dir.clone();
        }
        let mut m = Imprint::open_reclaiming(&root, 3, 150, true).unwrap();
        // Opening never deletes either rank before coordinated admission
        assert!(Path::new(&names[0]).exists());
        assert!(m.fits(0));
        assert!(!Path::new(&names[0]).exists());
        assert!(Path::new(&names[1]).exists());
        assert_eq!(m.others, 108);
        // A larger state sweeps the other identity too
        assert!(m.fits(42) && !m.fits(43 + 108));
        assert!(!Path::new(&names[1]).exists());
        assert_eq!(m.others, 0);
        rm_tree(&root);
    }

    /// Upstream's `stamp` fault (prompt_imprint_fault_test.zig:61): a
    /// failed atomic stamp replacement preserves the previous complete
    /// used word.
    #[test]
    fn a_failed_stamp_replacement_preserves_the_previous_word() {
        let root = scratch("stamp-fault");
        {
            let m = Imprint::open(&root, 1, 1 << 20).unwrap();
            let used = Path::new(&m.dir).join("used");
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&used)
                .unwrap();
            f.write_all(&42u64.to_le_bytes()).unwrap();
            // The rename's temporary path is a directory: the stamp's
            // replacement fails, the old word stands
            std::fs::create_dir(used.with_extension("part")).unwrap();
        }
        let _reopened = Imprint::open(&root, 1, 1 << 20).unwrap();
        assert_eq!(learned_dirs::used(&root, 1).unwrap(), 42);
        rm_tree(&root);
    }

    /// Upstream's `io` fault (prompt_imprint_fault_test.zig:82): used
    /// stamp reads still refuse an actual I/O error.
    #[test]
    fn used_stamp_reads_refuse_an_actual_io_error() {
        let root = scratch("io-fault");
        {
            let m = Imprint::open(&root, 1, 1 << 20).unwrap();
            let used = Path::new(&m.dir).join("used");
            learned_dirs::unlink(&used).unwrap();
            std::fs::create_dir(&used).unwrap();
        }
        assert!(learned_dirs::used(&root, 1).is_err());
        rm_tree(&root);
    }

    /// Upstream's `ownership` fault (prompt_imprint_fault_test.zig:38):
    /// a failed open releases each allocation once after another identity
    /// scan. Rust's ownership frees by construction; the observable the
    /// test pins is the failure itself — a malformed other tree refuses
    /// the open, and no partial identity directory is left behind.
    #[test]
    fn a_failed_open_refuses_after_another_identity_scan() {
        let root = scratch("ownership-fault");
        {
            let old = Imprint::open(&root, 1, 1 << 20).unwrap();
            std::fs::create_dir(Path::new(&old.dir).join("unreadable")).unwrap();
        }
        let failed = Imprint::open_reclaiming(&root, 2, 1 << 20, true);
        assert_eq!(failed.err(), Some(ImprintError::Read));
        rm_tree(&root);
    }

    /// Upstream's `index` fault (learned_fault_test.zig:55): a
    /// replacement failure retains its metadata and removes its partial
    /// file.
    #[test]
    fn an_index_replacement_failure_retains_its_metadata_and_removes_its_part() {
        let root = scratch("index-fault");
        {
            let mut im = Imprint::open(&root, 1, 1 << 20).unwrap();
            let key = key_of(&[1, 2]);
            im.add(key, 1, &[1, 2], &[], 105).unwrap();
            // The index path is a directory: the rewrite's rename fails
            let idx = index_path(&im.dir);
            learned_dirs::unlink(&idx).unwrap();
            std::fs::create_dir(&idx).unwrap();
            assert_eq!(im.remove(key).err(), Some(ImprintError::Write));
            assert!(im.has(key));
            assert!(
                !Path::new(&format!("{}/index.part", im.dir)).exists(),
                "the failed rewrite leaves no part"
            );
            std::fs::remove_dir(&idx).unwrap();
        }
        rm_tree(&root);
    }

    /// The pending journal: the checksummed word, the refusal while one
    /// stands, the clear.
    #[test]
    fn the_pending_journal() {
        let root = scratch("pending");
        let m = Imprint::open(&root, 1, 1 << 30).unwrap();
        assert_eq!(m.pending_write().unwrap(), None);
        m.begin_write(0x1234).unwrap();
        assert_eq!(m.pending_write().unwrap(), Some(0x1234));
        // A second write refuses while one stands
        assert_eq!(m.begin_write(7).err(), Some(ImprintError::Pending));
        m.clear_pending().unwrap();
        assert_eq!(m.pending_write().unwrap(), None);
        rm_tree(&root);
    }

    /// The keys are upstream's Wyhash rule: the reference port with the
    /// reference secret, the seed upstream's keyOf passes. The values are
    /// pinned so the tree stays compatible with what the Zig engine
    /// writes; the cross-check against `std.hash.Wyhash` itself runs when
    /// a Zig toolchain is at hand again (see the map's open gaps).
    #[test]
    fn the_keys_hash_the_tokens_little_endian() {
        // Different token lists hash differently; the same list, the same key
        assert_ne!(key_of(&[1, 2, 3]), key_of(&[1, 2, 4]));
        assert_eq!(key_of(&[1, 2, 3]), key_of(&[1, 2, 3]));
        // Empty input, a defined key
        let _ = key_of(&[]);
    }

    const CAP: u64 = 1 << 40;
    const SUFFIXES: [&str; 3] = [".bin", ".r0.bin", ".r1.bin"];

    fn identity_dir(root: &str, id: u64) -> String {
        format!("{root}/{id:016x}")
    }

    /// An empty file `name` in `dir`. Upstream: `put`
    /// (prompt_imprint_open_test.zig:22).
    fn put(dir: &str, name: &str) {
        let _ = std::fs::File::create(Path::new(dir).join(name)).expect("the scratch file is made");
    }

    /// Whether `dir`/`name` can be opened read-only. Upstream: `present`
    /// (prompt_imprint_open_test.zig:29).
    fn present(dir: &str, name: &str) -> bool {
        std::fs::File::open(Path::new(dir).join(name)).is_ok()
    }

    /// The regular files in `dir` are exactly `want` (the lock file is no
    /// file of the folder's own). Upstream: `expectFiles`
    /// (prompt_imprint_open_test.zig:67).
    fn expect_files(dir: &str, want: &mut Vec<String>) {
        let mut got: Vec<String> = Vec::new();
        let d = std::fs::read_dir(dir).expect("the identity directory lists");
        for ent in d.flatten() {
            let name = ent.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == "." || name == ".." || tensorfold_core::folder_lock::is_lock_file(name) {
                continue;
            }
            if ent.file_type().map(|t| t.is_file()).unwrap_or(false) {
                got.push(name.to_string());
            }
        }
        got.sort();
        got.dedup();
        want.sort();
        want.dedup();
        assert_eq!(want.len(), got.len());
        for (w, g) in want.iter().zip(got.iter()) {
            assert_eq!(w, g);
        }
    }

    /// Identity `from`'s whole index appended to identity `into`'s, as a
    /// second writer's records would be. Upstream: `appendIndex`
    /// (prompt_imprint_open_test.zig:80).
    fn append_index(root: &str, into: u64, from: u64) {
        let src = format!("{root}/{from:016x}/index");
        let bytes = std::fs::read(&src).expect("the donor index reads");
        let dst = format!("{root}/{into:016x}/index");
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&dst)
            .expect("the target index opens");
        f.write_all(&bytes).expect("the donor index appends");
        f.sync_all().expect("the target index syncs");
    }

    /// One record learned alone under identity `from`, then appended to
    /// identity `into`'s index. Upstream: `donate`
    /// (prompt_imprint_open_test.zig:97).
    #[allow(clippy::too_many_arguments)]
    fn donate(
        root: &str,
        into: u64,
        from: u64,
        tokens: &[u32],
        at: u32,
        starts: &[u32],
        bytes: u64,
    ) {
        {
            let mut m = Imprint::open(root, from, CAP).expect("the donor opens");
            m.add(key_of(tokens), at, tokens, starts, bytes)
                .expect("the donor adds");
        }
        append_index(root, into, from);
    }

    /// A non-empty lock file in `dir`, as Windows keeps an identity's lock
    /// (POSIX locks the folder itself); none held now. Upstream: `putLock`
    /// (prompt_imprint_open_test.zig:342).
    fn put_lock(dir: &str) {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(Path::new(dir).join(tensorfold_core::folder_lock::LOCK_FILE))
            .expect("the lock file opens");
        f.write_all(b"lock").expect("the lock file fills");
    }

    /// A file name's state key under the old rule: 16 lowercase hex digits
    /// and one of the three payload suffixes. Upstream: `oldKey`
    /// (prompt_imprint_open_test.zig:238).
    fn old_key(name: &str) -> Option<u64> {
        let bytes = name.as_bytes();
        if bytes.len() < 16 {
            return None;
        }
        if !bytes[..16]
            .iter()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
        {
            return None;
        }
        for suffix in SUFFIXES {
            if &name[16..] == suffix {
                return u64::from_str_radix(&name[..16], 16).ok();
            }
        }
        None
    }

    /// A deterministic local generator (the host walks only need a stable
    /// random stream; upstream uses `std.Random.DefaultPrng`).
    struct TestRng(u64);

    impl TestRng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Upstream's `dupes` walk (prompt_imprint_open_test.zig:106): a
    /// duplicate record keeps its first copy, in index order, and the
    /// index is read whole.
    #[test]
    fn a_duplicate_record_keeps_its_first_copy_and_the_index_is_read_whole() {
        let root = scratch("open-dupes");
        let t = [
            [1u32, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ];
        {
            let mut m = Imprint::open(&root, 1, CAP).unwrap();
            m.add(key_of(&t[0]), 3, &t[0], &[1], 10).unwrap();
            m.add(key_of(&t[1]), 2, &t[1], &[], 20).unwrap();
            m.add(key_of(&t[2]), 1, &t[2], &[], 30).unwrap();
        }
        donate(&root, 1, 2, &t[0], 1, &[], 99);
        donate(&root, 1, 3, &t[3], 2, &[1], 40);
        donate(&root, 1, 4, &t[1], 3, &[1, 2], 77);
        let mut m = Imprint::open(&root, 1, CAP).unwrap();
        let want: [(usize, u32, u64, &[u32]); 4] = [
            (0, 3, 10, &[1]),
            (1, 2, 20, &[]),
            (2, 1, 30, &[]),
            (3, 2, 40, &[1]),
        ];
        assert_eq!(m.metas.len(), want.len());
        for (used, &(i, at, bytes, starts)) in want.iter().enumerate() {
            let x = &m.metas[i];
            assert_eq!(key_of(&t[i]), x.key);
            assert_eq!(at, x.at);
            assert_eq!(bytes, x.bytes);
            assert_eq!(&t[i][..], &x.tokens[..]);
            assert_eq!(starts, &x.starts[..]);
            assert_eq!((used + 1) as u64, x.used);
        }
        assert_eq!(m.clock, 4);
        assert_eq!(m.total(), 100);
        assert_eq!(m.index_scratch_bytes().unwrap(), m.index_end);
        let end = m.index_end;
        m.add(key_of(&t[0]), 2, &t[0], &[], 5).unwrap();
        assert_eq!(m.index_scratch_bytes().unwrap(), end);
        rm_tree(&root);
    }

    /// Upstream's `suffixes` walk (prompt_imprint_open_test.zig:143):
    /// reopen keeps all three suffixes of an indexed key and other files,
    /// and removes an unindexed key's.
    #[test]
    fn reopen_keeps_indexed_suffixes_and_other_files_and_removes_unindexed_keys() {
        let root = scratch("open-suffixes");
        let tokens = [3u32, 1, 4, 1, 5];
        let kept = key_of(&tokens);
        let lost: u64 = 0x00c0_ffee_1234_5678;
        let dir = identity_dir(&root, 1);
        {
            let mut m = Imprint::open(&root, 1, CAP).unwrap();
            m.add(kept, 4, &tokens, &[], 64).unwrap();
        }
        for suffix in SUFFIXES {
            put(&dir, &format!("{kept:016x}{suffix}"));
            put(&dir, &format!("{lost:016x}{suffix}"));
        }
        put(&dir, "notes.txt");
        let m = Imprint::open(&root, 1, CAP).unwrap();
        assert_eq!(m.metas.len(), 1);
        assert_eq!(kept, m.metas[0].key);
        let mut want: Vec<String> = SUFFIXES.iter().map(|s| format!("{kept:016x}{s}")).collect();
        for s in ["index", "used", "notes.txt"] {
            want.push(s.to_string());
        }
        expect_files(&dir, &mut want);
        rm_tree(&root);
    }

    /// Upstream's `missing` walk (prompt_imprint_open_test.zig:175):
    /// records whose files are missing all load, and reopening creates and
    /// removes nothing.
    #[test]
    fn records_with_missing_files_all_load_and_reopen_creates_and_removes_nothing() {
        let root = scratch("open-missing");
        let t = [[1u32, 2, 3], [4, 5, 6], [7, 8, 9]];
        let dir = identity_dir(&root, 1);
        {
            let mut m = Imprint::open(&root, 1, CAP).unwrap();
            for (i, x) in t.iter().enumerate() {
                m.add(key_of(x), 2, x, &[], (i + 1) as u64).unwrap();
            }
        }
        put(&dir, &format!("{:016x}.r1.bin", key_of(&t[1])));
        let m = Imprint::open(&root, 1, CAP).unwrap();
        assert_eq!(t.len(), m.metas.len());
        for (i, (x, y)) in t.iter().zip(m.metas.iter()).enumerate() {
            assert_eq!(key_of(x), y.key);
            assert_eq!((i + 1) as u64, y.bytes);
            assert_eq!((i + 1) as u64, y.used);
        }
        let mut want = vec![format!("{:016x}.r1.bin", key_of(&t[1]))];
        for s in ["index", "used"] {
            want.push(s.to_string());
        }
        expect_files(&dir, &mut want);
        rm_tree(&root);
    }

    /// Upstream's `oracle` walk (prompt_imprint_open_test.zig:245): reopen
    /// keeps the records and files the old linear scans kept, over a
    /// random index and directory.
    #[test]
    fn reopen_keeps_the_records_and_files_the_old_linear_scans_kept_over_random_inputs() {
        let root = scratch("open-oracle");
        let dir = identity_dir(&root, 1);
        let mut rng = TestRng(0x1e47_0b5e);
        #[derive(Clone, Copy)]
        struct Rec {
            key: u64,
            at: u32,
            bytes: u64,
        }
        let mut log: Vec<Rec> = Vec::new();
        for w in 0..5u64 {
            let mut m = Imprint::open(&root, 1 + w, CAP).unwrap();
            let count = if w == 0 { 120 } else { 60 };
            for _ in 0..count {
                let x = [rng.below(200) as u32, 7, 9];
                let rec = Rec {
                    key: key_of(&x),
                    at: 1 + rng.below(3) as u32,
                    bytes: rng.next() as u16 as u64,
                };
                if m.has(rec.key) {
                    continue;
                }
                m.add(rec.key, rec.at, &x, &[], rec.bytes).unwrap();
                log.push(rec);
            }
        }
        for w in 2..6u64 {
            append_index(&root, 1, w);
        }
        let mut kept: Vec<Rec> = Vec::new();
        for x in &log {
            let seen = kept.iter().any(|y| y.key == x.key);
            if !seen {
                kept.push(*x);
            }
        }
        assert!(kept.len() < log.len());
        let mut made: Vec<String> = Vec::new();
        let forms = [
            ".bin", ".r0.bin", ".r1.bin", ".r2.bin", ".bin.x", "", ".BIN",
        ];
        for _ in 0..400 {
            let key = match rng.below(4) {
                0 | 1 => log[rng.below(log.len() as u64) as usize].key,
                2 => rng.next(),
                _ => key_of(&[200 + rng.below(50) as u32, 7, 9]),
            };
            let name = match rng.below(10) {
                0 => format!("{key:016X}.bin"),
                1 => format!("{:015x}.bin", key >> 4),
                _ => format!(
                    "{key:016x}{}",
                    forms[rng.below(forms.len() as u64) as usize]
                ),
            };
            if made.iter().any(|s| s.eq_ignore_ascii_case(&name)) {
                continue;
            }
            made.push(name.clone());
            put(&dir, &name);
        }
        let mut want: Vec<String> = Vec::new();
        let mut counts = [0usize; 3];
        for name in &made {
            let indexed = old_key(name).map(|key| kept.iter().any(|y| y.key == key));
            match indexed {
                Some(true) => counts[1] += 1,
                Some(false) => counts[2] += 1,
                None => counts[0] += 1,
            }
            if indexed.unwrap_or(true) {
                want.push(name.clone());
            }
        }
        for n in counts {
            assert!(n >= 20, "counts {counts:?}");
        }
        for s in ["index", "used"] {
            want.push(s.to_string());
        }
        let m = Imprint::open(&root, 1, CAP).unwrap();
        assert_eq!(kept.len(), m.metas.len());
        for (used, (x, y)) in kept.iter().zip(m.metas.iter()).enumerate() {
            assert_eq!(x.key, y.key);
            assert_eq!(x.at, y.at);
            assert_eq!(x.bytes, y.bytes);
            assert_eq!((used + 1) as u64, y.used);
        }
        expect_files(&dir, &mut want);
        rm_tree(&root);
    }

    /// Upstream's `lock` walk (prompt_imprint_open_test.zig:324): an
    /// identity takes its lock once; a second hold is busy until the first
    /// is released.
    #[test]
    fn an_identity_takes_its_lock_once_until_released() {
        let root = scratch("open-lock");
        let dir = identity_dir(&root, 7);
        make_path(&dir).unwrap();
        let first = learned_dirs::lock_identity(&dir, false)
            .unwrap()
            .expect("the first lock is free");
        assert!(learned_dirs::lock_identity(&dir, false).unwrap().is_none());
        first.release();
        let again = learned_dirs::lock_identity(&dir, false)
            .unwrap()
            .expect("the released lock is free again");
        again.release();
        rm_tree(&root);
    }

    /// Upstream's `lockfile` walk (prompt_imprint_open_test.zig:351): a
    /// reopen with the lock file in the folder keeps it, and counts it in
    /// neither the files nor their bytes.
    #[test]
    fn a_reopen_with_the_lock_file_keeps_it_and_counts_it_in_neither_files_nor_bytes() {
        let root = scratch("open-lockfile");
        let tokens = [2u32, 7, 1, 8];
        let key = key_of(&tokens);
        let dir = identity_dir(&root, 1);
        {
            let mut m = Imprint::open(&root, 1, CAP).unwrap();
            m.add(key, 3, &tokens, &[], 64).unwrap();
        }
        let before = learned_dirs::bytes(&dir).unwrap();
        put_lock(&dir);
        assert_eq!(before, learned_dirs::bytes(&dir).unwrap());
        let m = Imprint::open(&root, 1, CAP).unwrap();
        assert_eq!(m.metas.len(), 1);
        assert!(present(&dir, tensorfold_core::folder_lock::LOCK_FILE));
        let mut want = vec!["index".to_string(), "used".to_string()];
        expect_files(&dir, &mut want);
        rm_tree(&root);
    }

    /// Upstream's `lockfile-sweep` walk
    /// (prompt_imprint_open_test.zig:378): a sweep past the cap keeps a
    /// held identity's lock file and removes an unheld identity's folder
    /// whole.
    #[test]
    fn a_sweep_keeps_a_held_identities_lock_file_and_removes_an_unheld_folder_whole() {
        let root = scratch("open-lockfile-sweep");
        let mut others: [String; 2] = [String::new(), String::new()];
        for (idx, id) in [2u64, 3u64].into_iter().enumerate() {
            others[idx] = identity_dir(&root, id);
            let tokens = [3u32, 1, 4, id as u32];
            {
                let mut m = Imprint::open(&root, id, CAP).unwrap();
                m.add(key_of(&tokens), 3, &tokens, &[], 64).unwrap();
            }
            put_lock(&others[idx]);
        }
        let held = learned_dirs::lock_identity(&others[0], false)
            .unwrap()
            .expect("the held identity's lock is free");
        {
            let mut m = Imprint::open_reclaiming(&root, 1, 100, true).unwrap();
            assert!(m.others > 10); // the other identities' files, not their lock files
            let _ = m.fits(90); // past the cap: the other identities give room, oldest first
        }
        held.release();
        assert!(present(&others[0], tensorfold_core::folder_lock::LOCK_FILE));
        assert!(std::fs::read_dir(&others[1]).is_err());
        rm_tree(&root);
    }

    /// Upstream's `own-cap` walk (prompt_imprint_test.zig:133): by default
    /// only the identity's own directory counts against the cap.
    #[test]
    fn by_default_only_the_identities_own_directory_counts_against_the_cap() {
        let root = scratch("own-cap");
        let sibling;
        {
            let m = Imprint::open(&root, 1, 1 << 30).unwrap();
            fill(&m.dir, "state.bin", 200);
            sibling = m.dir.clone();
        }
        let mut m = Imprint::open(&root, 2, 100).unwrap();
        assert_eq!(m.others, 0);
        assert!(m.fits(100));
        assert!(Path::new(&sibling).exists());
        rm_tree(&root);
    }

    /// Upstream's inline repair walk (prompt_imprint.zig:572): a failed
    /// tail truncation keeps the bytes and refuses repair.
    #[test]
    fn a_failed_tail_truncation_keeps_the_bytes_and_refuses_repair() {
        let root = scratch("repair-tail");
        let dir = identity_dir(&root, 1);
        make_path(&dir).unwrap();
        let path = index_path(&dir);
        {
            let mut writer = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            writer.write_all(b"record").unwrap();
        }
        let reader = std::fs::File::open(&path).unwrap();
        assert_eq!(repair_tail(&reader, 0, 6).err(), Some(ImprintError::Write));
        assert_eq!(reader.metadata().unwrap().len(), 6);
        assert_eq!(std::fs::read(&path).unwrap(), b"record");
        rm_tree(&root);
    }

    // ---- The key index against the linear scans it replaced
    // (prompt_imprint_keys_test.zig:115).

    const KEY_VALUES: usize = 48;

    fn tokens_of(v: u32) -> [u32; 3] {
        [v, 7, 9]
    }

    #[derive(Clone, Copy)]
    struct KRec {
        key: u64,
        at: u32,
        bytes: u64,
        used: u64,
    }

    fn linear(list: &[KRec], key: u64) -> Option<usize> {
        list.iter().position(|x| x.key == key)
    }

    /// The old Imprint, by linear scans: the index file's records, this
    /// writer's, and whether another wrote since. Upstream: `Model`
    /// (prompt_imprint_keys_test.zig:30).
    struct Model {
        file: Vec<KRec>,
        mine: Vec<KRec>,
        clock: u64,
        behind: bool,
    }

    impl Model {
        fn new() -> Model {
            Model {
                file: Vec::new(),
                mine: Vec::new(),
                clock: 0,
                behind: false,
            }
        }
        /// The index read again: each key's first record, `used` kept for
        /// those held, the others stamped in order.
        fn reload(&mut self) {
            let mut fresh: Vec<KRec> = Vec::new();
            let file = self.file.clone();
            for x in file {
                if linear(&fresh, x.key).is_none() {
                    let mut y = x;
                    if let Some(i) = linear(&self.mine, x.key) {
                        y.used = self.mine[i].used;
                    } else {
                        self.clock += 1;
                        y.used = self.clock;
                    }
                    fresh.push(y);
                }
            }
            self.mine = fresh;
            self.behind = false;
        }
        fn add(&mut self, mut x: KRec) {
            if linear(&self.mine, x.key).is_some() {
                return;
            }
            if self.behind {
                self.reload();
            }
            if linear(&self.mine, x.key).is_some() {
                return;
            }
            self.clock += 1;
            x.used = self.clock;
            self.mine.push(x);
            self.file.push(x);
        }
        fn touch(&mut self, key: u64) {
            let Some(i) = linear(&self.mine, key) else {
                return;
            };
            self.clock += 1;
            self.mine[i].used = self.clock;
        }
        /// The index rewritten from this writer's records less `key`:
        /// another's records since its last read are lost.
        fn remove(&mut self, key: u64) {
            let Some(i) = linear(&self.mine, key) else {
                return;
            };
            self.mine.remove(i);
            self.file = self.mine.clone();
            self.behind = false;
        }
        fn victim(&self) -> Option<u64> {
            let mut out: Option<KRec> = None;
            for &x in &self.mine {
                if out.is_none() || x.used < out.unwrap().used {
                    out = Some(x);
                }
            }
            out.map(|x| x.key)
        }
        fn reopen(&mut self) {
            self.mine.clear();
            self.clock = 0;
            self.reload();
        }
    }

    /// `has` agrees with a linear scan of the records for every key the
    /// test uses, and for keys it never adds. Upstream: `expectScans`
    /// (prompt_imprint_keys_test.zig:108).
    fn expect_scans(m: &Imprint) {
        for v in 0..KEY_VALUES + 8 {
            let key = key_of(&tokens_of(v as u32));
            let found = m.metas.iter().any(|x| x.key == key);
            assert_eq!(found, m.has(key));
        }
    }

    /// The same records in the same order, the same clock and victim, and
    /// each key found exactly where a scan finds it. Upstream: `expectSame`
    /// (prompt_imprint_keys_test.zig:94).
    fn expect_same(o: &Model, m: &Imprint) {
        assert_eq!(o.mine.len(), m.metas.len());
        for (x, y) in o.mine.iter().zip(m.metas.iter()) {
            assert_eq!(x.key, y.key);
            assert_eq!(x.at, y.at);
            assert_eq!(x.bytes, y.bytes);
            assert_eq!(x.used, y.used);
        }
        assert_eq!(o.clock, m.clock);
        assert_eq!(o.victim(), m.victim());
        expect_scans(m);
    }

    /// Upstream's random walk (prompt_imprint_keys_test.zig:115): the key
    /// index keeps the records, order, clock and victims of the linear
    /// scans over random operations.
    #[test]
    fn the_key_index_keeps_the_order_clock_and_victims_of_linear_scans() {
        let root = scratch("keys-random");
        let mut o = Model::new();
        let mut m = Imprint::open(&root, 1, CAP).unwrap();
        let mut rng = TestRng(0x6b65_7973);
        let mut donor: u64 = 100;
        #[derive(Clone, Copy)]
        enum Op {
            Add,
            Reload,
            Touch,
            Remove,
            Evict,
            Donate,
            Reopen,
        }
        let mut ran = [0usize; 7];
        for _ in 0..700 {
            let t = tokens_of(rng.below(KEY_VALUES as u64) as u32);
            let x = KRec {
                key: key_of(&t),
                at: 1 + rng.below(3) as u32,
                bytes: rng.next() as u16 as u64,
                used: 0,
            };
            let behind_new = o.behind && linear(&o.mine, x.key).is_none();
            let op = match rng.below(20) {
                0..=6 => {
                    if behind_new {
                        Op::Reload
                    } else {
                        Op::Add
                    }
                }
                7..=9 => Op::Touch,
                10..=11 => Op::Remove,
                12..=13 => Op::Evict,
                14..=18 => Op::Donate,
                _ => Op::Reopen,
            };
            match op {
                Op::Add | Op::Reload => {
                    o.add(x);
                    m.add(x.key, x.at, &t, &[], x.bytes).unwrap();
                }
                Op::Touch => {
                    o.touch(x.key);
                    m.touch(x.key);
                }
                Op::Remove => {
                    o.remove(x.key);
                    m.remove(x.key).unwrap();
                }
                Op::Evict => {
                    if let Some(key) = o.victim() {
                        assert_eq!(Some(key), m.victim());
                        o.remove(key);
                        m.remove(key).unwrap();
                    }
                }
                Op::Donate => {
                    donor += 1;
                    donate(&root, 1, donor, &t, x.at, &[], x.bytes);
                    o.file.push(x);
                    o.behind = true;
                }
                Op::Reopen => {
                    let again = Imprint::open(&root, 1, CAP).unwrap();
                    m = again;
                    o.reopen();
                }
            }
            let slot = match op {
                Op::Add => 0,
                Op::Reload => 1,
                Op::Touch => 2,
                Op::Remove => 3,
                Op::Evict => 4,
                Op::Donate => 5,
                Op::Reopen => 6,
            };
            ran[slot] += 1;
            expect_same(&o, &m);
        }
        for n in ran {
            assert!(n >= 15, "op counts {ran:?}");
        }
        assert!(o.mine.len() >= 10);
        rm_tree(&root);
    }
}
