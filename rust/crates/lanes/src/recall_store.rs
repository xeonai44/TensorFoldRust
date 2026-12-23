//! Recall's record on disk: one tokenizer's ids in chunk files of a 0700
//! directory, the oldest dropped past the cap.
//!
//! Port of `zig/src/core/lanes/recall_store.zig` (559 lines). The raw file
//! descriptors of upstream are `std::fs` handles here, and the shared record is
//! an `Arc` so a method can hold its lock and still touch the store's other
//! fields.

use crate::learned_disk::{Admission, Result_};
use crate::recall::{self, Rates};
use crate::recall_record as rr;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The chunk files' magic.
const MAGIC: &[u8; 8] = b"TFRECALL";
const VERSION: u32 = 1;
/// A chunk file's header: magic, version, the vocabulary's size and the
/// identity's first 16 bytes.
const HEAD_BYTES: usize = 32;
/// Match lengths that open each band of landing rates.
pub const BANDS: [u32; 3] = recall::BANDS;
/// A full chunk file's bytes: what the cap counts.
pub const CHUNK_BYTES: u64 = HEAD_BYTES as u64 + 4 * rr::CHUNK_TOKENS as u64;

/// What a record's ids mean: the tokenizer's identity and vocabulary size, and
/// the model whose server first wrote it.
///
/// Upstream: `recall_store.zig:25  pub const Identity`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    pub digest: [u8; 32],
    pub vocab: u32,
    pub name: String,
}

impl Identity {
    /// The digest's first 8 bytes in hex: the default directory's name.
    ///
    /// Upstream: `recall_store.zig:32  pub fn short`.
    pub fn short(&self) -> String {
        digest_hex(&self.digest[..8])
    }
}

fn digest_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Where a record lives and how much.
///
/// Upstream: `recall_store.zig:36  pub const Options`.
#[derive(Clone, Debug)]
pub struct Options {
    pub dir: String,
    pub cap_bytes: u64,
    pub read_only: bool,
}

impl Options {
    pub fn new(dir: impl Into<String>, cap_bytes: u64) -> Options {
        Options { dir: dir.into(), cap_bytes, read_only: false }
    }
}

/// The store's state for GET /v1/recall and the startup line.
///
/// Upstream: `recall_store.zig:43  pub const Stats`.
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub writes: bool,
    /// The last empty left a chunk file: nothing is added until one succeeds.
    pub left: bool,
    pub read_only: bool,
    pub ids: u64,
    pub disk_bytes: u64,
    pub ram_bytes: u64,
    pub cap_bytes: u64,
    pub added: u64,
    pub held: u64,
    pub rates: [f64; BANDS.len()],
    pub probe_every: u32,
    pub proposals: u64,
    pub proposed: u64,
    pub accepted: u64,
}

/// Why a store did not open.
#[derive(Debug)]
pub enum OpenError {
    /// It refused, with the line the server shows.
    Refused(String),
    /// The directory or a file failed.
    Io(std::io::Error),
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::Refused(s) => f.write_str(s),
            OpenError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for OpenError {}

impl From<std::io::Error> for OpenError {
    fn from(e: std::io::Error) -> Self {
        OpenError::Io(e)
    }
}

/// Why an empty failed.
///
/// Upstream: `recall_store.zig:427  error{ ReadOnly, Unlinked }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmptyError {
    ReadOnly,
    Unlinked,
}

impl std::fmt::Display for EmptyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EmptyError::ReadOnly => "ReadOnly",
            EmptyError::Unlinked => "Unlinked",
        })
    }
}

impl std::error::Error for EmptyError {}

/// The record on disk and its in-memory index.
///
/// Upstream: `recall_store.zig:58  pub const Store`.
pub struct Store {
    pub shared: std::sync::Arc<recall::Shared>,
    pub dir: String,
    pub name: String,
    pub identity: Identity,
    pub cap_chunks: usize,
    pub read_only: bool,
    /// Adds what its requests read and write (false: read only, or another
    /// server holds the lock).
    pub writes: bool,
    lock: Option<File>,
    /// The newest chunk's file, open to append (None: none).
    file: Option<File>,
    /// The record chunk that file holds.
    file_chunk: u32,
    /// The file number of record chunk 0.
    pub seq0: u64,
    /// A write failed: this server adds nothing more.
    pub failed: bool,
    /// The free-disk floor writes stay above.
    pub admission: Admission,
    /// Ids this server added.
    pub added: u64,
    /// Ids its requests read or wrote that the record held already.
    pub held: u64,
    /// Why the last empty failed.
    problem: String,
}

impl Store {
    /// Ids written before and after each new run: keys across its joins are
    /// found, matches there reach max_match.
    pub const OVERLAP: usize = rr::MAX_MATCH as usize;
    /// A held run shorter than this is written again: a join costs two
    /// overlaps.
    const MIN_RUN: usize = 2 * Self::OVERLAP;
    /// Ids between the starts the dedup checks: runs of MIN_RUN ids or more
    /// are never missed.
    const STRIDE: usize = 16;

    /// The record in `o.dir` (made 0700), refused with a message when another
    /// tokenizer wrote it.
    ///
    /// Upstream: `recall_store.zig:86  pub fn open`.
    pub fn open(identity: Identity, o: Options) -> Result<Store, OpenError> {
        let cap_chunks = (o.cap_bytes / CHUNK_BYTES).max(2) as usize;
        let mut s = Store {
            shared: std::sync::Arc::new(recall::Shared::new(Self::bucket_bits(cap_chunks))),
            dir: o.dir.clone(),
            name: identity.name.clone(),
            identity: identity.clone(),
            cap_chunks,
            read_only: o.read_only,
            writes: !o.read_only,
            lock: None,
            file: None,
            file_chunk: 0,
            seq0: 0,
            failed: false,
            admission: Admission::default(),
            added: 0,
            held: 0,
            problem: String::new(),
        };
        make_path(&s.dir)?;
        if !s.check_identity()? {
            return Err(OpenError::Refused(s.problem.clone()));
        }
        if s.writes {
            s.take_lock();
        }
        s.load()?;
        Ok(s)
    }

    /// The key table's size for a cap: about one bucket for every 8 ids, fixed
    /// so growth never rebuilds the index.
    ///
    /// Upstream: `recall_store.zig:149  fn bucketBits`.
    fn bucket_bits(chunks: usize) -> u32 {
        let mut bits: u32 = 16;
        while bits < 28 && (1usize << bits) < chunks * (rr::CHUNK_TOKENS as usize / 8) {
            bits += 1;
        }
        bits
    }

    /// The identity file names the tokenizer that wrote the record: another
    /// one is refused by its name.
    ///
    /// Upstream: `recall_store.zig:156  fn checkIdentity`.
    fn check_identity(&mut self) -> Result<bool, OpenError> {
        let path = Path::new(&self.dir).join("identity");
        let want = format!(
            "tensorfold recall {VERSION}\ndigest {}\nvocab {}\nname ",
            digest_hex(&self.identity.digest),
            self.identity.vocab
        );
        let got = match read_small(&path) {
            Ok(got) => got,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if self.writes
                    && write_small(&path, format!("{want}{}\n", self.name).as_bytes()).is_err()
                {
                    self.problem = format!("--recall cannot write {}", path.display());
                    return Ok(false);
                }
                return Ok(true);
            }
            Err(_) => {
                self.problem = format!("--recall cannot read {}", path.display());
                return Ok(false);
            }
        };
        let got = String::from_utf8_lossy(&got);
        if got.starts_with(&want) {
            return Ok(true);
        }
        let (mut digest, mut vocab, mut name) =
            ("?".to_string(), "?".to_string(), "an unnamed model".to_string());
        for l in got.split('\n') {
            if let Some(rest) = l.strip_prefix("digest ") {
                digest = rest[..rest.len().min(16)].to_string();
            }
            if let Some(rest) = l.strip_prefix("vocab ") {
                vocab = rest.to_string();
            }
            if let Some(rest) = l.strip_prefix("name ") {
                if !rest.is_empty() {
                    name = rest.to_string();
                }
            }
        }
        self.problem = format!(
            "--recall: {} holds a record written under the tokenizer of {name} ({vocab} ids, identity {digest}); {}'s tokenizer is another ({} ids, identity {}): name another --recall-dir",
            self.dir,
            self.name,
            self.identity.vocab,
            self.identity.short()
        );
        Ok(false)
    }

    /// The directory's lock: a second server with the same record reads it as
    /// it was and writes nothing.
    ///
    /// Upstream: `recall_store.zig:190  fn takeLock`.
    fn take_lock(&mut self) {
        let path = Path::new(&self.dir).join("lock");
        let Ok(file) = open_no_follow(&path, true, true, true) else {
            self.writes = false;
            return;
        };
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // Safety: the descriptor is open for as long as the file is held.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                self.writes = false;
                return;
            }
        }
        self.lock = Some(file);
    }

    /// Chunk files in order from the first: each full but the last, ids read
    /// up to the last mark; the rest cut away.
    ///
    /// Upstream: `recall_store.zig:207  fn load`.
    fn load(&mut self) -> Result<(), OpenError> {
        let shared = self.shared.clone();
        let mut st = shared.lock();
        let record = &mut st.record;
        let mut seqs = list_chunks(&self.dir)?;
        if seqs.is_empty() {
            return Ok(());
        }
        self.seq0 = seqs[0];
        let mut pending: Vec<u32> = Vec::new();
        let mut ids = vec![0u32; 1 << 16];
        for (k, seq) in seqs.iter().enumerate() {
            if *seq != self.seq0 + k as u64 {
                break; // a gap: the files past it go
            }
            let Ok(n) = self.read_chunk(record, *seq, &mut pending, &mut ids) else { break };
            if n < rr::CHUNK_TOKENS as usize {
                break; // a short file is the last
            }
        }
        if self.writes {
            self.cut(record, &seqs);
        }
        while record.chunks_len() > self.cap_chunks {
            if !self.drop_chunk(record) {
                break;
            }
        }
        seqs.clear();
        Ok(())
    }

    /// One chunk file's ids into the record a segment at a time; its count of
    /// ids (error: a bad header or id).
    ///
    /// Upstream: `recall_store.zig:227  fn readChunk`.
    fn read_chunk(
        &self,
        record: &mut rr::Record,
        seq: u64,
        pending: &mut Vec<u32>,
        ids: &mut [u32],
    ) -> Result<usize, ()> {
        let path = self.chunk_path(seq);
        let file = open_no_follow(&path, false, false, false).map_err(|_| ())?;
        let size = file.metadata().map_err(|_| ())?.len();
        if size < HEAD_BYTES as u64 {
            return Err(());
        }
        let mut head = [0u8; HEAD_BYTES];
        read_at(&file, &mut head, 0).map_err(|_| ())?;
        if head != self.header() {
            return Err(());
        }
        let count = ((size - HEAD_BYTES as u64) / 4) as usize;
        if count > rr::CHUNK_TOKENS as usize {
            return Err(());
        }
        let mut at: usize = 0;
        while at < count {
            let n = ids.len().min(count - at);
            let mut bytes = vec![0u8; n * 4];
            read_at(&file, &mut bytes, HEAD_BYTES as u64 + 4 * at as u64).map_err(|_| ())?;
            for (i, b) in bytes.chunks_exact(4).enumerate() {
                ids[i] = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            }
            for t in &ids[..n] {
                if *t == rr::MARK {
                    if !record.room(pending.len()) {
                        return Err(());
                    }
                    record.add(pending);
                    pending.clear();
                } else if *t < self.identity.vocab {
                    pending.push(*t);
                } else {
                    return Err(());
                }
            }
            at += n;
        }
        Ok(count)
    }

    /// The files cut to what the record read: the last one's torn tail
    /// truncated, the files after it deleted.
    ///
    /// Upstream: `recall_store.zig:257  fn cut`.
    fn cut(&mut self, record: &rr::Record, seqs: &[u64]) {
        let chunks: usize = (record.end() as usize).div_ceil(rr::CHUNK_TOKENS as usize);
        for (k, seq) in seqs.iter().enumerate() {
            let path = self.chunk_path(*seq);
            if k >= chunks || *seq != self.seq0 + k as u64 {
                let _ = std::fs::remove_file(path);
            } else if k + 1 == chunks {
                let keep = HEAD_BYTES as u64
                    + 4 * (u64::from(record.end()) - k as u64 * u64::from(rr::CHUNK_TOKENS));
                if let Ok(file) = open_no_follow(&path, true, false, false) {
                    let _ = file.set_len(keep);
                }
            }
        }
    }

    fn chunk_path(&self, seq: u64) -> PathBuf {
        Path::new(&self.dir).join(format!("{seq:016x}.ids"))
    }

    /// The oldest chunk freed and its file deleted.
    ///
    /// Upstream: `recall_store.zig:294  fn drop`.
    fn drop_chunk(&mut self, record: &mut rr::Record) -> bool {
        if !record.drop_oldest() {
            return false;
        }
        if self.writes {
            let _ = std::fs::remove_file(self.chunk_path(self.seq0 + u64::from(record.first()) - 1));
        }
        true
    }

    /// A prompt read from its resume point: the ids an earlier request's state
    /// did not cover, less the overlap.
    ///
    /// Upstream: `recall_store.zig:307  pub fn readPrompt`.
    pub fn read_prompt(&mut self, prompt: &[u32], resumed: u32) {
        let shared = self.shared.clone();
        let mut st = shared.lock();
        let record = &mut st.record;
        let start = prompt.len().min(resumed as usize).saturating_sub(Self::OVERLAP);
        self.add(record, &prompt[start..]);
    }

    /// A finished reply, after its prompt's last `overlap` ids so the keys
    /// across the join are found.
    ///
    /// Upstream: `recall_store.zig:314  pub fn readReply`.
    pub fn read_reply(&mut self, prompt: &[u32], reply: &[u32]) {
        if reply.is_empty() {
            return;
        }
        let mut seg = prompt[prompt.len().saturating_sub(Self::OVERLAP)..].to_vec();
        seg.extend_from_slice(reply);
        let shared = self.shared.clone();
        let mut st = shared.lock();
        let record = &mut st.record;
        self.add(record, &seg);
    }

    /// The runs of `seg` the record lacks, each with its overlaps (the caller
    /// holds the lock).
    ///
    /// Upstream: `recall_store.zig:324  fn add`.
    fn add(&mut self, record: &mut rr::Record, seg: &[u32]) {
        if !self.writes || self.failed {
            return;
        }
        let mut fresh: usize = 0; // where the ids not yet written start
        let mut i: usize = 0;
        while i + rr::KEY_LEN as usize <= seg.len() {
            let run = record.held_run(&seg[i..]);
            if run.len >= Self::STRIDE {
                let mut j = i; // the run reaches back past i, to the last id decided
                let mut q = run.at;
                while j > fresh && q > record.base() && record.id(q - 1) == seg[j - 1] {
                    j -= 1;
                    q -= 1;
                }
                if i + run.len - j >= Self::MIN_RUN {
                    self.put(record, seg, fresh, j);
                    self.held += (i + run.len - j) as u64;
                    fresh = i + run.len;
                    i = fresh;
                    continue;
                }
            }
            i += Self::STRIDE;
        }
        self.put(record, seg, fresh, seg.len());
    }

    /// The ids `seg[from..to]` with their overlaps, added and written behind
    /// the free-disk floor.
    ///
    /// Upstream: `recall_store.zig:352  fn put`.
    fn put(&mut self, record: &mut rr::Record, seg: &[u32], from: usize, to: usize) {
        if to <= from {
            return;
        }
        let piece = &seg[from.saturating_sub(Self::OVERLAP)..seg.len().min(to + Self::OVERLAP)];
        if piece.len() < rr::KEY_LEN as usize || !record.room(piece.len()) {
            return;
        }
        for t in piece {
            if *t >= self.identity.vocab {
                return; // a load stops at such an id: it never goes in
            }
        }
        let bytes = 4 * (piece.len() as u64 + 1) + HEAD_BYTES as u64;
        if self.admission.reserve(&self.dir, bytes) != Result_::Ready {
            return;
        }
        let start = record.end();
        record.add(piece);
        let ok = self.write(record, start, record.end());
        self.admission.finish(&self.dir, bytes, ok);
        if !ok {
            self.failed = true;
        }
        self.added += piece.len() as u64;
        while record.chunks_len() > self.cap_chunks {
            if !self.drop_chunk(record) {
                break;
            }
        }
    }

    /// The record's positions [start, end) appended to their chunk files.
    ///
    /// Upstream: `recall_store.zig:374  fn write`.
    fn write(&mut self, record: &rr::Record, start: u32, end: u32) -> bool {
        let mut ids = [0u32; 4096];
        let mut p = start;
        while p < end {
            let k = p / rr::CHUNK_TOKENS;
            if !self.file_for(k) {
                return false;
            }
            let stop = end.min((k + 1) * rr::CHUNK_TOKENS);
            while p < stop {
                let n = ((stop - p) as usize).min(ids.len());
                for (i, id) in ids[..n].iter_mut().enumerate() {
                    *id = record.id(p + i as u32);
                }
                let mut bytes = Vec::with_capacity(n * 4);
                for id in &ids[..n] {
                    bytes.extend_from_slice(&id.to_ne_bytes());
                }
                if self.file.as_mut().unwrap().write_all(&bytes).is_err() {
                    return false;
                }
                p += n as u32;
            }
        }
        true
    }

    /// The file for record chunk `k`, open to append: the one on disk, or a
    /// new one with its header.
    ///
    /// Upstream: `recall_store.zig:393  fn fileFor`.
    fn file_for(&mut self, k: u32) -> bool {
        if self.file.is_some() && self.file_chunk == k {
            return true;
        }
        self.file = None;
        let path = self.chunk_path(self.seq0 + u64::from(k));
        match open_no_follow(&path, true, false, true) {
            Ok(file) => self.file = Some(file),
            Err(_) => {
                let Ok(mut file) = open_new(&path, 0o600) else { return false };
                if file.write_all(&self.header()).is_err() {
                    return false;
                }
                self.file = Some(file);
            }
        }
        self.file_chunk = k;
        true
    }

    /// A chunk file's header for this record: magic, version, vocabulary size,
    /// the identity's first 16 bytes.
    ///
    /// Upstream: `recall_store.zig:417  fn header`.
    fn header(&self) -> [u8; HEAD_BYTES] {
        let mut head = [0u8; HEAD_BYTES];
        head[..8].copy_from_slice(MAGIC);
        head[8..12].copy_from_slice(&VERSION.to_le_bytes());
        head[12..16].copy_from_slice(&self.identity.vocab.to_le_bytes());
        head[16..32].copy_from_slice(&self.identity.digest[..16]);
        head
    }

    /// Chunk files deleted; record, rates and counters emptied (identity, lock
    /// stay).
    ///
    /// Upstream: `recall_store.zig:427  pub fn empty`.
    pub fn empty(&mut self) -> Result<(), EmptyError> {
        let shared = self.shared.clone();
        let mut st = shared.lock();
        if !self.writes {
            return Err(EmptyError::ReadOnly);
        }
        self.file = None;
        let st = &mut *st;
        let record = &mut st.record;
        let rates = &mut st.rates;
        let next = self.seq0
            + (u64::from(record.end()) + u64::from(rr::CHUNK_TOKENS)) / u64::from(rr::CHUNK_TOKENS);
        self.problem.clear();
        let seqs = match list_chunks(&self.dir) {
            Ok(v) => v,
            Err(_) => {
                self.note(format!("{} could not be listed", self.dir));
                Vec::new()
            }
        };
        for seq in &seqs {
            let path = self.chunk_path(*seq);
            if let Err(e) = std::fs::remove_file(&path) {
                if e.kind() == std::io::ErrorKind::NotFound || !self.problem.is_empty() {
                    continue;
                }
                self.note(format!("{} could not be removed ({e})", path.display()));
            }
        }
        record.clear();
        *rates = Rates::default();
        self.added = 0;
        self.held = 0;
        self.seq0 = next.max(if seqs.is_empty() { 0 } else { seqs[seqs.len() - 1] + 1 });
        self.failed = !self.problem.is_empty();
        if self.failed {
            return Err(EmptyError::Unlinked);
        }
        Ok(())
    }

    /// Why the last empty failed, for its reply.
    ///
    /// Upstream: `recall_store.zig:456  pub fn why`.
    pub fn why(&self) -> &str {
        &self.problem
    }

    fn note(&mut self, line: String) {
        self.problem = line;
    }

    /// The store's counts for the dashboard.
    ///
    /// Upstream: `recall_store.zig:464  pub fn stats`.
    pub fn stats(&self) -> Stats {
        let st = self.shared.lock();
        let record = &st.record;
        let rates = &st.rates;
        let mut out = Stats {
            writes: self.writes && !self.failed,
            left: !self.problem.is_empty(),
            read_only: self.read_only,
            ids: u64::from(record.held()),
            disk_bytes: record.chunks_len() as u64 * HEAD_BYTES as u64 + 4 * u64::from(record.held()),
            ram_bytes: record.ram_bytes(),
            cap_bytes: self.cap_chunks as u64 * CHUNK_BYTES,
            added: self.added,
            held: self.held,
            rates: [0.0; BANDS.len()],
            probe_every: rates.probe_every,
            proposals: rates.proposals,
            proposed: rates.proposed,
            accepted: rates.accepted,
        };
        for (b, rate) in out.rates.iter_mut().enumerate() {
            *rate = rates.rate(b);
        }
        out
    }
}

/// `dir` and its missing parents, each made 0700.
///
/// Upstream: `recall_store.zig:491  fn makePath`.
fn make_path(dir: &str) -> std::io::Result<()> {
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(dir)
}

fn open_options(path: &Path, write: bool, create: bool, append: bool) -> OpenOptions {
    let _ = path;
    let mut o = OpenOptions::new();
    o.read(!write).write(write).create(create).append(append);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_NOFOLLOW);
    }
    o
}

/// A file opened without following a link.
fn open_no_follow(path: &Path, write: bool, create: bool, append: bool) -> std::io::Result<File> {
    open_options(path, write, create, append).open(path)
}

/// A new file (0600), refusing one that exists.
fn open_new(path: &Path, mode: u32) -> std::io::Result<File> {
    let mut o = OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(mode).custom_flags(libc::O_NOFOLLOW);
    }
    o.open(path)
}

/// The file at `path`, at most 4 KiB.
///
/// Upstream: `recall_store.zig:505  fn readSmall`.
fn read_small(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut file = open_no_follow(path, false, false, false)?;
    let size = file.seek(SeekFrom::End(0))?;
    if size > 4096 {
        return Err(std::io::Error::other("a small file"));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut out = vec![0u8; size as usize];
    file.read_exact(&mut out)?;
    Ok(out)
}

/// `bytes` as the file at `path` (0600), written whole under another name
/// first.
///
/// Upstream: `recall_store.zig:517  fn writeSmall`.
fn write_small(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let part = path.with_extension("part");
    {
        let mut file = open_new(&part, 0o600)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&part, path)
}

fn read_at(file: &File, dest: &mut [u8], at: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0;
        while done < dest.len() {
            let n = file.read_at(&mut dest[done..], at + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(dest)
    }
}

/// The chunk files' numbers, ascending.
///
/// Upstream: `recall_store.zig:281  fn listChunks`.
fn list_chunks(dir: &str) -> std::io::Result<Vec<u64>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.len() != 20 || !name.ends_with(".ids") {
            continue;
        }
        let Ok(seq) = u64::from_str_radix(&name[..16], 16) else { continue };
        out.push(seq);
    }
    out.sort_unstable();
    Ok(out)
}

/// Where Recall keeps records unless --recall-dir names one:
/// `$HOME/.cache/tensorfold/recall/<tokenizer identity>`.
///
/// Upstream: `recall_store.zig:551  pub fn defaultDir`.
pub fn default_dir(identity: &Identity) -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    Some(format!("{home}/.cache/tensorfold/recall/{}", identity.short()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    const VOCAB: u32 = 5000;

    fn identity(seed: u8, name: &str) -> Identity {
        Identity { digest: [seed; 32], vocab: VOCAB, name: name.to_string() }
    }

    /// A fresh directory under the test's tmp dir, as the store opens it.
    struct Dir {
        path: String,
    }

    impl Dir {
        fn init() -> Dir {
            static N: AtomicU32 = AtomicU32::new(0);
            let root = std::env::temp_dir().join(format!(
                "tf-recall-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&root);
            Dir { path: root.join("recall").to_string_lossy().into_owned() }
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(Path::new(&self.path).parent().unwrap());
        }
    }

    fn open(d: &Dir, id: Identity, cap: u64, read_only: bool) -> Store {
        let mut s = Store::open(id, Options { dir: d.path.clone(), cap_bytes: cap, read_only }).unwrap();
        s.admission.floor = 0;
        s
    }

    /// A deterministic generator (the walk only needs a repeatable one).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn ids(n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| (rng.next() % u64::from(VOCAB)) as u32).collect()
    }

    /// Mirrors `recall_store_test.zig:49`: a record reloads to the same
    /// lookups, and a request read again adds nothing.
    #[test]
    fn a_record_reloads_to_the_same_lookups_and_a_request_read_again_adds_nothing() {
        let d = Dir::init();
        let prompt = ids(300, 1);
        let reply = ids(200, 2);
        let held;
        {
            let mut s = open(&d, identity(1, "model-a"), 64 << 20, false);
            s.read_prompt(&prompt, 0);
            s.read_reply(&prompt, &reply);
            held = s.shared.lock().record.held();
            assert_eq!(s.added, 300 + 64 + 200);
            s.read_prompt(&prompt, 0); // the same request again: nothing new
            s.read_reply(&prompt, &reply);
            assert_eq!(s.added, 564);
            assert_eq!(s.held, 564);
        }
        // another model with the same tokenizer shares it
        let s = open(&d, identity(1, "model-b"), 64 << 20, false);
        assert_eq!(held, s.shared.lock().record.held());
        let m = s.shared.lock().record.longest(&prompt);
        assert_eq!(m.len, rr::MAX_MATCH);
        let mut out = [0u32; 4];
        assert_eq!(s.shared.lock().record.copy(m.at, &mut out), &reply[..4]);
    }

    /// Mirrors `recall_store_test.zig:78`: a growing conversation adds each
    /// turn's new ids and the overlaps around them.
    #[test]
    fn a_growing_conversation_adds_each_turns_new_ids_and_the_overlaps() {
        let d = Dir::init();
        let mut s = open(&d, identity(2, "m"), 64 << 20, false);
        let turn1 = ids(400, 3);
        s.read_prompt(&turn1, 0);
        let new2 = ids(100, 4);
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&new2);
        // no resume point, as after a restart: the record still holds the first 400
        s.read_prompt(&turn2, 0);
        assert_eq!(s.added, 400 + 64 + 100);
        let new3 = ids(50, 5);
        let mut turn3 = turn2.clone();
        turn3.extend_from_slice(&new3);
        // resumed at the second turn's end: the overlap and the new 50
        s.read_prompt(&turn3, turn2.len() as u32);
        assert_eq!(s.added, 564 + 64 + 50);
    }

    /// Mirrors `recall_store_test.zig:100`: a record written under another
    /// tokenizer is refused by name.
    #[test]
    fn a_record_written_under_another_tokenizer_is_refused_by_name() {
        let d = Dir::init();
        open(&d, identity(3, "Writer-7B"), 64 << 20, false);
        let err = match Store::open(
            identity(4, "Reader-27B"),
            Options { dir: d.path.clone(), cap_bytes: 64 << 20, read_only: false },
        ) {
            Ok(_) => panic!("another tokenizer opened the record"),
            Err(e) => e,
        };
        let OpenError::Refused(msg) = err else { panic!("not a refusal") };
        assert!(msg.contains("Writer-7B"), "{msg}");
        assert!(msg.contains("Reader-27B"), "{msg}");
    }

    /// Mirrors `recall_store_test.zig:152`: past the cap the oldest chunk
    /// goes, file and all.
    #[test]
    fn past_the_cap_the_oldest_chunk_goes_file_and_all() {
        let d = Dir::init();
        let mut s = open(&d, identity(6, "m"), 2 * CHUNK_BYTES, false);
        let first = ids(1000, 8);
        s.read_prompt(&first, 0);
        let bulk = ids(rr::CHUNK_TOKENS as usize * 2 + 1000, 9);
        s.read_prompt(&bulk, 0);
        assert_eq!(s.shared.lock().record.chunks_len(), 2);
        assert_eq!(s.shared.lock().record.longest(&first[..20]).len, 0);
        assert!(!Path::new(&d.path).join("0000000000000000.ids").exists());
        assert_eq!(s.shared.lock().record.longest(&bulk[..bulk.len() - 1]).len, rr::MAX_MATCH);
    }

    /// Mirrors `recall_store_test.zig:114`: a torn tail is cut at reload and
    /// writing goes on after it.
    #[test]
    fn a_torn_tail_is_cut_at_reload_and_writing_goes_on() {
        let d = Dir::init();
        let a = ids(100, 6);
        {
            let mut s = open(&d, identity(5, "m"), 64 << 20, false);
            s.read_prompt(&a, 0);
        }
        let path = Path::new(&d.path).join("0000000000000000.ids");
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            let torn = [7u32, 8, 9]; // a segment whose mark never landed
            let bytes: Vec<u8> = torn.iter().flat_map(|t| t.to_ne_bytes()).collect();
            f.write_all(&bytes).unwrap();
        }
        let b = ids(80, 7);
        {
            let s = open(&d, identity(5, "m"), 64 << 20, false);
            assert_eq!(s.shared.lock().record.held(), 101);
            drop(s);
            let mut s = open(&d, identity(5, "m"), 64 << 20, false);
            s.read_prompt(&b, 0);
        }
        let s = open(&d, identity(5, "m"), 64 << 20, false);
        assert_eq!(s.shared.lock().record.held(), 101 + 81);
        assert!(s.shared.lock().record.longest(&b[..40]).len > 0);
    }

    /// Mirrors `recall_store_test.zig:171`: read-only writes nothing and
    /// cannot empty; a second writer reads; empty starts over.
    #[test]
    fn read_only_writes_nothing_and_cannot_empty_a_second_writer_reads_and_empty_starts_over() {
        let d = Dir::init();
        let a = ids(100, 10);
        let w = open(&d, identity(7, "m"), 64 << 20, false);
        let mut w = w;
        w.read_prompt(&a, 0);
        // the lock is held: it reads only
        let mut second = open(&d, identity(7, "m"), 64 << 20, false);
        assert!(!second.writes);
        second.read_prompt(&a, 0);
        assert_eq!(second.added, 0);
        drop(second);
        drop(w);
        let mut r = open(&d, identity(7, "m"), 64 << 20, true);
        let b = ids(100, 11);
        r.read_prompt(&b, 0);
        assert_eq!(r.added, 0);
        assert_eq!(r.empty(), Err(EmptyError::ReadOnly));
        drop(r);
        let reloaded;
        {
            let mut e = open(&d, identity(7, "m"), 64 << 20, false);
            reloaded = e.shared.lock().record.held();
            e.empty().unwrap();
            assert_eq!(e.shared.lock().record.held(), 0);
            e.read_prompt(&b, 0);
        }
        assert_eq!(reloaded, 101);
        let after = open(&d, identity(7, "m"), 64 << 20, false);
        assert_eq!(after.shared.lock().record.held(), 101);
        assert!(after.shared.lock().record.longest(&b[..30]).len > 0);
        assert_eq!(after.shared.lock().record.longest(&a[..30]).len, 0);
    }
}
