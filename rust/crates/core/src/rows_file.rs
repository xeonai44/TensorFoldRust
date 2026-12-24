//! The rows file formats and the shared file IO the paged stores keep.
//!
//! Port of `zig/src/core/rows_file.zig` (440 lines): the latency history
//! first; the file records and the writer follow.

/// The file's magic: "TFRB".
pub const MAGIC: u32 = 0x4252_4654;
/// The file format's version.
pub const VERSION: u32 = 1;
/// Offsets, lengths and buffers of uncached reads align to this (a Mac's VM
/// page; Linux O_DIRECT needs 4 KiB of it).
pub const ALIGNMENT: usize = 16384;

/// What a file holds: a row block, or a state's tokens.
///
/// Upstream: `rows_file.zig:15  pub const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Kind {
    #[default]
    Block,
    State,
}

impl Kind {
    /// Its wire value (block 1, state 2).
    pub fn code(self) -> u32 {
        match self {
            Kind::Block => 1,
            Kind::State => 2,
        }
    }

    /// The kind of a wire value (anything else: a block).
    pub fn of(code: u32) -> Kind {
        if code == 2 { Kind::State } else { Kind::Block }
    }
}

/// Every file's last 96 bytes: what it is, its sizes and hashes, its name and
/// (a state) its position.
///
/// Upstream: `rows_file.zig:17  pub const Trailer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Trailer {
    pub magic: u32,
    pub version: u32,
    pub kind: u32,
    pub flags: u32,
    pub payload: u64,
    pub payload_hash: u64,
    pub meta: u64,
    pub meta_hash: u64,
    pub name: crate::rows_chain::Name,
    pub at: u32,
    pub block: u32,
    pub reserved: u64,
}

impl Default for Trailer {
    fn default() -> Trailer {
        Trailer {
            magic: MAGIC,
            version: VERSION,
            kind: 0,
            flags: 0,
            payload: 0,
            payload_hash: 0,
            meta: 0,
            meta_hash: 0,
            name: [0; 32],
            at: 0,
            block: 0,
            reserved: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Trailer>() == 96);

/// A file's path: `dir`/`stem``ext` (and `.part` while it is written).
///
/// Upstream: `rows_file.zig:42  pub fn path` (the caller's buffer is the
/// port's owned string).
pub fn path(dir: &str, stem: &str, ext: &str, part: bool) -> String {
    format!("{dir}/{stem}{ext}{}", if part { ".part" } else { "" })
}

impl Trailer {
    /// The trailer's 96 wire bytes: native-endian fields in declaration order
    /// (upstream writes the `extern struct`'s memory).
    ///
    /// Upstream: `rows_file.zig:171  put(w.io, w.fd, std.mem.asBytes(&trailer))`.
    pub fn to_bytes(&self) -> [u8; 96] {
        let mut out = [0u8; 96];
        let mut at = 0;
        for part in [
            &self.magic.to_ne_bytes()[..],
            &self.version.to_ne_bytes(),
            &self.kind.to_ne_bytes(),
            &self.flags.to_ne_bytes(),
            &self.payload.to_ne_bytes(),
            &self.payload_hash.to_ne_bytes(),
            &self.meta.to_ne_bytes(),
            &self.meta_hash.to_ne_bytes(),
            &self.name,
            &self.at.to_ne_bytes(),
            &self.block.to_ne_bytes(),
            &self.reserved.to_ne_bytes(),
        ] {
            out[at..at + part.len()].copy_from_slice(part);
            at += part.len();
        }
        out
    }
}

impl Trailer {
    /// The trailer's 96 wire bytes read back (native-endian fields in
    /// declaration order).
    pub fn from_bytes(b: &[u8; 96]) -> Trailer {
        Trailer {
            magic: u32::from_ne_bytes(b[0..4].try_into().unwrap()),
            version: u32::from_ne_bytes(b[4..8].try_into().unwrap()),
            kind: u32::from_ne_bytes(b[8..12].try_into().unwrap()),
            flags: u32::from_ne_bytes(b[12..16].try_into().unwrap()),
            payload: u64::from_ne_bytes(b[16..24].try_into().unwrap()),
            payload_hash: u64::from_ne_bytes(b[24..32].try_into().unwrap()),
            meta: u64::from_ne_bytes(b[32..40].try_into().unwrap()),
            meta_hash: u64::from_ne_bytes(b[40..48].try_into().unwrap()),
            name: b[48..80].try_into().unwrap(),
            at: u32::from_ne_bytes(b[80..84].try_into().unwrap()),
            block: u32::from_ne_bytes(b[84..88].try_into().unwrap()),
            reserved: u64::from_ne_bytes(b[88..96].try_into().unwrap()),
        }
    }
}

/// A file's write hook: writes a chunk to `file`, returning the bytes written
/// (short writes continue the loop; zero is `RowsWrite`) or its own error.
pub type WriteHook =
    std::sync::Arc<dyn Fn(&mut std::fs::File, &[u8]) -> std::io::Result<usize> + Send + Sync>;

/// A file's sync hook, replacing `File::sync_all`.
pub type SyncHook =
    std::sync::Arc<dyn Fn(&std::fs::File) -> std::io::Result<()> + Send + Sync>;

/// The file IO's counters: last and smoothed read/write milliseconds, their
/// histograms, and the wall-clock time of the last of each.
///
/// Upstream: `rows_file.zig:72  pub const IO` (its write/sync function
/// pointers and ctx are the optional hooks here; `None` is `std::fs`,
/// ADR-077).
#[derive(Clone, Default)]
pub struct IO {
    pub read_ms_last: f64,
    pub read_ms_ema: f64,
    pub write_ms_last: f64,
    pub write_ms_ema: f64,
    pub read_lat: Latency,
    pub write_lat: Latency,
    /// Wall-clock ms since the epoch of the last read/write (0: none).
    pub last_read_ms: i64,
    pub last_write_ms: i64,
    /// Tests supply per-store filesystem faults without a process-wide hook.
    pub write: Option<WriteHook>,
    pub sync: Option<SyncHook>,
}

impl std::fmt::Debug for IO {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IO")
            .field("read_ms_last", &self.read_ms_last)
            .field("read_ms_ema", &self.read_ms_ema)
            .field("write_ms_last", &self.write_ms_last)
            .field("write_ms_ema", &self.write_ms_ema)
            .field("read_lat", &self.read_lat)
            .field("write_lat", &self.write_lat)
            .field("last_read_ms", &self.last_read_ms)
            .field("last_write_ms", &self.last_write_ms)
            .field("write", &self.write.is_some())
            .field("sync", &self.sync.is_some())
            .finish()
    }
}

impl PartialEq for IO {
    fn eq(&self, other: &Self) -> bool {
        let hook_eq = |a: &Option<WriteHook>, b: &Option<WriteHook>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            _ => false,
        };
        let sync_eq = |a: &Option<SyncHook>, b: &Option<SyncHook>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            _ => false,
        };
        self.read_ms_last == other.read_ms_last
            && self.read_ms_ema == other.read_ms_ema
            && self.write_ms_last == other.write_ms_last
            && self.write_ms_ema == other.write_ms_ema
            && self.read_lat == other.read_lat
            && self.write_lat == other.write_lat
            && self.last_read_ms == other.last_read_ms
            && self.last_write_ms == other.last_write_ms
            && hook_eq(&self.write, &other.write)
            && sync_eq(&self.sync, &other.sync)
    }
}

impl IO {
    /// `bytes` written whole, through the write hook when one is set; short
    /// writes continue the loop and a zero write is `RowsWrite`.
    ///
    /// Upstream: `rows_file.zig:189  fn put`.
    pub fn write_all(&self, file: &mut std::fs::File, bytes: &[u8]) -> std::io::Result<()> {
        let Some(hook) = &self.write else {
            use std::io::Write;
            return file.write_all(bytes);
        };
        let mut done = 0usize;
        while done < bytes.len() {
            let n = std::cmp::min(bytes.len() - done, 1 << 30);
            let wrote = hook(file, &bytes[done..done + n])?;
            if wrote == 0 || wrote > n {
                return Err(std::io::Error::other("RowsWrite"));
            }
            done += wrote;
        }
        Ok(())
    }

    /// `file` synced, through the sync hook when one is set.
    pub fn sync(&self, file: &std::fs::File) -> std::io::Result<()> {
        match &self.sync {
            Some(hook) => hook(file),
            None => file.sync_all(),
        }
    }
}

/// `bytes` written whole through the default file IO.
///
/// Upstream: `rows_file.zig:189  fn put`.
pub fn put(file: &mut std::fs::File, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    file.write_all(bytes)
}

/// `dest` read whole at `at`.
///
/// Upstream: `rows_file.zig:198  fn get`.
pub fn get(file: &std::fs::File, dest: &mut [u8], at: u64) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0;
        while done < dest.len() {
            match file.read_at(&mut dest[done..], at + done as u64) {
                Ok(0) => return false,
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        true
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone().unwrap();
        if f.seek(SeekFrom::Start(at)).is_err() {
            return false;
        }
        f.read_exact(dest).is_ok()
    }
}

/// Why an opened file refused.
///
/// Upstream: `rows_file.zig:221  error{ RowsMissing, RowsRead }` and the
/// payload checks' `RowsStage`/`RowsHash`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// The file is not there.
    Missing,
    /// Its trailer or bytes do not check.
    Read,
    /// The staging buffer is too small.
    Stage,
    /// Its payload or metadata hash differs.
    Hash,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReadError::Missing => "RowsMissing",
            ReadError::Read => "RowsRead",
            ReadError::Stage => "RowsStage",
            ReadError::Hash => "RowsHash",
        })
    }
}

impl std::error::Error for ReadError {}

/// A file opened for reading, its trailer checked.
///
/// Upstream: `rows_file.zig:210  pub const Opened` (the descriptor is the port's
/// `File`, closed when it drops).
pub struct Opened {
    pub file: std::fs::File,
    pub trailer: Trailer,
}

/// `file` opened, its trailer read and checked against its size, kind and
/// (when given) its name.
///
/// Upstream: `rows_file.zig:221  pub fn open`.
pub fn open(file: &str, kind: Kind, name: Option<crate::rows_chain::Name>) -> Result<Opened, ReadError> {
    let f = open_options(file).map_err(|_| ReadError::Missing)?;
    let end = f.metadata().map_err(|_| ReadError::Read)?.len();
    if end < 96 {
        return Err(ReadError::Read);
    }
    let mut raw = [0u8; 96];
    if !get(&f, &mut raw, end - 96) {
        return Err(ReadError::Read);
    }
    let t = Trailer::from_bytes(&raw);
    if t.magic != MAGIC || t.version != VERSION || t.kind != kind.code() {
        return Err(ReadError::Read);
    }
    // the two sizes are the file's own bytes: a pair that wraps past 2^64 names no file of the store
    let sizes = t.payload.checked_add(t.meta).ok_or(ReadError::Read)?;
    if sizes != end - 96 {
        return Err(ReadError::Read);
    }
    if let Some(want) = name
        && want != t.name
    {
        return Err(ReadError::Read);
    }
    Ok(Opened { file: f, trailer: t })
}

/// A file read-only, no link followed.
fn open_options(path: &str) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_NOFOLLOW);
    }
    o.open(path)
}

impl Opened {
    /// The payload into `into`, checked against its hash; the bytes are its
    /// first `payload`.
    ///
    /// Upstream: `rows_file.zig:247  pub fn payload`.
    pub fn payload<'a>(&self, into: &'a mut [u8]) -> Result<&'a [u8], ReadError> {
        let n = self.trailer.payload as usize;
        let span = n.next_multiple_of(ALIGNMENT);
        if span > into.len() {
            return Err(ReadError::Stage);
        }
        if !get(&self.file, &mut into[..n], 0) {
            return Err(ReadError::Read);
        }
        let mut h = crate::wyhash::Wyhash::init(0);
        h.update(&into[..n]);
        if h.final_() != self.trailer.payload_hash {
            return Err(ReadError::Hash);
        }
        Ok(&into[..n])
    }

    /// The metadata (a state's tokens, spans and starts) into owned memory,
    /// checked against its hash.
    ///
    /// Upstream: `rows_file.zig:266  pub fn meta`.
    pub fn meta(&self) -> Result<Vec<u8>, ReadError> {
        let mut m = vec![0u8; self.trailer.meta as usize];
        if !read_unaligned(&self.file, &mut m, self.trailer.payload) {
            return Err(ReadError::Read);
        }
        let mut h = crate::wyhash::Wyhash::init(1);
        h.update(&m);
        if h.final_() != self.trailer.meta_hash {
            return Err(ReadError::Hash);
        }
        Ok(m)
    }
}

/// `dest.len` bytes at `at` of `file` (upstream's aligned bounce buffer is for
/// O_DIRECT, which the port does not take, ADR-077).
///
/// Upstream: `rows_file.zig:277  fn readUnaligned`.
fn read_unaligned(file: &std::fs::File, dest: &mut [u8], at: u64) -> bool {
    get(file, dest, at)
}

/// A staging buffer that holds `bytes` read in aligned spans.
///
/// Upstream: `rows_file.zig:300  pub fn stage`.
pub fn stage(bytes: u64) -> Vec<u8> {
    vec![0u8; bytes.max(1).next_multiple_of(ALIGNMENT as u64) as usize]
}

/// One file written front to back through a `.part` name (0600), renamed into
/// place last.
///
/// Upstream: `rows_file.zig:100  pub const Writer` (the page-cache advice is
/// not the port's; `std::fs` has no F_NOCACHE, ADR-077).
pub struct Writer {
    file: Option<std::fs::File>,
    tmp: String,
    dest: String,
    hash: crate::wyhash::Wyhash,
    payload: u64,
    pub io: IO,
    pub drop_cache: bool,
}

impl Writer {
    /// A writer for `dir/stem.ext`, its private `.part` open (created or
    /// truncated).
    ///
    /// Upstream: `rows_file.zig:111  pub fn open`.
    pub fn open(dir: &str, stem: &str, ext: &str) -> std::io::Result<Writer> {
        let tmp = path(dir, stem, ext, true);
        let dest = path(dir, stem, ext, false);
        let file = open_private(&tmp, false)?;
        Ok(Writer { file: Some(file), tmp, dest, hash: crate::wyhash::Wyhash::init(0), payload: 0, io: IO::default(), drop_cache: true })
    }

    /// A private temporary name remains safe if a timed-out writer outlives
    /// its store.
    ///
    /// Upstream: `rows_file.zig:123  pub fn openUnique`.
    pub fn open_unique(dir: &str, stem: &str, ext: &str, nonce: u64) -> std::io::Result<Writer> {
        let dest = path(dir, stem, ext, false);
        let tmp = format!("{dest}.{nonce:x}.part");
        let file = open_private(&tmp, true)?;
        Ok(Writer { file: Some(file), tmp, dest, hash: crate::wyhash::Wyhash::init(0), payload: 0, io: IO::default(), drop_cache: true })
    }

    /// The `.part` path.
    pub fn tmp_path(&self) -> &str {
        &self.tmp
    }

    /// Payload bytes, appended.
    ///
    /// Upstream: `rows_file.zig:140  pub fn append`.
    pub fn append(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.hash.update(bytes);
        let file = self.file.as_mut().expect("an open writer");
        self.io.write_all(file, bytes)?;
        self.payload += bytes.len() as u64;
        Ok(())
    }

    /// The metadata pieces and the trailer, then (a state) fsync, then the
    /// rename that makes it a file of the store.
    ///
    /// Upstream: `rows_file.zig:147  pub fn finish`.
    pub fn finish(&mut self, t: Trailer, pieces: &[&[u8]], sync: bool) -> std::io::Result<u64> {
        let bytes = self.seal(t, pieces, sync)?;
        self.publish()?;
        Ok(bytes)
    }

    /// The complete file is closed after its requested sync, still under its
    /// private temporary name.
    ///
    /// Upstream: `rows_file.zig:154  pub fn seal`.
    pub fn seal(&mut self, t: Trailer, pieces: &[&[u8]], sync: bool) -> std::io::Result<u64> {
        let mut trailer = t;
        trailer.payload = self.payload;
        trailer.payload_hash = self.hash.final_();
        let mut mh = crate::wyhash::Wyhash::init(1);
        for m in pieces {
            mh.update(m);
            let file = self.file.as_mut().expect("an open writer");
            self.io.write_all(file, m)?;
            trailer.meta += m.len() as u64;
        }
        trailer.meta_hash = mh.final_();
        {
            let file = self.file.as_mut().expect("an open writer");
            self.io.write_all(file, &trailer.to_bytes())?;
        }
        let file = self.file.take().expect("an open writer");
        if sync {
            self.io.sync(&file)?;
        }
        drop(file);
        Ok(trailer.payload + trailer.meta + 96)
    }

    /// A sealed file made visible; the owner must check its generation first.
    ///
    /// Upstream: `rows_file.zig:177  pub fn publish`.
    pub fn publish(&mut self) -> std::io::Result<()> {
        std::fs::rename(&self.tmp, &self.dest)
    }

    /// A write given up: the `.part` file goes.
    ///
    /// Upstream: `rows_file.zig:182  pub fn abort`.
    pub fn abort(&mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.tmp);
    }
}

/// A new or truncated private file (0600), no link followed.
fn open_private(path: &str, unique: bool) -> std::io::Result<std::fs::File> {
    use std::fs::OpenOptions;
    let mut o = OpenOptions::new();
    o.write(true).create(true);
    if unique {
        o.create_new(true);
    } else {
        o.truncate(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    o.open(path)
}

/// The bucket edges, in milliseconds.
pub const LATENCY_EDGES: [f64; 12] =
    [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0];

/// A fixed-bucket latency histogram in milliseconds: the bucket edge a
/// percentile reports.
///
/// Upstream: `rows_file.zig:46  pub const Latency`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Latency {
    /// One more than the edges: the top bucket is past the last edge.
    pub counts: [u64; LATENCY_EDGES.len() + 1],
    pub n: u64,
}

impl Latency {
    /// One observation, in milliseconds.
    ///
    /// Upstream: `rows_file.zig:51  pub fn observe`.
    pub fn observe(&mut self, ms: f64) {
        self.n += 1;
        for (i, edge) in LATENCY_EDGES.iter().enumerate() {
            if ms <= *edge {
                self.counts[i] += 1;
                return;
            }
        }
        self.counts[LATENCY_EDGES.len()] += 1;
    }

    /// The edge of the bucket `p` of the observations fall under (0: none
    /// yet, past the top edge: the top edge).
    ///
    /// Upstream: `rows_file.zig:59  pub fn percentile`.
    pub fn percentile(&self, p: f64) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let half = self.n as f64 * p;
        let mut seen: f64 = 0.0;
        for (edge, count) in LATENCY_EDGES.iter().zip(&self.counts) {
            seen += *count as f64;
            if seen >= half {
                return *edge;
            }
        }
        LATENCY_EDGES[LATENCY_EDGES.len() - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A written file reads back, and a flipped byte, a cut tail or another
    /// name is refused.
    #[test]
    fn a_written_file_reads_back_and_a_bad_one_is_refused() {
        let dir = std::env::temp_dir().join(format!("tf-rows-read-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy();
        let payload = [1u8, 2, 3, 4, 5];
        let meta = [9u8, 8, 7];
        let mut name = [0u8; 32];
        name[..8].copy_from_slice(b"the-name");
        {
            let mut w = Writer::open(&d, "a", ".st").unwrap();
            w.append(&payload).unwrap();
            let t = Trailer { kind: Kind::State.code(), name, ..Trailer::default() };
            w.finish(t, &[&meta], false).unwrap();
        }
        let p = dir.join("a.st");
        let path = p.to_str().unwrap();
        let o = open(path, Kind::State, Some(name)).unwrap();
        let mut into = stage(o.trailer.payload);
        assert_eq!(o.payload(&mut into).unwrap(), &payload[..]);
        assert_eq!(o.meta().unwrap(), meta.to_vec());
        // another name is refused
        let mut other = [0u8; 32];
        other[..5].copy_from_slice(b"other");
        assert_eq!(open(path, Kind::State, Some(other)).err().unwrap(), ReadError::Read);
        // a flipped payload byte
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&p, &bytes).unwrap();
        let o = open(path, Kind::State, None).unwrap();
        let mut into = stage(o.trailer.payload);
        assert_eq!(o.payload(&mut into).unwrap_err(), ReadError::Hash);
        // a cut tail
        std::fs::write(&p, &bytes[..bytes.len() - 1]).unwrap();
        assert_eq!(open(path, Kind::State, None).err().unwrap(), ReadError::Read);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A finished write is its payload, metadata and trailer, renamed into
    /// place; an aborted one leaves nothing.
    #[test]
    fn a_writer_seals_and_publishes_or_aborts() {
        let dir = std::env::temp_dir().join(format!("tf-rows-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy();
        let mut w = Writer::open(&d, "0123", ".st").unwrap();
        w.append(&[1, 2, 3]).unwrap();
        let t = Trailer { kind: Kind::State.code(), at: 7, ..Trailer::default() };
        let bytes = w.finish(t, &[&[9, 9]], false).unwrap();
        assert_eq!(bytes, 3 + 2 + 96);
        let got = std::fs::read(dir.join("0123.st")).unwrap();
        assert_eq!(&got[..5], &[1, 2, 3, 9, 9]);
        assert_eq!(&got[5..8], &t.to_bytes()[..3]); // the trailer's magic
        assert!(!dir.join("0123.st.part").exists());
        let mut w = Writer::open(&d, "0456", ".st").unwrap();
        w.append(&[1]).unwrap();
        w.abort();
        assert!(!dir.join("0456.st").exists() && !dir.join("0456.st.part").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The path joins the directory, stem and extension, `.part` while a
    /// file is written.
    #[test]
    fn the_path_joins_the_directory_stem_and_extension() {
        assert_eq!(path("d", "0123", ".st", false), "d/0123.st");
        assert_eq!(path("d", "0123", ".st", true), "d/0123.st.part");
    }

    /// The trailer is the format's 96 bytes with its magic and version.
    #[test]
    fn the_trailer_is_its_ninety_six_bytes() {
        let t = Trailer::default();
        assert_eq!((t.magic, t.version), (MAGIC, VERSION));
        assert_eq!(std::mem::size_of::<Trailer>(), 96);
        assert_eq!((Kind::Block.code(), Kind::State.code()), (1, 2));
        assert_eq!(Kind::of(2), Kind::State);
        assert_eq!(Kind::of(9), Kind::Block);
    }

    /// An observation lands in its edge's bucket, a percentile reports that
    /// edge, and no observations reads zero.
    #[test]
    fn the_latency_history_buckets_and_reports_edges() {
        let mut l = Latency::default();
        assert_eq!(l.percentile(0.5), 0.0);
        for ms in [0.5, 3.0, 7.0, 120.0] {
            l.observe(ms);
        }
        assert_eq!(l.n, 4);
        assert_eq!(l.counts[0], 1); // 0.5
        assert_eq!(l.counts[2], 1); // 3
        assert_eq!(l.counts[3], 1); // 7
        assert_eq!(l.counts[7], 1); // 120
        assert_eq!(l.percentile(0.5), 5.0);
        assert_eq!(l.percentile(0.95), 250.0);
        // past the top edge, the top edge is the answer
        let mut top = Latency::default();
        top.observe(9000.0);
        assert_eq!(top.percentile(1.0), 5000.0);
    }

    /// A writer's write hook sees short writes continued, a zero write as
    /// `RowsWrite`, and its errors preserved; the sync hook replaces fsync.
    #[test]
    fn the_writer_hooks_short_writes_faults_and_sync() {
        use std::io::Write;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = std::env::temp_dir().join(format!("tf-rows-hooks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy();
        // a short write hook two bytes at a time still writes the whole file
        let mut w = Writer::open(&d, "short", ".blk").unwrap();
        w.io.write = Some(Arc::new(|file: &mut std::fs::File, bytes: &[u8]| {
            let n = bytes.len().min(2);
            file.write(&bytes[..n])
        }));
        w.append(&[1, 2, 3, 4, 5]).unwrap();
        w.finish(Trailer::default(), &[&[9, 9]], false).unwrap();
        let got = std::fs::read(dir.join("short.blk")).unwrap();
        assert_eq!(&got[..7], &[1, 2, 3, 4, 5, 9, 9]);
        assert_eq!(got.len(), 7 + 96);

        // an injected error keeps its message; zero writes become RowsWrite
        let mut w = Writer::open(&d, "full", ".blk").unwrap();
        w.io.write = Some(Arc::new(|_: &mut std::fs::File, _: &[u8]| {
            Err(std::io::Error::other("NoSpaceLeft"))
        }));
        assert_eq!(w.append(&[1]).unwrap_err().to_string(), "NoSpaceLeft");
        w.abort();
        let mut w = Writer::open(&d, "zero", ".blk").unwrap();
        w.io.write = Some(Arc::new(|_: &mut std::fs::File, _: &[u8]| Ok(0)));
        assert_eq!(w.append(&[1]).unwrap_err().to_string(), "RowsWrite");
        w.abort();

        // the sync hook runs instead of fsync and its error is returned
        let syncs = Arc::new(AtomicUsize::new(0));
        let seen = syncs.clone();
        let mut w = Writer::open(&d, "sync", ".st").unwrap();
        w.io.sync = Some(Arc::new(move |_: &std::fs::File| {
            seen.fetch_add(1, Ordering::Relaxed);
            Err(std::io::Error::other("SyncFailed"))
        }));
        assert_eq!(
            w.seal(Trailer::default(), &[], true).unwrap_err().to_string(),
            "SyncFailed"
        );
        assert_eq!(syncs.load(Ordering::Relaxed), 1);
        w.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
