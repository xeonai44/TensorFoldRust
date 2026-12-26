//! Prepared weight folders (TF_DSV41_PREPARED, _WRITE, _VERIFY): built layer
//! images cached on disk for a fast boot.
//!
//! Port of `zig/src/families/deepseek_v41/prepared.zig` (458 lines) and its
//! four host tests. The cache key hashes this port's builder sources with
//! `include_bytes!` instead of Zig's `@embedFile` set; the page cache hint
//! (`willNeed`, Linux `fadvise`) is skipped as a platform-only optimization.

use sha2::{Digest as _, Sha256};

use crate::named::{Builder, Kind, Named};
use crate::pack::Pack;
use crate::partition;

pub const MAGIC: &[u8; 8] = b"TFDSV41P";
pub const VERSION: u32 = 2;
pub const PAGE: u64 = 4096;

/// What the images depend on besides the pack's bytes
/// (`prepared.zig:12  pub const Key`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub rank: u32,
    pub world: u32,
    pub o_groups: u32,
    pub blocks: Vec<u32>,
    pub dspark: bool,
}

/// The builders' source fingerprint (replaces Zig's `@embedFile` list).
const SOURCES: &[&[u8]] = &[
    include_bytes!("named.rs"),
    include_bytes!("plan.rs"),
    include_bytes!("partition.rs"),
    include_bytes!("stage.rs"),
    include_bytes!("pack.rs"),
    include_bytes!("projection.rs"),
    include_bytes!("names.rs"),
];

/// `prepared.zig:28  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u32,
    pub misses: u32,
    pub written: u32,
    pub read_bytes: u64,
    pub read_ns: u64,
    pub write_ns: u64,
}

/// The cache's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadEntry,
    BadMagic,
    BadVersion,
    Truncated,
    DigestMismatch,
    CheckpointChanged,
    ShortRead,
    FileNotFound,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadEntry => "BadEntry",
            Error::BadMagic => "BadMagic",
            Error::BadVersion => "BadVersion",
            Error::Truncated => "Truncated",
            Error::DigestMismatch => "DigestMismatch",
            Error::CheckpointChanged => "CheckpointChanged",
            Error::ShortRead => "ShortRead",
            Error::FileNotFound => "FileNotFound",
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

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::FileNotFound
        } else {
            Error::Io
        }
    }
}

/// Upstream: `prepared.zig:31  pub const Cache`.
#[derive(Debug)]
pub struct Cache {
    /// `<dir>/<key>/rank<r>`
    pub root: std::path::PathBuf,
    pub write: bool,
    pub verify: bool,
    /// the pack's content identity the key holds
    pub pack_digest: [u8; 32],
    pub stats: Stats,
}

impl Cache {
    /// The cache TF_DSV41_PREPARED names, or `None` when unset
    /// (`prepared.zig:47  pub fn fromEnv`).
    ///
    /// # Errors
    /// [`Error::Io`] or a digest refusal.
    pub fn from_env(p: &Pack, key: &Key) -> Result<Option<Cache>, Error> {
        let dir = match std::env::var("TF_DSV41_PREPARED") {
            Ok(v) if !v.is_empty() => v,
            _ => return Ok(None),
        };
        let write = std::env::var("TF_DSV41_PREPARED_WRITE").is_ok_and(|v| v == "1" || v == "true");
        let verify = std::env::var("TF_DSV41_PREPARED_VERIFY").is_ok_and(|v| v == "1" || v == "true");
        let digest = pack_digest(p)?;
        Ok(Some(Cache::open(
            std::path::Path::new(&dir),
            digest,
            key,
            write,
            verify,
        )?))
    }

    /// Upstream: `prepared.zig:53  pub fn open`.
    ///
    /// # Errors
    /// [`Error::Io`] when creating the cache root fails; partition refusal is
    /// mapped to [`Error::BadEntry`].
    pub fn open(
        dir: &std::path::Path,
        pack_digest: [u8; 32],
        key: &Key,
        write: bool,
        verify: bool,
    ) -> Result<Cache, Error> {
        let mut h = Sha256::new();
        h.update(MAGIC);
        h.update(VERSION.to_le_bytes());
        for s in SOURCES {
            h.update(s);
        }
        h.update(pack_digest);
        // canon's split is outside `sources`, so the key holds its result
        let own = partition::output_groups(key.o_groups, key.rank as usize, key.world as usize)
            .map_err(|_| Error::BadEntry)?;
        let mut words = Vec::with_capacity(7 + key.blocks.len());
        words.extend_from_slice(&[
            key.rank,
            key.world,
            key.o_groups,
            u32::from(key.dspark),
            key.blocks.len() as u32,
            own.lo,
            own.len,
        ]);
        for w in &words {
            h.update(w.to_le_bytes());
        }
        for b in &key.blocks {
            h.update(b.to_le_bytes());
        }
        let d: [u8; 32] = h.finalize().into();
        let mut hex = String::with_capacity(64);
        for b in d {
            hex.push_str(&format!("{b:02x}"));
        }
        let root = dir.join(&hex).join(format!("rank{}", key.rank));
        if write {
            std::fs::create_dir_all(&root)?;
        }
        Ok(Cache {
            root,
            write,
            verify,
            pack_digest,
            stats: Stats::default(),
        })
    }

    fn path(&self, tag: &str, suffix: &str) -> std::path::PathBuf {
        self.root.join(format!("{tag}.bin{suffix}"))
    }

    /// Asks the kernel to read `<tag>.bin` ahead (`POSIX_FADV_WILLNEED`); a
    /// missing file is ignored, nothing waits. Skipped in the safe port (a
    /// Linux platform hint only).
    pub fn will_need(&self, _tag: &str) {}

    /// Fills `b` from `<tag>.bin`: `true` when read, `false` when there is no
    /// usable file (`b` is then untouched) (`prepared.zig:92  pub fn get`).
    ///
    /// # Errors
    /// Never fails in practice; the signature keeps upstream's `!bool`.
    pub fn get(
        &mut self,
        b: &mut Builder<'_>,
        tag: &str,
        expected: &[Named],
    ) -> Result<bool, Error> {
        let t0 = std::time::Instant::now();
        let path = self.path(tag, "");
        let bytes = match std::fs::read(&path) {
            Ok(x) => x,
            Err(_) => {
                self.stats.misses += 1;
                return Ok(false);
            }
        };
        match read_into(b, &bytes, self.verify, expected) {
            Ok(got) => {
                self.stats.hits += 1;
                self.stats.read_bytes += got;
                self.stats.read_ns += t0.elapsed().as_nanos() as u64;
                Ok(true)
            }
            Err(_) => {
                self.stats.misses += 1;
                Ok(false)
            }
        }
    }

    /// Writes `<tag>.bin` from `b` when writing is on and the file is missing
    /// (`prepared.zig:116  pub fn put`).
    ///
    /// # Errors
    /// [`Error::Io`], [`Error::BadEntry`] or [`Error::Truncated`].
    pub fn put(&mut self, b: &Builder<'_>, tag: &str) -> Result<(), Error> {
        if !self.write {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let final_path = self.path(tag, "");
        let tmp_path = self.path(tag, ".tmp");
        let bytes = encode_out(b)?;
        std::fs::write(&tmp_path, &bytes)?;
        std::fs::rename(&tmp_path, &final_path)?;
        self.stats.written += 1;
        self.stats.write_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Test helper mirroring upstream's direct `c.path(&buf, tag, "")`.
    #[cfg(test)]
    fn file_path(&self, tag: &str, suffix: &str) -> std::path::PathBuf {
        self.path(tag, suffix)
    }
}

/// Content identity includes shard names, lengths, headers and all tensor
/// bytes. Stat equality is insufficient (`prepared.zig:140  pub fn packDigest`).
///
/// # Errors
/// [`Error::FileNotFound`], [`Error::ShortRead`], [`Error::CheckpointChanged`]
/// or [`Error::Io`].
pub fn pack_digest(p: &Pack) -> Result<[u8; 32], Error> {
    use std::os::unix::fs::FileExt;
    let mut h = Sha256::new();
    let mut chunk = [0u8; 65536];
    for name in &p.files {
        let dir = p.dir.as_deref().ok_or(Error::FileNotFound)?;
        let path = dir.join(name);
        let file = std::fs::File::open(&path)?;
        let stat = file.metadata()?;
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(stat.len().to_le_bytes());
        let mut off: u64 = 0;
        while off < stat.len() {
            let want = (chunk.len() as u64).min(stat.len() - off) as usize;
            let mut got = 0usize;
            while got < want {
                let n = file
                    .read_at(&mut chunk[got..want], off + got as u64)
                    .map_err(|_| Error::Io)?;
                if n == 0 {
                    return Err(Error::ShortRead);
                }
                got += n;
            }
            h.update(&chunk[..want]);
            off += want as u64;
        }
        let after = file.metadata()?;
        if after.len() != stat.len() || after.modified().ok() != stat.modified().ok() {
            return Err(Error::CheckpointChanged);
        }
    }
    Ok(h.finalize().into())
}

/// The pack's content digest: an open cache's, else read here
/// (`prepared.zig:176  pub fn packIdentity`).
///
/// # Errors
/// As [`pack_digest`].
pub fn pack_identity(p: &Pack, cache: Option<&Cache>) -> Result<[u8; 32], Error> {
    if let Some(c) = cache {
        return Ok(c.pack_digest);
    }
    pack_digest(p)
}

const ENTRY_SIZE: usize = 88;

fn kind_to_u8(k: Kind) -> u8 {
    match k {
        Kind::F32 => 0,
        Kind::Bf16 => 1,
        Kind::F16 => 2,
        Kind::I16 => 3,
    }
}

fn kind_from_u8(k: u8) -> Option<Kind> {
    match k {
        0 => Some(Kind::F32),
        1 => Some(Kind::Bf16),
        2 => Some(Kind::F16),
        3 => Some(Kind::I16),
        _ => None,
    }
}

fn aligned(n: u64) -> Result<u64, Error> {
    n.checked_add(PAGE - 1)
        .map(|x| x & !(PAGE - 1))
        .ok_or(Error::BadEntry)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

/// `prepared.zig:187  fn writeOut`.
fn encode_out(b: &Builder<'_>) -> Result<Vec<u8>, Error> {
    let mut head = Vec::new();
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&VERSION.to_le_bytes());
    let count = u32::try_from(b.out.len()).map_err(|_| Error::BadEntry)?;
    head.extend_from_slice(&count.to_le_bytes());
    let mut size: u64 = 16;
    for n in &b.out {
        if n.name.len() > u16::MAX as usize {
            return Err(Error::BadEntry);
        }
        size = size
            .checked_add(ENTRY_SIZE as u64)
            .and_then(|x| x.checked_add(n.name.len() as u64))
            .ok_or(Error::BadEntry)?;
    }
    let mut at = aligned(size)?;
    let mut offsets = Vec::with_capacity(b.out.len());
    for n in &b.out {
        let mut e = [0u8; ENTRY_SIZE];
        e[0] = kind_to_u8(n.kind);
        e[1] = n.rank;
        e[2..4].copy_from_slice(&(n.name.len() as u16).to_le_bytes());
        // pad 4..8 stays zero
        for (i, d) in n.shape.iter().enumerate() {
            e[8 + 8 * i..16 + 8 * i].copy_from_slice(&(*d as u64).to_le_bytes());
        }
        e[40..48].copy_from_slice(&at.to_le_bytes());
        e[48..56].copy_from_slice(&(n.bytes.len() as u64).to_le_bytes());
        e[56..88].copy_from_slice(&sha256(&n.bytes));
        head.extend_from_slice(&e);
        head.extend_from_slice(n.name.as_bytes());
        offsets.push(at as usize);
        at = aligned(
            at.checked_add(n.bytes.len() as u64)
                .ok_or(Error::BadEntry)?,
        )?;
    }
    let total = offsets
        .last()
        .map(|&o| {
            let n = b.out.len() - 1;
            aligned(o as u64 + b.out[n].bytes.len() as u64)
        })
        .transpose()?
        .unwrap_or_else(|| aligned(size).unwrap_or(16)) as usize;
    let mut out = vec![0u8; total.max(head.len())];
    out[..head.len()].copy_from_slice(&head);
    for (n, &o) in b.out.iter().zip(offsets.iter()) {
        out[o..o + n.bytes.len()].copy_from_slice(&n.bytes);
    }
    Ok(out)
}

/// Reads every tensor of a file into `b` (each into its own buffer); returns
/// payload bytes. On error `b` gets nothing (`prepared.zig:219  fn readInto`).
fn read_into(
    b: &mut Builder<'_>,
    bytes: &[u8],
    verify: bool,
    expected: &[Named],
) -> Result<u64, Error> {
    if bytes.len() < 16 {
        return Err(Error::Truncated);
    }
    if &bytes[0..8] != MAGIC {
        return Err(Error::BadMagic);
    }
    if u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != VERSION {
        return Err(Error::BadVersion);
    }
    let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let total = bytes.len() as u64;
    if count != expected.len()
        || count > 1_000_000
        || total < 16
        || count as u64 > (total - 16) / ((ENTRY_SIZE + 1) as u64)
    {
        return Err(Error::BadEntry);
    }
    let mut got: Vec<Named> = Vec::with_capacity(count);
    let mut off: u64 = 16;
    let mut first_payload: u64 = total;
    let mut payload_end: u64 = 0;
    let mut payload_bytes: u64 = 0;
    for _ in 0..count {
        let e = bytes
            .get(off as usize..off as usize + ENTRY_SIZE)
            .ok_or(Error::Truncated)?;
        let kind_byte = e[0];
        let rank = e[1];
        let name_len = u16::from_le_bytes(e[2..4].try_into().unwrap()) as u64;
        let pad = u32::from_le_bytes(e[4..8].try_into().unwrap());
        let mut shape = [0u64; 4];
        for (i, s) in shape.iter_mut().enumerate() {
            *s = u64::from_le_bytes(e[8 + 8 * i..16 + 8 * i].try_into().unwrap());
        }
        let entry_offset = u64::from_le_bytes(e[40..48].try_into().unwrap());
        let entry_len = u64::from_le_bytes(e[48..56].try_into().unwrap());
        let entry_sha = &e[56..88];
        off = off.checked_add(ENTRY_SIZE as u64).ok_or(Error::BadEntry)?;
        let end = entry_offset.checked_add(entry_len).ok_or(Error::BadEntry)?;
        let name_end = off.checked_add(name_len).ok_or(Error::BadEntry)?;
        if entry_offset < payload_end {
            return Err(Error::BadEntry);
        }
        first_payload = first_payload.min(entry_offset);
        payload_end = end;
        if name_end > first_payload {
            return Err(Error::BadEntry);
        }
        if end > total
            || entry_offset % PAGE != 0
            || name_end > entry_offset
            || name_len == 0
            || rank == 0
            || rank > 4
            || pad != 0
            || kind_from_u8(kind_byte).is_none()
        {
            return Err(Error::BadEntry);
        }
        let mut elements: u64 = 1;
        for d in &shape[..rank as usize] {
            if *d == 0 {
                return Err(Error::BadEntry);
            }
            elements = elements.checked_mul(*d).ok_or(Error::BadEntry)?;
        }
        for d in &shape[rank as usize..] {
            if *d != 1 {
                return Err(Error::BadEntry);
            }
        }
        let item_size: u64 = if kind_byte == kind_to_u8(Kind::F32) { 4 } else { 2 };
        if elements.checked_mul(item_size).ok_or(Error::BadEntry)? != entry_len {
            return Err(Error::BadEntry);
        }
        let name_bytes = bytes
            .get(off as usize..name_end as usize)
            .ok_or(Error::Truncated)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| Error::BadEntry)?
            .to_owned();
        off = name_end;
        let want = &expected[got.len()];
        if name != want.name
            || kind_byte != kind_to_u8(want.kind)
            || rank != want.rank
            || shape
                .iter()
                .zip(want.shape.iter())
                .any(|(s, w)| *s != *w as u64)
        {
            return Err(Error::BadEntry);
        }
        if got.iter().any(|prior| prior.name == name) {
            return Err(Error::BadEntry);
        }
        let data_start = entry_offset as usize;
        let data = bytes
            .get(data_start..data_start + entry_len as usize)
            .ok_or(Error::Truncated)?;
        if verify && sha256(data) != entry_sha {
            return Err(Error::DigestMismatch);
        }
        payload_bytes = payload_bytes.checked_add(entry_len).ok_or(Error::BadEntry)?;
        got.push(Named {
            name,
            kind: kind_from_u8(kind_byte).ok_or(Error::BadEntry)?,
            shape: [
                shape[0] as usize,
                shape[1] as usize,
                shape[2] as usize,
                shape[3] as usize,
            ],
            rank,
            bytes: data.to_vec(),
        });
    }
    b.out.extend(got);
    Ok(payload_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{image, Spec};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-prepared-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `prepared.zig:272  test "a layer's images round-trip through its
    /// prepared file, and another key misses"`.
    #[test]
    fn a_layers_images_round_trip_through_its_prepared_file_and_another_key_misses() {
        let root = tmp_dir("roundtrip");
        let p = Pack::new();
        let key = Key {
            rank: 1,
            world: 2,
            o_groups: 8,
            blocks: vec![0, 1, 2],
            dspark: true,
        };
        let mut c = Cache::open(&root, pack_digest(&p).unwrap(), &key, true, true).unwrap();
        let mut b = Builder::new(&p);
        let sizes = [4096usize, 5000, 16, 2];
        for (i, n) in sizes.iter().enumerate() {
            let mut bytes = vec![0u8; *n];
            for (j, x) in bytes.iter_mut().enumerate() {
                *x = (j.wrapping_mul(31).wrapping_add(i)) as u8;
            }
            let first = n / if i % 4 == 0 { 4 } else { 2 };
            b.out.push(Named {
                name: format!("L1.t{i}.trellis"),
                kind: match i % 4 {
                    0 => Kind::F32,
                    1 => Kind::Bf16,
                    2 => Kind::F16,
                    _ => Kind::I16,
                },
                shape: [first, 1, 1, 1],
                rank: 1,
                bytes,
            });
        }
        let mut miss = Builder::new(&p);
        assert!(!c.get(&mut miss, "L1", &b.out).unwrap());
        c.put(&b, "L1").unwrap();
        let mut back = Builder::new(&p);
        assert!(c.get(&mut back, "L1", &b.out).unwrap());
        assert_eq!(b.out.len(), back.out.len());
        for (x, y) in b.out.iter().zip(back.out.iter()) {
            assert_eq!(x.name, y.name);
            assert_eq!(x.kind, y.kind);
            assert_eq!(x.rank, y.rank);
            assert_eq!(x.shape, y.shape);
            assert_eq!(x.bytes, y.bytes);
            // Note: upstream's aligned 16-byte allocation; a safe `Vec<u8>`
            // carries no such guarantee.
        }
        assert_eq!(1, c.stats.hits);
        // another rank (or blocks, pack, builder source) is another folder
        let other_key = Key {
            rank: 0,
            ..key.clone()
        };
        let mut other =
            Cache::open(&root, pack_digest(&p).unwrap(), &other_key, false, false).unwrap();
        let mut none = Builder::new(&p);
        assert!(!other.get(&mut none, "L1", &b.out).unwrap());
        // a damaged payload is refused with VERIFY and the builder stays empty
        let path = c.file_path("L1", "");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap();
        use std::io::{Seek, SeekFrom, Write};
        file.seek(SeekFrom::Start(PAGE)).unwrap();
        file.write_all(b"x").unwrap();
        drop(file);
        let mut bad = Builder::new(&p);
        assert!(!c.get(&mut bad, "L1", &b.out).unwrap());
        assert_eq!(0, bad.out.len());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Mirrors `prepared.zig:326  test "real cache separates equal-stat
    /// checkpoints by payload and shares identical content"`.
    #[test]
    fn real_cache_separates_equal_stat_checkpoints_by_payload_and_shares_identical_content() {
        let tmp = tmp_dir("payload");
        std::fs::create_dir_all(tmp.join("a")).unwrap();
        std::fs::create_dir_all(tmp.join("b")).unwrap();
        let mut image = image(&[Spec {
            name: "q",
            dtype: "BF16",
            shape: &[1],
            fill: 0,
        }])
        .unwrap();
        std::fs::write(tmp.join("a/model.safetensors"), &image).unwrap();
        let last = image.len() - 1;
        image[last] ^= 1;
        std::fs::write(tmp.join("b/model.safetensors"), &image).unwrap();
        let pa = Pack::open(&tmp.join("a")).unwrap();
        let pb = Pack::open(&tmp.join("b")).unwrap();
        assert_eq!(
            std::fs::metadata(tmp.join("a/model.safetensors"))
                .unwrap()
                .len(),
            std::fs::metadata(tmp.join("b/model.safetensors"))
                .unwrap()
                .len()
        );
        let key = Key {
            rank: 0,
            world: 1,
            o_groups: 1,
            blocks: vec![],
            dspark: false,
        };
        let mut ca = Cache::open(&tmp, pack_digest(&pa).unwrap(), &key, true, true).unwrap();
        let mut cb = Cache::open(&tmp, pack_digest(&pb).unwrap(), &key, true, true).unwrap();
        let mut original = Builder::new(&pa);
        original.out.push(Named {
            name: "q".to_owned(),
            kind: Kind::Bf16,
            shape: [1, 1, 1, 1],
            rank: 1,
            bytes: vec![1, 1],
        });
        ca.put(&original, "L0").unwrap();
        let mut back = Builder::new(&pb);
        assert!(!cb.get(&mut back, "L0", &original.out).unwrap());
        assert_eq!(0, back.out.len());
        image[last] ^= 1;
        std::fs::write(tmp.join("b/model.safetensors"), &image).unwrap();
        let same =
            Cache::open(&tmp, pack_digest(&pb).unwrap(), &key, false, true).unwrap();
        assert_eq!(ca.root, same.root);
        let mut same = same;
        assert!(same.get(&mut back, "L0", &original.out).unwrap());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Mirrors `prepared.zig:379  test "prepared metadata corruption is a clean
    /// miss with no partial publication"`.
    #[test]
    fn prepared_metadata_corruption_is_a_clean_miss_with_no_partial_publication() {
        let root = tmp_dir("corrupt");
        let p = Pack::new();
        let key = Key {
            rank: 0,
            world: 1,
            o_groups: 1,
            blocks: vec![],
            dspark: false,
        };
        let mut c = Cache::open(&root, [1; 32], &key, true, false).unwrap();
        let mut b = Builder::new(&p);
        b.out.push(Named {
            name: "q".to_owned(),
            kind: Kind::Bf16,
            shape: [1, 1, 1, 1],
            rank: 1,
            bytes: vec![7, 7],
        });
        for verify in [false, true] {
            c.verify = verify;
            c.put(&b, "L0").unwrap();
            let mut valid = Builder::new(&p);
            assert!(c.get(&mut valid, "L0", &b.out).unwrap());
            for bad_case in 0..10u32 {
                c.put(&b, "L0").unwrap();
                let path = c.file_path("L0", "");
                let mut bytes = std::fs::read(&path).unwrap();
                let at = 16;
                let mut e = bytes[at..at + ENTRY_SIZE].to_vec();
                match bad_case {
                    0 => e[8..16].copy_from_slice(&5120u64.to_le_bytes()),
                    1 => e[0] = kind_to_u8(Kind::F32),
                    2 => e[40..48].copy_from_slice(&u64::MAX.to_le_bytes()),
                    3 => e[1] = 0,
                    4 => e[2..4].copy_from_slice(&u16::MAX.to_le_bytes()),
                    5 => e[16..24].copy_from_slice(&u64::MAX.to_le_bytes()),
                    7 => {
                        e[8..16].copy_from_slice(&2u64.to_le_bytes());
                        e[48..56].copy_from_slice(&4u64.to_le_bytes());
                    }
                    8 => e[0] = kind_to_u8(Kind::F16),
                    9 => {
                        e[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
                        e[16..24].copy_from_slice(&2u64.to_le_bytes());
                        e[1] = 2;
                    }
                    6 => bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes()),
                    _ => unreachable!(),
                }
                if bad_case != 6 {
                    bytes[at..at + ENTRY_SIZE].copy_from_slice(&e);
                }
                std::fs::write(&path, &bytes).unwrap();
                let mut back = Builder::new(&p);
                assert!(!c.get(&mut back, "L0", &b.out).unwrap());
                assert_eq!(0, back.out.len());
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Mirrors `prepared.zig:441  test "Pack identity: a boot with the prepared
    /// cache reads the pack's bytes once, not again for sessions"`.
    #[test]
    fn pack_identity_a_boot_with_the_prepared_cache_reads_the_packs_bytes_once_not_again_for_sessions() {
        let root = tmp_dir("identity");
        let mut pack = Pack::new();
        pack.dir = Some(std::path::PathBuf::from("/nonexistent-dsv41-pack"));
        pack.files.push("absent.safetensors".to_owned());
        let key = Key {
            rank: 0,
            world: 1,
            o_groups: 1,
            blocks: vec![],
            dspark: false,
        };
        let cache = Cache::open(&root, [7; 32], &key, false, false).unwrap();
        assert_eq!([7u8; 32], pack_identity(&pack, Some(&cache)).unwrap());
        assert_eq!(
            Err(Error::FileNotFound),
            pack_identity(&pack, None)
        );
        std::fs::remove_dir_all(&root).unwrap();
    }
}
