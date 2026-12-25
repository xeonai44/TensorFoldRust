//! Stream the executable once and retain its SHA256 state for byte-identical
//! window-cost keys.
//!
//! Port of `zig/src/core/lanes/cost_identity.zig` (80 lines) and its tests
//! (`cost_identity_test.zig`, 157 lines). The generic reader becomes the
//! [`Source`] trait; file offsets use `std::os::unix::fs::FileExt::read_at`.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io;

/// Read granularity, and the largest executable streamed.
///
/// Upstream: `cost_identity.zig:5-6  buffer_bytes, max_executable_bytes`.
pub const BUFFER_BYTES: usize = 64 * 1024;
pub const MAX_EXECUTABLE_BYTES: u64 = 1 << 30;

/// The executable-derived cost-key prefix, and its raw digest when traced.
///
/// Upstream: `cost_identity.zig:8  pub const Seed`.
#[derive(Clone)]
pub struct Seed {
    mm: Sha256,
    /// The whole executable's SHA256 when traced.
    pub executable_sha256: Option<[u8; 32]>,
}

impl Seed {
    /// The key for `parts`: the executable's length and bytes, then each
    /// part's length and bytes, little-endian 64-bit lengths.
    ///
    /// Upstream: `cost_identity.zig:13  pub fn key`.
    pub fn key(&self, parts: &[&[u8]]) -> [u8; 32] {
        let mut h = self.mm.clone();
        for part in parts {
            hash_part(&mut h, part);
        }
        let out: [u8; 32] = h.finalize().into();
        out
    }
}

/// Hash one length-prefixed part (u64 little endian, then bytes).
///
/// Upstream: `cost_identity.zig:21  pub fn hashPart`.
pub fn hash_part(h: &mut Sha256, part: &[u8]) {
    h.update((part.len() as u64).to_le_bytes());
    h.update(part);
}

/// Why a source could not be seeded.
///
/// Upstream's inferred error set plus the tests' synthetic source errors.
#[derive(Debug)]
pub enum Error {
    ExecutableNotRegular,
    ExecutableChanged,
    StreamTooLong,
    InvalidReadLength,
    ReadFailed,
    Io(io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ExecutableNotRegular => f.write_str("ExecutableNotRegular"),
            Error::ExecutableChanged => f.write_str("ExecutableChanged"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::InvalidReadLength => f.write_str("InvalidReadLength"),
            Error::ReadFailed => f.write_str("ReadFailed"),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

/// Whether a stat is a regular file.
///
/// Upstream: `cost_identity.zig:47  File.Stat.kind == .file`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    File,
    Other,
}

/// The identity fields `sameFile` compares.
///
/// Upstream: `cost_identity.zig:52  fn sameFile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat {
    pub inode: u64,
    pub kind: Kind,
    pub size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

impl Stat {
    /// The fields of Rust's file metadata (Unix inode and nanosecond times).
    pub fn of(meta: &std::fs::Metadata) -> Stat {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Stat {
                inode: meta.ino(),
                kind: if meta.is_file() { Kind::File } else { Kind::Other },
                size: meta.len(),
                mtime_ns: i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
                ctime_ns: i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
            }
        }
        #[cfg(not(unix))]
        {
            use std::time::UNIX_EPOCH;
            let ns = |t: io::Result<std::time::SystemTime>| -> i128 {
                t.ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos() as i128)
            };
            Stat {
                inode: 0,
                kind: if meta.is_file() { Kind::File } else { Kind::Other },
                size: meta.len(),
                mtime_ns: ns(meta.modified()),
                ctime_ns: ns(meta.created()),
            }
        }
    }
}

/// The fields `sameFile` compares (cost_identity.zig:52 sameFile).
pub fn same_file(a: &Stat, b: &Stat) -> bool {
    a.inode == b.inode
        && a.kind == b.kind
        && a.size == b.size
        && a.mtime_ns == b.mtime_ns
        && a.ctime_ns == b.ctime_ns
}

/// Where `fromSource` reads and stats the executable: upstream's
/// `read(bytes, offset)` and `stat()` methods.
pub trait Source {
    /// Fill `out` from `offset`, up to its length.
    fn read(&mut self, out: &mut [u8], offset: u64) -> Result<usize, Error>;
    /// The source's identity and size.
    fn stat(&mut self) -> Result<Stat, Error>;
}

/// A positional file reader (upstream's `FileReader`).
pub struct FileReader<'a> {
    pub file: &'a File,
}

impl Source for FileReader<'_> {
    fn read(&mut self, out: &mut [u8], offset: u64) -> Result<usize, Error> {
        use std::os::unix::fs::FileExt;
        Ok(self.file.read_at(out, offset)?)
    }

    fn stat(&mut self) -> Result<Stat, Error> {
        Ok(Stat::of(&self.file.metadata()?))
    }
}

/// Stream a file once; its stats must agree before and after.
///
/// Upstream: `cost_identity.zig:38  pub fn fromFile`.
pub fn from_file(file: &File, trace: bool) -> Result<Seed, Error> {
    let mut reader = FileReader { file };
    from_source(&mut reader, trace)
}

/// Stream a source once, checking its stats before and after.
///
/// Upstream: `cost_identity.zig:42  pub fn fromSource`.
pub fn from_source(source: &mut dyn Source, trace: bool) -> Result<Seed, Error> {
    let before = source.stat()?;
    if before.kind != Kind::File {
        return Err(Error::ExecutableNotRegular);
    }
    let seed = from_reader(source, before.size, trace)?;
    let after = source.stat()?;
    if !same_file(&before, &after) {
        return Err(Error::ExecutableChanged);
    }
    Ok(seed)
}

/// Stream `size` bytes from `reader`; the key prefixes the executable's length
/// and bytes, and `trace` also records its whole SHA256.
///
/// Upstream: `cost_identity.zig:60  pub fn fromReader`.
pub fn from_reader(
    reader: &mut dyn Source,
    size: u64,
    trace: bool,
) -> Result<Seed, Error> {
    if size >= MAX_EXECUTABLE_BYTES {
        return Err(Error::StreamTooLong);
    }
    let mut h = Sha256::new();
    let mut raw = Sha256::new();
    h.update(size.to_le_bytes());
    let mut buffer = [0u8; BUFFER_BYTES];
    let mut offset: u64 = 0;
    while offset < size {
        let wanted = (BUFFER_BYTES as u64).min(size - offset) as usize;
        let n = reader.read(&mut buffer[..wanted], offset)?;
        if n == 0 {
            return Err(Error::ExecutableChanged);
        }
        if n > wanted {
            return Err(Error::InvalidReadLength);
        }
        h.update(&buffer[..n]);
        if trace {
            raw.update(&buffer[..n]);
        }
        offset += n as u64;
    }
    Ok(Seed {
        mm: h,
        executable_sha256: if trace {
            Some(raw.finalize().into())
        } else {
            None
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct SliceReader<'a> {
        bytes: &'a [u8],
        short: usize,
        calls: usize,
        max_read: usize,
    }

    impl SliceReader<'_> {
        fn new(bytes: &[u8]) -> SliceReader<'_> {
            SliceReader {
                bytes,
                short: BUFFER_BYTES,
                calls: 0,
                max_read: 0,
            }
        }
    }

    impl Source for SliceReader<'_> {
        fn read(&mut self, out: &mut [u8], offset: u64) -> Result<usize, Error> {
            self.calls += 1;
            self.max_read = self.max_read.max(out.len());
            let at = offset as usize;
            if at >= self.bytes.len() {
                return Ok(0);
            }
            let n = out.len().min(self.short).min(self.bytes.len() - at);
            out[..n].copy_from_slice(&self.bytes[at..at + n]);
            Ok(n)
        }

        fn stat(&mut self) -> Result<Stat, Error> {
            unreachable!("from_reader does not stat")
        }
    }

    fn legacy(exe: &[u8], parts: &[&[u8]]) -> [u8; 32] {
        let mut h = Sha256::new();
        for i in 0..parts.len() + 1 {
            let part = if i == 0 { exe } else { parts[i - 1] };
            h.update((part.len() as u64).to_le_bytes());
            h.update(part);
        }
        h.finalize().into()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-cost-identity-{}-{}-{}",
            std::process::id(),
            tag,
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Upstream: `cost_identity_test.zig:29  test "streamed cost identity
    /// equals legacy keys at SHA and read boundaries"`.
    #[test]
    fn streamed_cost_identity_equals_legacy_keys_at_sha_and_read_boundaries() {
        let len = BUFFER_BYTES * 2 + 13;
        let bytes: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        let parts: [&[u8]; 4] = [b"nemotron-cuda", b"NVIDIA GB10", b"shape\0heads", b""];
        let sizes = [
            0usize,
            1,
            55,
            56,
            63,
            64,
            65,
            BUFFER_BYTES - 1,
            BUFFER_BYTES,
            BUFFER_BYTES + 1,
            bytes.len(),
        ];
        for size in sizes {
            let mut reader = SliceReader::new(&bytes[..size]);
            let seed = from_reader(&mut reader, size as u64, true).unwrap();
            assert_eq!(legacy(&bytes[..size], &parts), seed.key(&parts));
            assert_eq!(legacy(&bytes[..size], &[]), seed.key(&[]));
            let digest: [u8; 32] = Sha256::digest(&bytes[..size]).into();
            assert_eq!(digest, seed.executable_sha256.unwrap());
            assert!(reader.max_read <= BUFFER_BYTES);
            let ceil = if size == 0 {
                0
            } else {
                size.div_ceil(BUFFER_BYTES)
            };
            assert_eq!(ceil, reader.calls);
        }
    }

    /// Upstream: `cost_identity_test.zig:52  test "one streamed executable
    /// derives independent head keys without further IO"`.
    #[test]
    fn one_streamed_executable_derives_independent_head_keys_without_further_io() {
        let mut reader = SliceReader {
            bytes: b"engine-bytes",
            short: 2,
            calls: 0,
            max_read: 0,
        };
        let len = reader.bytes.len() as u64;
        let seed = from_reader(&mut reader, len, false).unwrap();
        let calls = reader.calls;
        let subset: [&[u8]; 3] = [
            b"nemotron-cuda",
            b"NVIDIA GB10",
            b"sm121 cuda13000 23/2688/131072/128/16384 draft1 own",
        ];
        let full: [&[u8]; 3] = [
            subset[0],
            subset[1],
            b"sm121 cuda13000 23/2688/131072/128/16384 draft2 own",
        ];
        let hex: String = seed.key(&subset).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "7bde80f25c6c8b5bc0ebeb0076bfcd874bf7d7d7382b12599b42c91b25e4b23f"
        );
        assert_eq!(legacy(reader.bytes, &full), seed.key(&full));
        assert_eq!(legacy(reader.bytes, &subset), seed.key(&subset));
        assert_ne!(seed.key(&subset), seed.key(&full));
        assert_eq!(calls, reader.calls);
        assert_eq!(seed.executable_sha256, None);
        assert_ne!(seed.key(&[b"ab", b"c"]), seed.key(&[b"a", b"bc"]));
    }

    /// Upstream: `cost_identity_test.zig:72  test "streamed cost identity
    /// refuses truncation IO errors and oversized files"`.
    #[test]
    fn streamed_cost_identity_refuses_truncation_io_errors_and_oversized_files() {
        let mut reader = SliceReader::new(b"short");
        assert!(matches!(
            from_reader(&mut reader, 6, false),
            Err(Error::ExecutableChanged)
        ));
        let calls = reader.calls;
        assert!(matches!(
            from_reader(&mut reader, MAX_EXECUTABLE_BYTES, false),
            Err(Error::StreamTooLong)
        ));
        assert_eq!(calls, reader.calls);
        assert!(matches!(
            from_reader(&mut reader, MAX_EXECUTABLE_BYTES + 1, false),
            Err(Error::StreamTooLong)
        ));
        assert_eq!(calls, reader.calls);
        struct Broken;
        impl Source for Broken {
            fn read(&mut self, _: &mut [u8], _: u64) -> Result<usize, Error> {
                Err(Error::ReadFailed)
            }
            fn stat(&mut self) -> Result<Stat, Error> {
                unreachable!()
            }
        }
        assert!(matches!(
            from_reader(&mut Broken, 1, false),
            Err(Error::ReadFailed)
        ));
        struct Invalid;
        impl Source for Invalid {
            fn read(&mut self, out: &mut [u8], _: u64) -> Result<usize, Error> {
                Ok(out.len() + 1)
            }
            fn stat(&mut self) -> Result<Stat, Error> {
                unreachable!()
            }
        }
        assert!(matches!(
            from_reader(&mut Invalid, 1, false),
            Err(Error::InvalidReadLength)
        ));
    }

    /// Upstream: `cost_identity_test.zig:95  test "streamed cost identity reads a
    /// real file and retains the original key"`.
    #[test]
    fn streamed_cost_identity_reads_a_real_file_and_retains_the_original_key() {
        let dir = temp_dir("real");
        let bytes = vec![0xA5u8; BUFFER_BYTES + 17];
        let path = dir.join("engine");
        fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        let seed = from_file(&file, true).unwrap();
        assert_eq!(legacy(&bytes, &[b"a", b"b"]), seed.key(&[b"a", b"b"]));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `cost_identity_test.zig:108  test "streamed cost identity refuses
    /// a file modified during its read"`.
    #[test]
    fn streamed_cost_identity_refuses_a_file_modified_during_its_read() {
        let dir = temp_dir("modified");
        let path = dir.join("engine");
        fs::write(&path, b"before").unwrap();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        struct Changing<'a> {
            file: &'a mut File,
        }
        impl Source for Changing<'_> {
            fn read(&mut self, out: &mut [u8], offset: u64) -> Result<usize, Error> {
                use std::os::unix::fs::FileExt;
                let n = self.file.read_at(out, offset)?;
                self.file.write_at(b"changed while hashing", 0)?;
                Ok(n)
            }
            fn stat(&mut self) -> Result<Stat, Error> {
                Ok(Stat::of(&self.file.metadata()?))
            }
        }
        let mut changing = Changing { file: &mut file };
        assert!(matches!(
            from_source(&mut changing, false),
            Err(Error::ExecutableChanged)
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `cost_identity_test.zig:127  test "streamed cost identity
    /// refuses same-size timestamp changes"`.
    #[test]
    fn streamed_cost_identity_refuses_same_size_timestamp_changes() {
        let dir = temp_dir("timestamp");
        let path = dir.join("engine");
        fs::write(&path, b"unchanged size").unwrap();
        let mut file = File::open(&path).unwrap();
        struct ChangedStat<'a> {
            file: &'a mut File,
            use_ctime: bool,
            calls: usize,
        }
        impl Source for ChangedStat<'_> {
            fn read(&mut self, out: &mut [u8], offset: u64) -> Result<usize, Error> {
                use std::os::unix::fs::FileExt;
                Ok(self.file.read_at(out, offset)?)
            }
            fn stat(&mut self) -> Result<Stat, Error> {
                let mut s = Stat::of(&self.file.metadata()?);
                if self.calls > 0 {
                    if self.use_ctime {
                        s.ctime_ns += 1;
                    } else {
                        s.mtime_ns += 1;
                    }
                }
                self.calls += 1;
                Ok(s)
            }
        }
        for ctime in [false, true] {
            let mut source = ChangedStat {
                file: &mut file,
                use_ctime: ctime,
                calls: 0,
            };
            assert!(matches!(
                from_source(&mut source, false),
                Err(Error::ExecutableChanged)
            ));
            assert_eq!(source.calls, 2);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
