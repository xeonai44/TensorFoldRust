//! XPU safetensors shard header reader: the host side of
//! `zig/src/xpu/loader.zig` that indexes one shard's header as core reads it.
//!
//! Port of `loader.zig:22` `dtypeName`, `:33` `shardHeader` and `:110`
//! `Loader.addShard`'s header indexing (plus the inline walk at `:200`). The
//! `Loader`'s device upload, tensor streaming, index-file discovery and GGUF
//! paths are XPU runtime/device gaps and stay unported.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use tensorfold_core::safetensors::{self, ParseOptions, Unsupported};

/// The XPU header-read errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OpenFailed,
    ReadFailed,
    BadSafetensors,
    OverlappingTensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::OpenFailed => "OpenFailed",
            Error::ReadFailed => "ReadFailed",
            Error::BadSafetensors => "BadSafetensors",
            Error::OverlappingTensors => "OverlappingTensors",
        })
    }
}

impl std::error::Error for Error {}

fn map_core_error(e: safetensors::Error) -> Error {
    match e {
        safetensors::Error::OverlappingTensors => Error::OverlappingTensors,
        _ => Error::BadSafetensors,
    }
}

/// One header entry's place in the shard: its absolute data offset, byte
/// length and the header's own dtype spelling.
///
/// Upstream: `loader.zig:18  pub const Info` without the retained `fd`
/// (labelled adaptation: the streaming/device `load` paths are not ported).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    pub off: u64,
    pub len: u64,
    pub dtype: String,
}

/// The shard's data offset and its header entries, unsupported layouts left
/// out rather than refused (`ParseOptions.unsupported = .omit`).
///
/// Upstream: `loader.zig:33  fn shardHeader`.
///
/// # Errors
/// [`Error::BadSafetensors`] for a short file, bad length word, malformed
/// header or an entry past the data region; [`Error::OverlappingTensors`] for
/// overlapping ranges; [`Error::ReadFailed`] when a positional read fails.
pub fn shard_header(file: &mut File) -> Result<(u64, Vec<(String, Info)>), Error> {
    let size = file.seek(SeekFrom::End(0)).map_err(|_| Error::ReadFailed)?;
    if size < 8 {
        return Err(Error::BadSafetensors);
    }
    let mut n8 = [0u8; 8];
    read_exact_at(file, &mut n8, 0)?;
    let hlen = safetensors::header_size(u64::from_le_bytes(n8), size).map_err(map_core_error)?;
    let data_len = usize::try_from(size - 8 - hlen as u64).map_err(|_| Error::BadSafetensors)?;
    let mut hdr = vec![0u8; hlen];
    read_exact_at(file, &mut hdr, 8)?;
    let header = std::str::from_utf8(&hdr).map_err(|_| Error::BadSafetensors)?;
    let entries = safetensors::parse_header_options(
        header,
        data_len,
        ParseOptions {
            prefixes: &[],
            unsupported: Unsupported::Omit,
        },
    )
    .map_err(map_core_error)?;
    let data_off = 8 + hlen as u64;
    let mut out = Vec::with_capacity(entries.len());
    for (name, e) in entries {
        out.push((
            name,
            Info {
                off: data_off + e.start as u64,
                len: (e.end - e.start) as u64,
                dtype: crate::safetensors::dtype_name(e.dtype).to_string(),
            },
        ));
    }
    Ok((data_off, out))
}

/// The shard header's bytes at absolute `off`, failing without progress as
/// upstream's `readExact` does.
fn read_exact_at(file: &mut File, buf: &mut [u8], off: u64) -> Result<(), Error> {
    file.seek(SeekFrom::Start(off))
        .map_err(|_| Error::ReadFailed)?;
    let mut done = 0;
    while done < buf.len() {
        match file.read(&mut buf[done..]) {
            Ok(0) => return Err(Error::ReadFailed),
            Ok(n) => done += n,
            Err(_) => return Err(Error::ReadFailed),
        }
    }
    Ok(())
}

/// The host-only header index of one or more shards.
///
/// Upstream: `loader.zig:88  pub const Loader`'s `map` field.
#[derive(Clone, Debug, Default)]
pub struct Loader {
    pub map: BTreeMap<String, Info>,
}

impl Loader {
    #[must_use]
    pub fn new() -> Loader {
        Loader::default()
    }

    /// Reads `dir/shard`'s header and indexes its tensors by name.
    ///
    /// Upstream: `loader.zig:110  pub fn addShard`.
    ///
    /// # Errors
    /// [`Error::OpenFailed`] when the shard cannot be opened, otherwise as
    /// [`shard_header`].
    pub fn add_shard(&mut self, dir: &Path, shard: &str) -> Result<(), Error> {
        let mut file = File::open(dir.join(shard)).map_err(|_| Error::OpenFailed)?;
        let (_, entries) = shard_header(&mut file)?;
        for (name, info) in entries {
            self.map.insert(name, info);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tensorfold-xpu-loader-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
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

    /// Upstream's `writeShard`: the length word (`len`, else the header's),
    /// the header, then `data` zero bytes.
    fn write_shard(dir: &TempDir, len: Option<u64>, header: &str, data: usize) {
        let mut buf = vec![0u8; 8 + header.len() + data];
        buf[..8].copy_from_slice(&len.unwrap_or(header.len() as u64).to_le_bytes());
        buf[8..8 + header.len()].copy_from_slice(header.as_bytes());
        std::fs::write(dir.path().join("s.safetensors"), buf).unwrap();
    }

    /// Upstream: `loader.zig:200` "a shard header is read as core reads it:
    /// malformed entries, a huge length word and offsets past the file are
    /// refused".
    #[test]
    fn shard_header_is_read_as_core_reads_it() {
        let tmp = TempDir::new();
        let mut l = Loader::new();
        let offsets = [
            "[]",
            "[0]",
            "[-1,2]",
            "[-0,2]",
            "[true,2]",
            "[null,2]",
            "\"4\"",
            "[18446744073709551616,2]",
            "[7,2]",
        ];
        for o in offsets {
            let header =
                format!("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":{o}}}}}");
            write_shard(&tmp, None, &header, 2);
            assert_eq!(
                l.add_shard(tmp.path(), "s.safetensors"),
                Err(Error::BadSafetensors)
            );
        }
        let entries = [
            "[]",
            "{\"a\":0}",
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[0]}}",
            "{\"a\":{\"shape\":[0],\"data_offsets\":[0,0]}}",
            "{\"a\":{\"dtype\":1,\"shape\":[0],\"data_offsets\":[0,0]}}",
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
        ];
        for h in entries {
            write_shard(&tmp, None, h, 2);
            assert_eq!(
                l.add_shard(tmp.path(), "s.safetensors"),
                Err(Error::BadSafetensors)
            );
        }
        for len in [u64::MAX, 1 << 20] {
            write_shard(&tmp, Some(len), "{}", 0);
            assert_eq!(
                l.add_shard(tmp.path(), "s.safetensors"),
                Err(Error::BadSafetensors)
            );
        }
        assert_eq!(l.map.len(), 0);
        let header = "{\"__metadata__\":{},\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\"q\":{\"dtype\":\"Q4\",\"shape\":[1],\"data_offsets\":[4,5]}}";
        write_shard(&tmp, None, header, 5);
        l.add_shard(tmp.path(), "s.safetensors").unwrap();
        let a = l.map.get("a").unwrap();
        assert_eq!(a.off, 8 + header.len() as u64);
        assert_eq!(a.len, 4);
        assert_eq!(a.dtype, "BF16");
        assert!(!l.map.contains_key("q")); // a dtype core does not name is left out
    }

    /// Port-added: overlapping ranges keep the core refusal name and a
    /// missing shard reports `OpenFailed` without changing the index.
    #[test]
    fn overlap_and_missing_shard_refuse() {
        let tmp = TempDir::new();
        let mut l = Loader::new();
        let overlap = "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}}";
        write_shard(&tmp, None, overlap, 3);
        assert_eq!(
            l.add_shard(tmp.path(), "s.safetensors"),
            Err(Error::OverlappingTensors)
        );
        assert_eq!(
            l.add_shard(tmp.path(), "missing.safetensors"),
            Err(Error::OpenFailed)
        );
        assert!(l.map.is_empty());
        let ok = "{\"a\":{\"dtype\":\"F8_E4M3\",\"shape\":[4],\"data_offsets\":[0,4]}}";
        write_shard(&tmp, None, ok, 4);
        l.add_shard(tmp.path(), "s.safetensors").unwrap();
        assert_eq!(l.map.get("a").unwrap().dtype, "F8_E4M3");
    }
}
