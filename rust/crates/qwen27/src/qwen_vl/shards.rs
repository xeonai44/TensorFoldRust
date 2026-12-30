//! Where a Qwen-VL tower's tensors lie in a checkpoint's shards: each header read as core reads one, no tensor byte.
//!
//! Port of `zig/src/core/qwen_vl/shards.zig` (196 lines) and its four inline
//! tests.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use tensorfold_safetensors::{Entry, Error as SafetensorsError};

/// Upstream: `shards.zig:5  pub const prefix`.
pub const PREFIX: &str = "vision_tower.";

/// One vision tensor's file, offset and header entry.
///
/// Upstream: `shards.zig:9  pub const Src`.
#[derive(Clone, Debug)]
pub struct Src {
    pub path: PathBuf,
    pub off: u64,
    pub e: Entry,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    NoVisionTower,
    AmbiguousVisionTower,
    BadIndex,
    OpenFailed,
    SeekFailed,
    ShortRead,
    Safetensors(SafetensorsError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoVisionTower => f.write_str("NoVisionTower"),
            Error::AmbiguousVisionTower => f.write_str("AmbiguousVisionTower"),
            Error::BadIndex => f.write_str("BadIndex"),
            Error::OpenFailed => f.write_str("OpenFailed"),
            Error::SeekFailed => f.write_str("SeekFailed"),
            Error::ShortRead => f.write_str("ShortRead"),
            Error::Safetensors(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<SafetensorsError> for Error {
    fn from(e: SafetensorsError) -> Self {
        Error::Safetensors(e)
    }
}

/// Read exactly `dst.len()` bytes at `at`, refusing a short read.
///
/// Upstream: `shards.zig:85  pub fn readAll`.
///
/// # Errors
/// [`Error::ShortRead`] at the file's end or on a zero read.
pub fn read_all(file: &mut File, dst: &mut [u8], at: u64) -> Result<(), Error> {
    file.seek(SeekFrom::Start(at))
        .map_err(|_| Error::ShortRead)?;
    let mut done = 0usize;
    while done < dst.len() {
        match file.read(&mut dst[done..]) {
            Ok(0) | Err(_) => return Err(Error::ShortRead),
            Ok(n) => done += n,
        }
    }
    Ok(())
}

fn header_size(header_len: u64, file_size: u64) -> Result<usize, Error> {
    tensorfold_safetensors::header_size(header_len, file_size).map_err(Error::from)
}

/// Read one shard's header, selecting the entries under `pfx`.
fn shard_headers(dir: &Path, name: &str, pfx: &str) -> Result<Vec<(String, Src)>, Error> {
    let path = dir.join(name);
    let mut file = File::open(&path).map_err(|_| Error::OpenFailed)?;
    let mut head = [0u8; 8];
    read_all(&mut file, &mut head, 0)?;
    let end = file.seek(SeekFrom::End(0)).map_err(|_| Error::SeekFailed)?;
    let hlen = header_size(u64::from_le_bytes(head), end)?;
    let mut header = vec![0u8; hlen];
    read_all(&mut file, &mut header, 8)?;
    let text =
        std::str::from_utf8(&header).map_err(|_| Error::Safetensors(SafetensorsError::NotUtf8))?;
    let parsed = tensorfold_safetensors::parse_header_prefix(
        text,
        (end - 8 - hlen as u64) as usize,
        Some(pfx),
    )?;
    let mut out = Vec::with_capacity(parsed.len());
    for (name, e) in parsed {
        let off = 8 + hlen as u64 + e.start as u64;
        out.push((
            name,
            Src {
                path: path.clone(),
                off,
                e,
            },
        ));
    }
    Ok(out)
}

fn headers_map(dir: &Path, pfx: &str) -> Result<BTreeMap<String, Src>, Error> {
    let index = dir.join("model.safetensors.index.json");
    let mut files: BTreeMap<String, ()> = BTreeMap::new();
    let index_text = std::fs::metadata(&index).ok().and_then(|m| {
        if m.len() > 64 << 20 {
            None
        } else {
            std::fs::read_to_string(&index).ok()
        }
    });
    match index_text {
        Some(text) => {
            let doc: serde_json::Value =
                serde_json::from_str(&text).map_err(|_| Error::BadIndex)?;
            let map = doc
                .as_object()
                .and_then(|o| o.get("weight_map"))
                .and_then(|m| m.as_object())
                .ok_or(Error::BadIndex)?;
            for (key, value) in map {
                if key.starts_with(pfx) {
                    let name = value.as_str().ok_or(Error::BadIndex)?;
                    files.insert(name.to_string(), ());
                }
            }
        }
        None => {
            files.insert("model.safetensors".to_string(), ());
        }
    }
    let mut out = BTreeMap::new();
    for name in files.keys() {
        for (tensor, src) in shard_headers(dir, name, pfx)? {
            out.insert(tensor, src);
        }
    }
    if out.is_empty() {
        return Err(Error::NoVisionTower);
    }
    Ok(out)
}

/// Every vision tensor's file, offset and header entry, found through the shard index (or the one file).
///
/// Upstream: `shards.zig:13  pub fn headers`.
///
/// # Errors
/// [`Error::NoVisionTower`] when the checkpoint holds no `vision_tower.` tensor.
pub fn headers(dir: &Path) -> Result<BTreeMap<String, Src>, Error> {
    headers_for(dir, PREFIX)
}

/// Every vision tensor matching `pfx` across the checkpoint's shards.
///
/// Upstream: `shards.zig:18  pub fn headersFor`.
///
/// # Errors
/// [`Error::NoVisionTower`] when no entry matches `pfx`.
pub fn headers_for(dir: &Path, pfx: &str) -> Result<BTreeMap<String, Src>, Error> {
    headers_map(dir, pfx)
}

/// Upstream: `shards.zig:7  pub const headersAt`.
pub fn headers_at(dir: &Path, pfx: &str) -> Result<BTreeMap<String, Src>, Error> {
    headers_for(dir, pfx)
}

/// The tower's prefix among a checkpoint's tensor names: what precedes its first block's `blocks.0.norm1.weight`.
///
/// Upstream: `shards.zig:47  pub fn towerPrefix`.
///
/// # Errors
/// [`Error::NoVisionTower`] or [`Error::AmbiguousVisionTower`].
pub fn tower_prefix<'a>(names: &[&'a str]) -> Result<&'a str, Error> {
    const TAIL: &str = "blocks.0.norm1.weight";
    let mut found: Option<&'a str> = None;
    for &n in names {
        let Some(p) = n.strip_suffix(TAIL) else {
            continue;
        };
        if !p.is_empty() && !p.ends_with('.') {
            continue;
        }
        if let Some(f) = found {
            if f != p {
                return Err(Error::AmbiguousVisionTower);
            }
        }
        found = Some(p);
    }
    found.ok_or(Error::NoVisionTower)
}

/// The tower's prefix in `dir`: among the shard index's names, else the one file's.
///
/// Upstream: `shards.zig:63  pub fn findPrefix`.
///
/// # Errors
/// [`Error::BadIndex`] for a malformed index, or the prefix refusals.
pub fn find_prefix(dir: &Path) -> Result<String, Error> {
    let index = dir.join("model.safetensors.index.json");
    let text = std::fs::metadata(&index).ok().and_then(|m| {
        if m.len() > 64 << 20 {
            None
        } else {
            std::fs::read_to_string(&index).ok()
        }
    });
    let Some(text) = text else {
        let found = headers_at(dir, "")?;
        let keys: Vec<&str> = found.keys().map(String::as_str).collect();
        return tower_prefix(&keys).map(str::to_string);
    };
    let doc: serde_json::Value = serde_json::from_str(&text).map_err(|_| Error::BadIndex)?;
    let map = doc
        .as_object()
        .and_then(|o| o.get("weight_map"))
        .and_then(|m| m.as_object())
        .ok_or(Error::BadIndex)?;
    let keys: Vec<&str> = map.keys().map(String::as_str).collect();
    tower_prefix(&keys).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-qwen-vl-shards-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir(path)
        }
        fn write(&self, name: &str, bytes: &[u8]) {
            std::fs::write(self.0.join(name), bytes).expect("write");
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const JSON: &str = r#"{"__metadata__":{"format":"mlx"},"language_model.w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
 "vision_tower.a":{"dtype":"BF16","shape":[2,2],"data_offsets":[4,12]},
 "vision_tower.b":{"dtype":"BF16","shape":[3],"data_offsets":[12,18]}}"#;

    /// One shard's bytes: `JSON`, then each tensor's range filled with its own byte (1, 2, 3).
    fn shard() -> Vec<u8> {
        let mut bytes = vec![0u8; 8 + JSON.len() + 18];
        bytes[..8].copy_from_slice(&(JSON.len() as u64).to_le_bytes());
        bytes[8..8 + JSON.len()].copy_from_slice(JSON.as_bytes());
        let data = 8 + JSON.len();
        for (range, fill) in [((0usize, 4usize), 1u8), ((4, 12), 2), ((12, 18), 3)] {
            bytes[data + range.0..data + range.1].fill(fill);
        }
        bytes
    }

    /// Mirrors `shards.zig:97  test "Qwen-VL shards: a tower's shard gives each vision tensor's file, offset, entry and bytes, in 1 MiB"`.
    #[test]
    fn a_towers_shard_gives_each_vision_tensors_file_offset_entry_and_bytes() {
        let tmp = TempDir::new();
        tmp.write("model.safetensors", &shard());
        let found = headers(&tmp.0).expect("headers");
        assert_eq!(found.len(), 2);
        let path = tmp.0.join("model.safetensors");
        for (name, shape, begin, fill) in [
            ("vision_tower.a", vec![2usize, 2], 4u64, 2u8),
            ("vision_tower.b", vec![3usize], 12, 3),
        ] {
            let s = found.get(name).expect("entry");
            assert_eq!(s.path, path);
            assert_eq!(s.off, 8 + JSON.len() as u64 + begin);
            assert_eq!(s.e.dtype, tensorfold_safetensors::DType::BF16);
            assert_eq!(s.e.shape, shape);
            let mut bytes = vec![0u8; s.e.end - s.e.start];
            let mut file = File::open(&s.path).expect("open");
            read_all(&mut file, &mut bytes, s.off).expect("read");
            assert!(bytes.iter().all(|&b| b == fill));
        }
    }

    /// Mirrors `shards.zig:123  test "Qwen-VL shards: the tower's prefix is what precedes its first block's norm1, in HF's and MLX's names"`.
    #[test]
    fn the_towers_prefix_is_what_precedes_its_first_blocks_norm1() {
        let hf = [
            "model.language_model.layers.0.input_layernorm.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.10.norm1.weight",
        ];
        assert_eq!(tower_prefix(&hf), Ok("model.visual."));
        assert_eq!(
            tower_prefix(&["vision_tower.blocks.0.norm1.weight", "language_model.x"]),
            Ok("vision_tower.")
        );
        assert_eq!(tower_prefix(&["blocks.0.norm1.weight"]), Ok(""));
        assert_eq!(
            tower_prefix(&[
                "model.language_model.layers.0.input_layernorm.weight",
                "xblocks.0.norm1.weight"
            ]),
            Err(Error::NoVisionTower)
        );
        assert_eq!(
            tower_prefix(&[
                "visual.blocks.0.norm1.weight",
                "model.visual.blocks.0.norm1.weight"
            ]),
            Err(Error::AmbiguousVisionTower)
        );
        let tmp = TempDir::new();
        tmp.write("model.safetensors", &shard());
        assert_eq!(find_prefix(&tmp.0), Err(Error::NoVisionTower));
        tmp.write(
            "model.safetensors.index.json",
            br#"{"weight_map": {"visual.blocks.0.norm1.weight": "model.safetensors"}}"#,
        );
        assert_eq!(find_prefix(&tmp.0), Ok("visual.".to_string()));
    }

    /// Mirrors `shards.zig:143  test "Qwen-VL shards: a header length past 100 MB, past the file's end or cut short is refused in 1 MiB, before the read"`.
    #[test]
    fn a_header_length_past_the_cap_or_the_end_is_refused() {
        let good = shard();
        struct Case {
            length: Option<u64>,
            keep: Option<usize>,
            size: Option<u64>,
            blank: bool,
            want: Error,
        }
        let cases = [
            Case {
                length: Some(tensorfold_safetensors::MAX_HEADER_BYTES + 1),
                keep: None,
                size: Some(tensorfold_safetensors::MAX_HEADER_BYTES + 64),
                blank: false,
                want: Error::Safetensors(SafetensorsError::BadSafetensors),
            },
            Case {
                length: Some(2_000_000_000),
                keep: None,
                size: Some(3_000_000_000),
                blank: false,
                want: Error::Safetensors(SafetensorsError::BadSafetensors),
            },
            Case {
                length: Some(u64::MAX),
                keep: None,
                size: None,
                blank: false,
                want: Error::Safetensors(SafetensorsError::BadSafetensors),
            },
            Case {
                length: Some(good.len() as u64 - 7),
                keep: None,
                size: None,
                blank: false,
                want: Error::Safetensors(SafetensorsError::BadSafetensors),
            },
            Case {
                length: None,
                keep: Some(8 + JSON.len() / 2),
                size: None,
                blank: false,
                want: Error::Safetensors(SafetensorsError::BadSafetensors),
            },
            Case {
                length: None,
                keep: None,
                size: None,
                blank: true,
                // Labelled: upstream `UnexpectedEndOfInput` is Rust safetensors' `BadSafetensors`.
                want: Error::Safetensors(SafetensorsError::BadSafetensors),
            },
        ];
        for case in cases {
            let tmp = TempDir::new();
            let mut bytes = good[..case.keep.unwrap_or(good.len())].to_vec();
            if let Some(l) = case.length {
                bytes[..8].copy_from_slice(&l.to_le_bytes());
            }
            if case.blank {
                bytes[8..8 + JSON.len()].fill(b' ');
            }
            tmp.write("model.safetensors", &bytes);
            if let Some(size) = case.size {
                let f = std::fs::OpenOptions::new()
                    .write(true)
                    .open(tmp.0.join("model.safetensors"))
                    .expect("open");
                f.set_len(size).expect("set_len");
            }
            match headers(&tmp.0) {
                Err(e) => assert_eq!(e, case.want),
                Ok(_) => panic!("admitted"),
            }
        }
    }

    /// Mirrors `shards.zig:175  test "Qwen-VL shards: a tensor read past a shard shortened after open stops with ShortRead"`.
    #[test]
    fn a_tensor_read_past_a_shortened_shard_stops_with_short_read() {
        let good = shard();
        let tmp = TempDir::new();
        tmp.write("model.safetensors", &good);
        let mut file = File::open(tmp.0.join("model.safetensors")).expect("open");
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(tmp.0.join("model.safetensors"))
            .expect("open rw");
        f.set_len(good.len() as u64 - 3).expect("truncate");
        drop(f);
        let mut b = [0u8; 6];
        assert_eq!(
            read_all(&mut file, &mut b, good.len() as u64 - 6),
            Err(Error::ShortRead)
        );
        assert_eq!(
            read_all(&mut file, &mut b[..1], good.len() as u64 - 3),
            Err(Error::ShortRead)
        );
        read_all(&mut file, &mut b[..3], good.len() as u64 - 6).expect("three bytes remain");
        assert_eq!(&b[..3], &[3, 3, 3]);
    }
}
