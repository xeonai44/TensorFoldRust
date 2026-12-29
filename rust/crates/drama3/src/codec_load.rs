//! One FP32 codec schema for prepared safetensors and the restricted native
//! PTH reader.
//!
//! Port of `zig/src/families/drama3/codec_load.zig` (52 lines): the `Source`
//! enum, `open`, `close`, `has` and `read`. Upstream has no `codec_load_test`
//! or fixture file; the port adds host walks for both the prepared
//! safetensors and native PTH paths below. Labelled adaptations: upstream's
//! mapped `core.safetensors.File` becomes an owned file image plus its parsed
//! entry table (keeping the `SafeTensors` borrow-free), the `gpa` allocator
//! and `io` parameters are dropped, `read` takes `&mut self` because the PTH
//! reader checks zip member CRCs through `&mut Archive`, and errors are one
//! enum preserving upstream's names.

use std::path::Path;

use tensorfold_core::safetensors::{DType, Entry, Error as SafeError, SafeTensors};
use tensorfold_core::torch_pth as pth;

use crate::codec_map;
use crate::codec_schema::{self, BadTensor as SchemaBadTensor};

/// The loader's refusals (upstream's error names plus I/O and the PTH and
/// safetensors readers' errors).
#[derive(Debug)]
pub enum Error {
    MissingTensor,
    BadTensor,
    Pth(pth::Error),
    Safe(SafeError),
    Io(std::io::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Pth(a), Error::Pth(b)) => a == b,
            (Error::Safe(a), Error::Safe(b)) => a == b,
            (Error::Io(a), Error::Io(b)) => a.kind() == b.kind(),
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }
}

impl Eq for Error {}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::BadTensor => f.write_str("BadTensor"),
            Error::Pth(e) => e.fmt(f),
            Error::Safe(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<pth::Error> for Error {
    fn from(e: pth::Error) -> Self {
        match e {
            pth::Error::MissingTensor => Error::MissingTensor,
            other => Error::Pth(other),
        }
    }
}

impl From<codec_map::Error> for Error {
    fn from(e: codec_map::Error) -> Self {
        match e {
            codec_map::Error::BadTensor => Error::BadTensor,
            codec_map::Error::Pth(e) => Error::from(e),
        }
    }
}

impl From<SchemaBadTensor> for Error {
    fn from(_: SchemaBadTensor) -> Self {
        Error::BadTensor
    }
}

/// A prepared safetensors image kept as an owned byte buffer plus the parsed
/// header entries (`SafeTensors` borrows its bytes; this owner keeps the two
/// halves side by side without a self-reference).
pub struct Prepared {
    bytes: Vec<u8>,
    entries: Vec<(String, Entry)>,
    data_start: usize,
}

/// The codec's FP32 tensor source: a prepared safetensors image or a native
/// `codec.pth` archive.
///
/// Upstream: `codec_load.zig:8  pub const Source`.
pub enum Source {
    Prepared(Prepared),
    Archive(pth::Archive),
}

impl Source {
    /// Open `path`: a name ending in `.pth` uses the restricted native PTH
    /// reader; every other name is a prepared safetensors image.
    ///
    /// Upstream: `codec_load.zig:13  pub fn open`.
    ///
    /// # Errors
    /// The PTH, safetensors or file I/O refusal.
    pub fn open(path: &str) -> Result<Source, Error> {
        if path.ends_with(".pth") {
            return Ok(Source::Archive(pth::Archive::open(path)?));
        }
        let bytes = std::fs::read(Path::new(path)).map_err(Error::Io)?;
        let parsed = SafeTensors::parse(&bytes).map_err(Error::Safe)?;
        let data_start = parsed.data_start();
        let entries = parsed.entries().to_vec();
        Ok(Source::Prepared(Prepared {
            bytes,
            entries,
            data_start,
        }))
    }

    /// Close the source. Rust closes files and frees buffers on drop; this
    /// consumes the handle for callers mirroring upstream's explicit close.
    ///
    /// Upstream: `codec_load.zig:20  pub fn close`.
    pub fn close(self) {}

    /// Whether `name` exists in the source.
    ///
    /// Upstream: `codec_load.zig:27  pub fn has`.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        match self {
            Source::Prepared(f) => f.entries.iter().any(|(n, _)| n == name),
            Source::Archive(a) => codec_map::has(a, name),
        }
    }

    /// Read `name` as FP32 values, validated against the codec schema.
    ///
    /// Upstream: `codec_load.zig:34  pub fn read`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`] when absent, [`Error::BadTensor`] for a
    /// non-FP32 or wrong-sized tensor or a schema mismatch, and the mapped
    /// PTH reader's refusals.
    pub fn read(&mut self, name: &str) -> Result<Vec<f32>, Error> {
        match self {
            Source::Prepared(f) => {
                let (_, entry) = f
                    .entries
                    .iter()
                    .find(|(n, _)| n == name)
                    .ok_or(Error::MissingTensor)?;
                let bytes = &f.bytes[f.data_start + entry.start..f.data_start + entry.end];
                if entry.dtype != DType::F32 || bytes.len() % 4 != 0 {
                    return Err(Error::BadTensor);
                }
                let count = bytes.len() / 4;
                codec_schema::validate(name, count)?;
                let mut out = Vec::with_capacity(count);
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            }
            Source::Archive(a) => {
                let values = codec_map::read(a, name)?;
                codec_schema::validate(name, values.len())?;
                Ok(values)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "drama3-codec-load-{tag}-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn st_image(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + header.len() + data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn put16(l: &mut Vec<u8>, v: u16) {
        l.extend_from_slice(&v.to_le_bytes());
    }

    fn put32(l: &mut Vec<u8>, v: u32) {
        l.extend_from_slice(&v.to_le_bytes());
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    /// A stored-member zip as torch.save writes it (mirrors core
    /// `torch_pth_test.zig:91  fn zipBytes`, test-only local copy).
    fn zip_bytes(entries: &[(&[u8], &[u8])]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut cd: Vec<u8> = Vec::new();
        for (name, data) in entries {
            let crc = crc32(data);
            let local = out.len() as u32;
            for (central, l) in [false, true].into_iter().zip([&mut out, &mut cd]) {
                put32(l, if central { 0x0201_4b50 } else { 0x0403_4b50 });
                if central {
                    put16(l, 20);
                }
                for v in [20u16, 0, 0, 0, 0] {
                    put16(l, v);
                }
                for v in [crc, data.len() as u32, data.len() as u32] {
                    put32(l, v);
                }
                put16(l, name.len() as u16);
                put16(l, 0);
                if central {
                    for v in [0u16, 0, 0] {
                        put16(l, v);
                    }
                    put32(l, 0);
                    put32(l, local);
                }
                l.extend_from_slice(name);
            }
            out.extend_from_slice(data);
        }
        let cd_off = out.len() as u32;
        out.extend_from_slice(&cd);
        put32(&mut out, 0x0605_4b50);
        for v in [0u16, 0, entries.len() as u16, entries.len() as u16] {
            put16(&mut out, v);
        }
        put32(&mut out, cd.len() as u32);
        put32(&mut out, cd_off);
        put16(&mut out, 0);
        out
    }

    struct Pickle {
        b: Vec<u8>,
    }

    impl Pickle {
        fn new() -> Self {
            Pickle { b: Vec::new() }
        }

        fn op(&mut self, bytes: &[u8]) {
            self.b.extend_from_slice(bytes);
        }

        fn string(&mut self, s: &str) {
            self.op(b"X");
            self.op(&(s.len() as u32).to_le_bytes());
            self.op(s.as_bytes());
        }

        fn int(&mut self, v: u16) {
            if v < 256 {
                self.op(&[b'K', v as u8]);
            } else {
                self.op(&[b'M', (v & 0xff) as u8, (v >> 8) as u8]);
            }
        }

        fn ints(&mut self, vs: &[u16]) {
            self.op(b"(");
            for &v in vs {
                self.int(v);
            }
            self.op(b"t");
        }

        fn tensor(
            &mut self,
            storage: &str,
            key: &str,
            numel: u16,
            offset: u16,
            shape: &[u16],
            stride: &[u16],
        ) {
            self.op(b"ctorch._utils\n_rebuild_tensor_v2\n((");
            self.string("storage");
            self.op(b"ctorch\n");
            self.op(storage.as_bytes());
            self.op(b"\n");
            self.string(key);
            self.string("cpu");
            self.int(numel);
            self.op(b"tQ");
            self.int(offset);
            self.ints(shape);
            self.ints(stride);
            self.op(b"\x89ccollections\nOrderedDict\n)RtR");
        }
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Port-added walk: the prepared safetensors path validates dtype, schema
    /// and presence exactly as upstream's `read` does.
    #[test]
    fn prepared_safetensors_reads_validates_and_refuses() {
        let mut data = Vec::new();
        data.extend_from_slice(&vec![0u8; 2048]); // post.norm BF16 [1024]
        data.extend_from_slice(&[0u8; 16]); // post.0.wqkv F32 [4]
        data.extend_from_slice(&[0u8; 4]); // bogus.weight F32 [1]
        let values: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        data.extend_from_slice(&f32_bytes(&values));
        let header = r#"{
            "post.norm":{"dtype":"BF16","shape":[1024],"data_offsets":[0,2048]},
            "post.0.wqkv":{"dtype":"F32","shape":[4],"data_offsets":[2048,2064]},
            "bogus.weight":{"dtype":"F32","shape":[1],"data_offsets":[2064,2068]},
            "post.0.attn_norm":{"dtype":"F32","shape":[1024],"data_offsets":[2068,6164]}
        }"#;
        let dir = TempDir::new("prepared");
        let path = dir.path.join("codec.safetensors");
        std::fs::write(&path, st_image(header, &data)).unwrap();
        let mut source = Source::open(path.to_str().unwrap()).unwrap();
        assert!(source.has("post.0.attn_norm"));
        assert!(source.has("post.norm"));
        assert!(!source.has("post.1.attn_norm"));
        assert_eq!(values, source.read("post.0.attn_norm").unwrap());
        assert_eq!(Err(Error::MissingTensor), source.read("post.1.attn_norm"));
        assert_eq!(Err(Error::BadTensor), source.read("post.norm"));
        assert_eq!(Err(Error::BadTensor), source.read("post.0.wqkv"));
        assert_eq!(Err(Error::BadTensor), source.read("bogus.weight"));
        source.close();

        let missing = Source::open(dir.path.join("missing.safetensors").to_str().unwrap());
        assert!(matches!(
            missing,
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound
        ));
    }

    /// Port-added walk: the native `.pth` fallback maps names through
    /// `codec_map` and validates the result against the schema.
    #[test]
    fn pth_archive_fallback_maps_names_and_validates() {
        let values: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25).collect();
        let storage0 = f32_bytes(&values);
        let storage1 = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let storage2 = f32_bytes(&[7.0]);
        let mut p = Pickle::new();
        p.op(b"\x80\x02}(");
        p.string("quantizer.post_module.layers.0.attention_norm.weight");
        p.tensor("FloatStorage", "0", 1024, 0, &[1024], &[1]);
        p.string("quantizer.post_module.norm.weight");
        p.tensor("FloatStorage", "1", 4, 0, &[4], &[1]);
        p.string("encoder.block.1.block.5.layers.0.attention.wqkv.weight");
        p.tensor("FloatStorage", "2", 1, 0, &[1], &[1]);
        p.op(b"u.");
        let pickle = p.b;
        let archive = zip_bytes(&[
            (b"ckpt/data.pkl", pickle.as_slice()),
            (b"ckpt/data/0", storage0.as_slice()),
            (b"ckpt/data/1", storage1.as_slice()),
            (b"ckpt/data/2", storage2.as_slice()),
        ]);
        let dir = TempDir::new("pth");
        let path = dir.path.join("codec.pth");
        std::fs::write(&path, archive).unwrap();
        let mut source = Source::open(path.to_str().unwrap()).unwrap();
        assert!(matches!(source, Source::Archive(_)));
        assert!(source.has("enc.0.tf.0.wqkv"));
        assert!(!source.has("post.0.attn_norm"));
        assert_eq!(values, source.read("post.0.attn_norm").unwrap());
        assert_eq!(Err(Error::MissingTensor), source.read("post.1.attn_norm"));
        assert_eq!(Err(Error::BadTensor), source.read("post.norm"));
        source.close();
    }
}
