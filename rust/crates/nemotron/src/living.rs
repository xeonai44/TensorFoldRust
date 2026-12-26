//! Saved lessons as shards beside the model's, a file a lesson (its blocks
//! and router).
//!
//! Port of `zig/src/families/nemotron/living.zig` (183 lines) and its
//! `living_test.zig` case: the host file format, per-lesson shards, metadata
//! check and lesson parse. The backend's opened memory store stays outside
//! this host slice.

use std::fs;
use std::path::Path;

use serde_json::Value;
use tensorfold_core::safetensors::{DType, SafeTensors};
use tensorfold_core::shard_edit::{self, New};

use crate::config::Config;
use crate::learn_shape as shape;

pub const PREFIX: &str = "living-weights-"; // lesson k's file: living-weights-0000k.safetensors, counted from 1
pub const LEGACY: &str = "living-weights.safetensors"; // every lesson in one file, up to version 3
pub const FORMAT: &str = "tensorfold living weights";
pub const VERSION: &str = "4"; // 4: a file a lesson (3 every lesson in one file, 2 counted layers, 1 gated every row)

/// Why a lesson file or its write was refused.
#[derive(Debug)]
pub enum Error {
    BadLivingWeights,
    LivingWeightsFromAnotherVersion,
    Shard(shard_edit::ShardEditError),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadLivingWeights => f.write_str("BadLivingWeights"),
            Error::LivingWeightsFromAnotherVersion => {
                f.write_str("LivingWeightsFromAnotherVersion")
            }
            Error::Shard(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<shard_edit::ShardEditError> for Error {
    fn from(e: shard_edit::ShardEditError) -> Self {
        Error::Shard(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// One layer's blocks as a backend holds them: a [rank, in], b [rank, out]
/// and tau (each block's router offset) (living.zig:12 `Layer`).
pub struct Layer<'a> {
    pub layer: usize,
    pub in_: usize,
    pub out: usize,
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub tau: &'a [f32],
}

/// Lesson k's file name (k from 0), in `buf` (living.zig:15 `fileName`).
#[must_use]
pub fn file_name(k: usize) -> String {
    format!("{PREFIX}{:05}.safetensors", k + 1)
}

fn meta_pairs() -> [(&'static str, &'static str); 5] {
    [
        ("format", FORMAT),
        ("version", VERSION),
        ("block", "16"),
        ("scale", "10"),
        ("a_norm", "0.577"),
    ]
}

/// Writes lessons `first`..`last` a file each, removes any past `last`,
/// skips idle layers; returns the bytes written (living.zig:20 `write`).
///
/// # Errors
/// The shard write or a removal's I/O failure.
pub fn write(
    dir: &Path,
    layers: &[Layer<'_>],
    need: &[f32],
    first: usize,
    last: usize,
) -> Result<usize, Error> {
    let mut bytes: usize = 0;
    for (k, &need_k) in need.iter().enumerate().take(last).skip(first) {
        bytes += write_one(dir, layers, need_k, k)?;
    }
    let mut k = last;
    loop {
        let path = dir.join(file_name(k));
        if fs::remove_file(path).is_err() {
            break;
        }
        k += 1;
    }
    Ok(bytes)
}

fn f32_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_one(dir: &Path, layers: &[Layer<'_>], need: f32, k: usize) -> Result<usize, Error> {
    let rows = shape::BLOCK;
    struct T {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }
    let mut tensors: Vec<T> = Vec::new();
    let mut bytes: usize = 0;
    for l in layers {
        let a = &l.a[k * rows * l.in_..][..rows * l.in_];
        let b = &l.b[k * rows * l.out..][..rows * l.out];
        // the block's first rank is its router's direction, zero where it reads nothing
        if a[..l.in_].iter().all(|&x| x == 0.0) && b.iter().all(|&x| x == 0.0) {
            continue;
        }
        let parts = [
            ("a", a, vec![rows, l.in_]),
            ("b", b, vec![rows, l.out]),
            ("tau", &l.tau[k..k + 1], vec![1]),
        ];
        for (leaf, data, dims) in parts {
            tensors.push(T {
                name: format!("layers.{}.{leaf}", l.layer),
                shape: dims,
                bytes: f32_bytes(data),
            });
            bytes += data.len() * 4;
        }
    }
    tensors.push(T {
        name: "need".to_string(),
        shape: vec![1],
        bytes: f32_bytes(&[need]),
    });
    bytes += 4;
    let path = dir.join(file_name(k));
    let meta = meta_pairs();
    let new: Vec<New<'_>> = tensors
        .iter()
        .map(|t| New {
            name: &t.name,
            dtype: DType::F32,
            shape: &t.shape,
            bytes: &t.bytes,
        })
        .collect();
    shard_edit::create(&path, &meta, &new)?;
    Ok(bytes)
}

/// Lessons `saved` to `blocks` written beside the shards, any past `blocks`
/// removed; returns the bytes written (living.zig:71 `save`, host layer-only
/// form).
///
/// # Errors
/// As [`write`].
pub fn save(dir: &Path, layers: &[Layer<'_>], need: &[f32], saved: usize, blocks: usize) -> Result<usize, Error> {
    write(dir, layers, need, saved.min(blocks), blocks)
}

const META_KEYS: [&str; 5] = ["format", "version", "block", "scale", "a_norm"];

/// The file's header names this format and version, and the block size and
/// scale its block was learned with (living.zig:141 `checkMeta`).
fn check_meta(meta: Option<&Value>) -> Result<(), Error> {
    let got = meta
        .and_then(Value::as_object)
        .ok_or(Error::BadLivingWeights)?;
    let expected = meta_pairs();
    for (key, want) in META_KEYS.iter().zip(expected.iter()) {
        debug_assert_eq!(*key, want.0);
        let v = got.get(*key).ok_or(Error::BadLivingWeights)?;
        let s = v.as_str().ok_or(Error::BadLivingWeights)?;
        if s != want.1 {
            return Err(Error::LivingWeightsFromAnotherVersion);
        }
    }
    Ok(())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// One saved lesson's file bytes (living.zig:109 `Lesson`).
#[derive(Clone, Debug)]
pub struct Lesson {
    bytes: Vec<u8>,
}

/// One layer's block from a lesson (a, b and tau).
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub tau: f32,
}

impl Lesson {
    fn parse(&self) -> Result<SafeTensors<'_>, Error> {
        SafeTensors::parse(&self.bytes).map_err(|_| Error::BadLivingWeights)
    }

    /// The score its router needs at a decision row to act on the reply
    /// (living.zig:112 `need`).
    ///
    /// # Errors
    /// [`Error::BadLivingWeights`] when the tensor is missing or the wrong
    /// shape/dtype.
    pub fn need(&self) -> Result<f32, Error> {
        let parsed = self.parse()?;
        let t = parsed.get("need").ok_or(Error::BadLivingWeights)?;
        if !t.is(DType::F32, &[1]) || t.data.len() != 4 {
            return Err(Error::BadLivingWeights);
        }
        Ok(floats(t.data)[0])
    }

    /// Its block at layer `i`, or None when the lesson leaves that layer be
    /// (living.zig:119 `layer`).
    ///
    /// # Errors
    /// [`Error::BadLivingWeights`] for a malformed block's tensors.
    pub fn layer(&self, c: &Config, i: usize) -> Result<Option<Block>, Error> {
        let parsed = self.parse()?;
        let Some(a) = parsed.get(&format!("layers.{i}.a")) else {
            return Ok(None);
        };
        let b = parsed
            .get(&format!("layers.{i}.b"))
            .ok_or(Error::BadLivingWeights)?;
        let tau = parsed
            .get(&format!("layers.{i}.tau"))
            .ok_or(Error::BadLivingWeights)?;
        if !a.is(DType::F32, &[shape::BLOCK, shape::in_width(c, i)])
            || !b.is(DType::F32, &[shape::BLOCK, c.hidden])
            || !tau.is(DType::F32, &[1])
        {
            return Err(Error::BadLivingWeights);
        }
        let tb = floats(tau.data);
        Ok(Some(Block {
            a: floats(a.data),
            b: floats(b.data),
            tau: tb[0],
        }))
    }
}

/// The model's saved lessons in order (living.zig:136 `Saved`).
#[derive(Debug)]
pub struct Saved {
    pub lessons: Vec<Lesson>,
}

impl Saved {
    pub fn close(&mut self) {
        self.lessons.clear();
    }
}

/// Lesson files from the first until one is missing, or None; an old
/// one-file save is reported, not read (living.zig:147 `open`).
///
/// # Errors
/// [`Error::LivingWeightsFromAnotherVersion`] for a file of another
/// version, or [`Error::BadLivingWeights`] / I/O failure.
pub fn open(dir: &Path) -> Result<Option<Saved>, Error> {
    if dir.join(LEGACY).exists() {
        // the folded-memory check belongs to the backend's store; the host
        // warns and leaves the legacy file unread either way
        eprintln!("slide: {LEGACY} holds lessons saved by an earlier version; they are not read");
    }
    let mut lessons: Vec<Lesson> = Vec::new();
    while lessons.len() < shape::MAX_BLOCKS {
        let path = dir.join(file_name(lessons.len()));
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => return Err(Error::Io(e)),
        };
        let parsed = SafeTensors::parse(&bytes).map_err(|_| Error::BadLivingWeights)?;
        check_meta(parsed.metadata())?;
        lessons.push(Lesson { bytes });
    }
    if lessons.is_empty() {
        return Ok(None);
    }
    Ok(Some(Saved { lessons }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Kind;

    fn temp_dir() -> std::path::PathBuf {
        let base = std::env::temp_dir();
        let unique = format!(
            "tf-living-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = base.join(unique);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_config() -> Config {
        let mut c = Config::new_for_tests();
        c.hidden = 8;
        c.vocab = 16;
        c.layers = 2;
        c.mamba_heads = 2;
        c.mamba_head_dim = 4;
        c.groups = 1;
        c.state = 4;
        c.conv_kernel = 4;
        c.heads = 2;
        c.kv_heads = 1;
        c.head_dim = 4;
        c.experts = 4;
        c.top_k = 2;
        c.expert_width = 4;
        c.shared_width = 8;
        c.routed_scaling = 1.0;
        c.eps = 1e-5;
        c.kinds = vec![Kind::Mamba, Kind::Attention];
        c
    }

    /// Mirrors living_test.zig:12: lessons read back as written, a file
    /// each; a layer a lesson leaves be is left out; a lesson taken back
    /// goes; another version is refused.
    #[test]
    fn lessons_read_back_as_written_a_file_each_a_layer_a_lesson_leaves_be_is_left_out_a_lesson_taken_back_goes_another_version_is_refused()
    {
        let dir = temp_dir();
        let c = test_config();
        let rows = 2 * shape::BLOCK; // two lessons
        let mut a0 = vec![0f32; rows * 8];
        let mut b0 = vec![0f32; rows * 8];
        for (i, (x, y)) in a0.iter_mut().zip(b0.iter_mut()).enumerate() {
            *x = (i + 1) as f32;
            *y = -((i + 1) as f32);
        }
        // layer 1: the first lesson leaves it be, the second reads and changes it
        let mut a1 = vec![0f32; rows * 8];
        let mut b1 = vec![0f32; rows * 8];
        for (x, y) in a1[shape::BLOCK * 8..]
            .iter_mut()
            .zip(b1[shape::BLOCK * 8..].iter_mut())
        {
            *x = 0.5;
            *y = 0.25;
        }
        let tau0 = [0.3f32, 0.4];
        let tau1 = [0.0f32, 0.6];
        let layers = [
            Layer {
                layer: 0,
                in_: 8,
                out: 8,
                a: &a0,
                b: &b0,
                tau: &tau0,
            },
            Layer {
                layer: 1,
                in_: 8,
                out: 8,
                a: &a1,
                b: &b1,
                tau: &tau1,
            },
        ];
        let _ = write(&dir, &layers, &[7.0, 9.0], 0, 1).unwrap();
        let _ = write(&dir, &layers, &[7.0, 9.0], 1, 2).unwrap(); // the second lesson alone: the first file stays
        {
            let mut saved = open(&dir).unwrap().unwrap();
            assert_eq!(2, saved.lessons.len());
            let first = saved.lessons[0].layer(&c, 0).unwrap().unwrap();
            assert_eq!(&a0[..shape::BLOCK * 8], &first.a[..]);
            assert_eq!(&b0[..shape::BLOCK * 8], &first.b[..]);
            assert_eq!(0.3, first.tau);
            assert_eq!(7.0, saved.lessons[0].need().unwrap());
            assert!(saved.lessons[0].layer(&c, 1).unwrap().is_none());
            let second = saved.lessons[1].layer(&c, 1).unwrap().unwrap();
            assert_eq!(&a1[shape::BLOCK * 8..], &second.a[..]);
            assert_eq!(0.6, second.tau);
            assert_eq!(9.0, saved.lessons[1].need().unwrap());
            saved.close();
        }
        // the second lesson taken back: its file goes
        let _ = write(&dir, &layers, &[7.0, 9.0], 1, 1).unwrap();
        {
            let mut saved = open(&dir).unwrap().unwrap();
            assert_eq!(1, saved.lessons.len());
            saved.close();
        }
        let path = dir.join(file_name(0));
        let a_bytes = f32_bytes(&a0[..shape::BLOCK * 8]);
        shard_edit::create(
            &path,
            &[("format", FORMAT), ("version", "0")],
            &[New {
                name: "layers.0.a",
                dtype: DType::F32,
                shape: &[shape::BLOCK, 8],
                bytes: &a_bytes,
            }],
        )
        .unwrap();
        assert!(matches!(
            open(&dir),
            Err(Error::LivingWeightsFromAnotherVersion)
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
