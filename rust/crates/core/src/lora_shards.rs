//! A checkpoint folder read for the merge tools: its shards, quantization
//! table, projection layouts and dense weights.
//!
//! Port of `zig/src/core/lora_shards.zig` (234 lines). Upstream's arena,
//! `Io` and shard file cache become owned paths and byte buffers; the JSON
//! walks keep their keys' order through serde_json's preserve_order.

use crate::checkpoint_names;
use crate::lora_quant as lq;
use crate::quant::{mlx_widths, types as qtypes};
use crate::shard_edit::ShardEditError;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use tensorfold_safetensors::{DType, Error as SafeError, SafeTensors};

/// The merge tool's errors: refusal (already diagnosed on the writer), an
/// OS/JSON/safetensors failure (the name `run` prints), or a shard edit.
#[derive(Debug)]
pub enum Error {
    /// Upstream `error.Refused`: the refusal already printed its line.
    Refused,
    Io(io::Error),
    Json(serde_json::Error),
    Safetensors(SafeError),
    ShardEdit(ShardEditError),
    Quant(lq::Error),
    Merge(crate::lora_merge::Error),
    UnsupportedQuantization,
    MissingTensor,
    UnexpectedTensor,
    NotRegular,
    StreamTooLong,
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::Json(e)
    }
}

impl From<SafeError> for Error {
    fn from(e: SafeError) -> Error {
        Error::Safetensors(e)
    }
}

impl From<ShardEditError> for Error {
    fn from(e: ShardEditError) -> Error {
        Error::ShardEdit(e)
    }
}

impl From<lq::Error> for Error {
    fn from(e: lq::Error) -> Error {
        Error::Quant(e)
    }
}

fn io_name(e: &io::Error) -> &'static str {
    match e.kind() {
        io::ErrorKind::NotFound => "FileNotFound",
        io::ErrorKind::PermissionDenied => "AccessDenied",
        io::ErrorKind::AlreadyExists => "PathAlreadyExists",
        io::ErrorKind::NotADirectory => "NotDir",
        io::ErrorKind::DirectoryNotEmpty => "DirNotEmpty",
        io::ErrorKind::IsADirectory => "IsDir",
        io::ErrorKind::InvalidInput => "InvalidArgument",
        _ => "Unexpected",
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Refused => f.write_str("Refused"),
            Error::Io(e) => f.write_str(io_name(e)),
            Error::Json(e) => f.write_str(match e.classify() {
                serde_json::error::Category::Io => "ReadFailed",
                serde_json::error::Category::Syntax => "SyntaxError",
                serde_json::error::Category::Data => "UnexpectedToken",
                serde_json::error::Category::Eof => "UnexpectedEndOfInput",
            }),
            Error::Safetensors(e) => f.write_str(match e {
                SafeError::BadSafetensors => "BadSafetensors",
                SafeError::UnsupportedDType => "UnsupportedDType",
                SafeError::RankTooHigh => "RankTooHigh",
                SafeError::BadShape => "BadShape",
                SafeError::BadOffsets => "BadOffsets",
                SafeError::BadHeaderLength => "BadHeaderLength",
                SafeError::NotUtf8 => "NotUtf8",
                SafeError::Io => "Io",
                SafeError::OverlappingTensors => "OverlappingTensors",
            }),
            Error::ShardEdit(e) => f.write_str(match e {
                ShardEditError::BadReplacement => "BadReplacement",
                ShardEditError::BadIndex => "BadIndex",
                ShardEditError::BadConfig => "BadConfig",
                ShardEditError::BadSafetensors => "BadSafetensors",
                ShardEditError::MissingTensor => "MissingTensor",
                ShardEditError::ShardWrite => "ShardWrite",
                ShardEditError::SizeChanged => "SizeChanged",
                ShardEditError::Io(e) => io_name(e),
            }),
            Error::Quant(e) => write!(f, "{e}"),
            Error::Merge(e) => write!(f, "{e}"),
            Error::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::NotRegular => f.write_str("NotRegular"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
        }
    }
}

impl std::error::Error for Error {}

/// Says why on `w`, naming the tensor, and returns `Refused`.
///
/// Upstream: `lora_shards.zig:12  pub fn refuse`.
pub fn refuse(w: &mut dyn io::Write, name: &str, why: &str) -> Error {
    let _ = writeln!(w, "merge: {name}: {why}");
    Error::Refused
}

/// Whether directory entry `e` is a regular file, or a symlink to one; a
/// dangling symlink is not.
///
/// Upstream: `lora_shards.zig:18  pub fn isRegular`.
pub fn is_regular(dir: &Path, entry: &fs::DirEntry) -> bool {
    let Ok(kind) = entry.file_type() else {
        return false;
    };
    if kind.is_symlink() {
        fs::metadata(dir.join(entry.file_name()))
            .map(|m| m.is_file())
            .unwrap_or(false)
    } else {
        kind.is_file()
    }
}

fn basename(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Refuses `path` unless it is a regular file or a symlink to one; false
/// when nothing is there.
///
/// Upstream: `lora_shards.zig:24  pub fn requireRegular`.
pub fn require_regular(w: &mut dyn io::Write, path: &Path) -> Result<bool, Error> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(Error::Io(e)),
    };
    if meta.file_type().is_symlink() {
        match fs::metadata(path) {
            Ok(m) if m.is_file() => Ok(true),
            Ok(_) => Err(refuse(
                w,
                &basename(path),
                "not a regular file",
            )),
            Err(_) => Err(refuse(
                w,
                &basename(path),
                "a dangling symlink",
            )),
        }
    } else if meta.is_file() {
        Ok(true)
    } else {
        Err(refuse(
            w,
            &basename(path),
            "not a regular file",
        ))
    }
}

/// A non-empty file name with no separator, not `.` or `..`: a path that
/// stays inside its folder.
///
/// Upstream: `lora_shards.zig:36  pub fn plainName` (via
/// `safetensors.index.plainName` / `checkpoint_names.plainName`).
pub fn plain_name(name: &str) -> bool {
    checkpoint_names::plain_name(name)
}

/// `path` as a JSON object, or none only when it is missing.
///
/// Upstream: `lora_shards.zig:41  pub fn readObject`.
pub fn read_object(
    w: &mut dyn io::Write,
    path: &Path,
) -> Result<Option<Map<String, Value>>, Error> {
    if !require_regular(w, path)? {
        return Ok(None);
    }
    let bytes = fs::read(path)?;
    if bytes.len() > (1 << 26) {
        return Err(Error::StreamTooLong);
    }
    let value: Value = serde_json::from_slice(&bytes)?;
    match value {
        Value::Object(o) => Ok(Some(o)),
        _ => Err(refuse(w, &basename(path), "not a JSON object")),
    }
}

/// A safetensors shard's whole bytes, validated by the shared parser.
#[derive(Debug)]
pub struct ShardFile {
    pub bytes: Vec<u8>,
}

impl ShardFile {
    /// Open and validate a shard (upstream `safetensors.File.open`).
    pub fn open(path: &Path) -> Result<ShardFile, Error> {
        let bytes = fs::read(path)?;
        SafeTensors::parse(&bytes)?;
        Ok(ShardFile { bytes })
    }

    pub fn parse(&self) -> Result<SafeTensors<'_>, Error> {
        Ok(SafeTensors::parse(&self.bytes)?)
    }

    /// The tensor `name` as stored, owned.
    pub fn get(&self, name: &str) -> Result<Option<Tensor>, Error> {
        let st = self.parse()?;
        Ok(st.get(name).map(|t| Tensor::from_st(&t)))
    }

    /// Every tensor name in the header's own order (metadata excluded).
    pub fn names(&self) -> Result<Vec<String>, Error> {
        let header_len = u64::from_le_bytes(
            self.bytes
                .get(0..8)
                .and_then(|b| b.try_into().ok())
                .unwrap_or([0; 8]),
        ) as usize;
        let end = 8usize
            .checked_add(header_len)
            .filter(|&e| e <= self.bytes.len())
            .ok_or(Error::Safetensors(SafeError::BadHeaderLength))?;
        let text = std::str::from_utf8(&self.bytes[8..end])
            .map_err(|_| Error::Safetensors(SafeError::NotUtf8))?;
        let value: Value = serde_json::from_str(text)?;
        let object = value
            .as_object()
            .ok_or(Error::Safetensors(SafeError::BadSafetensors))?;
        Ok(object
            .keys()
            .filter(|k| k.as_str() != "__metadata__")
            .cloned()
            .collect())
    }
}

/// One tensor as read from a shard, owned (upstream `safetensors.Tensor`).
#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl Tensor {
    fn from_st(t: &tensorfold_safetensors::Tensor<'_>) -> Tensor {
        Tensor {
            dtype: t.dtype,
            shape: t.shape.to_vec(),
            bytes: t.data.to_vec(),
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }

    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape.as_slice() == shape
    }
}

/// A checkpoint folder's shards: the index's `weight_map`, or the one
/// `model.safetensors`.
///
/// Upstream: `lora_shards.zig:49  pub const Shards`.
pub struct Shards {
    pub dir: PathBuf,
    pub weight_map: Option<Map<String, Value>>,
    pub files: HashMap<String, ShardFile>,
}

impl Shards {
    /// Upstream: `lora_shards.zig:57  Shards.init`.
    pub fn init(w: &mut dyn io::Write, dir: &Path) -> Result<Shards, Error> {
        let path = dir.join("model.safetensors.index.json");
        let index = read_object(w, &path)?;
        let Some(index) = index else {
            return Ok(Shards {
                dir: dir.to_path_buf(),
                weight_map: None,
                files: HashMap::new(),
            });
        };
        let Some(Value::Object(map)) = index.get("weight_map") else {
            return Err(refuse(
                w,
                "model.safetensors.index.json",
                "no weight_map object",
            ));
        };
        for (name, v) in map {
            let Some(shard) = v.as_str() else {
                return Err(refuse(
                    w,
                    name,
                    "its shard is not a plain file name inside the folder",
                ));
            };
            if !plain_name(shard) {
                return Err(refuse(
                    w,
                    name,
                    "its shard is not a plain file name inside the folder",
                ));
            }
        }
        Ok(Shards {
            dir: dir.to_path_buf(),
            weight_map: Some(map.clone()),
            files: HashMap::new(),
        })
    }

    /// The file name of the shard holding `name`, or none.
    ///
    /// Upstream: `lora_shards.zig:74  Shards.shardOf`.
    pub fn shard_of(&self, name: &str) -> Option<&str> {
        let Some(map) = &self.weight_map else {
            return Some("model.safetensors");
        };
        map.get(name).and_then(Value::as_str)
    }

    /// The shard file `shard`, opened once, or none when the folder has
    /// none.
    ///
    /// Upstream: `lora_shards.zig:81  Shards.open`.
    pub fn open<'a>(
        &'a mut self,
        w: &mut dyn io::Write,
        shard: &str,
    ) -> Result<Option<&'a ShardFile>, Error> {
        if self.files.contains_key(shard) {
            return Ok(self.files.get(shard));
        }
        let path = self.dir.join(shard);
        if !require_regular(w, &path)? {
            return Ok(None);
        }
        let file = match ShardFile::open(&path) {
            Ok(f) => f,
            Err(Error::Safetensors(SafeError::OverlappingTensors)) => {
                return Err(refuse(w, shard, "tensor payload ranges overlap"));
            }
            Err(e) => return Err(e),
        };
        self.files.insert(shard.to_string(), file);
        Ok(self.files.get(shard))
    }

    /// The tensor `name` as stored, or none when the folder has none.
    ///
    /// Upstream: `lora_shards.zig:96  Shards.get`.
    pub fn get(
        &mut self,
        w: &mut dyn io::Write,
        name: &str,
    ) -> Result<Option<Tensor>, Error> {
        let Some(shard) = self.shard_of(name).map(str::to_owned) else {
            return Ok(None);
        };
        let Some(file) = self.open(w, &shard)? else {
            return Ok(None);
        };
        file.get(name)
    }
}

/// One projection a tool works on, with its layout in the shipped
/// checkpoint; `a` and `b` name adapter tensors.
///
/// Upstream: `lora_shards.zig:104  pub const Job`.
#[derive(Clone, Debug)]
pub struct Job {
    pub module: String,
    /// The module's name in the shipped checkpoint, when it differs from the
    /// dense one.
    pub shipped: Option<String>,
    pub a: String,
    pub b: String,
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub dtype: DType,
}

impl Job {
    /// The module's name in the shipped checkpoint (and so in OUT).
    ///
    /// Upstream: `lora_shards.zig:115  Job.shippedName`.
    pub fn shipped_name(&self) -> &str {
        self.shipped.as_deref().unwrap_or(&self.module)
    }
}

/// Module prefix rewrites between a dense source and an MLX conversion:
/// (dense, shipped), tried both ways.
const PREFIX_REWRITES: [(&str, &str); 1] = [("model.language_model.", "language_model.model.")];

/// One module's name in the dense source and in the shipped checkpoint.
///
/// Upstream: `lora_shards.zig:124  pub const Names`.
#[derive(Clone, Debug)]
pub struct Names {
    pub dense: String,
    pub shipped: String,
}

/// `module`'s dense and shipped names, in either namespace: the pair both
/// folders hold a weight for, or SHIPPED's.
///
/// Upstream: `lora_shards.zig:127  pub fn resolve`.
pub fn resolve(
    w: &mut dyn io::Write,
    mut dense: Option<&mut Shards>,
    shipped: &mut Shards,
    module: &str,
) -> Result<Names, Error> {
    let mut cands = vec![Names {
        dense: module.to_string(),
        shipped: module.to_string(),
    }];
    for (dense_prefix, shipped_prefix) in PREFIX_REWRITES {
        if let Some(rest) = module.strip_prefix(dense_prefix) {
            cands.push(Names {
                dense: module.to_string(),
                shipped: format!("{shipped_prefix}{rest}"),
            });
        }
        if let Some(rest) = module.strip_prefix(shipped_prefix) {
            let other = format!("{dense_prefix}{rest}");
            if dense.is_some() {
                cands.push(Names {
                    dense: other,
                    shipped: module.to_string(),
                });
            } else {
                cands.push(Names {
                    dense: module.to_string(),
                    shipped: other,
                });
            }
        }
    }
    let mut found: Vec<Names> = Vec::new();
    let mut list = String::new();
    for c in &cands {
        let sname = format!("{}.weight", c.shipped);
        let in_shipped = shipped.get(w, &sname)?.is_some();
        let Some(d) = dense.as_deref_mut() else {
            if !list.is_empty() {
                list.push_str("; ");
            }
            list.push_str(&format!(
                "{sname} {}",
                if in_shipped { "found" } else { "missing" }
            ));
            if in_shipped {
                found.push(c.clone());
            }
            continue;
        };
        let dname = format!("{}.weight", c.dense);
        let in_dense = d.get(w, &dname)?.is_some();
        if !list.is_empty() {
            list.push_str("; ");
        }
        list.push_str(&format!(
            "dense {dname} {}, shipped {sname} {}",
            if in_dense { "found" } else { "missing" },
            if in_shipped { "found" } else { "missing" }
        ));
        if in_dense && in_shipped {
            found.push(c.clone());
        }
    }
    if found.is_empty() && dense.is_none() {
        return Err(refuse(
            w,
            module,
            &format!(
                "not found in the checkpoint (tried: {list}); a fused projection stores another name"
            ),
        ));
    }
    if found.is_empty() {
        return Err(refuse(
            w,
            module,
            &format!(
                "not found in both the dense base and the shipped checkpoint (tried: {list}); a fused projection stores another name"
            ),
        ));
    }
    if found.len() > 1 {
        return Err(refuse(
            w,
            module,
            &format!("ambiguous: more than one name pair resolves (tried: {list})"),
        ));
    }
    Ok(found.remove(0))
}

/// The quantization table of `dir`'s config.json, refused unless it is MLX
/// affine.
///
/// Upstream: `lora_shards.zig:158  pub fn quantConfig`.
pub fn quant_config(w: &mut dyn io::Write, dir: &Path) -> Result<mlx_widths::Config, Error> {
    let path = dir.join("config.json");
    let Some(cfg) = read_object(w, &path)? else {
        return Err(refuse(w, "config.json", "missing or not an object"));
    };
    let qobj = cfg
        .get("quantization")
        .or_else(|| cfg.get("quantization_config"));
    let Some(qobj) = qobj else {
        return Err(refuse(
            w,
            "config.json",
            "no quantization: the checkpoint is not MLX affine",
        ));
    };
    let Some(qmap) = qobj.as_object() else {
        return Err(refuse(w, "config.json", "quantization is not an object"));
    };
    let qmap = qmap.clone();
    let src = qtypes::Sources {
        root: cfg,
        quantization: qmap,
    };
    match mlx_widths::detect(&src) {
        Ok(Some(q)) => Ok(q),
        Ok(None) => Err(refuse(
            w,
            "config.json",
            "quantization is not MLX affine",
        )),
        Err(_) => Err(Error::UnsupportedQuantization),
    }
}

/// A shipped projection's shape: `n` rows of `k` values in groups of
/// `group`, its weight words as `dtype`.
///
/// Upstream: `lora_shards.zig:166  pub const Layout`.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub dtype: DType,
}

/// `module`'s stored layout in `shipped`, with every leaf present, in one
/// shard, 4-bit and bf16 tables.
///
/// Upstream: `lora_shards.zig:169  pub fn layoutOf`.
pub fn layout_of(
    w: &mut dyn io::Write,
    shipped: &mut Shards,
    quant: &mlx_widths::Config,
    module: &str,
) -> Result<Layout, Error> {
    let leaves = [
        format!("{module}.weight"),
        format!("{module}.scales"),
        format!("{module}.biases"),
    ];
    let Some(shard) = shipped.shard_of(&leaves[0]).map(str::to_owned) else {
        return Err(refuse(
            w,
            &leaves[0],
            "not in the checkpoint: no such quantized tensor (a fused projection stores another name)",
        ));
    };
    let Some(weight) = shipped.get(w, &leaves[0])? else {
        return Err(refuse(
            w,
            &leaves[0],
            "not in the checkpoint: no such tensor",
        ));
    };
    if shipped.get(w, &leaves[1])?.is_none() || shipped.get(w, &leaves[2])?.is_none() {
        return Err(refuse(
            w,
            module,
            "not quantized in the shipped checkpoint: it has no .scales and .biases (norms and embeddings are not merged)",
        ));
    }
    if weight.rank() != 2 {
        return Err(refuse(
            w,
            module,
            &format!(
                "a rank {} tensor: stacked (expert) tensors are not merged, only rank-2 quantized linears",
                weight.rank()
            ),
        ));
    }
    let mut t: Vec<Tensor> = Vec::with_capacity(3);
    for leaf in &leaves {
        let same_shard = shipped.shard_of(leaf).unwrap_or("") == shard;
        if !same_shard {
            return Err(refuse(w, leaf, "not in the shard of its weight"));
        }
        let Some(x) = shipped.get(w, leaf)? else {
            return Err(refuse(
                w,
                leaf,
                "not in the checkpoint: no such quantized tensor",
            ));
        };
        t.push(x);
    }
    let width = match quant.width(module) {
        Ok(width) => width,
        Err(_) => {
            return Err(refuse(w, module, "quantization the merge does not read"));
        }
    };
    if width.bits != 4 {
        return Err(refuse(w, module, "only 4-bit affine is merged"));
    }
    let group = usize::from(width.group);
    if (t[0].dtype != DType::U32 && t[0].dtype != DType::I32) || t[0].rank() != 2 {
        return Err(refuse(w, &leaves[0], "not packed 32-bit words"));
    }
    if t[1].dtype != DType::BF16
        || t[2].dtype != DType::BF16
        || t[1].rank() != 2
        || t[2].rank() != 2
        || t[1].shape != t[2].shape
    {
        return Err(refuse(
            w,
            &leaves[1],
            "scales and biases are not bf16 tables of rank 2 and one shape",
        ));
    }
    let n = t[0].dim(0);
    let Some(k) = t[1].dim(1).checked_mul(group) else {
        return Err(refuse(w, module, "dimensions overflow"));
    };
    if n.checked_mul(k).is_none() {
        return Err(refuse(w, module, "dimensions overflow"));
    }
    if n == 0 || k == 0 {
        return Err(refuse(w, module, "an empty projection"));
    }
    if t[1].dim(0) != n || t[0].dim(1) != k / 8 {
        return Err(refuse(
            w,
            module,
            "packed shape does not match its scales and group",
        ));
    }
    Ok(Layout {
        n,
        k,
        group,
        dtype: t[0].dtype,
    })
}

/// The dense weight of `module`, refused unless an `n` x `k` f32, bf16 or
/// f16 matrix with that many bytes.
///
/// Upstream: `lora_shards.zig:194  pub fn denseTensor`.
pub fn dense_tensor(
    w: &mut dyn io::Write,
    dense: &mut Shards,
    module: &str,
    n: usize,
    k: usize,
) -> Result<Tensor, Error> {
    let name = format!("{module}.weight");
    let Some(t) = dense.get(w, &name)? else {
        return Err(refuse(w, &name, "not in the dense base"));
    };
    if t.rank() != 2 || t.dim(0) != n || t.dim(1) != k {
        return Err(refuse(
            w,
            &name,
            "dense shape does not match the shipped projection",
        ));
    }
    if t.dtype != DType::F32 && t.dtype != DType::BF16 && t.dtype != DType::F16 {
        return Err(refuse(
            w,
            &name,
            "dense dtype is not f32, bf16 or f16",
        ));
    }
    if t.bytes.len() != n * k * t.dtype.size() {
        return Err(refuse(
            w,
            &name,
            "dense payload does not match its shape",
        ));
    }
    Ok(t)
}

fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// The dense weight of `j` as f32, checked against its layout and finite;
/// the caller owns it.
///
/// Upstream: `lora_shards.zig:210  pub fn denseOf`.
pub fn dense_of(
    w: &mut dyn io::Write,
    dense: &mut Shards,
    j: &Job,
) -> Result<Vec<f32>, Error> {
    let t = dense_tensor(w, dense, &j.module, j.n, j.k)?;
    let mut out = vec![0.0f32; j.n * j.k];
    lq::to_f32(t.dtype, &t.bytes, &mut out)?;
    if !all_finite(&out) {
        return Err(refuse(
            w,
            &j.module,
            "the dense weight holds a non-finite value",
        ));
    }
    Ok(out)
}

/// A projection's leaves copied into aligned memory.
///
/// Upstream: `lora_shards.zig:220  pub fn quantOf`.
pub fn quant_of(
    w: &mut dyn io::Write,
    s: &mut Shards,
    j: &Job,
) -> Result<lq::Quant, Error> {
    let mut q = lq::alloc_quant(j.n, j.k, j.group)?;
    let base = j.shipped_name().to_string();
    let weight_name = format!("{base}.weight");
    let Some(t) = s.get(w, &weight_name)? else {
        return Err(Error::MissingTensor);
    };
    if t.bytes.len() != q.words.len() * 4 {
        return Err(Error::UnexpectedTensor);
    }
    for (i, chunk) in t.bytes.chunks_exact(4).enumerate() {
        q.words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for (leaf, dest) in [
        ("scales", &mut q.scales),
        ("biases", &mut q.biases),
    ] {
        let name = format!("{base}.{leaf}");
        let Some(t) = s.get(w, &name)? else {
            return Err(Error::MissingTensor);
        };
        if t.bytes.len() != dest.len() * 2 {
            return Err(Error::UnexpectedTensor);
        }
        for (i, chunk) in t.bytes.chunks_exact(2).enumerate() {
            dest[i] = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
    }
    Ok(q)
}

/// Upstream: `lora_shards.zig:232  pub fn free` (a no-op for owning
/// vectors in the port).
pub fn free(_q: lq::Quant) {}


