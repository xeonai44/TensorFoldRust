//! Ling's bf16 checkpoint tensors, validated by the shared safetensors reader.
//!
//! Port of the host/testable metadata half of `zig/src/families/ling/checkpoint.zig`
//! (85 lines): config read, `model.safetensors.index.json` shard map, safe shard
//! path validation, per-shard header validation and tensor dtype/shape checks.
//! The Metal mapped-buffer loading (`mtl.MappedFile` / `device.bufferNoCopy`)
//! is skipped; `Tensor` carries the shard index and data offset instead of a
//! Metal buffer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use tensorfold_safetensors::{header_size, parse_header, DType, Entry};

use crate::config::{parse, Config, Why};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    BadShardPath,
    MissingTensor,
    BadSafetensors,
    UnsupportedDType,
    MisalignedTensor,
    TensorShape,
    BadIndex,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadShardPath => "BadShardPath",
            Error::MissingTensor => "MissingTensor",
            Error::BadSafetensors => "BadSafetensors",
            Error::UnsupportedDType => "UnsupportedDType",
            Error::MisalignedTensor => "MisalignedTensor",
            Error::TensorShape => "TensorShape",
            Error::BadIndex => "BadIndex",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

/// A resolved tensor: the shard it lives in, its byte offset past the file
/// start (header included, as upstream's `offset`), and its header entry.
///
/// Upstream: `checkpoint.zig:7  pub const Tensor`.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub file: usize,
    pub offset: usize,
    pub entry: Entry,
}

#[derive(Debug)]
struct File {
    path: PathBuf,
    header: Option<HashMap<String, Entry>>,
    data: usize,
}

/// The opened model folder's metadata (upstream `Checkpoint`).
#[derive(Debug)]
pub struct Checkpoint {
    pub config: Option<Config>,
    files: Vec<File>,
    where_: HashMap<String, u32>,
}

impl Checkpoint {
    /// Reads `dir/config.json` and `dir/model.safetensors.index.json`, building
    /// the tensor-to-shard map.
    ///
    /// Upstream: `checkpoint.zig:21  pub fn open`.
    ///
    /// # Errors
    /// [`Error::Io`], [`Error::BadSafetensors`], [`Error::BadIndex`],
    /// [`Error::BadShardPath`], or a config refusal mapped to [`Error::BadIndex`].
    pub fn open(dir: &Path) -> Result<Checkpoint, Error> {
        let config_path = dir.join("config.json");
        let config_text = std::fs::read(&config_path).map_err(|_| Error::Io)?;
        let mut why = Why::default();
        let config = parse(&config_text, &mut why).map_err(|_| Error::BadIndex)?;
        let index_path = dir.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path).map_err(|_| Error::Io)?;
        let parsed: serde_json::Value =
            serde_json::from_str(&text).map_err(|_| Error::BadIndex)?;
        if let Some(map) = parsed.get("weight_map").and_then(serde_json::Value::as_object) {
            for value in map.values() {
                if let Some(file) = value.as_str() {
                    if Path::new(file).is_absolute() || file.contains("..") {
                        return Err(Error::BadShardPath);
                    }
                }
            }
        }
        let map = tensorfold_core::checkpoint_names::weight_map(&parsed)
            .map_err(|_| Error::BadIndex)?;
        let mut files: Vec<File> = Vec::new();
        let mut file_of: HashMap<String, u32> = HashMap::new();
        let mut where_: HashMap<String, u32> = HashMap::new();
        for (name, value) in &map {
            let file = value.as_str().ok_or(Error::BadIndex)?;
            let path = Path::new(file);
            if path.is_absolute() || file.contains("..") {
                return Err(Error::BadShardPath);
            }
            let slot = match file_of.get(file) {
                Some(slot) => *slot,
                None => {
                    let slot = u32::try_from(files.len()).map_err(|_| Error::BadIndex)?;
                    file_of.insert(file.to_string(), slot);
                    files.push(File {
                        path: dir.join(file),
                        header: None,
                        data: 0,
                    });
                    slot
                }
            };
            where_.insert(name.clone(), slot);
        }
        Ok(Checkpoint {
            config: Some(config),
            files,
            where_,
        })
    }

    /// `name` in `dtype` and exact `shape`.
    ///
    /// Upstream: `checkpoint.zig:47  pub fn get`.
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::BadSafetensors`],
    /// [`Error::UnsupportedDType`], [`Error::MisalignedTensor`],
    /// [`Error::TensorShape`], [`Error::Io`].
    pub fn get(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<Tensor, Error> {
        let id = *self.where_.get(name).ok_or(Error::MissingTensor)? as usize;
        if self.files[id].header.is_none() {
            let bytes = std::fs::read(&self.files[id].path).map_err(|_| Error::Io)?;
            if bytes.len() < 8 {
                return Err(Error::BadSafetensors);
            }
            let len = u64::from_le_bytes(bytes[..8].try_into().map_err(|_| Error::BadSafetensors)?);
            let n = header_size(len, bytes.len() as u64).map_err(|_| Error::BadSafetensors)?;
            let data = 8 + n;
            if data > bytes.len() {
                return Err(Error::BadSafetensors);
            }
            let header_text =
                std::str::from_utf8(&bytes[8..data]).map_err(|_| Error::BadSafetensors)?;
            let header =
                parse_header(header_text, bytes.len() - data).map_err(|_| Error::BadSafetensors)?;
            for entry in header.values() {
                if entry.dtype != DType::BF16 && entry.dtype != DType::F32 {
                    return Err(Error::UnsupportedDType);
                }
                if (data + entry.start) % entry.dtype.size() != 0 {
                    return Err(Error::MisalignedTensor);
                }
            }
            self.files[id].data = data;
            self.files[id].header = Some(header);
        }
        let f = &self.files[id];
        let header = f.header.as_ref().ok_or(Error::MissingTensor)?;
        let entry = header.get(name).ok_or(Error::MissingTensor)?;
        if entry.dtype != dtype || entry.shape != shape {
            return Err(Error::TensorShape);
        }
        Ok(Tensor {
            file: id,
            offset: f.data + entry.start,
            entry: entry.clone(),
        })
    }

    /// The shard path of file `id` (for host readers; the Metal port wraps it
    /// in a mapped buffer).
    #[must_use]
    pub fn shard_path(&self, id: usize) -> &Path {
        &self.files[id].path
    }

    #[must_use]
    pub fn file_count(&self) -> usize {
        self.files.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_CONFIG: &[u8] = include_bytes!("../fixtures/tiny_config.json");

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-ling-checkpoint-{}-{}-{tag}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    /// A safetensors image with one bf16 tensor `name` of two elements, padded
    /// to 16 bytes like checkpoint_fixture's.
    fn image(name: &str) -> Vec<u8> {
        let header = format!(
            "{{\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}}}"
        );
        let pad = (16 - (8 + header.len()) % 16) % 16;
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend(std::iter::repeat_n(b' ', pad));
        out.extend_from_slice(&[0u8; 4]);
        out
    }

    #[test]
    fn checkpoint_open_and_get_validate_the_index_headers_and_shape() {
        // Port-added host test (upstream checkpoint.zig:78 is refAllDecls only).
        let dir = scratch("get");
        std::fs::write(dir.join("config.json"), TINY_CONFIG).expect("config");
        std::fs::write(dir.join("model.safetensors"), image("a.weight")).expect("shard");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a.weight":"model.safetensors"}}"#,
        )
        .expect("index");
        let mut ck = Checkpoint::open(&dir).expect("open");
        assert_eq!(1, ck.file_count());
        assert!(ck.config.is_some());
        let t = ck.get("a.weight", DType::BF16, &[2]).expect("tensor");
        assert_eq!(0, t.file);
        assert_eq!(t.offset % 2, 0);
        assert_eq!(
            ck.get("a.weight", DType::F32, &[2]).unwrap_err(),
            Error::TensorShape
        );
        let _ = t;
    }

    #[test]
    fn checkpoint_refuses_missing_tensors_bad_shapes_unsupported_dtypes_and_bad_shard_paths() {
        // Port-added host test.
        let dir = scratch("refusals");
        std::fs::write(dir.join("config.json"), TINY_CONFIG).expect("config");
        std::fs::write(dir.join("model.safetensors"), image("a.weight")).expect("shard");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a.weight":"model.safetensors"}}"#,
        )
        .expect("index");
        let mut ck = Checkpoint::open(&dir).expect("open");
        assert_eq!(
            ck.get("missing", DType::BF16, &[2]).unwrap_err(),
            Error::MissingTensor
        );
        assert_eq!(
            ck.get("a.weight", DType::BF16, &[3]).unwrap_err(),
            Error::TensorShape
        );
        // a shard with an f16 tensor is refused as an unsupported dtype
        let header = "{\"b.weight\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
        let mut img = Vec::new();
        img.extend_from_slice(&(header.len() as u64).to_le_bytes());
        img.extend_from_slice(header.as_bytes());
        img.extend_from_slice(&[0u8; 4]);
        std::fs::write(dir.join("b.safetensors"), img).expect("b shard");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"b.weight":"b.safetensors"}}"#,
        )
        .expect("index b");
        let mut ck = Checkpoint::open(&dir).expect("open b");
        assert_eq!(
            ck.get("b.weight", DType::BF16, &[2]).unwrap_err(),
            Error::UnsupportedDType
        );
        // an absolute or parent-escaping shard path is refused
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a.weight":"../escape.safetensors"}}"#,
        )
        .expect("index bad");
        assert_eq!(Checkpoint::open(&dir).unwrap_err(), Error::BadShardPath);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
