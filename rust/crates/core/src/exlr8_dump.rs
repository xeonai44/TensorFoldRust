//! Named EXLR8 tensors and complete expert projections as little-endian FP32
//! with hashes.
//!
//! Port of `zig/src/core/exlr8_dump.zig` (103 lines): the deterministic
//! helpers behind `tf-exlr8-dump` — tensor-name listing, plain-float
//! conversion, the little-endian FP32 dump record and the Hugging Face weight
//! name rule. The process entry point (`main`) is tooling and is not ported
//! here; [`USAGE`] keeps its exact help text.

use std::path::Path;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tensorfold_safetensors::{DType, Tensor};

use crate::exlr8_experts::Proj;
use crate::exlr8_metadata::{self as meta, View};
use crate::xxhash64;

/// The CLI usage text (`exlr8_dump.zig:101  usage`).
pub const USAGE: &str = concat!(
    "tf-exlr8-dump list FILE [SUBSTRING]\n",
    "tf-exlr8-dump profile FILE\n",
    "tf-exlr8-dump plain FILE TENSOR OUT\n",
    "tf-exlr8-dump dense FILE MATRIX OUT [ROOT PROFILE NAMESPACE LAYER]\n",
    "tf-exlr8-dump expert ROOT LAYER EXPERT gate|up|down STORE OUT [PROFILE]\n",
);

/// Why a dump helper refused.
#[derive(Debug)]
pub enum Error {
    Usage,
    MissingExlr8Tensor,
    NotExlr8PlainFloat,
    BadExlr8Projection,
    BadExlr8Expert,
    Metadata(meta::Error),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Usage => f.write_str("Usage"),
            Error::MissingExlr8Tensor => f.write_str("MissingExlr8Tensor"),
            Error::NotExlr8PlainFloat => f.write_str("NotExlr8PlainFloat"),
            Error::BadExlr8Projection => f.write_str("BadExlr8Projection"),
            Error::BadExlr8Expert => f.write_str("BadExlr8Expert"),
            Error::Metadata(e) => e.fmt(f),
            Error::Io(e) => write!(f, "{e}"),
            Error::Json(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Metadata(e) => Some(e),
            Error::Io(e) => Some(e),
            Error::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<meta::Error> for Error {
    fn from(e: meta::Error) -> Error {
        Error::Metadata(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::Json(e)
    }
}

fn dtype_tag(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::U8 => "u8",
        DType::I8 => "i8",
        DType::U16 => "u16",
        DType::I16 => "i16",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::U32 => "u32",
        DType::I32 => "i32",
        DType::F32 => "f32",
        DType::U64 => "u64",
        DType::I64 => "i64",
        DType::F64 => "f64",
        DType::F8E4M3 => "f8_e4m3",
        DType::F8E5M2 => "f8_e5m2",
        DType::F8E8M0 => "f8_e8m0",
    }
}

/// One line per non-padding tensor, optionally filtered by a name substring
/// (`exlr8_dump.zig:16  list`). Header order is not preserved by the ported
/// safetensors header map, so lines are sorted by tensor name for a
/// deterministic walk.
pub fn list_lines(view: &View<'_>, substring: Option<&str>) -> Vec<String> {
    let mut names: Vec<&String> = view.names.keys().collect();
    names.sort();
    let mut lines = Vec::new();
    for name in names {
        if name.starts_with("__pad.") {
            continue;
        }
        if let Some(needle) = substring
            && !name.contains(needle)
        {
            continue;
        }
        let entry = &view.names[name];
        let line = json!({
            "tensor": name,
            "dtype": dtype_tag(entry.dtype),
            "shape": entry.shape,
            "bytes": entry.end - entry.start,
        });
        lines.push(line.to_string());
    }
    lines
}

/// Converts an f16, bf16 or f32 tensor to little-endian FP32 values
/// (`exlr8_dump.zig:29  plain`).
///
/// # Errors
/// [`Error::NotExlr8PlainFloat`] for any other dtype.
pub fn plain_values(tensor: &Tensor<'_>) -> Result<Vec<f32>, Error> {
    let count = tensor.data.len() / tensor.dtype.size();
    let mut values = Vec::with_capacity(count);
    match tensor.dtype {
        DType::F16 => {
            for i in 0..count {
                let bits = u16::from_le_bytes(tensor.data[2 * i..][..2].try_into().expect("2 bytes"));
                values.push(crate::exl3_format::f64_of_f16_bits(bits) as f32);
            }
        }
        DType::BF16 => {
            for i in 0..count {
                let bits = u16::from_le_bytes(tensor.data[2 * i..][..2].try_into().expect("2 bytes"));
                values.push(f32::from_bits(u32::from(bits) << 16));
            }
        }
        DType::F32 => {
            for i in 0..count {
                let bits = u32::from_le_bytes(tensor.data[4 * i..][..4].try_into().expect("4 bytes"));
                values.push(f32::from_bits(bits));
            }
        }
        _ => return Err(Error::NotExlr8PlainFloat),
    }
    Ok(values)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0xf)] as char);
    }
    out
}

/// Writes `values` as little-endian FP32 at `path` and the matching JSON
/// record at `<path>.json`, returning the record
/// (`exlr8_dump.zig:92  save`).
///
/// # Errors
/// An I/O or JSON serialization failure.
pub fn save(
    path: &Path,
    file: &str,
    tensor: &str,
    shape: &[usize],
    values: &[f32],
) -> Result<String, Error> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &bytes)?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let mut record = Map::new();
    record.insert("format".to_owned(), json!("exlr8-fp32-dump-v1"));
    record.insert("file".to_owned(), json!(file));
    record.insert("tensor".to_owned(), json!(tensor));
    record.insert("shape".to_owned(), json!(shape));
    record.insert("dtype".to_owned(), json!("F32"));
    record.insert("byte_order".to_owned(), json!("little"));
    record.insert("bytes".to_owned(), json!(bytes.len()));
    record.insert(
        "xxhash64".to_owned(),
        json!(format!("{:016x}", xxhash64::hash(0, &bytes))),
    );
    record.insert("sha256".to_owned(), json!(hex_lower(&digest)));
    let text = serde_json::to_string_pretty(&Value::Object(record))?;
    let mut json_path = path.as_os_str().to_os_string();
    json_path.push(".json");
    std::fs::write(Path::new(&json_path), text.as_bytes())?;
    Ok(text)
}

/// Converts and saves one named plain-float tensor
/// (`exlr8_dump.zig:29  plain` branch).
///
/// # Errors
/// [`Error::MissingExlr8Tensor`], [`Error::NotExlr8PlainFloat`] or an I/O /
/// JSON refusal.
pub fn dump_plain(
    view: &View<'_>,
    file: &str,
    tensor_name: &str,
    out: &Path,
) -> Result<String, Error> {
    let tensor = view
        .get(tensor_name)
        .ok_or(Error::MissingExlr8Tensor)?;
    let values = plain_values(&tensor)?;
    save(out, file, tensor_name, tensor.shape, &values)
}

/// The Hugging Face weight name for a layer projection
/// (`exlr8_dump.zig:82  hfName`).
///
/// # Errors
/// A missing or malformed `expert_names`, `hf_prefix` or `tensor_prefix`
/// metadata value.
pub fn hf_name(
    view: &View<'_>,
    layer: usize,
    expert: usize,
    proj: Proj,
    shared: bool,
) -> Result<String, Error> {
    let key = format!("{}{}", if shared { "shared." } else { "" }, proj.name());
    let pattern = if view.meta.contains_key("expert_names") {
        let names = view.metadata_json("expert_names")?;
        let obj = meta::object(Some(&names))?;
        meta::string(obj.get(&key))?.to_owned()
    } else {
        format!(
            "mlp.{}.{}_proj",
            if shared { "shared_experts" } else { "experts.{e}" },
            proj.name()
        )
    };
    let expanded = pattern.replace("{e}", &expert.to_string());
    let prefix = if let Some(v) = view.meta.get("hf_prefix") {
        meta::string(Some(v))?.to_owned()
    } else {
        let tensor_prefix = if let Some(v) = view.meta.get("tensor_prefix") {
            meta::string(Some(v))?.to_owned()
        } else {
            "model.layers.".to_owned()
        };
        format!("{tensor_prefix}{layer}.")
    };
    Ok(format!("{prefix}{expanded}.weight"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_fixture::{self, Item};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    fn temp_file(tag: &str) -> PathBuf {
        let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "tensorfold-exlr8-dump-{}-{tag}-{n}",
            std::process::id()
        ))
    }

    /// Port-added: plain floats convert from f16, bf16 and f32 little-endian
    /// bytes and every other dtype is refused.
    #[test]
    fn plain_conversion_matches_the_dtypes() {
        let f16_data = [0x00u8, 0x3c]; // 1.0 in f16
        let f16 = Tensor {
            dtype: DType::F16,
            shape: &[1],
            data: &f16_data,
        };
        assert_eq!(plain_values(&f16).unwrap(), vec![1.0f32]);
        let bf16_data = [0x80u8, 0x3f]; // 1.0 in bf16
        let bf16 = Tensor {
            dtype: DType::BF16,
            shape: &[1],
            data: &bf16_data,
        };
        assert_eq!(plain_values(&bf16).unwrap(), vec![1.0f32]);
        let f32_data = (-2.5f32).to_le_bytes();
        let f32t = Tensor {
            dtype: DType::F32,
            shape: &[1],
            data: &f32_data,
        };
        assert_eq!(plain_values(&f32t).unwrap(), vec![-2.5f32]);
        let u8t = Tensor {
            dtype: DType::U8,
            shape: &[1],
            data: &[7u8],
        };
        assert_eq!(
            plain_values(&u8t).unwrap_err().to_string(),
            "NotExlr8PlainFloat"
        );

        let metadata = json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
        });
        let item = Item {
            name: "x",
            dtype: "F16",
            shape: &[1],
            bytes: &f16_data,
        };
        let v = exlr8_fixture::view(&metadata, &[item]).expect("view");
        let out = temp_file("plain");
        let record = dump_plain(&v, "f.safetensors", "x", &out).expect("dumped");
        let dumped = std::fs::read(&out).expect("dump readable");
        assert_eq!(dumped, 1.0f32.to_le_bytes());
        assert!(record.contains("\"tensor\": \"x\""));
        let _ = std::fs::remove_file(&out);
        let mut json_path = out.as_os_str().to_os_string();
        json_path.push(".json");
        let _ = std::fs::remove_file(Path::new(&json_path));
        assert_eq!(
            dump_plain(&v, "f.safetensors", "missing", &out)
                .unwrap_err()
                .to_string(),
            "MissingExlr8Tensor"
        );
    }

    /// Port-added: the saved dump is little-endian FP32 and its JSON record
    /// has the upstream fields and hashes.
    #[test]
    fn save_writes_little_endian_values_and_a_hash_record() {
        let path = temp_file("save");
        let values = [1.0f32, -0.5, 0.25];
        let record = save(&path, "file.safetensors", "a.weight", &[3], &values).expect("saved");
        let bytes = std::fs::read(&path).expect("dump readable");
        let mut want = Vec::new();
        for v in values {
            want.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(bytes, want);
        let parsed: Value = serde_json::from_str(&record).expect("record json");
        assert_eq!(parsed["format"], "exlr8-fp32-dump-v1");
        assert_eq!(parsed["file"], "file.safetensors");
        assert_eq!(parsed["tensor"], "a.weight");
        assert_eq!(parsed["shape"], json!([3]));
        assert_eq!(parsed["dtype"], "F32");
        assert_eq!(parsed["byte_order"], "little");
        assert_eq!(parsed["bytes"], 12);
        assert_eq!(
            parsed["xxhash64"],
            format!("{:016x}", xxhash64::hash(0, &bytes))
        );
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        assert_eq!(parsed["sha256"], hex_lower(&digest));
        let mut json_path = path.as_os_str().to_os_string();
        json_path.push(".json");
        assert_eq!(
            std::fs::read_to_string(Path::new(&json_path)).expect("json readable"),
            record
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(Path::new(&json_path));
    }

    /// Port-added: the Hugging Face name rule uses defaults, prefixes and
    /// `expert_names`, and listing skips `__pad.*` and filters substrings.
    #[test]
    fn hf_name_and_list_lines_follow_metadata() {
        let bytes = [1u8];
        let item = Item {
            name: "t",
            dtype: "U8",
            shape: &[1],
            bytes: &bytes,
        };
        let pad = Item {
            name: "__pad.extra",
            dtype: "U8",
            shape: &[1],
            bytes: &bytes,
        };
        let metadata = json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
        });
        let v = exlr8_fixture::view(&metadata, &[item, pad]).expect("view");
        assert_eq!(
            hf_name(&v, 3, 7, Proj::Gate, false).expect("name"),
            "model.layers.3.mlp.experts.7.gate_proj.weight"
        );
        assert_eq!(
            hf_name(&v, 3, 0, Proj::Down, true).expect("name"),
            "model.layers.3.mlp.shared_experts.down_proj.weight"
        );
        let lines = list_lines(&v, None);
        assert_eq!(lines.len(), 1);
        let line: Value = serde_json::from_str(&lines[0]).expect("line json");
        assert_eq!(line["tensor"], "t");
        assert_eq!(line["dtype"], "u8");
        assert_eq!(line["shape"], json!([1]));
        assert_eq!(line["bytes"], 1);
        assert!(list_lines(&v, Some("missing")).is_empty());
        assert_eq!(list_lines(&v, Some("t")).len(), 1);

        let named_bytes = [2u8];
        let named_item = Item {
            name: "t",
            dtype: "U8",
            shape: &[1],
            bytes: &named_bytes,
        };
        let with_names = json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
            "expert_names": "{\"gate\":\"custom.{e}.gate\"}",
            "tensor_prefix": "text.layers.",
        });
        let v2 = exlr8_fixture::view(&with_names, &[named_item]).expect("view");
        assert_eq!(
            hf_name(&v2, 5, 9, Proj::Gate, false).expect("name"),
            "text.layers.5.custom.9.gate.weight"
        );
        let with_hf_prefix = json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
            "hf_prefix": "fixed.prefix.",
        });
        let bytes2 = [3u8];
        let item2 = Item {
            name: "t",
            dtype: "U8",
            shape: &[1],
            bytes: &bytes2,
        };
        let v3 = exlr8_fixture::view(&with_hf_prefix, &[item2]).expect("view");
        assert_eq!(
            hf_name(&v3, 1, 2, Proj::Up, false).expect("name"),
            "fixed.prefix.mlp.experts.2.up_proj.weight"
        );
    }
}
