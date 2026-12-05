//! A safetensors checkpoint as the planner sees it: files, and every
//! tensor's dtype, shape, byte range and role.
//!
//! Port of `zig/src/cluster/checkpoint.zig` (260 lines). The JSON
//! reading rides serde_json (the established reference-implementation
//! note where upstream hand-rolls std.json); the tensor names ride the
//! port's owned Strings where upstream slices an arena.

use crate::roles;
use serde_json::Value;
use std::collections::HashMap;

/// The checkpoint's dtypes (upstream checkpoint.zig:7 DType).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F16,
    F32,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    U16,
    U32,
    U64,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    Boolean,
}

/// The header's dtype names (upstream checkpoint.zig:9 dtypeOf).
pub fn dtype_of(text: &str) -> Option<DType> {
    match text {
        "BF16" => Some(DType::Bf16),
        "F16" => Some(DType::F16),
        "F32" => Some(DType::F32),
        "F64" => Some(DType::F64),
        "I64" => Some(DType::I64),
        "I32" => Some(DType::I32),
        "I16" => Some(DType::I16),
        "I8" => Some(DType::I8),
        "U8" => Some(DType::U8),
        "U16" => Some(DType::U16),
        "U32" => Some(DType::U32),
        "U64" => Some(DType::U64),
        "F8_E4M3" => Some(DType::F8E4M3),
        "F8_E5M2" => Some(DType::F8E5M2),
        "F8_E8M0" => Some(DType::F8E8M0),
        "BOOL" => Some(DType::Boolean),
        _ => None,
    }
}

/// The dtype's byte width (upstream checkpoint.zig:19 size).
pub fn size(d: DType) -> u64 {
    match d {
        DType::Bf16 | DType::F16 | DType::I16 | DType::U16 => 2,
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::F64 | DType::I64 | DType::U64 => 8,
        DType::I8 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 | DType::Boolean => 1,
    }
}

/// The shape's ceiling (upstream checkpoint.zig:28 max_rank).
pub const MAX_RANK: usize = 4;

/// One tensor's line in the planner's view (upstream checkpoint.zig:30
/// Tensor — the port's owned name).
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub file: u32,
    /// Absolute offset of the tensor's first byte in its file.
    pub start: u64,
    pub bytes: u64,
    pub dtype: DType,
    pub rank: u8,
    pub shape: [u64; MAX_RANK],
    pub class: roles::Class,
}

impl Tensor {
    pub fn rows(&self) -> u64 {
        if self.rank == 0 {
            1
        } else {
            self.shape[0]
        }
    }
}

/// One checkpoint file (upstream checkpoint.zig:46 File — the port's
/// owned name).
#[derive(Clone, Debug, PartialEq)]
pub struct File {
    pub name: String,
    pub size: u64,
    /// The Hub's SHA-256 of the whole file, when the manifest gives it.
    pub sha256: Option<[u8; 32]>,
}

/// The checkpoint's planner view (upstream checkpoint.zig:53
/// Checkpoint).
#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub files: Vec<File>,
    pub tensors: Vec<Tensor>,
}

impl Checkpoint {
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.bytes).sum()
    }

    pub fn file_index(&self, name: &str) -> Option<u32> {
        self.files
            .iter()
            .position(|f| f.name == name)
            .map(|i| i as u32)
    }
}

/// The parse's failures (upstream checkpoint.zig:69 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    BadHeader,
    BadIndex,
    BadDType,
    Inconsistent,
}

/// One safetensors header (the u64 length, then JSON); `bytes` holds at
/// least 8 + that length (upstream checkpoint.zig:72 parseHeader — the
/// absolute starts, the saturating shape product against the byte
/// count, the 64-bit ceilings on the offsets).
pub fn parse_header(file: u32, bytes: &[u8]) -> Result<Vec<Tensor>, CheckpointError> {
    if bytes.len() < 8 {
        return Err(CheckpointError::BadHeader);
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    if n > bytes.len() - 8 {
        return Err(CheckpointError::BadHeader);
    }
    let root: Value =
        serde_json::from_slice(&bytes[8..8 + n]).map_err(|_| CheckpointError::BadHeader)?;
    let root = root.as_object().ok_or(CheckpointError::BadHeader)?;
    let mut out: Vec<Tensor> = Vec::new();
    for (key, v) in root {
        if key == "__metadata__" {
            continue;
        }
        let v = v.as_object().ok_or(CheckpointError::BadHeader)?;
        let dt = dtype_of(str_field(v.get("dtype")).ok_or(CheckpointError::BadHeader)?)
            .ok_or(CheckpointError::BadDType)?;
        let offs = v.get("data_offsets").ok_or(CheckpointError::BadHeader)?;
        let offs = offs.as_array().ok_or(CheckpointError::BadHeader)?;
        if offs.len() != 2 {
            return Err(CheckpointError::BadHeader);
        }
        let begin = uint(&offs[0]).ok_or(CheckpointError::BadHeader)?;
        let end = uint(&offs[1]).ok_or(CheckpointError::BadHeader)?;
        if end < begin || end > u64::MAX - 8 - n as u64 {
            return Err(CheckpointError::BadHeader);
        }
        let mut t = Tensor {
            name: key.clone(),
            file,
            start: 8 + n as u64 + begin,
            bytes: end - begin,
            dtype: dt,
            rank: 0,
            shape: [0; MAX_RANK],
            class: roles::Class {
                role: roles::Role::Other,
                layer: None,
                expert: None,
            },
        };
        let shape = v.get("shape").ok_or(CheckpointError::BadHeader)?;
        let shape = shape.as_array().ok_or(CheckpointError::BadHeader)?;
        if shape.len() > MAX_RANK {
            return Err(CheckpointError::BadHeader);
        }
        // saturating: a zero dimension anywhere still gives 0, and the
        // end check keeps bytes below the overflow cap
        let mut want: u64 = size(dt);
        for (i, d) in shape.iter().enumerate() {
            t.shape[i] = uint(d).ok_or(CheckpointError::BadHeader)?;
            want = want.saturating_mul(t.shape[i]);
        }
        t.rank = shape.len() as u8;
        if want != t.bytes {
            return Err(CheckpointError::Inconsistent);
        }
        t.class = roles::classify(&t.name);
        out.push(t);
    }
    Ok(out)
}

/// The index's weight_map: tensor name to file name (upstream
/// checkpoint.zig:108 parseIndex — the port's HashMap where upstream's
/// insertion-ordered map only feeds a sort).
pub fn parse_index(text: &str) -> Result<HashMap<String, String>, CheckpointError> {
    let root: Value = serde_json::from_str(text).map_err(|_| CheckpointError::BadIndex)?;
    let root = root.as_object().ok_or(CheckpointError::BadIndex)?;
    let map = root.get("weight_map").ok_or(CheckpointError::BadIndex)?;
    let map = map.as_object().ok_or(CheckpointError::BadIndex)?;
    let mut out = HashMap::new();
    for (k, v) in map {
        out.insert(
            k.clone(),
            v.as_str()
                .ok_or(CheckpointError::BadIndex)?
                .to_string(),
        );
    }
    Ok(out)
}

/// Read a checkpoint folder's index (or its one model.safetensors) and
/// every file's header, nothing else (upstream checkpoint.zig:120 load).
pub fn load(dir: &str) -> Result<Checkpoint, CheckpointError> {
    let mut names: Vec<String> = Vec::new();
    let index_path = format!("{dir}/model.safetensors.index.json");
    match std::fs::read_to_string(&index_path) {
        Ok(text) => {
            let map = parse_index(&text)?;
            for f in map.values() {
                if !names.iter().any(|seen| seen == f) {
                    names.push(f.clone());
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            names.push("model.safetensors".to_string());
        }
        Err(_) => return Err(CheckpointError::BadIndex),
    }
    names.sort();
    let mut files: Vec<File> = Vec::new();
    let mut tensors: Vec<Tensor> = Vec::new();
    for (i, f) in names.iter().enumerate() {
        let path = format!("{dir}/{f}");
        let all = std::fs::read(&path).map_err(|_| CheckpointError::BadHeader)?;
        if all.len() < 8 {
            return Err(CheckpointError::BadHeader);
        }
        let n = u64::from_le_bytes(all[..8].try_into().expect("8 bytes")) as usize;
        if n > 1 << 30 {
            return Err(CheckpointError::BadHeader);
        }
        if all.len() < 8 + n {
            return Err(CheckpointError::BadHeader);
        }
        tensors.extend(parse_header(i as u32, &all[..8 + n])?);
        let size = std::fs::metadata(&path)
            .map_err(|_| CheckpointError::BadHeader)?
            .len();
        files.push(File {
            name: f.clone(),
            size,
            sha256: None,
        });
    }
    Ok(Checkpoint { files, tensors })
}

fn str_field(v: Option<&Value>) -> Option<&str> {
    v.and_then(|x| x.as_str())
}

fn uint(v: &Value) -> Option<u64> {
    match v {
        // the u64 range first: sizes past i64::MAX are legal shape
        // entries (upstream's std.json hands them over as number
        // strings, parsed the same way)
        Value::Number(n) => n.as_u64().or_else(|| n.as_i64().filter(|i| *i >= 0).map(|i| i as u64)),
        Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

/// One image spec (upstream's anonymous struct list at checkpoint.zig:172).
pub struct Spec<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [u64],
    pub fill: u8,
}

/// Build a safetensors file image in memory (tests and the loader's
/// fixtures); tensors are laid out in the order given (upstream
/// checkpoint.zig:172 image).
pub fn image(specs: &[Spec]) -> Result<Vec<u8>, CheckpointError> {
    let mut json = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at: u64 = 0;
    for s in specs {
        let dt = dtype_of(s.dtype).ok_or(CheckpointError::BadDType)?;
        let mut n: u64 = size(dt);
        for d in s.shape {
            n = n.saturating_mul(*d);
        }
        json.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
            s.name, s.dtype
        ));
        for (i, d) in s.shape.iter().enumerate() {
            if i != 0 {
                json.push(',');
            }
            json.push_str(&d.to_string());
        }
        json.push_str(&format!(
            "],\"data_offsets\":[{},{}]}}",
            at,
            at + n
        ));
        at += n;
    }
    json.push('}');
    let head = json.as_bytes();
    let mut out = vec![0u8; 8 + head.len() + at as usize];
    out[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
    out[8..8 + head.len()].copy_from_slice(head);
    let mut p = 8 + head.len();
    for s in specs {
        let dt = dtype_of(s.dtype).ok_or(CheckpointError::BadDType)?;
        let mut n: u64 = size(dt);
        for d in s.shape {
            n = n.saturating_mul(*d);
        }
        out[p..p + n as usize].fill(s.fill);
        p += n as usize;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_safetensors_header_gives_absolute_byte_ranges_dtypes_shapes_and_roles() {
        // upstream checkpoint.zig:199's test
        let img = image(&[
            Spec {
                name: "model.layers.3.mlp.experts.7.down_proj.weight_packed",
                dtype: "U8",
                shape: &[8, 4],
                fill: 1,
            },
            Spec {
                name: "model.layers.3.self_attn.o_proj.weight",
                dtype: "BF16",
                shape: &[4, 4],
                fill: 2,
            },
        ])
        .unwrap();
        let ts = parse_header(5, &img).unwrap();
        assert_eq!(ts.len(), 2);
        for t in &ts {
            assert_eq!(t.file, 5);
            let fill: u8 = if t.dtype == DType::U8 { 1 } else { 2 };
            assert!(img[t.start as usize..(t.start + t.bytes) as usize]
                .iter()
                .all(|b| *b == fill));
        }
        assert_eq!(ts[0].class.role, roles::Role::Expert);
        assert_eq!(ts[0].class.expert, Some(7));
        assert_eq!(ts[1].class.role, roles::Role::AttnRow);
        let mut bad = img.clone();
        bad[..8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert_eq!(parse_header(0, &bad), Err(CheckpointError::BadHeader));
    }

    #[test]
    fn byte_counts_and_end_offsets_past_64_bits_are_refused_and_zero_dimensions_still_empty_a_tensor()
     {
        // upstream checkpoint.zig:222's test — the overflow table
        let cases: [(Option<CheckpointError>, &str); 7] = [
            // 2^62 rows of 4 bytes is 2^64 bytes, which wraps to 0: the
            // size of the empty range [0, 0]
            (
                Some(CheckpointError::Inconsistent),
                "{\"t\":{\"dtype\":\"U8\",\"shape\":[4611686018427387904,4],\"data_offsets\":[0,0]}}",
            ),
            // 2^63 elements fit in 64 bits, their 2^64 bytes of BF16 do not
            (
                Some(CheckpointError::Inconsistent),
                "{\"t\":{\"dtype\":\"BF16\",\"shape\":[9223372036854775808],\"data_offsets\":[0,0]}}",
            ),
            // the header's own bytes push a start offset of 2^64 - 1 past
            // 64 bits
            (
                Some(CheckpointError::BadHeader),
                "{\"t\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[18446744073709551615,18446744073709551615]}}",
            ),
            // a consistent tensor whose start fits but whose end, start +
            // bytes, does not
            (
                Some(CheckpointError::BadHeader),
                "{\"t\":{\"dtype\":\"U8\",\"shape\":[18446744073709551615],\"data_offsets\":[0,18446744073709551615]}}",
            ),
            // 2^63 elements, so 2^64 bytes in BF16, before the trailing
            // zero makes the tensor empty
            (
                None,
                "{\"t\":{\"dtype\":\"BF16\",\"shape\":[16777216,16777216,32768,0],\"data_offsets\":[0,0]}}",
            ),
            // the same empty tensor in 117 header bytes at the last end
            // that fits: 8 + 117 + end is 2^64 - 1
            (
                None,
                "{\"t\":{\"dtype\":\"BF16\",\"shape\":[16777216,16777216,32768,0],\"data_offsets\":[18446744073709551490,18446744073709551490]}}",
            ),
            // one byte further in 91 header bytes: the start offset 8 + 91
            // + begin is 2^64
            (
                Some(CheckpointError::BadHeader),
                "{\"t\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[18446744073709551517,18446744073709551517]}}",
            ),
        ];
        for c in cases {
            let mut img = vec![0u8; 8 + c.1.len()];
            img[..8].copy_from_slice(&(c.1.len() as u64).to_le_bytes());
            img[8..].copy_from_slice(c.1.as_bytes());
            match c.0 {
                Some(err) => assert_eq!(parse_header(0, &img), Err(err)),
                None => {
                    let t = &parse_header(0, &img).unwrap()[0];
                    assert_eq!(t.bytes, 0);
                    assert_eq!(&t.shape[..t.rank as usize], &[16777216, 16777216, 32768, 0]);
                }
            }
        }
    }

    #[test]
    fn an_index_maps_tensors_to_files() {
        // upstream checkpoint.zig:254's test
        let map = parse_index(
            "{\"metadata\":{\"total_size\":3},\"weight_map\":{\"a.weight\":\"model-00001-of-00002.safetensors\",\"b\":\"model-00002-of-00002.safetensors\"}}",
        )
        .unwrap();
        assert_eq!(map.get("b").unwrap(), "model-00002-of-00002.safetensors");
        assert_eq!(
            parse_index("{\"weight_map\":3}"),
            Err(CheckpointError::BadIndex)
        );
    }
}
