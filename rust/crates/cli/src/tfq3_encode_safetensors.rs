//! Safetensors admission, exact tensor IO and residual serialization for the
//! native encoder.
//!
//! Port of `zig/src/cli/tfq3_encode_safetensors.zig` (153 lines).

use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde_json::{Map, Value};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// One tensor's place in its shard.
///
/// Upstream: `tfq3_encode_safetensors.zig:5  pub const Tensor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub file: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub off: u64,
    pub len: u64,
}

/// The encoder's refusals (upstream's error set plus the IO and JSON).
#[derive(Debug)]
pub enum Error {
    InvalidSafetensors,
    UnsupportedDtype,
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidSafetensors => f.write_str("InvalidSafetensors"),
            Error::UnsupportedDtype => f.write_str("UnsupportedDtype"),
            Error::Io(e) => e.fmt(f),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::InvalidSafetensors)
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::InvalidSafetensors)
}

fn dtype_bytes(dtype: &str) -> Result<u64, Error> {
    Ok(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return Err(Error::UnsupportedDtype),
    })
}

/// A header object with no duplicate keys (Zig's `duplicate_field_behavior =
/// .error`; serde_json's `Value` would keep the last).
struct UniqueObject(Map<String, Value>);

impl<'de> Deserialize<'de> for UniqueObject {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = UniqueObject;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a safetensors header object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<UniqueObject, A::Error> {
                let mut out = Map::new();
                while let Some((k, v)) = m.next_entry::<String, Value>()? {
                    if out.insert(k.clone(), v).is_some() {
                        return Err(de::Error::custom(format!("duplicate field {k}")));
                    }
                }
                Ok(UniqueObject(out))
            }
        }
        d.deserialize_map(V)
    }
}

/// One shard's tensors appended to `list`.
///
/// Upstream: `tfq3_encode_safetensors.zig:21  pub fn parseFile`.
///
/// # Errors
/// [`Error::InvalidSafetensors`] for a malformed header or overlapping tensor,
/// [`Error::UnsupportedDtype`], or the file's and JSON's own errors.
pub fn parse_file(dir: &Path, file: &str, list: &mut Vec<Tensor>) -> Result<(), Error> {
    let path = dir.join(file);
    // Stream only the header: the tensor bodies stay on disk for
    // `read_bytes`, matching `tfq3_encode_safetensors.zig:21-40`'s bounded
    // live allocation instead of loading a whole shard into memory.
    let mut f = std::fs::File::open(&path)?;
    let file_size = f.metadata()?.len();
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::InvalidSafetensors
        } else {
            Error::Io(e)
        }
    })?;
    let hlen = u64::from_le_bytes(lb);
    let data_base = add(8, hlen)?;
    if hlen == 0 || hlen > (64 << 20) || data_base > file_size {
        return Err(Error::InvalidSafetensors);
    }
    let mut hbytes = vec![0u8; hlen as usize];
    f.read_exact(&mut hbytes).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::InvalidSafetensors
        } else {
            Error::Io(e)
        }
    })?;
    let UniqueObject(obj) = serde_json::from_slice(&hbytes)?;
    for (k, v) in &obj {
        if k == "__metadata__" {
            if !v.is_object() {
                return Err(Error::InvalidSafetensors);
            }
            continue;
        }
        let Value::Object(o) = v else {
            return Err(Error::InvalidSafetensors);
        };
        let dt = o.get("dtype").ok_or(Error::InvalidSafetensors)?;
        let sh = o.get("shape").ok_or(Error::InvalidSafetensors)?;
        let dof = o.get("data_offsets").ok_or(Error::InvalidSafetensors)?;
        let (Value::String(dt), Value::Array(sh), Value::Array(dof)) = (dt, sh, dof) else {
            return Err(Error::InvalidSafetensors);
        };
        if dof.len() != 2 {
            return Err(Error::InvalidSafetensors);
        }
        let (first, last) = match (&dof[0], &dof[1]) {
            (Value::Number(a), Value::Number(b)) => (
                a.as_i64().ok_or(Error::InvalidSafetensors)?,
                b.as_i64().ok_or(Error::InvalidSafetensors)?,
            ),
            _ => return Err(Error::InvalidSafetensors),
        };
        // JSON integers outside i64 never reach a lossy cast: they are refused
        // above.
        if first < 0 || last < first {
            return Err(Error::InvalidSafetensors);
        }
        let o0 = first as u64;
        let o1 = last as u64;
        let len = o1 - o0;
        let end = add(data_base, o1)?;
        if end > file_size {
            return Err(Error::InvalidSafetensors);
        }
        let off = add(data_base, o0)?;
        let mut shape = Vec::with_capacity(sh.len());
        let mut elements: u64 = 1;
        for sv in sh {
            let Value::Number(n) = sv else {
                return Err(Error::InvalidSafetensors);
            };
            let dim = n.as_i64().ok_or(Error::InvalidSafetensors)?;
            if dim < 0 {
                return Err(Error::InvalidSafetensors);
            }
            shape.push(dim as u64);
            elements = mul(elements, dim as u64)?;
        }
        if mul(elements, dtype_bytes(dt)?)? != len {
            return Err(Error::InvalidSafetensors);
        }
        if len != 0 {
            for prior in list.iter() {
                if prior.file != file || prior.len == 0 {
                    continue;
                }
                let prior_end = add(prior.off, prior.len)?;
                if off < prior_end && prior.off < end {
                    return Err(Error::InvalidSafetensors);
                }
            }
        }
        list.push(Tensor {
            name: k.clone(),
            file: file.to_string(),
            dtype: dt.clone(),
            shape,
            off,
            len,
        });
    }
    Ok(())
}

/// One tensor's payload bytes.
///
/// Upstream: `tfq3_encode_safetensors.zig:91  pub fn readBytes`.
///
/// # Errors
/// [`Error::InvalidSafetensors`] when the length or the read does not fit, or
/// the file's own error.
pub fn read_bytes(dir: &Path, t: &Tensor) -> Result<Vec<u8>, Error> {
    let mut f = std::fs::File::open(dir.join(&t.file))?;
    let len = usize::try_from(t.len).map_err(|_| Error::InvalidSafetensors)?;
    let mut buf = vec![0u8; len];
    f.seek(SeekFrom::Start(t.off))?;
    f.read_exact(&mut buf)?;
    Ok(buf)
}

fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits(u32::from(u) << 16)
}

fn f16_bits_to_f32(u: u16) -> f32 {
    let sign = u32::from(u & 0x8000) << 16;
    let exp = u32::from((u >> 10) & 0x1f);
    let mant = u32::from(u & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let value = mant as f32 * f32::from_bits(0x3380_0000);
        return if u & 0x8000 != 0 { -value } else { value };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// A `r` x `c` tensor's values as f32 from its raw BF16, F16 or F32 bytes.
///
/// Upstream: `tfq3_encode_safetensors.zig:113  pub fn decodeF32`.
///
/// # Errors
/// [`Error::UnsupportedDtype`], or [`Error::InvalidSafetensors`] for an
/// oversized shape.
pub fn decode_f32(raw: &[u8], dtype: &str, r: u32, c: u32) -> Result<Vec<f32>, Error> {
    let n = (r as usize)
        .checked_mul(c as usize)
        .ok_or(Error::InvalidSafetensors)?;
    let mut out = vec![0f32; n];
    match dtype {
        "BF16" => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = bf16_to_f32(u16::from_le_bytes(
                    raw[i * 2..][..2].try_into().expect("two"),
                ));
            }
        }
        "F16" => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = f16_bits_to_f32(u16::from_le_bytes(
                    raw[i * 2..][..2].try_into().expect("two"),
                ));
            }
        }
        "F32" => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = f32::from_bits(u32::from_le_bytes(
                    raw[i * 4..][..4].try_into().expect("four"),
                ));
            }
        }
        _ => return Err(Error::UnsupportedDtype),
    }
    Ok(out)
}

/// The residual header: the metadata, then each tensor's escaped name and
/// dtype, shape and offsets, padded to eight bytes.
///
/// Upstream: `tfq3_encode_safetensors.zig:131  pub fn residualHeader`.
///
/// # Errors
/// [`Error::InvalidSafetensors`] when an offset overflows.
pub fn residual_header(list: &[Tensor]) -> Result<Vec<u8>, Error> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"{\"__metadata__\":{\"format\":\"tfq3\"}");
    let mut off: u64 = 0;
    for t in list {
        // the same JSON string escaping Zig's std.json.fmt applies
        let name = serde_json::to_string(&t.name)?;
        let dtype = serde_json::to_string(&t.dtype)?;
        hdr.extend_from_slice(format!(",{name}:{{\"dtype\":{dtype},\"shape\":[").as_bytes());
        for (i, dim) in t.shape.iter().enumerate() {
            if i > 0 {
                hdr.push(b',');
            }
            hdr.extend_from_slice(dim.to_string().as_bytes());
        }
        let end = add(off, t.len)?;
        hdr.extend_from_slice(format!("],\"data_offsets\":[{off},{end}]}}").as_bytes());
        off = end;
    }
    hdr.push(b'}');
    while hdr.len() & 7 != 0 {
        hdr.push(b' ');
    }
    Ok(hdr)
}

/// Write the residual shard: its header then every tensor's bytes.
///
/// Upstream: `tfq3_encode_safetensors.zig:144  pub fn writeResidual`.
///
/// # Errors
/// The IO's, or a tensor read's.
pub fn write_residual(
    src_dir: &Path,
    out_dir: &Path,
    list: &[Tensor],
    hdr: &[u8],
) -> Result<(), Error> {
    let mut f = std::fs::File::create(out_dir.join("residual.safetensors"))?;
    f.write_all(&(hdr.len() as u64).to_le_bytes())?;
    f.write_all(hdr)?;
    for t in list {
        let bytes = read_bytes(src_dir, t)?;
        f.write_all(&bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique temp folder for one walk.
    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tfq3-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// One shard with `header` and `data`.
    fn shard(dir: &Path, file: &str, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(dir.join(file), bytes).expect("shard");
    }

    /// Upstream has no walk for the reader; this one pins a two-tensor shard,
    /// the duplicate refusal, an overlap and the dtype check.
    #[test]
    fn the_shard_is_admitted_and_its_tensors_read() {
        let dir = temp("parse");
        let header = r#"{"__metadata__":{},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]}}"#;
        let mut data = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(&((2.0f32.to_bits() >> 16) as u16).to_le_bytes());
        data.extend_from_slice(&((3.0f32.to_bits() >> 16) as u16).to_le_bytes());
        shard(&dir, "model.safetensors", header, &data);
        let mut list = Vec::new();
        parse_file(&dir, "model.safetensors", &mut list).expect("the shard");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "a");
        assert_eq!(list[0].shape, [2, 2]);
        assert_eq!(list[0].off, 8 + header.len() as u64);
        assert_eq!(list[0].len, 16);
        let bytes = read_bytes(&dir, &list[0]).expect("a's bytes");
        assert_eq!(
            decode_f32(&bytes, "F32", 2, 2).expect("f32"),
            [1.0, 2.0, 3.0, 4.0]
        );
        let bytes = read_bytes(&dir, &list[1]).expect("b's bytes");
        assert_eq!(decode_f32(&bytes, "BF16", 1, 2).expect("bf16"), [2.0, 3.0]);
        assert_eq!(
            decode_f32(&bytes, "I8", 1, 2).err().map(|e| e.to_string()),
            Some("UnsupportedDtype".to_string())
        );

        // duplicate fields are refused
        let dup = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        shard(&dir, "dup.safetensors", dup, &data[..16]);
        assert!(matches!(
            parse_file(&dir, "dup.safetensors", &mut Vec::new()),
            Err(Error::Json(_))
        ));
        // overlapping tensors are refused
        let overlap = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]}}"#;
        shard(&dir, "overlap.safetensors", overlap, &[0u8; 24]);
        assert!(matches!(
            parse_file(&dir, "overlap.safetensors", &mut Vec::new()),
            Err(Error::InvalidSafetensors)
        ));
        // a shape that does not match the byte span is refused
        let short = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#;
        shard(&dir, "short.safetensors", short, &[0u8; 8]);
        assert!(matches!(
            parse_file(&dir, "short.safetensors", &mut Vec::new()),
            Err(Error::InvalidSafetensors)
        ));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Upstream has no walk for the writer; this one pins the header's shape
    /// and the residual shard's bytes.
    #[test]
    fn the_residual_is_written() {
        let dir = temp("residual");
        let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        shard(&dir, "model.safetensors", header, &[0u8; 8]);
        let mut list = Vec::new();
        parse_file(&dir, "model.safetensors", &mut list).expect("the shard");
        let hdr = residual_header(&list).expect("a header");
        assert_eq!(hdr.len() % 8, 0);
        let text = String::from_utf8_lossy(&hdr);
        assert!(text.starts_with("{\"__metadata__\":{\"format\":\"tfq3\"},\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}"));
        write_residual(&dir, &dir, &list, &hdr).expect("the residual");
        let written = std::fs::read(dir.join("residual.safetensors")).expect("read back");
        assert_eq!(
            u64::from_le_bytes(written[0..8].try_into().expect("eight")),
            hdr.len() as u64
        );
        assert_eq!(&written[8..8 + hdr.len()], &hdr[..]);
        assert_eq!(written.len(), 8 + hdr.len() + 8);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
