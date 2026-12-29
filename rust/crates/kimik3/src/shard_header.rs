//! Kimi's zero-copy tensor entries, admitted on the host before creating any
//! device buffer.
//!
//! Port of `zig/src/families/kimi_k3/shard_header.zig` (45 lines).

use std::collections::HashMap;
use tensorfold_safetensors::dtype::DType;

/// One admitted tensor: its absolute offset, byte length, dtype and shape
/// (shard_header.zig:4 Entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub offset: usize,
    pub bytes: usize,
    pub dtype: DType,
    pub shape: [u32; 3],
    pub rank: u8,
}

/// The shard's tensors by their short name (shard_header.zig:5 Entries).
pub type Entries = HashMap<String, Entry>;

/// The header's refusals (shard_header.zig's own set over the parser's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSafetensors,
    MisalignedShard,
    MisalignedTensor,
    RankTooHigh,
    UnsupportedDType,
    DuplicateTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSafetensors => "BadSafetensors",
            Error::MisalignedShard => "MisalignedShard",
            Error::MisalignedTensor => "MisalignedTensor",
            Error::RankTooHigh => "RankTooHigh",
            Error::UnsupportedDType => "UnsupportedDType",
            Error::DuplicateTensor => "DuplicateTensor",
        })
    }
}

impl std::error::Error for Error {}

/// The name under the model's own prefixes, or none for another tower
/// (shard_header.zig:7 shortName).
pub fn short_name(name: &str) -> Option<&str> {
    for prefix in ["language_model.model.", "language_model."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            return Some(rest);
        }
    }
    None
}

/// Every `language_model.` tensor of a whole shard, its offset absolute and
/// its shape bounded (shard_header.zig:14 parse).
///
/// # Errors
/// A short or malformed header, a data region not 8-aligned, a rank above
/// three, a dtype the kernels do not read, an unaligned tensor, or a
/// duplicate short name.
pub fn parse(bytes: &[u8]) -> Result<Entries, Error> {
    if bytes.len() < 8 {
        return Err(Error::BadSafetensors);
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
    let data = 8 + tensorfold_safetensors::header_size(header_len, bytes.len() as u64)
        .map_err(|_| Error::BadSafetensors)?;
    if data % 8 != 0 {
        return Err(Error::MisalignedShard);
    }
    let header = std::str::from_utf8(&bytes[8..data]).map_err(|_| Error::BadSafetensors)?;
    let parsed = tensorfold_safetensors::parse_header_prefix(
        header,
        bytes.len() - data,
        Some("language_model."),
    )
    .map_err(|_| Error::BadSafetensors)?;
    let mut out = Entries::new();
    for (key, value) in parsed {
        let Some(name) = short_name(&key) else {
            continue;
        };
        if value.shape.len() > 3 {
            return Err(Error::RankTooHigh);
        }
        let mut entry = Entry {
            offset: data + value.start,
            bytes: value.end - value.start,
            dtype: value.dtype,
            shape: [1; 3],
            rank: value.shape.len() as u8,
        };
        if !matches!(entry.dtype, DType::BF16 | DType::F32 | DType::U8) {
            return Err(Error::UnsupportedDType);
        }
        for (i, dim) in value.shape.iter().enumerate() {
            entry.shape[i] = u32::try_from(*dim).map_err(|_| Error::BadSafetensors)?;
        }
        if entry.offset % 8 != 0 {
            return Err(Error::MisalignedTensor);
        }
        if out.insert(name.to_owned(), entry).is_some() {
            return Err(Error::DuplicateTensor);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors image: the header padded so the data region is 8-aligned.
    fn image(entries: &[(&str, &str)], data: &[u8]) -> Vec<u8> {
        let mut header = String::from("{");
        for (i, (name, spec)) in entries.iter().enumerate() {
            header.push_str(if i == 0 { "" } else { "," });
            header.push_str(&format!("\"{name}\":{spec}"));
        }
        header.push('}');
        while (8 + header.len()) % 8 != 0 {
            header.push(' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    /// A safetensors image with the header padded to 8 bytes with spaces, as
    /// `shard_header_test.zig:4 sample` builds it.
    fn sample(json: &str, data_len: usize) -> Vec<u8> {
        let n = (json.len() + 7) & !7;
        let mut bytes = vec![0u8; 8 + n + data_len];
        bytes[..8].copy_from_slice(&(n as u64).to_le_bytes());
        bytes[8..8 + json.len()].copy_from_slice(json.as_bytes());
        bytes[8 + json.len()..8 + n].fill(b' ');
        bytes
    }

    /// Upstream: `shard_header_test.zig:14  test "security: Kimi refuses
    /// tensors whose claimed shape exceeds their stored payload"`.
    #[test]
    fn security_kimi_refuses_tensors_whose_claimed_shape_exceeds_their_stored_payload() {
        let bytes = sample(
            r#"{"language_model.model.x":{"dtype":"BF16","shape":[8],"data_offsets":[0,2]}}"#,
            2,
        );
        assert_eq!(parse(&bytes), Err(Error::BadSafetensors));
    }

    /// Upstream: `shard_header_test.zig:22  test "security: Kimi refuses short
    /// headers and overflowing header lengths without trapping"`.
    #[test]
    fn security_kimi_refuses_short_headers_and_overflowing_header_lengths_without_trapping() {
        assert_eq!(parse(&[]), Err(Error::BadSafetensors));
        let bytes = u64::MAX.to_le_bytes();
        assert_eq!(parse(&bytes), Err(Error::BadSafetensors));
    }

    /// Upstream: `shard_header_test.zig:31  test "security: Kimi refuses
    /// malformed tensor fields before using union members"`.
    #[test]
    fn security_kimi_refuses_malformed_tensor_fields_before_using_union_members() {
        for json in [
            "[]",
            r#"{"language_model.x":42}"#,
            r#"{"language_model.x":{"dtype":"BF16","shape":[1],"data_offsets":[0]}}"#,
            r#"{"language_model.x":{"dtype":"BF16","shape":[-1],"data_offsets":[0,2]}}"#,
        ] {
            assert_eq!(
                parse(&sample(json, 2)),
                Err(Error::BadSafetensors),
                "json {json}"
            );
        }
    }

    /// Upstream: `shard_header_test.zig:41  test "Kimi preserves admitted
    /// zero-copy offsets and skips vision layouts"`.
    #[test]
    fn kimi_preserves_admitted_zero_copy_offsets_and_skips_vision_layouts() {
        let bytes = sample(
            concat!(
                r#"{"vision.patch":{"dtype":"BF16","shape":[1,1,1,1,1,1],"data_offsets":[0,8]},"#,
                r#""language_model.model.x":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}"#
            ),
            16,
        );
        let entries = parse(&bytes).expect("the header is admitted");
        assert_eq!(entries.len(), 1);
        let entry = entries.get("x").expect("x is admitted");
        assert_eq!(entry.offset, bytes.len() - 8);
        assert_eq!(entry.bytes, 8);
        assert_eq!(&entry.shape[..entry.rank as usize], &[2, 2]);
        assert_eq!(entry.dtype, DType::BF16);
    }

    /// Port-added: pins the admission and further refusals; upstream's four
    /// security walks in `shard_header_test.zig` are mirrored above.
    #[test]
    fn a_shard_admits_its_model_tensors_and_refuses_every_malformed_one() {
        let good = image(
            &[
                (
                    "language_model.model.a",
                    r#"{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}"#,
                ),
                (
                    "language_model.b",
                    r#"{"dtype":"U8","shape":[4],"data_offsets":[8,12]}"#,
                ),
                (
                    "other.c",
                    r#"{"dtype":"U8","shape":[8],"data_offsets":[12,20]}"#,
                ),
            ],
            &[0u8; 24],
        );
        let entries = parse(&good).unwrap();
        assert_eq!(entries.len(), 2);
        let a = entries["a"];
        assert_eq!((a.dtype, a.rank), (DType::BF16, 1));
        assert_eq!(a.shape, [2, 1, 1]);
        assert_eq!(a.bytes, 4);
        assert_eq!(entries["b"].offset % 8, 0);

        // a rank above three
        let high = image(
            &[(
                "language_model.model.a",
                r#"{"dtype":"U8","shape":[1,1,1,1],"data_offsets":[0,1]}"#,
            )],
            &[0u8; 8],
        );
        assert_eq!(parse(&high), Err(Error::RankTooHigh));
        // a dtype the kernels do not read
        let odd = image(
            &[(
                "language_model.model.a",
                r#"{"dtype":"F16","shape":[2],"data_offsets":[0,4]}"#,
            )],
            &[0u8; 8],
        );
        assert_eq!(parse(&odd), Err(Error::UnsupportedDType));
        // two spellings of one short name
        let twice = image(
            &[
                (
                    "language_model.model.a",
                    r#"{"dtype":"U8","shape":[8],"data_offsets":[0,8]}"#,
                ),
                (
                    "language_model.a",
                    r#"{"dtype":"U8","shape":[8],"data_offsets":[8,16]}"#,
                ),
            ],
            &[0u8; 16],
        );
        assert_eq!(parse(&twice), Err(Error::DuplicateTensor));
        // a tensor not on an eight-byte boundary
        let skewed = image(
            &[(
                "language_model.model.a",
                r#"{"dtype":"U8","shape":[4],"data_offsets":[4,8]}"#,
            )],
            &[0u8; 8],
        );
        assert_eq!(parse(&skewed), Err(Error::MisalignedTensor));
        // a data region not aligned (header padded by one)
        let mut unaligned = (9u64).to_le_bytes().to_vec();
        unaligned.extend_from_slice(b"{\"a\":1}  ");
        assert_eq!(parse(&unaligned), Err(Error::MisalignedShard));
        assert_eq!(parse(&[0u8; 4]), Err(Error::BadSafetensors));
    }
}
