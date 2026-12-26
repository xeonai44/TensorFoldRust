//! Device plumbing of the Gemma 4 E4B XPU runner: the host safetensors
//! shard-index reader (the mmap, Level Zero device and launches stay gaps).
//!
//! Port of `zig/src/families/gemma4/xpu_dev.zig` (313 lines) — the host
//! `parseShard` surface.

use tensorfold_core::safetensors::{header_size, parse_header};

/// A parsed shard tensor (xpu_dev.zig:19 `Tensor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor<'a> {
    pub name: String,
    pub dtype: String,
    pub shape: [u64; 8],
    pub rank: usize,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSafetensors,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSafetensors => "BadSafetensors",
        })
    }
}

impl std::error::Error for Error {}

/// Appends a safetensors file's tensors as core indexes them (ranges, sizes,
/// overlaps checked) (xpu_dev.zig:37 `parseShard`).
///
/// # Errors
/// [`Error::BadSafetensors`] for a short or malformed header.
pub fn parse_shard<'a>(file: &'a [u8]) -> Result<Vec<Tensor<'a>>, Error> {
    if file.len() < 8 {
        return Err(Error::BadSafetensors);
    }
    let header_len = u64::from_le_bytes(
        file[..8]
            .try_into()
            .map_err(|_| Error::BadSafetensors)?,
    );
    let n = header_size(header_len, file.len() as u64).map_err(|_| Error::BadSafetensors)?;
    let header = std::str::from_utf8(&file[8..8 + n]).map_err(|_| Error::BadSafetensors)?;
    let data = &file[8 + n..];
    let entries = parse_header(header, data.len()).map_err(|_| Error::BadSafetensors)?;
    let mut out = Vec::with_capacity(entries.len());
    for (name, e) in entries {
        let bytes = &data[e.start..e.end];
        let mut shape = [1u64; 8];
        for (i, d) in e.shape.iter().take(8).enumerate() {
            shape[i] = *d as u64;
        }
        out.push(Tensor {
            name,
            dtype: e.dtype.as_str().to_string(),
            shape,
            rank: e.shape.len(),
            bytes,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors xpu_dev.zig:270: a shard header is read as core reads it:
    /// wrong sizes, overlaps and malformed entries are refused, names kept.
    #[test]
    fn a_shard_header_is_read_as_core_reads_it_wrong_sizes_overlaps_and_malformed_entries_are_refused_names_kept()
    {
        let bad: [&str; 5] = [
            "[]",
            "{\"w\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,4]}}",
            "{\"w\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"v\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}}",
            "{\"w\":{\"dtype\":\"Q4\",\"shape\":[4],\"data_offsets\":[0,4]}}",
            "{\"w\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,4],\"data_offsets\":[0,4]}}",
        ];
        for header in bad {
            let mut file = [0u8; 8 + 128];
            file[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
            file[8..8 + header.len()].copy_from_slice(header.as_bytes());
            let slice = &file[..8 + header.len() + 4];
            assert!(parse_shard(slice).is_err(), "{header}");
        }
        let header = "{\"__metadata__\":{\"format\":\"mlx\"},\"w\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[0,4]}}";
        let mut file = vec![0u8; 8 + header.len() + 4];
        file[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        file[8..8 + header.len()].copy_from_slice(header.as_bytes());
        let out = parse_shard(&file).unwrap();
        assert_eq!(1, out.len());
        assert_eq!("BF16", out[0].dtype);
        assert_eq!(2, out[0].rank);
        assert_eq!(4, out[0].bytes.len());
    }
}
