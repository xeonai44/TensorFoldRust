//! A safetensors file's header, read by core (`headerSize`, `parseHeader`)
//! before any tensor is sliced (host-tested).
//!
//! Port of `zig/src/xpu/safetensors.zig` (112 lines). The header reader is the
//! ported core crate's `tensorfold_core::safetensors`; this module maps its
//! entries into the XPU device layer's flat [`Tensor`] record.

use tensorfold_core::safetensors::{self, DType};

pub use crate::dev::Tensor;

/// Upstream: `safetensors.zig:7  pub const Error = error{ BadSafetensors,
/// TensorRank, UnknownDtype } || std.mem.Allocator.Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSafetensors,
    TensorRank,
    UnknownDtype,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSafetensors => "BadSafetensors",
            Error::TensorRank => "TensorRank",
            Error::UnknownDtype => "UnknownDtype",
        })
    }
}

impl std::error::Error for Error {}

/// The header's own spelling of a core dtype ("BF16", "F8_E4M3").
///
/// Upstream: `safetensors.zig:11  pub fn dtypeName`.
#[must_use]
pub fn dtype_name(d: DType) -> &'static str {
    d.as_str()
}

/// Upstream's error remap: an unsupported dtype or rank keeps its own name,
/// every other core refusal is `BadSafetensors`.
fn map_error(error: safetensors::Error) -> Error {
    match error {
        safetensors::Error::UnsupportedDType => Error::UnknownDtype,
        safetensors::Error::RankTooHigh => Error::TensorRank,
        _ => Error::BadSafetensors,
    }
}

/// Appends `file`'s tensors to `out` as core reads the header; their names
/// live in the caller-owned `names` arena (the safe stand-in for upstream's
/// returned `std.heap.ArenaAllocator`).
///
/// Upstream: `safetensors.zig:21  pub fn parse(gpa, file, out)`.
///
/// # Errors
/// [`Error::BadSafetensors`] for a short file, header or payload refusal, or
/// overlap; [`Error::UnknownDtype`] for an unsupported dtype;
/// [`Error::TensorRank`] for a rank past core's ceiling.
pub fn parse<'a>(
    file: &'a [u8],
    out: &mut Vec<Tensor<'a>>,
    names: &'a mut Vec<String>,
) -> Result<(), Error> {
    if file.len() < 8 {
        return Err(Error::BadSafetensors);
    }
    let mut length = [0u8; 8];
    length.copy_from_slice(&file[..8]);
    let n = safetensors::header_size(u64::from_le_bytes(length), file.len() as u64)
        .map_err(map_error)?;
    let data = &file[8 + n..];
    let header = std::str::from_utf8(&file[8..8 + n]).map_err(|_| Error::BadSafetensors)?;
    let entries =
        safetensors::parse_header_options(header, data.len(), safetensors::ParseOptions::default())
            .map_err(map_error)?;
    for (name, _) in &entries {
        names.push(name.clone());
    }
    let names_ref: &'a [String] = names.as_slice();
    for (i, (_, e)) in entries.into_iter().enumerate() {
        let mut shape = [1u64; 8];
        for (s, d) in shape.iter_mut().zip(e.shape.iter()) {
            *s = *d as u64;
        }
        out.push(Tensor {
            name: names_ref[i].as_str(),
            dtype: dtype_name(e.dtype),
            shape,
            rank: e.shape.len(),
            bytes: &data[e.start..e.end],
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's `sample`: a header length, the JSON header bytes and zeroed
    /// data bytes.
    fn sample(header: &str, data_len: usize) -> Vec<u8> {
        let mut f = vec![0u8; 8 + header.len() + data_len];
        f[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        f[8..8 + header.len()].copy_from_slice(header.as_bytes());
        f
    }

    /// Upstream's `expectParse`: the number of tensors parsed.
    fn expect_parse(f: &[u8]) -> Result<usize, Error> {
        let mut out = Vec::new();
        let mut names = Vec::new();
        parse(f, &mut out, &mut names)?;
        Ok(out.len())
    }

    /// Mirrors safetensors.zig:59: a well-formed file gives its tensors.
    #[test]
    fn a_well_formed_file_gives_its_tensors() {
        let f = sample(
            "{\"__metadata__\":{},\"a\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[0,12]}}",
            12,
        );
        assert_eq!(Ok(1), expect_parse(&f));
    }

    /// Mirrors safetensors.zig:64: a header longer than the file is refused.
    #[test]
    fn a_header_longer_than_the_file_is_refused() {
        let mut f = sample("{}", 0);
        f[..8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&f));
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&f[..5]));
    }

    /// Mirrors safetensors.zig:71: offsets past the data, reversed, or not
    /// matching the shape are refused.
    #[test]
    fn offsets_past_the_data_reversed_or_not_matching_the_shape_are_refused() {
        let past = sample(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}",
            8,
        );
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&past));
        let reversed = sample(
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[8,0]}}",
            8,
        );
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&reversed));
        let short = sample(
            "{\"a\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,6]}}",
            8,
        );
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&short));
        let negative = sample(
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[-1],\"data_offsets\":[0,0]}}",
            0,
        );
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&negative));
    }

    /// Mirrors safetensors.zig:82: a missing field or an unknown dtype is
    /// refused.
    #[test]
    fn a_missing_field_or_an_unknown_dtype_is_refused() {
        let no_shape = sample("{\"a\":{\"dtype\":\"U8\",\"data_offsets\":[0,1]}}", 1);
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&no_shape));
        let unknown = sample(
            "{\"a\":{\"dtype\":\"Q4\",\"shape\":[1],\"data_offsets\":[0,1]}}",
            1,
        );
        assert_eq!(Err(Error::UnknownDtype), expect_parse(&unknown));
    }

    /// Mirrors safetensors.zig:89: a rank past core's, overlapping tensors or
    /// a header past core's cap are refused; F8_E8M0 is read.
    #[test]
    fn a_rank_past_cores_overlapping_tensors_or_a_header_past_cores_cap_are_refused_and_f8_e8m0_is_read()
     {
        let rank_six = sample(
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,1],\"data_offsets\":[0,1]}}",
            1,
        );
        assert_eq!(Err(Error::TensorRank), expect_parse(&rank_six));
        let overlap = sample(
            "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}}",
            3,
        );
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&overlap));
        let mut capped = sample("{}", 0);
        capped[..8].copy_from_slice(&(safetensors::MAX_HEADER_BYTES + 1).to_le_bytes());
        assert_eq!(Err(Error::BadSafetensors), expect_parse(&capped));
        let scales = sample(
            "{\"s\":{\"dtype\":\"F8_E8M0\",\"shape\":[2,2],\"data_offsets\":[0,4]}}",
            4,
        );
        assert_eq!(Ok(1), expect_parse(&scales));
    }

    /// Mirrors safetensors.zig:101: tensors keep the header's order, names,
    /// dtype spelling, shape padded with ones and bytes.
    #[test]
    fn tensors_keep_the_headers_order_names_dtype_spelling_shape_padded_with_ones_and_bytes() {
        let f = sample(
            "{\"z\":{\"dtype\":\"F16\",\"shape\":[1,2],\"data_offsets\":[4,8]},\"a\":{\"dtype\":\"F8_E4M3\",\"shape\":[4],\"data_offsets\":[0,4]}}",
            8,
        );
        let mut out = Vec::new();
        let mut names = Vec::new();
        parse(&f, &mut out, &mut names).expect("parse");
        assert_eq!("z", out[0].name);
        assert_eq!("F16", out[0].dtype);
        assert_eq!([1, 2, 1, 1, 1, 1, 1, 1], out[0].shape);
        assert_eq!(2, out[0].rank);
        assert!(std::ptr::eq(
            out[0].bytes.as_ptr(),
            f[f.len() - 4..].as_ptr()
        ));
        assert_eq!("F8_E4M3", out[1].dtype);
    }
}
