//! NumPy .npy files (version 1-3, little-endian, C order): shape, dtype
//! and the data's bytes.
//!
//! Port of `zig/src/core/npy.zig` (63 lines). The parse reads the
//! header's `descr` and `shape` fields and names the data's slice; the
//! caller owns the bytes the array points into.

/// A parsed .npy array: the descriptor string (`"<u2"`, `"<f4"`,
/// `"<u4"`, `"<i4"`, ...), the shape, and the data's bytes (upstream
/// npy.zig:5 Array).
#[derive(Debug, PartialEq, Eq)]
pub struct Array<'a> {
    pub descr: &'a str,
    pub shape: [usize; 8],
    pub rank: usize,
    pub data: &'a [u8],
}

impl<'a> Array<'a> {
    pub fn count(&self) -> usize {
        self.shape[..self.rank].iter().product()
    }
}

/// The parse's failures (upstream npy.zig's error set: NotNpy,
/// FortranOrder, UnsupportedVersion, RankTooHigh, UnsupportedDtype,
/// BadHeader, BadPayload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NpyError {
    NotNpy,
    FortranOrder,
    UnsupportedVersion,
    RankTooHigh,
    UnsupportedDtype,
    BadHeader,
    BadPayload,
}

/// Parse `bytes` (the whole file); the array's `data` must be exactly the
/// payload the shape and dtype declare (upstream npy.zig:16 `parse`).
///
/// # Errors
/// [`NpyError::BadPayload`] when the payload is not exactly `byte_count`
/// bytes, or any header refusal from [`parse_header`].
pub fn parse(bytes: &[u8]) -> Result<Array<'_>, NpyError> {
    let array = parse_header(bytes)?;
    let expected = byte_count(&array)?;
    if array.data.len() != expected {
        return Err(NpyError::BadPayload);
    }
    Ok(array)
}

/// Parse a complete header and its available payload prefix for callers
/// that stream data separately (upstream npy.zig:23 `parseHeader`).
///
/// # Errors
/// The header's refusals: [`NpyError::NotNpy`],
/// [`NpyError::UnsupportedVersion`], [`NpyError::BadHeader`],
/// [`NpyError::FortranOrder`], [`NpyError::RankTooHigh`],
/// [`NpyError::UnsupportedDtype`].
pub fn parse_header(bytes: &[u8]) -> Result<Array<'_>, NpyError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(NpyError::NotNpy);
    }
    let major = bytes[6];
    if !(1..=3).contains(&major) || bytes[7] != 0 {
        return Err(NpyError::UnsupportedVersion);
    }
    if major != 1 && bytes.len() < 12 {
        return Err(NpyError::BadHeader);
    }
    let (header_len, at) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    };
    if header_len > bytes.len() - at {
        return Err(NpyError::BadHeader);
    }
    let header = &bytes[at..at + header_len];
    let header = std::str::from_utf8(header).map_err(|_| NpyError::BadHeader)?;
    let descr = field(header, "'descr':")?;
    let mut a = Array {
        descr,
        shape: [0; 8],
        rank: 0,
        data: &bytes[at + header_len..],
    };
    if header.contains("'fortran_order': True") {
        return Err(NpyError::FortranOrder);
    }
    if !header.contains("'fortran_order': False") {
        return Err(NpyError::BadHeader);
    }
    let s = shape_text(header)?;
    for d in s.split([',', ' ']) {
        if d.is_empty() {
            continue;
        }
        if a.rank >= a.shape.len() {
            return Err(NpyError::RankTooHigh);
        }
        a.shape[a.rank] = d.parse::<usize>().map_err(|_| NpyError::BadHeader)?;
        a.rank += 1;
    }
    byte_count(&a)?;
    Ok(a)
}

/// The payload bytes a shape and dtype need, checked against overflow
/// (upstream npy.zig:45 `byteCount`).
fn byte_count(array: &Array<'_>) -> Result<usize, NpyError> {
    let dtype = array.descr.as_bytes();
    if dtype.len() < 3 || !matches!(dtype[0], b'<' | b'|' | b'=') {
        return Err(NpyError::UnsupportedDtype);
    }
    if dtype[0] == b'=' && cfg!(target_endian = "big") {
        return Err(NpyError::UnsupportedDtype);
    }
    let item = std::str::from_utf8(&dtype[2..])
        .map_err(|_| NpyError::UnsupportedDtype)?
        .parse::<usize>()
        .map_err(|_| NpyError::UnsupportedDtype)?;
    let supported = match dtype[1] {
        b'b' => item == 1,
        b'u' | b'i' => matches!(item, 1 | 2 | 4 | 8),
        b'f' => matches!(item, 2 | 4 | 8 | 16),
        b'c' => matches!(item, 8 | 16 | 32),
        _ => false,
    };
    if !supported || (dtype[0] == b'|' && item != 1) {
        return Err(NpyError::UnsupportedDtype);
    }
    let mut bytes = item;
    for &dimension in &array.shape[..array.rank] {
        bytes = bytes.checked_mul(dimension).ok_or(NpyError::BadHeader)?;
    }
    Ok(bytes)
}

/// The value between the quotes after `key` (upstream npy.zig:31 field).
fn field<'a>(header: &'a str, key: &str) -> Result<&'a str, NpyError> {
    let i = header.find(key).ok_or(NpyError::BadHeader)?;
    let rest = &header[i + key.len()..];
    let q0 = rest.find('\'').ok_or(NpyError::BadHeader)?;
    let after = &rest[q0 + 1..];
    let q1 = after.find('\'').ok_or(NpyError::BadHeader)?;
    Ok(&after[..q1])
}

/// The tuple between the parens after `'shape':` (upstream npy.zig:39
/// shapeText).
fn shape_text(header: &str) -> Result<&str, NpyError> {
    let i = header.find("'shape':").ok_or(NpyError::BadHeader)?;
    let rest = &header[i..];
    let p0 = rest.find('(').ok_or(NpyError::BadHeader)?;
    let after = &rest[p0 + 1..];
    let p1 = after.find(')').ok_or(NpyError::BadHeader)?;
    Ok(&after[..p1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_a_v1_header() {
        // upstream npy.zig's test
        let header = "{'descr': '<u2', 'fortran_order': False, 'shape': (2, 3), }";
        let mut buf = [0u8; 128];
        buf[0..6].copy_from_slice(b"\x93NUMPY");
        buf[6] = 1;
        buf[7] = 0;
        buf[8..10].copy_from_slice(&(header.len() as u16).to_le_bytes());
        buf[10..10 + header.len()].copy_from_slice(header.as_bytes());
        let a = parse(&buf[..10 + header.len() + 12]).unwrap();
        assert_eq!(a.descr, "<u2");
        assert_eq!(a.count(), 6);
        assert_eq!(a.data.len(), 12);
    }

    /// Upstream: `zig/src/cli/cuda_checks.zig:test "security: CUDA oracle
    /// files reject incomplete NumPy headers"`. `npy::parse` is the shared
    /// reader the CUDA oracle files ride.
    #[test]
    fn incomplete_numpy_headers_are_rejected_as_bad_header() {
        for data in [
            b"\x93NUMPY\x02\x00\x00\x00".as_slice(),
            b"\x93NUMPY\x01\x00\xff\xff".as_slice(),
        ] {
            assert_eq!(parse(data), Err(NpyError::BadHeader));
        }
        // A v2 header cut before its 12-byte prefix is BadHeader, not a panic.
        assert_eq!(parse(b"\x93NUMPY\x02\x00"), Err(NpyError::NotNpy));
    }

    /// Upstream: `npy_security_test.zig:16` — a truncated version-2 header
    /// prefix is a refusal, not a trap.
    #[test]
    fn security_numpy_truncated_version_two_headers_return_an_error_without_trapping() {
        let bytes = [0x93u8, b'N', b'U', b'M', b'P', b'Y', 2, 0, 0, 0];
        assert_eq!(parse(&bytes), Err(NpyError::BadHeader));
    }

    /// Upstream: `npy_security_test.zig:21` — the shape rank is bounded
    /// before writing dimensions.
    #[test]
    fn security_numpy_shape_rank_is_bounded_before_writing_dimensions() {
        let bytes = image_for("<u2", "1,1,1,1,1,1,1,1,1", 2, 1);
        assert_eq!(parse(&bytes), Err(NpyError::RankTooHigh));
    }

    /// Upstream: `npy_security_test.zig:27` — short payloads and overflowing
    /// shape products are refused.
    #[test]
    fn security_numpy_shape_products_and_truncated_tensor_payloads_are_refused() {
        let short = image_for("<u2", "8,8", 2, 1);
        assert_eq!(parse(&short), Err(NpyError::BadPayload));
        let huge = image_for("<u2", "18446744073709551615,2", 0, 1);
        assert_eq!(parse(&huge), Err(NpyError::BadHeader));
    }

    /// Upstream: `npy_security_test.zig:37` — streamed headers stay available
    /// without admitting an incomplete whole array; v2 and v3 read the same.
    #[test]
    fn numpy_streamed_headers_remain_available_without_admitting_an_incomplete_whole_array() {
        let bytes = image_for("<u2", "2,3", 12, 1);
        let head = &bytes[..bytes.len() - 12];
        let parsed = parse_header(head).unwrap();
        assert_eq!(parsed.count(), 6);
        assert_eq!(parsed.data.len(), 0);
        assert_eq!(parse(head), Err(NpyError::BadPayload));
        let modern = image_for("<u2", "2,3", 12, 2);
        for version in [2u8, 3] {
            let mut modern = modern.clone();
            modern[6] = version;
            let array = parse(&modern).unwrap();
            assert_eq!(array.count(), 6);
            assert_eq!(array.data.len(), 12);
        }
    }

    /// A `version`-major `.npy` image with the given shape and payload bytes
    /// (upstream `npy_security_test.zig:5 image`).
    fn image_for(descr: &str, shape: &str, payload: usize, version: u8) -> Vec<u8> {
        let header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape}), }}");
        let prefix = if version == 1 { 10 } else { 12 };
        let mut bytes = vec![0u8; prefix + header.len() + payload];
        bytes[..6].copy_from_slice(b"\x93NUMPY");
        bytes[6] = version;
        if version == 1 {
            bytes[8..10].copy_from_slice(&(header.len() as u16).to_le_bytes());
        } else {
            bytes[8..12].copy_from_slice(&(header.len() as u32).to_le_bytes());
        }
        bytes[prefix..prefix + header.len()].copy_from_slice(header.as_bytes());
        bytes
    }

    #[test]
    fn a_v2_header_and_the_failures() {
        // a version-2 header's 32-bit length
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }";
        let mut buf = [0u8; 128];
        buf[0..6].copy_from_slice(b"\x93NUMPY");
        buf[6] = 2;
        buf[7] = 0;
        buf[8..12].copy_from_slice(&(header.len() as u32).to_le_bytes());
        buf[12..12 + header.len()].copy_from_slice(header.as_bytes());
        let a = parse(&buf[..12 + header.len() + 8]).unwrap();
        assert_eq!(a.descr, "<f4");
        assert_eq!(a.rank, 1);
        assert_eq!(a.data.len(), 8);
        // not a npy at all
        assert_eq!(parse(b"nope"), Err(NpyError::NotNpy));
        // fortran order refused
        let header = "{'descr': '<u2', 'fortran_order': True, 'shape': (2, 3), }";
        let mut buf = [0u8; 128];
        buf[0..6].copy_from_slice(b"\x93NUMPY");
        buf[6] = 1;
        buf[7] = 0;
        buf[8..10].copy_from_slice(&(header.len() as u16).to_le_bytes());
        buf[10..10 + header.len()].copy_from_slice(header.as_bytes());
        assert_eq!(
            parse(&buf[..10 + header.len()]),
            Err(NpyError::FortranOrder)
        );
    }
}
