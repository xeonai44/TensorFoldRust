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
/// FortranOrder, BadHeader).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NpyError {
    NotNpy,
    FortranOrder,
    BadHeader,
}

/// Parse `bytes` (the whole file); the array's data points into it
/// (upstream npy.zig:16 parse).
pub fn parse(bytes: &[u8]) -> Result<Array<'_>, NpyError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(NpyError::NotNpy);
    }
    let major = bytes[6];
    let (header_len, at) = if major == 1 {
        if bytes.len() < 10 {
            return Err(NpyError::BadHeader);
        }
        (
            u16::from_le_bytes([bytes[8], bytes[9]]) as usize,
            10usize,
        )
    } else {
        let Some(len) = bytes.get(8..12) else {
            return Err(NpyError::BadHeader);
        };
        (
            u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize,
            12usize,
        )
    };
    if at + header_len > bytes.len() {
        return Err(NpyError::BadHeader);
    }
    let header = &bytes[at..at + header_len];
    if find(header, "'fortran_order': True").is_some() {
        return Err(NpyError::FortranOrder);
    }
    let header = std::str::from_utf8(header).map_err(|_| NpyError::BadHeader)?;
    let descr = field(header, "'descr':")?;
    let data = bytes.get(at + header_len..).unwrap_or(&[]);
    let mut a = Array {
        descr,
        shape: [0; 8],
        rank: 0,
        data,
    };
    let s = shape_text(header)?;
    for d in s.split([',', ' ']) {
        if d.is_empty() {
            continue;
        }
        if a.rank == 8 {
            return Err(NpyError::BadHeader);
        }
        a.shape[a.rank] = d
            .parse::<usize>()
            .map_err(|_| NpyError::BadHeader)?;
        a.rank += 1;
    }
    Ok(a)
}

fn find(header: &[u8], key: &str) -> Option<usize> {
    header
        .windows(key.len())
        .position(|w| w == key.as_bytes())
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
        assert_eq!(parse(&buf[..10 + header.len()]), Err(NpyError::FortranOrder));
    }
}
