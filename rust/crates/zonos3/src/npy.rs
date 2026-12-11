//! NumPy .npy arrays (versions 1 to 3, C order, little-endian f4 / i4 / i8)
//! read for the reference checks.
//!
//! Port of `zig/src/families/zonos3/npy.zig` (88 lines).

/// An element kind the reader admits (npy.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    I32,
    I64,
}

/// The reader's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotNpy,
    UnsupportedNpy,
    NotAnInteger,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotNpy => "NotNpy",
            Error::UnsupportedNpy => "UnsupportedNpy",
            Error::NotAnInteger => "NotAnInteger",
        })
    }
}

impl std::error::Error for Error {}

/// One parsed array: its shape, rank, kind and payload bytes (npy.zig:4
/// Array).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Array<'a> {
    pub shape: [usize; 4],
    pub rank: usize,
    pub kind: Kind,
    pub data: &'a [u8],
}

fn word32(data: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(data[i..][..4].try_into().expect("four bytes"))
}

fn word64(data: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(data[i..][..8].try_into().expect("eight bytes"))
}

impl Array<'_> {
    /// The element count.
    pub fn numel(&self) -> usize {
        self.shape[..self.rank].iter().product()
    }

    /// The elements as f32 (npy.zig:17 floats).
    pub fn floats(&self) -> Vec<f32> {
        (0..self.numel())
            .map(|i| match self.kind {
                Kind::F32 => f32::from_bits(word32(self.data, i * 4)),
                Kind::I32 => word32(self.data, i * 4) as i32 as f32,
                Kind::I64 => word64(self.data, i * 8) as i64 as f32,
            })
            .collect()
    }

    /// The elements as i32; float values must be whole numbers
    /// (npy.zig:28 ints).
    ///
    /// # Errors
    /// [`Error::NotAnInteger`] for a fractional or out-of-range value.
    pub fn ints(&self) -> Result<Vec<i32>, Error> {
        (0..self.numel())
            .map(|i| match self.kind {
                Kind::F32 => {
                    let f = f32::from_bits(word32(self.data, i * 4));
                    if f != f.trunc() || f.abs() > 1e9 {
                        return Err(Error::NotAnInteger);
                    }
                    Ok(f as i32)
                }
                Kind::I32 => Ok(word32(self.data, i * 4) as i32),
                Kind::I64 => i32::try_from(word64(self.data, i * 8) as i64)
                    .map_err(|_| Error::NotAnInteger),
            })
            .collect()
    }
}

/// One .npy array from its bytes (npy.zig:44 parse).
///
/// # Errors
/// [`Error::NotNpy`] for a malformed header or payload, or
/// [`Error::UnsupportedNpy`] for Fortran order, another dtype or a rank
/// past four.
pub fn parse(bytes: &[u8]) -> Result<Array<'_>, Error> {
    if bytes.len() < 12 || &bytes[..6] != b"\x93NUMPY" {
        return Err(Error::NotNpy);
    }
    let long = bytes[6] >= 2;
    let hlen = if long {
        u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")) as usize
    } else {
        u16::from_le_bytes(bytes[8..10].try_into().expect("two bytes")) as usize
    };
    let start = if long { 12 } else { 10 };
    if bytes.len() < start + hlen {
        return Err(Error::NotNpy);
    }
    let head = std::str::from_utf8(&bytes[start..start + hlen]).map_err(|_| Error::NotNpy)?;
    if head.find("'fortran_order': False").is_none() {
        return Err(Error::UnsupportedNpy);
    }
    let descr_at = head.find("'descr': '").ok_or(Error::NotNpy)? + "'descr': '".len();
    let descr = &head[descr_at..][..3];
    let (kind, width) = match descr {
        "<f4" => (Kind::F32, 4usize),
        "<i4" => (Kind::I32, 4),
        "<i8" => (Kind::I64, 8),
        _ => return Err(Error::UnsupportedNpy),
    };
    let mut a = Array {
        shape: [1; 4],
        rank: 0,
        kind,
        data: &bytes[start + hlen..],
    };
    let shape_at = head.find("'shape': (").ok_or(Error::NotNpy)? + "'shape': (".len();
    let shape_end = head[shape_at..].find(')').ok_or(Error::NotNpy)? + shape_at;
    for tok in head[shape_at..shape_end]
        .split([',', ' '])
        .filter(|t| !t.is_empty())
    {
        if a.rank == a.shape.len() {
            return Err(Error::UnsupportedNpy);
        }
        a.shape[a.rank] = tok.parse().map_err(|_| Error::NotNpy)?;
        a.rank += 1;
    }
    if a.data.len() != a.numel() * width {
        return Err(Error::NotNpy);
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (npy.zig:72): a version 1 float array.
    #[test]
    fn a_version_1_float_array() {
        let head = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 1), }";
        let mut buf = [0u8; 128];
        buf[..6].copy_from_slice(b"\x93NUMPY");
        buf[6] = 1;
        buf[7] = 0;
        buf[8..10].copy_from_slice(&(head.len() as u16).to_le_bytes());
        buf[10..][..head.len()].copy_from_slice(head.as_bytes());
        let vals = [1.5f32, -2.0];
        for (i, v) in vals.iter().enumerate() {
            buf[10 + head.len() + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        let a = parse(&buf[..10 + head.len() + 8]).unwrap();
        assert_eq!(a.rank, 2);
        assert_eq!(a.numel(), 2);
        assert_eq!(a.floats(), vals);
        // 1.5 has no whole-number i32
        assert_eq!(a.ints(), Err(Error::NotAnInteger));
    }
}
