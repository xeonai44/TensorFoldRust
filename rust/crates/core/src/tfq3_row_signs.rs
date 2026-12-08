//! PWV3's declared row signs (the host encoding check used by TFQ3 tables).
//! Port of `zig/src/core/tfq3_row_signs.zig:5-17`.

pub const MAGIC: u32 = 0x3153_5254;
pub const LIMIT: u32 = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Encoding {
    Unmarked = 0,
    Absolute = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq3RowSigns,
    AmbiguousTfq3RowSigns,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidTfq3RowSigns => "invalid TFQ3 row-sign declaration",
            Self::AmbiguousTfq3RowSigns => "ambiguous TFQ3 row signs",
        })
    }
}
impl std::error::Error for Error {}

pub fn from_tables(bytes: &[u8]) -> Result<Encoding, Error> {
    if bytes.len() < 40 {
        return Err(Error::InvalidTfq3RowSigns);
    }
    let tag = u32::from_le_bytes(
        bytes[32..36]
            .try_into()
            .map_err(|_| Error::InvalidTfq3RowSigns)?,
    );
    let encoding = u32::from_le_bytes(
        bytes[36..40]
            .try_into()
            .map_err(|_| Error::InvalidTfq3RowSigns)?,
    );
    match (tag, encoding) {
        (0, 0) => Ok(Encoding::Unmarked),
        (MAGIC, 1) => Ok(Encoding::Absolute),
        _ => Err(Error::InvalidTfq3RowSigns),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_markers_pin() {
        assert_eq!(Encoding::Unmarked, from_tables(&[0u8; 40]).unwrap());
        let mut absolute = [0u8; 40];
        absolute[32..36].copy_from_slice(&MAGIC.to_le_bytes());
        absolute[36..40].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(Encoding::Absolute, from_tables(&absolute).unwrap());
        absolute[36..40].copy_from_slice(&2u32.to_le_bytes());
        assert!(from_tables(&absolute).is_err());
        assert!(from_tables(&[0u8; 39]).is_err());
    }
}
