//! A stage link's frame header: 32 little-endian bytes (magic, version,
//! kind, round, rows, payload bytes).
//!
//! Port of `zig/src/fabric/stage/frame.zig` (59 lines).

/// "TFST" in its little-endian bytes (54 46 53 54).
pub const MAGIC: u32 = 0x5453_4654;
pub const VERSION: u16 = 1;
pub const SIZE: usize = 32;

/// What a frame carries (upstream frame.zig:9 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Hello = 1,
    Plan = 2,
    Rows = 3,
    Stop = 4,
}

impl Kind {
    fn of(code: u8) -> Option<Kind> {
        match code {
            1 => Some(Kind::Hello),
            2 => Some(Kind::Plan),
            3 => Some(Kind::Rows),
            4 => Some(Kind::Stop),
            _ => None,
        }
    }
}

/// The header's fields (upstream frame.zig:11 Header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    /// The round this frame belongs to; each link's rounds run 1, 2, 3, ...
    /// in order.
    pub round: u64,
    /// The rows a `rows` frame carries (0 for the others).
    pub rows: u32,
    /// Payload bytes after the header.
    pub bytes: u64,
}

/// The header's refusals (upstream frame.zig:21 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    BadMagic,
    BadVersion,
    BadKind,
    TooLarge,
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FrameError::BadMagic => "BadMagic",
            FrameError::BadVersion => "BadVersion",
            FrameError::BadKind => "BadKind",
            FrameError::TooLarge => "TooLarge",
        })
    }
}

impl std::error::Error for FrameError {}

/// The 32 wire bytes (upstream frame.zig:23 encode).
pub fn encode(h: Header) -> [u8; SIZE] {
    let mut out = [0u8; SIZE];
    out[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    out[4..6].copy_from_slice(&VERSION.to_le_bytes());
    out[6] = h.kind as u8;
    out[8..16].copy_from_slice(&h.round.to_le_bytes());
    out[16..20].copy_from_slice(&h.rows.to_le_bytes());
    out[24..32].copy_from_slice(&h.bytes.to_le_bytes());
    out
}

/// A header from `raw`, refused unless it is this link's magic and
/// version, a known kind, and at most `cap` bytes (upstream frame.zig:35
/// decode).
pub fn decode(raw: &[u8; SIZE], cap: u64) -> Result<Header, FrameError> {
    if u32::from_le_bytes(raw[0..4].try_into().expect("4 bytes")) != MAGIC {
        return Err(FrameError::BadMagic);
    }
    if u16::from_le_bytes(raw[4..6].try_into().expect("2 bytes")) != VERSION {
        return Err(FrameError::BadVersion);
    }
    let kind = Kind::of(raw[6]).ok_or(FrameError::BadKind)?;
    let bytes = u64::from_le_bytes(raw[24..32].try_into().expect("8 bytes"));
    if bytes > cap {
        return Err(FrameError::TooLarge);
    }
    Ok(Header {
        kind,
        round: u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes")),
        rows: u32::from_le_bytes(raw[16..20].try_into().expect("4 bytes")),
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_round_trips_with_tfst_on_the_wire_and_a_wrong_magic_version_kind_or_size_is_refused() {
        // upstream frame.zig:44's test
        let h = Header {
            kind: Kind::Rows,
            round: 0x0102_0304_0506_0708,
            rows: 4096,
            bytes: 80 << 20,
        };
        let raw = encode(h);
        assert_eq!(&raw[0..4], b"TFST");
        assert_eq!(decode(&raw, 80 << 20), Ok(h));
        assert_eq!(decode(&raw, (80 << 20) - 1), Err(FrameError::TooLarge));
        let mut bad = raw;
        bad[0] ^= 1;
        assert_eq!(decode(&bad, 1 << 30), Err(FrameError::BadMagic));
        let mut bad = raw;
        bad[4] = 2;
        assert_eq!(decode(&bad, 1 << 30), Err(FrameError::BadVersion));
        let mut bad = raw;
        bad[6] = 9;
        assert_eq!(decode(&bad, 1 << 30), Err(FrameError::BadKind));
    }
}
