//! A leader step header: 64 little-endian bytes that every step protocol's
//! message starts with.
//!
//! Port of `zig/src/fabric/step/header.zig` (141 lines).

/// "TFSH" in its little-endian bytes (54 46 53 48).
pub const MAGIC: u32 = 0x4853_4654;
pub const VERSION: u16 = 1;
pub const SIZE: usize = 64;

/// What a step does (upstream header.zig:9 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Round = 1,
    State = 2,
    Idle = 3,
    Stop = 4,
    Family = 5,
}

impl Kind {
    fn of(code: u8) -> Option<Kind> {
        match code {
            1 => Some(Kind::Round),
            2 => Some(Kind::State),
            3 => Some(Kind::Idle),
            4 => Some(Kind::Stop),
            5 => Some(Kind::Family),
            _ => None,
        }
    }
}

/// A round's rows: a window (each row's state recorded) or a prompt chunk's
/// rows (upstream header.zig:12 Mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Window = 0,
    Prompt = 1,
}

impl Mode {
    fn of(code: u8) -> Option<Mode> {
        match code {
            0 => Some(Mode::Window),
            1 => Some(Mode::Prompt),
            _ => None,
        }
    }
}

/// The step header's fields (upstream header.zig:14 Header).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub kind: KindDefault,
    /// For `round` only; every other kind carries `window` (0).
    pub mode: Mode,
    /// The leader's header count: a receiver refuses a header that is not
    /// the round it expects.
    pub round: u64,
    /// The first 4 bytes of the agreed group identity digest.
    pub group: u32,
    /// Bit i set: section i follows.
    pub sections: u32,
    /// The row map's entries, and the sum of their rows.
    pub streams: u32,
    pub rows: u32,
    /// Bytes after the header: every section.
    pub bytes: u64,
    /// The family's own step kind (0: none) and its flag word.
    pub family: u32,
    pub family_flags: u32,
}

/// The header's kind, defaulted for `Header::default` (the round).
pub type KindDefault = Kind;

impl Default for Kind {
    fn default() -> Kind {
        Kind::Round
    }
}

/// The header refusals (upstream header.zig:34 HeaderError).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderError {
    NotStepHeader,
    BadVersion,
    BadKind,
    BadMode,
    BadReserved,
    OtherRound,
    OtherGroup,
}

impl std::fmt::Display for HeaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HeaderError::NotStepHeader => "NotStepHeader",
            HeaderError::BadVersion => "BadVersion",
            HeaderError::BadKind => "BadKind",
            HeaderError::BadMode => "BadMode",
            HeaderError::BadReserved => "BadReserved",
            HeaderError::OtherRound => "OtherRound",
            HeaderError::OtherGroup => "OtherGroup",
        })
    }
}

impl std::error::Error for HeaderError {}

/// The 64 wire bytes (upstream header.zig:36 encodeHeader).
pub fn encode_header(h: Header) -> [u8; SIZE] {
    let mut out = [0u8; SIZE];
    out[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    out[4..6].copy_from_slice(&VERSION.to_le_bytes());
    out[6] = h.kind as u8;
    out[7] = h.mode as u8;
    out[8..16].copy_from_slice(&h.round.to_le_bytes());
    out[16..20].copy_from_slice(&h.group.to_le_bytes());
    out[20..24].copy_from_slice(&h.sections.to_le_bytes());
    out[24..28].copy_from_slice(&h.streams.to_le_bytes());
    out[28..32].copy_from_slice(&h.rows.to_le_bytes());
    out[32..40].copy_from_slice(&h.bytes.to_le_bytes());
    out[40..44].copy_from_slice(&h.family.to_le_bytes());
    out[44..48].copy_from_slice(&h.family_flags.to_le_bytes());
    out
}

/// The header in `raw`, refused unless it is this version with a known kind
/// and mode (upstream header.zig:54 decodeHeader).
pub fn decode_header(raw: &[u8; SIZE]) -> Result<Header, HeaderError> {
    if u32::from_le_bytes(raw[0..4].try_into().expect("4 bytes")) != MAGIC {
        return Err(HeaderError::NotStepHeader);
    }
    if u16::from_le_bytes(raw[4..6].try_into().expect("2 bytes")) != VERSION {
        return Err(HeaderError::BadVersion);
    }
    let kind = Kind::of(raw[6]).ok_or(HeaderError::BadKind)?;
    let mode = Mode::of(raw[7]).ok_or(HeaderError::BadMode)?;
    if kind != Kind::Round && mode != Mode::Window {
        return Err(HeaderError::BadMode);
    }
    if raw[48..].iter().any(|b| *b != 0) {
        return Err(HeaderError::BadReserved);
    }
    Ok(Header {
        kind,
        mode,
        round: u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes")),
        group: u32::from_le_bytes(raw[16..20].try_into().expect("4 bytes")),
        sections: u32::from_le_bytes(raw[20..24].try_into().expect("4 bytes")),
        streams: u32::from_le_bytes(raw[24..28].try_into().expect("4 bytes")),
        rows: u32::from_le_bytes(raw[28..32].try_into().expect("4 bytes")),
        bytes: u64::from_le_bytes(raw[32..40].try_into().expect("8 bytes")),
        family: u32::from_le_bytes(raw[40..44].try_into().expect("4 bytes")),
        family_flags: u32::from_le_bytes(raw[44..48].try_into().expect("4 bytes")),
    })
}

/// The round and group a receiver expects next (upstream header.zig:76
/// Context).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub round: u64,
    pub group: u32,
}

/// `h` refused unless it is the round, then the group, that `ctx` expects
/// (upstream header.zig:79 expect).
pub fn expect(h: Header, ctx: Context) -> Result<(), HeaderError> {
    if h.round != ctx.round {
        return Err(HeaderError::OtherRound);
    }
    if h.group != ctx.group {
        return Err(HeaderError::OtherGroup);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_round_trips_with_tfsh_on_the_wire_in_its_design_offsets() {
        // upstream header.zig:86's test
        let h = Header {
            kind: Kind::Round,
            mode: Mode::Prompt,
            round: 0x0102_0304_0506_0708,
            group: 0x0A0B_0C0D,
            sections: 0b1010,
            streams: 3,
            rows: 7,
            bytes: 0x1122_3344_5566_7788,
            family: 9,
            family_flags: 0x8000_0001,
        };
        let raw = encode_header(h);
        assert_eq!(&raw[0..4], b"TFSH");
        assert_eq!(raw[6], 1);
        assert_eq!(raw[7], 1);
        assert_eq!(raw[8], 0x08);
        assert_eq!(raw[16], 0x0D);
        assert_eq!(raw[32], 0x88);
        assert_eq!(raw[44], 0x01);
        assert_eq!(&raw[48..64], &[0u8; 16]);
        assert_eq!(decode_header(&raw), Ok(h));
    }

    #[test]
    fn a_wrong_magic_version_kind_mode_or_reserved_byte_is_refused_by_name() {
        // upstream header.zig:111's test
        let raw = encode_header(Header {
            kind: Kind::State,
            round: 3,
            ..Header::default()
        });
        let mut bad = raw;
        bad[0] ^= 1;
        assert_eq!(decode_header(&bad), Err(HeaderError::NotStepHeader));
        let mut bad = raw;
        bad[4] = 2;
        assert_eq!(decode_header(&bad), Err(HeaderError::BadVersion));
        let mut bad = raw;
        bad[6] = 6;
        assert_eq!(decode_header(&bad), Err(HeaderError::BadKind));
        let mut bad = raw;
        bad[7] = 1; // prompt on a state header
        assert_eq!(decode_header(&bad), Err(HeaderError::BadMode));
        bad[6] = 1; // the same mode on a round is taken
        decode_header(&bad).unwrap();
        bad[7] = 2;
        assert_eq!(decode_header(&bad), Err(HeaderError::BadMode));
        for i in 48..SIZE {
            let mut bad = raw;
            bad[i] = 1;
            assert_eq!(decode_header(&bad), Err(HeaderError::BadReserved), "at {i}");
        }
    }

    #[test]
    fn a_receiver_refuses_another_round_before_another_group() {
        // upstream header.zig:136's test
        let h = Header {
            kind: Kind::Round,
            round: 4,
            group: 7,
            ..Header::default()
        };
        expect(h, Context { round: 4, group: 7 }).unwrap();
        assert_eq!(expect(h, Context { round: 5, group: 8 }), Err(HeaderError::OtherRound));
        assert_eq!(expect(h, Context { round: 4, group: 8 }), Err(HeaderError::OtherGroup));
    }
}
