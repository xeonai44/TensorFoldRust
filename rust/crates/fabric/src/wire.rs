//! MCDMA KV handoff protocol 1 (`docs/kv-handoff.md`): the 128-byte
//! little-endian header before every message.
//!
//! Port of `zig/src/fabric/wire.zig` (137 lines). The producer's and
//! decoder's shared wire: the magic, the kinds, the malformed checks in
//! wire.py's words and order, zlib's CRC-32 over DATA payloads, and the
//! prompt digest over little-endian token ids.

/// The magic (upstream wire.zig:5 magic).
pub const MAGIC: &[u8; 4] = b"MKVH";
pub const VERSION: u16 = 1;
/// The header's bytes (upstream wire.zig:7 header_bytes).
pub const HEADER_BYTES: usize = 128;
/// Header flag: `crc` holds the zlib CRC-32 of the payload (upstream
/// wire.zig:9 checked).
pub const CHECKED: u32 = 1;

/// Requests the decoder sends (open, pull, close) and the producer's
/// answers (upstream wire.zig:11 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Open = 1,
    Manifest = 2,
    Wait = 3,
    Error = 4,
    Pull = 5,
    Data = 6,
    Close = 7,
    Ack = 8,
}

impl Kind {
    fn from_u16(v: u16) -> Option<Kind> {
        Some(match v {
            1 => Kind::Open,
            2 => Kind::Manifest,
            3 => Kind::Wait,
            4 => Kind::Error,
            5 => Kind::Pull,
            6 => Kind::Data,
            7 => Kind::Close,
            8 => Kind::Ack,
            _ => return None,
        })
    }

    /// Whether this kind carries a payload (upstream wire.zig:79's
    /// carries switch — open, manifest, error, data).
    fn carries(self) -> bool {
        matches!(self, Kind::Open | Kind::Manifest | Kind::Error | Kind::Data)
    }
}

/// The 128-byte header (upstream wire.zig:12 Header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub handoff: [u8; 16],
    pub frame: u32,
    pub frames: u32,
    pub layer: u32,
    pub flags: u32,
    pub row_start: u64,
    pub rows: u64,
    pub nbytes: u64,
    pub crc: u32,
}

/// Why a message was refused; the text is what MCDMA's own wire.py says
/// (upstream wire.zig:23 Malformed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Malformed {
    Short,
    Foreign,
    Kind,
    Truncated,
}

impl Malformed {
    /// The refusal's text (upstream wire.zig:26 text).
    pub fn text(self, kind: u16) -> String {
        match self {
            Malformed::Short => "message is shorter than a handoff header".to_string(),
            Malformed::Foreign => {
                "message is not a KV handoff protocol 1 header".to_string()
            }
            Malformed::Kind => format!("unknown handoff message kind {kind}"),
            Malformed::Truncated => {
                "handoff payload is shorter than its header says".to_string()
            }
        }
    }
}

impl Header {
    /// The zero header with a kind and handoff (upstream's struct
    /// defaults; the pack's fields ride on top).
    pub fn zero(kind: Kind, handoff: [u8; 16]) -> Header {
        Header {
            kind,
            handoff,
            frame: 0,
            frames: 0,
            layer: 0,
            flags: 0,
            row_start: 0,
            rows: 0,
            nbytes: 0,
            crc: 0,
        }
    }
}

/// The header's bytes (upstream wire.zig:43 pack — the table's offsets,
/// little-endian, the tail zeroed).
pub fn pack(h: &Header) -> [u8; HEADER_BYTES] {
    let mut out = [0u8; HEADER_BYTES];
    out[0..4].copy_from_slice(MAGIC);
    out[4..6].copy_from_slice(&VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&(h.kind as u16).to_le_bytes());
    out[8..24].copy_from_slice(&h.handoff);
    out[24..28].copy_from_slice(&h.frame.to_le_bytes());
    out[28..32].copy_from_slice(&h.frames.to_le_bytes());
    out[32..36].copy_from_slice(&h.layer.to_le_bytes());
    out[36..40].copy_from_slice(&h.flags.to_le_bytes());
    out[40..48].copy_from_slice(&h.row_start.to_le_bytes());
    out[48..56].copy_from_slice(&h.rows.to_le_bytes());
    out[56..64].copy_from_slice(&h.nbytes.to_le_bytes());
    out[64..68].copy_from_slice(&h.crc.to_le_bytes());
    out
}

/// The unpack's answer: the header, or the refusal with the offending
/// kind when the kind is the problem (upstream wire.zig:68 Unpacked).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unpacked {
    Ok(Header),
    Bad { why: Malformed, kind: u16 },
}

/// Parse the header at the start of `msg` with wire.py's checks, in its
/// order (upstream wire.zig:72 unpack — short, foreign, the kind's
/// range, and a payload shorter than its header says for the kinds that
/// carry one).
pub fn unpack(msg: &[u8]) -> Unpacked {
    if msg.len() < HEADER_BYTES {
        return Unpacked::Bad {
            why: Malformed::Short,
            kind: 0,
        };
    }
    if msg[0..4] != *MAGIC
        || u16::from_le_bytes(msg[4..6].try_into().expect("2 bytes")) != VERSION
    {
        return Unpacked::Bad {
            why: Malformed::Foreign,
            kind: 0,
        };
    }
    let raw = u16::from_le_bytes(msg[6..8].try_into().expect("2 bytes"));
    let Some(kind) = Kind::from_u16(raw) else {
        return Unpacked::Bad {
            why: Malformed::Kind,
            kind: raw,
        };
    };
    let h = Header {
        kind,
        handoff: msg[8..24].try_into().expect("16 bytes"),
        frame: u32::from_le_bytes(msg[24..28].try_into().expect("4 bytes")),
        frames: u32::from_le_bytes(msg[28..32].try_into().expect("4 bytes")),
        layer: u32::from_le_bytes(msg[32..36].try_into().expect("4 bytes")),
        flags: u32::from_le_bytes(msg[36..40].try_into().expect("4 bytes")),
        row_start: u64::from_le_bytes(msg[40..48].try_into().expect("8 bytes")),
        rows: u64::from_le_bytes(msg[48..56].try_into().expect("8 bytes")),
        nbytes: u64::from_le_bytes(msg[56..64].try_into().expect("8 bytes")),
        crc: u32::from_le_bytes(msg[64..68].try_into().expect("4 bytes")),
    };
    if kind.carries() && msg.len() - HEADER_BYTES < h.nbytes as usize {
        return Unpacked::Bad {
            why: Malformed::Truncated,
            kind: raw,
        };
    }
    Unpacked::Ok(h)
}

/// The payload after `h`; only kinds that carry one are length-checked
/// by unpack (upstream wire.zig:90 body).
pub fn body<'a>(msg: &'a [u8], h: &Header) -> &'a [u8] {
    let end = HEADER_BYTES + (h.nbytes as usize).min(msg.len() - HEADER_BYTES);
    &msg[HEADER_BYTES..end]
}

/// zlib's CRC-32, as the producer computes over each DATA payload
/// (upstream wire.zig:96 crc32).
pub fn crc32(bytes: &[u8]) -> u32 {
    // zlib's standard IEEE CRC-32, with runtime CPU feature selection.
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

/// SHA-256 of the prompt's token IDs as little-endian uint32 values, in
/// lowercase hex (upstream wire.zig:101 tokenSha256).
pub fn token_sha256(tokens: &[u32]) -> [u8; 64] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    let d = h.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, b) in d.iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test's zero header with a kind (upstream's struct defaults).
    fn test_default(kind: Kind) -> Header {
        Header {
            kind,
            handoff: [0; 16],
            frame: 0,
            frames: 0,
            layer: 0,
            flags: 0,
            row_start: 0,
            rows: 0,
            nbytes: 0,
            crc: 0,
        }
    }

    #[test]
    fn headers_round_trip_and_lay_out_as_the_table_says() {
        // upstream wire.zig:111's test
        let id: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let h = Header {
            kind: Kind::Data,
            handoff: id,
            frame: 3,
            frames: 9,
            layer: 2,
            flags: CHECKED,
            row_start: 16,
            rows: 4,
            nbytes: 8,
            crc: 77,
        };
        let b = pack(&h);
        assert_eq!(&b[0..4], b"MKVH");
        assert_eq!(u16::from_le_bytes(b[6..8].try_into().unwrap()), 6);
        assert_eq!(u32::from_le_bytes(b[64..68].try_into().unwrap()), 77);
        let mut msg = [0u8; HEADER_BYTES + 8];
        msg[..HEADER_BYTES].copy_from_slice(&b);
        assert_eq!(unpack(&msg), Unpacked::Ok(h));
    }

    #[test]
    fn malformed_headers_are_refused_with_wire_pys_reasons() {
        // upstream wire.zig:123's test
        assert_eq!(
            unpack(&[0u8; 10]),
            Unpacked::Bad {
                why: Malformed::Short,
                kind: 0
            }
        );
        let mut foreign = [0u8; HEADER_BYTES];
        foreign[0..4].copy_from_slice(b"XXXX");
        assert_eq!(
            unpack(&foreign),
            Unpacked::Bad {
                why: Malformed::Foreign,
                kind: 0
            }
        );
        let short_data = pack(&Header {
            kind: Kind::Data,
            nbytes: 8,
            ..test_default(Kind::Data)
        });
        assert_eq!(
            unpack(&short_data),
            Unpacked::Bad {
                why: Malformed::Truncated,
                kind: Kind::Data as u16
            }
        );
        let mut odd = pack(&Header {
            kind: Kind::Ack,
            ..test_default(Kind::Ack)
        });
        odd[6..8].copy_from_slice(&42u16.to_le_bytes());
        let bad = match unpack(&odd) {
            Unpacked::Bad { why, kind } => (why, kind),
            Unpacked::Ok(_) => panic!("the unknown kind refuses"),
        };
        assert_eq!(bad.0.text(bad.1), "unknown handoff message kind 42");
        let pull = pack(&Header {
            kind: Kind::Pull,
            nbytes: 99,
            ..test_default(Kind::Pull)
        });
        assert_eq!(
            unpack(&pull),
            Unpacked::Ok(Header {
                kind: Kind::Pull,
                nbytes: 99,
                ..test_default(Kind::Pull)
            })
        );
    }

    #[test]
    fn the_prompt_digest_is_over_little_endian_uint32_ids() {
        // upstream wire.zig:137's test
        use sha2::{Digest, Sha256};
        let mut expect = [0u8; 32];
        let mut h = Sha256::new();
        let bytes = [1u8, 0, 0, 0, 0x70, 0x11, 1, 0];
        h.update(bytes);
        expect.copy_from_slice(&h.finalize());
        let mut want = [0u8; 64];
        for (i, b) in expect.iter().enumerate() {
            want[i * 2..i * 2 + 2].copy_from_slice(format!("{b:02x}").as_bytes());
        }
        assert_eq!(token_sha256(&[1, 70000]), want);
        assert_eq!(crc32(b"hello"), 0x3610_a686);
    }

    #[test]
    fn crc_matches_the_bitwise_reference_across_payload_sizes() {
        fn reference(bytes: &[u8]) -> u32 {
            let mut table = [0u32; 256];
            for (i, entry) in table.iter_mut().enumerate() {
                let mut c = i as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 {
                        0xEDB8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                }
                *entry = c;
            }
            let mut crc = 0xffff_ffffu32;
            for &byte in bytes {
                crc = table[((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8);
            }
            crc ^ 0xffff_ffff
        }

        for size in [0usize, 1, 31, 32, 255, 256, 1024, 65_536] {
            let payload: Vec<u8> = (0..size).map(|i| (i * 37 % 251) as u8).collect();
            assert_eq!(crc32(&payload), reference(&payload), "size {size}");
        }
    }
}
