//! The rank control channel's 40-byte frame header (`TFR1`): kind, sequence,
//! object, arg, payload bytes and flags, little-endian.
//!
//! Port of the host header codec of
//! `zig/src/families/flashnext/cuda_rank_wire.zig` (`max_payload` `:9`,
//! `Kind` `:10`, `Header.encode` `:19`, `Header.decode` `:32`). The Linux TCP
//! `Link`/auth/poll helpers from `:47` onward are platform/network bound and stay
//! unported; this module carries the pure host wire codec only.

/// The most payload bytes one frame may announce (upstream `cuda_rank_wire.zig:9`
/// `max_payload`).
pub const MAX_PAYLOAD: u32 = 1 << 20;

/// The control kinds (upstream `cuda_rank_wire.zig:10  pub const Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Hello = 1,
    Ready = 2,
    Create = 3,
    Forward = 4,
    Round = 5,
    DropSeq = 6,
    Save = 7,
    Restore = 8,
    DropSnap = 9,
    Stop = 10,
    Ack = 11,
    Verify = 12,
    Keep = 13,
    Media = 14,
    VerifyMany = 15,
}

impl Kind {
    fn from_u32(raw: u32) -> Option<Kind> {
        Some(match raw {
            1 => Kind::Hello,
            2 => Kind::Ready,
            3 => Kind::Create,
            4 => Kind::Forward,
            5 => Kind::Round,
            6 => Kind::DropSeq,
            7 => Kind::Save,
            8 => Kind::Restore,
            9 => Kind::DropSnap,
            10 => Kind::Stop,
            11 => Kind::Ack,
            12 => Kind::Verify,
            13 => Kind::Keep,
            14 => Kind::Media,
            15 => Kind::VerifyMany,
            _ => return None,
        })
    }
}

/// The header codec's refusal (upstream `error.BadRankFrame`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankWireError {
    BadRankFrame,
}

impl std::fmt::Display for RankWireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadRankFrame")
    }
}

impl std::error::Error for RankWireError {}

/// One control frame's header (upstream `cuda_rank_wire.zig:11  pub const Header`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub sequence: u64,
    pub object: u64,
    pub arg: u64,
    pub bytes: u32,
    pub flags: u32,
}

impl Header {
    /// The 40 wire bytes (upstream `cuda_rank_wire.zig:19  Header.encode`).
    ///
    /// # Errors
    /// [`RankWireError::BadRankFrame`] when `bytes` exceeds [`MAX_PAYLOAD`].
    pub fn encode(&self) -> Result<[u8; 40], RankWireError> {
        if self.bytes > MAX_PAYLOAD {
            return Err(RankWireError::BadRankFrame);
        }
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(b"TFR1");
        out[4..8].copy_from_slice(&(self.kind as u32).to_le_bytes());
        out[8..16].copy_from_slice(&self.sequence.to_le_bytes());
        out[16..24].copy_from_slice(&self.object.to_le_bytes());
        out[24..32].copy_from_slice(&self.arg.to_le_bytes());
        out[32..36].copy_from_slice(&self.bytes.to_le_bytes());
        out[36..40].copy_from_slice(&self.flags.to_le_bytes());
        Ok(out)
    }

    /// The header from its 40 wire bytes (upstream `cuda_rank_wire.zig:32
    /// Header.decode`).
    ///
    /// # Errors
    /// [`RankWireError::BadRankFrame`] for a foreign magic, an unknown kind, or
    /// a payload count past [`MAX_PAYLOAD`].
    pub fn decode(raw: &[u8; 40]) -> Result<Header, RankWireError> {
        if &raw[0..4] != b"TFR1" {
            return Err(RankWireError::BadRankFrame);
        }
        let kind = Kind::from_u32(u32::from_le_bytes(raw[4..8].try_into().expect("4 bytes")))
            .ok_or(RankWireError::BadRankFrame)?;
        let h = Header {
            kind,
            sequence: u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes")),
            object: u64::from_le_bytes(raw[16..24].try_into().expect("8 bytes")),
            arg: u64::from_le_bytes(raw[24..32].try_into().expect("8 bytes")),
            bytes: u32::from_le_bytes(raw[32..36].try_into().expect("4 bytes")),
            flags: u32::from_le_bytes(raw[36..40].try_into().expect("4 bytes")),
        };
        if h.bytes > MAX_PAYLOAD {
            return Err(RankWireError::BadRankFrame);
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the codec round-trips every kind and refuses a foreign
    /// magic, an unknown kind, and an oversized payload count on both ends.
    #[test]
    fn rank_wire_header_round_trips_kinds_and_refuses_malformed_frames() {
        let kinds = [
            Kind::Hello,
            Kind::Ready,
            Kind::Create,
            Kind::Forward,
            Kind::Round,
            Kind::DropSeq,
            Kind::Save,
            Kind::Restore,
            Kind::DropSnap,
            Kind::Stop,
            Kind::Ack,
            Kind::Verify,
            Kind::Keep,
            Kind::Media,
            Kind::VerifyMany,
        ];
        for kind in kinds {
            let h = Header {
                kind,
                sequence: 0x0102_0304_0506_0708,
                object: 2,
                arg: 3,
                bytes: 16,
                flags: 0xabcd,
            };
            let raw = h.encode().expect("encode");
            assert_eq!(&raw[0..4], b"TFR1");
            assert_eq!(Header::decode(&raw), Ok(h));
            let mut bad = raw;
            bad[0] ^= 1;
            assert_eq!(Header::decode(&bad), Err(RankWireError::BadRankFrame));
            let mut bad = raw;
            bad[4..8].copy_from_slice(&99u32.to_le_bytes());
            assert_eq!(Header::decode(&bad), Err(RankWireError::BadRankFrame));
            let mut bad = raw;
            bad[32..36].copy_from_slice(&(MAX_PAYLOAD + 1).to_le_bytes());
            assert_eq!(Header::decode(&bad), Err(RankWireError::BadRankFrame));
        }
        let too_big = Header {
            kind: Kind::Hello,
            sequence: 0,
            object: 0,
            arg: 0,
            bytes: MAX_PAYLOAD + 1,
            flags: 0,
        };
        assert_eq!(too_big.encode(), Err(RankWireError::BadRankFrame));
    }
}
