//! The stage protocol's payload prefix (RFC #2005 section 6.4): 8 bytes
//! naming the message and its version.
//!
//! Port of `zig/src/fabric/stage/payload.zig` (92 lines).

/// "TFSP" in its little-endian bytes (54 46 53 50).
pub const MAGIC: u32 = 0x5053_4654;
pub const VERSION: u16 = 1;
pub const SIZE: usize = 8;

/// What a protocol payload carries (upstream payload.zig:9 Message).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Message {
    Describe = 1,
    Ready = 2,
    Plan = 3,
}

impl Message {
    fn of(code: u8) -> Option<Message> {
        match code {
            1 => Some(Message::Describe),
            2 => Some(Message::Ready),
            3 => Some(Message::Plan),
            _ => None,
        }
    }
}

/// The backend a stage runs its layers on (upstream payload.zig:12
/// Backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Backend {
    Cuda = 1,
    Metal = 2,
}

impl Backend {
    /// The backend a wire code names (upstream decodes it inline).
    pub fn of(code: u8) -> Option<Backend> {
        match code {
            1 => Some(Backend::Cuda),
            2 => Some(Backend::Metal),
            _ => None,
        }
    }
}

/// A KV or row element type (upstream payload.zig:15 Dtype).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Dtype {
    #[default]
    Bf16 = 1,
    F16 = 2,
    F32 = 3,
    F8e4m3 = 4,
    Nvfp4 = 5,
}

impl Dtype {
    /// The dtype a wire code names.
    pub fn of(code: u8) -> Option<Dtype> {
        match code {
            1 => Some(Dtype::Bf16),
            2 => Some(Dtype::F16),
            3 => Some(Dtype::F32),
            4 => Some(Dtype::F8e4m3),
            5 => Some(Dtype::Nvfp4),
            _ => None,
        }
    }

    /// Bytes an element, or None for a packed type without a whole byte an
    /// element (upstream payload.zig:23 bytes).
    pub fn bytes(self) -> Option<u32> {
        match self {
            Dtype::Bf16 | Dtype::F16 => Some(2),
            Dtype::F32 => Some(4),
            Dtype::F8e4m3 => Some(1),
            Dtype::Nvfp4 => None,
        }
    }
}

/// The payload refusals (upstream payload.zig:33 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadError {
    NoRoom,
    BadLength,
    NotStagePayload,
    BadPayloadVersion,
    WrongMessage,
    BadReserved,
}

impl std::fmt::Display for PayloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PayloadError::NoRoom => "NoRoom",
            PayloadError::BadLength => "BadLength",
            PayloadError::NotStagePayload => "NotStagePayload",
            PayloadError::BadPayloadVersion => "BadPayloadVersion",
            PayloadError::WrongMessage => "WrongMessage",
            PayloadError::BadReserved => "BadReserved",
        })
    }
}

impl std::error::Error for PayloadError {}

/// The prefix for `m` at `out[0..8]` (upstream payload.zig:36 put).
pub fn put(out: &mut [u8], m: Message) {
    put32(out, 0, MAGIC);
    out[4..6].copy_from_slice(&VERSION.to_le_bytes());
    out[6] = m as u8;
    out[7] = 0;
}

/// The message `p` carries, refused unless it is this protocol's magic and
/// version with its reserved byte 0 (upstream payload.zig:44 message).
pub fn message(p: &[u8]) -> Result<Message, PayloadError> {
    if p.len() < SIZE {
        return Err(PayloadError::BadLength);
    }
    if get32(p, 0) != MAGIC {
        return Err(PayloadError::NotStagePayload);
    }
    if u16::from_le_bytes(p[4..6].try_into().expect("2 bytes")) != VERSION {
        return Err(PayloadError::BadPayloadVersion);
    }
    let m = Message::of(p[6]).ok_or(PayloadError::WrongMessage)?;
    if p[7] != 0 {
        return Err(PayloadError::BadReserved);
    }
    Ok(m)
}

/// The prefix of `p` checked, and refused unless it carries `want`
/// (upstream payload.zig:54 expect).
pub fn expect(p: &[u8], want: Message) -> Result<(), PayloadError> {
    if message(p)? != want {
        return Err(PayloadError::WrongMessage);
    }
    Ok(())
}

pub fn get32(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..][..4].try_into().expect("4 bytes"))
}

pub fn put32(p: &mut [u8], at: usize, v: u32) {
    p[at..][..4].copy_from_slice(&v.to_le_bytes());
}

pub fn get64(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..][..8].try_into().expect("8 bytes"))
}

pub fn put64(p: &mut [u8], at: usize, v: u64) {
    p[at..][..8].copy_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefix_names_its_message_and_another_magic_version_message_or_reserved_byte_is_refused() {
        // upstream payload.zig:74's test
        let mut p = [0u8; SIZE];
        put(&mut p, Message::Ready);
        assert_eq!(message(&p), Ok(Message::Ready));
        assert_eq!(expect(&p, Message::Plan), Err(PayloadError::WrongMessage));
        assert_eq!(message(&p[0..7]), Err(PayloadError::BadLength));
        let mut bad = p;
        bad[0] ^= 1;
        assert_eq!(message(&bad), Err(PayloadError::NotStagePayload));
        let mut bad = p;
        bad[4] = 2;
        assert_eq!(message(&bad), Err(PayloadError::BadPayloadVersion));
        let mut bad = p;
        bad[6] = 9;
        assert_eq!(message(&bad), Err(PayloadError::WrongMessage));
        let mut bad = p;
        bad[7] = 1;
        assert_eq!(message(&bad), Err(PayloadError::BadReserved));
        // the 32/64-bit little-endian accessors round-trip
        let mut w = [0u8; 16];
        put32(&mut w, 0, 0xdead_beef);
        put64(&mut w, 8, 0x0102_0304_0506_0708);
        assert_eq!(get32(&w, 0), 0xdead_beef);
        assert_eq!(get64(&w, 8), 0x0102_0304_0506_0708);
        // the element widths
        assert_eq!(Dtype::Bf16.bytes(), Some(2));
        assert_eq!(Dtype::Nvfp4.bytes(), None);
    }
}
