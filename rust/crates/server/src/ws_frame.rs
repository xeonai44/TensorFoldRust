//! RFC 6455 frames: incremental header parsing, payload unmasking, message
//! assembly and unmasked server frames.
//!
//! Port of `zig/src/server/ws_frame.zig` (460 lines, 7 tests). Upstream's
//! `*Conn` writes become the [`ConnWrite`] trait so the module owns no socket;
//! upstream's borrowed ping/pong/close slices are owned `Vec<u8>`s here.

/// Upstream: `ws_frame.zig:6  pub const Opcode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opcode {
    Continuation,
    Text,
    Binary,
    Close,
    Ping,
    Pong,
    /// Any other 4-bit opcode (refused by the assembler).
    Other(u8),
}

impl Opcode {
    fn from_u4(v: u8) -> Opcode {
        match v & 0x0f {
            0 => Opcode::Continuation,
            1 => Opcode::Text,
            2 => Opcode::Binary,
            8 => Opcode::Close,
            9 => Opcode::Ping,
            10 => Opcode::Pong,
            other => Opcode::Other(other),
        }
    }

    fn code(self) -> u8 {
        match self {
            Opcode::Continuation => 0,
            Opcode::Text => 1,
            Opcode::Binary => 2,
            Opcode::Close => 8,
            Opcode::Ping => 9,
            Opcode::Pong => 10,
            Opcode::Other(v) => v & 0x0f,
        }
    }

    /// Upstream: `ws_frame.zig:15  pub fn control`.
    #[must_use]
    pub fn control(self) -> bool {
        self.code() >= 8
    }
}

/// A frame error names the close code that answers it.
///
/// Upstream: `ws_frame.zig:19  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    ProtocolError,
    UnsupportedData,
    InvalidPayload,
    MessageTooBig,
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FrameError::ProtocolError => "ProtocolError",
            FrameError::UnsupportedData => "UnsupportedData",
            FrameError::InvalidPayload => "InvalidPayload",
            FrameError::MessageTooBig => "MessageTooBig",
        })
    }
}

impl std::error::Error for FrameError {}

/// The close code for a frame error: 1002, 1003, 1007 or 1009.
///
/// Upstream: `ws_frame.zig:23  pub fn closeCode`.
#[must_use]
pub fn close_code(e: FrameError) -> u16 {
    match e {
        FrameError::ProtocolError => 1002,
        FrameError::UnsupportedData => 1003,
        FrameError::InvalidPayload => 1007,
        FrameError::MessageTooBig => 1009,
    }
}

/// Upstream: `ws_frame.zig:33  pub const max_control`.
pub const MAX_CONTROL: usize = 125;
/// Upstream: `ws_frame.zig:34  pub const max_head`.
pub const MAX_HEAD: usize = 14;
/// The body limit `http_body.limit` (32 MiB) an assembled message may not exceed.
pub const DEFAULT_LIMIT: usize = 32 * 1024 * 1024;

/// One parsed or encoded WebSocket frame header.
///
/// Upstream: `ws_frame.zig:36  pub const Header`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub fin: bool,
    pub rsv: u8,
    pub opcode: Opcode,
    pub masked: bool,
    pub payload: u64,
    pub key: [u8; 4],
    /// The length used its shortest encoding (RFC 6455 section 5.2 requires it).
    pub minimal: bool,
}

impl Default for Header {
    fn default() -> Header {
        Header {
            fin: false,
            rsv: 0,
            opcode: Opcode::Continuation,
            masked: false,
            payload: 0,
            key: [0; 4],
            minimal: true,
        }
    }
}

/// A parsed header and its byte length.
///
/// Upstream: `Header.Parsed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parsed {
    pub header: Header,
    pub len: usize,
}

impl Header {
    /// The header at the start of ``bytes`` and its length; None until the
    /// bytes hold all of it.
    ///
    /// Upstream: `ws_frame.zig:45  pub fn parse`.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Parsed> {
        if bytes.len() < 2 {
            return None;
        }
        let mut h = Header {
            fin: bytes[0] & 0x80 != 0,
            rsv: (bytes[0] >> 4) & 0x7,
            opcode: Opcode::from_u4(bytes[0]),
            masked: bytes[1] & 0x80 != 0,
            payload: u64::from(bytes[1] & 0x7f),
            ..Header::default()
        };
        let mut at: usize = 2;
        if h.payload == 126 {
            if bytes.len() < 4 {
                return None;
            }
            h.payload = u64::from(u16::from_be_bytes([bytes[2], bytes[3]]));
            h.minimal = h.payload >= 126;
            at = 4;
        } else if h.payload == 127 {
            if bytes.len() < 10 {
                return None;
            }
            h.payload = u64::from_be_bytes([
                bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
            ]);
            h.minimal = h.payload > u64::from(u16::MAX);
            at = 10;
        }
        if h.masked {
            if bytes.len() < at + 4 {
                return None;
            }
            h.key.copy_from_slice(&bytes[at..at + 4]);
            at += 4;
        }
        Some(Parsed {
            header: h,
            len: at,
        })
    }

    /// Encodes a header into ``out``; servers send no ``mask``, clients must.
    ///
    /// Upstream: `ws_frame.zig:68  pub fn encode`.
    pub fn encode(
        out: &mut [u8; MAX_HEAD],
        fin: bool,
        opcode: Opcode,
        len: u64,
        mask: Option<[u8; 4]>,
    ) -> usize {
        out[0] = (if fin { 0x80 } else { 0 }) | opcode.code();
        let bit: u8 = if mask.is_some() { 0x80 } else { 0 };
        let mut at: usize = 2;
        if len < 126 {
            out[1] = bit | len as u8;
        } else if len <= u64::from(u16::MAX) {
            out[1] = bit | 126;
            out[2..4].copy_from_slice(&(len as u16).to_be_bytes());
            at = 4;
        } else {
            out[1] = bit | 127;
            out[2..10].copy_from_slice(&len.to_be_bytes());
            at = 10;
        }
        if let Some(key) = mask {
            out[at..at + 4].copy_from_slice(&key);
            at += 4;
        }
        at
    }
}

/// Encodes a header into ``out`` and returns the encoded prefix length.
///
/// Upstream: `Header.encode` returning a slice.
#[must_use]
pub fn encode_header(
    out: &mut [u8; MAX_HEAD],
    fin: bool,
    opcode: Opcode,
    len: u64,
    mask: Option<[u8; 4]>,
) -> usize {
    Header::encode(out, fin, opcode, len, mask)
}

/// XORs ``payload`` with ``key``, where ``offset`` is the payload's position
/// within its frame.
///
/// Upstream: `ws_frame.zig:92  pub fn unmask`.
pub fn unmask(payload: &mut [u8], key: [u8; 4], offset: usize) {
    for (b, i) in payload.iter_mut().zip(offset..) {
        *b ^= key[i & 3];
    }
}

/// Frames up to this size go out in one write; larger ones write the header,
/// then the payload.
///
/// Upstream: `ws_frame.zig:98  const small_frame`.
pub const SMALL_FRAME: usize = 16 * 1024;

/// The connection write surface [`write_frame`] needs; upstream takes `*Conn`
/// and returns `error{Closed}`.
pub trait ConnWrite {
    /// Writes all of `data` or returns false (upstream's `error.Closed`).
    fn write_all(&mut self, data: &[u8]) -> bool;
}

/// The closed-connection failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closed;

impl std::fmt::Display for Closed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Closed")
    }
}

impl std::error::Error for Closed {}

/// One unmasked server frame; it keeps no buffer, so a large event leaves no
/// capacity behind on the connection.
///
/// Upstream: `ws_frame.zig:102  pub fn writeFrame`.
///
/// # Errors
/// [`Closed`] when the connection refuses the write.
pub fn write_frame<W: ConnWrite + ?Sized>(
    conn: &mut W,
    opcode: Opcode,
    payload: &[u8],
) -> Result<(), Closed> {
    let mut head = [0u8; MAX_HEAD];
    let n = encode_header(&mut head, true, opcode, payload.len() as u64, None);
    let h = &head[..n];
    if h.len() + payload.len() <= SMALL_FRAME {
        let mut whole = Vec::with_capacity(h.len() + payload.len());
        whole.extend_from_slice(h);
        whole.extend_from_slice(payload);
        return if conn.write_all(&whole) {
            Ok(())
        } else {
            Err(Closed)
        };
    }
    if !conn.write_all(h) {
        return Err(Closed);
    }
    if !conn.write_all(payload) {
        return Err(Closed);
    }
    Ok(())
}

/// A close frame with ``code`` and ``reason``, cut to fit a control frame.
///
/// Upstream: `ws_frame.zig:115  pub fn closeFrame`.
///
/// # Errors
/// [`Closed`] when the connection refuses the write.
pub fn close_frame<W: ConnWrite + ?Sized>(
    conn: &mut W,
    code: u16,
    reason: &[u8],
) -> Result<(), Closed> {
    let cut = utf8_prefix(reason, MAX_CONTROL - 2);
    let mut payload = Vec::with_capacity(2 + cut.len());
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(cut);
    write_frame(conn, Opcode::Close, &payload)
}

/// The longest prefix of ``text`` within ``max`` bytes that ends on a
/// character boundary.
///
/// Upstream: `ws_frame.zig:125  fn utf8Prefix`.
fn utf8_prefix(text: &[u8], max: usize) -> &[u8] {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while end > 0 && (text[end] & 0xc0) == 0x80 {
        end -= 1;
    }
    &text[..end]
}

/// What a finished frame gives the session.
///
/// Upstream: `ws_frame.zig:134  pub const Event`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A whole text message.
    Text(Vec<u8>),
    /// A ping payload.
    Ping(Vec<u8>),
    /// A pong payload.
    Pong(Vec<u8>),
    /// A close frame: its code (None when it carried none) and UTF-8 reason.
    Close { code: Option<u16>, reason: Vec<u8> },
}

/// One `push`'s result: bytes consumed and an optional event.
///
/// Upstream: `ws_frame.zig:143  pub const Step`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub used: usize,
    pub event: Option<Event>,
}

/// Joins client frames into messages. It parses a header once its bytes are
/// present and takes payload in any chunks.
///
/// Upstream: `ws_frame.zig:146  pub const Assembler`.
pub struct Assembler {
    pub limit: usize,
    message: Vec<u8>,
    /// A text message has started and its final fragment has not arrived.
    open: bool,
    /// The frame whose payload is being read, and how much of it has arrived.
    frame: Option<Header>,
    got: u64,
    control: [u8; MAX_CONTROL],
}

impl Default for Assembler {
    fn default() -> Assembler {
        Assembler::new()
    }
}

impl Assembler {
    #[must_use]
    pub fn new() -> Assembler {
        Assembler {
            limit: DEFAULT_LIMIT,
            message: Vec::new(),
            open: false,
            frame: None,
            got: 0,
            control: [0; MAX_CONTROL],
        }
    }

    /// Whether the assembler is between messages: no frame or fragmented
    /// message is half read.
    ///
    /// Upstream: `ws_frame.zig:159  pub fn idle`.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.frame.is_none() && !self.open
    }

    /// Takes what it can from ``bytes``: a header once whole, then payload.
    /// ``used`` 0 and no event means read more.
    ///
    /// Upstream: `ws_frame.zig:164  pub fn push`.
    ///
    /// # Errors
    /// A [`FrameError`] naming the close code that answers it.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Step, FrameError> {
        let mut used: usize = 0;
        if self.frame.is_none() {
            let Some(p) = Header::parse(bytes) else {
                return Ok(Step {
                    used: 0,
                    event: None,
                });
            };
            self.begin(p.header)?;
            used = p.len;
        }
        let h = self.frame.expect("the frame was begun above");
        let take = (h.payload - self.got).min((bytes.len() - used) as u64) as usize;
        let chunk = &bytes[used..used + take];
        let offset = self.got as usize;
        if h.opcode.control() {
            let dest = &mut self.control[offset..offset + take];
            dest.copy_from_slice(chunk);
            unmask(dest, h.key, offset);
        } else {
            let start = self.message.len();
            self.message.extend_from_slice(chunk);
            unmask(&mut self.message[start..], h.key, offset);
        }
        self.got += take as u64;
        used += take;
        if self.got < h.payload {
            return Ok(Step {
                used,
                event: None,
            });
        }
        self.frame = None;
        self.got = 0;
        Ok(Step {
            used,
            event: self.end(h)?,
        })
    }

    /// Upstream: `ws_frame.zig:192  fn begin`.
    fn begin(&mut self, h: Header) -> Result<(), FrameError> {
        if h.rsv != 0 || !h.masked || !h.minimal || (h.payload >> 63) != 0 {
            return Err(FrameError::ProtocolError);
        }
        match h.opcode {
            Opcode::Close | Opcode::Ping | Opcode::Pong => {
                if !h.fin || h.payload > MAX_CONTROL as u64 {
                    return Err(FrameError::ProtocolError);
                }
            }
            Opcode::Continuation => {
                if !self.open {
                    return Err(FrameError::ProtocolError);
                }
            }
            Opcode::Text => {
                if self.open {
                    return Err(FrameError::ProtocolError);
                }
            }
            Opcode::Binary => {
                return if self.open {
                    Err(FrameError::ProtocolError)
                } else {
                    Err(FrameError::UnsupportedData)
                };
            }
            Opcode::Other(_) => return Err(FrameError::ProtocolError),
        }
        if !h.opcode.control() && h.payload > (self.limit - self.message.len()) as u64 {
            return Err(FrameError::MessageTooBig);
        }
        if h.opcode == Opcode::Text {
            self.open = true;
        }
        self.frame = Some(h);
        self.got = 0;
        Ok(())
    }

    /// Upstream: `ws_frame.zig:208  fn end`.
    fn end(&mut self, h: Header) -> Result<Option<Event>, FrameError> {
        let n = h.payload as usize;
        match h.opcode {
            Opcode::Ping => return Ok(Some(Event::Ping(self.control[..n].to_vec()))),
            Opcode::Pong => return Ok(Some(Event::Pong(self.control[..n].to_vec()))),
            Opcode::Close => return closing(&self.control[..n]).map(Some),
            _ => {}
        }
        if !h.fin {
            return Ok(None);
        }
        self.open = false;
        if !valid_utf8(&self.message) {
            self.message.clear();
            return Err(FrameError::InvalidPayload);
        }
        Ok(Some(Event::Text(std::mem::take(&mut self.message))))
    }
}

/// Whether `bytes` is UTF-8 (same acceptance as Zig's `utf8ValidateSlice`).
fn valid_utf8(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes).is_ok()
}

/// A close frame's payload: none, or a valid code and a UTF-8 reason.
///
/// Upstream: `ws_frame.zig:224  fn closing`.
fn closing(payload: &[u8]) -> Result<Event, FrameError> {
    if payload.is_empty() {
        return Ok(Event::Close {
            code: None,
            reason: Vec::new(),
        });
    }
    if payload.len() == 1 {
        return Err(FrameError::ProtocolError);
    }
    let code = u16::from_be_bytes([payload[0], payload[1]]);
    let valid = matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999);
    if !valid {
        return Err(FrameError::ProtocolError);
    }
    if !valid_utf8(&payload[2..]) {
        return Err(FrameError::InvalidPayload);
    }
    Ok(Event::Close {
        code: Some(code),
        reason: payload[2..].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A masked client frame, as a browser or SDK sends it.
    fn client_frame(fin: bool, opcode: Opcode, payload: &[u8], key: [u8; 4]) -> Vec<u8> {
        let mut head = [0u8; MAX_HEAD];
        let n = encode_header(&mut head, fin, opcode, payload.len() as u64, Some(key));
        let mut out = Vec::with_capacity(n + payload.len());
        out.extend_from_slice(&head[..n]);
        out.extend_from_slice(payload);
        unmask(&mut out[n..], key, 0);
        out
    }

    /// Feeds ``wire`` in chunks of ``step`` bytes and collects every event.
    fn feed(s: &mut Assembler, wire: &[u8], step: usize) -> Result<Vec<Event>, FrameError> {
        let mut events = Vec::new();
        let mut held: Vec<u8> = Vec::new();
        let mut at = 0usize;
        loop {
            let r = s.push(&held)?;
            let rest = held.len() - r.used;
            held.copy_within(r.used.., 0);
            held.truncate(rest);
            let had = r.used > 0 || r.event.is_some();
            if let Some(e) = r.event {
                events.push(e);
            }
            if had {
                continue;
            }
            if at == wire.len() {
                return Ok(events);
            }
            let n = step.min(wire.len() - at);
            held.extend_from_slice(&wire[at..at + n]);
            at += n;
        }
    }

    fn expect_refused(want: u16, frames: &[Vec<u8>]) {
        let mut s = Assembler::new();
        s.limit = 64;
        let wire: Vec<u8> = frames.iter().flat_map(|f| f.iter().copied()).collect();
        match feed(&mut s, &wire, wire.len()) {
            Ok(_) => panic!("expected refusal with close code {want}"),
            Err(e) => assert_eq!(close_code(e), want),
        }
    }

    #[derive(Default)]
    struct Capture {
        bytes: Vec<u8>,
        writes: usize,
    }

    impl ConnWrite for Capture {
        fn write_all(&mut self, data: &[u8]) -> bool {
            self.writes += 1;
            self.bytes.extend_from_slice(data);
            true
        }
    }

    /// Upstream: `ws_frame.zig:283  test "ws_frame: 7, 16 and 64-bit lengths round-trip through encode and parse"`.
    #[test]
    fn ws_frame_7_16_and_64_bit_lengths_round_trip_through_encode_and_parse() {
        let mut head = [0u8; MAX_HEAD];
        let key = [1u8, 2, 3, 4];
        for (len, size) in [
            (0u64, 6usize),
            (125, 6),
            (126, 8),
            (65535, 8),
            (65536, 14),
            (1u64 << 40, 14),
        ] {
            let n = encode_header(&mut head, true, Opcode::Text, len, Some(key));
            assert_eq!(n, size);
            assert!(Header::parse(&head[..n - 1]).is_none());
            let p = Header::parse(&head[..n]).unwrap();
            assert_eq!(p.len, size);
            assert_eq!(p.header.payload, len);
            assert_eq!(&p.header.key, &key);
            assert!(p.header.fin && p.header.masked && p.header.opcode == Opcode::Text);
        }
        assert_eq!(encode_header(&mut head, false, Opcode::Ping, 3, None), 2);
        assert_eq!(encode_header(&mut head, true, Opcode::Binary, 70000, None), 10);
    }

    /// Upstream: `ws_frame.zig:300  test "ws_frame: masks hold across every chunk split, for every message length class"`.
    #[test]
    fn ws_frame_masks_hold_across_every_chunk_split_for_every_message_length_class() {
        for len in [5usize, 300, 70000] {
            let text: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
            let wire = client_frame(true, Opcode::Text, &text, [0x37, 0xfa, 0x21, 0x3d]);
            for step in [1usize, 3, 7, 4096, wire.len()] {
                let mut s = Assembler::new();
                let events = feed(&mut s, &wire, step).unwrap();
                assert_eq!(events.len(), 1);
                assert_eq!(events[0], Event::Text(text.clone()));
                assert!(s.idle());
            }
        }
    }

    /// Upstream: `ws_frame.zig:319  test "ws_frame: fragments join, and control frames between them pass through"`.
    #[test]
    fn ws_frame_fragments_join_and_control_frames_between_them_pass_through() {
        let wire: Vec<u8> = [
            client_frame(false, Opcode::Text, b"{\"type\":", [9, 8, 7, 6]),
            client_frame(true, Opcode::Ping, b"hi", [1, 1, 1, 1]),
            client_frame(false, Opcode::Continuation, b"\"response.", [5, 4, 3, 2]),
            client_frame(true, Opcode::Continuation, b"create\"}", [0xff, 0, 0xff, 0]),
            client_frame(true, Opcode::Pong, b"", [2, 2, 2, 2]),
            client_frame(true, Opcode::Close, b"\x03\xe8bye", [3, 3, 3, 3]),
        ]
        .concat();
        let mut s = Assembler::new();
        let events = feed(&mut s, &wire, 5).unwrap();
        assert_eq!(events.len(), 4);
        assert_eq!(
            events[1],
            Event::Text(b"{\"type\":\"response.create\"}".to_vec())
        );
        assert_eq!(events[2], Event::Pong(Vec::new()));
        assert_eq!(
            events[3],
            Event::Close {
                code: Some(1000),
                reason: b"bye".to_vec()
            }
        );
    }

    /// Upstream: `ws_frame.zig:347  test "ws_frame: control-frame rules and close codes 1002, 1003, 1007 and 1009"`.
    #[test]
    fn ws_frame_control_frame_rules_and_close_codes_1002_1003_1007_and_1009() {
        let k = [0xa1, 0xb2, 0xc3, 0xd4];
        let mut head = [0u8; MAX_HEAD];
        let n = encode_header(&mut head, true, Opcode::Text, 2, None);
        let mut unmasked = head[..n].to_vec();
        unmasked.extend_from_slice(b"{}");
        expect_refused(1002, &[unmasked]);
        expect_refused(1002, &[client_frame(false, Opcode::Ping, b"", k)]);
        expect_refused(1002, &[client_frame(true, Opcode::Ping, &[b'p'; 126], k)]);
        expect_refused(1002, &[client_frame(true, Opcode::Continuation, b"x", k)]);
        expect_refused(
            1002,
            &[
                client_frame(false, Opcode::Text, b"x", k),
                client_frame(true, Opcode::Text, b"y", k),
            ],
        );
        expect_refused(1002, &[client_frame(true, Opcode::Other(3), b"", k)]);
        let mut rsv = client_frame(true, Opcode::Text, b"x", k);
        rsv[0] |= 0x40;
        expect_refused(1002, &[rsv]);
        expect_refused(1002, &[client_frame(true, Opcode::Close, b"\x03", k)]);
        expect_refused(1002, &[client_frame(true, Opcode::Close, b"\x03\xed", k)]);
        expect_refused(1002, &[client_frame(true, Opcode::Close, b"\x03\xf7", k)]);
        let mut short16 = vec![0x81, 0x80 | 126, 0, 1];
        short16.extend_from_slice(&k);
        short16.push(b'x' ^ 0xa1);
        expect_refused(1002, &[short16]);
        let mut short64 = vec![0x81, 0x80 | 127, 0, 0, 0, 0, 0, 0, 0, 200];
        short64.extend_from_slice(&k);
        expect_refused(1002, &[short64]);
        expect_refused(1003, &[client_frame(true, Opcode::Binary, b"x", k)]);
        expect_refused(1007, &[client_frame(true, Opcode::Text, b"\xc3\x28", k)]);
        expect_refused(
            1007,
            &[
                client_frame(false, Opcode::Text, b"\xe2\x82", k),
                client_frame(true, Opcode::Continuation, b"", k),
            ],
        );
        expect_refused(1007, &[client_frame(true, Opcode::Close, b"\x03\xe8\xff", k)]);
        expect_refused(1009, &[client_frame(true, Opcode::Text, &[b'a'; 65], k)]);
        expect_refused(
            1009,
            &[
                client_frame(false, Opcode::Text, &[b'a'; 40], k),
                client_frame(true, Opcode::Continuation, &[b'a'; 25], k),
            ],
        );
    }

    /// Upstream: `ws_frame.zig:375  test "ws_frame: a valid split UTF-8 character across fragments is accepted"`.
    #[test]
    fn ws_frame_a_valid_split_utf8_character_across_fragments_is_accepted() {
        let wire: Vec<u8> = [
            client_frame(false, Opcode::Text, b"\xe2\x82", [1, 2, 3, 4]),
            client_frame(true, Opcode::Continuation, b"\xac", [4, 3, 2, 1]),
        ]
        .concat();
        let mut s = Assembler::new();
        let events = feed(&mut s, &wire, 1).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0], Event::Text("\u{20ac}".as_bytes().to_vec()));
    }

    /// Upstream: `ws_frame.zig:401  test "ws_frame: server frames are unmasked, one write each, and close carries code and reason"`.
    #[test]
    fn ws_frame_server_frames_are_unmasked_one_write_each_and_close_carries_code_and_reason() {
        let mut cap = Capture::default();
        let big = [b'z'; 300];
        write_frame(&mut cap, Opcode::Text, &big).unwrap();
        assert_eq!(cap.writes, 1);
        let p = Header::parse(&cap.bytes).unwrap();
        assert!(!p.header.masked && p.header.fin && p.header.opcode == Opcode::Text);
        assert_eq!(p.header.payload, 300);
        assert_eq!(&cap.bytes[p.len..], &big);
        cap.bytes.clear();
        let long = [b'x'; 200];
        close_frame(&mut cap, 1009, &long).unwrap();
        let q = Header::parse(&cap.bytes).unwrap();
        assert_eq!(q.header.opcode, Opcode::Close);
        assert_eq!(q.header.payload, MAX_CONTROL as u64);
        assert_eq!(&cap.bytes[q.len..q.len + 2], b"\x03\xf1");
        cap.bytes.clear();
        cap.writes = 0;
        let huge = vec![b'h'; SMALL_FRAME + 1];
        write_frame(&mut cap, Opcode::Text, &huge).unwrap();
        assert_eq!(cap.writes, 2);
        let r = Header::parse(&cap.bytes).unwrap();
        assert_eq!(r.header.payload, (SMALL_FRAME + 1) as u64);
        assert_eq!(&cap.bytes[r.len..], huge.as_slice());
    }

    /// Upstream: `ws_frame.zig:432  test "ws_frame: the service-restart close codes 1012, 1013 and 1014 are valid"`.
    #[test]
    fn ws_frame_the_service_restart_close_codes_1012_1013_and_1014_are_valid() {
        for code in [1012u16, 1013, 1014] {
            let payload = code.to_be_bytes();
            let e = closing(&payload).unwrap();
            assert_eq!(
                e,
                Event::Close {
                    code: Some(code),
                    reason: Vec::new()
                }
            );
        }
    }
}
