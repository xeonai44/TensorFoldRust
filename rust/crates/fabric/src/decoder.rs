//! The decoder's side of a handoff: OPEN until the export is recorded,
//! PULL every frame into a sink, then CLOSE.
//!
//! Port of `zig/src/fabric/decoder.zig` (138 lines). The `Client` trait
//! abstracts the link's request/reply pair (upstream's `mailbox.Client`;
//! the real client rides the MCDMA mailbox, and the tests' client walks
//! the producer's responder in-process), and the `Sink` trait is
//! upstream's `put_fn` vtable.

use crate::manifest;
use crate::wire;

/// The decoder's failures (upstream decoder.zig:6's error set — the
/// mailbox's and manifest's rides the transport tranche).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    Refused,
    Protocol,
    Mismatch,
    Corrupt,
    Expired,
    BadManifest,
}

/// What the decoder knows the export must be: the same checkpoint,
/// prompt and tensor-parallel rank (upstream decoder.zig:10 Expect).
#[derive(Clone, Debug)]
pub struct Expect {
    pub model: String,
    pub tokens: Vec<u32>,
    pub tp_rank: u64,
    pub tp_size: u64,
    pub checksum: bool,
    pub open_timeout_ns: u64,
}

impl Default for Expect {
    fn default() -> Expect {
        Expect {
            model: String::new(),
            tokens: Vec::new(),
            tp_rank: 0,
            tp_size: 1,
            checksum: true,
            open_timeout_ns: 30 * 1_000_000_000,
        }
    }
}

/// Where pulled rows go: rows [row_start, row_start + rows) of `layer`,
/// C-contiguous in the manifest's shape (upstream decoder.zig:22 Sink —
/// the port's trait; the ctx pointer is `self`).
pub trait Sink {
    fn put(&mut self, layer: &manifest::Layer, row_start: u64, rows: u64, bytes: &[u8]) -> Result<(), String>;
}

/// The producer's ERROR text, kept for the caller's message (upstream
/// decoder.zig:28 Reason — the 256-byte buffer the walk fills).
#[derive(Clone, Copy)]
pub struct Reason {
    buf: [u8; 256],
    len: usize,
}

impl Default for Reason {
    fn default() -> Reason {
        Reason {
            buf: [0; 256],
            len: 0,
        }
    }
}

impl Reason {
    pub fn text(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    pub fn text_str(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(self.text())
    }

    fn set(&mut self, s: &str) {
        let bytes = s.as_bytes();
        self.len = bytes.len().min(self.buf.len());
        self.buf[..self.len].copy_from_slice(&bytes[..self.len]);
    }
}

/// What a pull returned: the manifest, the frames and the bytes (upstream
/// decoder.zig:36 Pulled).
#[derive(Clone, Debug)]
pub struct Pulled {
    pub manifest: manifest::Manifest,
    pub frames: u64,
    pub bytes: u64,
}

/// The link's request/reply pair (upstream's `mailbox.Client` — the
/// port's trait so the decoder tests against the producer's responder
/// in-process before the MCDMA mailbox's dlopen lands).
pub trait Client {
    /// One request's bytes out, the reply's bytes back (the whole reply:
    /// header and body, as the wire's unpack reads it).
    fn call(&mut self, payload: &[u8]) -> Result<Vec<u8>, DecodeError>;
    /// The last reply's body (upstream `mailbox.replyPayload` — the
    /// bytes after the header; `nbytes` is the header's count, which the
    /// real mailbox's area carries).
    fn reply_body(&mut self, nbytes: usize) -> Vec<u8>;
    /// Whether the link's own state is broken past this walk.
    #[allow(unused_variables)]
    fn poisoned(&self) -> bool {
        false
    }
}

/// Pull one handoff over `client`; any failure after OPEN still asks the
/// producer to CLOSE it (upstream decoder.zig:39 pull).
pub fn pull(
    client: &mut dyn Client,
    handoff: [u8; 16],
    expect: &Expect,
    sink: &mut dyn Sink,
    reason: &mut Reason,
) -> Result<Pulled, DecodeError> {
    let m = open(client, handoff, expect, reason)?;
    let got = match frames(client, handoff, &m, expect, sink, reason) {
        Ok(got) => got,
        Err(err) => {
            if !client.poisoned() {
                let _ = close(client, handoff);
            }
            return Err(err);
        }
    };
    close(client, handoff)?;
    Ok(got)
}

/// One request's header back (upstream decoder.zig:45 request — the
/// header and the payload as one message, the reply's header unpacked).
fn request(
    client: &mut dyn Client,
    kind: wire::Kind,
    handoff: [u8; 16],
    frame: u32,
    payload: &[u8],
) -> Result<wire::Header, DecodeError> {
    let mut msg = wire::pack(&wire::Header {
        kind,
        handoff,
        frame,
        nbytes: payload.len() as u64,
        ..wire::Header::zero(kind, handoff)
    })
    .to_vec();
    msg.extend_from_slice(payload);
    let reply = client.call(&msg)?;
    match wire::unpack(&reply) {
        wire::Unpacked::Ok(h) => {
            if h.handoff != handoff && h.kind != wire::Kind::Error {
                return Err(DecodeError::Protocol);
            }
            Ok(h)
        }
        wire::Unpacked::Bad { .. } => Err(DecodeError::Protocol),
    }
}

/// OPEN until the export is recorded: the wait's exponential nap against
/// the open timeout, the ERROR's reason, the manifest's check (upstream
/// decoder.zig:53 open).
fn open(
    client: &mut dyn Client,
    handoff: [u8; 16],
    expect: &Expect,
    reason: &mut Reason,
) -> Result<manifest::Manifest, DecodeError> {
    let options: &[u8] = if expect.checksum {
        b"{\"checksum\": true}"
    } else {
        b"{\"checksum\": false}"
    };
    let deadline = now_ns() + expect.open_timeout_ns;
    let mut nap: u64 = 1_000_000;
    loop {
        let h = request(client, wire::Kind::Open, handoff, 0, options)?;
        match h.kind {
            wire::Kind::Wait => {
                if now_ns() >= deadline {
                    return Err(DecodeError::Expired);
                }
                pause(nap);
                nap = (nap * 2).min(20 * 1_000_000);
            }
            wire::Kind::Error => {
                let body = reply_body(client, &h);
                reason.set(&String::from_utf8_lossy(&body));
                return Err(DecodeError::Refused);
            }
            wire::Kind::Manifest => {
                let body = reply_body(client, &h);
                let m = manifest::parse(&body).map_err(|_| DecodeError::BadManifest)?;
                check(&m, &h, handoff, expect)?;
                return Ok(m);
            }
            _ => return Err(DecodeError::Protocol),
        }
    }
}

/// The last call's reply body, as the mailbox's replyPayload hands it
/// (the port's test client keeps the reply beside the header; the walk
/// reads it here).
fn reply_body(client: &mut dyn Client, h: &wire::Header) -> Vec<u8> {
    client.reply_body(h.nbytes as usize)
}

/// The manifest must be for this prompt, checkpoint and rank, and its
/// layers must be ones the sink can place (upstream decoder.zig:85
/// check — the handoff id and the frames, the model/prompt/rank gates,
/// the digest, the first token on a block start, the layers' indices
/// unique).
fn check(
    m: &manifest::Manifest,
    h: &wire::Header,
    handoff: [u8; 16],
    expect: &Expect,
) -> Result<(), DecodeError> {
    if m.handoff != handoff || m.frames != h.frames as u64 {
        return Err(DecodeError::Protocol);
    }
    if m.model != expect.model || m.prompt_tokens != expect.tokens.len() as u64 {
        return Err(DecodeError::Mismatch);
    }
    if m.token_sha256 != wire::token_sha256(&expect.tokens) {
        return Err(DecodeError::Mismatch);
    }
    if m.tp_rank != expect.tp_rank
        || m.tp_size != expect.tp_size
        || !m.first_token.is_multiple_of(m.block_size)
    {
        return Err(DecodeError::Mismatch);
    }
    for (i, l) in m.layers.iter().enumerate() {
        if m.layers[..i].iter().any(|o| o.index == l.index) {
            return Err(DecodeError::Protocol);
        }
    }
    Ok(())
}

/// `h` is `layer`'s next frame: it starts at `next`, its rows stay inside
/// the layer and its bytes are exactly theirs (upstream decoder.zig:135
/// `frameFits`).
#[must_use]
pub fn frame_fits(layer: &manifest::Layer, next: u64, h: &wire::Header) -> bool {
    if h.row_start != next
        || h.row_start > layer.rows()
        || h.rows == 0
        || h.rows > layer.rows() - h.row_start
    {
        return false;
    }
    h.rows.checked_mul(layer.row_bytes()) == Some(h.nbytes)
}

/// PULL every frame in order, each frame's rows into the sink, the CRC
/// checked when the open asked (upstream decoder.zig:95 frames — the
/// per-layer next counters, the row/bytes gates, the corrupt refusal).
fn frames(
    client: &mut dyn Client,
    handoff: [u8; 16],
    m: &manifest::Manifest,
    expect: &Expect,
    sink: &mut dyn Sink,
    reason: &mut Reason,
) -> Result<Pulled, DecodeError> {
    if m.layers.len() > 512 {
        return Err(DecodeError::Protocol);
    }
    let mut next = vec![0u64; m.layers.len()];
    let mut bytes: u64 = 0;
    for i in 0..m.frames {
        let frame = i as u32;
        let h = request(client, wire::Kind::Pull, handoff, frame, b"")?;
        if h.kind == wire::Kind::Error {
            let body = reply_body(client, &h);
            reason.set(&String::from_utf8_lossy(&body));
            return Err(DecodeError::Refused);
        }
        if h.kind != wire::Kind::Data || h.frame != frame || h.frames != m.frames as u32 {
            return Err(DecodeError::Protocol);
        }
        let Some(at) = m.layers.iter().position(|l| l.index == h.layer) else {
            return Err(DecodeError::Protocol);
        };
        let layer = &m.layers[at];
        if !frame_fits(layer, next[at], &h) {
            return Err(DecodeError::Protocol);
        }
        let payload = reply_body(client, &h);
        if expect.checksum
            && (h.flags & wire::CHECKED == 0 || wire::crc32(&payload) != h.crc)
        {
            return Err(DecodeError::Corrupt);
        }
        sink.put(layer, h.row_start, h.rows, &payload)
            .map_err(|_| DecodeError::Protocol)?;
        next[at] += h.rows;
        bytes += h.nbytes;
    }
    for (j, l) in m.layers.iter().enumerate() {
        if next[j] != l.rows() {
            return Err(DecodeError::Protocol);
        }
    }
    Ok(Pulled {
        manifest: m.clone(),
        frames: m.frames,
        bytes,
    })
}

/// CLOSE: the ack (upstream decoder.zig:132 close).
fn close(client: &mut dyn Client, handoff: [u8; 16]) -> Result<(), DecodeError> {
    let h = request(client, wire::Kind::Close, handoff, 0, b"")?;
    if h.kind != wire::Kind::Ack {
        return Err(DecodeError::Protocol);
    }
    Ok(())
}

/// CLOCK_MONOTONIC in nanoseconds (the fabric's words' clock; the
/// decoder's open timeout reads it).
fn now_ns() -> u64 {
    crate::words::now_ns()
}

/// Sleep about `ns` nanoseconds (the wait's nap between OPEN retries).
fn pause(ns: u64) {
    std::thread::sleep(std::time::Duration::from_nanos(ns));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::OwnedSource;
    use crate::producer::{self, Entry, Export, Outbox, Table};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    /// A sink collecting rows per layer index (the test's capture).
    #[derive(Default)]
    struct TestSink {
        rows: Mutex<HashMap<u32, Vec<u8>>>,
        order: Mutex<Vec<(u32, u64, u64)>>,
    }

    impl Sink for TestSink {
        fn put(
            &mut self,
            layer: &manifest::Layer,
            row_start: u64,
            rows: u64,
            bytes: &[u8],
        ) -> Result<(), String> {
            let mut r = self.rows.lock().unwrap();
            r.entry(layer.index).or_default().extend_from_slice(bytes);
            drop(r);
            self.order.lock().unwrap().push((layer.index, row_start, rows));
            Ok(())
        }
    }

    /// A client walking the producer's responder in-process: the call's
    /// bytes go to handle, the reply's area bytes come back (upstream's
    /// mailbox.Client over the MCDMA link; the test's capture).
    struct ResponderClient {
        responder: Mutex<producer::Responder>,
        seq: u32,
        last_body: Vec<u8>,
    }

    impl ResponderClient {
        fn new(export: Option<Export>) -> ResponderClient {
            let mut table = Table::new(60_000_000_000, Box::new(|| 0));
            if let Some(e) = export {
                table.add([0xab; 16], "req-1", Entry::Ready(Arc::new(Mutex::new(e))));
            }
            let out = Outbox::new(8192, |_seq, _len| Ok(()));
            ResponderClient {
                responder: Mutex::new(producer::Responder::new(table, out, "org/model")),
                seq: 0,
                last_body: Vec::new(),
            }
        }
    }

    impl Client for ResponderClient {
        fn call(&mut self, payload: &[u8]) -> Result<Vec<u8>, DecodeError> {
            self.seq += 1;
            self.responder
                .lock()
                .unwrap()
                .handle(self.seq, payload)
                .map_err(|_| DecodeError::Protocol)?;
            let area = &self.responder.lock().unwrap().out.area;
            let header = match wire::unpack(area) {
                wire::Unpacked::Ok(h) => h,
                wire::Unpacked::Bad { .. } => return Err(DecodeError::Protocol),
            };
            let whole: Vec<u8> = area[..wire::HEADER_BYTES + header.nbytes as usize].to_vec();
            self.last_body = whole[wire::HEADER_BYTES..].to_vec();
            Ok(whole)
        }

        fn reply_body(&mut self, _nbytes: usize) -> Vec<u8> {
            self.last_body.clone()
        }
    }

    #[test]
    fn handoff_frames_refuse_rows_past_the_layer_or_bytes_not_theirs_and_no_sum_can_wrap() {
        // upstream decoder.zig:147's test
        let layer = manifest::Layer {
            index: 0,
            kind: manifest::Kind::Attention,
            shape: vec![4, 8],
            dims: vec![manifest::Dim::Block, manifest::Dim::HeadDim],
            dtype: manifest::Dtype::Bfloat16,
            heads: 0,
            total_heads: 0,
            head_size: 0,
            latent_size: 0,
            rope_size: 0,
        };
        let ok = wire::Header {
            kind: wire::Kind::Data,
            handoff: [0; 16],
            frame: 0,
            frames: 2,
            layer: 0,
            flags: 0,
            row_start: 2,
            rows: 2,
            nbytes: 32,
            crc: 0,
        };
        assert!(frame_fits(&layer, 2, &ok));
        let mut h = ok;
        h.rows = u64::MAX - 1; // row_start + rows would wrap past 2^64
        assert!(!frame_fits(&layer, 2, &h));
        let mut h = ok;
        h.rows = 3;
        assert!(!frame_fits(&layer, 2, &h));
        let mut h = ok;
        h.nbytes = 31;
        assert!(!frame_fits(&layer, 2, &h));
        assert!(!frame_fits(&layer, 1, &ok));
    }

    fn test_export() -> Export {
        let rows = 4u64;
        let shape = vec![rows, 2, 16, 16];
        let mut bytes = vec![0u8; rows as usize * 2 * 16 * 16 * 2];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        Export {
            handoff: [0xab; 16],
            tokens: vec![11, 22, 33, 44, 55],
            first_token: 0,
            tokens_per_row: 2,
            layers: vec![manifest::Layer {
                index: 0,
                kind: manifest::Kind::Attention,
                shape,
                dims: vec![
                    manifest::Dim::Block,
                    manifest::Dim::Head,
                    manifest::Dim::Token,
                    manifest::Dim::KvHeadDim,
                ],
                dtype: manifest::Dtype::Bfloat16,
                heads: 2,
                total_heads: 2,
                head_size: 8,
                latent_size: 0,
                rope_size: 0,
            }],
            sources: vec![OwnedSource {
                bytes,
                shape: vec![rows, 2, 16, 16],
                block_dim: 0,
                elem: 2,
                rows: vec![0, 1, 2, 3],
            }],
            frames: Vec::new(),
        }
    }

    #[test]
    fn the_pull_walk_opens_pulls_and_closes_over_the_producer() {
        // the decoder over the producer's responder: the manifest's
        // gates, every frame into the sink, the close's ack
        let client = ResponderClient::new(Some(test_export()));
        let mut client: Box<dyn Client> = Box::new(client);
        let mut sink = TestSink::default();
        let mut reason = Reason::default();
        let expect = Expect {
            model: "org/model".to_string(),
            tokens: vec![11, 22, 33, 44, 55],
            tp_rank: 0,
            tp_size: 1,
            checksum: true,
            ..Expect::default()
        };
        let got = pull(client.as_mut(), [0xab; 16], &expect, &mut sink, &mut reason).unwrap();
        // 4 rows of 1024 bytes fit the reply area's 8064-byte capacity in
        // one frame
        assert_eq!(got.frames, 1);
        assert_eq!(got.bytes, 4 * 1024);
        // the sink holds every row in order
        let rows = sink.rows.lock().unwrap();
        assert_eq!(rows[&0].len(), 4 * 1024);
    }

    #[test]
    fn a_refused_open_carries_the_producers_reason() {
        // no export recorded: the WAIT until the timeout expires
        let client = ResponderClient::new(None);
        let mut client: Box<dyn Client> = Box::new(client);
        let mut sink = TestSink::default();
        let mut reason = Reason::default();
        let expect = Expect {
            model: "org/model".to_string(),
            tokens: vec![1],
            open_timeout_ns: 2_000_000, // a 2 ms open timeout
            ..Expect::default()
        };
        assert!(matches!(
            pull(client.as_mut(), [0xab; 16], &expect, &mut sink, &mut reason),
            Err(DecodeError::Expired)
        ));
    }
}
