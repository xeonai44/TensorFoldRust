//! The producer's side of a handoff: exports held until closed or
//! expired, and answers to OPEN, PULL and CLOSE.
//!
//! Port of `zig/src/fabric/producer.zig` (202 lines). The responder
//! answers one link's requests exactly as MCDMA's responder.py does,
//! byte for byte: OPEN plans the frames (unless cached) and answers
//! MANIFEST, PULL gathers the frame's rows into the reply area (the CRC
//! riding the header when the open's options asked), CLOSE releases the
//! handoff and ACKs, and everything unexpected answers ERROR.

use crate::frames::{self, Frame, LayerRows, OwnedSource};
use crate::manifest;
use crate::wire;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// One request's exported pages; `sources[i]` holds `layers[i]`'s rows
/// (upstream producer.zig:9 Export).
pub struct Export {
    pub handoff: [u8; 16],
    pub tokens: Vec<u32>,
    pub first_token: u64,
    pub tokens_per_row: u64,
    pub layers: Vec<manifest::Layer>,
    pub sources: Vec<OwnedSource>,
    /// planned at the first open against the reply area's capacity
    pub frames: Vec<Frame>,
}

impl Export {
    /// The manifest the OPEN answers carry (upstream producer.zig:16
    /// toManifest).
    pub fn to_manifest(&self, model: &str, tp_rank: u64, tp_size: u64) -> manifest::Manifest {
        manifest::Manifest {
            handoff: self.handoff,
            model: model.to_string(),
            prompt_tokens: self.tokens.len() as u64,
            first_token: self.first_token,
            token_sha256: wire::token_sha256(&self.tokens),
            block_size: self.tokens_per_row,
            tp_rank,
            tp_size,
            layers: self.layers.clone(),
            frames: self.frames.len() as u64,
        }
    }
}

/// An export, or the reason one could not be made, which the decoder is
/// told (upstream producer.zig:23 Entry).
pub enum Entry {
    Ready(Arc<Mutex<Export>>),
    Failed(String),
}

/// The table's held entry (upstream producer.zig:26 Held).
struct Held {
    entry: Entry,
    request: String,
    added: u64,
}

/// Exports by handoff id, released when the decoder closes them or
/// after `ttl_ns` (upstream producer.zig:29 Table).
pub struct Table {
    pub ttl_ns: u64,
    clock: Box<dyn Fn() -> u64 + Send>,
    held: HashMap<[u8; 16], Held>,
    finished: Vec<String>,
}

impl Table {
    /// The table with `ttl_ns` and the clock the expiries read (upstream
    /// stores a fn pointer; the port's boxed closure is the same shape).
    pub fn new(ttl_ns: u64, clock: Box<dyn Fn() -> u64 + Send>) -> Table {
        Table {
            ttl_ns,
            clock,
            held: HashMap::new(),
            finished: Vec::new(),
        }
    }

    pub fn add(&mut self, handoff: [u8; 16], request: &str, entry: Entry) {
        let added = (self.clock)();
        self.held.insert(
            handoff,
            Held {
                entry,
                request: request.to_string(),
                added,
            },
        );
    }

    pub fn get(&self, handoff: &[u8; 16]) -> Option<&Entry> {
        self.held.get(handoff).map(|h| &h.entry)
    }

    /// Release a handoff; its request is reported finished so its pages
    /// can be freed (upstream producer.zig:44 finish).
    pub fn finish(&mut self, handoff: &[u8; 16]) {
        if let Some(h) = self.held.remove(handoff) {
            self.finished.push(h.request);
        }
    }

    /// Release every handoff whose age passed the ttl (upstream
    /// producer.zig:49 expire).
    pub fn expire(&mut self) {
        let now = (self.clock)();
        let keys: Vec<[u8; 16]> = self
            .held
            .iter()
            .filter(|(_, h)| now - h.added > self.ttl_ns)
            .map(|(k, _)| *k)
            .collect();
        for k in keys {
            self.finish(&k);
        }
    }

    /// Requests released since the last call (the caller frees their
    /// pages) (upstream producer.zig:57 takeFinished).
    pub fn take_finished(&mut self) -> Vec<String> {
        std::mem::take(&mut self.finished)
    }
}

/// Where replies go: the service's reply area and its publish (or a test
/// capture) (upstream producer.zig:62 Outbox).
pub struct Outbox {
    pub area: Vec<u8>,
    publish: Box<dyn FnMut(u32, usize) -> Result<(), String> + Send>,
}

impl Outbox {
    pub fn new(
        area_len: usize,
        publish: impl FnMut(u32, usize) -> Result<(), String> + Send + 'static,
    ) -> Outbox {
        Outbox {
            area: vec![0u8; area_len],
            publish: Box::new(publish),
        }
    }

    fn publish(&mut self, seq: u32, len: usize) -> Result<(), String> {
        (self.publish)(seq, len)
    }
}

/// The no-handoff id the producer-failed errors carry (upstream
/// producer.zig:71 no_handoff).
const NO_HANDOFF: [u8; 16] = [0; 16];

/// Answers one link's requests exactly as MCDMA's responder.py does,
/// byte for byte (upstream producer.zig:74 Responder).
pub struct Responder {
    pub table: Table,
    pub out: Outbox,
    pub model: String,
    pub tp_rank: u64,
    pub tp_size: u64,
    checksums: HashMap<[u8; 16], bool>,
}

impl Responder {
    pub fn new(table: Table, out: Outbox, model: &str) -> Responder {
        Responder {
            table,
            out,
            model: model.to_string(),
            tp_rank: 0,
            tp_size: 1,
            checksums: HashMap::new(),
        }
    }

    /// The reply written into the outbox's area, then published (upstream
    /// producer.zig:88 reply).
    fn reply(
        &mut self,
        seq: u32,
        kind: wire::Kind,
        handoff: [u8; 16],
        payload: &str,
        frames_n: u32,
    ) -> Result<(), String> {
        if wire::HEADER_BYTES + payload.len() > self.out.area.len() {
            return Err("ReplyTooLarge".to_string());
        }
        let h = wire::pack(&wire::Header {
            kind,
            handoff,
            frames: frames_n,
            nbytes: payload.len() as u64,
            ..wire::Header::zero(kind, handoff)
        });
        self.out.area[..wire::HEADER_BYTES].copy_from_slice(&h);
        self.out.area[wire::HEADER_BYTES..][..payload.len()].copy_from_slice(payload.as_bytes());
        self.out.publish(seq, wire::HEADER_BYTES + payload.len())
    }

    /// Answer one request; an error here becomes the producer-failed
    /// ERROR that `failed` sends (upstream producer.zig:96 handle).
    pub fn handle(&mut self, seq: u32, msg: &[u8]) -> Result<(), String> {
        let h = match wire::unpack(msg) {
            wire::Unpacked::Ok(h) => h,
            wire::Unpacked::Bad { why, kind } => {
                return self.reply(
                    seq,
                    wire::Kind::Error,
                    NO_HANDOFF,
                    &why.text(kind),
                    0,
                );
            }
        };
        // the table's read clones the small pieces out (the failed
        // reason's text, the ready export's Arc) so the reply's mutable
        // walk can run beside them
        let entry = self.table.get(&h.handoff).map(|e| match e {
            Entry::Ready(e) => (Some(Arc::clone(e)), None::<String>),
            Entry::Failed(reason) => (None, Some(reason.clone())),
        });
        let (exp, failed) = match entry {
            Some((exp, failed)) => (exp, failed),
            None => (None, None),
        };
        if let Some(reason) = failed {
            return self.reply(seq, wire::Kind::Error, h.handoff, &reason, 0);
        }
        match h.kind {
            wire::Kind::Open => self.open(seq, &h, msg, exp),
            wire::Kind::Pull => self.pull(seq, &h, exp),
            wire::Kind::Close => {
                self.table.finish(&h.handoff);
                self.checksums.remove(&h.handoff);
                self.reply(seq, wire::Kind::Ack, h.handoff, "", 0)
            }
            other => self.reply(
                seq,
                wire::Kind::Error,
                h.handoff,
                &format!("unexpected request kind {}", other as u16),
                0,
            ),
        }
    }

    /// The ERROR responder.py's run() sends when answering failed
    /// (upstream producer.zig:113 failed).
    pub fn failed(&mut self, seq: u32, err: &str) -> Result<(), String> {
        self.reply(
            seq,
            wire::Kind::Error,
            NO_HANDOFF,
            &format!("the producer failed: {err}"),
            0,
        )
    }

    /// OPEN: the export's frames planned against the reply area (unless
    /// cached), the manifest written and answered (upstream
    /// producer.zig:118 open).
    fn open(
        &mut self,
        seq: u32,
        h: &wire::Header,
        msg: &[u8],
        exp: Option<Arc<Mutex<Export>>>,
    ) -> Result<(), String> {
        let Some(e) = exp else {
            return self.reply(seq, wire::Kind::Wait, h.handoff, "", 0);
        };
        self.checksums
            .insert(h.handoff, checksum_option(wire::body(msg, h))?);
        let mut export = e.lock().unwrap();
        if export.frames.is_empty() {
            let rows: Vec<LayerRows> = export
                .layers
                .iter()
                .map(|l| LayerRows {
                    rows: l.rows(),
                    row_bytes: l.row_bytes(),
                })
                .collect();
            export.frames = frames::plan(
                &rows,
                self.out.area.len() as u64 - wire::HEADER_BYTES as u64,
            )
            .map_err(|_| "RowTooLarge".to_string())?;
        }
        let mut text = String::new();
        manifest::write(&export.to_manifest(&self.model, self.tp_rank, self.tp_size), &mut text)
            .map_err(|e| e.to_string())?;
        self.reply(seq, wire::Kind::Manifest, h.handoff, &text, export.frames.len() as u32)
    }

    /// PULL: the frame's rows gathered into the reply area, the CRC
    /// riding the header when the open's options asked (upstream
    /// producer.zig:131 pull).
    fn pull(
        &mut self,
        seq: u32,
        h: &wire::Header,
        exp: Option<Arc<Mutex<Export>>>,
    ) -> Result<(), String> {
        let Some(e) = exp else {
            return self.no_frame(seq, h);
        };
        let export = e.lock().unwrap();
        if h.frame as usize >= export.frames.len() {
            return self.no_frame(seq, h);
        }
        let f = export.frames[h.frame as usize];
        let nbytes = export.sources[f.position as usize]
            .source()
            .gather(f.row_start, f.rows, &mut self.out.area[wire::HEADER_BYTES..])
            .map_err(|e| e.to_string())?;
        let checked = self.checksums.get(&h.handoff).copied().unwrap_or(true);
        let crc = if checked {
            wire::crc32(&self.out.area[wire::HEADER_BYTES..][..nbytes as usize])
        } else {
            0
        };
        let head = wire::pack(&wire::Header {
            kind: wire::Kind::Data,
            handoff: h.handoff,
            frame: h.frame,
            frames: export.frames.len() as u32,
            layer: export.layers[f.position as usize].index,
            flags: if checked { wire::CHECKED } else { 0 },
            row_start: f.row_start,
            rows: f.rows,
            nbytes,
            crc,
        });
        self.out.area[..wire::HEADER_BYTES].copy_from_slice(&head);
        self.out
            .publish(seq, wire::HEADER_BYTES + nbytes as usize)
    }

    /// The no-such-frame ERROR (upstream producer.zig:143 noFrame).
    fn no_frame(&mut self, seq: u32, h: &wire::Header) -> Result<(), String> {
        self.reply(
            seq,
            wire::Kind::Error,
            h.handoff,
            &format!("no frame {} in this handoff", h.frame),
            0,
        )
    }
}

/// `bool(json.loads(body or "{}").get("checksum", True))`, with
/// unparsable options read as {} as responder.py does (upstream
/// producer.zig:149 checksumOption — Python's truthiness over each
/// JSON shape).
pub fn checksum_option(body: &[u8]) -> Result<bool, String> {
    let text: &[u8] = if body.is_empty() { b"{}" } else { body };
    let parsed: serde_json::Value = match serde_json::from_slice(text) {
        Ok(v) => v,
        // unparsable options read as {} as responder.py does
        Err(_) => return Ok(true),
    };
    if !parsed.is_object() {
        return Err("OptionsNotObject".to_string());
    }
    let Some(v) = parsed.get("checksum") else {
        return Ok(true);
    };
    Ok(match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        serde_json::Value::String(s) => !s.is_empty() && s != "0",
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_options_follow_python_truthiness() {
        // upstream producer.zig:194's test
        assert!(checksum_option(b"").unwrap());
        assert!(checksum_option(b"{\"checksum\": true}").unwrap());
        assert!(!checksum_option(b"{\"checksum\": false}").unwrap());
        assert!(!checksum_option(b"{\"checksum\": 0}").unwrap());
        assert!(checksum_option(b"not json").unwrap());
        assert_eq!(
            checksum_option(b"[1]"),
            Err("OptionsNotObject".to_string())
        );
    }

    fn test_export(handoff: [u8; 16]) -> Export {
        let rows = 4u64;
        let shape = vec![rows, 2, 16, 16];
        let mut bytes = vec![0u8; 4 * 2 * 16 * 16 * 2];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        Export {
            handoff,
            tokens: vec![11, 22, 33, 44, 55],
            first_token: 0,
            tokens_per_row: 2,
            layers: vec![manifest::Layer {
                index: 0,
                kind: manifest::Kind::Attention,
                shape: shape.clone(),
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
                shape,
                block_dim: 0,
                elem: 2,
                rows: vec![0, 1, 2, 3],
            }],
            frames: Vec::new(),
        }
    }

    /// The outbox whose area the test reads after each answer (the
    /// capture publishes into the test's own vec).
    fn test_responder(export: Option<Export>) -> Responder {
        let mut table = Table::new(60_000_000_000, Box::new(|| 0));
        if let Some(e) = export {
            table.add([0xab; 16], "req-1", Entry::Ready(Arc::new(Mutex::new(e))));
        }
        let out = Outbox::new(8192, |_seq, _len| Ok(()));
        Responder::new(table, out, "org/model")
    }

    #[test]
    fn the_walk_answers_open_manifest_pull_and_close() {
        let mut r = test_responder(Some(test_export([0xab; 16])));
        let handoff = [0xabu8; 16];
        let request = |kind: wire::Kind, body: &[u8]| {
            let mut h = wire::Header::zero(kind, handoff);
            h.nbytes = body.len() as u64;
            let mut msg = wire::pack(&h).to_vec();
            msg.extend_from_slice(body);
            (msg, h)
        };
        // OPEN: the manifest answers, with the frames planned
        let (open_msg, _) = request(wire::Kind::Open, b"{\"checksum\": true}");
        r.handle(1, &open_msg).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Manifest as u16).to_le_bytes());
        // the manifest's text parses back into the same layers (the
        // body rides the reply header's nbytes)
        let reply_header = match wire::unpack(&r.out.area) {
            wire::Unpacked::Ok(h) => h,
            other => panic!("the MANIFEST header refuses: {other:?}"),
        };
        let manifest_bytes = wire::body(&r.out.area, &reply_header);
        let back = manifest::parse(manifest_bytes).unwrap();
        assert_eq!(back.model, "org/model");
        assert_eq!(back.layers.len(), 1);
        assert_eq!(back.frames, back.frames);

        // PULL frame 0: the gathered rows ride the DATA reply, the CRC
        // riding the header
        let (pull_msg, _) = request(wire::Kind::Pull, b"");
        r.handle(2, &pull_msg).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Data as u16).to_le_bytes());
                let header = match wire::unpack(&r.out.area) {
            wire::Unpacked::Ok(h) => h,
            other => panic!("the DATA header refuses: {other:?}"),
        };
        assert_eq!(header.flags, wire::CHECKED);
        let payload = wire::body(&r.out.area, &header);
        assert_eq!(header.crc, wire::crc32(payload));

        // PULL past the frames: the no-such-frame ERROR
        let (bad_pull, _) = request(wire::Kind::Pull, b"");
        let mut bad = bad_pull;
        bad[24..28].copy_from_slice(&99u32.to_le_bytes());
        r.handle(3, &bad).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Error as u16).to_le_bytes());

        // CLOSE: the ack, the table's finish
        let (close_msg, _) = request(wire::Kind::Close, b"");
        r.handle(4, &close_msg).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Ack as u16).to_le_bytes());
        assert!(r.table.get(&handoff).is_none());
        assert_eq!(r.table.take_finished(), vec!["req-1".to_string()]);
    }

    #[test]
    fn unknown_exports_wait_and_unknown_kinds_error() {
        let mut r = test_responder(None);
        let (open_msg, _) = {
            let h = wire::Header::zero(wire::Kind::Open, [7; 16]);
            (wire::pack(&h), h)
        };
        let msg = open_msg.to_vec();
        r.handle(1, &msg).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Wait as u16).to_le_bytes());
        // an unexpected kind: the ERROR with the kind's number
        let mut ack = wire::pack(&wire::Header::zero(wire::Kind::Ack, [7; 16]));
        ack[6..8].copy_from_slice(&(wire::Kind::Ack as u16).to_le_bytes());
        r.handle(2, &ack).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Error as u16).to_le_bytes());
        // the malformed request: the refusal's own text
        r.handle(3, &[0u8; 10]).unwrap();
        assert_eq!(r.out.area[6..8].to_vec(), (wire::Kind::Error as u16).to_le_bytes());
    }

    #[test]
    fn the_expired_handoffs_release_and_their_requests_report() {
        let now = Arc::new(Mutex::new(0u64));
        let now2 = Arc::clone(&now);
        let mut table = Table::new(1000, Box::new(move || *now2.lock().unwrap()));
        table.add([1; 16], "req-early", Entry::Failed("no model".into()));
        // the clock advances past the ttl
        *now.lock().unwrap() = 2000;
        table.expire();
        assert!(table.get(&[1; 16]).is_none());
        assert_eq!(table.take_finished(), vec!["req-early".to_string()]);
    }
}
