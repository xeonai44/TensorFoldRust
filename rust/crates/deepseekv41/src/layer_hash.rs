//! Opt-in rank-specific JSONL receipts of existing per-layer BF16 trace
//! outputs.
//!
//! Port of `zig/src/families/deepseek_v41/layer_hash.zig` (125 lines) and
//! its host-portable tests in `layer_hash_test.zig` (7 walks).
//!
//! Portable surface: [`Phase`], [`Request`], [`Span`], [`OP_REQUEST`],
//! [`prefix_path`], [`token_sha`], [`frame`], [`read_frame`] and [`Writer`]
//! (`open`, `begin`, `accept`, `layer`; Rust's `Drop` closes the file, so
//! upstream's explicit `close` has no separate method).
//!
//! Mirrored upstream tests: 2 of 7 —
//! - `layer_hash_test.zig:117` files are exclusive, malformed frames fail and
//!   interleaved windows retain their identifiers
//! - `layer_hash_test.zig:229` blank paths keep planner trace off and
//!   malformed paths fail before allocation (the allocator-failure counter
//!   has no Rust equivalent without an injectable allocator; the refusal
//!   before file creation is pinned instead)
//!
//! Skipped upstream tests (device / forward glue, not ported to Rust):
//! - `layer_hash_test.zig:23` off neither allocates, opens files,
//!   synchronizes nor reads device bytes: needs `forward.Forward`,
//!   `layer_hash_forward.attach/begin/trace`, `run.Runner`, `block_calls.Call`
//!   and `std.testing.FailingAllocator`; `forward.rs`, `layer_hash_forward.rs`
//!   and `forward_glue.rs` are absent from the Rust port.
//! - `layer_hash_test.zig:75` two equal runs of the real glue give equal files;
//!   one flipped bit identifies its layer: builds `Forward` over
//!   `load_mock`/`mock.memory` device buffers and calls `forward_glue.glueFn`
//!   (no `load_mock`, `forward` or `forward_glue` host port).
//! - `layer_hash_test.zig:153` no path leaves actual decode and prefill
//!   emissions identical: needs `block.emit` and `block_prefill.emitPrefill`
//!   plus `calls_check` fixtures; Rust `block.rs` is a partial port without
//!   the emitter and `block_prefill` is unported.
//! - `layer_hash_test.zig:182` batched and prefill spans retain request IDs
//!   and exclude padded rows: drives `layer_hash_forward.batch/trace` through
//!   `Forward`, `run.Runner` and `mock.memory` device readback.
//! - `layer_hash_test.zig:239` bad tensor shapes, mismatched ids, no-link
//!   begin and explicit phase are enforced: drives `layer_hash_forward.trace`
//!   / `forward_glue.glueFn` over a recording `Forward`; the pure span and
//!   frame guards are pinned by the port-added walks below.
//!
//! Adaptations: `Writer.open` takes no allocator and returns
//! `Result<Option<Writer>, Error>`; file errors are wrapped in `Error::Io`;
//! `BadHashRequest`/`BadHashSlot`/`BadHashSpan`/`HashRequestOverflow`/
//! `PathAlreadyExists`/`InvalidEnvironment` keep their upstream names; the
//! unbounded hash-map hit counter overflow maps to `Error::Overflow`. JSON
//! lines are rendered in upstream's field order by hand instead of Zig's
//! `std.json.Stringify` (serde_json is used only by the tests to parse).

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};

use sha2::{Digest, Sha256};
use tensorfold_core::environment;
use tensorfold_core::environment_read;

/// The forwarding op that carries a [`frame`] between ranks.
pub const OP_REQUEST: i64 = 66;

/// The trace phase recorded on each layer line (`layer_hash.zig:4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    Prefill,
    Replay,
    Decode,
}

impl Phase {
    /// Upstream's `@tagName(phase)`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Phase::Prefill => "prefill",
            Phase::Replay => "replay",
            Phase::Decode => "decode",
        }
    }
}

/// One request: its sequence number and the lowercase hex SHA-256 of its
/// token ids (`layer_hash.zig:5  pub const Request`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub sequence: u64,
    /// 64 lowercase hex ASCII bytes.
    pub sha256: [u8; 64],
}

impl Default for Request {
    fn default() -> Self {
        Request {
            sequence: 0,
            sha256: [b'0'; 64],
        }
    }
}

/// One layer window's rows within the downloaded trace tensor
/// (`layer_hash.zig:6  pub const Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span<'a> {
    pub slot: u32,
    pub start: u64,
    pub row0: u32,
    pub rows: u32,
    pub ids: &'a [u32],
}

/// Why a receipt operation failed (upstream's error names plus `Io`).
#[derive(Debug)]
pub enum Error {
    InvalidEnvironment,
    PathAlreadyExists,
    HashRequestOverflow,
    BadHashRequest,
    BadHashSlot,
    BadHashSpan,
    Overflow,
    Io(std::io::Error),
}

impl Error {
    /// The upstream error's name, or `Io` for file errors.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::PathAlreadyExists => "PathAlreadyExists",
            Error::HashRequestOverflow => "HashRequestOverflow",
            Error::BadHashRequest => "BadHashRequest",
            Error::BadHashSlot => "BadHashSlot",
            Error::BadHashSpan => "BadHashSpan",
            Error::Overflow => "Overflow",
            Error::Io(_) => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "Io: {e}"),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<environment::Error> for Error {
    fn from(_: environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// The same validated optional path in the planner and the writer; blank
/// means off (`layer_hash.zig:13  pub fn prefixPath`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a path with control characters.
pub fn prefix_path(raw: Option<&str>) -> Result<Option<&str>, Error> {
    Ok(environment_read::path("TF_DSV41_LAYER_HASH", raw)?)
}

/// Lowercase hex of SHA-256 over each id's four little-endian bytes
/// (`layer_hash.zig:17  pub fn tokenSha`).
#[must_use]
pub fn token_sha(ids: &[u32]) -> [u8; 64] {
    let mut h = Sha256::new();
    for &id in ids {
        h.update(id.to_le_bytes());
    }
    hex_lower(&h.finalize())
}

fn hex_lower(bytes: &[u8]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX[usize::from(b >> 4)];
        out[i * 2 + 1] = HEX[usize::from(b & 0x0f)];
    }
    out
}

/// The 67-word forwarding frame for a request (`layer_hash.zig:26  pub fn frame`).
///
/// # Panics
/// When `req.sequence` exceeds `i64::MAX` (upstream's `@intCast` trap);
/// [`Writer::begin`] refuses that sequence first with
/// [`Error::HashRequestOverflow`].
#[must_use]
pub fn frame(slot: u32, req: &Request) -> [i64; 67] {
    let mut words = [0i64; 67];
    words[0] = OP_REQUEST;
    words[1] = i64::from(slot);
    words[2] = i64::try_from(req.sequence).expect("request sequence fits i64");
    for (i, &c) in req.sha256.iter().enumerate() {
        words[3 + i] = i64::from(c);
    }
    words
}

/// A decoded forwarding frame (`layer_hash.zig:35  pub fn readFrame`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub slot: u32,
    pub request: Request,
}

/// Reads a [`frame`] back, checking its length, op, slot, sequence and
/// lowercase hex digest (`layer_hash.zig:35  pub fn readFrame`).
///
/// # Errors
/// [`Error::BadHashRequest`] for any malformed word.
pub fn read_frame(words: &[i64]) -> Result<Frame, Error> {
    if words.len() != 67
        || words[0] != OP_REQUEST
        || words[1] < 0
        || words[1] >= 64
        || words[2] <= 0
    {
        return Err(Error::BadHashRequest);
    }
    let mut sha256 = [0u8; 64];
    for (i, &c) in words[3..].iter().enumerate() {
        let digit = (b'0' as i64..=b'9' as i64).contains(&c);
        let lower = (b'a' as i64..=b'f' as i64).contains(&c);
        if !digit && !lower {
            return Err(Error::BadHashRequest);
        }
        sha256[i] = c as u8;
    }
    Ok(Frame {
        slot: u32::try_from(words[1]).map_err(|_| Error::BadHashRequest)?,
        request: Request {
            sequence: u64::try_from(words[2]).map_err(|_| Error::BadHashRequest)?,
            sha256,
        },
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    phase: Phase,
    start: u64,
    rows: u32,
    ids_sha256: [u8; 64],
}

#[derive(Clone, Copy, Debug)]
struct Window {
    number: u64,
    last_layer: u32,
}

#[derive(Default)]
struct Slot {
    request: Request,
    next: u64,
    seen: HashMap<Key, Window>,
}

fn json_bytes_string(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() + 2);
    out.push('"');
    for &b in bytes {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                let _ = write!(out, "\\u{b:04x}");
            }
        }
    }
    out.push('"');
    out
}

/// The per-rank JSONL writer (`layer_hash.zig:51  pub const Writer`).
pub struct Writer {
    file: File,
    rank: u32,
    offset: u64,
    next_request: u64,
    slots: [Slot; 64],
}

impl Writer {
    /// Null or empty does not allocate or touch the filesystem; each enabled
    /// rank owns a separate new file (`layer_hash.zig:61  pub fn open`).
    ///
    /// # Errors
    /// [`Error::InvalidEnvironment`] for a malformed path;
    /// [`Error::PathAlreadyExists`] when the rank's file already exists;
    /// [`Error::Io`] for other filesystem failures.
    pub fn open(prefix: Option<&str>, rank: u32) -> Result<Option<Writer>, Error> {
        let Some(path) = prefix_path(prefix)? else {
            return Ok(None);
        };
        let name = format!("{path}.rank{rank}.jsonl");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&name)
            .map_err(|e| {
                if e.kind() == ErrorKind::AlreadyExists {
                    Error::PathAlreadyExists
                } else {
                    Error::Io(e)
                }
            })?;
        let mut w = Writer {
            file,
            rank,
            offset: 0,
            next_request: 0,
            slots: std::array::from_fn(|_| Slot::default()),
        };
        let header = format!(
            "{{\"version\":1,\"kind\":\"header\",\"rank\":{rank},\"algorithm\":\"sha256\",\"tensor\":\"post-only BF16 streams\",\"token_encoding\":\"u32 little-endian\",\"request_zero\":\"boot or calibration\"}}"
        );
        w.line(&header)?;
        Ok(Some(w))
    }

    /// Starts the next request on `slot`, hashing its token ids
    /// (`layer_hash.zig:82  pub fn begin`).
    ///
    /// # Errors
    /// [`Error::HashRequestOverflow`] past `i64::MAX` requests;
    /// [`Error::BadHashSlot`] for a slot at or past 64; [`Error::Io`].
    pub fn begin(&mut self, slot: u32, ids: &[u32]) -> Result<Request, Error> {
        let seq = self
            .next_request
            .checked_add(1)
            .ok_or(Error::HashRequestOverflow)?;
        if seq > i64::MAX as u64 {
            return Err(Error::HashRequestOverflow);
        }
        self.next_request = seq;
        let req = Request {
            sequence: seq,
            sha256: token_sha(ids),
        };
        self.accept(slot, req)?;
        Ok(req)
    }

    /// Installs a request on `slot` and writes its request line
    /// (`layer_hash.zig:91  pub fn accept`).
    ///
    /// # Errors
    /// [`Error::BadHashSlot`] for a slot at or past 64; [`Error::Io`].
    pub fn accept(&mut self, slot: u32, req: Request) -> Result<(), Error> {
        if slot >= self.slots.len() as u32 {
            return Err(Error::BadHashSlot);
        }
        let s = &mut self.slots[slot as usize];
        s.request = req;
        s.next = 0;
        s.seen.clear();
        let body = format!(
            "{{\"version\":1,\"kind\":\"request\",\"rank\":{},\"slot\":{},\"request\":{},\"request_sha256\":{}}}",
            self.rank,
            slot,
            req.sequence,
            json_bytes_string(&req.sha256)
        );
        self.line(&body)
    }

    /// Writes one layer window's line, numbering each distinct
    /// (phase, start, rows, ids) window in order
    /// (`layer_hash.zig:101  pub fn layer`).
    ///
    /// # Errors
    /// [`Error::BadHashSpan`] for a bad slot, zero rows, mismatched ids,
    /// or bytes that do not cover the span; [`Error::Overflow`] when the
    /// window counter overflows; [`Error::Io`].
    pub fn layer(
        &mut self,
        phase: Phase,
        l: u32,
        span: &Span<'_>,
        columns: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        if span.slot >= self.slots.len() as u32
            || span.rows == 0
            || span.ids.len() != span.rows as usize
        {
            return Err(Error::BadHashSpan);
        }
        let row_bytes = 2usize.checked_mul(columns).ok_or(Error::BadHashSpan)?;
        let lo = usize::try_from(span.row0)
            .ok()
            .and_then(|r| r.checked_mul(row_bytes))
            .ok_or(Error::BadHashSpan)?;
        let n = usize::try_from(span.rows)
            .ok()
            .and_then(|r| r.checked_mul(row_bytes))
            .ok_or(Error::BadHashSpan)?;
        if lo > bytes.len() || n > bytes.len() - lo {
            return Err(Error::BadHashSpan);
        }
        let key = Key {
            phase,
            start: span.start,
            rows: span.rows,
            ids_sha256: token_sha(span.ids),
        };
        let (number, request) = {
            let Slot {
                request,
                next,
                seen,
            } = &mut self.slots[span.slot as usize];
            let number = match seen.entry(key) {
                Entry::Occupied(mut e) => {
                    let w = e.get_mut();
                    if l <= w.last_layer {
                        *next = next.checked_add(1).ok_or(Error::Overflow)?;
                        w.number = *next;
                    }
                    w.last_layer = l;
                    w.number
                }
                Entry::Vacant(v) => {
                    *next = next.checked_add(1).ok_or(Error::Overflow)?;
                    let number = *next;
                    v.insert(Window {
                        number,
                        last_layer: l,
                    });
                    number
                }
            };
            (number, *request)
        };
        let digest = Sha256::digest(&bytes[lo..lo + n]);
        let hex = hex_lower(&digest);
        let body = format!(
            "{{\"version\":1,\"kind\":\"layer\",\"rank\":{},\"slot\":{},\"request\":{},\"request_sha256\":{},\"window\":{},\"phase\":\"{}\",\"start\":{},\"rows\":{},\"row0\":{},\"columns\":{},\"layer\":{},\"ids_sha256\":{},\"sha256\":{}}}",
            self.rank,
            span.slot,
            request.sequence,
            json_bytes_string(&request.sha256),
            number,
            phase.name(),
            span.start,
            span.rows,
            span.row0,
            columns,
            l,
            json_bytes_string(&key.ids_sha256),
            json_bytes_string(&hex)
        );
        self.line(&body)
    }

    fn line(&mut self, body: &str) -> Result<(), Error> {
        let mut buf = Vec::with_capacity(body.len() + 1);
        buf.extend_from_slice(body.as_bytes());
        buf.push(b'\n');
        let end = self
            .offset
            .checked_add(buf.len() as u64)
            .ok_or(Error::Overflow)?;
        self.file.write_all(&buf).map_err(Error::Io)?;
        self.offset = end;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tf-dsv41-layer-hash-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn read_rank(prefix: &str, rank: u32) -> String {
        std::fs::read_to_string(format!("{prefix}.rank{rank}.jsonl")).expect("trace file")
    }

    /// Mirrors `layer_hash_test.zig:117  test "layer hash: files are exclusive,
    /// malformed frames fail and interleaved windows retain their identifiers"`.
    #[test]
    fn files_are_exclusive_malformed_frames_fail_and_interleaved_windows_retain_their_identifiers()
    {
        let dir = temp_dir("windows");
        let prefix = dir.join("trace");
        let prefix = prefix.to_str().expect("utf-8 path");
        let mut w = Writer::open(Some(prefix), 0).unwrap().unwrap();
        let _ = w.begin(0, &[1, 2]).unwrap();
        assert!(matches!(
            Writer::open(Some(prefix), 0),
            Err(Error::PathAlreadyExists)
        ));
        assert!(matches!(
            read_frame(&[OP_REQUEST, 0]),
            Err(Error::BadHashRequest)
        ));
        let req = Request {
            sequence: 1,
            sha256: token_sha(&[1]),
        };
        let mut words = frame(0, &req);
        words[3] = b'z' as i64;
        assert!(matches!(read_frame(&words), Err(Error::BadHashRequest)));
        let bytes = [1u8, 2, 3, 4];
        let one = Span {
            slot: 0,
            start: 0,
            row0: 0,
            rows: 1,
            ids: &[1],
        };
        let two = Span {
            slot: 0,
            start: 1,
            row0: 0,
            rows: 1,
            ids: &[2],
        };
        for l in 0..3u32 {
            w.layer(Phase::Prefill, l, &one, 2, &bytes).unwrap();
            w.layer(Phase::Prefill, l, &two, 2, &bytes).unwrap();
        }
        drop(w);
        let text = read_rank(prefix, 0);
        let mut count: u32 = 0;
        for line in text.lines() {
            let v: Value = serde_json::from_str(line).unwrap();
            if v["kind"] != "layer" {
                continue;
            }
            assert_eq!(v["window"].as_i64(), Some(1 + i64::from(count % 2)));
            assert_eq!(v["phase"], "prefill");
            assert_eq!(v["rank"].as_i64(), Some(0));
            assert_eq!(v["request"].as_i64(), Some(1));
            assert_eq!(v["request_sha256"].as_str().unwrap().len(), 64);
            count += 1;
        }
        assert_eq!(count, 6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `layer_hash_test.zig:229  test "layer hash: blank paths keep
    /// planner trace off and malformed paths fail before allocation"` (the
    /// allocator-failure counter is replaced by the before-file refusal).
    #[test]
    fn blank_paths_keep_planner_trace_off_and_malformed_paths_fail_before_allocation() {
        for raw in [None, Some(""), Some(" "), Some("\t")] {
            assert_eq!(prefix_path(raw).unwrap(), None);
        }
        assert_eq!(
            prefix_path(Some("relative/hash")).unwrap(),
            Some("relative/hash")
        );
        assert!(matches!(
            Writer::open(Some("bad\npath"), 0),
            Err(Error::InvalidEnvironment)
        ));
        assert!(!std::path::Path::new("bad\npath.rank0.jsonl").exists());
    }

    #[test]
    fn token_sha_hashes_little_endian_u32_ids_as_lowercase_hex() {
        assert_eq!(
            std::str::from_utf8(&token_sha(&[])).unwrap(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            std::str::from_utf8(&token_sha(&[1])).unwrap(),
            "67abdd721024f0ff4e0b3f4c2fc13bc5bad42d0b7851d456d88d203d15aaa450"
        );
        assert_eq!(
            std::str::from_utf8(&token_sha(&[1, 2])).unwrap(),
            "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f"
        );
    }

    #[test]
    fn frame_round_trip_and_malformed_frames_name_bad_hash_request() {
        let req = Request {
            sequence: 7,
            sha256: token_sha(&[10, 20]),
        };
        let words = frame(3, &req);
        assert_eq!(words.len(), 67);
        assert_eq!(words[0], OP_REQUEST);
        assert_eq!(words[1], 3);
        assert_eq!(words[2], 7);
        let decoded = read_frame(&words).expect("round trip");
        assert_eq!(
            decoded,
            Frame {
                slot: 3,
                request: req
            }
        );
        // all-digit and all-a..f digests are admitted
        let manual = Request {
            sequence: 1,
            sha256: [b'a'; 64],
        };
        assert_eq!(read_frame(&frame(63, &manual)).unwrap().request, manual);
        // wrong length
        assert!(matches!(
            read_frame(&words[..66]),
            Err(Error::BadHashRequest)
        ));
        let mut longer = words.to_vec();
        longer.push(0);
        assert!(matches!(read_frame(&longer), Err(Error::BadHashRequest)));
        // wrong op, slot bounds and non-positive sequence
        for (index, value) in [(0usize, 65i64), (1, -1), (1, 64), (2, 0), (2, -1)] {
            let mut bad = words;
            bad[index] = value;
            assert!(
                matches!(read_frame(&bad), Err(Error::BadHashRequest)),
                "index {index} value {value}"
            );
        }
        // non-hex or uppercase bytes
        for bad_byte in *b"zgA\0" {
            let mut bad = words;
            bad[3] = i64::from(bad_byte);
            assert!(matches!(read_frame(&bad), Err(Error::BadHashRequest)));
        }
    }

    #[test]
    fn writer_refuses_bad_slots_spans_and_records_phases() {
        let dir = temp_dir("guards");
        let prefix = dir.join("guards");
        let prefix = prefix.to_str().expect("utf-8 path");
        let mut w = Writer::open(Some(prefix), 2).unwrap().unwrap();
        assert!(matches!(w.begin(64, &[1]), Err(Error::BadHashSlot)));
        let req = Request {
            sequence: 1,
            sha256: token_sha(&[1]),
        };
        assert!(matches!(w.accept(64, req), Err(Error::BadHashSlot)));
        let _ = w.begin(0, &[1]).unwrap();
        let bytes = [0u8; 16];
        let ok = Span {
            slot: 0,
            start: 5,
            row0: 1,
            rows: 1,
            ids: &[1],
        };
        assert!(matches!(
            w.layer(Phase::Replay, 0, &Span { slot: 64, ..ok }, 4, &bytes),
            Err(Error::BadHashSpan)
        ));
        assert!(matches!(
            w.layer(
                Phase::Replay,
                0,
                &Span {
                    rows: 0,
                    ids: &[],
                    ..ok
                },
                4,
                &bytes
            ),
            Err(Error::BadHashSpan)
        ));
        assert!(matches!(
            w.layer(Phase::Replay, 0, &Span { ids: &[1, 2], ..ok }, 4, &bytes),
            Err(Error::BadHashSpan)
        ));
        // row0 * row_bytes past the byte slice
        assert!(matches!(
            w.layer(Phase::Replay, 0, &Span { row0: 4, ..ok }, 4, &bytes),
            Err(Error::BadHashSpan)
        ));
        assert!(matches!(
            w.layer(Phase::Replay, 0, &ok, 4, &bytes[..4]),
            Err(Error::BadHashSpan)
        ));
        // row_bytes overflow
        assert!(matches!(
            w.layer(Phase::Replay, 0, &ok, usize::MAX, &bytes),
            Err(Error::BadHashSpan)
        ));
        w.layer(Phase::Replay, 2, &ok, 4, &bytes).unwrap();
        w.layer(Phase::Decode, 3, &ok, 4, &bytes).unwrap();
        drop(w);
        let text = read_rank(prefix, 2);
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines[0]["kind"], "header");
        assert_eq!(lines[0]["rank"].as_i64(), Some(2));
        assert_eq!(lines[0]["algorithm"], "sha256");
        assert_eq!(lines[1]["kind"], "request");
        assert_eq!(lines[1]["slot"].as_i64(), Some(0));
        // the refused begin consumed sequence 1, as upstream does
        assert_eq!(lines[1]["request"].as_i64(), Some(2));
        let layer_lines: Vec<&Value> = lines.iter().filter(|v| v["kind"] == "layer").collect();
        assert_eq!(layer_lines.len(), 2);
        assert_eq!(layer_lines[0]["phase"], "replay");
        assert_eq!(layer_lines[1]["phase"], "decode");
        // same window key across phases gets distinct window numbers
        assert_eq!(layer_lines[0]["window"].as_i64(), Some(1));
        assert_eq!(layer_lines[1]["window"].as_i64(), Some(2));
        assert_eq!(layer_lines[0]["row0"].as_i64(), Some(1));
        assert_eq!(layer_lines[0]["start"].as_i64(), Some(5));
        assert_eq!(layer_lines[0]["columns"].as_i64(), Some(4));
        // digest covers only the span's 8 bytes (1 row x 4 columns x 2)
        let expected = hex_lower(&Sha256::digest(&bytes[8..16]));
        assert_eq!(
            layer_lines[0]["sha256"].as_str().unwrap(),
            std::str::from_utf8(&expected).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_prefix_is_off_and_begin_refuses_sequences_past_i64() {
        assert!(Writer::open(None, 0).unwrap().is_none());
        let dir = temp_dir("overflow");
        let prefix = dir.join("overflow");
        let prefix = prefix.to_str().expect("utf-8 path");
        let mut w = Writer::open(Some(prefix), 0).unwrap().unwrap();
        w.next_request = i64::MAX as u64;
        assert!(matches!(w.begin(0, &[1]), Err(Error::HashRequestOverflow)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
